"""What the vision model is shown, and what it is asked.

A clip of activity is shown to the model as ONE image: a contact sheet of
frames in time order, each labelled with its time, so the model sees
movement rather than guessing from a single still.

Two measured facts about the vision model shape everything here:

* Against the rate limit, an image is a flat charge of about 2,050 tokens,
  whatever its size, shape or quality. On the free tier that allows fewer
  than three image calls a minute and about 75 a day. So what matters is
  how much each call carries, and a bigger, fuller image costs nothing.
* The model does not look at an image at the size it was sent. It cuts it
  into at most six 448 px tiles and chooses the grid from the image's
  shape: a 3:2 image is seen at 1344 x 896, a square one at only 896 x 896,
  a 2:1 one at 896 x 448. So the sheet is always exactly 1344 x 896 (or
  896 x 1344 for tall frames): the most the model will actually see.

Sixteen frames fit on that sheet at about 300 px each. Frames are zoomed
onto the part of the picture where the movement was, after one full view
for context: a person who is small in a wide shot is the normal case in
CCTV, and at 300 px across there would be nothing left of them to describe.

The model replies with a JSON object, not prose. That gives every clip a
one-line headline (for an index of the whole recording), people with
stable labels (P1, P2 ...) carried from clip to clip, and timed events.
"""

from __future__ import annotations

import base64
import logging
import math
import re
from dataclasses import dataclass

import cv2
import numpy as np

from detective_ai import llm
from detective_ai.config import settings

# Re-exported: callers and tests reach these through this module.
from detective_ai.llm import (  # noqa: F401
    DailyQuotaError,
    TokenRateLimiter,
    _is_daily_limit,
    chat_json,
    limiter_for,
)

logger = logging.getLogger(__name__)

# The sheet, in pixels: what the model sees for a 3:2 image (see above).
SHEET_LONG = 1344
SHEET_SHORT = 896
# A zoom crop is kept between these shapes (width / height) so frames on
# the sheet are neither slivers nor much smaller than they need to be.
_MIN_CROP_ASPECT = 0.6
_MAX_CROP_ASPECT = 1.9


def is_available() -> bool:
    """Whether LLM video understanding is configured and enabled."""
    return bool(settings.vision_enabled and settings.groq_api_key)


# ── Contact sheets ────────────────────────────────────────────────────────────


@dataclass
class Tile:
    """One frame on a contact sheet."""

    label: str
    image: np.ndarray
    full_view: bool = False  # the un-zoomed context frame


@dataclass
class SheetPlan:
    cols: int
    rows: int
    cell_w: int
    cell_h: int
    capacity: int  # frames that fit on the sheet at this cell size
    width: int = SHEET_LONG  # the sheet itself
    height: int = SHEET_SHORT


def _fit_grid(count: int, aspect: float, width: int, height: int) -> tuple[int, float, float]:
    """Columns and cell size that make `count` frames as large as possible
    on a sheet of the given size."""
    best = (0.0, 1, 1.0, 1.0)
    for cols in range(1, count + 1):
        rows = math.ceil(count / cols)
        cell_w = width / cols
        cell_h = cell_w / aspect
        if cell_h * rows > height:
            cell_h = height / rows
            cell_w = cell_h * aspect
        # Largest cells first; on a tie, the fewest empty cells.
        area = round(cell_w * cell_h, 1) - 1e-3 * (cols * rows - count)
        if area > best[0]:
            best = (area, cols, cell_w, cell_h)
    return best[1], best[2], best[3]


def plan_sheet(count: int, aspect: float) -> SheetPlan:
    """Lay out `count` frames of the given shape (width / height) as large
    as they can be, on a wide or a tall sheet, whichever suits them."""
    count = max(1, count)
    aspect = max(0.2, min(5.0, aspect))
    plans = []
    for width, height in ((SHEET_LONG, SHEET_SHORT), (SHEET_SHORT, SHEET_LONG)):
        cols, cell_w, cell_h = _fit_grid(count, aspect, width, height)
        cell_w_px, cell_h_px = max(8, int(cell_w)), max(8, int(cell_h))
        plans.append(SheetPlan(
            cols=cols,
            rows=math.ceil(count / cols),
            cell_w=cell_w_px,
            cell_h=cell_h_px,
            capacity=max(count, (width // cell_w_px) * (height // cell_h_px)),
            width=width,
            height=height,
        ))
    # Largest frames; if both sheets give the same size, the one with room
    # for more of them.
    return max(plans, key=lambda p: (p.cell_w * p.cell_h, p.capacity, p.width))


def fit_roi(roi, frame_w: int, frame_h: int) -> tuple[int, int, int, int] | None:
    """Pixel rectangle to zoom onto, from a box given as fractions of the
    frame. Widened or heightened to a sensible shape; None if there is no
    box or the result is nearly the whole frame."""
    if not roi or frame_w <= 0 or frame_h <= 0:
        return None
    x0, y0, x1, y1 = (float(v) for v in roi)
    w, h = (x1 - x0) * frame_w, (y1 - y0) * frame_h
    if w <= 0 or h <= 0:
        return None
    if w / h < _MIN_CROP_ASPECT:
        w = h * _MIN_CROP_ASPECT
    elif w / h > _MAX_CROP_ASPECT:
        h = w / _MAX_CROP_ASPECT
    w, h = min(w, frame_w), min(h, frame_h)
    cx, cy = (x0 + x1) / 2 * frame_w, (y0 + y1) / 2 * frame_h
    left = max(0.0, min(frame_w - w, cx - w / 2))
    top = max(0.0, min(frame_h - h, cy - h / 2))
    if w * h >= 0.72 * frame_w * frame_h:
        return None
    return int(left), int(top), int(left + w), int(top + h)


def choose_zoom(
    roi, frame_w: int, frame_h: int, tiles: int, min_gain: float = 1.3
) -> tuple[int, int, int, int] | None:
    """The rectangle to zoom onto, if zooming actually enlarges the subject.

    A crop of a different shape from the frame packs less well onto the
    sheet, so a mild crop can leave things no bigger than before. The zoom
    is used only when what is shown comes out at least `min_gain` times
    larger than it would un-zoomed.
    """
    rect = fit_roi(roi, frame_w, frame_h)
    if not rect:
        return None
    crop_w, crop_h = rect[2] - rect[0], rect[3] - rect[1]
    if crop_w <= 0 or crop_h <= 0:
        return None
    plain = plan_sheet(tiles, frame_w / frame_h)
    zoomed = plan_sheet(tiles, crop_w / crop_h)
    gain = (zoomed.cell_w / crop_w) / (plain.cell_w / frame_w)
    return rect if gain >= min_gain else None


def crop(frame: np.ndarray, rect: tuple[int, int, int, int] | None) -> np.ndarray:
    if not rect:
        return frame
    left, top, right, bottom = rect
    return frame[top:bottom, left:right]


def _fit(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize to fit inside width x height, centred on black."""
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(
        image, (new_w, new_h),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    if (new_w, new_h) == (width, height):
        return resized
    cell = np.zeros((height, width, 3), np.uint8)
    x, y = (width - new_w) // 2, (height - new_h) // 2
    cell[y:y + new_h, x:x + new_w] = resized
    return cell


def _label(cell: np.ndarray, text: str) -> None:
    """Time banner across the top of a cell, sized to stay readable."""
    height, width = cell.shape[:2]
    banner = max(15, min(30, int(height * 0.1)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = (banner - 6) / 22.0
    thickness = 2 if scale >= 0.75 else 1
    (text_w, _), _ = cv2.getTextSize(text, font, scale, thickness)
    if text_w > width - 6:
        scale *= (width - 6) / text_w
        thickness = 1
    cv2.rectangle(cell, (0, 0), (width, banner), (0, 0, 0), -1)
    cv2.putText(cell, text, (3, banner - 4), font, scale, (255, 255, 255),
                thickness, cv2.LINE_AA)


def build_sheet(
    tiles: list[Tile],
    zoom_rect: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Render frames as one labelled contact sheet of exactly the size the
    vision model looks at (1344 x 896, or 896 x 1344 for tall frames).

    `zoom_rect` (in pixels of the full frame) is outlined on full-view
    tiles, to show where the enlarged frames come from.
    """
    if not tiles:
        return np.zeros((SHEET_SHORT, SHEET_LONG, 3), np.uint8)
    # Lay out for the shape of the ordinary (zoomed) frames; the full view
    # is fitted into the same cell.
    shaped = next((t for t in tiles if not t.full_view), tiles[0])
    h, w = shaped.image.shape[:2]
    plan = plan_sheet(len(tiles), w / h)
    sheet = np.zeros((plan.height, plan.width, 3), np.uint8)
    cols = min(plan.cols, len(tiles))
    rows = math.ceil(len(tiles) / cols)
    x0 = (plan.width - cols * plan.cell_w) // 2
    y0 = (plan.height - rows * plan.cell_h) // 2

    for i, tile in enumerate(tiles):
        image = tile.image
        if tile.full_view and zoom_rect:
            image = image.copy()
            left, top, right, bottom = zoom_rect
            line = max(2, image.shape[1] // 200)
            cv2.rectangle(image, (left, top), (right, bottom), (0, 255, 255), line)
        cell = _fit(image, plan.cell_w, plan.cell_h)
        _label(cell, tile.label)
        cv2.rectangle(cell, (0, 0), (plan.cell_w - 1, plan.cell_h - 1), (40, 40, 40), 1)
        col, row = i % cols, i // cols
        x, y = x0 + col * plan.cell_w, y0 + row * plan.cell_h
        sheet[y:y + plan.cell_h, x:x + plan.cell_w] = cell
    return sheet


def build_montage(
    tiles: list[tuple[float, np.ndarray]],
    cols: int = 3,
    cell_width: int = 440,
) -> np.ndarray:
    """Plain grid of timestamped frames (for previews and debugging; the
    vision model is given `build_sheet`)."""
    cells = []
    for offset, frame in tiles:
        label = offset if isinstance(offset, str) else f"t={offset:0.1f}s"
        h, w = frame.shape[:2]
        cell = cv2.resize(frame, (cell_width, max(1, int(h * cell_width / w))))
        cv2.rectangle(cell, (0, 0), (cell_width, 30), (0, 0, 0), -1)
        cv2.putText(
            cell, label, (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
        )
        cv2.rectangle(cell, (0, 0), (cell_width - 1, cell.shape[0] - 1),
                      (0, 255, 255), 2)
        cells.append(cell)

    rows = []
    for i in range(0, len(cells), cols):
        row = cells[i:i + cols]
        while len(row) < cols:
            row.append(np.zeros_like(cells[0]))
        rows.append(np.hstack(row))
    return np.vstack(rows)


def encode_jpeg(image: np.ndarray, quality: int = 85) -> str | None:
    try:
        ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return base64.b64encode(buf.tobytes()).decode() if ok else None
    except Exception as e:
        logger.warning(f"Image encoding failed: {e}")
        return None


# ── Describing a clip ─────────────────────────────────────────────────────────

_CLIP_PROMPT = """You are reviewing security-camera footage. This image is a \
contact sheet of {n} frames from ONE fixed camera, in time order (left to right, \
top to bottom); each frame is labelled with its time. The frames cover {span} \
({duration}) and were picked where movement was strongest, so the gaps between \
them are uneven.{layout}
{people}{previous}
Report only what you can see. Reply with ONE JSON object:
{{"headline": "<one plain sentence: the main thing that happens>",
"setting": "<the place, in a few words>",
"people": [{{"id": "<P1, P2 ...: an id from the list above if this could be that person, otherwise the next unused number>", "match": "<same | probably same | new>", "look": "<clothing colours, build, anything distinguishing>", "does": "<what they do, in order, with frame times>"}}],
"vehicles": [{{"look": "<type and colour>", "does": "<what it does, with frame times>"}}],
"objects": ["<each item picked up, carried, hidden, put down, opened or handed over: who, what, when>"],
"events": [{{"t": "<frame time>", "what": "<what happens at that moment, briefly>"}}],
"background": "<people who only pass by or are barely visible, or 'none'>",
"end_state": "<what is still going on in the last frame>",
"unclear": "<anything too small, dark, blurred or hidden to be sure of, or ''>"}}
Rules: one person seen in several frames is ONE person. Someone whose clothing \
colours match a person on the list is that person seen again ("probably same" \
if you are not sure): the same garment gets called different things (t-shirt, \
vest, tank top), so go by colour and build, and use a new number only when \
they clearly differ or both are in view at once. Say where each person comes \
from and goes to (which door, gate or edge of the view). If nothing is \
happening in the frames, say exactly that: never describe a person or an \
action that is not clearly visible. Do not guess age, gender, ethnicity or \
identity. Never state intent, motive or that a crime occurred. Use [] or '' \
where there is nothing to report. At most 160 words."""

_ID_RE = re.compile(r"[Pp]\s*-?\s*(\d{1,3})")


def _text(value, limit: int = 400) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        value = "; ".join(str(v) for v in value if v)
    text = " ".join(str(value).split())
    if text.lower() in ("none", "n/a", "na", "null", "-", "nothing", "no"):
        return ""
    return text[:limit]


def normalise_observation(raw: dict | None) -> dict:
    """Coerce a model reply into the shape the rest of the pipeline relies on."""
    raw = raw if isinstance(raw, dict) else {}
    people = []
    for item in raw.get("people") or []:
        if isinstance(item, str):
            item = {"look": item}
        if not isinstance(item, dict):
            continue
        look, does = _text(item.get("look"), 200), _text(item.get("does"), 500)
        if not look and not does:
            continue
        match = _ID_RE.search(str(item.get("id") or ""))
        confidence = _text(item.get("match"), 20).lower()
        people.append({
            "id": f"P{int(match.group(1))}" if match else "",
            "match": confidence if confidence in ("same", "probably same", "new") else "",
            "look": look,
            "does": does,
        })

    vehicles = []
    for item in raw.get("vehicles") or []:
        if isinstance(item, str):
            item = {"look": item}
        if isinstance(item, dict):
            look, does = _text(item.get("look"), 160), _text(item.get("does"), 400)
            if look or does:
                vehicles.append({"look": look, "does": does})

    events = []
    for item in raw.get("events") or []:
        if isinstance(item, dict):
            when = _text(item.get("t") or item.get("time"), 40)
            what = _text(item.get("what") or item.get("event"), 240)
            if what:
                events.append({"t": when, "what": what})

    objects_raw = raw.get("objects") or []
    if isinstance(objects_raw, str):
        objects_raw = [objects_raw]
    objects = [t for t in (_text(o, 240) for o in objects_raw) if t]

    return {
        "headline": _text(raw.get("headline"), 260),
        "setting": _text(raw.get("setting"), 160),
        "people": people[:8],
        "vehicles": vehicles[:8],
        "objects": objects[:8],
        "events": events[:12],
        "background": _text(raw.get("background"), 240),
        "end_state": _text(raw.get("end_state"), 240),
        "unclear": _text(raw.get("unclear"), 240),
    }


def render_observation(obs: dict) -> str:
    """One readable paragraph from a clip's structured observation. This is
    the text that is stored as evidence, embedded for search and quoted to
    the reasoning agents."""
    parts = []
    if obs.get("headline"):
        parts.append(obs["headline"].rstrip(".") + ".")
    for person in obs.get("people") or []:
        name = person.get("id") or "A person"
        look = f" ({person['look']})" if person.get("look") else ""
        note = {
            "same": "", "new": "",
            "probably same": " [probably the same person as before]",
        }.get(person.get("match", ""), "")
        does = person.get("does") or "is visible"
        parts.append(f"{name}{look}{note}: {does.rstrip('.')}.")
    for vehicle in obs.get("vehicles") or []:
        look = vehicle.get("look") or "a vehicle"
        does = vehicle.get("does") or "is visible"
        parts.append(f"Vehicle ({look}): {does.rstrip('.')}.")
    if obs.get("objects"):
        parts.append("Objects: " + "; ".join(o.rstrip(".") for o in obs["objects"]) + ".")
    if obs.get("background"):
        parts.append(f"Background: {obs['background'].rstrip('.')}.")
    if obs.get("end_state"):
        parts.append(f"At the end: {obs['end_state'].rstrip('.')}.")
    if obs.get("unclear"):
        parts.append(f"Unclear: {obs['unclear'].rstrip('.')}.")
    return " ".join(parts)


def describe_clip(
    sheet: np.ndarray,
    tile_count: int,
    span_label: str,
    duration_label: str,
    *,
    people_so_far: str = "",
    previous: str = "",
    zoomed: bool = False,
    has_before: bool = False,
    note: str = "",
) -> dict | None:
    """Ask the vision model what happens in one clip.

    Returns the normalised observation (see `normalise_observation`), or
    None if the model could not be reached or said nothing usable. Raises
    DailyQuotaError when the vision model's daily budget is spent.
    """
    b64 = encode_jpeg(sheet)
    if b64 is None:
        return None

    if zoomed:
        layout = (
            " The first frame, marked FULL VIEW, shows the whole camera view"
            + (" just before the movement began" if has_before else "")
            + "; the yellow box on it marks the area that the other frames show "
              "enlarged. Because the enlarged frames show only part of the view, say "
              "where things are by landmark (door, gate, wall, counter), not by left "
              "or right of the picture."
        )
    elif has_before:
        layout = " The first frame, marked BEFORE, shows the scene just before the movement began."
    else:
        layout = ""
    if note:
        layout += " " + note

    if people_so_far:
        people = f"People seen earlier in this recording:\n{people_so_far}\n"
    else:
        people = ("Nobody has been described earlier in this recording: number "
                  "people P1, P2 ... in order of appearance.\n")
    prompt = _CLIP_PROMPT.format(
        n=tile_count,
        span=span_label,
        duration=duration_label,
        layout=layout,
        people=people,
        previous=f"Just before this clip: {previous}\n" if previous else "",
    )
    result = llm.chat_vision_json(prompt, b64, max_tokens=520, what="Clip description")
    if result.data is None:
        if result.text:
            # Not JSON after all: keep the words rather than lose the clip.
            return normalise_observation({"headline": result.text[:260]})
        return None
    obs = normalise_observation(result.data)
    if not (obs["headline"] or obs["people"] or obs["vehicles"] or obs["events"]):
        return None
    if not obs["headline"]:
        first = obs["people"][0] if obs["people"] else obs["vehicles"][0]
        obs["headline"] = (first.get("does") or first.get("look") or "Activity")[:200]
    return obs


# ── Looking again, with a question ────────────────────────────────────────────

_LOOK_PROMPT = """You are answering a question about security-camera footage by \
looking at it. This image is a contact sheet of {n} frames from ONE fixed camera, \
in time order (left to right, top to bottom); each frame is labelled with its \
time. The frames cover {span}.{layout}
{notes}
Question: {question}

Reply with ONE JSON object:
{{"answer": "<the answer, from what is visible, citing frame times>",
"visible": <true if the frames show enough to answer, false if they do not>,
"details": "<relevant things you can see that the notes above did not mention, or ''>",
"unclear": "<what cannot be made out, or ''>"}}
Rules: use only what is visible in the frames. If they do not show the answer, \
say so plainly instead of guessing. Do not guess identity, age, gender or \
intent. At most 120 words."""


def answer_from_frames(
    question: str,
    sheet: np.ndarray,
    tile_count: int,
    span_label: str,
    notes: str = "",
    zoomed: bool = False,
) -> dict | None:
    """Show frames to the vision model together with a question about them."""
    b64 = encode_jpeg(sheet)
    if b64 is None:
        return None
    layout = (
        " The first frame, marked FULL VIEW, shows the whole camera view; the "
        "yellow box on it marks the area that the other frames show enlarged."
        if zoomed else ""
    )
    prompt = _LOOK_PROMPT.format(
        n=tile_count,
        span=span_label,
        layout=layout,
        notes=(f"Earlier written notes about this stretch: {notes}" if notes
               else "There are no earlier notes about this stretch."),
        question=question.strip()[:600],
    )
    result = llm.chat_vision_json(prompt, b64, max_tokens=380, what="Looking at the footage")
    if result.data is None:
        return {"answer": result.text[:600], "visible": True, "details": "", "unclear": ""} \
            if result.text else None
    data = result.data
    visible = data.get("visible")
    if isinstance(visible, str):
        visible = visible.strip().lower() in ("true", "yes", "1")
    return {
        "answer": _text(data.get("answer"), 900),
        "visible": bool(visible) if visible is not None else True,
        "details": _text(data.get("details"), 500),
        "unclear": _text(data.get("unclear"), 300),
    }


# ── Reconciling a whole recording ─────────────────────────────────────────────

_SYNTHESIS_PROMPT = """You are consolidating automated observations of ONE \
security camera recording. Below are notes on consecutive stretches of the SAME \
recording, in time order. People carry labels (P1, P2 ...) given clip by clip \
from their appearance.

Merge the notes into ONE coherent account. The critical task is deciding how \
many DISTINCT people are actually involved:

- A person described in consecutive stretches is almost certainly the SAME \
person continuing, not a new one. Two labels with the same clothing colours \
and build are one person, even hours apart: merge them and say so. The same \
garment gets different names in different notes (t-shirt, vest, tank top; \
shorts, trousers), so go by colour and build, not the word. Only count a new \
person when the notes clearly show someone different (different colours, or \
both visible at once).
- A stretch whose note says nothing is happening, or that the picture is only \
shaking or blurred, contains no person.
- Count SUBJECTS separately from BACKGROUND people. Subjects are clearly visible \
and doing something. People merely passing by, or visible only at the edge, are \
background, NOT subjects.

Respond with ONLY a JSON object:
{
  "distinct_people": <integer: SUBJECTS only, for the whole recording>,
  "background_people": "<none | a few passers-by | busy>",
  "people_reasoning": "<one sentence on how you arrived at the subject count>",
  "people": [
    {"label": "<P1 ...>", "appearance": "<what they look like>",
     "first_seen": "<time>", "last_seen": "<time>",
     "actions": "<what they did across the recording>"}
  ],
  "timeline": [{"time": "<time>", "event": "<what was observed>"}],
  "object_events": ["<any object picked up, carried, hidden, put down or exchanged>"],
  "setting": "<where this takes place>",
  "summary": "<3-6 sentence plain-language account of what the footage shows>",
  "uncertainties": ["<anything unclear, ambiguous or not visible>"]
}

Use the time labels exactly as they appear in the notes. Describe only what the \
notes support. Do NOT assert intent, motive, or that a crime occurred: that \
judgement belongs to a later stage. Keep the timeline to the 25 most \
significant moments."""


_BLOCK_FLOOR = 260  # a block is never cut below its heading and a sentence or two


def fit_blocks(blocks: list[str], token_budget: int) -> str:
    """The blocks joined into one text of at most `token_budget` tokens.

    A recording of many hours has more period summaries than one request
    can carry. Every block is then cut to the same length, so the whole
    recording stays covered, each period more briefly; only if they still
    do not fit at their shortest are evenly spaced blocks left out, and the
    text says how many.
    """
    def joined(items: list[str]) -> str:
        return "\n\n".join(items)

    text = joined(blocks)
    size = llm.estimate_tokens(text)
    if size <= token_budget:
        return text
    length = max(_BLOCK_FLOOR, max(len(b) for b in blocks))
    kept = list(blocks)
    for _ in range(12):
        if size <= token_budget or length <= _BLOCK_FLOOR:
            break
        length = max(_BLOCK_FLOOR, int(length * min(0.9, token_budget / size)))
        kept = [b if len(b) <= length else b[:length].rstrip() + " ..." for b in blocks]
        size = llm.estimate_tokens(joined(kept))
    if size <= token_budget:
        return joined(kept)
    # Still too many: keep an even spread, always with the first and the last.
    count = max(2, int(len(kept) * token_budget / size * 0.95))
    step = (len(kept) - 1) / (count - 1)
    chosen = sorted({round(i * step) for i in range(count)})
    note = (f"(This recording has {len(kept)} periods; {len(kept) - len(chosen)} of them "
            f"are left out here, evenly, to fit.)")
    return joined([note] + [kept[i] for i in chosen])


def synthesize_blocks(blocks: list[str], model: str | None = None) -> dict | None:
    """Reconcile chronological text blocks (clips or whole periods) into one
    account. Returns None if the call fails or every model is out of budget."""
    if not blocks:
        return None
    room = llm.PROMPT_TOKEN_LIMIT - llm.prompt_tokens(_SYNTHESIS_PROMPT, "") - 40
    try:
        return chat_json(
            _SYNTHESIS_PROMPT,
            fit_blocks(blocks, room),
            model=model,
            role="agent",
            max_tokens=2600,
            expect_output=1100,
            what="Video synthesis",
        )
    except DailyQuotaError:
        return None
