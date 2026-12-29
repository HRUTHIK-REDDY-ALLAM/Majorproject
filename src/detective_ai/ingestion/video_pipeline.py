"""Event-driven video pipeline for recordings of any length (CPU only, free tier).

    Layer 1  scan        every sampled frame: motion + (only when moving) a person detector
    Layer 2  events      activity grouped into events, cut or packed into clips
                         that each fill one contact sheet
    Layer 3  vision      the vision model describes the most important clips, each
                         with the people seen so far and the clip before as context
    Layer 4  memory      people, period summaries (carrying "open threads" forward)
                         and one account of the whole recording
    Layer 5  storage     clips, periods and the account stored as linked evidence
                         rows with embeddings, for retrieval by Ask / investigation

A 10-hour recording costs one decode pass on the CPU plus at most
VIDEO_VISION_MAX_CALLS vision calls and one summary call per active period.

Run it directly on a local file (no upload needed, e.g. for a 10-hour file):

    python -m detective_ai.ingestion.video_pipeline path/to/video.mp4 --case-id my-case
"""

from __future__ import annotations

import argparse
import logging
import shutil
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from detective_ai import llm
from detective_ai.config import settings
from detective_ai.core.enums import EvidenceType
from detective_ai.ingestion import video_memory as vm
from detective_ai.ingestion import video_scan as vs
from detective_ai.ingestion import video_understanding as vu
from detective_ai.storage.database import db

logger = logging.getLogger(__name__)

# Share of the overall progress bar each stage covers. The scan is fast
# (tens of times real time); the paced vision calls are where the time goes.
_STAGES = {
    "scan": (0.0, 0.3),
    "vision": (0.3, 0.86),
    "summaries": (0.86, 0.96),
    "store": (0.96, 1.0),
}
# Frames are fetched no wider than this: plenty for a sheet whose cells are
# about 300 px, and it keeps sixteen 4K frames from filling memory.
_FETCH_MAX_WIDTH = 1600
# A clip's sheet may hold a few more frames than asked for when the shape of
# the frames leaves room; never more than this.
_MAX_TILES = 20
# The clip before is quoted as context only if it ended this recently.
_CONTEXT_MAX_GAP = 600.0
# A recording this short is reconciled straight from its clips in one call.
_DIRECT_SYNTHESIS_CHARS = 11000

ProgressFn = Callable[[str, float, str], None]


def _stage_progress(progress: ProgressFn | None, stage: str):
    lo, hi = _STAGES[stage]

    def report(fraction: float, message: str) -> None:
        if progress:
            progress(stage, lo + (hi - lo) * max(0.0, min(1.0, fraction)), message)

    return report


# ── The recording's clock ─────────────────────────────────────────────────────

_CLOCK_PROMPT = """These strips are cut from the edge of a security-camera \
picture, where cameras print the date and time. They come from {count} frames \
of the same recording, in order: {names}.{layout}

Read the printed date and time on each one, digit by digit. Reply with ONE \
JSON object:
{{"text": "<the date and time printed on A, exactly as shown, or ''>",
"times": {{{keys}}},
"camera_label": "<the camera name printed on the picture, e.g. CAM2, or ''>"}}
Each time is "YYYY-MM-DD HH:MM:SS" (24-hour), or null. If no date and time is \
printed, use '' and null. Never guess a digit you cannot read: use null for \
that frame instead."""

# The clock strip is enlarged so its digits are comfortably readable.
_CLOCK_STRIP_WIDTH = 1200
# How many frames the clock is read on. They are shown in one image, so six
# cost the same as one; six make it possible to tell a misread digit (one
# frame disagrees) from a clock that does not keep step with the video
# (several do).
_CLOCK_FRAMES = 6
_CLOCK_CELL_WIDTH = 600
# Clock times that put the start of the recording within this many seconds
# of each other agree: a clock shows whole seconds, and the frame it was
# stamped on is not exactly the frame that was shown.
_CLOCK_TOLERANCE = 2.5


@dataclass
class ClockReading:
    start_time: datetime | None = None
    text: str = ""  # what was printed on the first frame
    camera_label: str = ""
    note: str = ""  # why it was or was not used


def _name_tag(height: int, name: str) -> np.ndarray:
    """A 70-pixel label for the left of a strip: a letter, or a short word."""
    tag = np.zeros((height, 70, 3), np.uint8)
    size, weight = (0.9, 2) if len(name) <= 2 else (0.55, 1)
    cv2.putText(tag, name, (6, height // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, size,
                (255, 255, 255), weight, cv2.LINE_AA)
    return tag


def _tagged(cut: np.ndarray, name: str, width: int) -> np.ndarray:
    """A cut of a frame, enlarged to `width` and labelled with its name."""
    scale = width / cut.shape[1]
    big = cv2.resize(cut, (width, max(1, int(cut.shape[0] * scale))),
                     interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    return np.hstack([_name_tag(big.shape[0], name), big])


def _clock_corner(frame: np.ndarray, osd_box) -> np.ndarray:
    """The corner of a frame where its clock is printed.

    The scan noticed where the picture changes every second: the seconds.
    The date and hour are printed to their left, so the cut reaches well to
    the left of that patch and a little to its right (for an AM or PM).
    """
    h, w = frame.shape[:2]
    band = max(20, int(h * 0.14))
    centre_x = (osd_box[0] + osd_box[2]) / 2 * w
    left = int(max(0, min(w * 0.6, centre_x - 0.45 * w)))
    right = int(min(w, max(left + w * 0.4, centre_x + 0.12 * w)))
    at_top = (osd_box[1] + osd_box[3]) / 2 < 0.5
    return frame[:band, left:right] if at_top else frame[h - band:, left:right]


def _clock_strips(frame: np.ndarray, name: str, osd_box) -> list[np.ndarray]:
    """The part of a frame where its clock is printed, enlarged: the
    clock's corner if the scan found it (`osd_box`), otherwise the whole
    top edge and the whole bottom edge."""
    if osd_box:
        return [_tagged(_clock_corner(frame, osd_box), name, _CLOCK_STRIP_WIDTH)]
    h = frame.shape[0]
    band = max(20, int(h * 0.14))
    return [_tagged(cut, name, _CLOCK_STRIP_WIDTH) for cut in (frame[:band], frame[h - band:])]


def _clock_sheet(shots: list[np.ndarray], names: str, osd_box) -> tuple[np.ndarray, str]:
    """The image shown to the vision model, and a sentence on its layout."""
    if not osd_box:
        strips = [s for shot, name in zip(shots, names) for s in _clock_strips(shot, name, None)]
        return np.vstack(strips), (
            " Each frame gives two strips, its top edge and then its bottom edge."
        )
    # The clock's corner is known: one cut per frame, two to a row, so that
    # six of them fit at a size where the digits are still large.
    cells = [_tagged(_clock_corner(shot, osd_box), name, _CLOCK_CELL_WIDTH)
             for shot, name in zip(shots, names)]
    height = max(cell.shape[0] for cell in cells)
    cells = [cv2.copyMakeBorder(c, 0, height - c.shape[0], 0, 0, cv2.BORDER_CONSTANT)
             for c in cells]
    if len(cells) % 2:
        cells.append(np.zeros_like(cells[0]))
    rows = [np.hstack(cells[i:i + 2]) for i in range(0, len(cells), 2)]
    # The camera's name is usually printed along the opposite edge.
    first = shots[0]
    band = max(20, int(first.shape[0] * 0.14))
    at_top = (osd_box[1] + osd_box[3]) / 2 < 0.5
    other = first[first.shape[0] - band:] if at_top else first[:band]
    rows.append(_tagged(other, "name", rows[0].shape[1] - 70))
    return np.vstack(rows), (
        " The last strip, marked 'name', is the opposite edge of frame A, where the "
        "camera's name is usually printed: it has no clock."
    )


def _parse_stamp(value) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.strip().replace("T", " ")[:19])
    except ValueError:
        return None


def _agreeing(readings: list[tuple[float, datetime]]) -> list[tuple[float, datetime]]:
    """The largest set of clock readings that put the start of the
    recording at the same moment.

    Each reading (a position in the video, and the clock time printed
    there) implies a start time: the clock time less the position. Readings
    from a clock that keeps step with the video all imply the same one.
    """
    if not readings:
        return []
    base = readings[0][1]
    starts = sorted(
        ((stamp - base).total_seconds() - moment, moment, stamp) for moment, stamp in readings
    )
    span = max(m for _, m, _ in starts) - min(m for _, m, _ in starts)
    tolerance = max(_CLOCK_TOLERANCE, 0.01 * span)
    best: list = []
    for i in range(len(starts)):
        group = [s for s in starts[i:] if s[0] - starts[i][0] <= tolerance]
        if len(group) > len(best):
            best = group
    return [(moment, stamp) for _, moment, stamp in best]


def _start_from_readings(readings: list[tuple[float, datetime]]) -> datetime:
    """The recording's start time from clock readings that agree.

    A clock showing whole seconds says the true time is somewhere in that
    second, so each reading pins the start to a one-second window. Windows
    from different frames overlap only partly: the start is the middle of
    what they have in common, which is tighter than any one reading.
    """
    anchor_time, anchor = readings[0]
    base = anchor - timedelta(seconds=anchor_time)
    # Each window, as seconds after the first reading's own window opens.
    opens = [((stamp - timedelta(seconds=moment)) - base).total_seconds()
             for moment, stamp in readings]
    low, high = max(opens), min(opens) + 1.0
    if low > high:  # the windows do not quite meet: settle for the average
        low = high = sum(opens) / len(opens) + 0.5
    start = base + timedelta(seconds=(low + high) / 2)
    return (start + timedelta(seconds=0.5)).replace(microsecond=0)


def read_onscreen_clock(video_path: str | Path, duration: float,
                        osd_box=None) -> ClockReading:
    """Read the recording's start time from the clock the camera prints on
    the picture.

    One vision call on several frames spread over the recording: six when
    the scan found where the clock is, three otherwise (its position is
    then unknown and whole edges have to be shown). The clock is trusted
    only if the readings put the start of the recording at the same moment:
    all of them, or all but one of five or six. One frame out of step is a
    misread digit; more than one means the clock does not advance with the
    video (a screen recording of a playback, a file that was cut or joined)
    and a single start time would be wrong for part of it.
    """
    if not vu.is_available() or duration < 6:
        return ClockReading()
    count = _CLOCK_FRAMES if osd_box else 3
    first, last = min(0.6, duration * 0.05), max(1.5, duration - 1.5)
    times = [first + (last - first) * k / (count - 1) for k in range(count)]
    frames = vs.fetch_frames_at(video_path, times, width=None)
    shots = [frames.get(round(moment, 3)) for moment in times]
    if any(shot is None for shot in shots):
        return ClockReading()
    names = "ABCDEF"[:count]

    sheet, layout = _clock_sheet(shots, names, osd_box)
    b64 = vu.encode_jpeg(sheet, quality=92)
    if b64 is None:
        return ClockReading()
    prompt = _CLOCK_PROMPT.format(
        count=count, names=f"{names[0]} (earliest) to {names[-1]} (latest)", layout=layout,
        keys=", ".join(f'"{name}": "..."' for name in names),
    )
    try:
        result = llm.chat_vision_json(
            prompt, b64, max_tokens=380, what="Reading the on-screen clock",
        )
    except llm.DailyQuotaError:
        return ClockReading(note="The vision model's daily budget was spent before the "
                                 "on-screen clock could be read.")
    data = result.data or {}
    label = str(data.get("camera_label") or "").strip()[:40]
    given = data.get("times") if isinstance(data.get("times"), dict) else {}
    stamps = [
        _parse_stamp(given.get(name) or given.get(name.lower()) or data.get(name.lower()))
        for name in names
    ]
    shown = str(data.get("text") or data.get("a_text") or "").strip()[:60]
    readings = [(moment, stamp) for moment, stamp in zip(times, stamps) if stamp is not None]
    if len(readings) < 2:
        return ClockReading(camera_label=label, text=shown)

    agreeing = _agreeing(readings)
    # All of them, or all but one when there are enough to outvote a misread.
    allowed_out = 1 if len(readings) >= 5 else 0
    needed = max(2 if count <= 3 else 3, len(readings) - allowed_out)
    if len(agreeing) >= needed:
        moment, stamp = min(agreeing)
        note = (
            f"The start time was read from the camera's on-screen clock (it shows "
            f"{stamp:%Y-%m-%d %H:%M:%S} at {vs.format_offset(moment)} into the video) "
            f"and {len(agreeing)} of the {len(readings)} frames it was read on agree."
        )
        odd = [r for r in readings if r not in agreeing]
        if odd and odd[0] in (readings[0], readings[-1]):
            # In the middle, the frames either side vouch for the clock. At
            # an end nothing does: the clock may really have been out of
            # step there, as when a playback is started or paused.
            where = "first" if odd[0] == readings[0] else "last"
            reach = readings[1][0] if where == "first" else duration - readings[-2][0]
            note += (
                f" The {where} frame read differently, so clock times in the {where} "
                f"{vs.format_duration(reach)} of the recording are less certain."
            )
        return ClockReading(
            start_time=_start_from_readings(agreeing), text=shown, camera_label=label,
            note=note,
        )
    (early, early_stamp), (late, late_stamp) = readings[0], readings[-1]
    return ClockReading(
        camera_label=label, text=shown,
        note=(
            f"An on-screen clock was found, but it does not advance in step with the "
            f"video: it shows {early_stamp:%Y-%m-%d %H:%M:%S} at "
            f"{vs.format_offset(early)} into the video and {late_stamp:%H:%M:%S} at "
            f"{vs.format_offset(late)}, which is "
            f"{vs.format_duration(abs((late_stamp - early_stamp).total_seconds()))} of "
            f"clock in {vs.format_duration(late - early)} of video. It was not used: "
            f"moments are named by their position in the video. This happens when the "
            f"file is a screen recording of a playback, was cut or joined, or the "
            f"digits are too small to read reliably."
        ),
    )


# ── Clip analysis ─────────────────────────────────────────────────────────────


def _tracks_for(clip: vs.Clip, start_time: datetime) -> list:
    from detective_ai.cv.tracker import track_detections

    frames = [
        {
            "frame_number": f["frame_number"],
            "timestamp": start_time + timedelta(seconds=f["offset"]),
            "detections": f["detections"],
        }
        for f in clip.person_frames
    ]
    # Detector runs are ~1 s apart, so a gap of 3 runs absorbs brief misses.
    return track_detections(frames, label="person", max_gap=3, min_hits=2)


def detector_description(clip: vs.Clip, tracks: list, frame_w: int, frame_h: int) -> str:
    """What the detector alone can say about a clip. Never claims actions."""
    from detective_ai.ingestion.video_processor import _describe_track_movement

    where = vs.region_name(clip.roi)
    parts = [
        f"Movement for about {vs.format_duration(clip.active_seconds)} "
        f"of this {vs.format_duration(clip.duration)} stretch"
        + (f", in the {where} of the picture" if where else "")
        + (f" ({clip.events} separate bursts)" if clip.events > 1 else "")
        + "."
    ]
    if clip.max_people:
        parts.append(
            f"The object detector saw up to {clip.max_people} person(s) at the "
            f"same moment ({len(tracks)} movement track(s); a track is not a person "
            f"and the track count is only an upper bound)."
        )
        for track in tracks[:3]:
            parts.append(
                f"Track {track.track_id} "
                f"{_describe_track_movement(track, frame_w or 640, frame_h or 480)}."
            )
    else:
        parts.append(
            "No person was detected: the movement may be a person the detector "
            "missed, an animal, an object or a lighting change."
        )
    if clip.max_vehicles:
        parts.append(f"Up to {clip.max_vehicles} vehicle(s) detected.")
    parts.append("Not reviewed by the vision model, so what anyone did is unknown.")
    return " ".join(parts)


@dataclass
class Sheet:
    image: np.ndarray
    tiles: int
    offsets: list[float]
    zoomed: bool
    has_before: bool
    roi: list[float] | None


def render_sheet(
    video_path: str | Path,
    picks: list[tuple[int, float, bool]],
    roi,
    frame_w: int,
    frame_h: int,
    timebase: vs.Timebase,
) -> Sheet | None:
    """Fetch the chosen frames and lay them out as one contact sheet.

    `picks` are (frame number, time, is the quiet frame before the
    activity). Frames are zoomed onto `roi` when that makes the subject
    clearly larger; the sheet then opens with one un-zoomed frame.
    """
    if not picks or frame_w <= 0 or frame_h <= 0:
        return None
    scale = min(1.0, _FETCH_MAX_WIDTH / frame_w)
    width = int(frame_w * scale) if scale < 1 else None
    shown_w, shown_h = int(frame_w * scale), int(frame_h * scale)

    rect = vu.choose_zoom(roi, shown_w, shown_h, len(picks))
    frames = vs.fetch_frames_at(video_path, [offset for _, offset, _ in picks], width=width)

    tiles: list[vu.Tile] = []
    has_before = False
    for _, offset, is_before in picks:
        frame = frames.get(round(offset, 3))
        if frame is None:
            continue
        label = timebase.label(offset)
        if is_before:
            has_before = True
            tiles.append(vu.Tile(
                f"{label} FULL VIEW" if rect else f"{label} BEFORE", frame, full_view=True,
            ))
        else:
            tiles.append(vu.Tile(label, vu.crop(frame, rect)))
    if not tiles:
        return None
    if rect and not has_before:
        # Zoomed with no "before" frame: open with the first frame un-zoomed,
        # so the model still sees where in the scene this is.
        for _, offset, _ in picks:
            frame = frames.get(round(offset, 3))
            if frame is not None:
                tiles.insert(0, vu.Tile(f"{timebase.label(offset)} FULL VIEW", frame,
                                        full_view=True))
                break
    return Sheet(
        image=vu.build_sheet(tiles, zoom_rect=rect),
        tiles=len(tiles),
        offsets=[round(offset, 2) for _, offset, _ in picks],
        zoomed=bool(rect),
        has_before=has_before,
        roi=[round(float(v), 4) for v in roi] if (rect and roi) else None,
    )


def clip_sheet(video_path: str | Path, clip: vs.Clip, scan: vs.ScanResult,
               timebase: vs.Timebase) -> Sheet | None:
    """The contact sheet for one clip, filled as far as its shape allows."""
    wanted = settings.video_frames_per_segment
    picks = vs.select_tiles(clip, wanted)
    if not picks:
        return None
    rect = vu.choose_zoom(clip.roi, scan.frame_w, scan.frame_h, len(picks))
    if rect:
        aspect = (rect[2] - rect[0]) / max(1, rect[3] - rect[1])
    else:
        aspect = scan.frame_w / max(1, scan.frame_h)
    # Wide or tall frames leave spare rows or columns on a square sheet:
    # use them, the image costs the same.
    capacity = min(_MAX_TILES, vu.plan_sheet(len(picks), aspect).capacity)
    if rect and clip.preroll is None:
        capacity -= 1  # room for the un-zoomed opening frame
    if capacity != len(picks):
        picks = vs.select_tiles(clip, max(2, capacity))
    return render_sheet(video_path, picks, clip.roi, scan.frame_w, scan.frame_h, timebase)


def _previous_context(described: list[vm.ClipRecord], clip_start: float,
                      timebase: vs.Timebase) -> str:
    """One line about the clip before, so the model can pick up the thread."""
    if not described:
        return ""
    record = described[-1]
    gap = clip_start - record.end
    if gap > _CONTEXT_MAX_GAP:
        return ""
    obs = record.observation or {}
    text = f"({timebase.span(record.start, record.end)}"
    text += f", {vs.format_duration(gap)} earlier) " if gap >= 2 else ") "
    text += (obs.get("headline") or record.description)[:220]
    if obs.get("end_state"):
        text += f" It ended with: {obs['end_state'][:160]}"
    return text


def _describe_with_vision(
    video_path: str | Path,
    clips: list[vs.Clip],
    selected: set[int],
    records: dict[int, vm.ClipRecord],
    scan: vs.ScanResult,
    timebase: vs.Timebase,
    registry: vm.PeopleRegistry,
    report,
) -> tuple[int, str]:
    """Run the vision model on the selected clips in time order.

    Returns (clips described, note about anything that stopped early).
    """
    chosen = [c for c in clips if c.index in selected]
    if not chosen:
        return 0, ""

    described: list[vm.ClipRecord] = []
    note = ""
    done = 0
    began = time.monotonic()
    for clip in chosen:
        sheet = clip_sheet(video_path, clip, scan, timebase)
        if sheet is None:
            done += 1
            continue
        try:
            observation = vu.describe_clip(
                sheet.image,
                sheet.tiles,
                timebase.span(clip.start, clip.end),
                vs.format_duration(clip.duration),
                people_so_far=registry.prompt_lines(timebase),
                previous=_previous_context(described, clip.start, timebase),
                zoomed=sheet.zoomed,
                has_before=sheet.has_before,
                note=(
                    f"The frames come from {clip.events} separate bursts of movement "
                    f"with quiet gaps between them." if clip.events > 1 else ""
                ),
            )
        except vu.DailyQuotaError:
            note = (
                f"The vision model's free daily quota ran out after {done} of "
                f"{len(chosen)} planned clip(s); the rest have detector counts only. "
                f"Process the video again after the quota resets for full coverage."
            )
            break
        done += 1
        record = records[clip.index]
        record.tiles = sheet.offsets
        record.roi = sheet.roi
        if observation:
            record.observation = observation
            record.people = registry.assign(
                observation, clip.index, clip.start, clip.end, timebase
            )
            record.description = vu.render_observation(observation)
            record.vision = True
            described.append(record)
        remaining = len(chosen) - done
        per_clip = (time.monotonic() - began) / done
        eta = f", about {vs.format_duration(remaining * per_clip)} left" if remaining else ""
        report(done / len(chosen), f"Described clip {done} of {len(chosen)}{eta}")
    return sum(1 for r in records.values() if r.vision), note


def _overview(video_path: str | Path, scan: vs.ScanResult, timebase: vs.Timebase) -> str:
    """One vision call over evenly spaced frames when nothing moved at all,
    so the report can still say what the scene is."""
    if not vu.is_available() or scan.duration <= 0:
        return ""
    count = 6
    picks = [(0, scan.duration * (i + 0.5) / count, False) for i in range(count)]
    sheet = render_sheet(video_path, picks, None, scan.frame_w, scan.frame_h, timebase)
    if sheet is None:
        return ""
    try:
        observation = vu.describe_clip(
            sheet.image, sheet.tiles,
            timebase.span(0, scan.duration), vs.format_duration(scan.duration),
            note="No movement was detected anywhere in the recording; these frames are "
                 "evenly spaced across it, to show what the scene is.",
        )
    except vu.DailyQuotaError:
        return ""
    if not observation:
        return ""
    return " ".join(
        t for t in (observation.get("setting"), observation.get("headline")) if t
    )


# ── Main entry point ──────────────────────────────────────────────────────────


def process_video_file(
    video_path: str | Path,
    camera_id: str = "",
    start_time: datetime | None = None,
    case_id: str = "",
    progress: ProgressFn | None = None,
    vision_budget: int | None = None,
    keep: str = "reference",
    source_name: str = "",
) -> dict:
    """Analyse a video of any length and store the results as evidence.

    Args:
        camera_id: name for the camera. If empty, the name printed on the
            picture is used when there is one.
        start_time: clock time of the first frame. If None, it is read from
            the camera's on-screen clock; failing that, moments are named by
            their position in the video.
        keep: what to do with the file so that frames can be looked at
            again later. "move" takes it into the app's video folder (for
            uploads), "reference" remembers where it is (for local files),
            "none" forgets it.

    Returns a summary dict (ids, counts, mode) for the caller to report.
    """
    t0 = time.monotonic()
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    budget = settings.video_vision_max_calls if vision_budget is None else vision_budget
    video_id = str(uuid.uuid4())
    source_name = source_name or video_path.name

    # ── Layer 1: scan ─────────────────────────────────────────────────────
    scan_report = _stage_progress(progress, "scan")
    scan = vs.scan_video(
        video_path,
        progress=lambda _stage, frac, msg: scan_report(frac, msg),
    )
    if scan.samples == 0:
        raise ValueError("No frames could be decoded from this video.")

    # ── When was this? ────────────────────────────────────────────────────
    vision_report = _stage_progress(progress, "vision")
    clock_source = "given at upload" if start_time is not None else "none"
    clock_note = (
        "The recording's start time was given when it was uploaded."
        if start_time is not None else ""
    )
    clock_text = ""
    if start_time is None:
        vision_report(0.0, "Reading the on-screen clock")
        reading = read_onscreen_clock(video_path, scan.duration, scan.osd_box)
        clock_note, clock_text = reading.note, reading.text
        if reading.start_time is not None:
            start_time, clock_source = reading.start_time, "on-screen clock"
        if not camera_id and reading.camera_label:
            camera_id = reading.camera_label
    camera_id = camera_id or f"cam_{video_id[:8]}"
    timebase = vs.Timebase.for_video(start_time, scan.duration)

    # ── Layer 2: events -> clips ──────────────────────────────────────────
    events = vs.segment_events(scan.buckets, scan.sample_fps)
    clips = vs.plan_clips(events, scan.sample_fps, budget=max(1, budget))
    selected = vs.select_for_vision(clips, budget) if vu.is_available() else set()
    logger.info(
        f"{len(events)} event(s) -> {len(clips)} clip(s); {len(selected)} chosen for vision."
    )

    records: dict[int, vm.ClipRecord] = {}
    for clip in clips:
        tracks = _tracks_for(clip, timebase.start_time)
        records[clip.index] = vm.ClipRecord(
            index=clip.index,
            start=clip.start,
            end=clip.end,
            start_time=timebase.moment(clip.start),
            end_time=timebase.moment(clip.end),
            description=detector_description(clip, tracks, scan.frame_w, scan.frame_h),
            vision=False,
            max_people=clip.max_people,
            person_tracks=len(tracks),
            active_seconds=clip.active_seconds,
            priority=round(clip.priority, 3),
            event_index=clip.event_index,
            events=clip.events,
        )

    # ── Layer 3: vision on the chosen clips ───────────────────────────────
    registry = vm.PeopleRegistry()
    vision_count, vision_note = _describe_with_vision(
        video_path, clips, selected, records, scan, timebase, registry, vision_report
    )
    overview = ""
    if not clips:
        overview = _overview(video_path, scan, timebase)
    if not vu.is_available():
        vision_note = (
            "The vision model was not available (no GROQ_API_KEY, or "
            "VISION_ENABLED=false)."
        )

    # ── Layer 4: memory ───────────────────────────────────────────────────
    summary_report = _stage_progress(progress, "summaries")
    ordered = [records[c.index] for c in clips]
    periods = vm.plan_periods(scan.duration, settings.video_period_minutes * 60)
    vm.assign_clips(periods, ordered)

    synthesis = None
    blocks = vm.clip_blocks(ordered, timebase, char_budget=10 ** 9)
    direct = sum(len(b) for b in blocks) <= _DIRECT_SYNTHESIS_CHARS
    if vision_count and direct:
        # Short enough to reconcile straight from the clips in one call.
        summary_report(0.3, "Writing the account of the recording")
        synthesis = vu.synthesize_blocks(blocks)
        by_index = {r.index: r for r in ordered}
        for period in periods:
            vm.detector_period_summary(
                period, [by_index[i] for i in period.clip_indices], timebase
            )
        if synthesis and synthesis.get("summary") and len(periods) == 1:
            periods[0].summary = str(synthesis["summary"])
            periods[0].method = "llm"
    else:
        period_stats = vm.summarize_periods(
            periods, ordered, timebase,
            use_llm=vision_count > 0, progress=summary_report,
        )
        if vision_count and period_stats["llm"]:
            summary_report(0.95, "Writing the account of the recording")
            synthesis = vu.synthesize_blocks(vm.period_blocks(periods, timebase))
        if period_stats["quota_exhausted"]:
            vision_note = (vision_note + " " if vision_note else "") + (
                "The summary model's daily quota ran out, so some periods are "
                "summarised from detector counts only."
            )
    people = registry.to_list(timebase)
    narrative = vm.render_narrative(
        camera_id=camera_id,
        timebase=timebase,
        duration=scan.duration,
        periods=periods,
        clips=ordered,
        events=len(events),
        synthesis=synthesis,
        people=people,
        vision_note=vision_note,
        scene_changes=scan.scene_changes,
        overview=overview,
        clock_note=clock_note,
    )

    # ── Layer 5: store ────────────────────────────────────────────────────
    store_report = _stage_progress(progress, "store")
    store_report(0.1, "Storing clips, periods and summary")
    source_path = _keep_source(video_path, video_id, keep)
    synthesis = synthesis or {}
    summary_meta = {
        "camera_id": camera_id,
        "case_id": case_id,
        "video_id": video_id,
        "is_video_summary": True,
        "analysis_mode": "vision" if vision_count else "detection_only",
        "pipeline": "event_v2",
        "source_name": source_name,
        "source_path": source_path,
        "duration_s": round(scan.duration, 1),
        "frame_w": scan.frame_w,
        "frame_h": scan.frame_h,
        "time_kind": timebase.kind,
        "start_time": timebase.start_time.isoformat() if timebase.known else None,
        "multi_day": timebase.multi_day,
        "clock_source": clock_source,
        "clock_text": clock_text,
        "clock_note": clock_note,
        "events": len(events),
        "clips_total": len(clips),
        "clips_vision": vision_count,
        "vision_budget": budget,
        "periods": len(periods),
        "activity_seconds": round(sum(r.active_seconds for r in ordered), 1),
        "scene_changes_s": [round(t, 1) for t in scan.scene_changes[:50]],
        "people": people,
        "distinct_people_observed": synthesis.get("distinct_people"),
        "max_people_at_once": max((r.max_people for r in ordered), default=0),
        "setting": synthesis.get("setting") or "",
        "summary": synthesis.get("summary") or "",
        "timeline": [
            e for e in (synthesis.get("timeline") or []) if isinstance(e, dict)
        ][:30] or vm.fallback_timeline(ordered, timebase),
        "object_events": [str(o) for o in (synthesis.get("object_events") or [])][:15],
        "uncertainties": [str(u) for u in (synthesis.get("uncertainties") or [])][:8],
        "vision_note": vision_note,
        "processing_seconds": round(time.monotonic() - t0, 1),
    }
    ids = _store(
        video_id, case_id, camera_id, timebase,
        narrative, summary_meta, ordered, periods,
    )
    store_report(1.0, "Done")

    result = {
        "video_id": video_id,
        "case_id": case_id,
        "camera_id": camera_id,
        "summary_evidence_id": ids["summary"],
        "evidence_count": 1 + len(ordered) + len(periods),
        "duration_s": round(scan.duration, 1),
        "time_kind": timebase.kind,
        "start_time": summary_meta["start_time"],
        "clock_source": clock_source,
        "clock_note": clock_note,
        "events": len(events),
        "clips": len(clips),
        "clips_described_by_vision": vision_count,
        "periods": len(periods),
        "people_labelled": len(people),
        "distinct_people": summary_meta["distinct_people_observed"],
        "analysis_mode": summary_meta["analysis_mode"],
        "summary": summary_meta["summary"],
        "processing_seconds": round(time.monotonic() - t0, 1),
    }
    if vision_note:
        result["note"] = vision_note
    logger.info(f"Video processed: { {k: v for k, v in result.items() if k != 'summary'} }")
    return result


def _keep_source(video_path: Path, video_id: str, keep: str) -> str:
    """Where the footage can be found later (for looking again and for
    showing frames), or '' if it is not kept."""
    if keep == "reference":
        return str(video_path.resolve())
    if keep != "move" or not settings.video_keep_source:
        return ""
    try:
        settings.video_dir.mkdir(parents=True, exist_ok=True)
        target = settings.video_dir / f"{video_id}{video_path.suffix or '.mp4'}"
        shutil.move(str(video_path), str(target))
        return str(target)
    except OSError as e:
        logger.warning(f"Could not keep the video file ({e}); frames will not be viewable later.")
        return ""


def _store(video_id, case_id, camera_id, timebase: vs.Timebase, narrative,
           summary_meta, records: list[vm.ClipRecord], periods: list[vm.Period]) -> dict:
    """Write everything in one transaction, linking clips in time order."""
    clip_ids = [str(uuid.uuid4()) for _ in records]
    period_ids = [str(uuid.uuid4()) for _ in periods]
    summary_id = str(uuid.uuid4())

    period_of_clip = {}
    for period in periods:
        for idx in period.clip_indices:
            period_of_clip[idx] = period.index

    clip_texts = [r.evidence_text(camera_id, timebase) for r in records]
    period_texts = []
    for p in periods:
        text = f"[{timebase.span(p.start, p.end)}] Camera {camera_id} period summary: {p.summary}"
        if p.people:
            text += f" People: {p.people}"
        if p.open_threads:
            text += " Still in progress at the end: " + "; ".join(p.open_threads)
        period_texts.append(text)

    embeddings = _embed(clip_texts + period_texts + [narrative])

    def emb(i):
        return embeddings[i] if embeddings and i < len(embeddings) else None

    with db.session() as session:
        for i, (record, text) in enumerate(zip(records, clip_texts)):
            db.insert_evidence(
                session,
                id=clip_ids[i],
                type=EvidenceType.VIDEO_FRAME.value,
                source=camera_id,
                timestamp=timebase.moment(record.start),
                confidence_score=0.85 if record.vision else 0.5,
                description=text,
                metadata_={
                    "camera_id": camera_id,
                    "case_id": case_id,
                    "video_id": video_id,
                    "is_video_clip": True,
                    "clip_index": i,
                    "event_index": record.event_index,
                    "events": record.events,
                    "period_index": period_of_clip.get(record.index),
                    "start_s": round(record.start, 1),
                    "end_s": round(record.end, 1),
                    "t_start": timebase.label(record.start),
                    "t_end": timebase.label(record.end),
                    "time_kind": timebase.kind,
                    "end_time": timebase.moment(record.end).isoformat(),
                    "vision_reviewed": record.vision,
                    "headline": record.headline,
                    "observation": record.observation,
                    "people": record.people,
                    "tiles": record.tiles,
                    "roi": record.roi,
                    "max_people": record.max_people,
                    "person_tracks": record.person_tracks,
                    "active_seconds": round(record.active_seconds, 1),
                    "priority": record.priority,
                    "prev_clip_id": clip_ids[i - 1] if i > 0 else None,
                    "next_clip_id": clip_ids[i + 1] if i + 1 < len(clip_ids) else None,
                },
                embedding=emb(i),
            )
        for j, (period, text) in enumerate(zip(periods, period_texts)):
            db.insert_evidence(
                session,
                id=period_ids[j],
                type=EvidenceType.VIDEO_FRAME.value,
                source=camera_id,
                timestamp=timebase.moment(period.start),
                confidence_score=0.8 if period.method == "llm" else 0.5,
                description=text,
                metadata_={
                    "camera_id": camera_id,
                    "case_id": case_id,
                    "video_id": video_id,
                    "is_video_period": True,
                    "period_index": period.index,
                    "start_s": round(period.start, 1),
                    "end_s": round(period.end, 1),
                    "t_start": timebase.label(period.start),
                    "t_end": timebase.label(period.end),
                    "time_kind": timebase.kind,
                    "method": period.method,
                    "clip_count": len(period.clip_indices),
                    "open_threads": period.open_threads,
                    "notable_events": period.notable_events,
                },
                embedding=emb(len(records) + j),
            )
        db.insert_evidence(
            session,
            id=summary_id,
            type=EvidenceType.VIDEO_FRAME.value,
            source=camera_id,
            timestamp=timebase.start_time,
            confidence_score=0.9,
            description=narrative,
            metadata_=summary_meta,
            embedding=emb(len(records) + len(periods)),
        )
    return {"summary": summary_id, "clips": clip_ids, "periods": period_ids}


def _embed(texts: list[str]) -> list | None:
    """Embeddings for the stored descriptions, or None when the optional
    embedding model is not available (retrieval then goes by words, times
    and people)."""
    from detective_ai.ingestion.embeddings import try_embed_texts

    return try_embed_texts(texts)


def ensure_case(case_id: str, title: str, description: str) -> None:
    with db.session() as session:
        if not db.get_case(session, case_id):
            db.insert_case(
                session,
                id=case_id,
                title=title,
                description=description,
                status="evidence_ingested",
                phase="ingestion",
            )


# ── Command line ──────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Analyse a local video file (any length) into case evidence.",
    )
    parser.add_argument("video", help="Path to the video file")
    parser.add_argument("--case-id", default="", help="Case to file it under (default: new)")
    parser.add_argument("--camera-id", default="",
                        help="Camera name (default: the name printed on the picture)")
    parser.add_argument(
        "--start-time", default="",
        help="Clock time the recording starts, ISO format, e.g. 2026-11-09T08:00:00 "
             "(default: read from the on-screen clock; else positions in the video)",
    )
    parser.add_argument(
        "--vision-budget", type=int, default=None,
        help=f"Max vision calls (default {settings.video_vision_max_calls})",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    path = Path(args.video)
    case_id = args.case_id or str(uuid.uuid4())
    start = datetime.fromisoformat(args.start_time) if args.start_time else None

    db.init_db()
    ensure_case(case_id, f"Case - {path.stem}", f"Video '{path.name}' processed locally.")

    def show(stage: str, fraction: float, message: str) -> None:
        print(f"[{fraction * 100:5.1f}%] {stage}: {message}", flush=True)

    result = process_video_file(
        path, args.camera_id, start, case_id=case_id, progress=show,
        vision_budget=args.vision_budget, keep="reference",
    )
    print("\nDone:")
    for key, value in result.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
