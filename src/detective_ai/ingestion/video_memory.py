"""Layer 4 of the long-video pipeline: a memory of the recording at several
levels of detail.

    clips    what happened in each stretch of activity (one vision call each)
    people   who was seen, by appearance, with a label that follows them
             from clip to clip
    periods  a running log, one entry per VIDEO_PERIOD_MINUTES
    account  one description of the whole recording

Each period is written with the previous period's entry and its "open
threads" (what was still in progress when it ended) as input, so the story
stays continuous across hours without any single call having to read the
whole video.

Every LLM step fails soft to a deterministic summary built from what is
already known, so a spent quota degrades detail, never correctness.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime

from detective_ai.config import settings
from detective_ai.ingestion import video_understanding as vu
from detective_ai.ingestion.video_scan import Timebase, format_duration

logger = logging.getLogger(__name__)

_PERIOD_PROMPT = """You maintain the running log of ONE security camera recording.
You receive the story so far (the summary of the previous period), anything
that was still in progress when that period ended, and the clips of activity
in the next period in time order. Some clips were reviewed by a vision model
and describe what people did; people carry labels (P1, P2 ...) given from
their appearance. Other clips were seen only by a motion and person
detector: they give counts, never actions.

Write the log entry for this period. Rules:
- Use only what the clips state. Never invent actions for detector-only clips.
- Keep the people labels. Someone described in consecutive clips with the
  same appearance is the same person.
- Never assert intent, motive, or that a crime occurred.
- Use the time labels exactly as they appear in the clips.

Respond with ONLY a JSON object:
{
  "summary": "<3-6 sentences: what happened in this period, in order, with times>",
  "people": "<who was involved, by label and appearance, and whether they were seen earlier>",
  "notable_events": [{"time": "<time>", "event": "<observed event>"}],
  "open_threads": ["<a fact still in progress at the very end of this period>"]
}
open_threads are observed facts at the end of the period (for example
"P1 still in the aisle, holding a box"), never predictions or questions.
Use [] when nothing is in progress."""

_MAX_PERIOD_INPUT_CHARS = 9000
_MAX_CLIP_CHARS = 900
# A time as the pipeline labels frames: 14:03:22, or 2026-11-09 14:03:22.
_TIME_LABEL_RE = re.compile(r"(?:\d{4}-\d{2}-\d{2} )?\d{1,3}:\d{2}:\d{2}")


@dataclass
class ClipRecord:
    """A clip plus what we know about it, ready to summarise and store."""

    index: int
    start: float
    end: float
    start_time: datetime
    end_time: datetime
    description: str
    vision: bool
    max_people: int
    person_tracks: int
    active_seconds: float
    priority: float
    event_index: int
    # Filled in when the vision model has described the clip.
    observation: dict | None = None
    people: list[str] = field(default_factory=list)  # labels present, e.g. ["P1"]
    # How the clip was shown: the times of the frames used, and the part of
    # the picture they were zoomed onto (fractions of the frame), if any.
    tiles: list[float] = field(default_factory=list)
    roi: list[float] | None = None
    events: int = 1

    @property
    def headline(self) -> str:
        if self.observation and self.observation.get("headline"):
            return str(self.observation["headline"])
        return ""

    def line(self, timebase: Timebase | bool = False) -> str:
        source = "vision" if self.vision else "detector only"
        return f"[{self._span(timebase)}] ({source}) {self.description}"

    def evidence_text(self, camera_id: str, timebase: Timebase | bool = False) -> str:
        return f"[{self._span(timebase)}] Camera {camera_id}: {self.description}"

    def _span(self, timebase: Timebase | bool) -> str:
        if isinstance(timebase, Timebase):
            return timebase.span(self.start, self.end)
        # Older callers pass "multi_day": label from the stored datetimes.
        fmt = "%Y-%m-%d %H:%M:%S" if timebase else "%H:%M:%S"
        return f"{self.start_time.strftime(fmt)}-{self.end_time.strftime(fmt)}"


# ── People ────────────────────────────────────────────────────────────────────


@dataclass
class Person:
    id: str
    look: str
    first_s: float
    last_s: float
    clips: list[int] = field(default_factory=list)
    uncertain_matches: int = 0

    def to_dict(self, timebase: Timebase) -> dict:
        return {
            "id": self.id,
            "look": self.look,
            "first_s": round(self.first_s, 1),
            "last_s": round(self.last_s, 1),
            "first_seen": timebase.label(self.first_s),
            "last_seen": timebase.label(self.last_s),
            "clips": self.clips,
            "uncertain_matches": self.uncertain_matches,
        }


class PeopleRegistry:
    """The people described so far in one recording.

    The vision model sees one clip at a time. It is told who has been seen
    already, by appearance, and asked to reuse a label when someone
    matches. This is re-identification done in words rather than with an
    appearance-embedding network: it needs no GPU, and it keeps the
    uncertainty ("probably the same") instead of forcing a yes or no.
    """

    def __init__(self) -> None:
        self.people: dict[str, Person] = {}

    def __len__(self) -> int:
        return len(self.people)

    def _next_id(self) -> str:
        used = [int(p[1:]) for p in self.people if p[1:].isdigit()]
        return f"P{max(used, default=0) + 1}"

    def prompt_lines(self, timebase: Timebase, limit: int = 6) -> str:
        """The most recently seen people, for the next clip's prompt."""
        recent = sorted(self.people.values(), key=lambda p: -p.last_s)[:limit]
        lines = [
            f"{p.id}: {p.look} (last seen {timebase.label(p.last_s)})"
            for p in sorted(recent, key=lambda p: int(p.id[1:]))
        ]
        hidden = len(self.people) - len(recent)
        if hidden > 0:
            lines.append(f"({hidden} other people were seen earlier; use the next unused "
                         f"number, {self._next_id()}, for anyone not listed)")
        return "\n".join(lines)

    def assign(self, observation: dict, clip_index: int, start: float, end: float,
               timebase: Timebase | None = None) -> list[str]:
        """Settle the labels in one clip's observation and record the people.

        The model's label is kept when it names someone already known;
        anything else (no label, a number out of sequence, a label used
        twice in the clip) becomes the next new person. The observation is
        updated in place. Returns the labels present in the clip.

        When someone was first and last seen is taken from the frame times
        the model quotes for them, falling back to the clip's own span.
        """
        present: list[str] = []
        for person in observation.get("people") or []:
            seen_from, seen_to = start, end
            if timebase is not None:
                moments = [
                    t for t in (
                        timebase.offset_of(m.group(0))
                        for m in _TIME_LABEL_RE.finditer(person.get("does") or "")
                    )
                    if t is not None and start - 1 <= t <= end + 1
                ]
                if moments:
                    seen_from, seen_to = min(moments), max(moments)

            label = person.get("id") or ""
            known = label in self.people and label not in present
            if not known:
                label = self._next_id()
                person["match"] = "new"
                self.people[label] = Person(label, person.get("look") or "",
                                            seen_from, seen_to)
            elif not person.get("match") or person["match"] == "new":
                person["match"] = "same"
            person["id"] = label
            entry = self.people[label]
            entry.last_s = max(entry.last_s, seen_to)
            entry.first_s = min(entry.first_s, seen_from)
            if clip_index not in entry.clips:
                entry.clips.append(clip_index)
            if person.get("match") == "probably same":
                entry.uncertain_matches += 1
            # Keep the fullest description of what they look like.
            if len(person.get("look") or "") > len(entry.look) + 15:
                entry.look = person["look"]
            present.append(label)
        return present

    def to_list(self, timebase: Timebase) -> list[dict]:
        return [
            p.to_dict(timebase)
            for p in sorted(self.people.values(), key=lambda p: int(p.id[1:]))
        ]


# ── Periods ───────────────────────────────────────────────────────────────────


@dataclass
class Period:
    index: int
    start: float
    end: float
    clip_indices: list[int] = field(default_factory=list)
    summary: str = ""
    people: str = ""
    notable_events: list[dict] = field(default_factory=list)
    open_threads: list[str] = field(default_factory=list)
    method: str = "quiet"  # quiet | detector | llm


def plan_periods(duration: float, period_seconds: float) -> list[Period]:
    period_seconds = max(60.0, period_seconds)
    count = max(1, int(-(-duration // period_seconds)))  # ceil
    return [
        Period(index=i, start=i * period_seconds,
               end=min(duration, (i + 1) * period_seconds))
        for i in range(count)
    ]


def assign_clips(periods: list[Period], clips: list[ClipRecord]) -> None:
    if not periods:
        return
    length = periods[0].end - periods[0].start or 1.0
    for clip in clips:
        idx = min(len(periods) - 1, max(0, int(clip.start // length)))
        periods[idx].clip_indices.append(clip.index)


def _as_timebase(start_time: datetime, multi_day: bool) -> Timebase:
    return Timebase(start_time, known=True, multi_day=multi_day)


def detector_period_summary(period: Period, clips: list[ClipRecord],
                            timebase: Timebase | None = None) -> None:
    """Summarise a period without an LLM: detector numbers, plus the
    headline of each clip the vision model did describe."""
    if not clips:
        period.method = "quiet"
        period.summary = "No movement or people detected."
        return

    period.method = "detector"
    active = sum(c.active_seconds for c in clips)
    peak = max(c.max_people for c in clips)
    parts = [
        f"{len(clips)} stretch(es) of activity with about "
        f"{format_duration(active)} of movement in total."
    ]
    if peak:
        parts.append(
            f"The detector saw up to {peak} person(s) at once (an approximate machine count)."
        )
    else:
        parts.append("No person was detected; the movement may be objects, animals or lighting.")
    for clip in [c for c in clips if c.vision][:4]:
        first = clip.headline or clip.description.split(". ")[0].strip()
        when = timebase.label(clip.start) if timebase else clip.start_time.strftime("%H:%M:%S")
        parts.append(f"At {when}: {first[:220].rstrip('.')}.")
        for event in (clip.observation or {}).get("events") or []:
            if len(period.notable_events) < 12 and event.get("what"):
                period.notable_events.append(
                    {"time": event.get("t") or when, "event": event["what"]}
                )
    period.summary = " ".join(parts)


def _period_input(
    period: Period,
    clips: list[ClipRecord],
    previous: Period | None,
    timebase: Timebase,
) -> str:
    lines = [f"Period: {timebase.label(period.start)} to {timebase.label(period.end)}"]
    if previous and previous.summary:
        lines.append(
            f"\nStory so far (previous period, ending "
            f"{timebase.label(previous.end)}): {previous.summary[:700]}"
        )
        if previous.people:
            lines.append(f"People seen so far: {previous.people[:400]}")
        if previous.open_threads:
            lines.append("Still in progress at the end of the previous period:")
            lines.extend(f"- {t}" for t in previous.open_threads[:6])
    else:
        lines.append("\nThis is the start of the recording.")

    reviewed = sum(1 for c in clips if c.vision)
    lines.append(
        f"\nClips in this period ({len(clips)} total, {reviewed} reviewed by the vision model):"
    )

    clip_lines = [c.line(timebase)[:_MAX_CLIP_CHARS] for c in clips]
    if sum(len(x) for x in clip_lines) > _MAX_PERIOD_INPUT_CHARS:
        # Too much to send: keep vision clips in full-ish, fold detector-only
        # clips into one line so the budget goes to the rich evidence.
        vision_lines = [c.line(timebase)[:600] for c in clips if c.vision]
        detector = [c for c in clips if not c.vision]
        clip_lines = vision_lines
        if detector:
            times = ", ".join(timebase.label(c.start) for c in detector[:20])
            more = "" if len(detector) <= 20 else f" and {len(detector) - 20} more"
            clip_lines.append(
                f"(detector only) {len(detector)} further activity clip(s) at {times}{more}; "
                f"up to {max(c.max_people for c in detector)} person(s) at once."
            )
        total, kept = 0, []
        for line in clip_lines:
            if total + len(line) > _MAX_PERIOD_INPUT_CHARS:
                break
            kept.append(line)
            total += len(line)
        clip_lines = kept
    lines.extend(clip_lines)
    return "\n".join(lines)


def summarize_periods(
    periods: list[Period],
    clips: list[ClipRecord],
    start_time: datetime | Timebase,
    multi_day: bool = False,
    use_llm: bool = True,
    progress=None,
) -> dict:
    """Fill in every period's summary, chaining each one's context into the
    next. Returns stats about how the summaries were produced."""
    timebase = (
        start_time if isinstance(start_time, Timebase) else _as_timebase(start_time, multi_day)
    )
    by_index = {c.index: c for c in clips}
    llm_ok = use_llm and vu.is_available()
    stats = {"llm": 0, "detector": 0, "quiet": 0, "quota_exhausted": False}
    previous: Period | None = None
    worth_llm = [p for p in periods if any(by_index[i].vision for i in p.clip_indices)]

    done = 0
    for period in periods:
        period_clips = [by_index[i] for i in period.clip_indices]
        reviewed = any(c.vision for c in period_clips)

        if llm_ok and reviewed:
            try:
                result = vu.chat_json(
                    _PERIOD_PROMPT,
                    _period_input(period, period_clips, previous, timebase),
                    model=settings.video_summary_model,
                    role="summary",
                    max_tokens=1400,
                    what=f"Period summary {period.index + 1}",
                )
            except vu.DailyQuotaError:
                llm_ok = False
                stats["quota_exhausted"] = True
                result = None
            if result and result.get("summary"):
                period.method = "llm"
                period.summary = str(result.get("summary", "")).strip()
                period.people = str(result.get("people", "") or "").strip()
                period.notable_events = [
                    e for e in (result.get("notable_events") or []) if isinstance(e, dict)
                ][:12]
                period.open_threads = [
                    str(t) for t in (result.get("open_threads") or []) if str(t).strip()
                ][:6]
            else:
                detector_period_summary(period, period_clips, timebase)
            done += 1
            if progress:
                progress(
                    0.9 * done / max(1, len(worth_llm)),
                    f"Summarised period {done}/{len(worth_llm)}",
                )
        else:
            detector_period_summary(period, period_clips, timebase)

        stats[period.method] += 1
        # Quiet periods keep the story going: the last real summary carries over.
        if period.method != "quiet" or previous is None:
            previous = period
    return stats


def period_blocks(periods: list[Period], start_time: datetime | Timebase,
                  multi_day: bool = False) -> list[str]:
    """Text blocks for the whole-video synthesis (quiet periods are folded)."""
    timebase = (
        start_time if isinstance(start_time, Timebase) else _as_timebase(start_time, multi_day)
    )
    blocks = []
    for run in fold_quiet(periods):
        first, last = run[0], run[-1]
        span = f"{timebase.label(first.start)} - {timebase.label(last.end)}"
        if first.method == "quiet":
            blocks.append(f"### {span}\nNo movement or people detected.")
            continue
        text = [f"### Period {first.index + 1} ({span})", first.summary]
        if first.people:
            text.append(f"People: {first.people}")
        for event in first.notable_events[:8]:
            text.append(f"- {event.get('time', '?')}: {event.get('event', '')}")
        if first.open_threads:
            text.append("Still in progress at the end: " + "; ".join(first.open_threads))
        blocks.append("\n".join(text))
    return blocks


def clip_blocks(clips: list[ClipRecord], timebase: Timebase,
                char_budget: int = 11000) -> list[str]:
    """Text blocks for synthesising a short recording straight from its clips."""
    blocks, total = [], 0
    per_clip = max(350, char_budget // max(1, len(clips)))
    for clip in clips:
        text = f"### {timebase.span(clip.start, clip.end)}" \
               f"{'' if clip.vision else ' (detector only)'}\n{clip.description[:per_clip]}"
        if total + len(text) > char_budget:
            break
        blocks.append(text)
        total += len(text)
    return blocks


def fold_quiet(periods: list[Period]) -> list[list[Period]]:
    """Group consecutive quiet periods together; others stay single."""
    runs: list[list[Period]] = []
    for period in periods:
        if period.method == "quiet" and runs and runs[-1][0].method == "quiet":
            runs[-1].append(period)
        else:
            runs.append([period])
    return runs


# ── The account of the whole recording ────────────────────────────────────────


def fallback_timeline(clips: list[ClipRecord], timebase: Timebase, limit: int = 30) -> list[dict]:
    """A timeline built from the clips' own timed events, for when the
    reconciliation step did not run."""
    entries: list[tuple[float, str, str]] = []
    for clip in clips:
        if not clip.vision or not clip.observation:
            continue
        events = clip.observation.get("events") or []
        if not events and clip.headline:
            entries.append((clip.start, timebase.label(clip.start), clip.headline))
        for position, event in enumerate(events):
            when = event.get("t") or timebase.label(clip.start)
            entries.append((clip.start + position * 0.01, when, event.get("what", "")))
    entries.sort(key=lambda e: e[0])
    if len(entries) > limit:
        step = len(entries) / limit
        entries = [entries[int(i * step)] for i in range(limit)]
    return [{"time": when, "event": what} for _, when, what in entries if what]


def render_narrative(
    *,
    camera_id: str,
    timebase: Timebase,
    duration: float,
    periods: list[Period],
    clips: list[ClipRecord],
    events: int,
    synthesis: dict | None,
    people: list[dict] | None = None,
    vision_note: str = "",
    scene_changes: list[float] | None = None,
    overview: str = "",
    clock_note: str = "",
) -> str:
    """The account of one recording: the evidence text the agents read."""
    synthesis = synthesis or {}
    people = people or []
    reviewed = sum(1 for c in clips if c.vision)
    active = sum(c.active_seconds for c in clips)
    activity_pct = 100.0 * active / duration if duration else 0.0
    period_len = settings.video_period_minutes * 60

    if timebase.known:
        span = (f"from {timebase.label(0, True)} to {timebase.label(duration, True)}")
    else:
        span = "(start time not known)"
    parts = [
        f"Camera {camera_id} recording: {format_duration(duration)} {span}.",
        timebase.describes + (f" {clock_note}" if clock_note else ""),
        f"Reviewed in layers: motion and person detection over the entire "
        f"recording; {events} stretch(es) of activity grouped into {len(clips)} clip(s); "
        f"{reviewed} clip(s) described by a vision model"
        + (f"; summaries per {format_duration(period_len)} period." if len(periods) > 1 else "."),
        f"Something was moving for about {format_duration(active)} "
        f"({activity_pct:.1f}% of the recording).",
    ]
    setting = synthesis.get("setting") or next(
        (c.observation.get("setting") for c in clips
         if c.observation and c.observation.get("setting")), "",
    )
    if setting:
        parts.append(f"Setting: {setting}")
    elif overview:
        parts.append(f"Scene overview: {overview}")

    parts.append("")
    parts.append("## What the footage shows")
    if not clips:
        parts.append("No movement or people were detected at any point in the recording.")
        if overview and setting:
            parts.append(f"Scene overview: {overview}")
    elif synthesis.get("summary"):
        parts.append(str(synthesis["summary"]))
    elif reviewed:
        parts.append(
            "The consolidation step did not complete, so there is no single "
            "summary. The clip-by-clip observations below are the account."
        )
    else:
        parts.append(
            "Only motion and person detection ran on this recording, so it is known "
            "when something moved but not what happened."
        )

    # ── People ────────────────────────────────────────────────────────────
    count = synthesis.get("distinct_people")
    if clips:
        parts.append("")
        parts.append("## People")
    if isinstance(count, int):
        parts.append(
            f"- {count} person(s) are the subject of this recording, that is, "
            f"clearly visible and doing something."
        )
        if synthesis.get("background_people"):
            parts.append(
                f"- Background: {synthesis['background_people']}. Bystanders are "
                f"NOT part of the subject count above."
            )
        if synthesis.get("people_reasoning"):
            parts.append(f"- Basis for this count: {synthesis['people_reasoning']}")
        for person in synthesis.get("people") or []:
            if not isinstance(person, dict):
                continue
            bits = [str(person[k]) for k in ("appearance",) if person.get(k)]
            seen = " to ".join(
                str(person[k]) for k in ("first_seen", "last_seen") if person.get(k)
            )
            if seen:
                bits.append(f"seen {seen}")
            if person.get("actions"):
                bits.append(str(person["actions"]))
            parts.append(f"- {person.get('label', 'Person')}: {'; '.join(bits)}")
    elif people:
        parts.append(
            f"- {len(people)} person label(s) were given clip by clip from appearance. "
            f"The consolidation step did not complete, so two labels may be the same "
            f"person: treat this as an upper bound on distinct people."
        )
        for person in people[:20]:
            parts.append(
                f"- {person['id']}: {person['look']}; seen {person['first_seen']} "
                f"to {person['last_seen']}"
            )
    elif clips:
        peak = max(c.max_people for c in clips)
        if peak:
            parts.append(
                f"- No consolidated head count is available. The detector saw at most "
                f"{peak} person(s) at the same moment; that is a machine estimate, "
                f"not a count of distinct people across the recording."
            )
        else:
            parts.append(
                "- The person detector did not find anyone. People who are small, "
                "partly hidden or poorly lit can still be missed."
            )

    timeline = [e for e in (synthesis.get("timeline") or []) if isinstance(e, dict)]
    if not timeline:
        timeline = fallback_timeline(clips, timebase)
    if timeline:
        parts.append("")
        parts.append("## Timeline of observed events")
        for entry in timeline[:30]:
            parts.append(f"- {entry.get('time', '?')}: {entry.get('event', '')}")

    objects = synthesis.get("object_events") or []
    if objects:
        parts.append("")
        parts.append("## Object handling observed")
        parts.extend(f"- {event}" for event in objects[:15])

    if len(periods) > 1 and clips:
        parts.append("")
        parts.append("## Period by period")
        for run in fold_quiet(periods):
            first, last = run[0], run[-1]
            parts.append(
                f"- {timebase.label(first.start)}-{timebase.label(last.end)}: "
                f"{first.summary[:600]}"
            )
            if first.open_threads:
                parts.append(f"  Still in progress at {timebase.label(first.end)}: "
                             + "; ".join(first.open_threads[:4]))
    elif clips and not synthesis.get("summary"):
        parts.append("")
        parts.append("## Clip-by-clip observations")
        for clip in clips[:40]:
            parts.append(f"- {clip.line(timebase)[:700]}")

    if scene_changes:
        shown = ", ".join(timebase.label(t) for t in scene_changes[:10])
        parts.append("")
        parts.append(
            f"Sudden whole-picture changes (lighting switched or camera moved) at: {shown}."
        )

    parts.append("")
    parts.append("## Limitations of this analysis")
    parts.append(
        "- Stretches without movement were checked only by a person detector every "
        f"{settings.video_idle_detect_seconds:.0f}s, so someone motionless between "
        "checks may be missed."
    )
    if clips and reviewed == 0:
        parts.append(
            "- No clip was described by the vision model, so this account rests on "
            "motion and person detection only: nothing is known about what anyone did."
        )
    elif reviewed < len(clips):
        parts.append(
            f"- Only {reviewed} of {len(clips)} activity clips were described by the "
            f"vision model (free-tier budget). The rest have detector counts only: "
            f"nothing is known about what people did in them."
        )
    if vision_note:
        parts.append(f"- {vision_note}")
    parts.append(
        "- The vision model saw a sample of frames from each clip, not every frame: "
        "something that happened between two sampled frames can be missed."
    )
    parts.append(
        "- Descriptions report what is visible. They do NOT identify anyone: person "
        "labels (P1, P2 ...) carry no identity, and observed actions do not establish "
        "intent or that an offence occurred."
    )
    parts.append(
        "- Detector person counts are approximate machine estimates, not the number "
        "of distinct people."
    )
    for item in (synthesis.get("uncertainties") or [])[:8]:
        parts.append(f"- {item}")
    if timebase.known:
        parts.append(
            "- Clock times are only as accurate as the recording start time they are "
            "counted from."
        )
    else:
        parts.append(
            "- Times are positions in the video. Without the recording's real start "
            "time they cannot be matched against access logs or statements."
        )
    return "\n".join(parts)
