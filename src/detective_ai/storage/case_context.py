"""The evidence of a case, as the reasoning stages see it.

A long recording is stored as a small memory hierarchy (one account,
period summaries, and many clips). No model can be shown all of it, and
none should be: Groq's free tier caps a request at a few thousand tokens.
So every stage gets a bounded view:

* an index of the whole recording, one line per clip, so nothing that
  happened is invisible;
* the full description of the moments that matter (for a question: the
  clips that match it, each with the clip before and after; for an
  investigation: the most significant clips);
* the account of the recording and who was seen in it.

Every item carries a short reference (V1-C7 = clip 7 of video 1, L3 = the
third access-log entry, W1 = the first witness statement). The reasoning
agents cite those references, which is what lets a claim in the report be
traced back to the evidence it rests on.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from sqlalchemy.orm import Session

from detective_ai.storage.database import AccessLogRow, EvidenceRow, WitnessStatementRow

logger = logging.getLogger(__name__)


# ── Loading ───────────────────────────────────────────────────────────────────


def case_evidence_rows(session: Session, case_id: str) -> list[EvidenceRow]:
    """Evidence filed under `case_id`; if none, only *untagged* evidence
    (never another case's)."""
    rows = session.query(EvidenceRow).all()
    tagged = [r for r in rows if (r.metadata_ or {}).get("case_id") == case_id]
    if tagged:
        return tagged
    untagged = [r for r in rows if not (r.metadata_ or {}).get("case_id")]
    if untagged:
        logger.warning(
            f"Case {case_id}: no case-tagged evidence; using {len(untagged)} untagged item(s)."
        )
    return untagged


def _meta(row) -> dict:
    return row.metadata_ or {}


@dataclass
class VideoMemory:
    """Everything stored for one ingested video."""

    video_id: str | None
    camera_id: str = ""
    summary: EvidenceRow | None = None
    periods: list[EvidenceRow] = field(default_factory=list)
    clips: list[EvidenceRow] = field(default_factory=list)
    legacy_segments: list[EvidenceRow] = field(default_factory=list)
    ref: str = "V1"

    @property
    def meta(self) -> dict:
        return _meta(self.summary) if self.summary is not None else {}

    @property
    def time_kind(self) -> str:
        kind = self.meta.get("time_kind")
        if kind:
            return str(kind)
        return str(_meta(self.clips[0]).get("time_kind") or "clock") if self.clips else "clock"

    @property
    def duration(self) -> float:
        if self.meta.get("duration_s"):
            return float(self.meta["duration_s"])
        ends = [float(_meta(c).get("end_s") or 0) for c in self.clips]
        ends += [float(_meta(s).get("segment_end_s") or 0) for s in self.legacy_segments]
        return max(ends, default=0.0)

    @property
    def source_path(self) -> str:
        return str(self.meta.get("source_path") or "")

    def has_footage(self) -> bool:
        path = self.source_path
        return bool(path) and Path(path).exists()


def group_videos(rows: list) -> list[VideoMemory]:
    """Organise video evidence rows by the video they came from.

    Rows from the earlier window-based pipeline (no video_id) are kept in a
    single legacy group so old cases still work.
    """
    videos: dict[str | None, VideoMemory] = {}

    def memory(row) -> VideoMemory:
        key = _meta(row).get("video_id")
        if key not in videos:
            videos[key] = VideoMemory(video_id=key, camera_id=str(row.source or ""))
        return videos[key]

    for row in rows:
        meta = _meta(row)
        if meta.get("is_video_summary"):
            memory(row).summary = row
        elif meta.get("is_video_period"):
            memory(row).periods.append(row)
        elif meta.get("is_video_clip"):
            memory(row).clips.append(row)
        elif meta.get("is_video_segment"):
            memory(row).legacy_segments.append(row)

    for mem in videos.values():
        mem.periods.sort(key=lambda r: _meta(r).get("period_index", 0))
        mem.clips.sort(key=lambda r: (_meta(r).get("clip_index", 0), r.timestamp))
        mem.legacy_segments.sort(key=lambda r: _meta(r).get("segment_index", 0))
    ordered = sorted(
        videos.values(),
        key=lambda m: m.summary.timestamp if m.summary is not None else datetime.min,
    )
    for number, mem in enumerate(ordered, start=1):
        mem.ref = f"V{number}"
    return ordered


# ── Reading a clip row ────────────────────────────────────────────────────────

_PREFIX_RE = re.compile(r"^\[[^\]]*\]\s*Camera [^:]{0,60}:\s*")
_MARKUP_RE = re.compile(r"\*\*|__|^#+\s*", re.M)
_LIST_MARK_RE = re.compile(r"^\s*(?:\d+[.)]|[-*\u2022])\s+", re.M)
# An upper-case list label with at most a token after it: "SUBJECTS: 0."
_BARE_LABEL_RE = re.compile(r"[A-Z][A-Z /&-]{2,30}:\s*\S{0,12}")


def clip_body(row) -> str:
    """A clip's description without its "[time] Camera X:" prefix."""
    return _PREFIX_RE.sub("", row.description or "", count=1)


def clip_span_label(row) -> str:
    meta = _meta(row)
    if meta.get("t_start") and meta.get("t_end"):
        return f"{meta['t_start']}-{meta['t_end']}"
    start = row.timestamp.strftime("%H:%M:%S")
    try:
        end = datetime.fromisoformat(meta["end_time"]).strftime("%H:%M:%S")
    except (KeyError, TypeError, ValueError):
        # A time window stored by the earlier pipeline: its length is known.
        try:
            length = float(meta["segment_end_s"]) - float(meta["segment_start_s"])
            end = (row.timestamp + timedelta(seconds=max(0.0, length))).strftime("%H:%M:%S")
        except (KeyError, TypeError, ValueError):
            return start
    return f"{start}-{end}"


def clip_headline(row) -> str:
    meta = _meta(row)
    if meta.get("headline"):
        return str(meta["headline"])
    body = clip_body(row)
    if not meta.get("vision_reviewed", True):
        people = meta.get("max_people") or 0
        active = meta.get("active_seconds")
        bits = ["movement" + (f" for about {active:.0f}s" if active else "")]
        bits.append(f"up to {people} person(s) detected" if people else "no person detected")
        return "(detector only) " + ", ".join(bits)
    # Descriptions stored by the earlier pipeline are numbered, marked-up
    # lists ("1. **SUBJECTS:** 0. No people ..."): read them as plain text.
    plain = " ".join(_LIST_MARK_RE.sub("", _MARKUP_RE.sub("", body)).split())
    first = re.split(r"(?<=[.!?])\s", plain, maxsplit=1)[0]
    if _BARE_LABEL_RE.fullmatch(first) and len(plain) > len(first):
        first = _clip(plain, 160)  # "SUBJECTS: 0." is a list label, not a sentence
    return first[:200]


def clip_ref(mem: VideoMemory, row) -> str:
    return f"{mem.ref}-C{int(_meta(row).get('clip_index', 0)) + 1}"


def segment_ref(mem: VideoMemory, row) -> str:
    """Reference for a time window stored by the earlier, window-based
    pipeline (S for segment), so that old cases can still be cited."""
    return f"{mem.ref}-S{int(_meta(row).get('segment_index', 0)) + 1}"


# ── Understanding the question ────────────────────────────────────────────────

_STOPWORDS = {
    "the", "and", "was", "were", "what", "when", "where", "who", "why", "how",
    "did", "does", "do", "is", "are", "a", "an", "of", "in", "on", "at", "to",
    "for", "with", "this", "that", "there", "any", "anyone", "someone", "video",
    "camera", "footage", "happen", "happened", "happening", "show", "shows", "see",
    "seen", "can", "you", "me", "tell", "about", "from", "after", "before", "then",
}
_TIME_RE = re.compile(
    r"\b(\d{1,2}):(\d{2})(?::(\d{2}))?(?:\s*([ap])\.?m\.?(?![a-z]))?", re.IGNORECASE
)
_HOUR_RE = re.compile(r"\b(\d{1,2})\s*([ap])\.?m\.?(?![a-z])", re.IGNORECASE)

_WORD_NUMBERS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "forty-five": 45,
    "fifty": 50, "sixty": 60, "ninety": 90,
    "half a": 0.5, "half an": 0.5, "a couple of": 2, "couple of": 2, "a few": 3, "few": 3,
}
# Longest first, so that "half an" is not read as "half a" and "an" as "a".
_NUMBER = r"(\d+(?:\.\d+)?|" + "|".join(
    re.escape(word) for word in sorted(_WORD_NUMBERS, key=len, reverse=True)
) + r")"
_UNIT = r"(seconds?|secs?|minutes?|mins?|hours?|hrs?)"
_FIRST_RE = re.compile(rf"\b(?:first|opening|initial)\s+{_NUMBER}?\s*{_UNIT}\b", re.I)
_LAST_RE = re.compile(rf"\b(?:last|final|closing)\s+{_NUMBER}?\s*{_UNIT}\b", re.I)
_BETWEEN_RE = re.compile(
    rf"\b(?:between|from)\s+{_NUMBER}\s*{_UNIT}?\s*(?:and|to|-)\s*{_NUMBER}\s*{_UNIT}\b", re.I
)
_AFTER_RE = re.compile(rf"\bafter\s+(?:the\s+first\s+)?{_NUMBER}\s*{_UNIT}\b", re.I)
_BEFORE_RE = re.compile(rf"\b(?:before|within|in\s+under)\s+{_NUMBER}\s*{_UNIT}\b", re.I)
_AT_RE = re.compile(
    rf"\b(?:at|around|about|near)\s+(?:the\s+)?{_NUMBER}[\s-]*{_UNIT}\b"
    rf"|\b{_NUMBER}[\s-]*{_UNIT}\s+(?:in\b|into\b|mark\b)"
    rf"|\b(?:minute|min)\s+(\d+)\b", re.I
)
_PERSON_RE = re.compile(r"\b[Pp](\d{1,3})\b")


def _stem(word: str) -> str:
    """A rough stem, so that "carried", "carries" and "carrying" count as
    the same word when a question is matched against a description. The
    result need not be a word ("leaves" and "leaving" both give "leav")."""
    cut = ""
    if word.endswith(("sses", "xes", "zes", "ches", "shes")):
        word = word[:-2]
    elif word.endswith(("ies", "ied")) and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("ing") and len(word) > 5:
        word, cut = word[:-3], "ing"
    elif word.endswith("ed") and len(word) > 4:
        word, cut = word[:-2], "ed"
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3:
        word = word[:-1]
    if cut and len(word) > 3 and word[-1] == word[-2] and word[-1] not in "aeiouls":
        word = word[:-1]  # "sitt(ing)" -> "sit", "stopp(ed)" -> "stop"
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    return word


def _words(text: str) -> set[str]:
    """The words of a text that can tell one clip from another: stemmed,
    without the commonest words, and with every number kept (in "crate 57"
    or "bay 3" the number is the whole point)."""
    words = set()
    for word in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if word.isdigit():
            words.add(word)
        elif len(word) > 2 and word not in _STOPWORDS:
            words.add(_stem(word))
    return words


def _amount(number: str | None, unit: str) -> float:
    """'5', 'minutes' -> 300.0 seconds."""
    text = " ".join((number or "1").lower().split())
    value = _WORD_NUMBERS.get(text)
    if value is None:
        try:
            value = float(text)
        except ValueError:
            value = 1.0
    unit = unit.lower()
    scale = 3600 if unit.startswith("h") else 60 if unit.startswith("m") else 1
    return float(value) * scale


def question_time_ranges(question: str) -> list[tuple[int, int]]:
    """Clock times mentioned in a question, as (start, end) seconds of day.

    "14:05" or "2:05 pm" -> that minute (±30 s); "14:05:10" -> ±30 s;
    "3pm" -> that hour.
    """
    ranges: list[tuple[int, int]] = []
    for h, m, s, ampm in _TIME_RE.findall(question):
        hour, minute, second = int(h), int(m), int(s or 0)
        if ampm:
            hour = hour % 12 + (12 if ampm.lower() == "p" else 0)
        if hour < 24 and minute < 60:
            t = hour * 3600 + minute * 60 + second
            ranges.append((t - 30, t + 30) if s else (t - 30, t + 89))
    stripped = _TIME_RE.sub(" ", question)
    for h, ampm in _HOUR_RE.findall(stripped):
        hour = int(h) % 12 + (12 if ampm.lower() == "p" else 0)
        ranges.append((hour * 3600, hour * 3600 + 3599))
    return ranges


def question_offset_ranges(
    question: str, duration: float, time_kind: str = "clock"
) -> list[tuple[float, float]]:
    """Stretches of a recording a question points at, as seconds from its
    start: "the first 10 minutes", "5 minutes in", "after 20 minutes",
    "between 10 and 15 minutes", "the last minute".

    When the recording has no known clock time, a bare "1:30" or "0:45:10"
    is a position in the video too.
    """
    duration = max(0.0, float(duration or 0))
    out: list[tuple[float, float]] = []
    text = question or ""

    def clamp(start: float, end: float) -> tuple[float, float]:
        start, end = max(0.0, start), max(0.0, end)
        # A stretch that begins after the recording has ended is left as
        # asked, so that the answer can say the recording does not cover it.
        if duration > 0 and start <= duration:
            end = min(end, duration)
        return start, end

    for m in _BETWEEN_RE.finditer(text):
        unit = m.group(4)
        out.append(clamp(_amount(m.group(1), m.group(2) or unit), _amount(m.group(3), unit)))
    text = _BETWEEN_RE.sub(" ", text)
    for m in _FIRST_RE.finditer(text):
        out.append(clamp(0.0, _amount(m.group(1), m.group(2))))
    for m in _LAST_RE.finditer(text):
        if duration > 0:
            out.append(clamp(duration - _amount(m.group(1), m.group(2)), duration))
    text = _LAST_RE.sub(" ", _FIRST_RE.sub(" ", text))
    for m in _AFTER_RE.finditer(text):
        start = _amount(m.group(1), m.group(2))
        out.append(clamp(start, start + max(180.0, 0.1 * duration)))
    for m in _BEFORE_RE.finditer(text):
        end = _amount(m.group(1), m.group(2))
        out.append(clamp(max(0.0, end - max(180.0, 0.1 * duration)), end))
    text = _BEFORE_RE.sub(" ", _AFTER_RE.sub(" ", text))
    for m in _AT_RE.finditer(text):
        if m.group(5):
            moment = float(m.group(5)) * 60
        elif m.group(1) is not None or m.group(2):
            moment = _amount(m.group(1), m.group(2))
        else:
            moment = _amount(m.group(3), m.group(4))
        out.append(clamp(moment - 30, moment + 60))

    if time_kind == "video":
        for h, m, s, _ampm in _TIME_RE.findall(question or ""):
            first, second = int(h), int(m)
            if s:
                moment = first * 3600 + second * 60 + int(s)
            else:
                # "1:30" is a minute and a half in. In a recording over an
                # hour long it can also mean an hour and a half in: both
                # moments are offered, and the answer can say which it used.
                moment = first * 60 + second
                as_hours = first * 3600 + second * 60
                if duration >= 3600 and as_hours <= duration and as_hours != moment:
                    out.append(clamp(as_hours - 20, as_hours + 40))
            out.append(clamp(moment - 20, moment + 40))

    if re.search(r"\b(halfway|half way|middle of)\b", question or "", re.I) and duration > 0:
        out.append((duration * 0.4, duration * 0.6))
    return [r for r in out if r[1] >= r[0]]


def _seconds_of_day(moment: datetime) -> int:
    return moment.hour * 3600 + moment.minute * 60 + moment.second


def _clip_span(row) -> tuple[int, int]:
    start = _seconds_of_day(row.timestamp)
    end_iso = _meta(row).get("end_time")
    try:
        end = _seconds_of_day(datetime.fromisoformat(end_iso)) if end_iso else start
    except ValueError:
        end = start
    return start, end


def _overlaps(span: tuple[float, float], window: tuple[float, float]) -> bool:
    start, end = span
    if end < start:  # crosses midnight
        return _overlaps((start, 86399), window) or _overlaps((0, end), window)
    return start <= window[1] and end >= window[0]


def _clip_offsets(row) -> tuple[float, float] | None:
    meta = _meta(row)
    if meta.get("start_s") is None or meta.get("end_s") is None:
        return None
    return float(meta["start_s"]), float(meta["end_s"])


def _cosine(a, b) -> float:
    try:
        import numpy as np

        va, vb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        norm = np.linalg.norm(va) * np.linalg.norm(vb)
        return float(va @ vb / norm) if norm else 0.0
    except Exception:
        return 0.0


def _question_embedding(question: str):
    """The question as a vector, or None when no embedding model is
    available: clips are then ranked by words, times and people."""
    try:
        from detective_ai.ingestion.embeddings import try_embed_text

        return try_embed_text(question)
    except Exception as e:
        logger.debug(f"Question embedding unavailable: {e}")
        return None


def clip_in_time(row, clock_windows, offset_windows) -> bool:
    """Whether a clip falls in a time the question named."""
    meta = _meta(row)
    if offset_windows:
        span = _clip_offsets(row)
        if span and any(_overlaps(span, w) for w in offset_windows):
            return True
    if clock_windows and meta.get("time_kind", "clock") != "video":
        if any(_overlaps(_clip_span(row), w) for w in clock_windows):
            return True
    return False


def rank_clips(
    question: str,
    clips: list,
    top_k: int = 6,
    question_embedding=None,
    offset_windows: list[tuple[float, float]] | None = None,
) -> list:
    """The clips most relevant to a question.

    Combines semantic similarity (when embeddings exist), keyword overlap,
    any time named in the question (a clock time, or a position in the
    video), a person label (P2), and words like "start" or "end".
    """
    if not clips:
        return []
    q_words = _words(question)
    clock_windows = question_time_ranges(question)
    offset_windows = offset_windows or []
    lowered = question.lower()
    wants_start = bool(re.search(r"\b(beginning|start|first|earliest)\b", lowered))
    wants_end = bool(re.search(r"\b(end|last|final|latest)\b", lowered))
    asked_people = {f"P{int(n)}" for n in _PERSON_RE.findall(question)}

    scored = []
    for position, row in enumerate(clips):
        meta = _meta(row)
        score = 0.0
        if question_embedding is not None and row.embedding is not None:
            score += 0.6 * max(0.0, _cosine(question_embedding, row.embedding))
        if q_words:
            score += 0.4 * len(q_words & _words(row.description)) / len(q_words)
        if clip_in_time(row, clock_windows, offset_windows):
            score += 1.0
        if asked_people and asked_people & set(meta.get("people") or []):
            score += 0.8
        if wants_start and position < 2:
            score += 0.5 if position == 0 else 0.25
        if wants_end and position >= len(clips) - 2:
            score += 0.5 if position == len(clips) - 1 else 0.25
        score += 0.1 if meta.get("vision_reviewed") else 0.0
        score += 0.02 * float(meta.get("priority") or 0.0)
        scored.append((score, position, row))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [row for _, _, row in scored[:top_k]]


def with_neighbours(hits: list, clips: list, radius: int = 1) -> list[tuple]:
    """Hits plus the clips around them, in time order, each labelled
    'match', 'before' or 'after'."""
    position = {row.id: i for i, row in enumerate(clips)}
    labels: dict[int, str] = {}
    for hit in hits:
        i = position.get(hit.id)
        if i is None:
            continue
        labels[i] = "match"
        for step in range(1, radius + 1):
            if i - step >= 0:
                labels.setdefault(i - step, "before")
            if i + step < len(clips):
                labels.setdefault(i + step, "after")
    return [(clips[i], labels[i]) for i in sorted(labels)]


# ── Building what a model is shown ────────────────────────────────────────────


def _clip(text: str, limit: int) -> str:
    text = text or ""
    return text if len(text) <= limit else text[: max(0, limit - 3)].rstrip() + "..."


def _fmt_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def _offset_label(mem: VideoMemory, offset: float) -> str:
    """A position in a video, named the way that video's evidence names times."""
    meta = mem.meta
    if mem.time_kind != "video" and meta.get("start_time"):
        try:
            moment = datetime.fromisoformat(meta["start_time"]) + timedelta(seconds=offset)
            fmt = "%Y-%m-%d %H:%M:%S" if meta.get("multi_day") else "%H:%M:%S"
            return moment.strftime(fmt)
        except ValueError:
            pass
    seconds = int(max(0, offset))
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def _coverage(mem: VideoMemory) -> str:
    """How long a recording is and how much of it had anything moving.

    This is what makes "nothing happened for the rest of the recording" a
    statement that can be cited and checked: the clips only say what
    happened when something moved, the recording as a whole says that
    nothing moved the rest of the time.
    """
    if not mem.duration:
        return ""
    text = f"Recording of {_fmt_duration(mem.duration)}"
    active = mem.meta.get("activity_seconds")
    if active is not None and mem.clips:
        share = 100.0 * float(active) / max(1.0, mem.duration)
        text += (
            f"; movement was detected in {_fmt_duration(active)} of it ({share:.1f}%), cut "
            f"into {len(mem.clips)} clip(s); nothing moved the rest of the time"
        )
    elif active is not None:
        text += "; no movement was detected anywhere in it"
    return text + ". "


def _video_header(mem: VideoMemory, summary_chars: int) -> list[str]:
    """What the recording is, what it shows overall, and who is in it."""
    meta = mem.meta
    lines = [f"## Video {mem.ref}: camera {mem.camera_id or 'unknown'}"]
    facts = []
    if meta.get("duration_s"):
        facts.append(f"length {_fmt_duration(meta['duration_s'])}")
    if mem.time_kind == "video":
        facts.append(
            "start time unknown, so times are positions in the video (HH:MM:SS from "
            "its first frame)"
        )
    elif meta.get("start_time"):
        start = str(meta["start_time"]).replace("T", " ")
        facts.append(f"starts {start} (clock times; source: {meta.get('clock_source', 'upload')})")
    if meta.get("clips_total") is not None:
        facts.append(
            f"{meta['clips_total']} activity clip(s), {meta.get('clips_vision', 0)} "
            f"described by the vision model"
        )
    if meta.get("activity_seconds") is not None and meta.get("duration_s"):
        share = 100.0 * float(meta["activity_seconds"]) / max(1.0, float(meta["duration_s"]))
        facts.append(
            f"movement for {_fmt_duration(meta['activity_seconds'])} ({share:.1f}% of it)"
        )
    if facts:
        lines.append("; ".join(facts) + ".")
    if meta.get("clock_note"):
        # Where the times come from, or what the on-screen clock showed when
        # it could not be trusted: the only clue to the time of day then.
        lines.append(f"About its clock: {_clip(str(meta['clock_note']), 420)}")

    if meta.get("summary"):
        if meta.get("setting"):
            lines.append(f"Setting: {meta['setting']}")
        lines.append(f"Overall: {_clip(str(meta['summary']), summary_chars)}")
        count = meta.get("distinct_people_observed")
        if isinstance(count, int):
            lines.append(f"Distinct people who are the subject of the footage: {count}.")
    elif mem.summary is not None:
        # Recordings stored before the account was kept in pieces.
        lines.append(_clip(mem.summary.description, summary_chars + 600))

    people = meta.get("people") or []
    if people:
        lines.append("People (labels given from appearance; a label is not an identity):")
        for person in people[:12]:
            lines.append(
                f"- {person.get('id')}: {person.get('look')}; seen "
                f"{person.get('first_seen')} to {person.get('last_seen')}"
            )
        if len(people) > 12:
            lines.append(f"- ...and {len(people) - 12} more.")
    if meta.get("vision_note"):
        lines.append(f"Note: {meta['vision_note']}")
    return lines


@dataclass
class _IndexEntry:
    row: object
    row_id: str
    line: str
    vision: bool
    priority: float
    people: int


def _index_lines(mem: VideoMemory, char_budget: int, keep: set | None = None) -> list[str]:
    """One line per clip, in time order, within a size budget.

    If the recording has more clips than fit, runs of clips that only the
    detector saw are folded into a single line, then the least significant
    described clips are dropped (never one whose id is in `keep`).
    """
    keep = keep or set()
    entries = []
    for row in mem.clips:
        meta = _meta(row)
        entries.append(_IndexEntry(
            row=row,
            row_id=str(row.id),
            line=f"[{clip_ref(mem, row)} {clip_span_label(row)}] "
                 f"{_clip(clip_headline(row), 170)}",
            vision=bool(meta.get("vision_reviewed")),
            priority=float(meta.get("priority") or 0.0),
            people=int(meta.get("max_people") or 0),
        ))

    def render(fold: bool) -> list[str]:
        out: list[str] = []
        run: list[_IndexEntry] = []

        def close_run() -> None:
            if not run:
                return
            if len(run) <= 2:
                out.extend(e.line for e in run)
            else:
                first, last = run[0].row, run[-1].row
                out.append(
                    f"[{clip_ref(mem, first)}..{clip_ref(mem, last).split('-')[-1]} "
                    f"{clip_span_label(first).split('-')[0]}-"
                    f"{clip_span_label(last).split('-')[-1]}] (detector only) "
                    f"{len(run)} clips of movement, up to "
                    f"{max(e.people for e in run)} person(s) detected"
                )
            run.clear()

        for entry in entries:
            if fold and not entry.vision and entry.row_id not in keep:
                run.append(entry)
            else:
                close_run()
                out.append(entry.line)
        close_run()
        return out

    lines = render(fold=False)
    if sum(len(x) + 1 for x in lines) <= char_budget:
        return lines
    lines = render(fold=True)
    if sum(len(x) + 1 for x in lines) <= char_budget:
        return lines
    # Still too long: keep the most significant described clips.
    ranked = sorted(
        (e for e in entries if e.vision or e.row_id in keep),
        key=lambda e: (e.row_id not in keep, -e.priority),
    )
    chosen: set[str] = set()
    used = 0
    for entry in ranked:
        if used + len(entry.line) + 1 > char_budget * 0.9:
            break
        chosen.add(entry.row_id)
        used += len(entry.line) + 1
    kept = [e for e in entries if e.row_id in chosen]
    lines = [e.line for e in kept]
    lines.append(f"(index shortened: {len(entries) - len(kept)} of {len(entries)} clips "
                 f"are not listed)")
    return lines


def _periods_block(periods: list, keep: set[int] | None, per_period: int) -> list[str]:
    lines = []
    for row in periods:
        meta = _meta(row)
        if keep is not None and meta.get("period_index") not in keep:
            continue
        if meta.get("method") == "quiet":
            continue
        lines.append(f"- {_clip(row.description, per_period)}")
    return lines


def _quiet_note(mem: VideoMemory, windows: list[tuple[float, float]]) -> str:
    """When a question names a time in which nothing was recorded, say so,
    and say what the nearest activity was."""
    spans = [(s, row) for row in mem.clips if (s := _clip_offsets(row))]
    notes: list[str] = []
    for start, end in windows[:2]:
        if mem.duration and start > mem.duration:
            text = (
                f"That time is outside this recording, which runs from "
                f"{_offset_label(mem, 0)} to {_offset_label(mem, mem.duration)}."
            )
            if text not in notes:
                notes.append(text)
            continue
        if not spans or any(_overlaps(span, (start, end)) for span, _ in spans):
            continue
        before = [(span, row) for span, row in spans if span[1] < start]
        after = [(span, row) for span, row in spans if span[0] > end]
        text = (
            f"No movement was recorded between {_offset_label(mem, start)} and "
            f"{_offset_label(mem, end)}."
        )
        if before:
            row = before[-1][1]
            text += f" The last activity before it was {clip_ref(mem, row)} " \
                    f"({clip_span_label(row)})."
        if after:
            row = after[0][1]
            text += f" The next activity after it was {clip_ref(mem, row)} " \
                    f"({clip_span_label(row)})."
        notes.append(text)
    return " ".join(notes)


def _clock_to_offsets(mem: VideoMemory, windows: list[tuple[int, int]]) -> list[tuple[float, float]]:
    """Clock-time windows (seconds of day) as positions in this recording."""
    meta = mem.meta
    if mem.time_kind == "video" or not meta.get("start_time") or not windows:
        return []
    try:
        start = datetime.fromisoformat(meta["start_time"])
    except ValueError:
        return []
    base = _seconds_of_day(start)
    out = []
    for lo, hi in windows:
        a, b = lo - base, hi - base
        if b < 0:  # before the recording began: the next day's, if it runs that long
            a, b = a + 86400, b + 86400
        # A time the recording does not reach is kept (it lies past the
        # end), so that the answer can say so.
        out.append((max(0.0, float(a)), float(b)))
    return out


# A clip shown in detail gets at least this many characters: enough for who
# was there and what they did.
_MIN_CLIP_CHARS = 260


@dataclass
class QuestionContext:
    text: str
    # (video ref, clip row) of the clips offered in detail, best match first
    hits: list[tuple[VideoMemory, object]] = field(default_factory=list)


def build_question_context(
    rows: list,
    question: str,
    top_k: int = 5,
    char_budget: int = 14000,
) -> QuestionContext:
    """Video evidence for one question: what each recording is, an index of
    everything in it, and the moments relevant to the question in detail."""
    memories = group_videos(rows)
    if not memories:
        return QuestionContext("")
    q_emb = _question_embedding(question) if any(m.clips for m in memories) else None
    share = max(3000, char_budget // len(memories))
    clock_windows = question_time_ranges(question)

    sections: list[str] = []
    all_hits: list[tuple[VideoMemory, object]] = []
    for mem in memories:
        part = _video_header(mem, summary_chars=min(900, int(share * 0.12)))

        if mem.clips:
            offset_windows = question_offset_ranges(question, mem.duration, mem.time_kind)
            hits = rank_clips(question, mem.clips, top_k=top_k, question_embedding=q_emb,
                              offset_windows=offset_windows)
            all_hits.extend((mem, row) for row in hits)

            # As many of the matches as can be shown properly, best first,
            # each with the clip before and after it. On a small budget
            # that is fewer moments in readable detail, not all of them cut
            # to a few words: the index below still lists everything else.
            detail_budget = int(share * 0.42)
            shown = len(hits)
            around = with_neighbours(hits, mem.clips)
            while shown > 1 and len(around) * _MIN_CLIP_CHARS > detail_budget:
                shown -= 1
                around = with_neighbours(hits[:shown], mem.clips)
            if hits and len(around) * _MIN_CLIP_CHARS > detail_budget:
                around = [(hits[0], "match")]

            quiet = _quiet_note(
                mem, offset_windows or _clock_to_offsets(mem, clock_windows)
            )
            if quiet:
                part.append(f"\nAbout the time asked about: {quiet}")

            part.append(
                "\n### Moments most relevant to the question (time order; 'before' and "
                "'after' are neighbouring clips, shown for context)"
            )
            per_clip = max(_MIN_CLIP_CHARS, detail_budget // max(1, len(around)))
            for row, label in around:
                reviewed = _meta(row).get("vision_reviewed", True)
                tag = label if reviewed else f"{label}; not yet looked at by the vision model"
                part.append(
                    f"- [{clip_ref(mem, row)} {clip_span_label(row)}] ({tag}) "
                    f"{_clip(clip_body(row), per_clip)}"
                )

            part.append("\n### Index of all activity in this recording (one line per clip)")
            part.extend(_index_lines(mem, int(share * 0.3), keep={str(r.id) for r in hits}))

            if len(mem.periods) > 1:
                hit_periods = {_meta(r).get("period_index") for r, _ in around}
                keep = None if len(mem.periods) <= 8 else {
                    p + d for p in hit_periods if p is not None for d in (-1, 0, 1)
                }
                periods = _periods_block(mem.periods, keep, 420)
                # Whatever of the share is left: the index comes first.
                left = share - sum(len(line) + 1 for line in part) - 30
                fitting = []
                for line in periods[:10]:
                    if left < len(line) + 1:
                        break
                    fitting.append(line)
                    left -= len(line) + 1
                if fitting:
                    part.append("\n### Period summaries")
                    part.extend(fitting)
        elif mem.legacy_segments:
            part.append(f"\n### Observed scene content ({len(mem.legacy_segments)} time windows)")
            for row in mem.legacy_segments:
                part.append(
                    f"- [{segment_ref(mem, row)} {clip_span_label(row)}] "
                    f"{_clip(clip_body(row), 600)}"
                )

        sections.append(_clip("\n".join(part), share))
    return QuestionContext("\n\n".join(sections), all_hits)


def video_context_for_question(
    rows: list,
    question: str,
    top_k: int = 5,
    char_budget: int = 14000,
) -> str:
    """`build_question_context`, as text only."""
    return build_question_context(rows, question, top_k=top_k, char_budget=char_budget).text


def video_context_for_investigation(
    rows: list,
    max_clips: int = 14,
    char_budget: int = 9000,
) -> str:
    """Video evidence for the investigation agents: what each recording is,
    an index of everything in it, and the most significant clips in full."""
    memories = group_videos(rows)
    if not memories:
        return ""
    share = max(2500, char_budget // len(memories))

    sections = []
    for mem in memories:
        part = _video_header(mem, summary_chars=min(1100, int(share * 0.16)))
        if mem.clips:
            top = sorted(
                mem.clips,
                key=lambda r: (
                    not _meta(r).get("vision_reviewed"),
                    -float(_meta(r).get("priority") or 0.0),
                ),
            )[:max_clips]
            top.sort(key=lambda r: _meta(r).get("clip_index", 0))
            part.append(
                f"\n### Key moments in full ({len(top)} of {len(mem.clips)} activity "
                f"clips, time order)"
            )
            per_clip = max(260, int(share * 0.45) // max(1, len(top)))
            for row in top:
                part.append(
                    f"- [{clip_ref(mem, row)} {clip_span_label(row)}] "
                    f"{_clip(clip_body(row), per_clip)}"
                )
            if len(mem.clips) > len(top):
                part.append("\n### Index of all activity (one line per clip)")
                part.extend(_index_lines(mem, int(share * 0.22), keep={str(r.id) for r in top}))
            if len(mem.periods) > 1:
                periods = _periods_block(mem.periods, None, 320)
                if periods:
                    part.append("\n### Period summaries")
                    part.extend(periods[:12])
            for item in (mem.meta.get("uncertainties") or [])[:4]:
                part.append(f"Unclear in the footage: {item}")
        elif mem.legacy_segments:
            part.append(f"\n### Observed scene content ({len(mem.legacy_segments)} time windows)")
            per_window = max(300, int(share * 0.7) // len(mem.legacy_segments))
            part.extend(
                f"- [{segment_ref(mem, r)} {clip_span_label(r)}] {_clip(clip_body(r), per_window)}"
                for r in mem.legacy_segments
            )
        sections.append(_clip("\n".join(part), share))
    return "\n\n".join(sections)


# ── The whole case, with references ───────────────────────────────────────────


@dataclass
class EvidenceItem:
    """One citable piece of evidence."""

    ref: str
    evidence_id: str
    kind: str  # video | video_clip | access_log | witness_statement | other
    time: str
    text: str
    reliability: float
    source: str = ""
    video_id: str | None = None
    start_s: float | None = None
    end_s: float | None = None
    observed: bool = True  # False for clips only the detector saw

    def to_dict(self) -> dict:
        return {
            "ref": self.ref, "evidence_id": self.evidence_id, "kind": self.kind,
            "time": self.time, "text": self.text, "reliability": round(self.reliability, 2),
            "source": self.source, "video_id": self.video_id,
            "start_s": self.start_s, "end_s": self.end_s, "observed": self.observed,
        }


class CaseEvidence:
    """Everything filed under a case, each item with a short reference."""

    def __init__(self, rows: list, logs: list | None = None,
                 statements: list | None = None) -> None:
        self.rows = rows
        self.videos = group_videos(rows)
        self.logs = sorted(logs or [], key=lambda r: r.timestamp)
        self.statements = sorted(statements or [], key=lambda r: r.timestamp)
        self.items: dict[str, EvidenceItem] = {}
        self._index()

    @classmethod
    def load(cls, session: Session, case_id: str) -> CaseEvidence:
        rows = case_evidence_rows(session, case_id)
        logs = [
            r for r in session.query(AccessLogRow).all()
            if (r.metadata_ or {}).get("case_id") == case_id
        ]
        statements = [
            r for r in session.query(WitnessStatementRow).all()
            if (r.metadata_ or {}).get("case_id") == case_id
        ]
        return cls(rows, logs, statements)

    def _index(self) -> None:
        for mem in self.videos:
            if mem.summary is not None:
                meta = mem.meta
                self.items[mem.ref] = EvidenceItem(
                    ref=mem.ref, evidence_id=mem.summary.id, kind="video",
                    time=str(meta.get("start_time") or "").replace("T", " "),
                    text=_coverage(mem) + _clip(
                        str(meta.get("summary") or mem.summary.description), 400),
                    reliability=float(mem.summary.confidence_score or 0.8),
                    source=mem.camera_id, video_id=mem.video_id,
                )
            for row in mem.clips:
                meta = _meta(row)
                ref = clip_ref(mem, row)
                self.items[ref] = EvidenceItem(
                    ref=ref, evidence_id=row.id, kind="video_clip",
                    time=clip_span_label(row), text=_clip(clip_body(row), 500),
                    reliability=float(row.confidence_score or 0.5),
                    source=mem.camera_id, video_id=mem.video_id,
                    start_s=meta.get("start_s"), end_s=meta.get("end_s"),
                    observed=bool(meta.get("vision_reviewed")),
                )
            for row in mem.legacy_segments:
                meta = _meta(row)
                ref = segment_ref(mem, row)
                self.items[ref] = EvidenceItem(
                    ref=ref, evidence_id=row.id, kind="video_clip",
                    time=clip_span_label(row), text=_clip(clip_body(row), 500),
                    reliability=float(row.confidence_score or 0.5),
                    source=mem.camera_id, video_id=mem.video_id,
                    start_s=meta.get("segment_start_s"), end_s=meta.get("segment_end_s"),
                    observed=True,
                )
        for number, log in enumerate(self.logs, start=1):
            who = log.person_name or log.person_id
            self.items[f"L{number}"] = EvidenceItem(
                ref=f"L{number}", evidence_id=log.id, kind="access_log",
                time=log.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                text=f"{who} ({log.person_id}): {log.action} at {log.location}",
                reliability=0.95, source="access control",
            )
        for number, statement in enumerate(self.statements, start=1):
            self.items[f"W{number}"] = EvidenceItem(
                ref=f"W{number}", evidence_id=statement.id, kind="witness_statement",
                time=(statement.event_time or statement.timestamp).strftime("%Y-%m-%d %H:%M:%S"),
                text=_clip(str(statement.text), 500),
                reliability=float(statement.reliability_score or 0.7),
                source=str(statement.source),
            )
        seen = {item.evidence_id for item in self.items.values()}
        number = 0
        for row in self.rows:
            if row.id in seen or row.type == "video_frame":
                continue
            number += 1
            self.items[f"E{number}"] = EvidenceItem(
                ref=f"E{number}", evidence_id=row.id, kind="other",
                time=row.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                text=_clip(row.description, 400),
                reliability=float(row.confidence_score or 0.5), source=str(row.source),
            )

    @property
    def is_empty(self) -> bool:
        return not self.items

    def resolve(self, ref: str) -> EvidenceItem | None:
        """Find an item by reference, tolerating how a model may write it."""
        if not ref:
            return None
        ref = str(ref).strip().strip("[]()").upper().replace(" ", "")
        if ref in self.items:
            return self.items[ref]
        if "-" not in ref and ref.startswith("C") and len(self.videos) == 1:
            return self.items.get(f"{self.videos[0].ref}-{ref}")
        return None

    def refs_in(self, values) -> list[str]:
        """The valid references among `values`, in order, without repeats."""
        out: list[str] = []
        if isinstance(values, str):
            values = re.split(r"[,;\s]+", values)
        for value in values or []:
            item = self.resolve(value)
            if item and item.ref not in out:
                out.append(item.ref)
        return out

    def _records_block(self, log_limit: int, statement_chars: int) -> list[str]:
        lines: list[str] = []
        if self.logs:
            lines.append(f"## Access-control log ({len(self.logs)} entries, time order)")
            for number, _log in enumerate(self.logs[:log_limit], start=1):
                item = self.items[f"L{number}"]
                lines.append(f"- [L{number} {item.time}] {item.text}")
            if len(self.logs) > log_limit:
                lines.append(f"- ...and {len(self.logs) - log_limit} more entries.")
        if self.statements:
            lines.append(f"\n## Witness statements ({len(self.statements)})")
            for number, statement in enumerate(self.statements, start=1):
                about = ""
                if statement.event_time:
                    about = f", about {statement.event_time.strftime('%Y-%m-%d %H:%M')}"
                lines.append(
                    f"- [W{number}] {statement.source} (assessed reliability "
                    f"{float(statement.reliability_score or 0.7):.0%}{about}): "
                    f"\"{_clip(str(statement.text), statement_chars)}\""
                )
        others = [item for ref, item in self.items.items() if ref.startswith("E")]
        if others:
            lines.append(f"\n## Other evidence ({len(others)})")
            for item in others[:10]:
                lines.append(f"- [{item.ref} {item.time}] {item.source}: {_clip(item.text, 200)}")
        return lines

    def digest(self, char_budget: int = 12500, token_budget: int | None = None,
               max_clips: int = 14) -> str:
        """The case for the investigation agents, with references.

        `token_budget` keeps it to that many tokens as well: a model's
        request has a fixed size, and timestamps and references cost far
        more tokens than their length suggests, so a character budget alone
        does not bound what the digest costs. `max_clips` is how many clips
        of a recording are given in full (the rest appear in its index).
        """
        text = self._digest(char_budget, max_clips)
        if token_budget:
            from detective_ai.llm import estimate_tokens

            for _ in range(8):
                size = estimate_tokens(text)
                if size <= token_budget or char_budget <= 3000:
                    break
                char_budget = max(3000, int(char_budget * min(0.9, token_budget / size)))
                text = self._digest(char_budget, max_clips)
        return text

    def _digest(self, char_budget: int, max_clips: int = 14) -> str:
        records = self._records_block(log_limit=40, statement_chars=500)
        records_text = "\n".join(records)
        video_budget = max(3000, char_budget - min(len(records_text), char_budget // 2))
        parts = []
        video_text = video_context_for_investigation(
            self.rows, max_clips=max_clips, char_budget=video_budget
        )
        if video_text:
            parts.append(video_text)
        if records_text:
            parts.append(_clip(records_text, char_budget // 2))
        return "\n\n".join(parts) if parts else "No evidence has been ingested for this case."

    def question_context(self, question: str, char_budget: int = 14500,
                         token_budget: int | None = None) -> QuestionContext:
        """The case for one question, with references (and, like `digest`,
        within `token_budget` tokens when one is given)."""
        context = self._question_context(question, char_budget)
        if token_budget:
            from detective_ai.llm import estimate_tokens

            for _ in range(8):
                size = estimate_tokens(context.text)
                if size <= token_budget or char_budget <= 4000:
                    break
                char_budget = max(4000, int(char_budget * min(0.9, token_budget / size)))
                context = self._question_context(question, char_budget)
        return context

    def _question_context(self, question: str, char_budget: int) -> QuestionContext:
        # Fewer log lines on a small budget: timestamps are dear in tokens.
        records = self._records_block(
            log_limit=max(8, min(25, char_budget // 450)), statement_chars=350
        )
        records_text = _clip("\n".join(records), char_budget // 3)
        context = build_question_context(
            self.rows, question, char_budget=max(4000, char_budget - len(records_text))
        )
        text = "\n\n".join(t for t in (context.text, records_text) if t)
        return QuestionContext(text or "No evidence has been ingested for this case.",
                               context.hits)

    def index(self) -> dict[str, dict]:
        return {ref: item.to_dict() for ref, item in self.items.items()}

    def video(self, ref_or_id: str) -> VideoMemory | None:
        for mem in self.videos:
            if ref_or_id in (mem.ref, mem.video_id):
                return mem
        return None

    def clip_row(self, ref: str):
        """The stored row for a clip reference, with its video."""
        item = self.resolve(ref)
        if not item or item.kind != "video_clip":
            return None, None
        mem = self.video(item.video_id or "")
        if mem is None:
            return None, None
        return mem, next((r for r in mem.clips if r.id == item.evidence_id), None)

    def people(self) -> list[dict]:
        """Everyone the footage shows, by the label each recording gave them."""
        out = []
        for mem in self.videos:
            for person in mem.meta.get("people") or []:
                out.append({
                    "video": mem.ref,
                    "camera": mem.camera_id,
                    "label": person.get("id"),
                    "appearance": person.get("look") or "",
                    "first_seen": person.get("first_seen"),
                    "last_seen": person.get("last_seen"),
                    "clips": [f"{mem.ref}-C{int(i) + 1}" for i in person.get("clips") or []],
                    "uncertain_matches": int(person.get("uncertain_matches") or 0),
                })
        return out

    def sightings(self) -> list[dict]:
        """Where each person was seen and when, for reconstructing movement:
        every clip a labelled person appears in, and every badge event."""
        out = []
        for mem in self.videos:
            by_index = {int(_meta(row).get("clip_index", -1)): row for row in mem.clips}
            for person in mem.meta.get("people") or []:
                for clip_index in person.get("clips") or []:
                    row = by_index.get(int(clip_index))
                    if row is None:
                        continue
                    meta = _meta(row)
                    out.append({
                        "entity": f"{mem.ref}/{person.get('id')}",
                        "camera_id": mem.camera_id or mem.ref,
                        "start": row.timestamp.isoformat(),
                        "end": meta.get("end_time"),
                        "label_start": meta.get("t_start"),
                        "label_end": meta.get("t_end"),
                        "ref": clip_ref(mem, row),
                        "confidence": float(row.confidence_score or 0.85),
                        "uncertain": bool(person.get("uncertain_matches")),
                    })
        for number, log in enumerate(self.logs, start=1):
            out.append({
                "entity": str(log.person_name or log.person_id),
                "camera_id": str(log.location),
                "start": log.timestamp.isoformat(),
                "end": None,
                "label_start": log.timestamp.strftime("%H:%M:%S"),
                "label_end": log.timestamp.strftime("%H:%M:%S"),
                "ref": f"L{number}",
                "confidence": 0.95,
                "note": f"Badge {log.action} at {log.location}.",
            })
        return out

    def overview(self) -> dict:
        """The case's evidence laid out for display: each recording with its
        clips in time order, then the logs and statements."""
        videos = []
        for mem in self.videos:
            meta = mem.meta
            clips = []
            for row in mem.clips:
                clip_meta = _meta(row)
                clips.append({
                    "ref": clip_ref(mem, row),
                    "evidence_id": row.id,
                    "t_start": clip_span_label(row).split("-")[0],
                    "t_end": clip_span_label(row).split("-")[-1],
                    "start_s": clip_meta.get("start_s"),
                    "end_s": clip_meta.get("end_s"),
                    "headline": clip_headline(row),
                    "text": clip_body(row),
                    "described": bool(clip_meta.get("vision_reviewed")),
                    "people": clip_meta.get("people") or [],
                    "tiles": (clip_meta.get("tiles") or [])[:20],
                })
            for row in mem.legacy_segments:
                # A time window described by the earlier pipeline.
                segment = _meta(row)
                span = clip_span_label(row)
                clips.append({
                    "ref": segment_ref(mem, row),
                    "evidence_id": row.id,
                    "t_start": span.split("-")[0],
                    "t_end": span.split("-")[-1],
                    "start_s": segment.get("segment_start_s"),
                    "end_s": segment.get("segment_end_s"),
                    "headline": clip_headline(row),
                    "text": clip_body(row),
                    "described": True,
                    "people": [],
                    "tiles": [],
                })
            videos.append({
                "ref": mem.ref,
                "video_id": mem.video_id,
                "camera": mem.camera_id,
                "name": meta.get("source_name") or "",
                "duration_s": mem.duration,
                "time_kind": mem.time_kind,
                "start_time": meta.get("start_time"),
                "clock_source": meta.get("clock_source") or "",
                "clock_note": meta.get("clock_note") or "",
                "setting": meta.get("setting") or "",
                # Recordings stored before the account was kept in pieces
                # have it only as the text of their summary row.
                "summary": meta.get("summary") or (
                    _clip(mem.summary.description, 1500)
                    if mem.summary is not None else ""
                ),
                "people": meta.get("people") or [],
                "distinct_people": meta.get("distinct_people_observed"),
                "timeline": meta.get("timeline") or [],
                "activity_seconds": meta.get("activity_seconds"),
                "clips_total": meta.get("clips_total", len(clips)),
                "clips_described": meta.get(
                    "clips_vision", sum(1 for c in clips if c["described"])
                ),
                "note": meta.get("vision_note") or "",
                "has_footage": mem.has_footage(),
                "clips": clips,
            })
        return {
            "stats": self.stats(),
            "videos": videos,
            "access_logs": [
                self.items[f"L{n}"].to_dict() for n in range(1, len(self.logs) + 1)
            ],
            "statements": [
                self.items[f"W{n}"].to_dict() for n in range(1, len(self.statements) + 1)
            ],
        }

    def stats(self) -> dict:
        return {
            "videos": len([m for m in self.videos if m.summary is not None or m.clips]),
            "video_clips": sum(len(m.clips) + len(m.legacy_segments) for m in self.videos),
            "clips_described": sum(
                1 for m in self.videos for c in m.clips if _meta(c).get("vision_reviewed")
            ) + sum(len(m.legacy_segments) for m in self.videos),
            "access_log_entries": len(self.logs),
            "witness_statements": len(self.statements),
            "footage_seconds": round(sum(m.duration for m in self.videos), 1),
        }
