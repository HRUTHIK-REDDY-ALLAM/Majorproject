"""Layers 1 and 2 of the long-video pipeline: a cheap CPU pass over the
whole recording, then grouping what moved into events and clips.

Nothing here calls an API. Most of a long CCTV recording is an unchanging
scene; this pass finds the stretches where something happens so the vision
model only ever looks at those.

Memory stays flat however long the video is: frames are decoded one at a
time and only small per-sample numbers are kept. The handful of frames the
vision model eventually needs are re-read afterwards by seeking
(`fetch_frames_at`), so no thumbnails are stored during the scan.

All times are the decoder's presentation timestamps, not frame number
divided by frame rate: phone and DVR recordings are often variable frame
rate, where the two drift apart by seconds.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from detective_ai.config import settings
from detective_ai.core.timeutil import utcnow

logger = logging.getLogger(__name__)

# progress(stage, fraction 0-1, human-readable message)
ProgressFn = Callable[[str, float, str], None]

# (x0, y0, x1, y1) as fractions of the frame width and height.
Box = tuple[float, float, float, float]

THUMB_WIDTH = 440  # default width of frames fetched without an explicit size
_MOTION_WIDTH = 320  # motion is measured on a small grey copy
_WARMUP_SAMPLES = 2  # the background model needs a frame or two to settle
# A change covering this much of the picture is lighting or camera shake,
# not something moving through the scene.
_GLOBAL_CHANGE_FRACTION = 0.6
# Moving regions smaller than this share of the picture, or much smaller
# than the main thing moving at that moment, are sensor noise or flicker
# and are left out of the region of interest.
_NOISE_BLOB_FRACTION = 0.0003
_MINOR_BLOB_RATIO = 0.04
# Almost every CCTV picture has a clock burned into a corner, and its
# digits change every second. Left alone that reads as constant movement.
# Pixels in the top and bottom bands of the picture that keep changing are
# therefore ignored. Only those bands: movement that persists in the body
# of the picture (someone working at one spot) must never be tuned out.
_OSD_BAND = 0.12
_OSD_DUTY = 0.25  # changing in more than this share of recent samples
_OSD_MEMORY_SECONDS = 60.0
# A clock is recognised only as a small patch (its seconds) that has kept
# changing for this long. Once recognised, its whole line is ignored for
# the rest of the recording.
_OSD_MAX_WIDTH = 0.12
_OSD_MAX_HEIGHT = 0.07
_OSD_CONFIRM_SECONDS = 15.0
# During quiet stretches a person must be this confident to count, and a
# box that stays put across idle checks is treated as scenery (a poster or
# mannequin the detector mistakes for a person).
_IDLE_PERSON_CONFIDENCE = 0.6
_STATIC_REPEAT_LIMIT = 2
# The detector looks at a crop around the movement when that crop is
# clearly smaller than the frame: a person who fills the detector's small
# input is found far more reliably than one lost in a wide shot.
_DETECT_CROP_MAX_AREA = 0.8
# A clip is zoomed onto where the movement was only when that region is
# clearly smaller than the frame; otherwise the whole frame is shown.
_ZOOM_MAX_AREA = 0.6
_ZOOM_MIN_SIDE = 0.34
# A clip never spans more wall-clock time than VIDEO_CLIP_MAX_SECONDS, and
# short events are packed into one clip only up to this many.
_MAX_EVENTS_PER_CLIP = 4


@dataclass
class Sample:
    """One sampled frame during which something was active."""

    frame_index: int
    offset: float
    score: float  # motion fraction, boosted when a person was detected
    box: Box | None = None  # where in the frame the movement was
    motion: float = 0.0  # share of the picture that was moving


@dataclass
class Bucket:
    """A fixed slice of the timeline (VIDEO_SEGMENT_SECONDS long)."""

    index: int
    start: float
    end: float
    samples: int = 0
    motion_sum: float = 0.0
    motion_peak: float = 0.0
    max_people: int = 0
    max_vehicles: int = 0
    active: list[Sample] = field(default_factory=list)
    person_frames: list[dict] = field(default_factory=list)
    # (frame_index, offset) of the quiet sample just before activity resumed
    # in this bucket: shows the vision model the scene "before".
    preroll: tuple[int, float] | None = None
    # (frame_index, offset) of this bucket's first sample: used to show the
    # scene during a lull, when the bucket has no active sample of its own.
    still: tuple[int, float] | None = None

    @property
    def is_active(self) -> bool:
        return bool(self.active) or self.max_people > 0

    @property
    def active_samples(self) -> int:
        return len(self.active)


@dataclass
class ScanResult:
    duration: float
    video_fps: float
    sample_fps: float
    frame_w: int
    frame_h: int
    buckets: list[Bucket]
    scene_changes: list[float]
    samples: int
    detections_run: int
    # Where the camera's on-screen clock appears to be (the patch along the
    # top or bottom edge that changes every second), if one was noticed.
    osd_box: Box | None = None


@dataclass
class Clip:
    """A stretch of activity small enough to describe in one vision call."""

    index: int
    event_index: int
    part: int
    parts: int
    start: float
    end: float
    samples: list[Sample]
    person_frames: list[dict]
    active_seconds: float
    mean_motion: float
    peak_motion: float
    max_people: int
    max_vehicles: int
    preroll: tuple[int, float] | None = None  # quiet frame before the event began
    priority: float = 0.0
    # Quiet moments inside the clip (a lull between bursts of movement).
    stills: list[tuple[int, float]] = field(default_factory=list)
    # Where the movement was, if that is a small enough part of the frame
    # to be worth zooming onto.
    roi: Box | None = None
    # How many separate events were packed into this clip, and when each
    # began (so every one of them gets at least one frame).
    events: int = 1
    event_starts: list[float] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


# ── Layer 1: the scan ─────────────────────────────────────────────────────────


class _StaticFilter:
    """Remembers person boxes seen at idle checks to drop static false hits."""

    def __init__(self) -> None:
        self._boxes: list[tuple[dict, int]] = []

    def keep(self, detections: list[dict]) -> list[dict]:
        from detective_ai.cv.tracker import _iou

        kept, updated = [], []
        for det in detections:
            match = next(
                ((box, n) for box, n in self._boxes if _iou(box, det) >= 0.6), None
            )
            count = match[1] + 1 if match else 1
            updated.append((det, count))
            if count <= _STATIC_REPEAT_LIMIT:
                kept.append(det)
        self._boxes = updated
        return kept

    def reset(self) -> None:
        self._boxes = []


def _sane_fps(value: float) -> float:
    if not value or math.isnan(value) or value <= 0 or value > 1000:
        return 30.0
    return float(value)


def _box(det: dict) -> dict:
    return {
        k: det[k]
        for k in ("bbox_x", "bbox_y", "bbox_w", "bbox_h", "confidence", "label")
        if k in det
    }


def _motion_regions(mask: np.ndarray) -> tuple[float, Box | None]:
    """Largest moving region (as a share of the picture) and the box around
    every moving region that is bigger than noise."""
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return 0.0, None
    size = float(mask.size)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = areas >= max(4.0, _NOISE_BLOB_FRACTION * size, _MINOR_BLOB_RATIO * areas.max())
    if not keep.any():
        return float(areas.max()) / size, None
    rows = stats[1:][keep]
    x0 = int(rows[:, cv2.CC_STAT_LEFT].min())
    y0 = int(rows[:, cv2.CC_STAT_TOP].min())
    x1 = int((rows[:, cv2.CC_STAT_LEFT] + rows[:, cv2.CC_STAT_WIDTH]).max())
    y1 = int((rows[:, cv2.CC_STAT_TOP] + rows[:, cv2.CC_STAT_HEIGHT]).max())
    h, w = mask.shape[:2]
    return float(areas.max()) / size, (x0 / w, y0 / h, x1 / w, y1 / h)


def _locate_osd(heat: np.ndarray, edge_rows: tuple[slice, slice]) -> Box | None:
    """Box around the constantly changing patch in the top or bottom band
    (whichever has more of it): the seconds of an on-screen clock."""
    best: tuple[int, Box] | None = None
    height, width = heat.shape[:2]
    for rows in edge_rows:
        hot = (heat[rows] > _OSD_DUTY).astype(np.uint8)
        count = int(cv2.countNonZero(hot))
        if count < 3:
            continue
        x, y, w, h = cv2.boundingRect(cv2.findNonZero(hot))
        top = rows.indices(height)[0] + y
        box = (x / width, top / height, (x + w) / width, (top + h) / height)
        if best is None or count > best[0]:
            best = (count, box)
    return best[1] if best else None


def _clock_rows(heat: np.ndarray, rows: slice) -> tuple[int, int] | None:
    """The rows of one edge band that hold the changing digits of a clock,
    if the constantly changing pixels there look like one.

    Clock seconds are a small patch: a couple of characters wide and one
    line of text high. Anything bigger is a person or a vehicle that
    happened to keep moving at the edge of the picture, and must not be
    mistaken for a clock, because what is taken for a clock is ignored.
    """
    hot = (heat[rows] > _OSD_DUTY).astype(np.uint8)
    if int(cv2.countNonZero(hot)) < 3:
        return None
    x, y, w, h = cv2.boundingRect(cv2.findNonZero(hot))
    height, width = heat.shape[:2]
    if w > _OSD_MAX_WIDTH * width or h > _OSD_MAX_HEIGHT * height:
        return None
    first, last, _step = rows.indices(height)
    # The pixels that change most are only part of each digit: allow for
    # the full height of the line of text.
    margin = max(3, h)
    return max(first, first + y - margin), min(last, first + y + h + margin)


def _is_clock_residue(region: Box, strip: tuple[int, int], rows: slice,
                      height: int) -> tuple[int, int] | None:
    """If a region of movement is the rest of the clock's line of text
    (wholly inside the edge band, touching the rows already ignored, and
    no wider than a line of text), the rows it covers; otherwise None."""
    first, last, _step = rows.indices(height)
    top, bottom = int(region[1] * height), int(math.ceil(region[3] * height))
    if top < first or bottom > last or region[2] - region[0] > 0.45:
        return None
    if top > strip[1] + 2 or bottom < strip[0] - 2:
        return None
    return top, bottom


def _within_strip(box: Box | None, strips: list[tuple[float, float]]) -> bool:
    """Whether a region of movement lies wholly on an on-screen clock line."""
    if not box:
        return False
    return any(box[1] >= top - 0.012 and box[3] <= bottom + 0.012 for top, bottom in strips)


def _detect_crop(box: Box, frame_w: int, frame_h: int) -> tuple[int, int, int, int] | None:
    """Pixel crop around the movement for the detector, or None to use the
    whole frame. Roughly square (the detector's input is square) and padded
    so a person is not cut off at the edge of their own movement."""
    x0, y0, x1, y1 = box
    bw, bh = (x1 - x0) * frame_w, (y1 - y0) * frame_h
    side = max(bw * 1.7, bh * 1.7, 0.45 * min(frame_w, frame_h))
    side_w, side_h = min(side, frame_w), min(side, frame_h)
    if side_w * side_h >= _DETECT_CROP_MAX_AREA * frame_w * frame_h:
        return None
    cx, cy = (x0 + x1) / 2 * frame_w, (y0 + y1) / 2 * frame_h
    left = int(max(0, min(frame_w - side_w, cx - side_w / 2)))
    top = int(max(0, min(frame_h - side_h, cy - side_h / 2)))
    return left, top, int(left + side_w), int(top + side_h)


def scan_video(
    video_path: str | Path,
    *,
    sample_fps: float | None = None,
    bucket_seconds: float | None = None,
    detector: Callable[[np.ndarray], list[dict]] | None = None,
    progress: ProgressFn | None = None,
) -> ScanResult:
    """Decode the whole video once and record where activity happens.

    Every sampled frame gets a background-subtraction motion score. The
    object detector runs only while something moves (at most
    VIDEO_DETECT_FPS) plus a sparse check every VIDEO_IDLE_DETECT_SECONDS.
    """
    sample_fps = float(sample_fps or settings.frame_extraction_fps or 2)
    bucket_seconds = float(bucket_seconds or settings.video_segment_seconds or 4)
    threshold = settings.video_motion_threshold
    blob_threshold = settings.video_motion_blob
    detect_every = 1.0 / max(0.05, settings.video_detect_fps)
    idle_every = max(detect_every, settings.video_idle_detect_seconds)

    if detector is None:
        from detective_ai.ingestion.video_processor import detect_objects_best

        detector = detect_objects_best

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    video_fps = _sane_fps(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    interval = max(1, round(video_fps / sample_fps))
    effective_fps = video_fps / interval

    subtractor = cv2.createBackgroundSubtractorMOG2(
        history=max(50, int(effective_fps * 120)),
        varThreshold=25,
        detectShadows=False,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    static_filter = _StaticFilter()
    # How often each pixel of the edge bands has been changing lately (see
    # _OSD_BAND): a running average of the motion mask.
    heat: np.ndarray | None = None
    edge_rows: tuple[slice, slice] | None = None
    heat_rate = 1.0 / max(1.0, effective_fps * _OSD_MEMORY_SECONDS)
    osd_box: Box | None = None
    # Rows of the motion mask taken up by an on-screen clock, for the top
    # band and the bottom band. Once found they stay ignored.
    osd_strips: list[tuple[int, int] | None] = [None, None]
    # Since when each band has shown a patch that looks like a clock.
    osd_since: list[float | None] = [None, None]

    buckets: dict[int, Bucket] = {}
    scene_changes: list[float] = []
    frame_idx = 0
    sample_count = 0
    detections_run = 0
    last_detect = -math.inf
    frame_w = frame_h = 0
    last_report = time.monotonic()
    previous: tuple[int, float, bool] | None = None  # (index, offset, was_active)
    use_pts = True
    last_offset = 0.0

    try:
        while True:
            if frame_idx % interval:
                # grab() decodes without converting to an image: the cheapest
                # way to step over frames that are not sampled.
                if not cap.grab():
                    break
                frame_idx += 1
                continue

            ok, frame = cap.read()
            if not ok:
                break
            index = frame_idx
            frame_idx += 1
            sample_count += 1

            # The presentation time of this frame. Falls back to frame
            # number / frame rate for containers that do not report it.
            offset = index / video_fps
            if use_pts:
                pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if not math.isfinite(pts) or pts < last_offset - 1e-6 or (index > 0 and pts <= 0):
                    use_pts = False
                else:
                    offset = pts
            offset = max(offset, last_offset)
            last_offset = offset

            h, w = frame.shape[:2]
            frame_w, frame_h = w, h

            bucket_no = int(offset // bucket_seconds)
            bucket = buckets.get(bucket_no)
            if bucket is None:
                bucket = Bucket(
                    index=bucket_no,
                    start=bucket_no * bucket_seconds,
                    end=(bucket_no + 1) * bucket_seconds,
                    still=(index, offset),
                )
                buckets[bucket_no] = bucket
            bucket.samples += 1

            # ── motion ────────────────────────────────────────────────
            # Shrink first, then convert: far cheaper on HD frames.
            small = cv2.resize(frame, (_MOTION_WIDTH, max(1, int(h * _MOTION_WIDTH / w))))
            small = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
            mask = subtractor.apply(small)
            fraction = 0.0
            blob = 0.0
            region: Box | None = None
            if sample_count > _WARMUP_SAMPLES:
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                if heat is None:
                    heat = np.zeros(mask.shape, np.float32)
                    band = max(1, int(mask.shape[0] * _OSD_BAND))
                    edge_rows = (slice(0, band), slice(mask.shape[0] - band, None))
                seen = sample_count - _WARMUP_SAMPLES
                # A plain average at first, so the clock is recognised within
                # seconds rather than after a minute.
                cv2.accumulateWeighted(
                    (mask > 0).astype(np.float32), heat, max(heat_rate, 1.0 / seen)
                )
                if edge_rows:
                    for band_no, rows in enumerate(edge_rows):
                        if osd_strips[band_no]:
                            continue
                        found = _clock_rows(heat, rows)
                        since = osd_since[band_no]
                        if found is None:
                            osd_since[band_no] = None
                        elif since is None:
                            osd_since[band_no] = offset
                        elif offset - since >= _OSD_CONFIRM_SECONDS:
                            osd_strips[band_no] = found
                            osd_box = _locate_osd(heat, edge_rows) or osd_box
                    # The whole line the clock is printed on is ignored, not
                    # just the seconds: at every minute and hour the other
                    # digits change too, far too rarely to be learnt.
                    for strip in osd_strips:
                        if strip:
                            mask[strip[0]:strip[1]] = 0
                fraction = cv2.countNonZero(mask) / float(mask.size)
                if fraction > 0:
                    blob, region = _motion_regions(mask)
                if region and edge_rows:
                    # What is left of the clock outside the ignored rows
                    # (taller digits, the date) is the clock too.
                    for band_no, strip in enumerate(osd_strips):
                        if not strip:
                            continue
                        rest = _is_clock_residue(region, strip, edge_rows[band_no],
                                                 mask.shape[0])
                        if rest:
                            osd_strips[band_no] = (min(strip[0], rest[0]),
                                                   max(strip[1], rest[1]))
                            fraction, blob, region = 0.0, 0.0, None
                            break

            if fraction >= _GLOBAL_CHANGE_FRACTION:
                if not scene_changes or offset - scene_changes[-1] > 10:
                    scene_changes.append(offset)
                static_filter.reset()
                moving = False
            else:
                moving = fraction >= threshold or blob >= blob_threshold

            # ── detection (only when it can matter) ───────────────────
            people: list[dict] = []
            vehicles = 0
            since = offset - last_detect
            if (moving and since >= detect_every) or since >= idle_every:
                last_detect = offset
                detections_run += 1
                crop = _detect_crop(region, w, h) if (moving and region) else None
                try:
                    if crop:
                        left, top, right, bottom = crop
                        detections = detector(frame[top:bottom, left:right]) or []
                        for det in detections:
                            det["bbox_x"] = det.get("bbox_x", 0) + left
                            det["bbox_y"] = det.get("bbox_y", 0) + top
                    else:
                        detections = detector(frame) or []
                except Exception as e:  # a detector failure must not stop the scan
                    logger.debug(f"Detector failed at {offset:.1f}s: {e}")
                    detections = []
                people = [d for d in detections if d.get("label") == "person"]
                vehicles = sum(1 for d in detections if d.get("label") == "vehicle")
                if not moving:
                    people = static_filter.keep(
                        [d for d in people
                         if d.get("confidence", 0) >= _IDLE_PERSON_CONFIDENCE]
                    )
                    vehicles = 0  # parked vehicles are scenery
                if people:
                    bucket.person_frames.append({
                        "frame_number": index,
                        "offset": offset,
                        "detections": [_box(d) for d in people],
                    })
                bucket.max_people = max(bucket.max_people, len(people))
                bucket.max_vehicles = max(bucket.max_vehicles, vehicles)

            is_active = bool(moving or people)
            if is_active:
                if previous and not previous[2] and bucket.preroll is None:
                    bucket.preroll = (previous[0], previous[1])
                bucket.motion_sum += fraction
                bucket.motion_peak = max(bucket.motion_peak, fraction)
                bucket.active.append(
                    Sample(index, offset, fraction + (0.5 if people else 0.0),
                           region if moving else None, motion=fraction)
                )
            previous = (index, offset, is_active)

            if progress and time.monotonic() - last_report >= 2.0:
                last_report = time.monotonic()
                fraction_done = index / total_frames if total_frames else 0.0
                progress(
                    "scan",
                    min(0.999, fraction_done),
                    f"Scanned {format_duration(offset)}"
                    + (f" of {format_duration(total_frames / video_fps)}"
                       if total_frames else ""),
                )
    finally:
        cap.release()

    if not frame_idx:
        duration = 0.0
    elif use_pts and last_offset > 0:
        duration = last_offset + interval / video_fps
    else:
        duration = frame_idx / video_fps
    ordered = [buckets[k] for k in sorted(buckets)]
    if ordered:
        ordered[-1].end = max(ordered[-1].start, duration)
    if heat is not None and any(osd_strips):
        # Movement recorded before the clock was recognised, or that was
        # nothing but the clock, is not activity.
        height = float(heat.shape[0])
        strips = [(s[0] / height, s[1] / height) for s in osd_strips if s]
        for bucket in ordered:
            kept = [s for s in bucket.active if not _within_strip(s.box, strips)]
            if len(kept) != len(bucket.active):
                bucket.active = kept
                bucket.motion_sum = sum(s.motion for s in kept)
                bucket.motion_peak = max((s.motion for s in kept), default=0.0)

    logger.info(
        f"Scan: {format_duration(duration)} of video, {sample_count} samples, "
        f"{detections_run} detector runs, "
        f"{sum(1 for b in ordered if b.is_active)} active bucket(s)."
    )
    return ScanResult(
        duration=duration,
        video_fps=video_fps,
        sample_fps=effective_fps,
        frame_w=frame_w,
        frame_h=frame_h,
        buckets=ordered,
        scene_changes=scene_changes,
        samples=sample_count,
        detections_run=detections_run,
        osd_box=osd_box,
    )


# ── Layer 2: events and clips ─────────────────────────────────────────────────


def segment_events(
    buckets: list[Bucket],
    sample_fps: float,
    gap_seconds: float | None = None,
    min_active_seconds: float | None = None,
) -> list[list[Bucket]]:
    """Group active buckets into events.

    Activity separated by less than `gap_seconds` belongs to one event, and
    the quiet buckets in between are kept so the event is one continuous
    stretch of time. Events with too little motion and no person are
    dropped as noise (rain, flicker, a leaf).
    """
    gap = settings.video_event_gap_seconds if gap_seconds is None else gap_seconds
    min_active = (
        settings.video_min_event_seconds
        if min_active_seconds is None else min_active_seconds
    )

    events: list[list[Bucket]] = []
    current: list[Bucket] = []
    pending_quiet: list[Bucket] = []

    for bucket in buckets:
        if not bucket.is_active:
            if current:
                pending_quiet.append(bucket)
            continue
        if current and bucket.start - current[-1].end <= gap:
            current.extend(pending_quiet)
            current.append(bucket)
        else:
            if current:
                events.append(current)
            current = [bucket]
        pending_quiet = []
    if current:
        events.append(current)

    kept = []
    for event in events:
        active_seconds = sum(b.active_samples for b in event) / max(sample_fps, 1e-6)
        has_people = any(b.max_people for b in event)
        if has_people or active_seconds >= min_active:
            kept.append(event)
    return kept


def clip_priority(clip: Clip) -> float:
    """How much a clip deserves one of the limited vision calls."""
    people = min(clip.max_people, 3)
    return (
        (1.0 if people else 0.0)
        + people / 3.0 * 2.0
        + min(1.0, clip.mean_motion / 0.05)
        + 0.5 * min(1.0, clip.active_seconds / 30.0)
        + (0.3 if clip.max_vehicles else 0.0)
    )


def _weight(bucket: Bucket, sample_fps: float) -> float:
    """Seconds of activity in a bucket. A bucket that is active only because
    someone was standing still in it counts for a second."""
    if bucket.active:
        return bucket.active_samples / max(sample_fps, 1e-6)
    return 1.0 if bucket.is_active else 0.0


def _split_event(event: list[Bucket], weights: list[float], target: float,
                 max_len: float) -> list[list[Bucket]]:
    """Cut one event into pieces of about `target` seconds of activity.

    Cuts fall just before a bucket where movement resumes, so a lull stays
    with the activity it follows (it shows how that activity ended).
    """
    total = sum(weights)
    parts = max(1, math.ceil(total / target - 1e-9))
    per_part = total / parts
    pieces: list[list[Bucket]] = []
    current: list[Bucket] = []
    gathered = 0.0
    for i, bucket in enumerate(event):
        current.append(bucket)
        gathered += weights[i]
        if i == len(event) - 1:
            break
        nxt = event[i + 1]
        span_with_next = nxt.end - current[0].start
        # Cut against the running total, so pieces come out even instead of
        # each one overshooting and leaving a stub at the end.
        enough = gathered >= per_part * (len(pieces) + 1) - 1e-9 and nxt.is_active
        if enough or span_with_next > max_len + 1e-9:
            pieces.append(current)
            current = []
    if current:
        pieces.append(current)
    return pieces


def _widen(lo: float, hi: float, min_side: float) -> tuple[float, float]:
    """Keep an interval inside 0..1 and at least `min_side` long."""
    lo, hi = max(0.0, lo), min(1.0, hi)
    if hi - lo < min_side:
        mid = (lo + hi) / 2
        lo, hi = mid - min_side / 2, mid + min_side / 2
        if lo < 0:
            lo, hi = 0.0, min_side
        elif hi > 1:
            lo, hi = 1.0 - min_side, 1.0
    return lo, hi


def _clip_roi(samples: list[Sample]) -> Box | None:
    """The part of the frame to zoom onto for a clip: the box around all of
    its movement, padded, or None when that is most of the frame anyway.

    One box per clip (not per frame) keeps the zoomed frames aligned with
    each other, so the model can still read movement across them. The box
    covers everything that moved, so zooming never crops out a mover.
    """
    boxes = [s.box for s in samples if s.box]
    if not boxes:
        return None
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)
    # Padding keeps hands, carried objects and a little of the surroundings;
    # the minimum side stops the zoom making the place unrecognisable.
    pad_x = 0.04 + 0.08 * (x1 - x0)
    pad_y = 0.04 + 0.08 * (y1 - y0)
    x0, x1 = _widen(x0 - pad_x, x1 + pad_x, _ZOOM_MIN_SIDE)
    y0, y1 = _widen(y0 - pad_y, y1 + pad_y, _ZOOM_MIN_SIDE)
    if (x1 - x0) * (y1 - y0) >= _ZOOM_MAX_AREA:
        return None
    return (round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4))


def region_name(box: Box | None) -> str:
    """Where in the picture a box is, in words ('lower left', 'centre')."""
    if not box:
        return ""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    across = "left" if cx < 0.38 else "right" if cx > 0.62 else "centre"
    down = "upper" if cy < 0.38 else "lower" if cy > 0.62 else "middle"
    if across == "centre" and down == "middle":
        return "centre"
    if down == "middle":
        return across
    if across == "centre":
        return f"{down} centre"
    return f"{down} {across}"


def _make_clip(index: int, pieces: list[tuple[int, int, int, list[Bucket]]],
               sample_fps: float) -> Clip:
    """Build a clip from one or more pieces, each (event index, part, parts, buckets)."""
    buckets = [b for _, _, _, group in pieces for b in group]
    samples = [s for b in buckets for s in b.active]
    active_count = sum(b.active_samples for b in buckets)
    motion = sum(b.motion_sum for b in buckets)
    event_index, part, parts, first_group = pieces[0]
    clip = Clip(
        index=index,
        event_index=event_index,
        part=part,
        parts=parts,
        start=buckets[0].start,
        end=buckets[-1].end,
        samples=samples,
        person_frames=[f for b in buckets for f in b.person_frames],
        active_seconds=sum(_weight(b, sample_fps) for b in buckets),
        mean_motion=(motion / active_count) if active_count else 0.0,
        peak_motion=max((b.motion_peak for b in buckets), default=0.0),
        max_people=max((b.max_people for b in buckets), default=0),
        max_vehicles=max((b.max_vehicles for b in buckets), default=0),
        preroll=first_group[0].preroll if part == 0 else None,
        stills=[b.still for b in buckets if not b.active and b.still],
        roi=_clip_roi(samples),
        events=len(pieces),
        event_starts=[group[0].start for _, _, _, group in pieces],
    )
    clip.priority = clip_priority(clip)
    return clip


def plan_clips(
    events: list[list[Bucket]],
    sample_fps: float,
    budget: int | None = None,
    min_seconds: float | None = None,
    max_seconds: float | None = None,
    tiles: int | None = None,
    seconds_per_tile: float | None = None,
) -> list[Clip]:
    """Turn events into clips, each one vision call.

    A clip is filled to what one contact sheet can show: `tiles` frames at
    one frame per `seconds_per_tile` of activity. Long events are cut into
    several clips; short events close together are packed into one, so a
    recording of many brief passes does not spend a call on each.

    When there is more activity than the budget can cover at that density,
    clips are stretched (sparser frames) to fit, up to VIDEO_CLIP_MAX_SECONDS
    of wall-clock time each. If there are still more clips than vision
    calls, `select_for_vision` decides which ones are seen.
    """
    budget = max(1, budget or settings.video_vision_max_calls)
    min_len = min_seconds or settings.video_segment_seconds
    max_len = max(min_len, max_seconds or settings.video_clip_max_seconds)
    tiles = max(2, tiles or settings.video_frames_per_segment)
    per_tile = seconds_per_tile or settings.video_seconds_per_tile

    weights = [[_weight(b, sample_fps) for b in event] for event in events]
    total_active = sum(sum(w) for w in weights)
    dense = max(min_len / 2, tiles * per_tile)
    target = max(dense, total_active / budget)

    clips: list[Clip] = []
    pending: list[tuple[int, int, int, list[Bucket]]] = []
    pending_weight = 0.0

    def flush() -> None:
        nonlocal pending, pending_weight
        if pending:
            clips.append(_make_clip(len(clips), pending, sample_fps))
        pending, pending_weight = [], 0.0

    for event_index, event in enumerate(events):
        pieces = _split_event(event, weights[event_index], target, max_len)
        for part, group in enumerate(pieces):
            weight = sum(_weight(b, sample_fps) for b in group)
            fits = (
                pending
                and len(pieces) == 1  # only whole short events are packed together
                and pending_weight + weight <= target + 1e-9
                and group[-1].end - pending[0][3][0].start <= max_len + 1e-9
                and len(pending) < _MAX_EVENTS_PER_CLIP
            )
            if not fits:
                flush()
            pending.append((event_index, part, len(pieces), group))
            pending_weight += weight
            if len(pieces) > 1:
                flush()  # a piece of a long event is always its own clip
    flush()
    return clips


def select_for_vision(
    clips: list[Clip],
    budget: int | None = None,
    period_seconds: float | None = None,
) -> set[int]:
    """Choose which clips the vision model sees.

    Coverage first: the most important clip of every period, so no part of
    the recording is left without any real description. Then the remaining
    calls go to the highest-priority clips overall.
    """
    budget = settings.video_vision_max_calls if budget is None else budget
    if budget <= 0 or not clips:
        return set()
    if len(clips) <= budget:
        return {c.index for c in clips}

    period = period_seconds or settings.video_period_minutes * 60
    best_per_period: dict[int, Clip] = {}
    for clip in clips:
        key = int(clip.start // period)
        if key not in best_per_period or clip.priority > best_per_period[key].priority:
            best_per_period[key] = clip

    chosen: set[int] = set()
    for clip in sorted(best_per_period.values(), key=lambda c: -c.priority):
        if len(chosen) >= budget:
            break
        chosen.add(clip.index)
    for clip in sorted(clips, key=lambda c: (-c.priority, c.start)):
        if len(chosen) >= budget:
            break
        chosen.add(clip.index)
    return chosen


def _spread_peaks(samples: list[Sample], count: int) -> list[Sample]:
    """`count` frames from one run of activity: its first and last moment,
    and in between the moment of strongest movement from each of a series
    of equal slices. Slices are equal in *activity*, not wall-clock time,
    so frames land where things happen and lulls are skipped."""
    if count <= 0:
        return []
    if count >= len(samples):
        return list(samples)
    if count < 4:
        ends, middle = [], samples
    else:
        ends, middle = [samples[0], samples[-1]], samples[1:-1]
    slices = count - len(ends)
    picks = list(ends)
    for i in range(slices):
        group = middle[i * len(middle) // slices:(i + 1) * len(middle) // slices]
        if group:
            picks.append(max(group, key=lambda s: s.score))
    return picks


def _share_out(sizes: list[int], total: int) -> list[int]:
    """Split `total` slots between groups in proportion to their size, at
    least one each while slots last (largest groups first if they do not)."""
    if not sizes:
        return []
    if total <= len(sizes):
        ranked = sorted(range(len(sizes)), key=lambda i: -sizes[i])[:total]
        return [1 if i in ranked else 0 for i in range(len(sizes))]
    shares = [1] * len(sizes)
    left = total - len(sizes)
    weight = sum(sizes) or 1
    exact = [left * s / weight for s in sizes]
    for i, value in enumerate(exact):
        shares[i] += int(value)
    remainder = total - sum(shares)
    for i in sorted(range(len(sizes)), key=lambda i: -(exact[i] - int(exact[i])))[:remainder]:
        shares[i] += 1
    # A group cannot use more slots than it has frames: pass the spare ones on.
    shares = [min(share, size) for share, size in zip(shares, sizes)]
    spare = total - sum(shares)
    while spare > 0:
        roomy = [i for i in range(len(sizes)) if shares[i] < sizes[i]]
        if not roomy:
            break
        for i in roomy[:spare]:
            shares[i] += 1
        spare = total - sum(shares)
    return shares


def select_tiles(clip: Clip, count: int | None = None) -> list[tuple[int, float, bool]]:
    """Pick the frames that best show what happens in a clip.

    Returns (frame_index, offset, is_context) in time order. The quiet frame
    just before the activity (if any) comes first so the model sees the
    scene "before"; it is always shown un-zoomed. The rest are spread over
    the activity, favouring the moments of strongest movement, with at
    least one frame from every event packed into the clip and from a lull.
    """
    count = max(1, count or settings.video_frames_per_segment)
    picks: list[tuple[int, float, bool]] = []

    slots = count
    if clip.preroll is not None and clip.samples and count > 1:
        picks.append((clip.preroll[0], clip.preroll[1], True))
        slots -= 1

    samples = sorted(clip.samples, key=lambda s: s.offset)
    stills = sorted((Sample(i, o, 0.0) for i, o in clip.stills), key=lambda s: s.offset)
    if not samples:
        # Nothing moved (someone standing still): show the quiet frames.
        samples, stills = stills, []
    if not samples or slots <= 0:
        return picks
    if len(samples) + len(stills) <= slots:
        merged = sorted(samples + stills, key=lambda s: s.offset)
        return picks + [(s.frame_index, s.offset, False) for s in merged]

    # A frame or two from the lulls, the rest for movement.
    still_slots = min(len(stills), max(1, slots // 6)) if stills and slots >= 4 else 0
    chosen = [stills[i * len(stills) // still_slots] for i in range(still_slots)]

    # Share the remaining frames between the events packed into this clip.
    starts = sorted(clip.event_starts) or [clip.start]
    runs = []
    for i, begin in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else math.inf
        run = [s for s in samples if begin <= s.offset < end]
        if run:
            runs.append(run)
    if not runs:
        runs = [samples]
    for run, share in zip(runs, _share_out([len(r) for r in runs], slots - still_slots)):
        chosen.extend(_spread_peaks(run, share))

    chosen.sort(key=lambda s: s.offset)
    return picks + [(s.frame_index, s.offset, False) for s in chosen]


# ── Reading frames back ───────────────────────────────────────────────────────


def _resized(frame: np.ndarray, width: int | None) -> np.ndarray:
    if not width:
        return frame
    h, w = frame.shape[:2]
    if w == width:
        return frame
    return cv2.resize(frame, (width, max(1, int(h * width / w))),
                      interpolation=cv2.INTER_AREA if width < w else cv2.INTER_LINEAR)


def fetch_frames_at(
    video_path: str | Path,
    offsets: list[float],
    width: int | None = None,
) -> dict[float, np.ndarray]:
    """Re-read the frames shown at the given times (seconds from the start).

    Requests are served in time order: short hops are walked forward frame
    by frame, long ones use a seek. Frames are matched by presentation
    time, the same clock the scan used, so this returns the frame the scan
    saw even in a variable-frame-rate file. Returned at full size unless
    `width` is given.
    """
    wanted = sorted({round(float(o), 3) for o in offsets if o is not None and o >= 0})
    if not wanted:
        return {}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {}
    fps = _sane_fps(cap.get(cv2.CAP_PROP_FPS))
    tolerance = 0.5 / fps

    frames: dict[float, np.ndarray] = {}
    position: float | None = 0.0  # time of the next frame the decoder will give
    try:
        for target in wanted:
            if position is None or target < position - tolerance or target - position > 4.0:
                # Land a little early: a seek in a variable-frame-rate file
                # can be off by a second or so, and we then walk forward.
                cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, target - 1.5) * 1000.0)
            frame = None
            for _ in range(int(fps * 8) + 8):
                if not cap.grab():
                    break
                pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                position = pts + 1.0 / fps
                if pts >= target - tolerance:
                    ok, frame = cap.retrieve()
                    if not ok:
                        frame = None
                    break
            else:
                position = None
            if frame is not None:
                frames[target] = _resized(frame, width)
            else:
                position = None
    finally:
        cap.release()
    return frames


def fetch_frames(
    video_path: str | Path,
    frame_indices: list[int],
    width: int = THUMB_WIDTH,
) -> dict[int, np.ndarray]:
    """Re-read specific frames by frame number, resized to `width`.

    Frame numbers are only exact in a constant-frame-rate file; the
    pipeline itself uses `fetch_frames_at`.
    """
    wanted = sorted(set(i for i in frame_indices if i is not None and i >= 0))
    if not wanted:
        return {}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {}
    fps = _sane_fps(cap.get(cv2.CAP_PROP_FPS))
    walk_limit = int(fps * 5)

    frames: dict[int, np.ndarray] = {}
    position = 0
    try:
        for target in wanted:
            if target < position or target - position > walk_limit:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                position = target
            while position < target:
                if not cap.grab():
                    break
                position += 1
            ok, frame = cap.read()
            position += 1
            if not ok or frame is None:
                continue
            frames[target] = _resized(frame, width)
    finally:
        cap.release()
    return frames


# ── Time labels ───────────────────────────────────────────────────────────────


def format_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def format_offset(seconds: float) -> str:
    """Position in the video as HH:MM:SS (hours keep counting past 24)."""
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def clock(start_time: datetime, offset: float, with_date: bool = False) -> str:
    moment = start_time + timedelta(seconds=offset)
    return moment.strftime("%Y-%m-%d %H:%M:%S" if with_date else "%H:%M:%S")


_LABEL_RE = re.compile(
    r"(?:(?P<date>\d{4}-\d{2}-\d{2})[ T])?(?P<h>\d{1,3}):(?P<m>\d{2}):(?P<s>\d{2})"
)


@dataclass(frozen=True)
class Timebase:
    """How moments in one recording are named.

    If the time the recording started is known, moments are clock times
    (14:03:22). If it is not, pretending otherwise would put invented times
    of day into a report, so moments are positions in the video instead
    (00:03:22 = three minutes in).
    """

    start_time: datetime  # real start if known; otherwise when it was ingested
    known: bool = True
    multi_day: bool = False

    @property
    def kind(self) -> str:
        return "clock" if self.known else "video"

    def label(self, offset: float, with_date: bool | None = None) -> str:
        if not self.known:
            return format_offset(offset)
        return clock(self.start_time, offset, self.multi_day if with_date is None else with_date)

    def span(self, start: float, end: float) -> str:
        return f"{self.label(start)}-{self.label(end)}"

    def moment(self, offset: float) -> datetime:
        return self.start_time + timedelta(seconds=offset)

    def offset_of(self, label: str) -> float | None:
        """Seconds from the start of the video for a time label of this
        recording (the reverse of `label`), or None if it is not one."""
        match = _LABEL_RE.search(label or "")
        if not match:
            return None
        hours, minutes, seconds = (int(match.group(k)) for k in ("h", "m", "s"))
        if minutes > 59 or seconds > 59:
            return None
        if not self.known:
            return float(hours * 3600 + minutes * 60 + seconds)
        if hours > 23:
            return None
        if match.group("date"):
            try:
                day = datetime.strptime(match.group("date"), "%Y-%m-%d")
            except ValueError:
                return None
            moment = day.replace(hour=hours, minute=minutes, second=seconds)
            return (moment - self.start_time).total_seconds()
        start = self.start_time
        delta = (hours * 3600 + minutes * 60 + seconds) - (
            start.hour * 3600 + start.minute * 60 + start.second
        )
        return float(delta + 86400 if delta < -1 else delta)

    @property
    def describes(self) -> str:
        if self.known:
            return "Times are clock times."
        return (
            "The time the recording started is not known, so times are positions "
            "in the video (HH:MM:SS from its first frame), not times of day."
        )

    @classmethod
    def for_video(cls, start_time: datetime | None, duration: float,
                  now: datetime | None = None) -> Timebase:
        if start_time is None:
            return cls(now or utcnow(), known=False)
        multi_day = (start_time + timedelta(seconds=duration)).date() != start_time.date()
        return cls(start_time, known=True, multi_day=multi_day)
