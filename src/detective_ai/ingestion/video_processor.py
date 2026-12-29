"""Video processing helpers: object detection, scene geometry, narratives.

`detect_objects_best` (YOLO → DNN MobileNet-SSD → HOG fallback) is the
detector the long-video scan uses. `process_video` is the ingestion entry
point; the pipeline itself lives in `video_pipeline`.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from detective_ai.config import settings

logger = logging.getLogger(__name__)

# ── HOG Person Detector (last-resort fallback) ────────────────────────────────

_hog_detector = None


def _get_hog_detector():
    """Lazy-load the OpenCV HOG person detector."""
    global _hog_detector
    if _hog_detector is None:
        _hog_detector = cv2.HOGDescriptor()
        _hog_detector.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        logger.info("OpenCV HOG person detector initialized.")
    return _hog_detector


_yolo_usable: bool | None = None  # None until the first attempt


def _try_yolo_detect(frame: np.ndarray) -> list[dict] | None:
    """Try YOLO detection if ultralytics is installed; return None otherwise.

    The outcome of the first attempt is remembered: this runs once a second
    of footage, and re-trying a failed import every time costs more than
    the detection it falls back to.
    """
    global _yolo_usable
    if _yolo_usable is False:
        return None
    try:
        from detective_ai.cv.detector import detect_objects

        detections = detect_objects(frame)
        _yolo_usable = True
        return detections
    except Exception as e:
        # Not installed, or it could not start at all: stop trying. A
        # failure on one frame after it has worked is not held against it.
        if isinstance(e, ImportError) or _yolo_usable is None:
            if _yolo_usable is None:
                logger.info(f"YOLO detector not available ({type(e).__name__}); "
                            f"using the bundled MobileNet-SSD detector.")
            _yolo_usable = False
        return None


def _try_dnn_detect(frame: np.ndarray) -> list[dict] | None:
    """Try DNN MobileNet-SSD detection; return None if unavailable."""
    try:
        from detective_ai.cv.dnn_detector import detect_objects_dnn, is_available
        if not is_available():
            return None
        return detect_objects_dnn(frame, confidence_threshold=0.35)
    except Exception as e:
        logger.warning(f"DNN detection failed: {e}")
        return None


def detect_persons_hog(
    frame: np.ndarray,
    confidence_threshold: float = 0.3,
) -> list[dict]:
    """Detect persons in a frame using OpenCV HOG (last-resort fallback).

    Returns:
        List of detection dicts with bbox and confidence info.
    """
    hog = _get_hog_detector()

    # Resize for speed if needed
    h, w = frame.shape[:2]
    scale = 1.0
    if w > 640:
        scale = 640 / w
        frame_resized = cv2.resize(frame, (640, int(h * scale)))
    else:
        frame_resized = frame

    boxes, weights = hog.detectMultiScale(
        frame_resized,
        winStride=(4, 4),
        padding=(8, 8),
        scale=1.02,
    )

    detections = []
    for i, (x, y, bw, bh) in enumerate(boxes):
        conf = float(weights[i]) if i < len(weights) else 0.5
        if conf < confidence_threshold:
            continue

        # Scale back to original coordinates
        detections.append({
            "bbox_x": x / scale,
            "bbox_y": y / scale,
            "bbox_w": bw / scale,
            "bbox_h": bh / scale,
            "confidence": min(conf, 1.0),
            "label": "person",
            "class_id": 0,
            "class_name": "person",
        })

    return detections


def detect_objects_best(frame: np.ndarray) -> list[dict]:
    """Detect objects using the best available detector.

    Priority: YOLO → DNN MobileNet-SSD → HOG (person-only fallback).
    """
    # 1. Try YOLO (best, but requires ultralytics)
    detections = _try_yolo_detect(frame)
    if detections is not None:
        logger.debug(f"YOLO detected {len(detections)} objects")
        return detections

    # 2. Try DNN MobileNet-SSD (good, no extra deps)
    detections = _try_dnn_detect(frame)
    if detections is not None:
        logger.debug(f"DNN detected {len(detections)} objects")
        return detections

    # 3. Fall back to HOG (person-only, unreliable)
    detections = detect_persons_hog(frame)
    logger.debug(f"HOG detected {len(detections)} objects")
    return detections


# ── Scene Analysis ────────────────────────────────────────────────────────────


def _classify_frame_region(bbox_x: float, bbox_y: float,
                           bbox_w: float, bbox_h: float,
                           frame_w: int, frame_h: int) -> str:
    """Classify where in the frame a detection is located using bbox center."""
    cx = bbox_x + bbox_w / 2
    cy = bbox_y + bbox_h / 2

    # Horizontal thirds
    if cx < frame_w * 0.33:
        h_pos = "left side"
    elif cx < frame_w * 0.66:
        h_pos = "center"
    else:
        h_pos = "right side"

    # Vertical thirds
    if cy < frame_h * 0.33:
        v_pos = "upper"
    elif cy < frame_h * 0.66:
        v_pos = "middle"
    else:
        v_pos = "lower"

    # Simplify
    if v_pos == "middle" and h_pos == "center":
        return "center of frame"
    return f"{v_pos}-{h_pos} of frame"


def _estimate_relative_size(bbox_w: float, bbox_h: float,
                            frame_w: int, frame_h: int) -> str:
    """Estimate if a detected object is close/far based on bounding box size."""
    area_ratio = (bbox_w * bbox_h) / (frame_w * frame_h)
    if area_ratio > 0.15:
        return "close to camera"
    elif area_ratio > 0.04:
        return "at moderate distance"
    else:
        return "far from camera"


def _describe_scene_brightness(frame: np.ndarray) -> str:
    """Describe the overall lighting of the scene."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = np.mean(gray) / 255.0
    if brightness < 0.15:
        return "very dark/nighttime"
    elif brightness < 0.3:
        return "dimly lit"
    elif brightness > 0.85:
        return "very bright/overexposed"
    elif brightness > 0.7:
        return "brightly lit"
    else:
        return "normally lit"


def _compute_motion_score(prev_frame: np.ndarray | None,
                          curr_frame: np.ndarray) -> float:
    """Compute a motion score between two consecutive frames (0-1)."""
    if prev_frame is None:
        return 0.0

    try:
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

        # Resize for speed
        small_size = (160, 120)
        prev_small = cv2.resize(prev_gray, small_size)
        curr_small = cv2.resize(curr_gray, small_size)

        # Frame difference
        diff = cv2.absdiff(prev_small, curr_small)
        motion = np.mean(diff) / 255.0
        return min(1.0, motion * 5)  # Scale up for sensitivity
    except Exception:
        return 0.0


def analyze_frame(
    frame: np.ndarray,
    frame_number: int,
    timestamp: datetime,
    camera_id: str,
    prev_frame: np.ndarray | None = None,
) -> dict:
    """Analyze a single frame: detect objects, describe the scene richly.

    Returns a dict with detections list and a human-readable scene description.
    """
    h, w = frame.shape[:2]

    # Run detection using best available detector
    detections = detect_objects_best(frame)

    # Categorize detections
    person_count = sum(1 for d in detections if d.get("label") == "person")
    vehicle_count = sum(1 for d in detections if d.get("label") == "vehicle")
    animal_count = sum(1 for d in detections if d.get("label") == "animal")
    other_objects = [d for d in detections if d.get("label") not in ("person", "vehicle", "animal")]

    # Scene lighting
    lighting = _describe_scene_brightness(frame)

    # Motion between frames
    motion_score = _compute_motion_score(prev_frame, frame)
    motion_desc = ""
    if motion_score > 0.3:
        motion_desc = "significant movement detected"
    elif motion_score > 0.1:
        motion_desc = "some movement detected"

    # Build rich description parts
    parts = []

    # Describe people
    if person_count > 0:
        person_details = []
        for d in detections:
            if d.get("label") == "person":
                region = _classify_frame_region(
                    d["bbox_x"], d["bbox_y"], d["bbox_w"], d["bbox_h"], w, h
                )
                distance = _estimate_relative_size(d["bbox_w"], d["bbox_h"], w, h)
                conf_pct = int(d["confidence"] * 100)
                person_details.append(f"{region} ({distance}, {conf_pct}% conf)")

        if person_count == 1:
            parts.append(f"1 person detected at {person_details[0]}")
        else:
            details_str = "; ".join(person_details[:5])
            parts.append(f"{person_count} people detected: {details_str}")

    # Describe vehicles
    if vehicle_count > 0:
        vehicle_details = []
        for d in detections:
            if d.get("label") == "vehicle":
                class_name = d.get("class_name", "vehicle")
                region = _classify_frame_region(
                    d["bbox_x"], d["bbox_y"], d["bbox_w"], d["bbox_h"], w, h
                )
                vehicle_details.append(f"{class_name} at {region}")

        parts.append(f"{vehicle_count} vehicle(s): {', '.join(vehicle_details[:5])}")

    # Describe animals
    if animal_count > 0:
        animal_details = []
        for d in detections:
            if d.get("label") == "animal":
                class_name = d.get("class_name", "animal")
                animal_details.append(class_name)
        parts.append(f"Animal(s) detected: {', '.join(animal_details[:3])}")

    # Describe other notable objects
    if other_objects:
        obj_names = [d.get("class_name", d.get("label", "object")) for d in other_objects[:3]]
        parts.append(f"Other objects: {', '.join(obj_names)}")

    # No detections fallback
    if not detections:
        parts.append(f"no people or vehicles detected ({lighting} scene)")

    # Add motion info
    if motion_desc:
        parts.append(motion_desc)

    # Compute frame quality
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean_brightness = np.mean(gray) / 255.0
    contrast = np.std(gray) / 128.0
    resolution_score = min(1.0, (h * w) / (1920 * 1080))
    brightness_score = 1.0 - abs(mean_brightness - 0.5) * 2
    contrast_score = min(1.0, contrast)
    quality = round(0.3 * resolution_score + 0.4 * brightness_score + 0.3 * contrast_score, 3)

    time_str = timestamp.strftime("%H:%M:%S")
    description = f"[{time_str}] Camera {camera_id}, frame {frame_number}: {'; '.join(parts)}"

    return {
        "detections": detections,
        "person_count": person_count,
        "vehicle_count": vehicle_count,
        "animal_count": animal_count,
        "other_object_count": len(other_objects),
        "motion_score": motion_score,
        "lighting": lighting,
        "description": description,
        "quality": quality,
        "timestamp": timestamp,
        "frame_number": frame_number,
        "frame_w": w,
        "frame_h": h,
    }


def _describe_track_movement(track, frame_w: int, frame_h: int) -> str:
    """Describe where a tracked object started, ended, and how far it moved."""
    if not track.positions:
        return "position unknown"

    _, start_x, start_y = track.positions[0]
    _, end_x, end_y = track.positions[-1]

    def region(cx: float, cy: float) -> str:
        h_pos = (
            "left" if cx < frame_w * 0.33
            else "center" if cx < frame_w * 0.66
            else "right"
        )
        v_pos = (
            "upper" if cy < frame_h * 0.33
            else "middle" if cy < frame_h * 0.66
            else "lower"
        )
        return "center" if (h_pos == "center" and v_pos == "middle") else f"{v_pos}-{h_pos}"

    start_region = region(start_x, start_y)
    end_region = region(end_x, end_y)

    # Movement is only meaningful relative to frame size.
    dist = ((end_x - start_x) ** 2 + (end_y - start_y) ** 2) ** 0.5
    diagonal = (frame_w**2 + frame_h**2) ** 0.5
    moved_ratio = dist / diagonal if diagonal else 0.0

    if moved_ratio < 0.1:
        return f"remained around the {start_region} of the frame"
    return f"moved from the {start_region} to the {end_region} of the frame"


def _summarize_secondary_objects(
    frame_analyses: list[dict],
    min_frames: int = 2,
) -> tuple[list[str], list[str]]:
    """Group non-person detections by class, separating reliable sightings
    from single-frame blips that are most likely false positives.

    Returns (confirmed_lines, low_confidence_lines).
    """
    per_class_frames: dict[str, set[int]] = {}
    per_class_label: dict[str, str] = {}

    for analysis in frame_analyses:
        frame_number = analysis.get("frame_number", 0)
        for det in analysis.get("detections", []):
            if det.get("label") == "person":
                continue
            class_name = det.get("class_name", det.get("label", "object"))
            per_class_frames.setdefault(class_name, set()).add(frame_number)
            per_class_label[class_name] = det.get("label", "object")

    confirmed, low_conf = [], []
    for class_name, frames_seen in sorted(
        per_class_frames.items(), key=lambda kv: -len(kv[1])
    ):
        count = len(frames_seen)
        label = per_class_label.get(class_name, "object")
        line = f"{class_name} ({label}): detected in {count} frame(s)"
        if count >= min_frames:
            confirmed.append(line)
        else:
            low_conf.append(line)
    return confirmed, low_conf


def build_video_narrative(
    frame_analyses: list[dict],
    camera_id: str,
    tracks: list | None = None,
) -> str:
    """Build a consolidated, evidence-grade narrative from frame analyses.

    Reports tracked individuals rather than raw per-frame counts (which
    flicker with detector noise), flags weakly-supported detections, and
    states the limits of the analysis so downstream agents do not treat
    geometry as proof of behaviour.
    """
    if not frame_analyses:
        return f"Camera {camera_id}: No frames analyzed."

    total_frames = len(frame_analyses)
    frame_w = frame_analyses[0].get("frame_w", 640)
    frame_h = frame_analyses[0].get("frame_h", 480)

    start_ts = frame_analyses[0]["timestamp"]
    end_ts = frame_analyses[-1]["timestamp"]
    duration_s = max(0.0, (end_ts - start_ts).total_seconds())

    tracks = tracks or []
    person_tracks = [t for t in tracks if t.label == "person"]

    parts: list[str] = []
    parts.append(
        f"Camera {camera_id} footage analysis: {total_frames} frames examined, "
        f"covering {start_ts.strftime('%H:%M:%S')} to {end_ts.strftime('%H:%M:%S')} "
        f"({duration_s:.0f} seconds)."
    )

    # -- Scene conditions -------------------------------------------------
    lighting_modes = [f.get("lighting", "unknown") for f in frame_analyses]
    most_common_lighting = max(set(lighting_modes), key=lighting_modes.count)
    motion_scores = [f.get("motion_score", 0) for f in frame_analyses]
    avg_motion = sum(motion_scores) / len(motion_scores) if motion_scores else 0

    if avg_motion > 0.2:
        activity = "significant movement throughout"
    elif avg_motion > 0.05:
        activity = "moderate activity"
    else:
        activity = "a largely static scene"

    parts.append("")
    parts.append("## Scene conditions")
    parts.append(f"- Lighting: {most_common_lighting}")
    parts.append(f"- Activity level: {activity}")
    parts.append(f"- Frame resolution: {frame_w}x{frame_h}")

    # -- People -----------------------------------------------------------
    parts.append("")
    parts.append("## Movement detected (approximate — object detector only)")
    parts.append(
        "No visual scene understanding was available for this footage, so the "
        "figures below come from frame-by-frame object detection alone."
    )

    if not person_tracks:
        parts.append("- No people were reliably tracked in this footage.")
    else:
        occupancy = [
            sum(1 for t in person_tracks if t.first_frame <= f.get("frame_number", 0) <= t.last_frame)
            for f in frame_analyses
        ]
        typical = max(set(occupancy), key=occupancy.count) if occupancy else 0
        parts.append(
            f"- The detector formed {len(person_tracks)} movement track(s). A track "
            f"is NOT a person: one person is split into several tracks whenever "
            f"they are briefly missed, turn away, or overlap something. Treat "
            f"this as an upper bound, never as the number of people."
        )
        parts.append(
            f"- At any one moment the detector saw typically {typical} person(s) "
            f"(range {min(occupancy)}-{max(occupancy)}). This is usually much "
            f"closer to the true number of people present than the track count."
        )
        parts.append("")
        for t in person_tracks:
            present_s = max(0.0, (t.last_time - t.first_time).total_seconds())
            movement = _describe_track_movement(t, frame_w, frame_h)
            parts.append(
                f"- Track {t.track_id}: first seen {t.first_time.strftime('%H:%M:%S')}, "
                f"last seen {t.last_time.strftime('%H:%M:%S')} "
                f"(visible ~{present_s:.0f}s across {t.hits} frames); {movement}."
            )

    # -- Other objects ----------------------------------------------------
    confirmed_objs, weak_objs = _summarize_secondary_objects(frame_analyses)
    if confirmed_objs or weak_objs:
        parts.append("")
        parts.append("## Other objects detected")
        for line in confirmed_objs:
            parts.append(f"- {line}")
        for line in weak_objs:
            parts.append(
                f"- {line} - appeared too briefly to be reliable; "
                f"likely a false detection and should not be treated as established fact."
            )

    # -- Limitations ------------------------------------------------------
    parts.append("")
    parts.append("## Limitations of this analysis")
    parts.append(
        "- The automated detector locates people and objects; it does NOT "
        "identify who anyone is. Track numbers are labels only and carry no "
        "identity. Do NOT report the track count as a number of people."
    )
    parts.append(
        "- Detections can be missed or duplicated, especially when people "
        "overlap, are partially hidden, or the scene is poorly lit."
    )
    parts.append(
        "- No visual scene description was available for this footage, so "
        "nothing is known about what people were physically doing. Do not "
        "infer actions, intent, or wrongdoing from positions alone."
    )
    parts.append(
        "- Timestamps are derived from the video start time supplied at upload "
        "and are only as accurate as that value."
    )

    return "\n".join(parts)


# ── Frame Extraction ──────────────────────────────────────────────────────────


def extract_frames(
    video_path: str | Path,
    fps: int | None = None,
    max_frames: int | None = None,
) -> list[dict]:
    """Extract frames from a video file at a given FPS rate.

    Args:
        video_path: Path to the video file.
        fps: Frames per second to extract. Defaults to config value.
        max_frames: Maximum number of frames to extract.

    Returns:
        List of dicts with 'frame' (numpy array), 'frame_number', 'timestamp_offset'.
    """
    fps = fps or settings.frame_extraction_fps
    video_path = Path(video_path)

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = max(1, int(video_fps / fps))

    frames = []
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            timestamp_offset = frame_idx / video_fps
            frames.append({
                "frame": frame,
                "frame_number": frame_idx,
                "timestamp_offset": timestamp_offset,
            })

            if max_frames and len(frames) >= max_frames:
                break

        frame_idx += 1

    cap.release()
    logger.info(
        f"Extracted {len(frames)} frames from {video_path.name} "
        f"(total: {total_frames}, interval: {frame_interval})"
    )
    return frames


# ── Main Processing Pipeline ─────────────────────────────────────────────────


def process_video(
    video_path: str | Path,
    camera_id: str = "",
    start_time: datetime | None = None,
    case_id: str = "",
    progress=None,
) -> dict:
    """Process a video of any length into case evidence.

    Delegates to the event-driven pipeline (video_pipeline): a CPU scan of
    the whole recording, the vision model only on stretches with activity,
    and summaries per period. Frames are streamed, never all held in memory,
    so this works the same for a 30-second clip and a 10-hour recording.
    """
    from detective_ai.ingestion.video_pipeline import process_video_file

    return process_video_file(
        video_path, camera_id, start_time, case_id=case_id, progress=progress
    )
