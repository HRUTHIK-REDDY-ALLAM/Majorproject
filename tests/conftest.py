"""Fixtures shared by the tests: a temporary database, a case with
evidence filed under it, and a small generated video."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

GATE_START = datetime(2026, 11, 10, 14, 0, 0)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """No test may reach the AI provider, even where a key is configured:
    a test that needs a model replaces it with a stand-in."""
    from detective_ai import llm

    def blocked(*args, **kwargs):
        raise AssertionError("A test tried to call the AI provider.")

    monkeypatch.setattr(llm, "_post", blocked)


@pytest.fixture
def database(tmp_path):
    """The shared database, pointed at an empty temporary SQLite file."""
    from detective_ai.api.routes.evidence import forget_videos
    from detective_ai.ingestion import video_jobs
    from detective_ai.storage.database import db

    db.__init__(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    db.init_db()
    forget_videos()
    with video_jobs._lock:
        video_jobs._jobs.clear()
    yield db
    db._engine.dispose()  # release the file, so the directory can be removed


def _clock(seconds: float) -> str:
    return (GATE_START + timedelta(seconds=seconds)).strftime("%H:%M:%S")


@pytest.fixture
def gate_case(database):
    """Files a 35-minute recording of a gate under a case, with one
    access-log entry and one witness statement.

    P1 comes to the gate at 14:06 and again, carrying a blue bucket, at
    14:18; at 14:30 there is movement that only the detector saw.

    Call it as `gate_case()`; `source_path` is where the footage is kept.
    Returns the case id.
    """

    def create(case_id: str = "case-1", source_path: str = "",
               description: str = "Was the gate forced?") -> str:
        clips = [
            (0, 360, 420, True, "P1 (white top) walks to the gate and reaches up at the wall.",
             {"people": ["P1"], "priority": 3.0, "tiles": [361.0, 380.0, 400.0]}),
            (1, 1080, 1140, True, "P1 comes back carrying a blue bucket and sets it down.",
             {"people": ["P1"], "priority": 2.0}),
            (2, 1800, 1822, False, "Movement for about 12s; up to 1 person detected.",
             {"max_people": 1, "active_seconds": 12.0}),
        ]
        with database.session() as session:
            database.insert_case(
                session, id=case_id, title="Gate camera", description=description,
                status="evidence_ingested", phase="ingestion",
            )
            database.insert_evidence(
                session, id=f"{case_id}-summary", type="video_frame", source="GATE",
                timestamp=GATE_START, confidence_score=0.9,
                description="Camera GATE: the full account of the recording.",
                metadata_={
                    "case_id": case_id, "is_video_summary": True, "video_id": f"{case_id}-vid",
                    "duration_s": 2100.0, "time_kind": "clock",
                    "start_time": GATE_START.isoformat(), "clock_source": "given at upload",
                    "summary": "One person comes to the gate twice.",
                    "setting": "A gated yard seen from above.",
                    "clips_total": 3, "clips_vision": 2, "activity_seconds": 142.0,
                    "distinct_people_observed": 1, "source_name": "gate.mp4",
                    "source_path": source_path, "frame_w": 320, "frame_h": 240,
                    "people": [{"id": "P1", "look": "white top, dark trousers",
                                "first_seen": "14:06:00", "last_seen": "14:19:00",
                                "clips": [0, 1], "uncertain_matches": 0}],
                },
            )
            for index, start, end, described, text, extra in clips:
                database.insert_evidence(
                    session, id=f"{case_id}-clip{index}", type="video_frame", source="GATE",
                    timestamp=GATE_START + timedelta(seconds=start),
                    confidence_score=0.85 if described else 0.5,
                    description=f"[{_clock(start)}-{_clock(end)}] Camera GATE: {text}",
                    metadata_={
                        "case_id": case_id, "is_video_clip": True,
                        "video_id": f"{case_id}-vid", "clip_index": index,
                        "start_s": float(start), "end_s": float(end),
                        "end_time": (GATE_START + timedelta(seconds=end)).isoformat(),
                        "t_start": _clock(start), "t_end": _clock(end),
                        "time_kind": "clock", "vision_reviewed": described, **extra,
                    },
                )
            database.insert_access_log(
                session, id=f"{case_id}-log1", person_id="P001", person_name="A. Kumar",
                location="Main Entrance", action="entry",
                timestamp=GATE_START + timedelta(minutes=5, seconds=40),
                metadata_={"case_id": case_id},
            )
            database.insert_statement(
                session, id=f"{case_id}-st1", source="Guard",
                text="I think the delivery driver forced the gate.",
                timestamp=GATE_START + timedelta(hours=2),
                event_time=GATE_START + timedelta(minutes=10), reliability_score=0.4,
                metadata_={"case_id": case_id},
            )
        return case_id

    return create


@pytest.fixture
def crossing_video(tmp_path):
    """40 s of video, 10 frames a second, 320x240: a red block crosses the
    picture at 10-16 s and a yellow one at 30-33 s. Nothing else moves."""
    import cv2
    import numpy as np

    path = tmp_path / "crossing.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    rng = np.random.default_rng(0)
    background = np.full((240, 320, 3), 90, np.uint8)
    for i in range(400):
        t = i / 10
        frame = cv2.add(background, rng.integers(0, 4, background.shape, dtype=np.uint8))
        if 10 <= t < 16:
            x = int(20 + (t - 10) * 40)
            cv2.rectangle(frame, (x, 90), (x + 40, 200), (30, 30, 200), -1)
        if 30 <= t < 33:
            x = int(240 - (t - 30) * 50)
            cv2.rectangle(frame, (x, 70), (x + 30, 190), (200, 200, 30), -1)
        writer.write(frame)
    writer.release()
    return path
