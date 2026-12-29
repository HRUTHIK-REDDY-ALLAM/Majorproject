"""Looking at a case's evidence: what was ingested, and frames of the footage."""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from pathlib import Path

from fastapi import APIRouter, Query
from fastapi.responses import Response

from detective_ai.api.schemas import StatusResponse
from detective_ai.config import settings
from detective_ai.storage.case_context import CaseEvidence
from detective_ai.storage.database import EvidenceRow, db

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["Evidence"])

# video_id -> where its footage is kept. Looked up once: the frame endpoint
# is called for every thumbnail on a page.
_video_paths: dict[str, str] = {}
# Encoded frames, most recently used last.
_frame_cache: OrderedDict[tuple[str, float, int], bytes] = OrderedDict()
_FRAME_CACHE_SIZE = 300
_cache_lock = threading.Lock()


def forget_videos() -> None:
    """Drop cached paths and frames (after a case or all data is deleted)."""
    with _cache_lock:
        _video_paths.clear()
        _frame_cache.clear()


def _video_path(video_id: str) -> str:
    """Where a video's footage is, or '' if it was not kept or is gone.

    The path always comes from the database, never from the request.
    """
    with _cache_lock:
        cached = _video_paths.get(video_id)
    if cached is not None:
        return cached if Path(cached).exists() else ""
    path = ""
    with db.session() as session:
        for row in session.query(EvidenceRow).filter_by(type="video_frame").all():
            meta = row.metadata_ or {}
            if meta.get("is_video_summary") and meta.get("video_id") == video_id:
                path = str(meta.get("source_path") or "")
                break
    with _cache_lock:
        _video_paths[video_id] = path
    return path if path and Path(path).exists() else ""


@router.get("/cases/{case_id}/evidence", response_model=StatusResponse)
def case_evidence(case_id: str):
    """Everything ingested for a case: each recording with its clips in
    time order, the people seen, access logs and statements."""
    from detective_ai.ingestion import video_jobs

    with db.session() as session:
        case = db.get_case(session, case_id)
        if not case:
            return StatusResponse(status="error", message=f"Case {case_id} not found")
        overview = CaseEvidence.load(session, case_id).overview()
        overview["case"] = {
            "id": case.id, "title": case.title, "description": case.description or "",
            "status": case.status, "phase": case.phase,
        }
    overview["processing"] = [
        {"job_id": job.id, "filename": job.filename, "progress": job.progress,
         "message": job.message}
        for job in video_jobs.active_jobs(case_id)
    ]
    return StatusResponse(status="success", message="Evidence loaded", data=overview)


@router.get("/video/{video_id}/frame")
def video_frame(
    video_id: str,
    t: float = Query(0.0, ge=0.0, description="Seconds from the start of the video"),
    w: int = Query(480, ge=96, le=1280, description="Width in pixels"),
):
    """One frame of an ingested video, as a JPEG."""
    import cv2

    from detective_ai.ingestion.video_scan import fetch_frames_at

    key = (video_id, round(t, 1), w)
    with _cache_lock:
        data = _frame_cache.get(key)
        if data is not None:
            _frame_cache.move_to_end(key)
    if data is None:
        path = _video_path(video_id)
        if not path:
            return Response(status_code=404, content=b"", media_type="image/jpeg")
        frames = fetch_frames_at(path, [key[1]], width=w)
        frame = frames.get(round(key[1], 3))
        if frame is None:
            return Response(status_code=404, content=b"", media_type="image/jpeg")
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            return Response(status_code=500, content=b"", media_type="image/jpeg")
        data = buf.tobytes()
        with _cache_lock:
            _frame_cache[key] = data
            while len(_frame_cache) > _FRAME_CACHE_SIZE:
                _frame_cache.popitem(last=False)
    return Response(
        content=data, media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@router.get("/system/status")
def system_status():
    """Which models do which job, and how much of each one's free budget
    this server has used since it started."""
    from detective_ai import llm

    return {
        "ai_configured": llm.is_configured(),
        "vision_enabled": settings.vision_enabled,
        "models": {
            "vision": settings.vision_model,
            "video_summaries": settings.video_summary_model,
            "investigator_and_reporter": settings.agent_model,
            "critic": settings.critic_model,
            "auditor": settings.verifier_model,
            "questions": settings.qa_model,
            "fallback": settings.groq_model,
        },
        "limits": {
            "vision_calls_per_video": settings.video_vision_max_calls,
            "frames_per_call": settings.video_frames_per_segment,
            "image_charge_tokens": llm.IMAGE_RATE_CHARGE,
        },
        "usage": llm.usage_snapshot(),
        "database": "postgresql" if db.is_postgres else "sqlite",
        "keeps_footage": settings.video_keep_source,
    }
