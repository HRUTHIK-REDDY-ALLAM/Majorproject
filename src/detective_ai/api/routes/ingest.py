"""Evidence ingestion API routes."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import APIRouter, BackgroundTasks, File, Form, UploadFile

from detective_ai.api.schemas import IngestLogsRequest, IngestStatementRequest, StatusResponse
from detective_ai.config import settings
from detective_ai.ingestion.log_processor import process_access_logs
from detective_ai.ingestion.statement_processor import process_statement

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/ingest", tags=["Ingestion"])


_UPLOAD_CHUNK = 1024 * 1024
# How many vision calls each level of detail may spend on one video. A call
# is one contact sheet of about 16 frames; the free tier allows fewer than
# three a minute and about 75 a day.
DETAIL_LEVELS = {"quick": 12, "standard": None, "thorough": 60}


def _parse_start_time(value: str) -> datetime | None:
    """A recording start time from a form field. Empty means "not known"."""
    value = (value or "").strip()
    if not value:
        return None
    moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    # Stored as a naive wall-clock time: it is the time on the camera.
    return moment.replace(tzinfo=None)


@router.post("/video", response_model=StatusResponse)
async def ingest_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    camera_id: str = Form(""),
    start_time: str = Form(""),
    case_id: str = Form(""),
    detail: str = Form("standard"),
):
    """Upload a video of any length; processing runs as a background job.

    Returns a job id straight away. Poll GET /api/v1/ingest/video/jobs/{id}
    for progress.

    - camera_id: a name for the camera. Left empty, the name printed on the
      picture is used if there is one.
    - start_time: the clock time of the first frame (ISO format). Left
      empty, it is read from the camera's on-screen clock; if that cannot
      be read reliably, moments are named by their position in the video.
    - detail: quick | standard | thorough: how many vision calls to spend.

    For very large files (hours of footage) the local command-line tool
    avoids the upload entirely:
    python -m detective_ai.ingestion.video_pipeline <file> --case-id <id>
    """
    from detective_ai.ingestion import video_jobs
    from detective_ai.ingestion.video_pipeline import ensure_case

    case_id = case_id.strip() or str(uuid.uuid4())
    camera_id = camera_id.strip()[:60]
    try:
        parsed_start_time = _parse_start_time(start_time)
    except ValueError:
        return StatusResponse(
            status="error",
            message=f"start_time must be ISO format (e.g. 2026-11-09T14:00:00), got '{start_time}'",
        )
    detail = detail.strip().lower() or "standard"
    if detail not in DETAIL_LEVELS:
        return StatusResponse(
            status="error",
            message=f"detail must be one of {', '.join(DETAIL_LEVELS)}, got '{detail}'",
        )

    filename = file.filename or "video"
    try:
        ensure_case(
            case_id,
            f"Case – {Path(filename).stem}",
            f"Auto-created when video '{filename}' was ingested.",
        )
    except Exception as e:
        logger.error(f"Could not create case {case_id}: {e}")
        return StatusResponse(status="error", message=f"Failed to create case: {e}")

    # Stream to disk in chunks: a multi-hour recording is several GB and
    # must never be read into memory in one go. It is written inside the
    # app's own video folder so that keeping it afterwards is a rename,
    # not a second copy.
    suffix = Path(filename).suffix or ".mp4"
    try:
        settings.video_dir.mkdir(parents=True, exist_ok=True)
        upload_dir: str | None = str(settings.video_dir)
    except OSError:
        upload_dir = None  # fall back to the system temporary directory
    with NamedTemporaryFile(delete=False, suffix=suffix, prefix="upload_",
                            dir=upload_dir) as tmp:
        while chunk := await file.read(_UPLOAD_CHUNK):
            tmp.write(chunk)
        tmp_path = tmp.name

    job = video_jobs.create_job(case_id, camera_id, filename)
    background_tasks.add_task(
        video_jobs.run_job, job.id, tmp_path, parsed_start_time, True, DETAIL_LEVELS[detail]
    )
    return StatusResponse(
        status="success",
        message="Video uploaded - processing started",
        data={
            "job_id": job.id,
            "case_id": case_id,
            "camera_id": camera_id,
            "status": job.status,
        },
    )


@router.get("/video/jobs/{job_id}", response_model=StatusResponse)
async def video_job_status(job_id: str):
    """Progress of a video processing job."""
    from detective_ai.ingestion import video_jobs

    job = video_jobs.get_job(job_id)
    if job is None:
        return StatusResponse(
            status="error",
            message="Job not found (job status is kept in memory and is lost on restart; "
                    "any evidence already stored is unaffected).",
        )
    return StatusResponse(status="success", message=job.message, data=job.to_dict())


def _ensure_case(case_id: str, title: str, description: str) -> None:
    from detective_ai.ingestion.video_pipeline import ensure_case

    ensure_case(case_id, title, description)


@router.post("/logs", response_model=StatusResponse)
def ingest_logs(request: IngestLogsRequest):
    """Upload and process access control logs."""
    try:
        case_id = request.case_id or str(uuid.uuid4())
        _ensure_case(
            case_id, f"Case – access logs from {request.source}",
            f"Auto-created when access logs from '{request.source}' were ingested.",
        )
        entries = process_access_logs(
            content=request.content,
            format=request.format,
            source=request.source,
            case_id=case_id,
        )
        return StatusResponse(
            status="success",
            message=f"Processed {len(entries)} access log entries",
            data={"entry_count": len(entries), "case_id": case_id},
        )
    except Exception as e:
        logger.error(f"Log ingestion failed: {e}")
        return StatusResponse(status="error", message=str(e))


@router.post("/statements", response_model=StatusResponse)
def ingest_statement(request: IngestStatementRequest):
    """Upload and process a witness statement."""
    try:
        case_id = request.case_id or str(uuid.uuid4())
        _ensure_case(
            case_id, f"Case – statement from {request.source}",
            f"Auto-created when witness statement from '{request.source}' was ingested.",
        )
        statement = process_statement(
            text=request.text,
            source=request.source,
            statement_time=request.timestamp,
            event_time=request.event_time,
            reliability_score=request.reliability_score,
            case_id=case_id,
        )
        return StatusResponse(
            status="success",
            message=f"Statement from {request.source} stored",
            data={"statement_id": statement.id, "case_id": case_id},
        )
    except Exception as e:
        logger.error(f"Statement ingestion failed: {e}")
        return StatusResponse(status="error", message=str(e))
