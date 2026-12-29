"""Background jobs for video ingestion.

A long recording takes a while to process (one decode pass on the CPU, then
vision calls paced to the free tier's per-minute limit), far longer than an
HTTP request should stay open. The upload returns a job id at once; the job
runs in a worker thread and the frontend polls its progress.

Jobs run one at a time: the scan is CPU-bound, so two at once would each run
at half speed and both hit the same per-minute API limits. The registry is
in memory, so job status (not the stored evidence) is lost on restart.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from detective_ai.core.timeutil import utcnow
from detective_ai.storage.database import db

logger = logging.getLogger(__name__)


@dataclass
class VideoJob:
    id: str
    case_id: str
    camera_id: str
    filename: str
    status: str = "queued"  # queued | running | completed | failed
    stage: str = "queued"
    progress: float = 0.0
    message: str = "Waiting for the previous video to finish"
    result: dict | None = None
    error: str | None = None
    created_at: str = field(default_factory=lambda: utcnow().isoformat())
    updated_at: str = field(default_factory=lambda: utcnow().isoformat())
    started: float | None = None  # time.monotonic() when processing began

    def to_dict(self) -> dict:
        data = asdict(self)
        started = data.pop("started")
        data["elapsed_seconds"] = round(time.monotonic() - started, 1) if started else 0.0
        return data


_jobs: dict[str, VideoJob] = {}
_lock = threading.Lock()
_run_slot = threading.Semaphore(1)
_MAX_KEPT = 50


def create_job(case_id: str, camera_id: str, filename: str) -> VideoJob:
    job = VideoJob(id=str(uuid.uuid4()), case_id=case_id, camera_id=camera_id,
                   filename=filename)
    with _lock:
        _jobs[job.id] = job
        if len(_jobs) > _MAX_KEPT:
            finished = [j for j in _jobs.values() if j.status in ("completed", "failed")]
            for old in sorted(finished, key=lambda j: j.updated_at)[: len(_jobs) - _MAX_KEPT]:
                _jobs.pop(old.id, None)
    return job


def get_job(job_id: str) -> VideoJob | None:
    with _lock:
        return _jobs.get(job_id)


def active_jobs(case_id: str | None = None) -> list[VideoJob]:
    """Jobs still queued or running (for one case, or all)."""
    with _lock:
        return [
            j for j in _jobs.values()
            if j.status in ("queued", "running") and (case_id is None or j.case_id == case_id)
        ]


def _update(job: VideoJob, **changes) -> None:
    with _lock:
        for key, value in changes.items():
            setattr(job, key, value)
        job.updated_at = utcnow().isoformat()


def run_job(
    job_id: str,
    video_path: str,
    start_time: datetime | None = None,
    delete_after: bool = True,
    vision_budget: int | None = None,
) -> None:
    """Process the uploaded file. Runs in a worker thread.

    The file is moved into the app's video folder when processing succeeds
    (so that frames can be looked at again later); `delete_after` removes
    it if it is still where it was uploaded, which it is after a failure.
    """
    from detective_ai.ingestion.video_pipeline import process_video_file

    job = get_job(job_id)
    if job is None:
        return

    with _run_slot:
        _update(job, status="running", stage="scan", started=time.monotonic(),
                message="Scanning the video for activity")
        _set_case(job.case_id, phase="video_processing")

        def progress(stage: str, fraction: float, message: str) -> None:
            _update(job, stage=stage, progress=round(fraction, 4), message=message)

        try:
            result = process_video_file(
                video_path, job.camera_id, start_time,
                case_id=job.case_id, progress=progress,
                vision_budget=vision_budget, keep="move", source_name=job.filename,
            )
            _update(job, status="completed", stage="done", progress=1.0,
                    message="Video processed", result=result,
                    camera_id=result.get("camera_id", job.camera_id))
            _set_case(
                job.case_id,
                phase="ingestion",
                status="evidence_ingested",
                description_if_empty=(
                    f"Video '{job.filename}' ingested: {result['clips']} activity "
                    f"clip(s), {result['clips_described_by_vision']} described by "
                    f"the vision model."
                ),
            )
        except Exception as e:
            logger.exception(f"Video job {job_id} failed")
            _update(job, status="failed", stage="failed", error=str(e),
                    message=f"Processing failed: {e}")
            _set_case(job.case_id, phase="ingestion")
        finally:
            if delete_after:
                Path(video_path).unlink(missing_ok=True)


def _set_case(case_id: str, description_if_empty: str = "", status: str = "",
              **fields) -> None:
    """Update the case's bookkeeping, without overwriting what the
    investigator wrote or the outcome of an investigation."""
    try:
        with db.session() as session:
            case = db.get_case(session, case_id)
            if case is None:
                return
            # A case description is the investigator's question once they
            # have set one: only fill it in when it is the automatic text.
            if description_if_empty and (
                not case.description or str(case.description).startswith(("Auto-created", "Video '"))
            ):
                fields["description"] = description_if_empty
            if status and case.status in ("pending", "evidence_ingested"):
                fields["status"] = status
            if case.status == "running" and "phase" in fields:
                fields.pop("phase")  # an investigation is using the phase
            if fields:
                db.update_case(session, case_id, **fields)
    except Exception as e:  # status bookkeeping must never fail the job
        logger.warning(f"Could not update case {case_id}: {e}")
