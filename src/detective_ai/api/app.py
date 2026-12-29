"""FastAPI application: main entry point for Detective AI."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from detective_ai.api.routes.evidence import forget_videos
from detective_ai.api.routes.evidence import router as evidence_router
from detective_ai.api.routes.ingest import router as ingest_router
from detective_ai.api.routes.investigate import counterfactual_router
from detective_ai.api.routes.investigate import router as investigate_router
from detective_ai.api.routes.qa import router as qa_router
from detective_ai.api.routes.report import report_router
from detective_ai.config import settings
from detective_ai.storage.database import EvidenceRow, InvestigationCaseRow, db

logger = logging.getLogger(__name__)


def _show_app_logs() -> None:
    """Send the app's own log lines to the server's console.

    uvicorn configures only its own loggers, so without this a server
    started with `python -m uvicorn ...` shows requests and nothing of what
    the app is doing: which stage a video is in, how long a call waited for
    the per-minute budget, which model answered for which agent. Left alone
    when logging has already been set up (a test run, or `main()` below).
    """
    package = logging.getLogger("detective_ai")
    if package.handlers or logging.getLogger().handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")
    )
    package.addHandler(handler)
    package.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
    package.propagate = False


# ── App Setup ─────────────────────────────────────────────────


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    """Runs once when the server starts (see `_startup`)."""
    _show_app_logs()
    _startup()
    yield


app = FastAPI(
    title="Detective AI",
    description="Multi-Agent Forensic Reasoning System",
    version="0.2.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    lifespan=_lifespan,
)

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ────────────────────────────────────────────────────

app.include_router(ingest_router)
app.include_router(investigate_router)
app.include_router(counterfactual_router)
app.include_router(report_router)
app.include_router(qa_router)
app.include_router(evidence_router)


# ── Static Files (Frontend) ──────────────────────────────────

def _resolve_frontend_dir() -> Path:
    """Locate the frontend directory whether running from a source checkout
    (frontend/ four levels up from this file) or from an installed package
    in a container with WORKDIR/frontend copied alongside (cwd-relative)."""
    candidates = [
        Path.cwd() / "frontend",
        Path(__file__).resolve().parent.parent.parent.parent / "frontend",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


_FRONTEND_DIR = _resolve_frontend_dir()

if _FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_FRONTEND_DIR / "static")), name="static")


# ── Health & Info ─────────────────────────────────────────────


@app.get("/api/health")
async def health():
    return {"status": "healthy", "version": app.version}


@app.get("/api/v1/cases")
def list_cases():
    """List all investigation cases."""
    with db.session() as session:
        cases = db.list_cases(session)
        return {
            "cases": [
                {
                    "id": c.id,
                    "title": c.title,
                    "description": c.description or "",
                    "status": c.status,
                    "phase": c.phase,
                    "current_round": c.current_round,
                    "created_at": c.created_at.isoformat() if c.created_at else None,
                    "completed_at": c.completed_at.isoformat() if c.completed_at else None,
                }
                for c in cases
            ]
        }


def _kept_footage(case_id: str | None = None) -> list[Path]:
    """Video files this app is keeping (for one case, or all of them).

    Only files inside the app's own video folder are ever returned: a
    recording processed from where it lives on disk (the command-line tool)
    belongs to the user and is never deleted here.
    """
    folder = settings.video_dir.resolve()
    files = []
    with db.session() as session:
        for row in session.query(EvidenceRow).filter_by(type="video_frame").all():
            meta = row.metadata_ or {}
            if not meta.get("is_video_summary") or not meta.get("source_path"):
                continue
            if case_id is not None and meta.get("case_id") != case_id:
                continue
            path = Path(str(meta["source_path"]))
            try:
                if path.resolve().parent == folder:
                    files.append(path)
            except OSError:
                continue
    return files


def _remove(files: list[Path]) -> None:
    for path in files:
        try:
            path.unlink(missing_ok=True)
        except OSError as e:
            logger.warning(f"Could not delete {path}: {e}")
    forget_videos()


@app.delete("/api/v1/cases/{case_id}")
def delete_case(case_id: str):
    """Delete a single case and all evidence, footage and reports filed under it."""
    try:
        footage = _kept_footage(case_id)
        with db.session() as session:
            deleted = db.delete_case(session, case_id)
        if not deleted:
            return {"status": "error", "message": f"Case {case_id} not found"}
        _remove(footage)
        logger.info(f"Case {case_id} deleted.")
        return {"status": "success", "message": f"Case {case_id} deleted."}
    except Exception as e:
        logger.error(f"Failed to delete case {case_id}: {e}")
        return {"status": "error", "message": f"Failed to delete case: {e}"}


@app.delete("/api/v1/clear")
def clear_all_data():
    """Clear ALL data: cases, evidence, footage, statements, logs, hypotheses,
    trajectories."""
    try:
        footage = _kept_footage()
        db.drop_all()
        db.init_db()
        _remove(footage)
        logger.info("All data cleared successfully.")
        return {"status": "success", "message": "All data has been cleared."}
    except Exception as e:
        logger.error(f"Failed to clear data: {e}")
        return {"status": "error", "message": f"Failed to clear data: {e}"}


# ── Serve Frontend ────────────────────────────────────────────


@app.get("/")
async def serve_frontend():
    """Serve the frontend application."""
    index_path = _FRONTEND_DIR / "index.html"
    if index_path.exists():
        # The page is small and changes with the code: never serve a stale one.
        return FileResponse(str(index_path), headers={"Cache-Control": "no-cache"})
    return {"message": "Detective AI API is running. Visit /api/docs for API documentation."}


# ── Startup/Shutdown ──────────────────────────────────────────


def _recover_interrupted_work() -> None:
    """Tidy up after a server that stopped mid-task.

    An investigation or a video job runs inside this process. If the
    process stopped while one was running, the case is left marked
    "running" for ever, and nothing can be started on it again.
    """
    with db.session() as session:
        for case in session.query(InvestigationCaseRow).all():
            if case.status == "running":
                db.update_case(
                    session, str(case.id), status="failed", phase="failed",
                    report_data={
                        "error": "The investigation was interrupted because the "
                                 "server stopped. Run it again."
                    },
                )
            elif case.phase == "video_processing":
                db.update_case(session, str(case.id), phase="ingestion")
    # Uploads that were never finished being processed.
    try:
        for path in settings.video_dir.glob("upload_*"):
            if time.time() - path.stat().st_mtime > 3600:
                path.unlink(missing_ok=True)
    except OSError:
        pass


def _startup() -> None:
    """Initialise the database, and tidy up after a server that stopped
    in the middle of something."""
    try:
        db.init_db()
        logger.info("Database initialized successfully.")
        _recover_interrupted_work()
    except Exception as e:
        logger.error(f"Database initialization failed: {e}")
        logger.warning("API running without database. Some features may not work.")
    if not settings.groq_api_key:
        logger.warning(
            "GROQ_API_KEY is not set: videos will be scanned for movement only, and "
            "investigations and questions are unavailable."
        )


# ── CLI Entry Point ───────────────────────────────────────────


def main():
    """Run the server from command line."""
    import uvicorn

    logging.basicConfig(level=getattr(logging, settings.log_level))
    uvicorn.run(
        "detective_ai.api.app:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=True,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
