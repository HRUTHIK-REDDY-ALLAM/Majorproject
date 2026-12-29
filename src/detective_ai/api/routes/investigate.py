"""Investigation API routes."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime

from fastapi import APIRouter, BackgroundTasks

from detective_ai.agents.common import EVIDENCE_TOKENS, INVESTIGATOR_EVIDENCE_TOKENS
from detective_ai.api.schemas import CounterfactualRequest, InvestigateRequest, StatusResponse
from detective_ai.config import settings
from detective_ai.core.timeutil import utcnow
from detective_ai.storage.case_context import CaseEvidence
from detective_ai.storage.database import HypothesisRow, TrajectoryRow, db

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/investigate", tags=["Investigation"])
counterfactual_router = APIRouter(prefix="/api/v1/counterfactual", tags=["Investigation"])


def _persist_reasoning(case_id: str, report: dict) -> None:
    """Store the hypotheses and movement segments of a finished
    investigation in their own tables (the report keeps a copy too), so
    they can be queried, for example through the MCP tools."""
    conclusion = (report.get("primary_conclusion") or {}).get("id")
    confirmed = bool((report.get("confidence_assessment") or {}).get("is_confirmed"))
    with db.session() as session:
        session.query(HypothesisRow).filter_by(case_id=case_id).delete(
            synchronize_session=False
        )
        session.query(TrajectoryRow).filter_by(case_id=case_id).delete(
            synchronize_session=False
        )
        for hypothesis in report.get("hypotheses") or []:
            if hypothesis.get("status") == "rejected":
                status = "pruned"
            elif hypothesis.get("id") == conclusion and confirmed:
                status = "confirmed"
            else:
                status = "active"
            db.insert_hypothesis(
                session,
                id=str(uuid.uuid4()),
                case_id=case_id,
                title=str(hypothesis.get("title") or "Hypothesis")[:500],
                description=str(hypothesis.get("description") or ""),
                suspect_identity=str(hypothesis.get("subject") or "") or None,
                confidence=float(hypothesis.get("confidence") or 0.0),
                status=status,
                rejection_reason=hypothesis.get("rejection_reason") or None,
                supporting_evidence=hypothesis.get("supporting") or [],
                contradicting_evidence=hypothesis.get("contradicting") or [],
            )
        for segment in report.get("trajectory") or []:
            try:
                start = datetime.fromisoformat(segment["from_iso"])
                end = datetime.fromisoformat(segment["to_iso"])
            except (KeyError, TypeError, ValueError):
                continue
            db.insert_trajectory(
                session,
                id=str(uuid.uuid4()),
                case_id=case_id,
                identity_cluster_id=str(segment.get("entity") or "unknown"),
                from_camera=str(segment.get("from_camera") or "")[:50],
                to_camera=str(segment.get("to_camera") or "")[:50],
                from_time=start,
                to_time=end,
                movement_type=str(segment.get("movement_type") or "observed"),
                confidence=float(segment.get("confidence") or 0.0),
                possible_routes=segment.get("possible_routes") or [],
                route_probabilities=segment.get("route_probabilities") or [],
            )


def _run_investigation_background(case_id: str, title: str, description: str,
                                  max_rounds: int, evidence: dict) -> None:
    """Run the investigation. A plain function, so FastAPI runs it in a
    worker thread: the model calls block for seconds at a time."""
    from detective_ai.agents.graph import run_investigation_sync

    def on_progress(phase: str, rounds: int) -> None:
        if phase and phase != "end":
            with db.session() as session:
                db.update_case(session, case_id, phase=phase, current_round=rounds)

    try:
        result = run_investigation_sync(
            case_id=case_id,
            case_title=title,
            case_description=description,
            max_rounds=max_rounds,
            on_progress=on_progress,
            **evidence,
        )
    except Exception as e:
        logger.exception(f"Investigation {case_id} failed")
        result = {"error": str(e)}
    if not isinstance(result, dict):
        result = {"error": "Investigation did not produce a final report"}

    # A failed investigation comes back as a result with "error" in it,
    # not as an exception.
    failed = bool(result.get("error"))
    if failed:
        logger.error(f"Investigation {case_id} failed: {result.get('error')}")
    else:
        try:
            _persist_reasoning(case_id, result)
        except Exception as e:  # the report itself is what matters
            logger.warning(f"Could not store hypotheses for {case_id}: {e}")
    with db.session() as session:
        db.update_case(
            session, case_id,
            status="failed" if failed else "completed",
            phase="failed" if failed else "completed",
            current_round=int((result.get("metadata") or {}).get("investigation_rounds") or 0),
            completed_at=utcnow(),
            report_data=result,
        )
    if not failed:
        logger.info(f"Investigation {case_id} completed successfully")


@router.post("/", response_model=StatusResponse)
def start_investigation(request: InvestigateRequest, background_tasks: BackgroundTasks):
    """Trigger the investigation pipeline for a case."""
    from detective_ai.ingestion import video_jobs

    case_id = request.case_id or str(uuid.uuid4())
    max_rounds = max(1, min(5, int(
        request.max_rounds or settings.max_investigation_rounds
    )))

    with db.session() as session:
        existing = db.get_case(session, case_id)
        if existing is not None and existing.status == "running":
            return StatusResponse(
                status="error",
                message=f"Investigation for case '{case_id}' is already running. "
                        f"Wait for it to complete.",
            )
        if video_jobs.active_jobs(case_id):
            return StatusResponse(
                status="error",
                message="A video for this case is still being processed. Start the "
                        "investigation once it has finished.",
            )
        loaded = CaseEvidence.load(session, case_id)
        if loaded.is_empty:
            return StatusResponse(
                status="error",
                message="This case has no evidence yet. Upload a video, access logs "
                        "or a witness statement first, then investigate.",
            )
        # Everything the agents need, read while the session is open.
        evidence = {
            "evidence_summary": loaded.digest(token_budget=EVIDENCE_TOKENS),
            "evidence_detail": loaded.digest(
                char_budget=22000, token_budget=INVESTIGATOR_EVIDENCE_TOKENS, max_clips=24,
            ),
            "evidence_index": loaded.index(),
            "evidence_ids": [item.evidence_id for item in loaded.items.values()],
            "evidence_count": len(loaded.items),
            "evidence_stats": loaded.stats(),
            "people": loaded.people(),
            "sightings": loaded.sightings(),
        }

        title = request.title or (str(existing.title) if existing else "") \
            or f"Investigation {case_id[:8]}"
        # The description is the question the investigation should answer.
        # An automatic "video ingested" note is not one.
        description = request.description or ""
        if not description and existing and existing.description and not str(
            existing.description
        ).startswith(("Auto-created", "Video '")):
            description = str(existing.description)

        fields = {
            "title": title, "description": description, "max_rounds": max_rounds,
            "status": "running", "phase": "investigator", "current_round": 0,
            "completed_at": None, "report_data": None,
        }
        if existing is not None:
            db.update_case(session, case_id, **fields)
        else:
            db.insert_case(session, id=case_id, **fields)

    background_tasks.add_task(
        _run_investigation_background, case_id, title, description, max_rounds, evidence,
    )
    return StatusResponse(
        status="success",
        message=f"Investigation started for case: {case_id}",
        data={"case_id": case_id, "status": "running",
              "evidence": evidence["evidence_stats"]},
    )


@router.get("/{case_id}", response_model=StatusResponse)
def get_investigation_status(case_id: str):
    """Get the status of an investigation."""
    with db.session() as session:
        case = db.get_case(session, case_id)
        if not case:
            return StatusResponse(status="error", message=f"Case {case_id} not found")

        report = case.report_data if isinstance(case.report_data, dict) else {}
        return StatusResponse(
            status="success",
            message=f"Case status: {case.status}",
            data={
                "id": case.id,
                "title": case.title,
                "status": case.status,
                "phase": case.phase,
                "current_round": case.current_round,
                "max_rounds": case.max_rounds,
                # Surfaced so the UI can say why a run failed instead of
                # sending the user to the server logs.
                "error": _friendly_error(report.get("error")),
            },
        )


def _friendly_error(raw: str | None) -> str | None:
    """Turn a raw pipeline error into something a user can act on."""
    if not raw:
        return None
    text = str(raw)
    lowered = text.lower()
    if "rate_limit" in lowered or "429" in text or "daily" in lowered:
        if "per day" in lowered or "tpd" in lowered or "daily" in lowered:
            return (
                "The AI provider's free daily token limit has been reached for every "
                "model. The investigation can be run again once the quota resets "
                "(it refills continuously; an hour is usually enough)."
            )
        return (
            "The AI provider's rate limit was hit. Wait a minute and try again."
        )
    if "authentication" in lowered or "invalid api key" in lowered or "401" in text:
        return "The Groq API key was rejected. Check GROQ_API_KEY in your .env file."
    return text[:400]


# ── Counterfactuals ───────────────────────────────────────────────────────────


@counterfactual_router.post("/", response_model=StatusResponse)
def counterfactual(request: CounterfactualRequest):
    """"What if this piece of evidence were false?"

    Removes one piece of evidence from every hypothesis of a completed
    investigation and scores them all again, with the same function that
    produced the report. Shows whether the conclusion would change and by
    how much each confidence would move. No model is called: the answer is
    arithmetic over what the report already records.
    """
    from detective_ai.hypothesis.counterfactual import UnknownEvidenceError, explore_report

    with db.session() as session:
        case = db.get_case(session, request.case_id)
        if not case:
            return StatusResponse(status="error", message=f"Case {request.case_id} not found")
        report = case.report_data if isinstance(case.report_data, dict) else None
        if not report or report.get("error") or case.status != "completed":
            return StatusResponse(
                status="error",
                message="Run an investigation on this case first: a counterfactual is "
                        "asked of its conclusions.",
            )

    try:
        result = explore_report(report, request.evidence_ref, request.case_id)
    except UnknownEvidenceError as e:
        return StatusResponse(status="error", message=str(e),
                              data={"cited_evidence": e.cited})
    return StatusResponse(status="success", message=result["explanation"], data=result)
