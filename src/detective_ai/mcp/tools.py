"""MCP (Model Context Protocol) tools.

Exposes a case to any MCP client (an assistant, another agent, a script)
through a standard protocol: what evidence it holds, a question asked of
it, the investigation's report, the movement it reconstructed, and "what
if this evidence were false?".

Every tool returns JSON text. Run the server with:
    python -m detective_ai.mcp
"""

from __future__ import annotations

import json
import logging
from datetime import datetime

from mcp.server.fastmcp import FastMCP

from detective_ai.storage.database import db

logger = logging.getLogger(__name__)

# Create the MCP server
mcp_server = FastMCP("Detective AI Evidence Tools")


def _json(value) -> str:
    return json.dumps(value, indent=2, default=str)


# ── Cases and their evidence ──────────────────────────────────────────────────


@mcp_server.tool()
def list_cases() -> str:
    """List the investigation cases, newest first, with their status."""
    with db.session() as session:
        return _json([
            {
                "id": case.id, "title": case.title, "description": case.description or "",
                "status": case.status, "phase": case.phase,
                "created_at": case.created_at.isoformat() if case.created_at else None,
            }
            for case in db.list_cases(session)
        ])


@mcp_server.tool()
def get_case_evidence(case_id: str) -> str:
    """Everything filed under a case, as the investigation agents see it.

    Returns the evidence as text in which every item carries a short
    reference (V1-C3 = clip 3 of video 1, L2 = an access-log entry, W1 = a
    witness statement), with counts of what the case holds. Use those
    references with `what_if`.

    Args:
        case_id: The investigation case ID.
    """
    from detective_ai.storage.case_context import CaseEvidence

    with db.session() as session:
        if not db.get_case(session, case_id):
            return _json({"error": f"Case {case_id} not found"})
        evidence = CaseEvidence.load(session, case_id)
        return _json({
            "case_id": case_id,
            "stats": evidence.stats(),
            "people": evidence.people(),
            "evidence": evidence.digest(),
        })


@mcp_server.tool()
def query_evidence(
    evidence_type: str | None = None,
    source: str | None = None,
    limit: int = 20,
    case_id: str | None = None,
) -> str:
    """Search the evidence database.

    Args:
        evidence_type: Filter by type (video_frame, access_log, witness_statement).
        source: Filter by source (camera_id, badge_system, witness name).
        limit: Maximum results to return.
        case_id: Only evidence filed under this case.
    """
    with db.session() as session:
        from detective_ai.storage.database import EvidenceRow

        q = session.query(EvidenceRow)
        if evidence_type:
            q = q.filter_by(type=evidence_type)
        if source:
            q = q.filter_by(source=source)
        rows = q.order_by(EvidenceRow.timestamp).all()
        if case_id:
            # The case id is kept in the JSON metadata column.
            rows = [r for r in rows if (r.metadata_ or {}).get("case_id") == case_id]

        results = []
        for row in rows[: max(1, int(limit))]:
            results.append({
                "id": row.id,
                "type": row.type,
                "source": row.source,
                "timestamp": row.timestamp.isoformat() if row.timestamp else None,
                "confidence_score": row.confidence_score,
                "description": row.description,
            })

    return json.dumps(results, indent=2)


@mcp_server.tool()
def query_access_logs(
    person_id: str | None = None,
    location: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
) -> str:
    """Query access control logs.

    Args:
        person_id: Badge holder ID to filter by.
        location: Location/door to filter by.
        start_time: ISO timestamp for range start.
        end_time: ISO timestamp for range end.
    """
    st = datetime.fromisoformat(start_time) if start_time else None
    et = datetime.fromisoformat(end_time) if end_time else None

    with db.session() as session:
        rows = db.get_access_logs(session, person_id=person_id, location=location,
                                   start_time=st, end_time=et)
        results = []
        for row in rows:
            results.append({
                "id": row.id,
                "person_id": row.person_id,
                "person_name": row.person_name,
                "location": row.location,
                "timestamp": row.timestamp.isoformat(),
                "action": row.action,
            })

    return json.dumps(results, indent=2)


# ── Asking ────────────────────────────────────────────────────────────────────


@mcp_server.tool()
def ask_question(case_id: str, question: str) -> str:
    """Ask a question about a case's evidence, in plain language.

    Works as soon as evidence has been ingested: an investigation does not
    have to have been run. The answer comes with the references of the
    evidence it rests on and says whether the footage was looked at again
    to answer it.

    Args:
        case_id: The investigation case ID.
        question: For example "What happened at 14:06?" or "Who carried the box?".
    """
    from detective_ai.qa import QuestionError, answer_question

    try:
        result = answer_question(case_id, question)
    except QuestionError as e:
        return _json({"error": str(e)})
    return _json({
        "answer": result["answer"],
        "confidence": result["confidence"],
        "evidence": [
            {"ref": s["ref"], "time": s["time"], "text": s["text"]} for s in result["sources"]
        ],
        "looked_at_footage": result["looked_at"] or None,
    })


# ── The investigation ─────────────────────────────────────────────────────────


@mcp_server.tool()
def get_investigation_status(case_id: str) -> str:
    """Get the current status of an investigation case.

    Args:
        case_id: The investigation case ID.
    """
    with db.session() as session:
        case = db.get_case(session, case_id)
        if not case:
            return json.dumps({"error": f"Case {case_id} not found"})

        return json.dumps({
            "id": case.id,
            "title": case.title,
            "status": case.status,
            "phase": case.phase,
            "current_round": case.current_round,
            "created_at": case.created_at.isoformat() if case.created_at else None,
        })


@mcp_server.tool()
def get_report(case_id: str) -> str:
    """The report of a completed investigation: the conclusion and how
    confident the system is in it, the findings with the evidence each
    cites, the explanations that were rejected and why, the objections left
    open, and what the audit of its claims found.

    Args:
        case_id: The investigation case ID.
    """
    with db.session() as session:
        case = db.get_case(session, case_id)
        if not case:
            return _json({"error": f"Case {case_id} not found"})
        report = case.report_data if isinstance(case.report_data, dict) else None
        if case.status != "completed" or not report or report.get("error"):
            return _json({
                "error": f"No report yet (case status: {case.status}).",
                "reason": (report or {}).get("error"),
            })

    conclusion = report.get("primary_conclusion") or {}
    assessment = report.get("confidence_assessment") or {}
    verification = report.get("verification") or {}
    return _json({
        "title": report.get("title"),
        "question": report.get("question"),
        "summary": report.get("summary"),
        "conclusion": {
            "text": conclusion.get("hypothesis"),
            "confidence": assessment.get("overall_confidence"),
            "level": assessment.get("level"),
            "established": assessment.get("is_confirmed"),
            "basis": assessment.get("basis"),
            "note": assessment.get("note"),
            "supported_by": [link.get("ref") for link in conclusion.get("supporting_evidence") or []],
            "contradicted_by": [
                link.get("ref") for link in conclusion.get("contradicting_evidence") or []
            ],
        },
        "key_findings": [
            {"text": f.get("text"), "evidence": f.get("evidence"),
             "audit": f.get("audit"), "confirmed": f.get("is_confirmed")}
            for f in report.get("key_findings") or []
        ],
        "timeline": [
            {"time": t.get("time"), "event": t.get("event"), "evidence": t.get("evidence"),
             "inferred": bool(t.get("is_inferred"))}
            for t in report.get("timeline") or []
        ],
        "alternatives": [
            {"title": a.get("title"), "status": a.get("status"),
             "confidence": a.get("confidence"), "why_not": a.get("rejection_reason")}
            for a in report.get("alternative_hypotheses") or []
        ],
        "open_objections": [
            {"severity": o.get("severity"), "objection": o.get("objection_text"),
             "answer": o.get("resolution_text")}
            for o in report.get("unresolved_objections") or []
        ],
        "not_known": report.get("things_we_are_not_sure_about") or [],
        "audit": {
            "passed": verification.get("passed"),
            "claims_checked": verification.get("claims_checked"),
            "claims_unsupported": verification.get("claims_unsupported"),
            "note": verification.get("note"),
        },
    })


@mcp_server.tool()
def get_hypotheses(case_id: str) -> str:
    """Get all hypotheses for a case.

    Args:
        case_id: The investigation case ID.
    """
    with db.session() as session:
        rows = db.get_hypotheses(session, case_id)
        results = []
        for row in rows:
            results.append({
                "id": row.id,
                "title": row.title,
                "description": row.description,
                "confidence": row.confidence,
                "status": row.status,
                "rejection_reason": row.rejection_reason,
            })

    return json.dumps(results, indent=2)


@mcp_server.tool()
def get_trajectory(case_id: str) -> str:
    """The movement an investigation reconstructed, in time order. Each
    segment is "observed" (the person was in view of a camera) or
    "inferred" (they were not: the confidence and any possible routes
    through a blind spot are given).

    Args:
        case_id: The investigation case ID.
    """
    with db.session() as session:
        return _json([
            {
                "who": row.identity_cluster_id,
                "from_camera": row.from_camera, "to_camera": row.to_camera,
                "from_time": row.from_time.isoformat(), "to_time": row.to_time.isoformat(),
                "movement_type": row.movement_type, "confidence": row.confidence,
                "possible_routes": row.possible_routes or [],
                "route_probabilities": row.route_probabilities or [],
            }
            for row in db.get_trajectories(session, case_id)
        ])


@mcp_server.tool()
def what_if(case_id: str, evidence_ref: str) -> str:
    """"What if this piece of evidence were false?"

    Removes one piece of evidence from every hypothesis of a completed
    investigation and recomputes each confidence. Says whether the
    conclusion would change, and by how much each hypothesis moves.

    Args:
        case_id: The investigation case ID.
        evidence_ref: A reference as the report cites it, e.g. "V1-C3" or "L2".
    """
    from detective_ai.hypothesis.counterfactual import UnknownEvidenceError, explore_report

    with db.session() as session:
        case = db.get_case(session, case_id)
        if not case:
            return _json({"error": f"Case {case_id} not found"})
        report = case.report_data if isinstance(case.report_data, dict) else None
        if case.status != "completed" or not report or report.get("error"):
            return _json({"error": "Run an investigation on this case first."})
    try:
        result = explore_report(report, evidence_ref, case_id)
    except UnknownEvidenceError as e:
        return _json({"error": str(e), "cited_evidence": e.cited})
    return _json({
        "explanation": result["explanation"],
        "conclusion_changed": result["conclusion_changed"],
        "before": result["original_leading"],
        "after": result["counterfactual_leading"],
        "changes": result["changes"],
    })
