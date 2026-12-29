"""Reporter agent: writes the report, then assembles the final document.

Two steps, with the audit between them:

* `reporter_node` has a model write the readable parts (summary, account,
  findings, timeline, what is not known), each finding and timeline entry
  citing its evidence.
* `finalize_node` runs after the Auditor. It puts the report together from
  the model's text and from what the investigation itself established:
  the confidence it computed, the hypotheses it rejected and why, the
  objections that were answered and those that were not, the movement it
  inferred, and the audit result for every claim. Those parts are never
  written by a model, so they cannot drift from what actually happened in
  the investigation.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from detective_ai.agents.common import (
    Part,
    as_list,
    ask,
    clean_refs,
    hypothesis_brief,
    load_prompt,
    text_of,
    turn,
)
from detective_ai.agents.state import AgentState
from detective_ai.config import settings
from detective_ai.core.timeutil import utcnow
from detective_ai.hypothesis.scoring import describe_confidence, explain

logger = logging.getLogger(__name__)

_MAX_FINDINGS = 8
_MAX_TIMELINE = 18


def _objection_line(objection: dict) -> str:
    """An objection to the conclusion and what became of it, in two lines."""
    outcome = {
        "rebutted": "ANSWERED", "partly": "PARTLY ANSWERED", "conceded": "CONCEDED: it stands",
    }.get(str(objection.get("outcome")), "NOT ANSWERED")
    return (
        f"- [{objection.get('severity')}] {text_of(objection.get('objection_text'), 300)}\n"
        f"  {outcome}. {text_of(objection.get('resolution_text'), 260)}"
    )


def _alternative_line(hypothesis: dict, objections: list[dict]) -> str:
    """An explanation that is not the conclusion, and why not, in a line."""
    rejected = hypothesis.get("status") == "rejected"
    standing = sum(
        1 for o in objections
        if o.get("hypothesis_id") == hypothesis.get("id")
        and o.get("answered") and not o.get("resolved")
    )
    why = text_of(hypothesis.get("rejection_reason"), 260) or (
        f"{standing} objection(s) to it could not be answered" if standing
        else "the evidence supports the conclusion more strongly"
    )
    return (
        f"- {hypothesis.get('id')} \"{hypothesis.get('title')}\" "
        f"({'rejected' if rejected else 'not adopted'}): {why}"
    )


# "(V1-C2)", "[L3, W1]": a citation a model slipped into its prose.
_CITATION_RE = re.compile(
    r"\s*[\(\[]\s*(?:see\s+)?(?:V\d+(?:-[CPS]\d+)?|[LWES]\d+)"
    r"(?:\s*(?:,|;|and)\s*(?:V\d+(?:-[CPS]\d+)?|[LWES]\d+))*\s*[\)\]]",
    re.IGNORECASE,
)


def _prose(value: Any) -> str:
    """The running text of the report without reference codes in it.

    The account is written for a reader who was not there; every finding
    and timeline entry beside it carries its citations as links, so codes
    in the prose only get in the way.
    """
    return _CITATION_RE.sub("", str(value or "")).strip()


def reporter_node(state: AgentState) -> dict[str, Any]:
    """Have a model write the readable parts of the report."""
    hypotheses = state.get("hypotheses") or []
    leading = state.get("leading_hypothesis") or {}
    objections = state.get("critic_objections") or []

    # Most important first: what does not fit in one request is cut from the
    # end. Objections raised against an explanation that led earlier are
    # reported with that explanation, not as doubts about the conclusion.
    sections = [Part(load_prompt("reporter"))]
    if leading:
        sections.append(Part(
            "## What the investigation concluded (write the report from this)\n"
            + json.dumps(hypothesis_brief(leading), indent=1)
            + f"\nComputed confidence in it: {describe_confidence(leading.get('confidence', 0))}."
        ))
    if state.get("findings"):
        sections.append(Part(
            "## The Investigator's findings\n"
            + "\n".join(
                f"- {f['text']} [{', '.join(f.get('evidence') or [])}]"
                for f in state["findings"]
            ), least=500))
    mine = [o for o in objections if o.get("hypothesis_id") == leading.get("id")]
    if mine:
        sections.append(Part(
            "## The Critic's objections to the conclusion, and what became of each\n"
            + "\n".join(_objection_line(o) for o in mine), least=400))
    if state.get("trajectory_summary"):
        sections.append(Part(
            "## Movement reconstruction\n" + str(state["trajectory_summary"]), least=700))
    others = [h for h in hypotheses if h.get("id") != leading.get("id")]
    if others:
        sections.append(Part(
            "## Other explanations that were considered, and why each is not the conclusion\n"
            + "\n".join(_alternative_line(h, objections) for h in others), least=300))
    if state.get("gaps"):
        sections.append(Part(
            "## Known gaps\n" + "\n".join(f"- {g}" for g in state["gaps"]), least=0))

    # The report is written from what the investigation cited, not from the
    # whole case: see `cited_evidence`.
    data, model = ask(
        state, "Reporter", "agent", sections, evidence="cited",
        max_tokens=3600, expect_output=1500, patience=75.0,
    )
    if not data:
        # No model could write it: fall back to what the investigation has.
        data = {
            "summary": state.get("assessment") or leading.get("description") or "",
            "what_happened": state.get("assessment") or "",
            "key_findings": state.get("findings") or [],
            "timeline": [],
            "conclusion": leading.get("description") or leading.get("title") or "",
            "not_sure_about": state.get("gaps") or [],
            "recommendations": [],
        }

    findings = []
    for item in as_list(data.get("key_findings"))[:_MAX_FINDINGS]:
        if isinstance(item, str):
            item = {"text": item}
        if isinstance(item, dict) and text_of(item.get("text")):
            findings.append({
                "text": text_of(item.get("text"), 500),
                "evidence": clean_refs(state, item.get("evidence")),
            })
    timeline = []
    for item in as_list(data.get("timeline"))[:_MAX_TIMELINE]:
        if not isinstance(item, dict):
            continue
        event = text_of(item.get("event") or item.get("description"), 400)
        if event:
            timeline.append({
                "time": text_of(item.get("time") or item.get("timestamp"), 40) or "?",
                "event": event,
                "evidence": clean_refs(state, item.get("evidence")),
                "is_inferred": bool(item.get("inferred") or item.get("is_inferred")),
            })

    draft = {
        "summary": text_of(_prose(data.get("summary")), 1200),
        "what_happened": _prose(data.get("what_happened"))[:6000],
        "key_findings": findings,
        "timeline": timeline,
        "conclusion": text_of(_prose(data.get("conclusion")), 700),
        "not_sure_about": [
            t for t in (text_of(x, 400) for x in as_list(data.get("not_sure_about"))[:8]) if t
        ],
        "recommendations": [
            t for t in (text_of(x, 300) for x in as_list(data.get("recommendations"))[:5]) if t
        ],
    }
    logger.info(
        f"Reporter ({model or 'fallback'}): {len(findings)} finding(s), "
        f"{len(timeline)} timeline entr(ies)."
    )
    return {
        "report_draft": draft,
        "current_phase": "orchestrator",
        "models_used": {**(state.get("models_used") or {}), "reporter": model},
        "messages": [turn("Reporter", f"Drafted the report: {len(findings)} findings, "
                                      f"{len(timeline)} timeline entries.")],
    }


# ── Putting the final report together ─────────────────────────────────────────


def _audit_of(claim_id: str, results: list[dict]) -> dict:
    return next((r for r in results if r.get("claim_id") == claim_id), {})


def _apply_audit(entry: dict, audit: dict) -> dict:
    """Mark a finding or timeline entry with what the Auditor found."""
    status = audit.get("status") or "NOT CHECKED"
    entry["audit"] = status
    entry["audit_note"] = audit.get("note") or ""
    # An unsupported claim is kept in the report, visibly flagged, rather
    # than silently removed: the reader should see what did not hold up.
    entry["is_confirmed"] = status in ("SUPPORTED", "PARTLY", "NOT CHECKED")
    if status == "INFERENCE":
        entry["is_inferred"] = True
        entry["is_confirmed"] = True
    return entry


def _segment_entries(state: AgentState, existing: list[dict]) -> list[dict]:
    """Inferred movement that the written timeline did not already cover."""
    entries = []
    covered = " ".join(e.get("event", "") for e in existing).lower()
    segments = state.get("trajectory_segments") or []
    # "V1/P1" is only needed to tell recordings apart: with one recording
    # the person is named as everywhere else in the report, "P1".
    recordings = {str(s.get("entity") or "").split("/")[0] for s in segments
                  if "/" in str(s.get("entity") or "")}
    for segment in segments:
        if segment.get("movement_type") != "inferred":
            continue
        cameras = {str(segment.get("from_camera")), str(segment.get("to_camera"))}
        if segment.get("from_camera") != segment.get("to_camera") and all(
            c.lower() in covered for c in cameras
        ):
            continue
        who = str(segment.get("entity") or "")
        if len(recordings) <= 1:
            who = who.split("/")[-1]
        entries.append({
            "time": str(segment.get("from_time") or "?"),
            "event": f"{who}: {segment.get('note')}",
            "evidence": segment.get("evidence") or [],
            "is_inferred": True,
            "is_confirmed": True,
            "audit": "INFERENCE",
            "audit_note": f"Inferred with {float(segment.get('confidence') or 0):.0%} confidence.",
            "confidence": segment.get("confidence"),
            "possible_routes": segment.get("possible_routes") or [],
            "route_probabilities": segment.get("route_probabilities") or [],
            "camera_id": (
                segment.get("from_camera")
                if segment.get("from_camera") == segment.get("to_camera")
                else f"{segment.get('from_camera')} -> {segment.get('to_camera')}"
            ),
        })
    return entries[:10]


_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_CLOCK_RE = re.compile(r"(\d{1,2}):(\d{2})(?::(\d{2}))?")
_HALF_DAY = 12 * 3600


def _moment(label: Any) -> tuple[str, int] | None:
    """The first moment a time label names: (date or '', seconds into the
    day, or into the video). None if it names no time."""
    text = str(label or "")
    clock = _CLOCK_RE.search(text)
    if not clock:
        return None
    date = _DATE_RE.search(text)
    seconds = int(clock[1]) * 3600 + int(clock[2]) * 60 + int(clock[3] or 0)
    return (date[0] if date else "", seconds)


def _in_time_order(entries: list[dict]) -> list[dict]:
    """A timeline in the order things happened.

    The written entries are usually in order already; this puts the
    inferred movement where it belongs among them, and an entry the model
    added out of turn back in its place. An entry whose time cannot be read
    stays right after the one before it. Dates are used only if every entry
    has one: clips of a single day are labelled with the time alone.
    """
    moments = [_moment(entry.get("time")) for entry in entries]
    known = [m for m in moments if m is not None]
    use_dates = bool(known) and all(m[0] for m in known)
    if not use_dates:
        # Times alone cannot be ordered across midnight: leave it as written.
        seconds = [m[1] for m in known]
        if any(later < earlier - _HALF_DAY for earlier, later in zip(seconds, seconds[1:])):
            return entries
    keyed = []
    key: tuple[str, int] = ("", -1)
    for position, (entry, moment) in enumerate(zip(entries, moments)):
        if moment is not None:
            key = (moment[0] if use_dates else "", moment[1])
        keyed.append((key, position, entry))
    keyed.sort(key=lambda item: (item[0], item[1]))
    return [entry for _, _, entry in keyed]


def _cited(report_parts: list, hypotheses: list[dict], objections: list[dict]) -> list[str]:
    refs: list[str] = []

    def add(values) -> None:
        for ref in values or []:
            if ref and ref not in refs:
                refs.append(ref)

    for part in report_parts:
        for entry in part:
            add(entry.get("evidence"))
    for hypothesis in hypotheses:
        for side in ("supporting", "contradicting"):
            add(link.get("ref") for link in hypothesis.get(side) or [])
    for objection in objections:
        add(objection.get("evidence"))
        add(objection.get("resolution_evidence"))
    return refs


def finalize_node(state: AgentState) -> dict[str, Any]:
    """Assemble the final report from the draft, the audit and the state."""
    draft = state.get("report_draft") or {}
    hypotheses = state.get("hypotheses") or []
    leading = state.get("leading_hypothesis") or {}
    objections = state.get("critic_objections") or []
    audit = state.get("verification_results") or []
    index = state.get("evidence_index") or {}
    threshold = settings.confidence_threshold

    findings = [
        _apply_audit(dict(f), _audit_of(f"F{n}", audit))
        for n, f in enumerate(draft.get("key_findings") or [], start=1)
    ]
    timeline = [
        _apply_audit(dict(t), _audit_of(f"T{n}", audit))
        for n, t in enumerate(draft.get("timeline") or [], start=1)
    ]
    timeline.extend(_segment_entries(state, timeline))
    timeline = _in_time_order(timeline)
    conclusion_audit = _audit_of("C", audit)

    confidence = float(leading.get("confidence") or 0.0)
    reviewed_ids = state.get("reviewed_hypothesis_ids") or []
    reviewed = bool(leading) and leading.get("id") in reviewed_ids
    # Objections belong to the hypothesis they were raised against. Those
    # against the conclusion are reported with it; those against a
    # hypothesis that led earlier and fell are reported with that one.
    against: dict[str, list[dict]] = {}
    for objection in objections:
        against.setdefault(str(objection.get("hypothesis_id")), []).append(objection)
    mine = against.get(str(leading.get("id")), []) if leading else []
    unresolved = [o for o in mine if o.get("answered") and not o.get("resolved")]
    pending = [o for o in mine if not o.get("answered")]
    resolved = [o for o in mine if o.get("resolved")]

    if not leading:
        note = "No explanation of the evidence could be established."
    elif confidence >= threshold:
        note = (
            f"Above the {threshold:.0%} threshold for reporting a conclusion as "
            f"established."
        )
    else:
        note = (
            f"Below the {threshold:.0%} threshold: this conclusion is UNCONFIRMED. It is "
            f"the best available explanation, not an established one."
        )
    if leading and not reviewed:
        note += " The Critic did not review this conclusion: " + (
            "it took the lead in the last round of review that was allowed."
            if reviewed_ids else "no model was available to review it."
        )

    alternatives = []
    for hypothesis in hypotheses:
        if hypothesis.get("id") == leading.get("id"):
            continue
        rejected = hypothesis.get("status") == "rejected"
        raised = against.get(str(hypothesis.get("id")), [])
        standing = [o for o in raised if o.get("answered") and not o.get("resolved")]
        if hypothesis.get("rejection_reason"):
            reason = hypothesis["rejection_reason"]
        elif rejected:
            reason = ""
        elif standing:
            # It led, the Critic reviewed it, and it did not survive.
            reason = (
                f"It was the leading explanation until the Critic reviewed it: "
                f"{len(standing)} objection(s) could not be answered, which lowered its "
                f"confidence from {float(hypothesis.get('evidence_score') or 0):.0%} to "
                f"{float(hypothesis.get('confidence') or 0):.0%}."
            )
        else:
            reason = (
                "Kept open but not adopted: the evidence supports the conclusion above "
                "more strongly."
            )
        alternatives.append({
            "id": hypothesis.get("id"),
            "title": hypothesis.get("title"),
            "hypothesis": hypothesis.get("title"),
            "description": hypothesis.get("description"),
            "subject": hypothesis.get("subject") or "",
            "suspect_id": hypothesis.get("subject") or "",
            "confidence": hypothesis.get("confidence"),
            "status": "rejected" if rejected else "not adopted",
            "rejection_reason": reason,
            "critic_verdict": hypothesis.get("critic_verdict") or "",
            "critic_reason": hypothesis.get("critic_reason") or "",
            "supporting": hypothesis.get("supporting") or [],
            "contradicting": hypothesis.get("contradicting") or [],
            "objections": raised,
        })

    checked = [r for r in audit if r.get("status") != "NOT CHECKED"]
    unsupported = [r for r in audit if r.get("status") == "UNSUPPORTED"]
    cited = _cited([findings, timeline], hypotheses, objections)

    report = {
        "title": f"Investigation Report: {state.get('case_title') or 'Untitled case'}",
        "case_id": state.get("case_id"),
        "generated_at": utcnow().isoformat(timespec="seconds") + "Z",
        "question": state.get("case_description") or "",
        "summary": draft.get("summary") or "",
        "what_happened": draft.get("what_happened") or "",
        "key_findings": findings,
        "people": state.get("people") or [],
        "timeline": timeline,
        "primary_conclusion": {
            "id": leading.get("id"),
            "hypothesis": draft.get("conclusion") or leading.get("description")
            or "The evidence does not establish what happened.",
            "title": leading.get("title") or "",
            "description": leading.get("description") or "",
            "subject": leading.get("subject") or "",
            "suspect_id": leading.get("subject") or "",
            "confidence": round(confidence, 3),
            "audit": conclusion_audit.get("status") or "NOT CHECKED",
            "audit_note": conclusion_audit.get("note") or "",
            "supporting_evidence": leading.get("supporting") or [],
            "contradicting_evidence": leading.get("contradicting") or [],
        },
        "confidence_assessment": {
            "overall_confidence": round(confidence, 3),
            "level": describe_confidence(confidence) if leading else "low",
            "is_confirmed": bool(leading) and confidence >= threshold,
            "threshold": threshold,
            "evidence_score": leading.get("evidence_score"),
            "objection_penalty": leading.get("objection_penalty"),
            "basis": explain(leading) if leading else "",
            "note": note,
            "how_computed": (
                "From the evidence cited for and against the conclusion, each item "
                "weighted by how directly it bears on it and how reliable its source "
                "is, less a penalty for each of the Critic's objections that was not "
                "answered. It is not an estimate made by a language model."
            ),
        },
        "confidence_level": describe_confidence(confidence) if leading else "low",
        "hypotheses": hypotheses,
        "alternative_hypotheses": alternatives,
        # Against the conclusion only. Those raised against an alternative
        # are listed with it; `objections` is every one, for recomputing.
        "unresolved_objections": unresolved + pending,
        "resolved_objections": resolved,
        "objections": objections,
        "verification": {
            "passed": bool(state.get("verification_passed")),
            "claims_checked": len(checked),
            "claims_supported": sum(
                1 for r in audit if r.get("status") in ("SUPPORTED", "PARTLY", "INFERENCE")
            ),
            "claims_unsupported": len(unsupported),
            "note": state.get("verification_note") or "",
            "results": audit,
        },
        "trajectory": state.get("trajectory_segments") or [],
        "things_we_are_not_sure_about": draft.get("not_sure_about") or state.get("gaps") or [],
        "recommendations": draft.get("recommendations") or [],
        "evidence_overview": state.get("evidence_stats") or {},
        # Only what the report cites: enough to show each reference in full.
        "evidence_index": {ref: index[ref] for ref in cited if ref in index},
        "metadata": {
            "pipeline": "langgraph-multi-agent",
            "investigation_rounds": int(state.get("investigation_round") or 0),
            "evidence_items_analyzed": int(state.get("evidence_count") or 0),
            "hypotheses_considered": len(hypotheses),
            "hypotheses_rejected": sum(1 for h in hypotheses if h.get("status") == "rejected"),
            "critic_objections_total": len(objections),
            "objections_rebutted": sum(1 for o in objections if o.get("resolved")),
            # Left open against the conclusion.
            "unresolved_objections": len(unresolved) + len(pending),
            "objections_to_alternatives": len(objections) - len(mine),
            "hypotheses_reviewed_by_critic": len(reviewed_ids),
            "conclusion_reviewed_by_critic": reviewed,
            "inferred_segments": sum(
                1 for s in state.get("trajectory_segments") or []
                if s.get("movement_type") == "inferred"
            ),
            "observed_segments": sum(
                1 for s in state.get("trajectory_segments") or []
                if s.get("movement_type") == "observed"
            ),
            "verification_passed": bool(state.get("verification_passed")),
            "models": state.get("models_used") or {},
        },
    }
    passed = bool(state.get("verification_passed"))
    logger.info(
        f"Final report: conclusion {leading.get('id')} at {confidence:.0%}, "
        f"{len(alternatives)} alternative(s), {len(unresolved) + len(pending)} open "
        f"objection(s), audit {'passed' if passed else 'flagged claims'}."
    )
    return {
        "report_final": report,
        "current_phase": "end",
        "should_continue": False,
        "messages": [turn("Reporter", "Final report assembled.")],
    }
