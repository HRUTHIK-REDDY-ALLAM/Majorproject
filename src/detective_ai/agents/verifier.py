"""Verifier agent (the Auditor): checks the draft report against the evidence.

Distinct from the Critic. The Critic argues about the conclusion; the
Auditor checks the paperwork: does each claim in the report actually
follow from the evidence it cites?

Two passes:

1. Mechanical. A claim that cites nothing, or cites evidence that does not
   exist, is unsupported. No model is needed to see that.
2. Reading. A model, given each remaining claim next to the text of the
   evidence it cites, decides whether the evidence states it, partly
   states it, does not state it, or whether it is an inference.

The Auditor never rewrites the report. Its verdict is attached to every
claim, and the final report shows an unsupported claim as unconfirmed.
"""

from __future__ import annotations

import logging
from typing import Any

from detective_ai import llm
from detective_ai.agents.common import as_list, evidence_text, load_prompt, text_of, turn
from detective_ai.agents.state import AgentState

logger = logging.getLogger(__name__)

_STATUSES = ("SUPPORTED", "PARTLY", "UNSUPPORTED", "INFERENCE")
_MAX_CLAIMS = 30
# How much of each piece of evidence is quoted (less, if the audit would
# not otherwise fit in one request).
_EVIDENCE_CHARS = 380
# A finding or timeline entry is read against up to five pieces of
# evidence; the conclusion, which draws on the whole case, against more.
_CLAIM_EVIDENCE = 5
_CONCLUSION_EVIDENCE = 12
# The report passes the audit if nothing is unsupported and at least this
# share of what was checked is supported outright or in part.
_PASS_SHARE = 0.8


def collect_claims(draft: dict, leading: dict | None = None) -> list[dict]:
    """Everything in the draft that asserts something: the conclusion, each
    key finding and each timeline entry."""
    claims: list[dict] = []
    findings = draft.get("key_findings") or []
    timeline = draft.get("timeline") or []
    if draft.get("conclusion"):
        # The conclusion rests on what the leading hypothesis cites, and
        # then on what the findings cite.
        refs: list[str] = []
        cited = [link.get("ref") for link in (leading or {}).get("supporting") or []]
        cited += [ref for finding in findings for ref in finding.get("evidence") or []]
        for ref in cited:
            if ref and ref not in refs:
                refs.append(ref)
        claims.append({"claim_id": "C", "kind": "conclusion",
                       "text": draft["conclusion"], "evidence": refs[:_CONCLUSION_EVIDENCE]})
    for n, finding in enumerate(findings, start=1):
        claims.append({"claim_id": f"F{n}", "kind": "finding",
                       "text": finding.get("text", ""), "evidence": finding.get("evidence") or []})
    for n, entry in enumerate(timeline, start=1):
        text = f"{entry.get('time', '?')}: {entry.get('event', '')}"
        claims.append({"claim_id": f"T{n}", "kind": "timeline", "text": text,
                       "evidence": entry.get("evidence") or [],
                       "declared_inferred": bool(entry.get("is_inferred"))})
    return claims[:_MAX_CLAIMS]


def _shown(claim: dict, index: dict) -> list[str]:
    """The evidence a claim is read against: what it cites that exists."""
    limit = _CONCLUSION_EVIDENCE if claim["kind"] == "conclusion" else _CLAIM_EVIDENCE
    return [ref for ref in claim["evidence"] if ref in index][:limit]


def _audit_text(state: AgentState, claims: list[dict], per_item: int) -> str:
    """The claims of one request, numbered, under the evidence they cite.

    Each piece of evidence is printed once, however many claims cite it: a
    report's claims lean on the same few items, and repeating them under
    every claim is what makes an audit too large for one request.
    """
    index = state.get("evidence_index") or {}
    lines = []
    for n, claim in enumerate(claims, start=1):
        tag = " (the report marks this as an inference)" if claim.get("declared_inferred") else ""
        cites = _shown(claim, index) if index else claim["evidence"]
        lines.append(f"{n}.{tag} {claim['text']}\n   cites: {', '.join(cites)}")
    claim_block = "## Claims to check\n" + "\n".join(lines)
    if not index:
        # The case was supplied as text only: read the claims against all of it.
        return "## Evidence\n" + (state.get("evidence_summary") or "")[:per_item * 24] \
            + "\n\n" + claim_block
    cited = {ref for claim in claims for ref in _shown(claim, index)}
    evidence = "\n".join(evidence_text(state, ref, per_item) for ref in index if ref in cited)
    return "## Evidence (each item once)\n" + evidence + "\n\n" + claim_block


def _audit_requests(state: AgentState, claims: list[dict]) -> list[tuple[list[dict], str]]:
    """Split the claims into requests that each fit, with their prompts.

    First the evidence is quoted more briefly; if the claims still do not
    fit in one request they are divided between two, and so on.
    """
    if not claims:
        return []
    system = load_prompt("verifier")
    text = ""
    for per_item in (_EVIDENCE_CHARS, 260, 180):
        text = _audit_text(state, claims, per_item)
        if llm.prompt_tokens(system, text) <= llm.PROMPT_TOKEN_LIMIT:
            return [(claims, text)]
    if len(claims) == 1:
        return [(claims, text)]
    half = len(claims) // 2
    return _audit_requests(state, claims[:half]) + _audit_requests(state, claims[half:])


def verifier_node(state: AgentState) -> dict[str, Any]:
    """Audit every claim of the draft report."""
    draft = state.get("report_draft") or {}
    index = state.get("evidence_index") or {}
    claims = collect_claims(draft, state.get("leading_hypothesis"))
    results: list[dict] = []
    to_read: list[dict] = []

    for claim in claims:
        base = {"claim_id": claim["claim_id"], "kind": claim["kind"],
                "claim_text": claim["text"], "evidence_ids": claim["evidence"]}
        if not claim["evidence"]:
            results.append({**base, "status": "UNSUPPORTED",
                            "note": "No evidence is cited for this claim."})
        elif index and not any(ref in index for ref in claim["evidence"]):
            results.append({**base, "status": "UNSUPPORTED",
                            "note": "The evidence cited does not exist in this case."})
        else:
            to_read.append({**claim, "base": base})

    model = ""
    overall = ""
    # Usually one request holds every claim; a long report over a big case
    # is audited in as many requests as it takes.
    for batch, user in _audit_requests(state, to_read):
        try:
            reply = llm.chat_json_full(
                load_prompt("verifier"), user, role="verifier",
                max_tokens=2200, expect_output=700, patience=25.0, what="Verifier agent",
            )
        except llm.DailyQuotaError:
            reply = llm.LLMResult(None)
        model = reply.model or model
        data = reply.data or {}
        overall = overall or text_of(data.get("overall"), 300)
        verdicts: dict[int, dict] = {}
        for item in as_list(data.get("results")):
            if isinstance(item, dict):
                try:
                    verdicts[int(str(item.get("claim")))] = item
                except (TypeError, ValueError):
                    continue
        for n, claim in enumerate(batch, start=1):
            verdict = verdicts.get(n) or {}
            status = text_of(verdict.get("status"), 14).upper()
            if status not in _STATUSES:
                status = "NOT CHECKED"
            results.append({
                **claim["base"], "status": status,
                "note": text_of(verdict.get("note"), 300) or (
                    "The Auditor gave no verdict on this claim." if status == "NOT CHECKED"
                    else ""
                ),
            })

    order = {claim["claim_id"]: n for n, claim in enumerate(claims)}
    results.sort(key=lambda r: order.get(r["claim_id"], 999))

    checked = [r for r in results if r["status"] != "NOT CHECKED"]
    unsupported = [r for r in results if r["status"] == "UNSUPPORTED"]
    good = [r for r in checked if r["status"] in ("SUPPORTED", "PARTLY", "INFERENCE")]
    passed = bool(checked) and not unsupported and len(good) >= _PASS_SHARE * len(checked)
    if not checked:
        note = "The audit could not be run: no model was available to check the claims."
    elif unsupported:
        note = (
            f"{len(unsupported)} of {len(checked)} claims are not supported by the evidence "
            f"they cite and are marked unconfirmed in the report."
        )
    else:
        note = f"All {len(checked)} claims checked are supported by the evidence they cite."
    if overall:
        note += f" Auditor's comment: {overall}"

    logger.info(f"Verifier ({model or 'mechanical only'}): {note}")
    return {
        "verification_results": results,
        "verification_passed": passed,
        "verification_note": note,
        "current_phase": "orchestrator",
        "models_used": {**(state.get("models_used") or {}), "verifier": model},
        "messages": [turn("Verifier", note)],
    }
