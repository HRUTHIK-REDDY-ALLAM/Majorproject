"""Critic agent: adversarial review of the leading hypothesis.

A separate role, and by default a separate model from the Investigator, so
that the review is a second opinion rather than the same model agreeing
with itself. The Critic does not decide anything: it raises objections,
which the Investigator must then rebut with evidence or concede.
"""

from __future__ import annotations

import json
import logging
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

logger = logging.getLogger(__name__)

_SEVERITIES = ("CRITICAL", "MAJOR", "MINOR")
_MAX_OBJECTIONS = 5


def critic_node(state: AgentState) -> dict[str, Any]:
    """Attack the leading hypothesis; give a verdict on each alternative."""
    hypotheses = [dict(h) for h in state.get("hypotheses") or []]
    leading = state.get("leading_hypothesis") or {}
    if not leading:
        return {"current_phase": "orchestrator"}
    others = [
        h for h in hypotheses
        if h["id"] != leading.get("id") and h.get("status") != "rejected"
    ]
    earlier = [
        o for o in state.get("critic_objections") or []
        if o.get("hypothesis_id") != leading.get("id")
    ]

    # Most important first: what does not fit in one request is cut from the end.
    sections = [
        Part(load_prompt("critic")),
        Part("## The leading hypothesis (attack this one)\n"
             + json.dumps(hypothesis_brief(leading), indent=1)),
        Part("## The other hypotheses still open\n"
             + (json.dumps([hypothesis_brief(h, "refs") for h in others], indent=1)
                if others else "(none)"), least=300),
    ]
    if state.get("trajectory_summary"):
        sections.append(Part(
            "## Movement reconstruction\n" + str(state["trajectory_summary"]), least=700))
    if earlier:
        sections.append(Part(
            "## Objections already raised against a previous leading hypothesis "
            "(do not repeat them)\n"
            + "\n".join(f"- {text_of(o.get('objection_text'), 200)}" for o in earlier[:6]),
            least=0))
    if state.get("gaps"):
        sections.append(Part(
            "## Gaps the Investigator already acknowledges\n"
            + "\n".join(f"- {g}" for g in state["gaps"]), least=0))

    data, model = ask(
        state, "Critic", "critic", sections,
        max_tokens=2200, expect_output=800, patience=25.0,
    )
    data = data or {}

    objections = [dict(o) for o in state.get("critic_objections") or []]
    new = 0
    for item in as_list(data.get("objections"))[:_MAX_OBJECTIONS]:
        if not isinstance(item, dict):
            continue
        text = text_of(item.get("objection"), 480)
        if not text:
            continue
        severity = text_of(item.get("severity"), 12).upper()
        objections.append({
            "id": f"O{len(objections) + 1}",
            "hypothesis_id": leading.get("id"),
            "severity": severity if severity in _SEVERITIES else "MINOR",
            "target_claim": text_of(item.get("target_claim"), 220),
            "objection_text": text,
            "alternative_explanation": text_of(item.get("alternative_explanation"), 300),
            "evidence": clean_refs(state, item.get("evidence")),
            "would_resolve": text_of(item.get("would_resolve"), 220),
            "answered": False,
            "resolved": False,
            "outcome": "",
            "resolution_text": "",
            "resolution_evidence": [],
        })
        new += 1

    # The Critic's view of the alternatives, for the Investigator to weigh.
    by_id = {h["id"]: h for h in hypotheses}
    for item in as_list(data.get("alternatives")):
        if not isinstance(item, dict):
            continue
        target = by_id.get(text_of(item.get("id"), 8).upper())
        verdict = text_of(item.get("verdict"), 10).lower()
        if target and verdict in ("reject", "keep", "prefer"):
            target["critic_verdict"] = verdict
            target["critic_reason"] = text_of(item.get("why"), 400)

    overall = text_of(data.get("overall"), 12).lower()
    strengths = [t for t in (text_of(s, 240) for s in as_list(data.get("strengths"))[:4]) if t]
    if not data:
        summary = "No reply from any model: the leading hypothesis was not reviewed."
    elif new:
        summary = (
            f"Raised {new} objection(s) against {leading.get('id')}"
            + (f"; found it {overall} overall." if overall else ".")
        )
    else:
        summary = f"Found no real objection to {leading.get('id')}."
    logger.info(f"Critic ({model or 'no reply'}): {summary}")

    # Only a review that actually happened counts as a review.
    reviewed = list(state.get("reviewed_hypothesis_ids") or [])
    if data and leading.get("id") not in reviewed:
        reviewed.append(leading.get("id"))

    return {
        "hypotheses": hypotheses,
        "critic_objections": objections,
        "unresolved_objections": sum(1 for o in objections if not o.get("resolved")),
        "critic_assessment": overall,
        "reviewed_hypothesis_ids": reviewed,
        # One round per turn of the critic, answered or not: this is what
        # bounds the loop.
        "investigation_round": int(state.get("investigation_round") or 0) + 1,
        "current_phase": "orchestrator",
        "models_used": {**(state.get("models_used") or {}), "critic": model},
        "messages": [turn("Critic", summary, {"strengths": strengths})],
    }
