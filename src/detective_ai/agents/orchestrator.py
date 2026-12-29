"""Orchestrator: keeps the hypotheses and decides which agent works next.

This is the multi-hypothesis tracker of the system. The other agents only
propose: the Investigator proposes hypotheses and evidence for and against
them, the Critic proposes objections, the Investigator proposes which
objections are answered and which hypotheses to reject. The orchestrator
turns that into the state of the investigation:

* it scores every open hypothesis from the evidence cited for and against
  it and the objections left unanswered (see `hypothesis.scoring`), so
  confidence is never a number a model made up;
* it rejects hypotheses that fall below the threshold, recording why, so
  the report can say "considered and rejected, because ...";
* it names the leading hypothesis: always the one with the highest
  computed confidence;
* it routes: a hypothesis that takes the lead must face the critic (once)
  before it can be reported, for at most `max_rounds` critic reviews.

It makes no model call. Routing an investigation is bookkeeping, and
spending a model call on it would cost a fifth of the per-minute budget
for nothing.
"""

from __future__ import annotations

import logging
from typing import Any

from detective_ai.agents.common import turn
from detective_ai.agents.state import AgentState
from detective_ai.hypothesis.scoring import PRUNE_THRESHOLD, score_hypothesis

logger = logging.getLogger(__name__)


def settle_hypotheses(hypotheses: list[dict], objections: list[dict]) -> dict | None:
    """Score, prune and rank. Updates the hypotheses in place and returns
    the leading one (None if there are no hypotheses at all)."""
    # Every hypothesis is scored, the rejected ones too, so that the report
    # shows what each one came to once the objections to it were counted.
    for hypothesis in hypotheses:
        score_hypothesis(hypothesis, objections)
    open_ones = [h for h in hypotheses if h.get("status") != "rejected"]

    # Reject what the evidence has left behind, but never the last one.
    open_ones.sort(key=lambda h: -float(h.get("confidence") or 0.0))
    for hypothesis in open_ones[1:]:
        if float(hypothesis.get("confidence") or 0.0) < PRUNE_THRESHOLD:
            hypothesis["status"] = "rejected"
            cause = (
                "The Critic's objections to it could not be answered"
                if float(hypothesis.get("objection_penalty") or 0.0) > 0
                else "The evidence for it is too thin"
            )
            hypothesis["rejection_reason"] = hypothesis.get("rejection_reason") or (
                f"{cause}: its confidence ({float(hypothesis['confidence']):.0%}) is below "
                f"the {PRUNE_THRESHOLD:.0%} needed to keep a hypothesis open."
            )
    open_ones = [h for h in open_ones if h.get("status") != "rejected"]
    if not open_ones:
        return None
    leading = open_ones[0]
    for hypothesis in open_ones:
        hypothesis["status"] = "leading" if hypothesis is leading else "open"
    return leading


def orchestrator_node(state: AgentState) -> dict[str, Any]:
    """Settle the hypotheses after the last agent's turn and pick the next."""
    hypotheses = [dict(h) for h in state.get("hypotheses") or []]
    objections = state.get("critic_objections") or []
    rounds = int(state.get("investigation_round") or 0)
    max_rounds = max(1, int(state.get("max_rounds") or 1))

    if state.get("error"):
        return {"current_phase": "end", "should_continue": False}

    # An objection counts against a hypothesis only once the Investigator
    # has had the chance to answer it; until then it is pending.
    leading = settle_hypotheses(hypotheses, [o for o in objections if o.get("answered")])
    update: dict[str, Any] = {
        "hypotheses": hypotheses,
        "leading_hypothesis": leading,
        "active_hypothesis_id": leading["id"] if leading else None,
    }

    if state.get("report_final"):
        next_agent = "end"
    elif state.get("verification_results") is not None and state.get("report_draft"):
        next_agent = "finalize"
    elif state.get("report_draft"):
        next_agent = "verifier"
    elif not hypotheses:
        next_agent = "investigator"
    elif leading is None:
        next_agent = "reporter"
    elif state.get("trajectory_summary") is None:
        next_agent = "trajectory"
    else:
        reviewed = leading["id"] in (state.get("reviewed_hypothesis_ids") or [])
        unanswered = [
            o for o in objections
            if o.get("hypothesis_id") == leading["id"] and not o.get("answered")
        ]
        if unanswered:
            # The critic has objected: the Investigator must answer.
            next_agent = "rebuttal"
        elif not reviewed and rounds < max_rounds:
            # Whatever leads has to have faced the critic. One that was
            # reviewed, lost the lead and regained it is not reviewed again.
            next_agent = "critic"
        else:
            next_agent = "reporter"

    summary = (
        f"Leading: {leading['id']} \"{leading.get('title')}\" at "
        f"{float(leading.get('confidence') or 0):.0%}. " if leading else "No hypothesis yet. "
    ) + f"Next: {next_agent}."
    logger.info(f"Orchestrator: {summary}")
    update.update({
        "current_phase": next_agent,
        "should_continue": next_agent != "end",
        "messages": [turn("Orchestrator", summary, [
            {"id": h.get("id"), "status": h.get("status"), "confidence": h.get("confidence")}
            for h in hypotheses
        ])],
    })
    return update
