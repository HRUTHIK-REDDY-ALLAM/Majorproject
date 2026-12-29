"""Investigator agent: proposes hypotheses, and answers the critic.

Two turns in the investigation:

* `investigator_node` reads the evidence, states what it establishes and
  proposes competing hypotheses, each with the evidence for and against it.
* `rebuttal_node` runs after the Critic. The Investigator must rebut each
  objection with evidence or concede it, and may reject hypotheses, giving
  the reason.

The Investigator never sets a confidence. It cites evidence; the
orchestrator computes confidence from what was cited.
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
    reliability_of,
    text_of,
    turn,
)
from detective_ai.agents.state import AgentState
from detective_ai.hypothesis.scoring import link_weight

logger = logging.getLogger(__name__)

_MAX_HYPOTHESES = 4
_MAX_LINKS = 6


def _links(state: AgentState, raw: Any) -> list[dict]:
    """Evidence links as the model gave them, kept only where the evidence
    exists. A reference the model made up carries no weight."""
    links: list[dict] = []
    seen: set[str] = set()
    for item in as_list(raw)[: _MAX_LINKS * 2]:
        if isinstance(item, str):
            item = {"evidence": item}
        if not isinstance(item, dict):
            continue
        strength = text_of(item.get("strength"), 12).lower() or "moderate"
        if strength not in ("strong", "moderate", "weak"):
            strength = "moderate"
        for ref in clean_refs(state, item.get("evidence") or item.get("ref")):
            if ref in seen or len(links) >= _MAX_LINKS:
                continue
            seen.add(ref)
            links.append({
                "ref": ref,
                "strength": strength,
                "weight": link_weight(strength, reliability_of(state, ref)),
                "why": text_of(item.get("why"), 200),
            })
    return links


def _one_side_each(supporting: list[dict], contradicting: list[dict]) -> tuple[list, list]:
    """A piece of evidence counts for a hypothesis or against it, not both.

    When a model lists the same item on both sides it stays on the side it
    bears on more strongly; if it bears equally on both it says nothing
    either way and is dropped from both.
    """
    against = {link["ref"]: link for link in contradicting}
    drop_for: set[str] = set()
    drop_against: set[str] = set()
    for link in supporting:
        other = against.get(link["ref"])
        if other is None:
            continue
        if link["weight"] >= other["weight"]:
            drop_against.add(link["ref"])
        if link["weight"] <= other["weight"]:
            drop_for.add(link["ref"])
    return (
        [link for link in supporting if link["ref"] not in drop_for],
        [link for link in contradicting if link["ref"] not in drop_against],
    )


def investigator_node(state: AgentState) -> dict[str, Any]:
    """First turn: findings, competing hypotheses, gaps."""
    data, model = ask(
        state, "Investigator", "agent", load_prompt("investigator"), evidence="detail",
        max_tokens=3400, expect_output=1400, patience=75.0, reasoning_effort="medium",
    )
    if not data:
        return {
            "error": "The reasoning model did not return an analysis of the evidence.",
            "current_phase": "orchestrator",
            "messages": [turn("Investigator", "No usable reply from any model.")],
        }

    findings = []
    for item in as_list(data.get("findings"))[:8]:
        if isinstance(item, str):
            item = {"text": item}
        if isinstance(item, dict) and text_of(item.get("text")):
            findings.append({
                "text": text_of(item.get("text"), 320),
                "evidence": clean_refs(state, item.get("evidence")),
                "kind": text_of(item.get("kind"), 30) or "evidence",
            })

    hypotheses = []
    for item in as_list(data.get("hypotheses"))[:_MAX_HYPOTHESES]:
        if not isinstance(item, dict) or not text_of(item.get("title")):
            continue
        supporting, contradicting = _one_side_each(
            _links(state, item.get("supporting")), _links(state, item.get("contradicting"))
        )
        hypotheses.append({
            "id": f"H{len(hypotheses) + 1}",
            "title": text_of(item.get("title"), 160),
            "description": text_of(item.get("description"), 500),
            "subject": text_of(item.get("subject"), 60),
            "status": "open",
            "supporting": supporting,
            "contradicting": contradicting,
            "rejection_reason": "",
        })
    if not hypotheses:
        return {
            "error": "The reasoning model did not propose any hypothesis for the evidence.",
            "current_phase": "orchestrator",
            "messages": [turn("Investigator", "Reply contained no hypotheses.", data)],
        }

    gaps = [t for t in (text_of(g, 220) for g in as_list(data.get("gaps"))[:6]) if t]
    logger.info(
        f"Investigator ({model}): {len(findings)} finding(s), "
        f"{len(hypotheses)} hypothesis(es), {len(gaps)} gap(s)."
    )
    return {
        "findings": findings,
        "hypotheses": hypotheses,
        "gaps": gaps,
        "gaps_found": len(gaps),
        "assessment": text_of(data.get("assessment"), 1200),
        "current_phase": "orchestrator",
        "models_used": {**(state.get("models_used") or {}), "investigator": model},
        "messages": [turn(
            "Investigator",
            f"Proposed {len(hypotheses)} hypothesis(es) from {len(findings)} finding(s).",
            {"hypotheses": [h["title"] for h in hypotheses], "gaps": gaps},
        )],
    }


# ── Answering the critic ──────────────────────────────────────────────────────

_SOFTER = {"CRITICAL": "MAJOR", "MAJOR": "MINOR", "MINOR": "MINOR"}


def rebuttal_node(state: AgentState) -> dict[str, Any]:
    """Second turn: rebut or concede each objection; reject what is ruled out."""
    hypotheses = [dict(h) for h in state.get("hypotheses") or []]
    objections = [dict(o) for o in state.get("critic_objections") or []]
    leading = state.get("leading_hypothesis") or {}
    by_id = {h["id"]: h for h in hypotheses}

    pending = [
        o for o in objections
        if o.get("hypothesis_id") == leading.get("id") and not o.get("answered")
    ]
    if not pending:
        return {"current_phase": "orchestrator"}

    listing = "\n".join(
        f"{n}. [{o.get('severity')}] Claim challenged: {o.get('target_claim')}\n"
        f"   Objection: {o.get('objection_text')}\n"
        f"   Alternative explanation: {o.get('alternative_explanation') or '(none given)'}\n"
        f"   Evidence the critic points to: {', '.join(o.get('evidence') or []) or '(none)'}"
        for n, o in enumerate(pending, start=1)
    )
    others = [
        {**hypothesis_brief(h, with_evidence=False),
         "critic_verdict": h.get("critic_verdict") or "", "critic_reason": h.get("critic_reason") or ""}
        for h in hypotheses if h["id"] != leading.get("id") and h.get("status") != "rejected"
    ]
    task = [
        Part(load_prompt("rebuttal")),
        Part("## The critic's objections\n" + listing),
        Part("## Your leading hypothesis\n" + json.dumps(hypothesis_brief(leading), indent=1),
             least=900),
        Part("## The other hypotheses still open, with the critic's verdict on each\n"
             + (json.dumps(others, indent=1) if others else "(none)"), least=200),
    ]
    # Answering the Critic is the Investigator's own reasoning: worth waiting
    # the minute it can take for its model's budget to free up again.
    data, model = ask(
        state, "Investigator", "agent", task,
        max_tokens=2600, expect_output=900, patience=75.0, reasoning_effort="medium",
    )
    data = data or {}

    # ── Each objection: rebutted, conceded, or partly answered ────────────
    answers: dict[int, dict] = {}
    for item in as_list(data.get("responses")):
        if not isinstance(item, dict):
            continue
        try:
            answers[int(str(item.get("objection")))] = item
        except (TypeError, ValueError):
            continue
    rebutted = conceded = 0
    for n, objection in enumerate(pending, start=1):
        answer = answers.get(n) or {}
        outcome = text_of(answer.get("outcome"), 12).lower()
        refs = clean_refs(state, answer.get("evidence"))
        if outcome == "rebutted" and not refs and state.get("evidence_index"):
            outcome = "partly"  # a rebuttal has to stand on evidence
        if outcome not in ("rebutted", "conceded", "partly"):
            outcome = "conceded"  # an objection left unanswered stands
        objection["answered"] = True
        objection["outcome"] = outcome
        objection["resolved"] = outcome == "rebutted"
        objection["resolution_text"] = text_of(answer.get("response"), 450) or (
            "The Investigator gave no answer to this objection, so it stands."
        )
        objection["resolution_evidence"] = refs
        if outcome == "partly":
            objection["severity"] = _SOFTER.get(objection.get("severity", "MINOR"), "MINOR")
        rebutted += outcome == "rebutted"
        conceded += outcome != "rebutted"

    # ── Evidence the exchange brought up ──────────────────────────────────
    for item in as_list(data.get("added_evidence"))[:8]:
        if not isinstance(item, dict):
            continue
        target = by_id.get(text_of(item.get("id"), 8).upper())
        side = "contradicting" if "contra" in text_of(item.get("side"), 20).lower() \
            else "supporting"
        if not target or target.get("status") == "rejected":
            continue
        strength = text_of(item.get("strength"), 12).lower() or "moderate"
        if strength not in ("strong", "moderate", "weak"):
            strength = "moderate"
        # Evidence already weighed for this hypothesis, on either side, is
        # not weighed a second time.
        have = {link["ref"] for link in target["supporting"] + target["contradicting"]}
        for ref in clean_refs(state, item.get("evidence")):
            if ref not in have and len(target[side]) < _MAX_LINKS + 3:
                have.add(ref)
                target[side] = [*target[side], {
                    "ref": ref, "strength": strength,
                    "weight": link_weight(strength, reliability_of(state, ref)),
                    "why": text_of(item.get("why"), 200),
                }]

    # ── Hypotheses the Investigator rejects ───────────────────────────────
    chosen = text_of(data.get("leading"), 8).upper()
    rejected = []
    for item in as_list(data.get("rejected"))[:4]:
        if not isinstance(item, dict):
            continue
        target = by_id.get(text_of(item.get("id"), 8).upper())
        reason = text_of(item.get("reason"), 320)
        # The hypothesis it has just named as best cannot also be rejected,
        # and a rejection needs a reason that can be reported.
        if target and reason and target["id"] != chosen and target.get("status") != "rejected":
            open_count = sum(1 for h in hypotheses if h.get("status") != "rejected")
            if open_count > 1:
                target["status"] = "rejected"
                target["rejection_reason"] = reason
                rejected.append(target["id"])

    logger.info(
        f"Investigator rebuttal ({model or 'no reply'}): {rebutted} rebutted, "
        f"{conceded} conceded or partly answered, {len(rejected)} hypothesis(es) rejected."
    )
    return {
        "hypotheses": hypotheses,
        "critic_objections": objections,
        "unresolved_objections": sum(1 for o in objections if not o.get("resolved")),
        "current_phase": "orchestrator",
        "models_used": {**(state.get("models_used") or {}), "rebuttal": model},
        "messages": [turn(
            "Investigator",
            f"Answered {len(pending)} objection(s): {rebutted} rebutted, "
            f"{conceded} conceded or partly answered."
            + (f" Rejected {', '.join(rejected)}." if rejected else ""),
            {"considers_best": chosen or leading.get("id")},
        )],
    }
