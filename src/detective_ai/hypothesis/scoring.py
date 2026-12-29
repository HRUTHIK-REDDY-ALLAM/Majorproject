"""How confident the system is in a hypothesis, computed from its evidence.

A language model asked "how sure are you?" will produce a number, but the
number means nothing: it is not tied to anything that can be checked. Here
the confidence of a hypothesis is a function of exactly three things, all
visible in the report:

* the evidence cited FOR it, each item weighted by how strongly it bears on
  the hypothesis and how reliable its source is (a clip a vision model
  described counts for more than one where only a motion detector fired;
  an access-log entry for more than an uncertain witness);
* the evidence cited AGAINST it, weighted the same way;
* the critic's objections that were not answered, by severity.

Because it is a function of the cited evidence, the question "what if this
piece of evidence were false?" has a real answer: remove it and recompute.
That is what the counterfactual endpoint does.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from detective_ai.core.enums import HypothesisStatus
from detective_ai.core.models import Hypothesis, HypothesisEvidence
from detective_ai.hypothesis.tracker import HypothesisTracker

# How much a link counts, by how directly the evidence bears on the hypothesis.
STRENGTH_WEIGHT = {"strong": 1.0, "moderate": 0.6, "weak": 0.3}
# What an unanswered objection costs.
OBJECTION_PENALTY = {"CRITICAL": 0.15, "MAJOR": 0.07, "MINOR": 0.03}
# A hypothesis with nothing cited for it is speculation, not a coin toss.
UNSUPPORTED_CONFIDENCE = 0.25
# Hypotheses below this are rejected outright.
PRUNE_THRESHOLD = 0.15
# How quickly certainty grows with the amount of evidence.
_MASS_RATE = 0.45
_DEFAULT_RELIABILITY = 0.7


def strength_weight(strength: Any) -> float:
    return STRENGTH_WEIGHT.get(str(strength or "moderate").strip().lower(), 0.6)


def link_weight(strength: Any, reliability: float | None) -> float:
    """Weight of one piece of evidence for or against a hypothesis."""
    reliability = _DEFAULT_RELIABILITY if reliability is None else float(reliability)
    return round(strength_weight(strength) * max(0.05, min(1.0, reliability)), 4)


def evidence_confidence(supporting: list[float], contradicting: list[float]) -> float:
    """Confidence from the weights of the evidence for and against.

    The balance of evidence says which way it points; the amount of
    evidence says how far to move from "cannot tell" (0.5) towards it. One
    weak item barely moves it, several strong and reliable ones move it
    most of the way, and it never reaches certainty.
    """
    for_it, against = sum(supporting), sum(contradicting)
    mass = for_it + against
    if mass <= 0:
        return UNSUPPORTED_CONFIDENCE
    certainty = 1.0 - 1.0 / (1.0 + _MASS_RATE * mass)
    if for_it <= 0:
        # Only evidence against: below "speculation", and lower the more there is.
        return round(UNSUPPORTED_CONFIDENCE * (1.0 - certainty), 3)
    balance = for_it / mass
    return round(0.5 + (balance - 0.5) * certainty, 3)


def objection_penalty(objections: list[dict] | None, hypothesis_id: str) -> float:
    """Total cost of the unanswered objections against one hypothesis."""
    total = 0.0
    for objection in objections or []:
        if objection.get("hypothesis_id") != hypothesis_id or objection.get("resolved"):
            continue
        severity = str(objection.get("severity") or "MINOR").upper()
        total += OBJECTION_PENALTY.get(severity, OBJECTION_PENALTY["MINOR"])
    return round(min(0.45, total), 3)


def score(supporting: list[float], contradicting: list[float], penalty: float = 0.0) -> dict:
    evidence = evidence_confidence(supporting, contradicting)
    return {
        "confidence": round(max(0.02, min(0.98, evidence - penalty)), 3),
        "evidence_score": evidence,
        "objection_penalty": round(penalty, 3),
    }


def make_scorer(objections: list[dict] | None = None) -> Callable[[Hypothesis], float]:
    """A confidence function for `HypothesisTracker`, closed over the
    critic's objections. The tracker identifies hypotheses by `Hypothesis.id`."""

    def scorer(hypothesis: Hypothesis) -> float:
        return score(
            [e.weight for e in hypothesis.supporting_evidence],
            [e.weight for e in hypothesis.contradicting_evidence],
            objection_penalty(objections, hypothesis.id),
        )["confidence"]

    return scorer


def score_hypothesis(hypothesis: dict, objections: list[dict] | None = None) -> dict:
    """Score a hypothesis held as a plain dict (as in the agent state and
    in a stored report), and write the result back into it."""
    result = score(
        [float(link.get("weight") or 0.0) for link in hypothesis.get("supporting") or []],
        [float(link.get("weight") or 0.0) for link in hypothesis.get("contradicting") or []],
        objection_penalty(objections, str(hypothesis.get("id") or "")),
    )
    hypothesis.update(result)
    return result


def describe_confidence(confidence: float) -> str:
    if confidence >= 0.75:
        return "high"
    if confidence >= 0.55:
        return "medium"
    return "low"


def explain(hypothesis: dict) -> str:
    """One sentence on where a hypothesis's confidence comes from."""
    supporting = hypothesis.get("supporting") or []
    contradicting = hypothesis.get("contradicting") or []
    parts = [
        f"{len(supporting)} piece(s) of evidence support it"
        + (f" and {len(contradicting)} count against it" if contradicting else "")
    ]
    penalty = float(hypothesis.get("objection_penalty") or 0.0)
    if penalty:
        parts.append(f"unanswered objections lower it by {penalty:.0%}")
    return "; ".join(parts) + "."


def build_tracker(hypotheses: list[dict], objections: list[dict] | None = None,
                  case_id: str = "") -> HypothesisTracker:
    """Rebuild a HypothesisTracker from hypotheses held as dicts.

    Used for counterfactuals: the tracker is copied, one piece of evidence
    is removed from every hypothesis, and each is scored again with the
    same function that produced the report.
    """
    # Nothing is pruned here: the tracker only holds what is still open, and
    # removing evidence must be able to reorder all of it.
    scorer = make_scorer(objections)
    tracker = HypothesisTracker(prune_threshold=0.0, max_active=10 ** 6, scorer=scorer)
    for item in hypotheses:
        if str(item.get("status")) == "rejected":
            continue
        hypothesis = Hypothesis(
            id=str(item.get("id") or ""),
            case_id=case_id,
            title=str(item.get("title") or "Hypothesis"),
            description=str(item.get("description") or ""),
            suspect_identity=str(item.get("subject") or "") or None,
            confidence=float(item.get("confidence") or 0.0),
            status=HypothesisStatus.ACTIVE,
            supporting_evidence=[
                HypothesisEvidence(
                    evidence_id=str(link.get("ref") or ""), relationship="supports",
                    weight=float(link.get("weight") or 0.0),
                    reasoning=str(link.get("why") or ""),
                )
                for link in item.get("supporting") or []
            ],
            contradicting_evidence=[
                HypothesisEvidence(
                    evidence_id=str(link.get("ref") or ""), relationship="contradicts",
                    weight=float(link.get("weight") or 0.0),
                    reasoning=str(link.get("why") or ""),
                )
                for link in item.get("contradicting") or []
            ],
        )
        # Scored here by the same function a counterfactual will use, so
        # that only hypotheses which lose evidence show a change.
        hypothesis.confidence = scorer(hypothesis)
        tracker.add_hypothesis(hypothesis)
    return tracker
