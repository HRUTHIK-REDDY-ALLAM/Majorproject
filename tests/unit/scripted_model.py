"""A stand-in for the reasoning models, for tests of the investigation.

It answers each agent according to the task it was given. The replies tell
a small story about the gate case used throughout the tests, whose evidence
is V1-C1, V1-C2, V1-C3 (clips), L1 (a badge entry) and W1 (a witness):

* the Investigator proposes three hypotheses (one of them citing a
  reference that does not exist);
* the Critic raises a critical and a minor objection to the first;
* the Investigator rebuts the first with evidence and concedes the second,
  and rejects the second hypothesis;
* the Reporter writes a report with one finding that cites nothing;
* the Auditor checks the claims.

Any reply can be replaced: `Script(critic={...})`. A reply may be a
function of the task text, or None for a model that does not answer.
"""

from __future__ import annotations

from detective_ai import llm


class Script:
    """Answers each agent according to the task it was given."""

    def __init__(self, **overrides):
        self.calls: list[str] = []
        self.replies = {
            "investigator": {
                "findings": [
                    {"text": "P1 was at the gate at 14:06.", "evidence": ["V1-C1", "V1-C2"]},
                    {"text": "A badge entry precedes it.", "evidence": ["L1"]},
                ],
                "hypotheses": [
                    {"id": "A", "title": "Ordinary use of the gate",
                     "description": "P1 used the gate normally.", "subject": "P1",
                     "supporting": [
                         {"evidence": "V1-C1", "strength": "strong", "why": "seen at the gate"},
                         {"evidence": "V1-C2", "strength": "strong", "why": "leaves calmly"},
                         {"evidence": "L1", "strength": "moderate", "why": "badged in"},
                         {"evidence": "V9-C9", "strength": "strong", "why": "made up"},
                     ],
                     "contradicting": []},
                    {"id": "B", "title": "The delivery driver forced the gate",
                     "description": "As the witness says.", "subject": "driver",
                     "supporting": [{"evidence": "W1", "strength": "moderate",
                                     "why": "the witness says so"}],
                     "contradicting": [{"evidence": "V1-C2", "strength": "strong",
                                        "why": "nobody forces anything"}]},
                    {"id": "C", "title": "Someone unseen tampered with it",
                     "description": "Pure speculation.", "subject": "",
                     "supporting": [],
                     "contradicting": [
                         {"evidence": "V1-C1", "strength": "strong", "why": "only P1 is seen"},
                         {"evidence": "V1-C2", "strength": "strong", "why": "only P1 is seen"},
                         {"evidence": "L1", "strength": "strong", "why": "one badge entry"},
                     ]},
                ],
                "gaps": ["What P1 reached for is not visible."],
                "assessment": "Ordinary use is the best explanation.",
            },
            "critic": {
                "overall": "moderate",
                "objections": [
                    {"severity": "CRITICAL", "target_claim": "P1 used the gate normally",
                     "objection": "Reaching up at the wall is not explained.",
                     "alternative_explanation": "P1 was tampering with a sensor.",
                     "evidence": ["V1-C1"], "would_resolve": "A closer view of the wall."},
                    {"severity": "MINOR", "target_claim": "badged in",
                     "objection": "The badge holder may not be P1.",
                     "alternative_explanation": "Someone else badged in.",
                     "evidence": ["L1"]},
                ],
                "alternatives": [{"id": "H2", "verdict": "reject",
                                  "why": "rests on one unreliable witness"}],
                "strengths": ["Consistent with the footage."],
            },
            "rebuttal": {
                "responses": [
                    {"objection": 1, "outcome": "rebutted",
                     "response": "P1 then sits and leaves; nothing is taken or forced.",
                     "evidence": ["V1-C2"]},
                    {"objection": 2, "outcome": "conceded",
                     "response": "Nothing ties the badge to P1."},
                ],
                "leading": "H1",
                "rejected": [{"id": "H2", "reason": "Only an unreliable witness (W1) says "
                                                    "so, and the footage contradicts it."}],
                "added_evidence": [],
            },
            "reporter": {
                "summary": "P1 used the gate normally at 14:06.",
                "what_happened": "P1 walked to the gate.\n\nP1 then left.",
                "key_findings": [
                    {"text": "P1 was at the gate at 14:06.", "evidence": ["V1-C1"]},
                    {"text": "P1 is A. Kumar.", "evidence": []},
                ],
                "timeline": [
                    {"time": "14:06:00", "event": "P1 walks to the gate", "evidence": ["V1-C1"]},
                    {"time": "14:06:30", "event": "P1 leaves", "evidence": ["V1-C2"],
                     "inferred": False},
                ],
                "conclusion": "We believe P1 used the gate normally.",
                "not_sure_about": ["What P1 reached for."],
                "recommendations": ["Check the wall-mounted sensor."],
            },
            "verifier": {
                "results": [
                    {"claim": 1, "status": "SUPPORTED", "note": "stated"},
                    {"claim": 2, "status": "SUPPORTED", "note": "stated"},
                    {"claim": 3, "status": "PARTLY", "note": "time differs"},
                    {"claim": 4, "status": "SUPPORTED", "note": "stated"},
                ],
                "overall": "Mostly supported.",
            },
        }
        self.replies.update(overrides)

    def agent_for(self, system: str, user: str) -> str:
        if "You are the Auditor" in system:
            return "verifier"
        if "answering the critic" in user:
            return "rebuttal"
        for name in ("INVESTIGATOR", "CRITIC", "REPORTER"):
            if f"## Your task: {name}" in user:
                return name.lower()
        raise AssertionError(f"unrecognised task: {user[:80]}")

    def __call__(self, system, user, **kwargs):
        agent = self.agent_for(system, user)
        self.calls.append(agent)
        reply = self.replies[agent]
        if callable(reply):
            reply = reply(user)
        return llm.LLMResult(reply, f"model-for-{agent}", "{}")
