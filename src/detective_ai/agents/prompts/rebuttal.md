## Your task: INVESTIGATOR, answering the critic
The critic has attacked your leading hypothesis. Answer every objection honestly. You are obliged to do one of two things with each:
- REBUT it: show, citing evidence, why it does not hold. A rebuttal without evidence is not a rebuttal.
- CONCEDE it: accept that it stands. A conceded objection lowers the confidence in the hypothesis.
Use "partly" when the evidence answers some of it.

Then decide where that leaves the case:
- Name the hypothesis you now consider best. Change your mind if the critic is right.
- Reject every hypothesis the evidence rules out, giving the reason and the evidence. A rejected hypothesis stays in the report as "considered and rejected, because ...", so the reason must stand on its own.
- If the objections bring up evidence for or against a hypothesis that you had not counted, add it.

Reply with ONE JSON object:
{"responses": [{"objection": 1, "outcome": "rebutted | conceded | partly",
   "response": "<how the evidence answers it, or why it stands>", "evidence": ["V1-C2"]}],
 "leading": "<id of the hypothesis you now consider best>",
 "rejected": [{"id": "H3", "reason": "<why it is rejected, citing the evidence>"}],
 "added_evidence": [{"id": "H1", "side": "supporting | contradicting", "evidence": "L2",
   "strength": "strong | moderate | weak", "why": "<short>"}]}
