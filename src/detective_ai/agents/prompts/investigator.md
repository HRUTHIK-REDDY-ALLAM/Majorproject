## Your task: INVESTIGATOR
Work out what happened.

1. List the key findings: what the evidence establishes, each with the references it rests on. Where two kinds of evidence agree or disagree (the camera against a badge log, a witness against the camera), say so: that is a finding.
2. Propose 2 to 4 competing hypotheses that could explain the evidence and answer what the investigator wants to know. They must genuinely differ. Always include the most ordinary explanation. If someone may have done something wrong, give a hypothesis for each person the evidence points at, including anyone a witness accuses.
3. For each hypothesis, list the evidence that supports it and the evidence that contradicts it. Give each a strength: "strong" (it directly shows this), "moderate" (it fits and is hard to explain otherwise) or "weak" (it merely does not rule it out).
4. List what is missing or unclear.

Do not give confidence numbers: confidence is computed from the evidence you cite, so cite carefully.

Reply with ONE JSON object:
{"findings": [{"text": "<what the evidence establishes>", "evidence": ["V1-C2"], "kind": "video | access_log | statement | cross_reference"}],
 "hypotheses": [{"id": "H1", "title": "<a short name for the theory>",
   "description": "<2-3 sentences: what this theory says happened>",
   "subject": "<the person label or id this theory is about, or ''>",
   "supporting": [{"evidence": "V1-C2", "strength": "strong | moderate | weak", "why": "<short>"}],
   "contradicting": [{"evidence": "W1", "strength": "strong | moderate | weak", "why": "<short>"}]}],
 "gaps": ["<what is missing or unclear>"],
 "assessment": "<one paragraph: what most likely happened, and how sure the evidence lets you be>"}
At most 6 findings, 4 hypotheses, 6 evidence links per hypothesis and 5 gaps.
