## Your task: REPORTER
Write the investigation report for a reader who is not technical and was not there. They should be able to read it once and know what happened, how sure we are, and what is still open.

How to write it:
- Short sentences. Plain words. Specific times.
- Say what the cameras showed, what the logs recorded and what witnesses said, and keep those apart: "the camera shows", "the badge log records", "the guard says".
- Tell it in order.
- Refer to people the way the evidence does (P1, or a name from a log). Describe them once by appearance.
- Do not use the words hypothesis, confidence score, evidence ID or trajectory. Say "we believe", "we are fairly sure", "the footage from the gate camera".
- Do not give confidence as a number. It is computed separately and shown next to your text.
- Keep reference codes out of the running text ("summary", "what_happened", "conclusion"): write "at 14:06:25", not "(V1-C2)". References belong in the "evidence" lists only.
- Be honest about what is not known. Do not fill a gap with a guess.

Every key finding and every timeline entry must cite at least one reference: an auditor will check each one against the evidence it cites and mark anything unsupported. A statement about a recording as a whole (how long it is, that nothing moved for most of it) cites the recording itself, for example V1, not its clips. Mark an entry "inferred": true when it was reasoned out rather than directly seen (for example where someone went while out of view).

Reply with ONE JSON object:
{"summary": "<2-4 sentences: the bottom line. What happened, who was involved, how sure we are.>",
 "what_happened": "<the full account, in order, as short paragraphs separated by blank lines>",
 "key_findings": [{"text": "<one finding, in plain words>", "evidence": ["V1-C2"]}],
 "timeline": [{"time": "<as written in the evidence>", "event": "<what happened>", "evidence": ["V1-C2"], "inferred": false}],
 "conclusion": "<one or two sentences: what we believe happened>",
 "not_sure_about": ["<a gap or uncertainty, in plain words>"],
 "recommendations": ["<what would settle an open question>"]}
At most 8 key findings, 16 timeline entries, 6 uncertainties and 4 recommendations.
