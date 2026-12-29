"""Answering questions about a case.

A question is answered in up to two steps:

1. From what is written down. The relevant evidence is retrieved (the
   clips that match the question, an index of the whole recording, logs
   and statements) and a reasoning model answers from it.
2. By looking. The written descriptions are general-purpose: they say who
   did what, not the colour of every bag. If the model finds that the
   answer is a visible detail the description does not state, or that the
   clip in question was never described at all, the frames of that clip
   are shown to the vision model together with the question.

The two steps use different models, so they draw on separate free-tier
budgets, and most questions never need the second.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

from detective_ai import llm
from detective_ai.config import settings
from detective_ai.core.timeutil import utcnow
from detective_ai.storage.case_context import CaseEvidence, clip_body, clip_span_label
from detective_ai.storage.database import db

logger = logging.getLogger(__name__)

_PROMPT_PATH = Path(__file__).resolve().parent / "agents" / "prompts" / "qa.md"
_HISTORY_TURNS = 3
_LOOK_FRAMES = 12
# How much evidence a question is answered from: the clips that match it in
# full, their neighbours, and a line for every other clip. More would let
# only one question a minute through each model's free budget.
_EVIDENCE_TOKENS = 2600


class QuestionError(RuntimeError):
    """The question could not be answered, with a message fit to show."""


def _load_prompt() -> str:
    return _PROMPT_PATH.read_text(encoding="utf-8")


def _report_block(report) -> str:
    """The conclusions of a completed investigation, briefly."""
    if not isinstance(report, dict) or report.get("error"):
        return ""
    lines = ["## Investigation report (conclusions already reached for this case)"]
    if report.get("summary"):
        lines.append(f"Summary: {str(report['summary'])[:700]}")
    conclusion = report.get("primary_conclusion") or {}
    if conclusion.get("hypothesis"):
        confidence = conclusion.get("confidence")
        lines.append(
            f"Conclusion: {str(conclusion['hypothesis'])[:400]}"
            + (f" (confidence {float(confidence):.0%})"
               if isinstance(confidence, (int, float)) else "")
        )
    for finding in (report.get("key_findings") or [])[:6]:
        text = finding.get("text") if isinstance(finding, dict) else finding
        if text:
            lines.append(f"- {str(text)[:220]}")
    unsure = report.get("things_we_are_not_sure_about") or []
    if unsure:
        lines.append("Not established: " + "; ".join(str(u)[:160] for u in unsure[:4]))
    return "\n".join(lines) if len(lines) > 1 else ""


def _history_block(history: list | None) -> str:
    turns = []
    for turn in (history or [])[-_HISTORY_TURNS:]:
        if not isinstance(turn, dict):
            continue
        question = str(turn.get("question") or turn.get("q") or "").strip()
        answer = str(turn.get("answer") or turn.get("a") or "").strip()
        if question and answer:
            turns.append(f"User: {question[:300]}\nYou: {answer[:500]}")
    return "## Earlier in this conversation\n" + "\n".join(turns) if turns else ""


def _clip_target(evidence: CaseEvidence, ref: str) -> dict | None:
    """Plain facts about one clip, enough to fetch its frames later."""
    mem, row = evidence.clip_row(ref)
    if mem is None or row is None:
        return None
    meta = row.metadata_ or {}
    video = mem.meta
    return {
        "ref": evidence.resolve(ref).ref,
        "source_path": mem.source_path,
        "start_s": float(meta.get("start_s") or 0.0),
        "end_s": float(meta.get("end_s") or 0.0),
        "tiles": [float(t) for t in (meta.get("tiles") or [])],
        "roi": meta.get("roi"),
        "frame_w": int(video.get("frame_w") or 0),
        "frame_h": int(video.get("frame_h") or 0),
        "time_kind": mem.time_kind,
        "start_time": video.get("start_time"),
        "multi_day": bool(video.get("multi_day")),
        "span": clip_span_label(row),
        "notes": clip_body(row) if meta.get("vision_reviewed") else "",
        "reviewed": bool(meta.get("vision_reviewed")),
    }


def look_at_clip(target: dict, question: str) -> dict | None:
    """Show a clip's frames to the vision model with a question.

    Returns {"answer", "visible", "details", "unclear"} or None if the
    footage is not available or the model could not be reached.
    """
    import cv2

    from detective_ai.ingestion import video_scan as vs
    from detective_ai.ingestion import video_understanding as vu
    from detective_ai.ingestion.video_pipeline import render_sheet

    path = target.get("source_path") or ""
    if not path or not Path(path).exists() or not vu.is_available():
        return None

    frame_w, frame_h = target["frame_w"], target["frame_h"]
    if not frame_w or not frame_h:
        cap = cv2.VideoCapture(path)
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        cap.release()

    offsets = target["tiles"]
    if not offsets:
        # Never looked at before: spread frames over the stretch.
        start, end = target["start_s"], max(target["end_s"], target["start_s"] + 1.0)
        offsets = [start + (end - start) * (i + 0.5) / _LOOK_FRAMES for i in range(_LOOK_FRAMES)]

    if target["time_kind"] == "video" or not target.get("start_time"):
        timebase = vs.Timebase(utcnow(), known=False)
    else:
        timebase = vs.Timebase(
            datetime.fromisoformat(target["start_time"]), known=True,
            multi_day=target["multi_day"],
        )
    sheet = render_sheet(
        path, [(0, offset, False) for offset in offsets[:16]],
        target.get("roi"), frame_w, frame_h, timebase,
    )
    if sheet is None:
        return None
    return vu.answer_from_frames(
        question, sheet.image, sheet.tiles, target["span"],
        notes=target["notes"][:700], zoomed=sheet.zoomed,
    )


def answer_question(case_id: str, question: str, history: list | None = None) -> dict:
    """Answer a question about a case.

    Returns {"answer", "confidence", "evidence_used", "sources", "looked",
    "model"}. Raises QuestionError with a message that can be shown as is.
    """
    question = (question or "").strip()
    if not question:
        raise QuestionError("Please type a question.")
    if not llm.is_configured():
        raise QuestionError(
            "No AI model is configured: set GROQ_API_KEY in the .env file to ask questions."
        )

    # Follow-up questions ("what did he do next?") are matched against the
    # evidence together with the question before them.
    previous = ""
    for turn in reversed(history or []):
        if isinstance(turn, dict) and (turn.get("question") or turn.get("q")):
            previous = str(turn.get("question") or turn.get("q"))
            break
    search_text = f"{question} {previous}".strip() if len(question.split()) < 9 else question

    with db.session() as session:
        case = db.get_case(session, case_id)
        if not case:
            raise QuestionError(f"Case {case_id} not found.")
        evidence = CaseEvidence.load(session, case_id)
        if evidence.is_empty:
            return {
                "answer": "No evidence has been ingested for this case yet, so there "
                          "is nothing to answer from. Upload a video, logs or a "
                          "statement first.",
                "confidence": "high", "evidence_used": [], "sources": [],
                "looked": False, "model": "",
            }
        header = f"# Case: {case.title}\n" + (
            f"What the investigator wants to know: {case.description}\n"
            if case.description else ""
        )
        report = _report_block(case.report_data)
        # The evidence gets what one request has room for once the rules,
        # the report, the conversation and the question are in it, and no
        # more than `_EVIDENCE_TOKENS`: a question should cost under half a
        # model's per-minute budget, so that a second one need not wait.
        fixed = llm.prompt_tokens(_load_prompt(), "\n\n".join(
            part for part in (header.strip(), report, _history_block(history),
                              f"## Question\n{question}") if part
        ))
        room = llm.PROMPT_TOKEN_LIMIT - fixed - 60
        context = evidence.question_context(
            search_text, token_budget=max(1500, min(_EVIDENCE_TOKENS, room))
        )
        index = evidence.index()
        # Clips that could be looked at again: plain data, read while the
        # database session is open.
        targets = {}
        for _mem, row in context.hits[:8]:
            for ref, item in index.items():
                if item["evidence_id"] == row.id:
                    target = _clip_target(evidence, ref)
                    if target:
                        targets[ref] = target

    user = "\n\n".join(
        part for part in (
            header.strip(), report, context.text, _history_block(history),
            f"## Question\n{question}",
        ) if part
    )
    try:
        result = llm.chat_json_full(
            _load_prompt(), user, role="qa", max_tokens=1100, expect_output=380,
            temperature=0.1, patience=6.0, what="Answering a question",
        )
    except llm.DailyQuotaError as e:
        raise QuestionError(
            "The AI provider's free daily limit has been reached for every model. "
            "Questions can be asked again once the quota resets (usually within an hour)."
        ) from e
    data = result.data
    if not data or not str(data.get("answer") or "").strip():
        raise QuestionError(
            "The AI model did not return an answer. Wait a moment and ask again."
        )

    answer = str(data["answer"]).strip()
    confidence = str(data.get("confidence") or "medium").strip().lower()
    if confidence not in ("high", "medium", "low"):
        confidence = "medium"
    used = evidence.refs_in(data.get("evidence_used"))
    looked = False

    # ── Step 2: look at the footage, if the model asked to ────────────────
    look_ref = ""
    if settings.qa_visual_check and data.get("look_again"):
        item = evidence.resolve(str(data["look_again"]))
        look_ref = item.ref if item else ""
    target = targets.get(look_ref)
    if look_ref and target is None and look_ref in index:
        # A clip the model picked from the index rather than from the matches.
        with db.session() as session:
            target = _clip_target(CaseEvidence.load(session, case_id), look_ref)
    if target:
        look_for = str(data.get("look_for") or "").strip()
        asked = question + (f" (Look in particular for: {look_for})" if look_for else "")
        try:
            seen = look_at_clip(target, asked)
        except llm.DailyQuotaError:
            seen = None
            answer += (" (I could not look at the footage again: the vision model's "
                       "free daily limit has been reached.)")
        except Exception as e:  # a failed look must not lose the written answer
            logger.warning(f"Looking at {look_ref} failed: {e}")
            seen = None
        if seen and seen.get("answer"):
            looked = True
            if look_ref not in used:
                used.append(look_ref)
            if seen.get("visible", True):
                answer = seen["answer"]
                if seen.get("details"):
                    answer += " " + seen["details"]
                if seen.get("unclear"):
                    answer += f" (Not clear in the frames: {seen['unclear']})"
                confidence = "medium" if confidence == "low" else confidence
            else:
                answer = (
                    f"{answer} I looked at the frames from {target['span']} again: "
                    f"{seen['answer']}"
                )
                confidence = "low"

    sources = [index[ref] for ref in used if ref in index]
    return {
        "answer": answer,
        "confidence": confidence,
        "evidence_used": [_describe_source(source) for source in sources],
        "sources": sources,
        "looked": looked,
        "looked_at": look_ref if looked else "",
        "model": result.model,
    }


def _describe_source(source: dict) -> str:
    kind = {
        "video": "Recording", "video_clip": "Camera", "access_log": "Access log",
        "witness_statement": "Statement", "other": "Evidence",
    }.get(source.get("kind", ""), "Evidence")
    name = source.get("source") or ""
    when = source.get("time") or ""
    text = source.get("text") or ""
    head = " ".join(t for t in (kind, name) if t)
    return f"{head}{', ' + when if when else ''}: {text[:160]}"
