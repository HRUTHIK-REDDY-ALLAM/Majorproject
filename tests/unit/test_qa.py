"""Tests for answering questions about a case: what the model is shown,
what comes back, and looking at the footage again when the written
descriptions cannot answer.

No network: the reasoning model and the vision model are replaced.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from detective_ai import llm, qa
from detective_ai.config import settings
from detective_ai.ingestion import video_understanding as vu
from detective_ai.qa import QuestionError, answer_question
from detective_ai.storage import case_context as cc

WRITTEN = {
    "answer": "P1 came back carrying a blue bucket and set it down [V1-C2].",
    "confidence": "high",
    "evidence_used": ["V1-C2"],
}


@pytest.fixture
def model(monkeypatch):
    """A reasoning model that replies with `model.reply` and keeps what it
    was shown in `model.calls`."""
    box = SimpleNamespace(reply=dict(WRITTEN), calls=[])

    def chat(system, user, **kwargs):
        box.calls.append(SimpleNamespace(system=system, user=user, kwargs=kwargs))
        if isinstance(box.reply, Exception):
            raise box.reply
        return llm.LLMResult(box.reply, "qa-model", "{}")

    monkeypatch.setattr(llm, "chat_json_full", chat)
    monkeypatch.setattr(llm, "is_configured", lambda: True)
    monkeypatch.setattr(cc, "_question_embedding", lambda question: None)
    return box


@pytest.fixture
def eyes(monkeypatch):
    """Stands in for looking at a clip: replies with `eyes.reply` and keeps
    what it was asked to look at in `eyes.calls`."""
    box = SimpleNamespace(reply={"answer": "The bucket is blue.", "visible": True}, calls=[])

    def look(target, question):
        box.calls.append((target, question))
        if isinstance(box.reply, Exception):
            raise box.reply
        return box.reply

    monkeypatch.setattr(qa, "look_at_clip", look)
    return box


# ── Answering from what is written down ───────────────────────────────────────


class TestAnswer:
    def test_answers_from_the_evidence_and_names_its_sources(self, gate_case, model):
        result = answer_question(gate_case(), "who carried the blue bucket?")
        assert result["answer"] == WRITTEN["answer"]
        assert result["confidence"] == "high"
        assert [s["ref"] for s in result["sources"]] == ["V1-C2"]
        assert result["sources"][0]["start_s"] == 1080.0  # enough to show the frame
        assert result["evidence_used"] == [
            "Camera GATE, 14:18:00-14:19:00: P1 comes back carrying a blue bucket and "
            "sets it down."
        ]
        assert result["looked"] is False and result["looked_at"] == ""
        assert result["model"] == "qa-model"

    def test_the_model_is_shown_the_case_and_the_evidence_that_matches(self, gate_case, model):
        answer_question(gate_case(), "who carried the blue bucket?")
        call = model.calls[0]
        assert call.kwargs["role"] == "qa"
        assert "# Case: Gate camera" in call.user
        assert "What the investigator wants to know: Was the gate forced?" in call.user
        assert "## Video V1: camera GATE" in call.user
        assert "[V1-C2 14:18:00-14:19:00] (match) P1 comes back carrying a blue bucket" in call.user
        assert "### Index of all activity in this recording" in call.user
        assert "[L1 2026-11-10 14:05:40] A. Kumar (P001): entry at Main Entrance" in call.user
        assert call.user.rstrip().endswith("## Question\nwho carried the blue bucket?")

    def test_a_finished_investigation_is_part_of_what_it_is_shown(
        self, gate_case, model, database
    ):
        case_id = gate_case()
        with database.session() as session:
            database.update_case(session, case_id, report_data={
                "summary": "P1 used the gate normally.",
                "primary_conclusion": {"hypothesis": "Ordinary use of the gate.",
                                       "confidence": 0.82},
                "key_findings": [{"text": "P1 was at the gate at 14:06."}],
                "things_we_are_not_sure_about": ["What P1 reached for."],
            })
        answer_question(case_id, "what did the investigation conclude?")
        shown = model.calls[0].user
        assert "## Investigation report (conclusions already reached for this case)" in shown
        assert "Conclusion: Ordinary use of the gate. (confidence 82%)" in shown
        assert "- P1 was at the gate at 14:06." in shown
        assert "Not established: What P1 reached for." in shown

    def test_a_failed_investigation_is_not_quoted(self, gate_case, model, database):
        case_id = gate_case()
        with database.session() as session:
            database.update_case(session, case_id, report_data={"error": "rate limit"})
        answer_question(case_id, "what happened?")
        assert "Investigation report" not in model.calls[0].user

    def test_a_follow_up_is_matched_together_with_the_question_before_it(
        self, gate_case, model
    ):
        history = [{"question": "who came to the gate at 14:18?",
                    "answer": "P1 did [V1-C2]."}]
        answer_question(gate_case(), "what did they carry?", history)
        shown = model.calls[0].user
        assert ("## Earlier in this conversation\nUser: who came to the gate at 14:18?\n"
                "You: P1 did [V1-C2].") in shown
        # "what did they carry?" names no time: the 14:18 comes from the turn before.
        assert "[V1-C2 14:18:00-14:19:00] (match)" in shown

    def test_only_the_last_few_turns_are_repeated(self, gate_case, model):
        history = [{"question": f"question {n}", "answer": f"answer {n}"} for n in range(6)]
        answer_question(gate_case(), "and then?", history)
        shown = model.calls[0].user
        assert "question 5" in shown and "question 3" in shown
        assert "question 2" not in shown

    def test_references_the_model_made_up_are_dropped(self, gate_case, model):
        model.reply = {**WRITTEN, "evidence_used": ["V1-C2", "V1-C9", "X7", "l1"]}
        result = answer_question(gate_case(), "who carried the blue bucket?")
        assert [s["ref"] for s in result["sources"]] == ["V1-C2", "L1"]
        assert result["evidence_used"][1] == (
            "Access log access control, 2026-11-10 14:05:40: A. Kumar (P001): entry at "
            "Main Entrance"
        )

    def test_an_odd_confidence_becomes_medium(self, gate_case, model):
        model.reply = {**WRITTEN, "confidence": "Very sure"}
        assert answer_question(gate_case(), "who was it?")["confidence"] == "medium"

    def test_a_case_without_evidence_is_answered_without_asking_a_model(self, database, model):
        with database.session() as session:
            database.insert_case(session, id="empty", title="Empty case")
        result = answer_question("empty", "what happened?")
        assert "No evidence has been ingested" in result["answer"]
        assert result["sources"] == [] and model.calls == []


class TestCannotAnswer:
    def test_an_empty_question(self, gate_case, model):
        with pytest.raises(QuestionError, match="type a question"):
            answer_question(gate_case(), "   ")

    def test_no_api_key(self, gate_case, model, monkeypatch):
        monkeypatch.setattr(llm, "is_configured", lambda: False)
        with pytest.raises(QuestionError, match="GROQ_API_KEY"):
            answer_question(gate_case(), "what happened?")

    def test_an_unknown_case(self, database, model):
        with pytest.raises(QuestionError, match="not found"):
            answer_question("nope", "what happened?")

    @pytest.mark.parametrize("reply", [None, {}, {"answer": "  "}, {"confidence": "high"}])
    def test_no_usable_reply(self, gate_case, model, reply):
        model.reply = reply
        with pytest.raises(QuestionError, match="did not return an answer"):
            answer_question(gate_case(), "what happened?")

    def test_every_model_out_of_budget_for_the_day(self, gate_case, model):
        model.reply = llm.DailyQuotaError("spent")
        with pytest.raises(QuestionError, match="free daily limit"):
            answer_question(gate_case(), "what happened?")


# ── Looking at the footage again ──────────────────────────────────────────────

ASKS_TO_LOOK = {
    "answer": "The description does not say what colour the bucket is.",
    "confidence": "low",
    "evidence_used": [],
    "look_again": "V1-C2",
    "look_for": "the colour of the bucket",
}


class TestLookAgain:
    def test_a_visible_detail_is_answered_by_looking_at_the_frames(
        self, gate_case, model, eyes
    ):
        model.reply = dict(ASKS_TO_LOOK)
        eyes.reply = {"answer": "The bucket is blue.", "visible": True,
                      "details": "It has a white handle.", "unclear": "the label on it"}
        result = answer_question(gate_case(), "what colour is the bucket?")

        assert result["answer"] == (
            "The bucket is blue. It has a white handle. (Not clear in the frames: the "
            "label on it)"
        )
        assert result["looked"] is True and result["looked_at"] == "V1-C2"
        assert result["confidence"] == "medium"  # seen, where the text could only guess
        assert [s["ref"] for s in result["sources"]] == ["V1-C2"]

        target, asked = eyes.calls[0]
        assert asked == ("what colour is the bucket? (Look in particular for: the colour "
                         "of the bucket)")
        assert (target["ref"], target["start_s"], target["end_s"]) == ("V1-C2", 1080.0, 1140.0)
        assert target["span"] == "14:18:00-14:19:00"
        assert target["notes"].startswith("P1 comes back carrying a blue bucket")
        assert target["time_kind"] == "clock"
        assert (target["frame_w"], target["frame_h"]) == (320, 240)

    def test_when_the_frames_do_not_show_it_the_written_answer_stands(
        self, gate_case, model, eyes
    ):
        model.reply = dict(ASKS_TO_LOOK)
        eyes.reply = {"answer": "The bucket is hidden behind the wall.", "visible": False}
        result = answer_question(gate_case(), "what colour is the bucket?")
        assert result["answer"] == (
            "The description does not say what colour the bucket is. I looked at the "
            "frames from 14:18:00-14:19:00 again: The bucket is hidden behind the wall."
        )
        assert result["confidence"] == "low" and result["looked"] is True

    def test_a_clip_never_described_is_looked_at_with_frames_spread_over_it(
        self, gate_case, model, eyes
    ):
        model.reply = {**ASKS_TO_LOOK, "look_again": "V1-C3"}
        answer_question(gate_case(), "what happened at 14:30?")
        target, _ = eyes.calls[0]
        assert target["ref"] == "V1-C3" and target["reviewed"] is False
        assert target["tiles"] == [] and target["notes"] == ""

    def test_a_clip_picked_from_the_index_can_be_looked_at_too(
        self, gate_case, model, eyes, monkeypatch
    ):
        # The question matches the bucket clip; the model asks for another.
        model.reply = {**ASKS_TO_LOOK, "look_again": "[v1-c1]"}
        find = cc.CaseEvidence.question_context

        def only_the_bucket_clip(self, question, *args, **kwargs):
            context = find(self, question, *args, **kwargs)
            context.hits = [hit for hit in context.hits if hit[1].id.endswith("clip1")]
            return context

        monkeypatch.setattr(cc.CaseEvidence, "question_context", only_the_bucket_clip)
        result = answer_question(gate_case(), "what colour is the bucket?")
        assert eyes.calls[0][0]["ref"] == "V1-C1"
        assert eyes.calls[0][0]["tiles"] == [361.0, 380.0, 400.0]
        assert result["looked_at"] == "V1-C1"

    def test_no_look_is_taken_unless_the_model_asks(self, gate_case, model, eyes):
        answer_question(gate_case(), "who carried the blue bucket?")
        assert eyes.calls == []

    def test_a_reference_that_is_not_a_clip_is_not_looked_at(self, gate_case, model, eyes):
        model.reply = {**ASKS_TO_LOOK, "look_again": "L1"}
        result = answer_question(gate_case(), "who badged in?")
        assert eyes.calls == [] and result["looked"] is False
        model.reply = {**ASKS_TO_LOOK, "look_again": "V1-C99"}
        assert answer_question("case-1", "who badged in?")["looked"] is False

    def test_looking_can_be_switched_off(self, gate_case, model, eyes, monkeypatch):
        monkeypatch.setattr(qa, "settings", replace(settings, qa_visual_check=False))
        model.reply = dict(ASKS_TO_LOOK)
        result = answer_question(gate_case(), "what colour is the bucket?")
        assert eyes.calls == [] and result["looked"] is False
        assert result["answer"] == ASKS_TO_LOOK["answer"]

    def test_a_look_that_fails_keeps_the_written_answer(self, gate_case, model, eyes):
        model.reply = dict(ASKS_TO_LOOK)
        eyes.reply = RuntimeError("the file is gone")
        result = answer_question(gate_case(), "what colour is the bucket?")
        assert result["answer"] == ASKS_TO_LOOK["answer"]
        assert result["looked"] is False and result["looked_at"] == ""

    def test_footage_that_is_not_there_keeps_the_written_answer(self, gate_case, model, eyes):
        model.reply = dict(ASKS_TO_LOOK)
        eyes.reply = None  # nothing to look at
        result = answer_question(gate_case(), "what colour is the bucket?")
        assert result["answer"] == ASKS_TO_LOOK["answer"] and result["looked"] is False

    def test_the_vision_budget_running_out_is_said_in_the_answer(
        self, gate_case, model, eyes
    ):
        model.reply = dict(ASKS_TO_LOOK)
        eyes.reply = llm.DailyQuotaError("spent")
        result = answer_question(gate_case(), "what colour is the bucket?")
        assert result["answer"].startswith(ASKS_TO_LOOK["answer"])
        assert "free daily limit has been reached" in result["answer"]
        assert result["looked"] is False


# ── The look itself ───────────────────────────────────────────────────────────


def _target(path, **changes):
    target = {
        "ref": "V1-C1", "source_path": str(path), "start_s": 10.0, "end_s": 16.0,
        "tiles": [10.5, 12.0, 14.0], "roi": None, "frame_w": 320, "frame_h": 240,
        "time_kind": "clock", "start_time": "2026-11-10T14:00:00", "multi_day": False,
        "span": "14:00:10-14:00:16", "notes": "A red block crosses the picture.",
        "reviewed": True,
    }
    target.update(changes)
    return target


@pytest.fixture
def vision(monkeypatch):
    """Stands in for the vision model: keeps the sheet and what was asked."""
    box = SimpleNamespace(calls=[])

    def answer_from_frames(question, sheet, tile_count, span_label, notes="", zoomed=False):
        box.calls.append(SimpleNamespace(
            question=question, sheet=sheet, tiles=tile_count, span=span_label,
            notes=notes, zoomed=zoomed,
        ))
        return {"answer": "A red block.", "visible": True, "details": "", "unclear": ""}

    monkeypatch.setattr(vu, "is_available", lambda: True)
    monkeypatch.setattr(vu, "answer_from_frames", answer_from_frames)
    return box


class TestLookAtClip:
    def test_shows_the_frames_the_clip_was_described_from(self, crossing_video, vision):
        seen = qa.look_at_clip(_target(crossing_video), "what colour is the block?")
        assert seen["answer"] == "A red block."
        call = vision.calls[0]
        assert call.tiles == 3 and call.span == "14:00:10-14:00:16"
        assert call.notes == "A red block crosses the picture."
        assert call.question == "what colour is the block?"
        # One contact sheet at the size the model looks at, with the red block on it.
        assert call.sheet.shape[:2] in ((vu.SHEET_SHORT, vu.SHEET_LONG),
                                        (vu.SHEET_LONG, vu.SHEET_SHORT))
        blue, green, red = (call.sheet[..., c].astype(int) for c in range(3))
        assert int(np.count_nonzero((red > 150) & (blue < 90) & (green < 90))) > 500

    def test_a_clip_never_described_gets_frames_spread_over_its_length(
        self, crossing_video, vision
    ):
        qa.look_at_clip(_target(crossing_video, tiles=[], notes="", reviewed=False), "what?")
        call = vision.calls[0]
        assert call.tiles == 12 and call.notes == ""

    def test_the_frame_size_is_read_from_the_file_when_it_was_not_stored(
        self, crossing_video, vision
    ):
        assert qa.look_at_clip(_target(crossing_video, frame_w=0, frame_h=0), "what?")
        assert vision.calls[0].tiles == 3

    def test_a_region_of_interest_is_zoomed_with_a_full_view_first(
        self, crossing_video, vision
    ):
        # The middle fifth of the picture, in fractions of the frame.
        qa.look_at_clip(_target(crossing_video, roi=[0.4, 0.4, 0.6, 0.6]), "what?")
        call = vision.calls[0]
        assert call.zoomed is True
        assert call.tiles == 4  # the three frames, and the whole view to place them

    def test_positions_are_used_when_the_start_time_is_unknown(self, crossing_video, vision):
        seen = qa.look_at_clip(
            _target(crossing_video, time_kind="video", start_time=None,
                    span="00:00:10-00:00:16"), "what?")
        assert seen and vision.calls[0].span == "00:00:10-00:00:16"

    def test_nothing_to_look_at(self, crossing_video, vision, monkeypatch, tmp_path):
        assert qa.look_at_clip(_target(""), "what?") is None
        assert qa.look_at_clip(_target(tmp_path / "gone.mp4"), "what?") is None
        monkeypatch.setattr(vu, "is_available", lambda: False)
        assert qa.look_at_clip(_target(crossing_video), "what?") is None
        assert vision.calls == []
