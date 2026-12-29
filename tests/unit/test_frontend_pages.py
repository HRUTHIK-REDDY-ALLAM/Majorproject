"""The pages of the app, rendered by the app's own code.

`frontend/static/app.js` is loaded into Node with a stand-in for the
browser's document (see tests/frontend/render_page.js), and its
renderReport() is run on reports of every kind the app can hold: the
multi-agent investigation's, the offline pipeline's, one stored by an
earlier version, and a nearly empty one. Needs Node.js; skipped without it.
"""

from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from benchmarks.generator import generate_scenario
from benchmarks.runner import run_offline
from detective_ai import llm
from detective_ai.agents.graph import run_investigation_sync
from tests.unit.scripted_model import Script
from tests.unit.test_agents import INDEX, SIGHTINGS
from tests.unit.test_case_context import _case, _old_case

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")

# A report as the version before the multi-agent rewrite stored it.
EARLIER_REPORT = {
    "title": "Investigation Report: Shoplifting review",
    "summary": "The person picked up a phone box, looked at it and put it back.",
    "what_happened": "A person browsed the display table.\n\nThey picked up a box and put it back.",
    "key_findings": ["One person handled a phone box.", "Nothing was concealed."],
    "timeline": [{"timestamp": "15:23:26", "description": "The person picks up a box."}],
    "primary_conclusion": {"hypothesis": "Normal shopping behaviour."},
    "confidence_level": "medium",
    "other_possibilities_considered": ["The person intended to take the box."],
    "things_we_are_not_sure_about": ["What happened after the video ends."],
    "metadata": {"evidence_items_analyzed": 16},
}


def _text(page: str) -> str:
    """The words on the page: tags removed, entities decoded."""
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", page)).split())


@pytest.fixture(scope="module")
def pages(tmp_path_factory):
    """Each kind of report, rendered: {name: the page's text}."""
    folder = tmp_path_factory.mktemp("reports")
    patch = pytest.MonkeyPatch()
    try:
        # An investigation in which the Critic topples the first explanation,
        # so that objections end up filed under an alternative.
        three_critical = [
            {"severity": "CRITICAL", "target_claim": f"claim {n}", "objection": f"problem {n}",
             "evidence": ["V1-C1"], "would_resolve": "a closer view"} for n in range(3)]
        conceded = {
            "responses": [{"objection": n, "outcome": "conceded", "response": "It stands."}
                          for n in (1, 2, 3)],
            "leading": "H2", "rejected": [], "added_evidence": [
                {"id": "H2", "side": "supporting", "evidence": "V1-C1", "strength": "strong",
                 "why": "fits the driver too"},
                {"id": "H2", "side": "supporting", "evidence": "L1", "strength": "strong",
                 "why": "badge entry"}],
        }

        def critic(user):
            first = '"id": "H1"' in user.split("## The other hypotheses")[0]
            return {"overall": "weak", "objections": three_critical if first else []}

        reports = {}
        for name, script in (("investigation", Script()),
                             ("leader_changed", Script(critic=critic, rebuttal=conceded))):
            patch.setattr(llm, "chat_json_full", script)
            patch.setattr(llm, "is_configured", lambda: True)
            reports[name] = run_investigation_sync(
                case_id="case-1", case_title="Gate camera",
                case_description="Was the gate forced?", evidence_summary="(digest)",
                evidence_index=INDEX, evidence_count=len(INDEX), sightings=SIGHTINGS,
                people=[{"video": "V1", "label": "P1", "appearance": "white top",
                         "first_seen": "14:06:00", "last_seen": "14:18:30", "camera": "GATE"}],
                evidence_stats={"videos": 1, "footage_seconds": 2100, "video_clips": 3,
                                "clips_described": 2},
            )
            assert "error" not in reports[name]
    finally:
        patch.undo()
    reports["offline_pipeline"] = run_offline(generate_scenario(0, seed=1))
    reports["earlier_version"] = EARLIER_REPORT
    reports["almost_empty"] = {"summary": "Nothing could be established."}

    # The page's other views: the evidence of a case, and an answer.
    for name, evidence in (("evidence", _case()), ("evidence_earlier_version", _old_case())):
        overview = evidence.overview()
        if name == "evidence":
            overview["videos"][0]["clock_note"] = (
                "The start time was read from the camera's on-screen clock and 6 of the 6 "
                "frames it was read on agree.")
        overview["processing"] = [] if name != "evidence" else [
            {"job_id": "j1", "filename": "store.mp4", "progress": 0.42,
             "message": "Describing clip 3 of 7"}]
        reports[name] = {"__call": "renderEvidence", "__args": [overview, "case-1"]}
    reports["evidence_empty"] = {"__call": "renderEvidence", "__args": [
        {"videos": [], "access_logs": [], "statements": [], "processing": []}, "case-1"]}
    reports["answer"] = {"__call": "answerBubble", "__args": [{
        "answer": "The bucket is blue. It has a white handle.", "confidence": "medium",
        "looked": True, "sources": [_case().index()["V1-C2"], _case().index()["L1"]],
    }]}
    reports["answer_failed"] = {"__call": "answerBubble", "__args": [
        {"error": "The AI provider's free daily limit has been reached for every model."}]}

    paths = []
    for name, report in reports.items():
        paths.append(folder / f"{name}.json")
        paths[-1].write_text(json.dumps(report, default=str), encoding="utf-8")
    run = subprocess.run(
        ["node", str(ROOT / "tests" / "frontend" / "render_page.js"),
         str(ROOT / "frontend" / "static" / "app.js"), str(folder), *map(str, paths)],
        capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    assert run.returncode == 0, f"the report page failed to render:\n{run.stdout}\n{run.stderr}"
    return {name: _text((folder / f"{name}.html").read_text(encoding="utf-8"))
            for name in reports}


class TestReportPage:
    def test_the_conclusion_comes_first_with_its_confidence_and_where_it_comes_from(self, pages):
        page = pages["investigation"]
        assert page.index("Bottom line") < page.index("What we conclude") < page.index("Key findings")
        assert "We believe P1 used the gate normally." in page
        assert "72%" in page and "Confidence: medium" in page and "Established" in page
        assert "3 piece(s) of evidence support it" in page
        assert "It is not an estimate made by a language model." in page
        assert "Question investigated Was the gate forced?" in page

    def test_every_finding_shows_its_evidence_and_what_the_audit_found(self, pages):
        page = pages["investigation"]
        assert "P1 was at the gate at 14:06." in page and "V1-C1" in page
        # The finding that cites nothing is shown, flagged, with the reason.
        assert "P1 is A. Kumar." in page
        assert "No evidence is cited for this claim." in page
        assert "Audit flagged claims" in page

    def test_what_was_seen_and_what_was_inferred_are_told_apart(self, pages):
        page = pages["investigation"]
        assert "Observed" in page and "Inferred" in page
        assert "Not in view of GATE for 11m20s" in page
        assert "Movement: seen and inferred" in page

    def test_rejected_explanations_are_shown_with_the_reason(self, pages):
        page = pages["investigation"]
        assert "Explanations considered" in page and "Adopted" in page
        assert "The delivery driver forced the gate" in page
        assert "Rejected because: Only an unreliable witness (W1) says so" in page
        assert "Someone unseen tampered with it" in page and "too thin" in page

    def test_objections_are_shown_answered_or_open(self, pages):
        page = pages["investigation"]
        assert "The Critic's objections" in page
        assert "Still open (1)" in page and "Answered (1)" in page
        assert "Conceded: it stands." in page
        assert "P1 then sits and leaves; nothing is taken or forced." in page

    def test_each_piece_of_evidence_offers_a_what_if(self, pages):
        page = pages["investigation"]
        assert "What the conclusion rests on" in page
        # A button for each of V1-C1, V1-C2 and L1, and the line that explains them.
        assert page.count("What if this were false?") == 4
        assert "removes that piece of evidence and recomputes every confidence" in page

    def test_objections_that_toppled_an_earlier_explanation_are_filed_with_it(self, pages):
        page = pages["leader_changed"]
        assert "The delivery driver forced the gate" in page  # now the conclusion
        assert "It was the leading explanation until the Critic reviewed it" in page
        assert "The Critic's objections to this explanation (3)" in page
        assert "The Critic raised no objection to this conclusion." in page

    def test_the_offline_pipelines_report_is_shown_too(self, pages):
        page = pages["offline_pipeline"]
        assert "What we conclude" in page and "Timeline" in page
        assert "Explanations considered" in page

    def test_a_report_stored_by_an_earlier_version_still_reads(self, pages):
        page = pages["earlier_version"]
        assert "Normal shopping behaviour." in page
        assert "One person handled a phone box." in page
        assert "The person picks up a box." in page and "15:23:26" in page
        assert "The person intended to take the box." in page
        assert "What happened after the video ends." in page

    def test_a_report_with_almost_nothing_in_it_does_not_break_the_page(self, pages):
        page = pages["almost_empty"]
        assert "Nothing could be established." in page
        assert "No conclusion reached." in page


class TestEvidencePage:
    def test_a_recording_is_shown_with_its_clips_in_time_order(self, pages):
        page = pages["evidence"]
        assert "V1 · Camera GATE (gate.mp4)" in page
        assert "Length 35m 00s" in page and "3 activity clip(s)" in page
        assert "2 described by the vision model" in page
        assert "Starts 2026-11-10 14:00:00 (on-screen clock)" in page
        assert "One person comes to the gate twice." in page
        first, second, third = (page.index(ref) for ref in ("V1-C1", "V1-C2", "V1-C3"))
        assert first < second < third
        assert "14:06:00 – 14:07:00" in page
        assert "P1 (white top) walks to the gate and reaches up at the wall." in page

    def test_where_the_times_come_from_is_said(self, pages):
        assert "6 of the 6 frames it was read on agree." in pages["evidence"]

    def test_a_clip_nobody_has_looked_at_says_so(self, pages):
        page = pages["evidence"]
        assert "not looked at yet" in page
        assert "(detector only) movement for about 12s, up to 1 person(s) detected" in page

    def test_people_logs_and_statements_are_listed(self, pages):
        page = pages["evidence"]
        assert "People seen (labels from appearance, not identities)" in page
        assert "P1 white top, dark trousers" in page
        assert "Access-control log (1 entries)" in page
        assert "A. Kumar (P001): entry at Main Entrance" in page
        assert "Witness statements (1)" in page and "(reliability 40%)" in page

    def test_a_video_still_being_processed_is_announced(self, pages):
        assert "Still processing store.mp4: Describing clip 3 of 7 (42%)" in pages["evidence"]

    def test_a_case_stored_by_an_earlier_version_shows_its_time_windows(self, pages):
        page = pages["evidence_earlier_version"]
        assert "V1-S1" in page and "V1-S2" in page
        assert "SUBJECTS: One person is clearly visible in the foreground." in page
        assert "Camera cam_c57d86f8 footage analysis" in page

    def test_a_case_with_nothing_in_it_says_what_to_do(self, pages):
        page = pages["evidence_empty"]
        assert "No evidence in this case yet" in page
        assert "Upload a video, access logs or a statement" in page


class TestAnswers:
    def test_an_answer_shows_its_confidence_its_sources_and_that_it_looked(self, pages):
        page = pages["answer"]
        assert "The bucket is blue. It has a white handle." in page
        assert "medium confidence" in page
        assert "looked at the footage again" in page
        assert "Based on" in page and "14:18:00-14:19:00" in page and "GATE" in page
        assert "2026-11-10 14:05:40" in page and "access control" in page

    def test_a_failure_is_shown_as_the_message_it_came_with(self, pages):
        page = pages["answer_failed"]
        assert "free daily limit has been reached" in page
        assert "confidence" not in page
