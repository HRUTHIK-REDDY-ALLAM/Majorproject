"""Tests for the MCP tools: a case as any MCP client sees it."""

from __future__ import annotations

import json

import pytest

from detective_ai import llm
from detective_ai.agents.graph import run_investigation_sync
from detective_ai.api.routes.investigate import _persist_reasoning
from detective_ai.mcp import tools
from detective_ai.storage import case_context as cc
from detective_ai.storage.case_context import CaseEvidence
from tests.unit.scripted_model import Script


def _call(tool, *args, **kwargs):
    return json.loads(tool(*args, **kwargs))


@pytest.fixture
def investigated(gate_case, database, monkeypatch):
    """The gate case with a finished investigation stored against it."""
    case_id = gate_case()
    monkeypatch.setattr(llm, "chat_json_full", Script())
    monkeypatch.setattr(llm, "is_configured", lambda: True)
    with database.session() as session:
        evidence = CaseEvidence.load(session, case_id)
        arguments = {
            "evidence_summary": evidence.digest(), "evidence_index": evidence.index(),
            "evidence_count": len(evidence.items), "sightings": evidence.sightings(),
            "people": evidence.people(), "evidence_stats": evidence.stats(),
        }
    report = run_investigation_sync(
        case_id=case_id, case_title="Gate camera",
        case_description="Was the gate forced?", **arguments,
    )
    assert "error" not in report
    _persist_reasoning(case_id, report)
    with database.session() as session:
        database.update_case(session, case_id, status="completed", phase="completed",
                             report_data=report)
    return case_id


class TestTools:
    def test_the_server_offers_every_tool(self):
        import asyncio

        names = {tool.name for tool in asyncio.run(tools.mcp_server.list_tools())}
        assert names == {
            "list_cases", "get_case_evidence", "query_evidence", "query_access_logs",
            "ask_question", "get_investigation_status", "get_report", "get_hypotheses",
            "get_trajectory", "what_if",
        }

    def test_cases_are_listed(self, gate_case):
        gate_case("case-1")
        cases = _call(tools.list_cases)
        assert [(c["id"], c["title"], c["status"]) for c in cases] == [
            ("case-1", "Gate camera", "evidence_ingested")]

    def test_a_cases_evidence_comes_with_its_references(self, gate_case):
        data = _call(tools.get_case_evidence, gate_case())
        assert data["stats"]["video_clips"] == 3
        assert data["people"][0]["label"] == "P1"
        assert "[V1-C1 14:06:00-14:07:00]" in data["evidence"]
        assert "[L1 2026-11-10 14:05:40]" in data["evidence"]
        assert _call(tools.get_case_evidence, "nope") == {"error": "Case nope not found"}

    def test_evidence_can_be_searched_within_a_case(self, gate_case):
        gate_case("case-1")
        gate_case("case-2")
        rows = _call(tools.query_evidence, case_id="case-2", limit=50)
        assert len(rows) == 4 and all(r["id"].startswith("case-2-") for r in rows)
        assert len(_call(tools.query_evidence, limit=50)) == 8
        assert len(_call(tools.query_evidence, limit=3)) == 3
        assert _call(tools.query_evidence, source="nowhere") == []

    def test_access_logs_can_be_queried(self, gate_case):
        gate_case()
        logs = _call(tools.query_access_logs, person_id="P001")
        assert [(log["person_name"], log["location"], log["action"]) for log in logs] == [
            ("A. Kumar", "Main Entrance", "entry")]
        assert _call(tools.query_access_logs, start_time="2026-11-10T15:00:00") == []

    def test_a_question_is_answered_with_its_evidence(self, gate_case, monkeypatch):
        monkeypatch.setattr(llm, "is_configured", lambda: True)
        monkeypatch.setattr(cc, "_question_embedding", lambda question: None)
        monkeypatch.setattr(
            llm, "chat_json_full",
            lambda system, user, **kw: llm.LLMResult(
                {"answer": "P1 carried a blue bucket [V1-C2].", "confidence": "high",
                 "evidence_used": ["V1-C2"]}, "qa-model", "{}"),
        )
        data = _call(tools.ask_question, gate_case(), "who carried the bucket?")
        assert data["answer"] == "P1 carried a blue bucket [V1-C2]."
        assert data["evidence"][0]["ref"] == "V1-C2"
        assert data["evidence"][0]["time"] == "14:18:00-14:19:00"
        assert data["looked_at_footage"] is None
        assert "not found" in _call(tools.ask_question, "nope", "what happened?")["error"]

    def test_before_an_investigation_there_is_no_report(self, gate_case):
        case_id = gate_case()
        assert _call(tools.get_investigation_status, case_id)["status"] == "evidence_ingested"
        assert "No report yet" in _call(tools.get_report, case_id)["error"]
        assert _call(tools.get_hypotheses, case_id) == []
        assert _call(tools.get_trajectory, case_id) == []
        assert "Run an investigation" in _call(tools.what_if, case_id, "V1-C1")["error"]
        assert "not found" in _call(tools.get_report, "nope")["error"]

    def test_the_report_in_brief(self, investigated):
        report = _call(tools.get_report, investigated)
        assert report["title"] == "Investigation Report: Gate camera"
        assert report["conclusion"]["text"] == "We believe P1 used the gate normally."
        assert report["conclusion"]["established"] is True
        assert report["conclusion"]["supported_by"] == ["V1-C1", "V1-C2", "L1"]
        assert 0.6 < report["conclusion"]["confidence"] < 0.8
        assert [f["audit"] for f in report["key_findings"]] == ["SUPPORTED", "UNSUPPORTED"]
        rejected = {a["title"]: a for a in report["alternatives"]}
        assert rejected["The delivery driver forced the gate"]["status"] == "rejected"
        assert "unreliable witness" in rejected["The delivery driver forced the gate"]["why_not"]
        assert len(report["open_objections"]) == 1
        assert report["audit"]["passed"] is False and report["audit"]["claims_unsupported"] == 1
        assert any(t["inferred"] for t in report["timeline"])

    def test_hypotheses_and_movement_are_stored_for_querying(self, investigated):
        hypotheses = {h["title"]: h for h in _call(tools.get_hypotheses, investigated)}
        assert hypotheses["Ordinary use of the gate"]["status"] == "confirmed"
        assert hypotheses["Someone unseen tampered with it"]["status"] == "pruned"
        assert "too thin" in hypotheses["Someone unseen tampered with it"]["rejection_reason"]
        segments = _call(tools.get_trajectory, investigated)
        assert [s["movement_type"] for s in segments] == ["observed", "inferred", "observed"]
        assert segments[1]["who"] == "V1/P1" and segments[1]["confidence"] == 0.5

    def test_what_if(self, investigated):
        result = _call(tools.what_if, investigated, "V1-C1")
        assert result["conclusion_changed"] is False
        assert result["changes"][0]["delta"] < 0
        assert "the conclusion stands but confidence in it moves" in result["explanation"]
        unknown = _call(tools.what_if, investigated, "V1-C3")
        assert "not evidence that any hypothesis" in unknown["error"]
        assert unknown["cited_evidence"] == ["L1", "V1-C1", "V1-C2", "W1"]
