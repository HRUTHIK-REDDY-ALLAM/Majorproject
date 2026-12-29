"""The HTTP API, end to end over a temporary SQLite database.

Everything the frontend does goes through these routes: upload a video,
look at the evidence, ask a question, run an investigation, read the
report, ask "what if this evidence were false?". The AI models are
replaced by stand-ins; the video pipeline itself runs for real, on a
generated video.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from detective_ai import llm
from detective_ai.ingestion import video_jobs
from detective_ai.ingestion import video_understanding as vu
from tests.unit.scripted_model import Script


@pytest.fixture()
def client(database, monkeypatch, tmp_path):
    # Keep the tests offline, and run them as a slim install does: without
    # the optional embedding model. Evidence is stored without embeddings
    # and matched by words, times and people.
    from detective_ai.ingestion import embeddings

    def not_installed(texts):
        raise ImportError("No module named 'sentence_transformers'")

    monkeypatch.setattr(embeddings, "embed_texts", not_installed)
    monkeypatch.setattr(embeddings, "_retry_at", 0.0)
    # Footage is kept in a folder of the test's own.
    monkeypatch.setenv("VIDEO_DIR", str(tmp_path / "videos"))

    from detective_ai.api.app import app

    with TestClient(app, raise_server_exceptions=True) as c:
        yield c


@pytest.fixture
def scripted(monkeypatch):
    """Replace the reasoning models with the scripted investigation."""

    def install(**overrides):
        script = Script(**overrides)
        monkeypatch.setattr(llm, "chat_json_full", script)
        monkeypatch.setattr(llm, "is_configured", lambda: True)
        return script

    return install


def _data(response):
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "success", body["message"]
    return body["data"]


def _error(response) -> str:
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "error", body
    return body["message"]


# ── The basics ────────────────────────────────────────────────────────────────


class TestBasics:
    def test_health(self, client):
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json() == {"status": "healthy", "version": "0.2.0"}

    def test_openapi_docs_exposed(self, client):
        assert client.get("/api/docs").status_code == 200

    def test_the_frontend_is_served_and_never_from_a_stale_cache(self, client):
        r = client.get("/")
        assert r.status_code == 200 and "Detective AI" in r.text
        assert r.headers["cache-control"] == "no-cache"
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/static/style.css").status_code == 200

    def test_list_cases_empty(self, client):
        r = client.get("/api/v1/cases")
        assert r.status_code == 200
        assert r.json()["cases"] == []

    def test_system_status_says_which_model_does_what(self, client):
        status = client.get("/api/v1/system/status").json()
        assert set(status["models"]) == {
            "vision", "video_summaries", "investigator_and_reporter", "critic", "auditor",
            "questions", "fallback",
        }
        assert status["limits"]["image_charge_tokens"] == 2050
        assert status["database"] == "sqlite"
        assert isinstance(status["usage"], dict)
        assert isinstance(status["ai_configured"], bool)

    def test_report_for_unknown_case(self, client):
        r = client.get("/api/v1/report/nonexistent")
        assert r.status_code == 200
        assert r.json()["status"] == "error"


# ── Logs and statements ───────────────────────────────────────────────────────


class TestRecords:
    LOGS = [{
        "person_id": "EMP001", "person_name": "John Smith", "location": "Main Entrance",
        "timestamp": datetime(2025, 1, 15, 8, 5).isoformat(), "action": "entry",
    }]

    def test_ingest_access_logs(self, client):
        data = _data(client.post("/api/v1/ingest/logs", json={
            "content": json.dumps(self.LOGS), "format": "json", "source": "badge_system",
        }))
        assert data["entry_count"] == 1
        # A case is opened for evidence that arrives without one.
        cases = client.get("/api/v1/cases").json()["cases"]
        assert [c["id"] for c in cases] == [data["case_id"]]

    def test_logs_and_a_statement_filed_under_one_case(self, client):
        client.post("/api/v1/ingest/logs", json={
            "content": json.dumps(self.LOGS), "format": "json", "source": "badge_system",
            "case_id": "shared",
        })
        data = _data(client.post("/api/v1/ingest/statements", json={
            "text": "I saw John arrive just after eight.", "source": "Receptionist",
            "timestamp": datetime(2025, 1, 15, 12, 0).isoformat(),
            "event_time": datetime(2025, 1, 15, 8, 5).isoformat(),
            "reliability_score": 0.8, "case_id": "shared",
        }))
        assert data["case_id"] == "shared"
        assert len(client.get("/api/v1/cases").json()["cases"]) == 1

        evidence = _data(client.get("/api/v1/cases/shared/evidence"))
        assert evidence["stats"]["access_log_entries"] == 1
        assert evidence["stats"]["witness_statements"] == 1
        assert evidence["access_logs"][0]["ref"] == "L1"
        assert "John Smith (EMP001): entry at Main Entrance" in evidence["access_logs"][0]["text"]
        assert evidence["statements"][0]["ref"] == "W1"
        assert evidence["statements"][0]["reliability"] == 0.8


# ── A video, from upload to deletion ──────────────────────────────────────────


class TestVideo:
    def _upload(self, client, video, **form):
        with open(video, "rb") as handle:
            return client.post(
                "/api/v1/ingest/video",
                files={"file": ("crossing.avi", handle, "video/x-msvideo")},
                data=form,
            )

    def test_a_start_time_that_is_not_a_time_is_refused(self, client, crossing_video):
        message = _error(self._upload(client, crossing_video, start_time="yesterday"))
        assert "ISO format" in message
        assert client.get("/api/v1/cases").json()["cases"] == []

    def test_an_unknown_level_of_detail_is_refused(self, client, crossing_video):
        assert "quick, standard, thorough" in _error(
            self._upload(client, crossing_video, detail="extreme"))

    def test_an_unknown_job(self, client):
        assert "Job not found" in _error(client.get("/api/v1/ingest/video/jobs/nope"))

    def test_upload_process_look_and_delete(self, client, crossing_video, monkeypatch, tmp_path):
        # No vision model: the scan alone has to produce usable evidence.
        monkeypatch.setattr(vu, "is_available", lambda: False)
        uploaded = _data(self._upload(
            client, crossing_video, camera_id="GATE", case_id="yard",
            start_time="2026-11-10T14:00:00",
        ))
        assert uploaded["case_id"] == "yard" and uploaded["camera_id"] == "GATE"

        # The job ran in the background and is finished by now.
        job = _data(client.get(f"/api/v1/ingest/video/jobs/{uploaded['job_id']}"))
        assert job["status"] == "completed" and job["progress"] == 1.0
        result = job["result"]
        # Two brief crossings a few seconds apart: one clip can show both.
        assert result["clips"] >= 1 and result["events"] == 2
        assert result["clips_described_by_vision"] == 0
        assert result["time_kind"] == "clock"

        # The case was opened for it and says what was ingested.
        case = client.get("/api/v1/cases").json()["cases"][0]
        assert case["id"] == "yard" and case["status"] == "evidence_ingested"
        assert case["phase"] == "ingestion"
        assert case["description"].startswith("Video 'crossing.avi' ingested:")

        # The evidence: one recording, its clips in time order.
        evidence = _data(client.get("/api/v1/cases/yard/evidence"))
        assert evidence["processing"] == []
        video = evidence["videos"][0]
        assert (video["ref"], video["camera"], video["name"]) == ("V1", "GATE", "crossing.avi")
        assert video["start_time"] == "2026-11-10T14:00:00"
        assert video["duration_s"] == pytest.approx(40.0, abs=0.5)
        assert video["has_footage"] is True
        first = video["clips"][0]
        assert first["ref"] == "V1-C1" and first["described"] is False
        assert first["t_start"].startswith("14:00:")
        assert 8 <= first["start_s"] <= 11  # the first crossing starts at 10 s

        # The upload was kept, under the video's id, and nothing else was left.
        kept = list((tmp_path / "videos").iterdir())
        assert [p.stem for p in kept] == [video["video_id"]]

        # A frame of it can be fetched, at the width asked for.
        r = client.get(f"/api/v1/video/{video['video_id']}/frame", params={"t": 12, "w": 160})
        assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
        frame = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
        assert frame.shape[1] == 160
        blue, green, red = (frame[..., c].astype(int) for c in range(3))
        assert np.count_nonzero((red > 150) & (blue < 90) & (green < 90)) > 100  # the red block
        assert client.get(
            f"/api/v1/video/{video['video_id']}/frame", params={"t": 500}
        ).status_code == 404  # past the end

        # Deleting the case removes the footage with it.
        assert client.delete("/api/v1/cases/yard").json()["status"] == "success"
        assert list((tmp_path / "videos").iterdir()) == []
        assert client.get(
            f"/api/v1/video/{video['video_id']}/frame", params={"t": 12}
        ).status_code == 404
        assert "not found" in _error(client.get("/api/v1/cases/yard/evidence"))

    def test_a_video_that_cannot_be_read_fails_the_job_not_the_server(
        self, client, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(vu, "is_available", lambda: False)
        broken = tmp_path / "broken.mp4"
        broken.write_bytes(b"this is not a video")
        with open(broken, "rb") as handle:
            uploaded = _data(client.post(
                "/api/v1/ingest/video", files={"file": ("broken.mp4", handle, "video/mp4")},
                data={"case_id": "bad"},
            ))
        job = _data(client.get(f"/api/v1/ingest/video/jobs/{uploaded['job_id']}"))
        assert job["status"] == "failed" and job["error"]
        assert job["message"].startswith("Processing failed:")
        # Nothing is left behind, and the case can be used again.
        assert list((tmp_path / "videos").iterdir()) == []
        assert client.get("/api/v1/cases").json()["cases"][0]["phase"] == "ingestion"

    def test_frames_of_an_unknown_video(self, client):
        assert client.get("/api/v1/video/nope/frame").status_code == 404
        assert client.get("/api/v1/video/nope/frame", params={"w": 10}).status_code == 422

    def test_footage_outside_the_apps_folder_is_never_deleted(
        self, client, gate_case, crossing_video
    ):
        # A recording processed from where it lives (the command-line tool)
        # belongs to the user.
        gate_case(source_path=str(crossing_video))
        r = client.get("/api/v1/video/case-1-vid/frame", params={"t": 12, "w": 200})
        assert r.status_code == 200
        assert client.delete("/api/v1/cases/case-1").json()["status"] == "success"
        assert crossing_video.exists()


# ── Looking at a case ─────────────────────────────────────────────────────────


class TestEvidence:
    def test_everything_filed_under_the_case(self, client, gate_case):
        evidence = _data(client.get(f"/api/v1/cases/{gate_case()}/evidence"))
        assert evidence["case"]["title"] == "Gate camera"
        assert evidence["case"]["description"] == "Was the gate forced?"
        assert evidence["stats"] == {
            "videos": 1, "video_clips": 3, "clips_described": 2,
            "access_log_entries": 1, "witness_statements": 1, "footage_seconds": 2100.0,
        }
        video = evidence["videos"][0]
        assert video["summary"] == "One person comes to the gate twice."
        assert video["people"][0]["id"] == "P1"
        assert [c["ref"] for c in video["clips"]] == ["V1-C1", "V1-C2", "V1-C3"]
        assert video["clips"][1]["headline"].startswith("P1 comes back carrying a blue bucket")
        assert video["has_footage"] is False

    def test_a_video_still_being_processed_is_listed(self, client, gate_case):
        case_id = gate_case()
        job = video_jobs.create_job(case_id, "STORE", "store.mp4")
        processing = _data(client.get(f"/api/v1/cases/{case_id}/evidence"))["processing"]
        assert processing == [{
            "job_id": job.id, "filename": "store.mp4", "progress": 0.0,
            "message": "Waiting for the previous video to finish",
        }]

    def test_an_unknown_case(self, client):
        assert "not found" in _error(client.get("/api/v1/cases/nope/evidence"))

    def test_one_cases_evidence_never_appears_in_another(self, client, gate_case):
        gate_case("case-1")
        gate_case("case-2")
        assert client.delete("/api/v1/cases/case-1").json()["status"] == "success"
        assert [c["id"] for c in client.get("/api/v1/cases").json()["cases"]] == ["case-2"]
        assert _data(client.get("/api/v1/cases/case-2/evidence"))["stats"]["video_clips"] == 3

    def test_deleting_an_unknown_case(self, client):
        assert client.delete("/api/v1/cases/nope").json()["status"] == "error"

    def test_clearing_everything(self, client, gate_case):
        gate_case("case-1")
        gate_case("case-2")
        assert client.delete("/api/v1/clear").json()["status"] == "success"
        assert client.get("/api/v1/cases").json()["cases"] == []


# ── Asking ────────────────────────────────────────────────────────────────────


class TestAsk:
    @pytest.fixture
    def answers(self, monkeypatch):
        seen = []

        def chat(system, user, **kwargs):
            seen.append(user)
            return llm.LLMResult(
                {"answer": "P1 carried a blue bucket [V1-C2].", "confidence": "high",
                 "evidence_used": ["V1-C2"]}, "qa-model", "{}")

        monkeypatch.setattr(llm, "chat_json_full", chat)
        monkeypatch.setattr(llm, "is_configured", lambda: True)
        return seen

    def test_a_question_is_answered_with_its_sources(self, client, gate_case, answers):
        data = _data(client.post(f"/api/v1/qa/{gate_case()}", json={
            "question": "who carried the bucket?",
            "history": [{"question": "what happened at 14:18?", "answer": "P1 came back."}],
        }))
        assert data["answer"] == "P1 carried a blue bucket [V1-C2]."
        assert data["case_id"] == "case-1" and data["confidence"] == "high"
        assert data["sources"][0]["ref"] == "V1-C2"
        assert data["sources"][0]["video_id"] == "case-1-vid"
        assert data["looked"] is False
        assert "User: what happened at 14:18?" in answers[0]

    def test_an_investigation_does_not_have_to_have_been_run(self, client, gate_case, answers):
        case_id = gate_case()
        assert client.get(f"/api/v1/report/{case_id}").json()["status"] == "pending"
        assert _data(client.post(f"/api/v1/qa/{case_id}", json={"question": "what happened?"}))

    def test_what_cannot_be_answered_is_explained(self, client, gate_case, answers, monkeypatch):
        case_id = gate_case()
        assert "type a question" in _error(
            client.post(f"/api/v1/qa/{case_id}", json={"question": " "}))
        assert "not found" in _error(
            client.post("/api/v1/qa/nope", json={"question": "what happened?"}))
        monkeypatch.setattr(llm, "is_configured", lambda: False)
        assert "GROQ_API_KEY" in _error(
            client.post(f"/api/v1/qa/{case_id}", json={"question": "what happened?"}))

    def test_a_question_is_required(self, client, gate_case):
        assert client.post(f"/api/v1/qa/{gate_case()}", json={}).status_code == 422


# ── Investigating ─────────────────────────────────────────────────────────────


def _investigate(client, case_id="case-1", **body):
    return client.post("/api/v1/investigate/", json={"case_id": case_id, **body})


def _status(client, case_id="case-1"):
    return _data(client.get(f"/api/v1/investigate/{case_id}"))


def _report(client, case_id="case-1"):
    return _data(client.get(f"/api/v1/report/{case_id}"))["report"]


class TestInvestigate:
    def test_a_case_without_evidence_cannot_be_investigated(self, client, scripted):
        scripted()
        assert "no evidence yet" in _error(_investigate(client, "nope"))
        assert client.get("/api/v1/cases").json()["cases"] == []  # and no case appears

    def test_not_while_a_video_is_still_being_processed(self, client, gate_case, scripted):
        scripted()
        video_jobs.create_job(gate_case(), "STORE", "store.mp4")
        assert "still being processed" in _error(_investigate(client))

    def test_not_twice_at_once(self, client, gate_case, scripted, database):
        scripted()
        with database.session() as session:
            database.update_case(session, gate_case(), status="running")
        assert "already running" in _error(_investigate(client))

    def test_from_evidence_to_report(self, client, gate_case, scripted, database):
        script = scripted()
        started = _data(_investigate(client, gate_case(), max_rounds=2))
        assert started["status"] == "running"
        assert started["evidence"]["video_clips"] == 3

        # The investigation ran in the background and is finished by now.
        status = _status(client)
        assert status["status"] == "completed" and status["phase"] == "completed"
        assert status["error"] is None and status["max_rounds"] == 2
        assert status["current_round"] == 1
        assert script.calls == ["investigator", "critic", "rebuttal", "reporter", "verifier"]

        report = _report(client)
        assert report["title"] == "Investigation Report: Gate camera"
        assert report["question"] == "Was the gate forced?"
        assert report["primary_conclusion"]["id"] == "H1"
        assert report["confidence_assessment"]["is_confirmed"] is True
        assert report["evidence_overview"]["videos"] == 1
        assert report["people"][0]["label"] == "P1"
        # Citations resolve to the stored evidence, with what is needed to
        # show the frame.
        cited = report["evidence_index"]["V1-C1"]
        assert cited["video_id"] == "case-1-vid" and cited["start_s"] == 360.0
        assert cited["text"].startswith("P1 (white top) walks to the gate")
        # Movement was reconstructed from the clips P1 appears in: seen at
        # 14:06, seen at 14:18, and the eleven minutes between inferred.
        kinds = [s["movement_type"] for s in report["trajectory"]]
        assert kinds == ["observed", "inferred", "observed"]
        assert report["metadata"]["inferred_segments"] == 1
        inferred = [t for t in report["timeline"] if t.get("is_inferred")]
        assert any("Not in view of GATE for 11m00s" in t["event"] for t in inferred)

        # The hypotheses and the movement are stored in their own tables too.
        with database.session() as session:
            stored = {h.title: h.status for h in database.get_hypotheses(session, "case-1")}
            segments = database.get_trajectories(session, "case-1")
            assert stored == {
                "Ordinary use of the gate": "confirmed",
                "The delivery driver forced the gate": "pruned",
                "Someone unseen tampered with it": "pruned",
            }
            assert [s.movement_type for s in segments] == ["observed", "inferred", "observed"]
            assert {s.identity_cluster_id for s in segments} == {"V1/P1"}

    def test_the_question_can_be_given_with_the_request(self, client, gate_case, scripted):
        scripted()
        _data(_investigate(client, gate_case(), title="Night shift",
                           description="Who used the gate after 14:00?"))
        report = _report(client)
        assert report["title"] == "Investigation Report: Night shift"
        assert report["question"] == "Who used the gate after 14:00?"

    def test_an_automatic_case_note_is_not_taken_for_the_question(
        self, client, gate_case, scripted
    ):
        scripted()
        gate_case(description="Video 'gate.mp4' ingested: 3 activity clip(s).")
        _data(_investigate(client))
        assert _report(client)["question"] == ""

    def test_the_number_of_rounds_is_kept_within_bounds(self, client, gate_case, scripted):
        scripted()
        _data(_investigate(client, gate_case(), max_rounds=99))
        assert _status(client)["max_rounds"] == 5

    def test_the_configured_number_of_rounds_is_the_default(
        self, client, gate_case, scripted, monkeypatch
    ):
        from dataclasses import replace

        from detective_ai.api.routes import investigate
        from detective_ai.config import settings

        monkeypatch.setattr(investigate, "settings",
                            replace(settings, max_investigation_rounds=2))
        scripted()
        _data(_investigate(client, gate_case()))
        assert _status(client)["max_rounds"] == 2

    def test_a_failed_investigation_says_why_and_can_be_run_again(
        self, client, gate_case, scripted
    ):
        scripted(investigator=None)  # the model does not answer
        _data(_investigate(client, gate_case()))
        status = _status(client)
        assert status["status"] == "failed"
        assert "did not return an analysis" in status["error"]
        pending = client.get("/api/v1/report/case-1").json()
        assert pending["status"] == "pending"
        assert pending["message"].startswith("Investigation failed:")

        scripted()
        _data(_investigate(client))
        assert _status(client)["status"] == "completed"

    def test_the_daily_limit_is_explained_in_plain_words(
        self, client, gate_case, monkeypatch
    ):
        def spent(*args, **kwargs):
            raise llm.DailyQuotaError("spent")

        monkeypatch.setattr(llm, "chat_json_full", spent)
        monkeypatch.setattr(llm, "is_configured", lambda: True)
        _data(_investigate(client, gate_case()))
        status = _status(client)
        assert status["status"] == "failed"
        assert "free daily token limit" in status["error"]

    def test_status_of_an_unknown_case(self, client):
        assert "not found" in _error(client.get("/api/v1/investigate/nope"))


# ── What if this evidence were false? ─────────────────────────────────────────


def _what_if(client, ref, case_id="case-1"):
    return client.post("/api/v1/counterfactual/", json={"case_id": case_id, "evidence_ref": ref})


class TestCounterfactual:
    @pytest.fixture
    def investigated(self, client, gate_case, scripted):
        scripted()
        _data(_investigate(client, gate_case()))
        return _report(client)

    def test_needs_a_finished_investigation(self, client, gate_case):
        gate_case()
        assert "Run an investigation on this case first" in _error(_what_if(client, "V1-C1"))
        assert "not found" in _error(_what_if(client, "V1-C1", case_id="nope"))

    def test_removing_evidence_the_conclusion_rests_on_lowers_it(self, client, investigated):
        before = investigated["confidence_assessment"]["overall_confidence"]
        response = _what_if(client, "v1-c1")  # however it is written
        data = _data(response)
        assert data["conclusion_changed"] is False
        change = next(c for c in data["changes"] if c["hypothesis_id"] == "H1")
        # Scored with the function that produced the report: the same
        # starting point, objections included.
        assert change["original_confidence"] == pytest.approx(before)
        assert change["counterfactual_confidence"] < before and change["delta"] < 0
        assert "the conclusion stands but confidence in it moves from" in response.json()["message"]
        assert data["removed_evidence"]["ref"] == "V1-C1"
        assert data["removed_evidence"]["text"].startswith("P1 (white top) walks to the gate")

    def test_evidence_only_a_rejected_hypothesis_cited_changes_nothing(
        self, client, investigated
    ):
        data = _data(_what_if(client, "W1"))
        assert data["changes"] == [] and data["conclusion_changed"] is False
        assert data["explanation"] == "Removing W1 changes nothing."

    def test_evidence_nothing_rests_on_is_said_to_be_so(self, client, investigated):
        response = _what_if(client, "V1-C3")
        assert "is not evidence that any hypothesis in this report rests on" in _error(response)
        assert response.json()["data"]["cited_evidence"] == ["L1", "V1-C1", "V1-C2", "W1"]

    def test_enough_removed_evidence_changes_the_conclusion(
        self, client, gate_case, scripted
    ):
        # Two explanations stay open, the first resting on a single clip.
        script = Script()
        hypotheses = script.replies["investigator"]["hypotheses"]
        hypotheses[0]["supporting"] = [
            {"evidence": "V1-C1", "strength": "strong", "why": "seen at the gate"}]
        hypotheses[1]["supporting"] = [
            {"evidence": "W1", "strength": "strong", "why": "the witness says so"}]
        hypotheses[1]["contradicting"] = []
        scripted(
            investigator=script.replies["investigator"],
            critic={"overall": "moderate", "objections": []},
        )
        _data(_investigate(client, gate_case()))
        assert _report(client)["primary_conclusion"]["id"] == "H1"

        response = _what_if(client, "V1-C1")
        data = _data(response)
        assert data["conclusion_changed"] is True
        assert data["counterfactual_leading"]["id"] == "H2"
        assert "the conclusion changes" in response.json()["message"]


# ── After a restart ───────────────────────────────────────────────────────────


class TestRecovery:
    def test_work_cut_short_by_a_restart_is_tidied_up(
        self, client, gate_case, database, tmp_path
    ):
        from detective_ai.api.app import _recover_interrupted_work

        gate_case("was-running")
        gate_case("was-uploading")
        with database.session() as session:
            database.update_case(session, "was-running", status="running", phase="critic")
            database.update_case(session, "was-uploading", phase="video_processing")
        videos = tmp_path / "videos"
        videos.mkdir(exist_ok=True)
        stale, fresh = videos / "upload_old.mp4", videos / "upload_new.mp4"
        stale.write_bytes(b"x")
        fresh.write_bytes(b"x")
        two_hours_ago = time.time() - 7200
        os.utime(stale, (two_hours_ago, two_hours_ago))

        _recover_interrupted_work()

        status = _status(client, "was-running")
        assert status["status"] == "failed"
        assert "interrupted because the server stopped" in status["error"]
        cases = {c["id"]: c for c in client.get("/api/v1/cases").json()["cases"]}
        assert cases["was-uploading"]["phase"] == "ingestion"
        # An upload nobody finished processing is removed; one in progress is not.
        assert not stale.exists() and fresh.exists()
