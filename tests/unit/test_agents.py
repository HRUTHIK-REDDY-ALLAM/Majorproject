"""Tests for the investigation: confidence scoring, the orchestrator's
bookkeeping, each agent's handling of a model's reply, and the whole graph
run end to end against a scripted model.

No network: the model is replaced by a function that answers each agent
according to which task it was given.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import pytest

from detective_ai import llm
from detective_ai.agents import common, trajectory
from detective_ai.agents.graph import run_investigation_sync
from detective_ai.agents.orchestrator import orchestrator_node, settle_hypotheses
from detective_ai.agents.verifier import collect_claims
from detective_ai.hypothesis import scoring
from detective_ai.hypothesis.counterfactual import CounterfactualEngine
from tests.unit.scripted_model import Script

T0 = datetime(2026, 11, 10, 14, 0, 0)


# ── Confidence ────────────────────────────────────────────────────────────────


class TestScoring:
    def test_nothing_cited_is_speculation_not_a_coin_toss(self):
        assert scoring.evidence_confidence([], []) == scoring.UNSUPPORTED_CONFIDENCE

    def test_more_supporting_evidence_means_more_confidence(self):
        one = scoring.evidence_confidence([0.85], [])
        three = scoring.evidence_confidence([0.85] * 3, [])
        six = scoring.evidence_confidence([0.85] * 6, [])
        assert 0.5 < one < three < six < 1.0

    def test_weak_evidence_barely_moves_it(self):
        weak = scoring.evidence_confidence([scoring.link_weight("weak", 0.5)], [])
        assert 0.5 < weak < 0.56

    def test_contradicting_evidence_pulls_it_down(self):
        clean = scoring.evidence_confidence([0.85] * 3, [])
        contested = scoring.evidence_confidence([0.85] * 3, [0.85])
        refuted = scoring.evidence_confidence([0.3], [0.85] * 3)
        assert refuted < 0.5 < contested < clean

    def test_only_contradicting_evidence_is_below_speculation(self):
        assert scoring.evidence_confidence([], [0.85, 0.85]) < scoring.UNSUPPORTED_CONFIDENCE

    def test_a_reliable_source_counts_for_more(self):
        assert scoring.link_weight("strong", 0.95) > scoring.link_weight("strong", 0.5)
        assert scoring.link_weight("strong", 0.8) > scoring.link_weight("moderate", 0.8) \
            > scoring.link_weight("weak", 0.8)

    def test_unanswered_objections_cost_by_severity(self):
        objections = [
            {"hypothesis_id": "H1", "severity": "CRITICAL", "resolved": False},
            {"hypothesis_id": "H1", "severity": "MINOR", "resolved": False},
            {"hypothesis_id": "H1", "severity": "MAJOR", "resolved": True},  # answered
            {"hypothesis_id": "H2", "severity": "CRITICAL", "resolved": False},  # other one
        ]
        assert scoring.objection_penalty(objections, "H1") == pytest.approx(0.18)

    def test_score_hypothesis_records_how_it_got_there(self):
        hypothesis = {"id": "H1", "supporting": [{"ref": "a", "weight": 0.85}] * 3,
                      "contradicting": []}
        objections = [{"hypothesis_id": "H1", "severity": "MAJOR", "resolved": False}]
        result = scoring.score_hypothesis(hypothesis, objections)
        assert hypothesis["confidence"] == result["confidence"]
        assert result["confidence"] == pytest.approx(result["evidence_score"] - 0.07)
        assert "3 piece(s) of evidence support it" in scoring.explain(hypothesis)
        assert "7%" in scoring.explain(hypothesis)

    def test_levels(self):
        assert [scoring.describe_confidence(x) for x in (0.8, 0.6, 0.4)] == [
            "high", "medium", "low"
        ]


class TestCounterfactual:
    def _hypotheses(self):
        return [
            {"id": "H1", "title": "A did it", "status": "leading",
             "supporting": [{"ref": "V1-C1", "weight": 0.85}, {"ref": "V1-C2", "weight": 0.85},
                            {"ref": "L1", "weight": 0.95}],
             "contradicting": []},
            {"id": "H2", "title": "B did it", "status": "open",
             "supporting": [{"ref": "W1", "weight": 0.7}, {"ref": "V1-C3", "weight": 0.51}],
             "contradicting": []},
            {"id": "H3", "title": "Nobody did", "status": "rejected", "supporting": [],
             "contradicting": []},
        ]

    def test_removing_irrelevant_evidence_changes_nothing(self):
        tracker = scoring.build_tracker(self._hypotheses())
        result = CounterfactualEngine(tracker).explore("V9-C9")
        assert result["changes"] == [] and result["conclusion_changed"] is False

    def test_removing_evidence_lowers_only_what_rested_on_it(self):
        tracker = scoring.build_tracker(self._hypotheses())
        result = CounterfactualEngine(tracker).explore("L1")
        changed = {c["hypothesis_id"]: c for c in result["changes"]}
        assert set(changed) == {"H1"}
        assert changed["H1"]["delta"] < 0
        assert result["conclusion_changed"] is False  # still ahead of H2

    def test_removing_enough_changes_the_conclusion(self):
        hypotheses = self._hypotheses()
        # H1 now rests on a single clip, so H2 (a witness and a clip) leads.
        hypotheses[0]["supporting"] = [{"ref": "V1-C1", "weight": 0.85}]
        tracker = scoring.build_tracker(hypotheses)
        assert tracker.get_leading_hypothesis().id == "H2"
        # Take the witness away and H1 is ahead again.
        result = CounterfactualEngine(tracker).explore("W1")
        assert result["conclusion_changed"] is True
        assert result["original_leading"]["id"] == "H2"
        assert result["counterfactual_leading"]["id"] == "H1"

    def test_scored_the_same_way_as_the_report(self):
        hypotheses = self._hypotheses()
        objections = [{"hypothesis_id": "H1", "severity": "MAJOR", "resolved": False}]
        expected = scoring.score_hypothesis(dict(hypotheses[0]), objections)["confidence"]
        tracker = scoring.build_tracker(hypotheses, objections)
        assert tracker.get_hypothesis("H1").confidence == pytest.approx(expected)

    def test_rejected_hypotheses_are_not_brought_back(self):
        tracker = scoring.build_tracker(self._hypotheses())
        assert tracker.get_hypothesis("H3") is None


# ── The orchestrator ──────────────────────────────────────────────────────────


def _hyp(hid, supporting=3, contradicting=0, status="open"):
    return {"id": hid, "title": hid, "status": status, "rejection_reason": "",
            "supporting": [{"ref": f"{hid}-s{i}", "weight": 0.85} for i in range(supporting)],
            "contradicting": [{"ref": f"{hid}-c{i}", "weight": 0.85}
                              for i in range(contradicting)]}


class TestOrchestrator:
    def test_the_best_supported_hypothesis_leads(self):
        hypotheses = [_hyp("H1", 1), _hyp("H2", 4), _hyp("H3", 2)]
        leading = settle_hypotheses(hypotheses, [])
        assert leading["id"] == "H2"
        assert {h["id"]: h["status"] for h in hypotheses} == {
            "H1": "open", "H2": "leading", "H3": "open"
        }

    def test_a_hypothesis_the_evidence_refutes_is_rejected_with_a_reason(self):
        hypotheses = [_hyp("H1", 3), _hyp("H2", 0, contradicting=4)]
        settle_hypotheses(hypotheses, [])
        refuted = hypotheses[1]
        assert refuted["status"] == "rejected"
        assert "too thin" in refuted["rejection_reason"]

    def test_the_last_hypothesis_is_never_rejected(self):
        hypotheses = [_hyp("H1", 0, contradicting=4)]
        assert settle_hypotheses(hypotheses, [])["id"] == "H1"

    def test_a_given_rejection_reason_is_kept(self):
        hypotheses = [_hyp("H1", 3), _hyp("H2", 2, status="rejected")]
        hypotheses[1]["rejection_reason"] = "The badge log rules it out."
        settle_hypotheses(hypotheses, [])
        assert hypotheses[1]["rejection_reason"] == "The badge log rules it out."

    def test_unanswered_objections_can_change_the_leader(self):
        hypotheses = [_hyp("H1", 4), _hyp("H2", 3)]
        objections = [{"hypothesis_id": "H1", "severity": "CRITICAL", "resolved": False},
                      {"hypothesis_id": "H1", "severity": "CRITICAL", "resolved": False}]
        assert settle_hypotheses(hypotheses, objections)["id"] == "H2"

    def _next(self, **state):
        base = {"hypotheses": [_hyp("H1", 3), _hyp("H2", 1)], "critic_objections": [],
                "investigation_round": 0, "max_rounds": 3}
        base.update(state)
        return orchestrator_node(base)["current_phase"]

    def test_routing_follows_the_investigation(self):
        assert self._next(hypotheses=[]) == "investigator"
        assert self._next() == "trajectory"
        assert self._next(trajectory_summary="") == "critic"
        pending = [{"hypothesis_id": "H1", "severity": "MAJOR", "answered": False}]
        assert self._next(trajectory_summary="", reviewed_hypothesis_ids=["H1"],
                          critic_objections=pending) == "rebuttal"
        assert self._next(trajectory_summary="", reviewed_hypothesis_ids=["H1"]) == "reporter"
        assert self._next(trajectory_summary="", reviewed_hypothesis_ids=["H1"],
                          report_draft={"summary": "x"}) == "verifier"
        assert self._next(trajectory_summary="", reviewed_hypothesis_ids=["H1"],
                          report_draft={"summary": "x"},
                          verification_results=[]) == "finalize"
        assert self._next(report_final={"title": "x"}) == "end"

    def test_a_new_leader_must_face_the_critic(self):
        # H1 was reviewed; its conceded objections now put H2 ahead.
        answered = [{"hypothesis_id": "H1", "severity": "CRITICAL", "answered": True,
                     "resolved": False}] * 3
        state = {"hypotheses": [_hyp("H1", 3), _hyp("H2", 3)], "critic_objections": answered,
                 "trajectory_summary": "", "reviewed_hypothesis_ids": ["H1"],
                 "investigation_round": 1, "max_rounds": 3}
        update = orchestrator_node(state)
        assert update["leading_hypothesis"]["id"] == "H2"
        assert update["current_phase"] == "critic"

    def test_the_round_limit_ends_the_loop(self):
        answered = [{"hypothesis_id": "H1", "severity": "CRITICAL", "answered": True,
                     "resolved": False}] * 3
        state = {"hypotheses": [_hyp("H1", 3), _hyp("H2", 3)], "critic_objections": answered,
                 "trajectory_summary": "", "reviewed_hypothesis_ids": ["H1"],
                 "investigation_round": 3, "max_rounds": 3}
        assert orchestrator_node(state)["current_phase"] == "reporter"

    def test_a_pending_objection_does_not_count_until_it_is_answered(self):
        pending = [{"hypothesis_id": "H1", "severity": "CRITICAL", "answered": False,
                    "resolved": False}] * 3
        state = {"hypotheses": [_hyp("H1", 3), _hyp("H2", 3)], "critic_objections": pending,
                 "trajectory_summary": "", "reviewed_hypothesis_ids": ["H1"],
                 "investigation_round": 0, "max_rounds": 3}
        update = orchestrator_node(state)
        assert update["leading_hypothesis"]["id"] == "H1"
        assert update["current_phase"] == "rebuttal"

    def test_a_leader_already_reviewed_is_not_reviewed_again(self):
        # H1 was reviewed and lost the lead to H2; H2 was reviewed in turn and
        # its conceded objections have put H1 back in front.
        answered = [{"hypothesis_id": "H2", "severity": "CRITICAL", "answered": True,
                     "resolved": False}] * 3
        state = {"hypotheses": [_hyp("H1", 2), _hyp("H2", 3)], "critic_objections": answered,
                 "trajectory_summary": "", "reviewed_hypothesis_ids": ["H1", "H2"],
                 "investigation_round": 2, "max_rounds": 5}
        update = orchestrator_node(state)
        assert update["leading_hypothesis"]["id"] == "H1"
        assert update["current_phase"] == "reporter"

    def test_rejection_says_whether_evidence_or_objections_caused_it(self):
        conceded = [{"hypothesis_id": "H2", "severity": "CRITICAL", "answered": True,
                     "resolved": False}] * 3
        hypotheses = [_hyp("H1", 3), _hyp("H2", 1, contradicting=1)]
        settle_hypotheses(hypotheses, conceded)
        assert hypotheses[1]["status"] == "rejected"
        assert "objections to it could not be answered" in hypotheses[1]["rejection_reason"]

    def test_an_error_stops_the_run(self):
        update = orchestrator_node({"error": "no model", "hypotheses": []})
        assert update["current_phase"] == "end" and update["should_continue"] is False


# ── References ────────────────────────────────────────────────────────────────


class TestReferences:
    STATE = {"evidence_index": {"V1-C1": {"reliability": 0.85}, "V1-C2": {"reliability": 0.5},
                                "L1": {"reliability": 0.95}, "W1": {"reliability": 0.4}}}

    def test_only_real_references_are_kept(self):
        assert common.clean_refs(self.STATE, ["V1-C1", "V9-C9", "L1", "V1-C1"]) == ["V1-C1", "L1"]

    def test_tolerates_how_a_model_writes_them(self):
        assert common.clean_refs(self.STATE, ["[v1-c2]", " l1 ", "(W1)"]) == ["V1-C2", "L1", "W1"]
        assert common.clean_refs(self.STATE, "V1-C1 and L1") == ["V1-C1", "L1"]
        # Camera sightings (S4) and the earlier pipeline's windows (V1-S2).
        state = {"evidence_index": {"S4": {}, "V1-S2": {}}}
        assert common.clean_refs(state, "see S4 and v1-s2, not S9") == ["S4", "V1-S2"]
        assert common.clean_refs(self.STATE, ["C2"]) == ["V1-C2"]  # one video: C2 is V1-C2

    def test_without_an_index_references_cannot_be_checked(self):
        assert common.clean_refs({}, ["cam_lobby 09:01", "EMP003"]) == [
            "cam_lobby 09:01", "EMP003"
        ]

    def test_reliability_comes_from_the_evidence(self):
        assert common.reliability_of(self.STATE, "W1") == 0.4
        assert common.reliability_of(self.STATE, "nope") == 0.7


# ── Movement ──────────────────────────────────────────────────────────────────


def _sighting(entity, camera, start_s, end_s=None, ref=None, **extra):
    start = T0 + timedelta(seconds=start_s)
    end = T0 + timedelta(seconds=end_s) if end_s is not None else None
    return {"entity": entity, "camera_id": camera, "start": start.isoformat(),
            "end": end.isoformat() if end else None, "ref": ref, **extra}


class TestTrajectory:
    def test_time_out_of_view_is_inferred_not_observed(self):
        segments = trajectory.reconstruct("V1/P1", [
            _sighting("V1/P1", "GATE", 0, 30, "V1-C1"),
            _sighting("V1/P1", "GATE", 700, 740, "V1-C2"),
        ])
        kinds = [s["movement_type"] for s in segments]
        assert kinds == ["observed", "inferred", "observed"]
        gap = segments[1]
        assert "Not in view of GATE for 11m10s" in gap["note"]
        assert gap["evidence"] == ["V1-C1", "V1-C2"]
        assert gap["confidence"] <= 0.5

    def test_back_to_back_clips_are_one_presence(self):
        segments = trajectory.reconstruct("V1/P1", [
            _sighting("V1/P1", "GATE", 0, 20, "V1-C1"),
            _sighting("V1/P1", "GATE", 20, 40, "V1-C2"),
        ])
        assert all(s["movement_type"] == "observed" for s in segments)

    def test_an_uncertain_match_lowers_the_confidence(self):
        sure = trajectory.reconstruct("p", [
            _sighting("p", "A", 0, 10), _sighting("p", "A", 500, 510)])[1]
        unsure = trajectory.reconstruct("p", [
            _sighting("p", "A", 0, 10), _sighting("p", "A", 500, 510, uncertain=True)])[1]
        assert unsure["confidence"] < sure["confidence"]
        assert "not certain that it is the same person" in unsure["note"]

    def test_between_cameras_without_a_layout_the_route_is_unknown(self):
        segments = trajectory.reconstruct("p", [
            _sighting("p", "LOBBY", 0, 10), _sighting("p", "STORE", 90, 100)])
        move = segments[1]
        assert move["movement_type"] == "inferred" and move["possible_routes"] == []
        assert "layout is not known" in move["note"]

    def _topology(self):
        from detective_ai.trajectory.camera_topology import CameraTopology

        topology = CameraTopology()
        for camera in ("LOBBY", "STAIRS", "LIFT", "STORE"):
            topology.add_camera(camera)
        topology.add_connection("LOBBY", "STAIRS", 30)
        topology.add_connection("LOBBY", "LIFT", 20)
        topology.add_connection("STAIRS", "STORE", 40, via_blind_spot=True)
        topology.add_connection("LIFT", "STORE", 25, via_blind_spot=True)
        return topology

    def test_a_blind_spot_gets_routes_with_probabilities(self):
        segments = trajectory.reconstruct("p", [
            _sighting("p", "LOBBY", 0), _sighting("p", "STORE", 80)], self._topology())
        move = next(s for s in segments if s["from_camera"] != s["to_camera"])
        assert move["movement_type"] == "inferred"
        assert len(move["possible_routes"]) == 2
        assert sum(move["route_probabilities"]) == pytest.approx(1.0, abs=0.01)
        assert "blind spot" in move["note"]

    def test_a_journey_too_fast_to_be_possible_is_flagged(self):
        segments = trajectory.reconstruct("p", [
            _sighting("p", "LOBBY", 0), _sighting("p", "STORE", 8)], self._topology())
        move = next(s for s in segments if s["from_camera"] != s["to_camera"])
        assert "doubtful" in move["note"]

    def test_adjoining_cameras_are_an_observed_transition(self):
        segments = trajectory.reconstruct("p", [
            _sighting("p", "LOBBY", 0), _sighting("p", "LIFT", 20)], self._topology())
        move = next(s for s in segments if s["from_camera"] != s["to_camera"])
        assert move["movement_type"] == "observed"
        assert "unaccounted_seconds" not in move

    def test_far_more_time_than_the_walk_takes_is_unaccounted_for(self):
        # The lobby and the lift adjoin (a 20 s walk), but 37 minutes passed.
        segments = trajectory.reconstruct("p", [
            _sighting("p", "LOBBY", 0), _sighting("p", "LIFT", 37 * 60)], self._topology())
        move = next(s for s in segments if s["from_camera"] != s["to_camera"])
        assert move["movement_type"] == "inferred" and move["confidence"] == 0.5
        assert move["unaccounted_seconds"] == 37 * 60 - 20
        assert "36m40s is unaccounted for" in move["note"]

    def test_a_blind_spot_crossing_that_took_too_long_says_so(self):
        # Lobby to store takes 70 s by the slower route; 40 minutes passed.
        segments = trajectory.reconstruct("p", [
            _sighting("p", "LOBBY", 0), _sighting("p", "STORE", 40 * 60)], self._topology())
        move = next(s for s in segments if s["from_camera"] != s["to_camera"])
        assert move["movement_type"] == "inferred" and len(move["possible_routes"]) == 2
        assert move["unaccounted_seconds"] == 40 * 60 - 70
        assert "but 40m00s passed: 38m50s is unaccounted for" in move["note"]

    def test_a_little_slower_than_the_walk_is_not_remarked_on(self):
        segments = trajectory.reconstruct("p", [
            _sighting("p", "LOBBY", 0), _sighting("p", "STORE", 4 * 60)], self._topology())
        move = next(s for s in segments if s["from_camera"] != s["to_camera"])
        assert "unaccounted" not in move["note"] and "unaccounted_seconds" not in move

    def test_the_node_follows_the_subject_of_the_leading_hypothesis(self, monkeypatch):
        monkeypatch.setattr(llm, "is_configured", lambda: False)
        state = {
            "leading_hypothesis": {"id": "H1", "subject": "P2"},
            "sightings": [
                _sighting("V1/P1", "GATE", 0, 10, "V1-C1"),
                _sighting("V1/P2", "GATE", 100, 110, "V1-C2"),
                _sighting("V1/P2", "GATE", 900, 910, "V1-C3"),
            ],
        }
        update = trajectory.trajectory_node(state)
        assert {s["entity"] for s in update["trajectory_segments"]} == {"V1/P2"}
        assert update["gaps_filled"] == 1
        assert "INFERRED" in update["trajectory_summary"]

    def test_no_sightings_says_so(self, monkeypatch):
        monkeypatch.setattr(llm, "is_configured", lambda: False)
        update = trajectory.trajectory_node({"sightings": []})
        assert update["trajectory_segments"] == []
        assert "No movement could be reconstructed" in update["trajectory_summary"]

    def test_people_are_matched_across_cameras(self, monkeypatch):
        monkeypatch.setattr(llm, "is_configured", lambda: True)
        monkeypatch.setattr(llm, "chat_json", lambda *a, **k: {"matches": [
            {"a": "V1/P1", "b": "V2/P1", "certainty": "likely", "why": "same red jacket"},
            {"a": "V1/P2", "b": "V1/P1", "certainty": "likely", "why": "same video: invalid"},
        ]})
        state = {
            "people": [
                {"video": "V1", "label": "P1", "appearance": "red jacket", "camera": "GATE"},
                {"video": "V1", "label": "P2", "appearance": "blue coat", "camera": "GATE"},
                {"video": "V2", "label": "P1", "appearance": "red jacket", "camera": "STORE"},
            ],
            "sightings": [
                _sighting("V1/P1", "GATE", 0, 10, "V1-C1"),
                _sighting("V2/P1", "STORE", 120, 130, "V2-C1"),
            ],
        }
        update = trajectory.trajectory_node(state)
        entities = {s["entity"] for s in update["trajectory_segments"]}
        assert entities == {"V1/P1"}  # the two labels are one person
        cameras = [(s["from_camera"], s["to_camera"]) for s in update["trajectory_segments"]]
        assert ("GATE", "STORE") in cameras
        assert "same red jacket" in update["trajectory_summary"]


# ── The whole investigation, against a scripted model ─────────────────────────

INDEX = {
    "V1": {"ref": "V1", "evidence_id": "e0", "kind": "video", "time": "14:00:00",
           "text": "Gate camera recording.", "reliability": 0.9},
    "V1-C1": {"ref": "V1-C1", "evidence_id": "e1", "kind": "video_clip",
              "time": "14:06:00-14:06:20", "reliability": 0.85, "observed": True,
              "text": "P1 (white top) walks to the gate and reaches up at the wall."},
    "V1-C2": {"ref": "V1-C2", "evidence_id": "e2", "kind": "video_clip",
              "time": "14:06:20-14:06:40", "reliability": 0.85, "observed": True,
              "text": "P1 sits on the ground by the gate, then gets up and leaves."},
    "V1-C3": {"ref": "V1-C3", "evidence_id": "e3", "kind": "video_clip",
              "time": "14:18:00-14:18:30", "reliability": 0.5, "observed": False,
              "text": "Movement for about 12s; up to 1 person detected."},
    "L1": {"ref": "L1", "evidence_id": "e4", "kind": "access_log",
           "time": "2026-11-10 14:05:40", "reliability": 0.95,
           "text": "A. Kumar (P001): entry at Main Entrance"},
    "W1": {"ref": "W1", "evidence_id": "e5", "kind": "witness_statement",
           "time": "2026-11-10 14:10:00", "reliability": 0.4,
           "text": "I think it was the delivery driver who forced the gate."},
}

SIGHTINGS = [
    _sighting("V1/P1", "GATE", 360, 400, "V1-C1"),
    _sighting("V1/P1", "GATE", 1080, 1110, "V1-C3"),
]


def _under_review(user: str) -> str:
    """Which hypothesis the Critic was asked to attack."""
    section = user.split("## The leading hypothesis (attack this one)\n")[1]
    return json.loads(section.split("\n\n## ")[0])["id"]


@pytest.fixture
def scripted(monkeypatch):
    def install(**overrides):
        script = Script(**overrides)
        monkeypatch.setattr(llm, "chat_json_full", script)
        monkeypatch.setattr(llm, "is_configured", lambda: True)
        return script

    return install


def _run(max_rounds=3, **kwargs):
    phases: list[str] = []
    report = run_investigation_sync(
        case_id="case-1", case_title="Gate camera", case_description="Was the gate forced?",
        evidence_summary="(the evidence digest)", evidence_index=INDEX,
        evidence_count=len(INDEX), sightings=SIGHTINGS, max_rounds=max_rounds,
        people=[{"video": "V1", "label": "P1", "appearance": "white top"}],
        evidence_stats={"videos": 1}, on_progress=lambda phase, rnd: phases.append(phase),
        **kwargs,
    )
    return report, phases


class TestInvestigation:
    def test_runs_every_agent_in_order(self, scripted):
        script = scripted()
        report, phases = _run()
        assert "error" not in report
        assert script.calls == ["investigator", "critic", "rebuttal", "reporter", "verifier"]
        assert phases == ["investigator", "trajectory", "critic", "rebuttal", "reporter",
                          "verifier", "finalize"]

    def test_the_conclusion_is_the_best_supported_hypothesis(self, scripted):
        scripted()
        report, _ = _run()
        conclusion = report["primary_conclusion"]
        assert conclusion["id"] == "H1"
        assert conclusion["hypothesis"] == "We believe P1 used the gate normally."
        assert conclusion["title"] == "Ordinary use of the gate"

    def test_confidence_is_computed_from_the_evidence_cited(self, scripted):
        scripted()
        report, _ = _run()
        leading = next(h for h in report["hypotheses"] if h["id"] == "H1")
        # The made-up reference V9-C9 carries no weight.
        assert [link["ref"] for link in leading["supporting"]] == ["V1-C1", "V1-C2", "L1"]
        weights = [link["weight"] for link in leading["supporting"]]
        assert weights == [0.85, 0.85, scoring.link_weight("moderate", 0.95)]
        expected = scoring.evidence_confidence(weights, [])
        assessment = report["confidence_assessment"]
        assert assessment["evidence_score"] == pytest.approx(expected)
        # One MINOR objection was conceded: 3 points off.
        assert assessment["objection_penalty"] == pytest.approx(0.03)
        assert assessment["overall_confidence"] == pytest.approx(expected - 0.03, abs=0.001)
        assert report["primary_conclusion"]["confidence"] == assessment["overall_confidence"]
        assert assessment["is_confirmed"] is True
        assert "not an estimate made by a language model" in assessment["how_computed"]

    def test_rejected_hypotheses_are_reported_with_the_reason(self, scripted):
        scripted()
        report, _ = _run()
        alternatives = {a["id"]: a for a in report["alternative_hypotheses"]}
        assert set(alternatives) == {"H2", "H3"}
        # Rejected by the Investigator, with its reason:
        assert alternatives["H2"]["status"] == "rejected"
        assert "unreliable witness" in alternatives["H2"]["rejection_reason"]
        assert alternatives["H2"]["critic_verdict"] == "reject"
        # Rejected by the evidence: nothing supports it and three items refute it.
        assert alternatives["H3"]["status"] == "rejected"
        assert "too thin" in alternatives["H3"]["rejection_reason"]
        assert report["metadata"]["hypotheses_rejected"] == 2
        assert report["metadata"]["hypotheses_considered"] == 3

    def test_objections_are_answered_or_left_open(self, scripted):
        scripted()
        report, _ = _run()
        assert len(report["resolved_objections"]) == 1
        answered = report["resolved_objections"][0]
        assert answered["severity"] == "CRITICAL" and answered["outcome"] == "rebutted"
        assert answered["resolution_evidence"] == ["V1-C2"]
        assert len(report["unresolved_objections"]) == 1
        open_one = report["unresolved_objections"][0]
        assert open_one["outcome"] == "conceded" and open_one["resolved"] is False
        assert report["metadata"]["unresolved_objections"] == 1
        assert report["metadata"]["objections_rebutted"] == 1
        assert report["metadata"]["objections_to_alternatives"] == 0
        assert report["metadata"]["conclusion_reviewed_by_critic"] is True
        assert report["metadata"]["investigation_rounds"] == 1
        assert [o["hypothesis_id"] for o in report["objections"]] == ["H1", "H1"]

    def test_a_rebuttal_without_evidence_does_not_count(self, scripted):
        script = Script()
        script.replies["rebuttal"]["responses"][0] = {
            "objection": 1, "outcome": "rebutted", "response": "It just is.", "evidence": []}
        scripted(rebuttal=script.replies["rebuttal"])
        report, _ = _run()
        assert report["resolved_objections"] == []
        partly = next(o for o in report["unresolved_objections"] if o["outcome"] == "partly")
        assert partly["severity"] == "MAJOR"  # softened from CRITICAL, but still open

    def test_the_audit_flags_what_the_evidence_does_not_support(self, scripted):
        scripted()
        report, _ = _run()
        findings = report["key_findings"]
        assert findings[0]["audit"] == "SUPPORTED" and findings[0]["is_confirmed"] is True
        # "P1 is A. Kumar" cites nothing: unsupported without asking a model.
        assert findings[1]["audit"] == "UNSUPPORTED" and findings[1]["is_confirmed"] is False
        assert "No evidence is cited" in findings[1]["audit_note"]
        verification = report["verification"]
        assert verification["passed"] is False
        assert verification["claims_unsupported"] == 1
        assert verification["claims_checked"] == 5
        assert "marked unconfirmed" in verification["note"]

    def test_the_audit_passes_when_everything_is_supported(self, scripted):
        script = Script()
        script.replies["reporter"]["key_findings"] = [
            {"text": "P1 was at the gate at 14:06.", "evidence": ["V1-C1"]}]
        script.replies["verifier"]["results"] = [
            {"claim": n, "status": "SUPPORTED"} for n in range(1, 5)]
        scripted(reporter=script.replies["reporter"], verifier=script.replies["verifier"])
        report, _ = _run()
        assert report["verification"]["passed"] is True
        assert report["verification"]["claims_unsupported"] == 0

    def test_inferred_movement_is_in_the_timeline_marked_as_inferred(self, scripted):
        scripted()
        report, _ = _run()
        inferred = [t for t in report["timeline"] if t.get("is_inferred")]
        assert len(inferred) == 1
        assert "Not in view of GATE" in inferred[0]["event"]
        assert report["metadata"]["inferred_segments"] == 1
        assert len(report["trajectory"]) == 3

    def test_the_report_carries_only_the_evidence_it_cites(self, scripted):
        scripted()
        report, _ = _run()
        assert set(report["evidence_index"]) == {"V1-C1", "V1-C2", "V1-C3", "L1", "W1"}
        assert report["people"] == [{"video": "V1", "label": "P1", "appearance": "white top"}]
        assert report["question"] == "Was the gate forced?"
        assert report["things_we_are_not_sure_about"] == ["What P1 reached for."]
        assert report["metadata"]["models"]["critic"] == "model-for-critic"

    # Three critical objections that the Investigator concedes, while the
    # exchange brings up evidence for H2: H1 falls behind H2.
    THREE_CRITICAL = [
        {"severity": "CRITICAL", "target_claim": f"claim {n}", "objection": f"problem {n}",
         "evidence": ["V1-C1"]} for n in range(3)]
    ALL_CONCEDED = {
        "responses": [{"objection": n, "outcome": "conceded", "response": "It stands."}
                      for n in (1, 2, 3)],
        "leading": "H2", "rejected": [], "added_evidence": [
            {"id": "H2", "side": "supporting", "evidence": "V1-C1", "strength": "strong",
             "why": "fits the driver too"},
            {"id": "H2", "side": "supporting", "evidence": "L1", "strength": "strong",
             "why": "badge entry"}],
    }

    def test_when_the_critic_wins_the_new_leader_is_reviewed_too(self, scripted):
        def critic(user):
            if _under_review(user) == "H1":
                return {"overall": "weak", "objections": self.THREE_CRITICAL}
            return {"overall": "strong", "objections": [], "strengths": ["Holds up."]}

        scripted(critic=critic, rebuttal=self.ALL_CONCEDED)
        report, phases = _run(max_rounds=3)
        assert report["primary_conclusion"]["id"] == "H2"
        assert phases.count("critic") == 2  # H2 had to face the critic as well
        assert phases.count("rebuttal") == 1  # and there was nothing to answer for it
        assert report["metadata"]["investigation_rounds"] == 2
        assert report["metadata"]["conclusion_reviewed_by_critic"] is True
        assert report["metadata"]["hypotheses_reviewed_by_critic"] == 2

        # The objections that brought H1 down are reported with H1, not as
        # objections left open against the conclusion.
        assert report["unresolved_objections"] == [] and report["resolved_objections"] == []
        assert report["metadata"]["unresolved_objections"] == 0
        assert report["metadata"]["objections_to_alternatives"] == 3
        assert report["confidence_assessment"]["objection_penalty"] == 0
        fallen = next(a for a in report["alternative_hypotheses"] if a["id"] == "H1")
        assert fallen["status"] == "not adopted" and len(fallen["objections"]) == 3
        assert "leading explanation until the Critic reviewed it" in fallen["rejection_reason"]
        assert "3 objection(s) could not be answered" in fallen["rejection_reason"]
        assert len(report["objections"]) == 3  # every objection, for recomputing

    def test_a_hypothesis_that_regains_the_lead_is_not_reviewed_twice(self, scripted):
        # The critic finds the same three critical faults in whatever leads,
        # and the Investigator concedes them every time: H1 falls, H2 takes
        # the lead and falls further, H1 leads again.
        script = scripted(critic={"overall": "weak", "objections": self.THREE_CRITICAL},
                          rebuttal=self.ALL_CONCEDED)
        report, phases = _run(max_rounds=5)
        assert report["primary_conclusion"]["id"] == "H1"
        assert script.calls.count("critic") == 2  # H1 once, H2 once: not H1 again
        assert report["metadata"]["investigation_rounds"] == 2
        assert report["metadata"]["conclusion_reviewed_by_critic"] is True
        assert "did not review" not in report["confidence_assessment"]["note"]
        # Each hypothesis carries its own objections.
        assert len(report["unresolved_objections"]) == 3
        assert {o["hypothesis_id"] for o in report["unresolved_objections"]} == {"H1"}
        fallen = next(a for a in report["alternative_hypotheses"] if a["id"] == "H2")
        assert {o["hypothesis_id"] for o in fallen["objections"]} == {"H2"}
        assert report["confidence_assessment"]["is_confirmed"] is False

    def test_the_round_limit_leaves_a_late_leader_unreviewed_and_says_so(self, scripted):
        scripted(critic={"overall": "weak", "objections": self.THREE_CRITICAL},
                 rebuttal=self.ALL_CONCEDED)
        report, phases = _run(max_rounds=1)
        assert phases.count("critic") == 1
        assert report["primary_conclusion"]["id"] == "H2"
        assert report["metadata"]["conclusion_reviewed_by_critic"] is False
        assert "took the lead in the last round of review" in (
            report["confidence_assessment"]["note"])

    def test_no_objections_goes_straight_to_the_report(self, scripted):
        script = scripted(critic={"overall": "strong", "objections": [], "alternatives": []})
        report, phases = _run()
        assert "rebuttal" not in script.calls and "rebuttal" not in phases
        assert report["unresolved_objections"] == []
        assert report["confidence_assessment"]["objection_penalty"] == 0

    def test_no_reply_from_the_investigator_is_a_reported_failure(self, scripted):
        scripted(investigator=None)
        report, _ = _run()
        assert "did not return an analysis" in report["error"]

    def test_a_silent_critic_does_not_stop_the_investigation(self, scripted):
        script = scripted(critic=None)
        report, _ = _run(max_rounds=2)
        assert "error" not in report
        assert script.calls.count("critic") == 2  # tried once per round, then moved on
        assert report["metadata"]["conclusion_reviewed_by_critic"] is False
        assert "did not review" in report["confidence_assessment"]["note"]

    def test_a_silent_reporter_falls_back_to_the_investigators_account(self, scripted):
        scripted(reporter=None)
        report, _ = _run()
        assert report["summary"] == "Ordinary use is the best explanation."
        assert report["primary_conclusion"]["hypothesis"] == "P1 used the gate normally."

    def test_every_model_out_of_budget_is_a_reported_failure(self, monkeypatch):
        def spent(*args, **kwargs):
            raise llm.DailyQuotaError("spent")

        monkeypatch.setattr(llm, "chat_json_full", spent)
        monkeypatch.setattr(llm, "is_configured", lambda: True)
        report, _ = _run()
        assert "per day" in report["error"]

    def test_without_a_key_nothing_is_attempted(self, monkeypatch):
        monkeypatch.setattr(llm, "is_configured", lambda: False)
        report, _ = _run()
        assert "GROQ_API_KEY" in report["error"]

    def test_evidence_given_only_as_text_still_works(self, scripted):
        """The benchmark supplies evidence as text, with no index to check
        references against."""
        scripted()
        report = run_investigation_sync(
            case_id="b1", case_title="Benchmark", evidence_summary="(text evidence)",
            evidence_count=10, max_rounds=1,
        )
        assert "error" not in report
        leading = next(h for h in report["hypotheses"] if h["id"] == "H1")
        assert "V9-C9" in [link["ref"] for link in leading["supporting"]]  # cannot be checked
        assert report["confidence_assessment"]["overall_confidence"] > 0.5


class TestReportProse:
    @pytest.mark.parametrize("written,clean", [
        ("P1 sat on the ground (V1-C1). Then P1 left (V1-C2, V1-C3).",
         "P1 sat on the ground. Then P1 left."),
        ("The badge was used at 14:05 [L1] and a guard saw it [see W1].",
         "The badge was used at 14:05 and a guard saw it."),
        ("P1 crossed the yard (V1-C4 and V1-C5).", "P1 crossed the yard."),
        ("EMP001 entered (S20; L8) and left.", "EMP001 entered and left."),
    ])
    def test_reference_codes_are_taken_out_of_the_running_text(self, written, clean):
        from detective_ai.agents.reporter import _prose

        assert _prose(written) == clean

    def test_what_is_not_a_reference_is_left_alone(self):
        from detective_ai.agents.reporter import _prose

        text = "P1 (white top) left at 14:06 (about a minute later). Camera 2 [the gate] saw it."
        assert _prose(text) == text
        assert _prose(None) == ""

    def test_the_account_in_the_report_has_no_reference_codes(self, scripted):
        script = Script()
        script.replies["reporter"]["what_happened"] = (
            "P1 walked to the gate (V1-C1).\n\nP1 then left (V1-C2).")
        script.replies["reporter"]["summary"] = "P1 used the gate normally [V1-C1, V1-C2]."
        scripted(reporter=script.replies["reporter"])
        report, _ = _run()
        assert report["what_happened"] == "P1 walked to the gate.\n\nP1 then left."
        assert report["summary"] == "P1 used the gate normally."
        # The findings and the timeline still carry their citations.
        assert report["key_findings"][0]["evidence"] == ["V1-C1"]

    def test_with_one_recording_people_are_named_as_in_the_rest_of_the_report(self, scripted):
        scripted()
        report, _ = _run()
        inferred = next(t for t in report["timeline"] if t.get("is_inferred"))
        assert inferred["event"].startswith("P1: Not in view of GATE")


class TestTimelineOrder:
    def _times(self, *labels):
        from detective_ai.agents.reporter import _in_time_order

        entries = [{"time": label, "event": str(n)} for n, label in enumerate(labels)]
        return [e["time"] for e in _in_time_order(entries)]

    def test_inferred_movement_is_put_where_it_belongs(self):
        # Written entries first, then the inferred ones the report adds.
        assert self._times("14:06:00", "14:18:00", "14:30:00", "14:07:00") == [
            "14:06:00", "14:07:00", "14:18:00", "14:30:00"]

    def test_an_entry_written_out_of_turn_is_put_back(self):
        assert self._times("08:08", "09:16:00", "09:00", "08:30") == [
            "08:08", "08:30", "09:00", "09:16:00"]

    def test_a_span_is_placed_by_its_start(self):
        assert self._times("14:18:00-14:19:00", "14:06:00-14:07:00") == [
            "14:06:00-14:07:00", "14:18:00-14:19:00"]

    def test_times_with_and_without_a_date_are_compared_by_time_of_day(self):
        # Clips of one day carry the time alone; log entries carry the date.
        assert self._times("2026-11-10 14:05:40", "14:06:00", "2026-11-10 14:10:00",
                           "14:07:00") == [
            "2026-11-10 14:05:40", "14:06:00", "14:07:00", "2026-11-10 14:10:00"]

    def test_dates_decide_when_every_entry_has_one(self):
        assert self._times("2026-11-11 00:05:00", "2026-11-10 23:50:00") == [
            "2026-11-10 23:50:00", "2026-11-11 00:05:00"]

    def test_times_alone_are_not_reordered_across_midnight(self):
        written = ("23:50:00", "23:58:00", "00:05:00", "00:10:00")
        assert self._times(*written) == list(written)

    def test_an_entry_with_no_readable_time_stays_after_the_one_before_it(self):
        assert self._times("14:18:00", "later that day", "14:06:00") == [
            "14:06:00", "14:18:00", "later that day"]
        assert self._times("?", "14:18:00", "14:06:00") == ["?", "14:06:00", "14:18:00"]

    def test_equal_times_keep_the_order_they_were_written_in(self):
        from detective_ai.agents.reporter import _in_time_order

        entries = [{"time": "14:06:00", "event": "seen"}, {"time": "14:18:00", "event": "x"},
                   {"time": "14:06:00", "event": "inferred"}]
        assert [e["event"] for e in _in_time_order(entries)] == ["seen", "inferred", "x"]


class TestClaims:
    def test_the_conclusion_is_checked_against_what_the_leader_cites(self):
        draft = {"conclusion": "P1 used the gate.", "key_findings": [
            {"text": "f", "evidence": ["V1-C9"]}], "timeline": []}
        leading = {"supporting": [{"ref": f"V1-C{n}"} for n in range(1, 9)]}
        claim = collect_claims(draft, leading)[0]
        assert claim["claim_id"] == "C"
        assert claim["evidence"][:8] == [f"V1-C{n}" for n in range(1, 9)]
        assert "V1-C9" in claim["evidence"]

    def test_every_finding_and_timeline_entry_is_a_claim(self):
        draft = {"conclusion": "", "key_findings": [{"text": "a", "evidence": ["L1"]}],
                 "timeline": [{"time": "14:00", "event": "b", "evidence": [],
                               "is_inferred": True}]}
        claims = collect_claims(draft)
        assert [c["claim_id"] for c in claims] == ["F1", "T1"]
        assert claims[1]["text"] == "14:00: b" and claims[1]["declared_inferred"] is True
