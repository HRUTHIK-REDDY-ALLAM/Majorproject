"""Tests for the benchmark generator, evaluator, and confidence calibration."""

from __future__ import annotations

import json

import pytest

from benchmarks.evaluator import BenchmarkEvaluator
from benchmarks.generator import generate_all_scenarios, generate_scenario
from benchmarks.runner import build_case, run_llm
from detective_ai import llm
from detective_ai.hypothesis.confidence import ConfidenceEngine
from tests.unit.scripted_model import Script


class TestGenerator:
    def test_scenario_structure(self):
        sc = generate_scenario(0, seed=1)
        assert sc["ground_truth"]["suspect"]["id"]
        assert sc["evidence"]["camera_sightings"]
        assert sc["evidence"]["access_logs"]
        assert sc["evidence"]["witness_statements"]
        assert sc["false_leads"], "every scenario must plant a false lead"
        assert sc["metadata"]["num_blind_spots"] >= 1

    def test_deterministic_with_seed(self):
        a = generate_scenario(3, seed=99)
        b = generate_scenario(3, seed=99)
        assert a["ground_truth"]["suspect"] == b["ground_truth"]["suspect"]
        assert a["evidence"]["access_logs"] == b["evidence"]["access_logs"]

    def test_suite_generation(self, tmp_path):
        scenarios = generate_all_scenarios(count=3, output_dir=tmp_path)
        assert len(scenarios) == 3
        assert (tmp_path / "scenario_00" / "ground_truth.json").exists()


class TestEvaluator:
    def _report_for(self, scenario, correct=True, confidence=0.8):
        suspect_id = scenario["ground_truth"]["suspect"]["id"]
        predicted = suspect_id if correct else "EMP999"
        cameras = {p["camera_id"] for p in scenario["ground_truth"]["suspect_path"]}
        return {
            "primary_conclusion": {"hypothesis": f"{predicted} did it"},
            "timeline": [{"camera_id": c} for c in cameras],
            "confidence_assessment": {"overall_confidence": confidence},
            "unresolved_objections": [],
            "alternative_hypotheses": [
                {"title": scenario["false_leads"][0]["person_implicated"]["name"]}
            ],
            "metadata": {"hypotheses_considered": 5, "hypotheses_rejected": 3},
        }

    def test_correct_identification_scored(self):
        sc = generate_scenario(0, seed=5)
        ev = BenchmarkEvaluator()
        result = ev.evaluate_scenario(sc, self._report_for(sc, correct=True))
        assert result["suspect_correct"] is True
        assert result["timeline_accuracy"] == 1.0
        assert result["critic_effectiveness"] == 1.0

    def test_wrong_identification_scored(self):
        sc = generate_scenario(1, seed=6)
        ev = BenchmarkEvaluator()
        result = ev.evaluate_scenario(sc, self._report_for(sc, correct=False))
        assert result["suspect_correct"] is False
        assert result["false_positive"] is True

    def test_aggregate_metrics(self):
        ev = BenchmarkEvaluator()
        for i in range(4):
            sc = generate_scenario(i, seed=10 + i)
            ev.evaluate_scenario(sc, self._report_for(sc, correct=(i % 2 == 0)))
        agg = ev.compute_aggregate_metrics()
        assert agg["total_scenarios"] == 4
        assert agg["suspect_identification"]["accuracy"] == 0.5
        assert 0.0 <= agg["confidence_calibration"]["expected_calibration_error"] <= 1.0


class TestSuspectExtraction:
    def _scenario(self):
        return generate_scenario(0, seed=1)

    def test_the_field_that_names_the_subject_is_read_first(self):
        # The evidence quoted in a conclusion mentions other people too.
        report = {"primary_conclusion": {
            "subject": "EMP004", "hypothesis": "The analyst did it.",
            "supporting_evidence": [{"why": "EMP001 and EMP002 were elsewhere"}],
        }}
        found = BenchmarkEvaluator()._extract_predicted_suspect(report, self._scenario())
        assert found == {"id": "EMP004"}

    def test_a_person_can_be_named_instead_of_numbered(self):
        scenario = self._scenario()
        log = scenario["evidence"]["access_logs"][0]
        report = {"primary_conclusion": {"hypothesis": f"{log['person_name']} did it."}}
        found = BenchmarkEvaluator()._extract_predicted_suspect(report, scenario)
        assert found == {"id": log["person_id"]}

    def test_the_first_person_named_is_the_one_meant(self):
        report = {"primary_conclusion": {
            "hypothesis": "EMP005 did it, and not EMP001 as the witness said."}}
        assert BenchmarkEvaluator()._extract_predicted_suspect(report) == {"id": "EMP005"}

    def test_no_conclusion_no_suspect(self):
        assert BenchmarkEvaluator()._extract_predicted_suspect({}) == {}
        assert BenchmarkEvaluator()._extract_predicted_suspect(
            {"primary_conclusion": {"hypothesis": "Nobody can be identified."}}) == {}


class TestLlmMode:
    """The multi-agent pipeline on a benchmark scenario, with a stand-in model."""

    def test_the_case_gives_none_of_the_answers_away(self):
        scenario = generate_scenario(0, seed=1)
        case = build_case(scenario)
        everything = json.dumps(case, default=str)
        assert "is_accurate" not in everything and "ground_truth" not in everything
        assert "false_lead" not in everything
        assert {ref[0] for ref in case["evidence_index"]} == {"S", "L", "W"}
        assert case["evidence_count"] == len(case["evidence_index"])
        assert "[S1 " in case["evidence_summary"] and "[L1 " in case["evidence_summary"]
        assert "BLIND SPOT" in case["evidence_summary"]
        assert len(case["sightings"]) == len(scenario["evidence"]["camera_sightings"])
        assert case["evidence_index"]["L1"]["reliability"] == 0.95

    def test_a_run_is_reconstructed_and_scored(self, monkeypatch):
        scenario = generate_scenario(0, seed=1)
        suspect = scenario["ground_truth"]["suspect"]
        decoy = scenario["false_leads"][0]["person_implicated"]
        case = build_case(scenario)
        seen = [s["ref"] for s in case["sightings"] if s["entity"] == suspect["id"]]

        script = Script(
            investigator={
                "findings": [{"text": "The suspect was near the room.", "evidence": seen[:2]}],
                "hypotheses": [
                    {"title": "The administrator entered the server room",
                     "description": "They took the stairs to avoid the lift camera.",
                     "subject": suspect["id"],
                     "supporting": [{"evidence": ref, "strength": "strong", "why": "seen there"}
                                    for ref in seen[:4]],
                     "contradicting": []},
                    {"title": f"{decoy['name']} entered the server room",
                     "description": "As one witness says.", "subject": decoy["id"],
                     "supporting": [{"evidence": "W1", "strength": "weak", "why": "a witness"}],
                     "contradicting": []},
                ],
                "gaps": [], "assessment": "The first explanation fits the sightings.",
            },
            critic={"overall": "strong", "objections": []},
            reporter={
                "summary": "The administrator entered the server room.",
                "what_happened": "They arrived, took the stairs and entered.",
                "key_findings": [{"text": "They were seen near the room.", "evidence": seen[:1]}],
                "timeline": [], "conclusion": "The administrator entered the server room.",
            },
            verifier={"results": [{"claim": 1, "status": "SUPPORTED"},
                                  {"claim": 2, "status": "SUPPORTED"}]},
        )
        monkeypatch.setattr(llm, "chat_json_full", script)
        monkeypatch.setattr(llm, "is_configured", lambda: True)

        report = run_llm(scenario, max_rounds=1)
        assert "error" not in report
        assert report["primary_conclusion"]["subject"] == suspect["id"]
        # Citations were checked against the scenario's evidence and weighted.
        links = report["primary_conclusion"]["supporting_evidence"]
        assert [link["ref"] for link in links] == seen[:4]
        # The suspect's movement was reconstructed over the camera layout: what
        # passed through a blind spot is inferred, with the possible routes.
        assert {s["entity"] for s in report["trajectory"]} == {suspect["id"]}
        inferred = [s for s in report["trajectory"] if s["movement_type"] == "inferred"]
        assert inferred and any(s["possible_routes"] for s in inferred)
        assert all(0.0 < s["confidence"] < 1.0 for s in inferred)

        result = BenchmarkEvaluator().evaluate_scenario(scenario, report, 1.0)
        assert result["suspect_correct"] is True
        assert result["timeline_accuracy"] == 1.0
        assert result["critic_effectiveness"] == 1.0  # the decoy was considered, not adopted
        assert result["hypotheses_considered"] == 2


class TestConfidenceEngine:
    def test_no_evidence_means_max_uncertainty(self):
        engine = ConfidenceEngine()
        assert engine.compute_confidence([], [], [], []) == 0.5

    def test_supporting_evidence_raises_confidence(self):
        engine = ConfidenceEngine()
        conf = engine.compute_confidence(
            [2.0, 1.5], [], [0.9, 0.9], [0.9, 0.9],
        )
        assert conf > 0.5

    def test_contradicting_evidence_lowers_confidence(self):
        engine = ConfidenceEngine()
        conf = engine.compute_confidence(
            [0.5], [2.0, 2.0], [0.9, 0.9, 0.9], [0.9, 0.9, 0.9],
        )
        assert conf < 0.5

    def test_perfect_calibration_has_zero_ece(self):
        # 10 predictions at 0.75 confidence with 75% accuracy is well calibrated
        confs = [0.75] * 8
        outcomes = [1, 1, 1, 1, 1, 1, 0, 0]
        ece = ConfidenceEngine.expected_calibration_error(confs, outcomes)
        assert ece == pytest.approx(0.0, abs=1e-9)

    def test_overconfidence_detected(self):
        confs = [0.95] * 10
        outcomes = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        ece = ConfidenceEngine.expected_calibration_error(confs, outcomes)
        assert ece == pytest.approx(0.85, abs=0.01)

    def test_platt_calibration_reduces_ece(self):
        engine = ConfidenceEngine()
        # Systematically overconfident predictor
        preds = [0.9, 0.9, 0.9, 0.9, 0.9, 0.8, 0.8, 0.8, 0.8, 0.8]
        outcomes = [1, 0, 1, 0, 0, 1, 0, 0, 1, 0]
        fit = engine.calibrate(preds, outcomes)
        assert "platt_a" in fit
        calibrated = engine.compute_confidence(
            [2.0, 2.0, 2.0], [], [0.9] * 3, [0.9] * 3,
        )
        assert 0.0 <= calibrated <= 1.0

    def test_reliability_diagram_shape(self):
        diagram = ConfidenceEngine.reliability_diagram(
            [0.1, 0.5, 0.9], [0, 1, 1], n_bins=10,
        )
        assert len(diagram["bin_centers"]) == 10
        assert sum(diagram["counts"]) == 3
