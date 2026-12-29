"""Benchmark runner: executes Detective AI over the synthetic scenario suite
and reports quantitative accuracy, calibration, and critic-effectiveness metrics.

Modes:
    offline — deterministic rule-based pipeline (no API calls; used in CI)
    llm     — full LangGraph multi-agent pipeline via Groq
    auto    — llm if GROQ_API_KEY is set, otherwise offline

Usage:
    python -m benchmarks.runner --mode offline --count 10
    python -m benchmarks.runner --mode llm --count 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from benchmarks.evaluator import BenchmarkEvaluator
from benchmarks.generator import generate_all_scenarios

logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"


# ── Evidence formatting (ground truth is NEVER included) ─────────────────────


def _when(timestamp: Any) -> str:
    return str(timestamp).replace("T", " ")


def build_case(scenario: dict[str, Any], max_items: int = 60) -> dict[str, Any]:
    """A scenario's evidence, as the investigation takes it.

    Every item gets a short reference (S = camera sighting, L = access-log
    entry, W = witness statement) which the agents cite. Returns the
    keyword arguments for `run_investigation`:

    * evidence_summary: the evidence as text, each item with its reference;
    * evidence_index: what each reference is and how reliable its source
      is, so that citations are checked and weighted;
    * sightings: where each person was seen and when, from which movement
      is reconstructed;
    * topology: the camera layout, so that a move through a blind spot is
      inferred with possible routes rather than left unexplained.

    Only what an investigator would have is used: neither the ground truth
    nor the generator's note of which witnesses are accurate.
    """
    evidence = scenario["evidence"]
    index: dict[str, dict[str, Any]] = {}
    sightings: list[dict[str, Any]] = []

    lines = ["## Camera sightings (person ids were assigned by re-identification)"]
    for number, s in enumerate(evidence["camera_sightings"][:max_items], start=1):
        ref = f"S{number}"
        text = f"{s['camera_id']}: person {s['person_id']}, {s['description']}"
        index[ref] = {
            "ref": ref, "evidence_id": ref, "kind": "camera_sighting",
            "time": _when(s["timestamp"]), "text": text, "source": s["camera_id"],
            "reliability": float(s.get("detection_confidence") or 0.8), "observed": True,
        }
        sightings.append({
            "entity": s["person_id"], "camera_id": s["camera_id"],
            "start": s["timestamp"], "end": None, "ref": ref,
            "confidence": float(s.get("detection_confidence") or 0.8),
        })
        lines.append(
            f"- [{ref} {_when(s['timestamp'])}] {text} "
            f"(detection confidence {s['detection_confidence']})"
        )

    lines.append("\n## Access-control log")
    for number, log in enumerate(evidence["access_logs"][:max_items], start=1):
        ref = f"L{number}"
        text = f"{log['person_name']} ({log['person_id']}): {log['action']} at {log['location']}"
        index[ref] = {
            "ref": ref, "evidence_id": ref, "kind": "access_log",
            "time": _when(log["timestamp"]), "text": text, "source": "access control",
            "reliability": 0.95, "observed": True,
        }
        lines.append(f"- [{ref} {_when(log['timestamp'])}] {text}")

    lines.append("\n## Witness statements")
    for number, st in enumerate(evidence["witness_statements"], start=1):
        ref = f"W{number}"
        reliability = float(st.get("reliability_score") or 0.7)
        index[ref] = {
            "ref": ref, "evidence_id": ref, "kind": "witness_statement",
            "time": _when(st.get("event_time") or st.get("timestamp") or ""),
            "text": st["text"], "source": st["source"],
            "reliability": reliability, "observed": True,
        }
        lines.append(
            f"- [{ref}] {st['source']} (assessed reliability {reliability:.0%}): "
            f"\"{st['text']}\""
        )

    lines.append("\n## Camera layout (not evidence: how the cameras connect)")
    for conn in scenario["topology"]["connections"]:
        blind = " through a BLIND SPOT no camera covers" if conn.get("via_blind_spot") else ""
        lines.append(f"- {conn['from']} to {conn['to']}: about {conn['travel_time']}s{blind}")

    return {
        "evidence_summary": "\n".join(lines),
        "evidence_index": index,
        "evidence_count": len(index),
        "sightings": sightings,
        "topology": scenario["topology"],
        "evidence_stats": {
            "camera_sightings": len(sightings),
            "access_log_entries": min(len(evidence["access_logs"]), max_items),
            "witness_statements": len(evidence["witness_statements"]),
        },
    }


def build_evidence_summary(scenario: dict[str, Any], max_items: int = 60) -> str:
    """The scenario's evidence as text (see `build_case`)."""
    return str(build_case(scenario, max_items)["evidence_summary"])


# ── Pipeline execution ────────────────────────────────────────────────────────


def run_offline(scenario: dict[str, Any]) -> dict[str, Any]:
    from detective_ai.pipeline.offline import OfflineInvestigationPipeline

    pipeline = OfflineInvestigationPipeline(scenario["topology"])
    return pipeline.investigate(
        case_id=scenario["id"],
        case_title=scenario["title"],
        case_description=scenario["description"],
        camera_sightings=scenario["evidence"]["camera_sightings"],
        access_logs=scenario["evidence"]["access_logs"],
        witness_statements=scenario["evidence"]["witness_statements"],
    )


def run_llm(scenario: dict[str, Any], max_rounds: int = 3) -> dict[str, Any]:
    from detective_ai.agents.graph import run_investigation

    return asyncio.run(
        run_investigation(
            case_id=scenario["id"],
            case_title=scenario["title"],
            case_description=scenario["description"],
            max_rounds=max_rounds,
            **build_case(scenario),
        )
    )


# ── Optional MLflow tracking ──────────────────────────────────────────────────


def _log_to_mlflow(mode: str, aggregate: dict[str, Any], results_path: Path) -> None:
    try:
        import mlflow
    except ImportError:
        logger.info("MLflow not installed — skipping experiment tracking "
                    "(pip install 'detective-ai[tracking]').")
        return
    mlflow.set_experiment("detective-ai-benchmark")
    with mlflow.start_run(run_name=f"{mode}-{datetime.now():%Y%m%d-%H%M%S}"):
        mlflow.log_param("mode", mode)
        mlflow.log_param("total_scenarios", aggregate["total_scenarios"])
        mlflow.log_metric("suspect_accuracy", aggregate["suspect_identification"]["accuracy"])
        mlflow.log_metric("timeline_accuracy_mean", aggregate["timeline_accuracy"]["mean"])
        mlflow.log_metric("ece", aggregate["confidence_calibration"]["expected_calibration_error"])
        mlflow.log_metric("critic_effectiveness", aggregate["critic_effectiveness"]["mean"])
        mlflow.log_metric("mean_resolution_seconds", aggregate["resolution_time"]["mean_seconds"])
        mlflow.log_artifact(str(results_path))
    logger.info("Benchmark metrics logged to MLflow.")


# ── Main ──────────────────────────────────────────────────────────────────────


def run_benchmark(
    mode: str = "offline",
    count: int = 10,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run the benchmark suite and return aggregate metrics."""
    scenarios = generate_all_scenarios(count=count)
    evaluator = BenchmarkEvaluator()

    print(f"\n{'=' * 70}")
    print(f"Detective AI Benchmark :: mode={mode}, {len(scenarios)} scenarios")
    print(f"{'=' * 70}")

    for scenario in scenarios:
        start = time.perf_counter()
        try:
            if mode == "llm":
                report = run_llm(scenario)
            else:
                report = run_offline(scenario)
        except Exception as e:
            logger.error(f"{scenario['id']} failed: {e}")
            report = {"error": str(e)}
        elapsed = time.perf_counter() - start

        result = evaluator.evaluate_scenario(scenario, report, elapsed)
        status = "[OK]  " if result["suspect_correct"] else "[MISS]"
        print(
            f"  {status} {result['scenario_id']}: "
            f"predicted={result['suspect_predicted']} "
            f"actual={result['suspect_actual']} "
            f"timeline={result['timeline_accuracy']:.2f} "
            f"conf={result['reported_confidence']:.2f} "
            f"critic={result['critic_effectiveness']:.2f} "
            f"({elapsed:.1f}s)"
        )

    aggregate = evaluator.compute_aggregate_metrics()

    # Post-hoc calibration fit (Platt scaling) from this run's outcomes
    calibration_fit = evaluator.confidence_engine.auto_calibrate() or {}

    print(f"\n{'-' * 70}")
    print("Aggregate metrics:")
    print(f"  Suspect identification accuracy : "
          f"{aggregate['suspect_identification']['accuracy']:.1%}")
    print(f"  Timeline reconstruction (IoU)   : "
          f"{aggregate['timeline_accuracy']['mean']:.3f} "
          f"± {aggregate['timeline_accuracy']['std']:.3f}")
    print(f"  Expected Calibration Error      : "
          f"{aggregate['confidence_calibration']['expected_calibration_error']:.4f}")
    print(f"  Critic effectiveness            : "
          f"{aggregate['critic_effectiveness']['mean']:.1%}")
    print(f"  Mean time-to-resolution         : "
          f"{aggregate['resolution_time']['mean_seconds']:.1f}s")
    print(f"{'-' * 70}\n")

    output_path = output_path or (
        RESULTS_DIR / f"benchmark_{mode}_{datetime.now():%Y%m%d_%H%M%S}.json"
    )
    evaluator.save_results(output_path)
    if calibration_fit:
        with open(output_path) as f:
            data = json.load(f)
        data["calibration_fit"] = calibration_fit
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2, default=str)
    print(f"Results saved to {output_path}")

    _log_to_mlflow(mode, aggregate, output_path)
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Detective AI benchmark suite")
    parser.add_argument("--mode", choices=["offline", "llm", "auto"], default="offline")
    parser.add_argument("--count", type=int, default=10, help="Number of scenarios")
    parser.add_argument("--output", type=str, default=None, help="Results JSON path")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)

    mode = args.mode
    if mode == "auto":
        from detective_ai.config import settings

        mode = "llm" if settings.groq_api_key else "offline"

    run_benchmark(
        mode=mode,
        count=args.count,
        output_path=Path(args.output) if args.output else None,
    )


if __name__ == "__main__":
    main()
