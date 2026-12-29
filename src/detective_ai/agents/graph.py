"""LangGraph workflow definition for the multi-agent investigation.

    Orchestrator ──► Investigator ──► Orchestrator        propose hypotheses
         │
         ├──► Trajectory ──► Orchestrator                  observed vs inferred movement
         │
         ├──► Critic ──► Orchestrator                      attack the leading hypothesis
         │
         ├──► Investigator (rebuttal) ──► Orchestrator     rebut or concede; reject
         │         └── back to the Critic if a different hypothesis now leads
         │
         ├──► Reporter ──► Orchestrator                    write the report
         │
         ├──► Verifier ──► Orchestrator                    audit every claim
         │
         └──► Finalize ──► END                             assemble the final report

Every specialist hands back to the orchestrator, which keeps the
hypotheses (scores them, rejects the weak ones, names the leader) and
decides who works next. The critique-and-rebuttal loop is bounded by
`max_rounds`.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from langgraph.graph import END, StateGraph

from detective_ai import llm
from detective_ai.agents.critic import critic_node
from detective_ai.agents.investigator import investigator_node, rebuttal_node
from detective_ai.agents.orchestrator import orchestrator_node
from detective_ai.agents.reporter import finalize_node, reporter_node
from detective_ai.agents.state import AgentState
from detective_ai.agents.trajectory import trajectory_node
from detective_ai.agents.verifier import verifier_node

logger = logging.getLogger(__name__)

_SPECIALISTS = {
    "investigator": investigator_node,
    "trajectory": trajectory_node,
    "critic": critic_node,
    "rebuttal": rebuttal_node,
    "reporter": reporter_node,
    "verifier": verifier_node,
}

# progress(phase, round): called as each agent is about to start.
ProgressFn = Callable[[str, int], None]


def _route_from_orchestrator(state: AgentState) -> str:
    """The orchestrator has decided who is next; follow it."""
    phase = state.get("current_phase", "end")
    if not state.get("should_continue", True) or phase == "end":
        return "end"
    return phase if phase in _SPECIALISTS or phase == "finalize" else "end"


def build_investigation_graph() -> StateGraph:
    """Build the LangGraph investigation workflow (see the module docstring)."""
    graph = StateGraph(AgentState)
    graph.add_node("orchestrator", orchestrator_node)
    for name, node in _SPECIALISTS.items():
        graph.add_node(name, node)
    graph.add_node("finalize", finalize_node)

    graph.set_entry_point("orchestrator")
    graph.add_conditional_edges(
        "orchestrator",
        _route_from_orchestrator,
        {**{name: name for name in _SPECIALISTS}, "finalize": "finalize", "end": END},
    )
    for name in _SPECIALISTS:
        graph.add_edge(name, "orchestrator")
    graph.add_edge("finalize", END)
    return graph


def create_investigation_app():
    """Create a compiled LangGraph application ready to run."""
    app = build_investigation_graph().compile()
    logger.info("Investigation graph compiled successfully.")
    return app


def create_initial_state(
    case_id: str,
    case_title: str,
    case_description: str = "",
    evidence_summary: str = "",
    evidence_ids: list[str] | None = None,
    evidence_count: int = 0,
    max_rounds: int = 3,
    evidence_index: dict[str, dict] | None = None,
    sightings: list[dict] | None = None,
    topology: dict | None = None,
    people: list[dict] | None = None,
    evidence_stats: dict | None = None,
    evidence_detail: str = "",
) -> AgentState:
    """Create the initial state for a new investigation."""
    return AgentState(
        case_id=case_id,
        case_title=case_title,
        case_description=case_description,
        evidence_summary=evidence_summary,
        evidence_detail=evidence_detail,
        evidence_index=evidence_index or {},
        evidence_ids=evidence_ids or [],
        evidence_count=evidence_count,
        evidence_stats=evidence_stats or {},
        people=people or [],
        sightings=sightings or [],
        topology=topology,
        findings=[],
        hypotheses=[],
        active_hypothesis_id=None,
        leading_hypothesis=None,
        gaps=[],
        trajectory_segments=[],
        gaps_found=0,
        gaps_filled=0,
        critic_objections=[],
        unresolved_objections=0,
        reviewed_hypothesis_ids=[],
        report_draft=None,
        verification_passed=False,
        report_final=None,
        investigation_round=0,
        max_rounds=max(1, int(max_rounds)),
        current_phase="orchestrator",
        should_continue=True,
        error=None,
        models_used={},
        messages=[],
    )


def run_investigation_sync(
    case_id: str,
    case_title: str,
    case_description: str = "",
    evidence_summary: str = "",
    evidence_ids: list[str] | None = None,
    evidence_count: int = 0,
    max_rounds: int = 3,
    evidence_index: dict[str, dict] | None = None,
    sightings: list[dict] | None = None,
    topology: dict | None = None,
    people: list[dict] | None = None,
    evidence_stats: dict | None = None,
    on_progress: ProgressFn | None = None,
    evidence_detail: str = "",
) -> dict[str, Any]:
    """Run a complete investigation and return the final report.

    Args:
        evidence_summary: the case as text, each item with a reference.
        evidence_detail: the same in more detail, for the Investigator's
            first reading (optional; see `agents.common.INVESTIGATOR_EVIDENCE_TOKENS`).
        evidence_index: reference -> evidence item, so that citations can be
            checked and weighted by reliability. Optional: without it the
            agents can still cite, but citations are not validated.
        sightings: where each tracked person was seen and when, for the
            movement reconstruction.
        topology: camera layout (CameraTopology.to_dict()), if known.
        max_rounds: at most this many rounds of critique and rebuttal.
        on_progress: called with (agent about to run, rounds completed).

    Returns the report, or {"error": ...} if the investigation could not
    be completed.
    """
    if not llm.is_configured():
        return {"error": "No AI model is configured: set GROQ_API_KEY to run an investigation."}

    app = create_investigation_app()
    state = create_initial_state(
        case_id=case_id, case_title=case_title, case_description=case_description,
        evidence_summary=evidence_summary, evidence_ids=evidence_ids,
        evidence_count=evidence_count, max_rounds=max_rounds,
        evidence_index=evidence_index, sightings=sightings, topology=topology,
        people=people, evidence_stats=evidence_stats, evidence_detail=evidence_detail,
    )
    logger.info(f"Starting investigation: {case_title} (up to {max_rounds} critique round(s))")

    report: dict[str, Any] | None = None
    error: str | None = None
    try:
        # Each step is {node name: what that node changed}.
        for step in app.stream(state, config={"recursion_limit": 80}):
            for node_name, update in step.items():
                if not isinstance(update, dict):
                    continue
                if update.get("error"):
                    error = str(update["error"])
                if update.get("report_final"):
                    report = update["report_final"]
                if node_name == "orchestrator" and on_progress:
                    try:
                        on_progress(
                            str(update.get("current_phase") or ""),
                            int(state.get("investigation_round") or 0),
                        )
                    except Exception as e:  # progress display must not stop the run
                        logger.debug(f"Progress callback failed: {e}")
                if "investigation_round" in update:
                    state["investigation_round"] = update["investigation_round"]
                logger.info(f"[{node_name}] done; next: {update.get('current_phase', '')}")
    except llm.DailyQuotaError as e:
        logger.error(f"Investigation stopped: {e}")
        return {"error": f"rate_limit per day: {e}"}
    except Exception as e:
        logger.exception("Investigation graph error")
        return {"error": f"Pipeline execution error: {e}"}

    if report:
        return report
    return {"error": error or "Investigation did not produce a final report"}


async def run_investigation(
    case_id: str,
    case_title: str,
    case_description: str = "",
    evidence_summary: str = "",
    evidence_ids: list[str] | None = None,
    evidence_count: int = 0,
    max_rounds: int = 3,
    **kwargs: Any,
) -> dict[str, Any]:
    """`run_investigation_sync` for async callers. The model calls block, so
    the work runs in a thread and the event loop stays free."""
    return await asyncio.to_thread(
        run_investigation_sync,
        case_id=case_id, case_title=case_title, case_description=case_description,
        evidence_summary=evidence_summary, evidence_ids=evidence_ids,
        evidence_count=evidence_count, max_rounds=max_rounds, **kwargs,
    )
