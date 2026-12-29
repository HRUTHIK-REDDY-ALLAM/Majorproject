"""LangGraph shared state definition for the multi-agent system."""

from __future__ import annotations

from typing import Annotated, Any

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict, total=False):
    """Shared state passed between all agents in the investigation graph.

    Every node in the LangGraph workflow reads from and writes to this state.
    Everything in it is plain data (dicts, lists, strings, numbers), so a
    run can be inspected, stored and replayed.
    """

    # ── Case metadata ─────────────────────────────────────────
    case_id: str
    case_title: str
    case_description: str

    # ── Evidence ──────────────────────────────────────────────
    evidence_summary: str  # the case as text, each item with a reference
    # The same, in more detail, for the Investigator's first reading: it is
    # the one agent whose request has room for it. Optional.
    evidence_detail: str
    # reference -> {evidence_id, kind, time, text, reliability, ...}. Empty
    # when the evidence was supplied only as text (the benchmark does this).
    evidence_index: dict[str, dict[str, Any]]
    evidence_ids: list[str]
    evidence_count: int
    evidence_stats: dict[str, Any]
    # People seen in the footage: {label, appearance, first_seen, last_seen, video}
    people: list[dict[str, Any]]
    # Where each tracked person or badge was seen and when:
    # {entity, camera_id, start, end, ref}
    sightings: list[dict[str, Any]]
    topology: dict[str, Any] | None  # camera layout, if known

    # ── Hypotheses ────────────────────────────────────────────
    findings: list[dict[str, Any]]
    # {id, title, description, subject, status (leading | open | rejected),
    #  confidence, evidence_score, objection_penalty, rejection_reason,
    #  supporting: [{ref, strength, weight, why}], contradicting: [...]}
    hypotheses: list[dict[str, Any]]
    active_hypothesis_id: str | None
    leading_hypothesis: dict[str, Any] | None
    assessment: str
    gaps: list[str]

    # ── Trajectories ──────────────────────────────────────────
    trajectory_segments: list[dict[str, Any]]
    trajectory_summary: str
    gaps_found: int
    gaps_filled: int

    # ── Critic ────────────────────────────────────────────────
    critic_objections: list[dict[str, Any]]
    unresolved_objections: int
    critic_assessment: str
    # Every hypothesis the critic has attacked. Whatever leads has to have
    # faced the critic, but only once: one that regains the lead after a
    # rival fell is not reviewed a second time.
    reviewed_hypothesis_ids: list[str]

    # ── Report and audit ──────────────────────────────────────
    report_draft: dict[str, Any] | None
    verification_results: list[dict[str, Any]]
    verification_passed: bool
    verification_note: str
    report_final: dict[str, Any] | None

    # ── Control flow ──────────────────────────────────────────
    investigation_round: int  # critic reviews so far (each is one round)
    max_rounds: int
    current_phase: str  # the agent that runs next
    should_continue: bool
    error: str | None
    models_used: dict[str, str]  # agent -> model that actually answered

    # ── Message history (one entry per agent turn: the audit trail) ──
    messages: Annotated[list[BaseMessage], add_messages]
