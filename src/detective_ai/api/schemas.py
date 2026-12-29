"""API request/response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

# ── Request Schemas ───────────────────────────────────────────


class IngestVideoRequest(BaseModel):
    camera_id: str
    start_time: datetime
    case_id: str = ""
    fps: int = 2
    max_frames: int | None = None


class IngestLogsRequest(BaseModel):
    content: str
    format: str = "json"  # "json" or "csv"
    source: str = "badge_system"
    case_id: str = ""


class IngestStatementRequest(BaseModel):
    text: str
    source: str
    timestamp: datetime
    event_time: datetime | None = None
    reliability_score: float = 0.7
    case_id: str = ""


class InvestigateRequest(BaseModel):
    case_id: str = ""
    title: str = ""
    # What the investigation should establish, e.g. "Did anyone take
    # something from the shelf?". Optional: without it the agents work out
    # what happened in general.
    description: str = ""
    # Rounds of critique allowed (1-5). 0 = the configured default
    # (MAX_INVESTIGATION_ROUNDS).
    max_rounds: int = 0


class CounterfactualRequest(BaseModel):
    case_id: str
    # A reference as the report cites it, e.g. "V1-C3", "L2" or "W1".
    evidence_ref: str


class QARequest(BaseModel):
    question: str
    # The last few turns of the conversation, oldest first, each
    # {"question": ..., "answer": ...}: lets a follow-up such as "what did
    # he do next?" be understood.
    history: list[dict[str, Any]] = Field(default_factory=list)


# ── Response Schemas ──────────────────────────────────────────


class StatusResponse(BaseModel):
    status: str
    message: str
    data: dict[str, Any] | None = None


class CaseResponse(BaseModel):
    id: str
    title: str
    status: str
    phase: str
    current_round: int
    created_at: datetime | None = None


class EvidenceResponse(BaseModel):
    id: str
    type: str
    source: str
    timestamp: datetime | None = None
    confidence_score: float
    description: str


class ReportResponse(BaseModel):
    case_id: str
    report: dict[str, Any]
    metadata: dict[str, Any] = Field(default_factory=dict)
