"""What every agent shares: the case as it is put to a model, and the call."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage

from detective_ai import llm
from detective_ai.agents.state import AgentState

logger = logging.getLogger(__name__)

_PROMPTS = Path(__file__).parent / "prompts"
_DEFAULT_RELIABILITY = 0.7
# References as the evidence digest writes them: V1, V1-C12, L3, W2, E1
# (and S4, a camera sighting, in the benchmark's cases).
_REF_RE = re.compile(r"\b(?:V\d+(?:-[CPS]\d+)?|[LWES]\d+)\b", re.IGNORECASE)


@lru_cache(maxsize=16)
def load_prompt(name: str) -> str:
    return (_PROMPTS / f"{name}.md").read_text(encoding="utf-8").strip()


# ── The prompt, and keeping it inside one request ─────────────────────────────

# How much of a request the evidence digest may take. The rest is for the
# rules, the agent's task and what the investigation has produced so far.
EVIDENCE_TOKENS = 3000
# The Investigator's first reading needs no room for hypotheses or
# objections (there are none yet), so it can be shown more of the case.
INVESTIGATOR_EVIDENCE_TOKENS = 5000
# The evidence is never cut below this many characters to make room.
_EVIDENCE_FLOOR = 2500
_CUT_NOTE = "\n[shortened here: the rest did not fit in one request]"


@dataclass
class Part:
    """One section of an agent's task.

    A model's request has a fixed size (see `llm.PROMPT_TOKEN_LIMIT`), and
    a big case can produce more than fits. Sections are listed most
    important first; when the prompt is too long they are shortened from
    the last one backwards, each down to `least` characters (0: it may be
    left out; None: it is never shortened).
    """

    text: str
    least: int | None = None


def shorten(text: str, limit: int) -> str:
    """`text` in at most `limit` characters, cut at a line break where
    there is one, and saying that it was cut."""
    if len(text) <= limit:
        return text
    room = limit - len(_CUT_NOTE)
    if room <= 0:
        return ""
    cut = text[:room]
    line = cut.rfind("\n")
    if line > room * 0.6:
        cut = cut[:line]
    return cut.rstrip() + _CUT_NOTE


def _case_head(state: AgentState) -> str:
    description = (state.get("case_description") or "").strip()
    return "\n\n".join([
        load_prompt("shared"),
        "## The case\n"
        f"Title: {state.get('case_title') or 'Untitled case'}\n"
        f"What the investigator wants to know: {description or '(not stated)'}",
    ])


def case_context(state: AgentState) -> str:
    """The rules, the case and its evidence: the opening of every agent's
    prompt.

    It is built identically for the agents that read the whole case and
    placed first, with the agent's own task after it. A model that caches
    prompt prefixes then reads the evidence once, not once per agent.
    """
    return _case_head(state) + "\n\n## The evidence\n" + (
        state.get("evidence_summary") or "No evidence available."
    )


def cited_refs(state: AgentState) -> list[str]:
    """Every reference the investigation has cited so far, in the order the
    evidence lists them."""
    cited: set[str] = set()
    for hypothesis in state.get("hypotheses") or []:
        for side in ("supporting", "contradicting"):
            cited.update(str(link.get("ref")) for link in hypothesis.get(side) or [])
    for finding in state.get("findings") or []:
        cited.update(finding.get("evidence") or [])
    for objection in state.get("critic_objections") or []:
        cited.update(objection.get("evidence") or [])
        cited.update(objection.get("resolution_evidence") or [])
    for segment in state.get("trajectory_segments") or []:
        cited.update(segment.get("evidence") or [])
    return [ref for ref in (state.get("evidence_index") or {}) if ref in cited]


def cited_evidence(state: AgentState, per_item: int = 380) -> str:
    """The evidence the investigation rests on, each item in full.

    This is what the Reporter is given in place of the whole case: a
    report is written from what the investigation established, and leaving
    out what nobody cited leaves room in the request for the conclusion,
    the objections and the movement it has to write up.
    """
    index = state.get("evidence_index") or {}
    refs = cited_refs(state)
    if not index or not refs:
        return state.get("evidence_summary") or "No evidence available."
    lines = [
        evidence_text(state, ref, 320)
        for ref, item in index.items() if item.get("kind") == "video"
    ]
    people = state.get("people") or []
    if people:
        lines.append("People seen (labelled from appearance; a label is not an identity):")
        lines.extend(
            f"- {p.get('video')}/{p.get('label')}: {p.get('appearance') or 'no description'}; "
            f"seen {p.get('first_seen')} to {p.get('last_seen')}"
            for p in people[:12]
        )
    lines.append("Evidence the investigation cites:")
    lines.extend(
        evidence_text(state, ref, per_item)
        for ref in refs if index[ref].get("kind") != "video"
    )
    return "\n".join(lines)


def compose(head: str, evidence: str, parts: list[Part],
            limit: int | None = None) -> tuple[str, str, bool]:
    """The system and user messages of a request that fits in `limit`
    tokens, and whether anything had to be shortened to make it fit.

    The task is shortened first, from its last section backwards; the
    evidence only if that was not enough.
    """
    limit = limit or llm.PROMPT_TOKEN_LIMIT
    texts = [part.text for part in parts]

    def system() -> str:
        return head + "\n\n## The evidence\n" + evidence

    def over() -> int:
        return llm.prompt_tokens(system(), "\n\n".join(t for t in texts if t)) - limit

    if over() <= 0:
        return system(), "\n\n".join(texts), False

    def trimmed(text: str, excess: int, least: int) -> str:
        """`text` with about `excess` tokens taken off its end. How many
        characters that is depends on the text: evidence full of times and
        references is nearly twice as dense in tokens as prose."""
        density = llm.estimate_tokens(text) / max(1, len(text))
        target = max(least, len(text) - int(excess / density * 1.05) - len(_CUT_NOTE) - 20)
        return shorten(text, target) if target > 0 else ""

    for position in range(len(parts) - 1, -1, -1):
        least = parts[position].least
        if least is None:
            continue
        for _ in range(4):
            excess = over()
            if excess <= 0 or len(texts[position]) <= least:
                break
            texts[position] = trimmed(texts[position], excess, least)
        if over() <= 0:
            break
    for _ in range(6):
        excess = over()
        if excess <= 0 or len(evidence) <= _EVIDENCE_FLOOR:
            break
        evidence = trimmed(evidence, excess, _EVIDENCE_FLOOR)
    return system(), "\n\n".join(t for t in texts if t), True


def ask(
    state: AgentState,
    agent: str,
    role: str,
    task: str | list[Part],
    *,
    evidence: str = "all",
    max_tokens: int = 2200,
    expect_output: int = 900,
    patience: float = 30.0,
    reasoning_effort: str = "low",
) -> tuple[dict | None, str]:
    """Put a task to a model on the case. Returns (reply, model used).

    Args:
        task: the task as one text, or as sections (most important first)
            that may be shortened if the prompt would not fit one request.
        evidence: "all" for the whole case as it was digested, "detail" for
            the fuller digest where one was supplied, "cited" for only what
            the investigation has cited so far.

    A None reply means no model for this role could answer: the agent
    carries on with what it has rather than stopping the investigation.
    """
    parts = [Part(task)] if isinstance(task, str) else list(task)
    if evidence == "cited":
        shown = cited_evidence(state)
    else:
        shown = (evidence == "detail" and state.get("evidence_detail")) or (
            state.get("evidence_summary") or "No evidence available."
        )
    system, user, shortened = compose(_case_head(state), shown, parts)
    if shortened:
        logger.warning(
            f"{agent} agent: the case is larger than one request can carry "
            f"({llm.PROMPT_TOKEN_LIMIT} tokens); the prompt was shortened to fit."
        )
    result = llm.chat_json_full(
        system, user, role=role, max_tokens=max_tokens,
        expect_output=expect_output, patience=patience,
        reasoning_effort=reasoning_effort, temperature=0.1,
        what=f"{agent} agent",
    )
    if result.data is None:
        logger.warning(f"{agent} agent: no usable reply from any model.")
    return result.data, result.model


# ── References ────────────────────────────────────────────────────────────────


def known_refs(state: AgentState) -> set[str]:
    return set((state.get("evidence_index") or {}).keys())


def clean_refs(state: AgentState, values: Any) -> list[str]:
    """The references among `values` that exist in this case, in order.

    When the case was supplied as text only (no index), there is nothing to
    check a reference against: anything shaped like one is kept.
    """
    if values is None:
        return []
    if isinstance(values, str):
        values = _REF_RE.findall(values) or [values]
    index = state.get("evidence_index") or {}
    upper = {key.upper(): key for key in index}
    out: list[str] = []
    for value in values:
        text = str(value or "").strip().strip("[]()")
        if not text:
            continue
        if index:
            key = upper.get(text.upper().replace(" ", ""))
            if key is None and "-" not in text and text.upper().startswith("C"):
                # "C3" in a case with a single video.
                videos = {k.split("-")[0] for k in index if k.startswith("V") and "-" in k}
                if len(videos) == 1:
                    key = upper.get(f"{next(iter(videos))}-{text}".upper())
            if key is None:
                continue
            text = key
        if text not in out:
            out.append(text)
    return out


def reliability_of(state: AgentState, ref: str) -> float:
    item = (state.get("evidence_index") or {}).get(ref)
    if not item:
        return _DEFAULT_RELIABILITY
    try:
        return float(item.get("reliability", _DEFAULT_RELIABILITY))
    except (TypeError, ValueError):
        return _DEFAULT_RELIABILITY


def evidence_text(state: AgentState, ref: str, limit: int = 420) -> str:
    item = (state.get("evidence_index") or {}).get(ref)
    if not item:
        return ""
    when = f"{item.get('time')} " if item.get("time") else ""
    note = "" if item.get("observed", True) else "(detector only) "
    return f"[{ref} {when.strip()}] {note}{str(item.get('text') or '')[:limit]}"


# ── Small helpers ─────────────────────────────────────────────────────────────


def text_of(value: Any, limit: int = 600) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        value = "; ".join(str(v) for v in value if v)
    return " ".join(str(value).split())[:limit]


def as_list(value: Any) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def turn(agent: str, summary: str, detail: Any = None) -> AIMessage:
    """One entry in the investigation's message log: who did what."""
    content = f"[{agent}] {summary}"
    if detail is not None:
        content += "\n" + json.dumps(detail, default=str)[:4000]
    return AIMessage(content=content, name=agent)


def hypothesis_brief(hypothesis: dict, with_evidence: bool | str = True) -> dict:
    """A hypothesis as it is shown to another agent: no internal weights.

    `with_evidence`: True for each piece of evidence with the reason it
    bears on the hypothesis; "refs" for just the references and their
    strength (for hypotheses that are context, not the subject); False for
    none.
    """
    brief = {
        "id": hypothesis.get("id"),
        "title": hypothesis.get("title"),
        "description": text_of(hypothesis.get("description"), 500 if with_evidence is True else 260),
        "subject": hypothesis.get("subject") or "",
        "status": hypothesis.get("status"),
        "confidence_now": hypothesis.get("confidence"),
    }
    if with_evidence == "refs":
        for side in ("supporting", "contradicting"):
            brief[side] = [
                f"{link.get('ref')} ({link.get('strength')})"
                for link in hypothesis.get(side) or []
            ]
    elif with_evidence:
        for side in ("supporting", "contradicting"):
            brief[side] = [
                {"evidence": link.get("ref"), "strength": link.get("strength"),
                 "why": text_of(link.get("why"), 170)}
                for link in hypothesis.get(side) or []
            ]
    if hypothesis.get("rejection_reason"):
        brief["rejection_reason"] = text_of(hypothesis["rejection_reason"], 300)
    return brief
