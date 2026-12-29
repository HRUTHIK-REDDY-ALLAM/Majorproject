"""Tests for keeping every request inside what one request can carry.

Groq's free tier refuses a prompt larger than a model's per-minute input
allowance outright, however long one waits. A big case (many clips, a long
exchange with the Critic) must therefore be put to the models in prompts
that are sized, not just built.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from detective_ai import llm, qa
from detective_ai.agents import common
from detective_ai.agents.common import Part, compose, shorten
from detective_ai.agents.graph import run_investigation_sync
from detective_ai.agents.investigator import _one_side_each
from detective_ai.agents.verifier import _audit_requests
from detective_ai.ingestion import video_understanding as vu
from detective_ai.storage import case_context as cc
from detective_ai.storage.case_context import CaseEvidence
from tests.unit.scripted_model import Script

LIMIT = llm.PROMPT_TOKEN_LIMIT


# ── How big a text is ─────────────────────────────────────────────────────────


def _text(letters=0, digits=0, punctuation=0, spaces=0) -> str:
    return "a" * letters + "7" * digits + "," * punctuation + " " * spaces


class TestTokenEstimate:
    # (letters, digits, punctuation, spaces) of four real prompts, and the
    # number of tokens the API counted for each.
    MEASURED = [
        ("benchmark evidence", (2617, 759, 533, 632), 1631),
        ("video evidence digest", (3930, 557, 509, 1004), 1771),
        ("JSON of objections", (4204, 206, 548, 1042), 1547),
        ("prose", (4405, 44, 517, 1034), 1418),
    ]

    @pytest.mark.parametrize("name,makeup,counted", MEASURED)
    def test_agrees_with_what_the_api_counted_and_never_falls_short(
        self, name, makeup, counted
    ):
        estimate = llm.estimate_tokens(_text(*makeup))
        assert counted <= estimate <= counted * 1.07, name

    def test_digits_cost_far_more_than_letters_and_spaces_nothing(self):
        assert llm.estimate_tokens("7" * 400) > 3 * llm.estimate_tokens("a" * 400)
        assert llm.estimate_tokens("a" * 400 + " " * 400) == llm.estimate_tokens("a" * 400)

    def test_a_request_is_its_two_messages_and_the_format(self):
        both = llm.estimate_tokens("s" * 300, "u" * 300)
        assert llm.prompt_tokens("s" * 300, "u" * 300) == both + llm._MESSAGE_OVERHEAD
        assert llm.estimate_tokens("", None) == 8


# ── Fitting a prompt ──────────────────────────────────────────────────────────


class TestCompose:
    HEAD = "The rules."

    def test_what_fits_is_left_alone(self):
        system, user, shortened = compose(self.HEAD, "evidence", [Part("task"), Part("more", 0)])
        assert shortened is False
        assert system == "The rules.\n\n## The evidence\nevidence"
        assert user == "task\n\nmore"

    def test_the_last_sections_are_shortened_first(self):
        parts = [Part("TASK " * 20), Part("leading " * 600, least=900),
                 Part("others " * 600, least=300), Part("gaps " * 600, least=0)]
        system, user, shortened = compose(self.HEAD, "evidence", parts, limit=2000)
        assert shortened is True
        assert llm.prompt_tokens(system, user) <= 2000
        assert user.startswith("TASK " * 20)  # a part with no `least` is never cut
        assert "gaps" not in user  # the last one went first, entirely
        assert user.count("others") < 600
        assert system.endswith("evidence")  # the evidence was not touched

    def test_a_shortened_section_says_so_and_ends_on_a_whole_line(self):
        text = "\n".join(f"- line {n} of the section" for n in range(200))
        cut = shorten(text, 1000)
        assert len(cut) <= 1000
        assert cut.endswith("[shortened here: the rest did not fit in one request]")
        assert cut.split("\n")[-2].startswith("- line ")
        assert shorten("short", 1000) == "short"
        assert shorten(text, 10) == ""

    def test_the_evidence_is_cut_only_when_the_task_cannot_give_more(self):
        evidence = "\n".join(f"[V1-C{n} 14:{n % 60:02d}:00] something happens" for n in range(900))
        parts = [Part("TASK " * 20), Part("extra " * 50, least=0)]
        system, user, shortened = compose(self.HEAD, evidence, parts, limit=3000)
        assert shortened is True
        assert llm.prompt_tokens(system, user) <= 3000
        assert user == "TASK " * 20  # everything that could be dropped was
        assert "[V1-C0 14:00:00]" in system and "[V1-C899 " not in system
        assert "[shortened here" in system

    def test_the_evidence_is_never_cut_to_nothing(self):
        evidence = "evidence line\n" * 2000
        system, _, _ = compose(self.HEAD, evidence, [Part("task")], limit=300)
        assert len(system) >= common._EVIDENCE_FLOOR


class TestOneSideEach:
    def _link(self, ref, weight):
        return {"ref": ref, "weight": weight}

    def test_evidence_listed_on_both_sides_stays_where_it_weighs_more(self):
        supporting = [self._link("V1-C1", 0.85), self._link("V1-C2", 0.26), self._link("L1", 0.5)]
        contradicting = [self._link("V1-C1", 0.26), self._link("V1-C2", 0.85),
                         self._link("W1", 0.4)]
        kept_for, kept_against = _one_side_each(supporting, contradicting)
        assert [link["ref"] for link in kept_for] == ["V1-C1", "L1"]
        assert [link["ref"] for link in kept_against] == ["V1-C2", "W1"]

    def test_evidence_that_cuts_both_ways_equally_counts_for_neither(self):
        kept_for, kept_against = _one_side_each(
            [self._link("V1-C1", 0.5)], [self._link("V1-C1", 0.5)])
        assert kept_for == [] and kept_against == []


# ── A whole investigation of a case too big for one request ───────────────────

START = datetime(2026, 11, 10, 8, 0, 0)


def _big_case(clips=70):
    """A long recording: far more evidence than one request can carry."""
    index = {"V1": {"ref": "V1", "kind": "video", "time": "2026-11-10 08:00:00",
                    "text": "A day at the loading bay. " * 12, "reliability": 0.9}}
    lines = ["## Video V1: camera BAY"]
    for n in range(1, clips + 1):
        start = START + timedelta(minutes=7 * n)
        span = f"{start:%H:%M:%S}-{start + timedelta(seconds=40):%H:%M:%S}"
        text = (f"P{n % 4 + 1} (blue overalls, white helmet) wheels pallet {n} from the "
                f"shutter to bay {n % 6 + 1}, scans it at 0{n % 9}:1{n % 6}:2{n % 7} and "
                f"signs sheet {1000 + n}. ") * 3
        index[f"V1-C{n}"] = {"ref": f"V1-C{n}", "kind": "video_clip", "time": span,
                             "text": text[:500], "reliability": 0.85, "observed": True}
        lines.append(f"- [V1-C{n} {span}] {text}")
    for n in range(1, 31):
        when = START + timedelta(minutes=11 * n)
        text = f"Worker {n} (EMP{n:03d}): entry at Bay door {n % 4}"
        index[f"L{n}"] = {"ref": f"L{n}", "kind": "access_log", "time": f"{when:%Y-%m-%d %H:%M:%S}",
                          "text": text, "reliability": 0.95}
        lines.append(f"- [L{n} {when:%Y-%m-%d %H:%M:%S}] {text}")
    return "\n".join(lines), index


def _wordy_script() -> Script:
    """Every agent says as much as it is allowed to."""
    refs = [f"V1-C{n}" for n in range(1, 13)]
    long = "which matters because of what the footage of that moment shows in detail " * 6
    hypotheses = [
        {"title": f"Explanation {n}: " + "a pallet was moved to the wrong bay " * 3,
         "description": long, "subject": f"P{n}",
         "supporting": [{"evidence": ref, "strength": "strong", "why": long}
                        for ref in refs[n:n + 6]],
         "contradicting": [{"evidence": f"L{n + k}", "strength": "moderate", "why": long}
                           for k in range(1, 4)]}
        for n in range(1, 5)
    ]
    objections = [
        {"severity": "MAJOR", "target_claim": long, "objection": long,
         "alternative_explanation": long, "evidence": refs[n:n + 3], "would_resolve": long}
        for n in range(5)
    ]
    return Script(
        investigator={
            "findings": [{"text": long, "evidence": refs[n:n + 2]} for n in range(8)],
            "hypotheses": hypotheses, "gaps": [long] * 6, "assessment": long,
        },
        critic={"overall": "weak", "objections": objections,
                "alternatives": [{"id": f"H{n}", "verdict": "keep", "why": long}
                                 for n in range(2, 5)]},
        rebuttal={"responses": [{"objection": n, "outcome": "conceded", "response": long}
                                for n in range(1, 6)], "leading": "H1", "rejected": []},
        reporter={
            "summary": long, "what_happened": long * 4, "conclusion": long,
            "key_findings": [{"text": long, "evidence": refs[n:n + 5]} for n in range(8)],
            "timeline": [{"time": f"08:{n:02d}:00", "event": long, "evidence": refs[n % 8:n % 8 + 3]}
                         for n in range(16)],
            "not_sure_about": [long] * 6, "recommendations": [long] * 4,
        },
        verifier=lambda user: {"results": [
            {"claim": n, "status": "SUPPORTED"} for n in range(1, user.count("\n   cites:") + 1)
        ]},
    )


class TestABigCase:
    @pytest.fixture
    def recorded(self, monkeypatch):
        """Runs the investigation and keeps the size of every request."""
        script = _wordy_script()
        requests = []

        def model(system, user, **kwargs):
            agent = script.agent_for(system, user)
            requests.append(SimpleNamespace(
                agent=agent, system=system, user=user, tokens=llm.prompt_tokens(system, user)))
            return script(system, user, **kwargs)

        monkeypatch.setattr(llm, "chat_json_full", model)
        monkeypatch.setattr(llm, "is_configured", lambda: True)
        summary, index = _big_case()
        sightings = [
            {"entity": "V1/P1", "camera_id": "BAY", "ref": f"V1-C{n}",
             "start": (START + timedelta(minutes=7 * n)).isoformat(),
             "end": (START + timedelta(minutes=7 * n, seconds=40)).isoformat()}
            for n in range(1, 60)
        ]
        report = run_investigation_sync(
            case_id="big", case_title="Loading bay", case_description="Which pallet went astray?",
            evidence_summary=summary, evidence_index=index, evidence_count=len(index),
            sightings=sightings, max_rounds=3,
            people=[{"video": "V1", "label": f"P{n}", "appearance": "blue overalls"}
                    for n in range(1, 5)],
        )
        return report, requests

    def test_the_case_really_is_too_big_for_one_request(self):
        summary, _ = _big_case()
        assert llm.estimate_tokens(summary) > 1.5 * LIMIT

    def test_every_request_of_the_investigation_fits(self, recorded):
        report, requests = recorded
        assert "error" not in report
        agents = {r.agent for r in requests}
        assert agents == {"investigator", "critic", "rebuttal", "reporter", "verifier"}
        too_big = [(r.agent, r.tokens) for r in requests if r.tokens > LIMIT]
        assert too_big == [], f"larger than one request ({LIMIT} tokens): {too_big}"

    def test_no_more_is_cut_than_has_to_be(self, recorded):
        # The agents that read the whole case use nearly all of a request.
        _, requests = recorded
        for request in requests:
            if request.agent in ("investigator", "critic", "rebuttal"):
                assert request.tokens > 0.88 * LIMIT, (request.agent, request.tokens)

    def test_each_agent_still_gets_its_task_and_the_start_of_the_evidence(self, recorded):
        _, requests = recorded
        for request in requests:
            if request.agent == "verifier":
                assert "## Claims to check" in request.user
                continue
            assert "## Rules that always apply" in request.system
            assert "## The evidence" in request.system
        critic = next(r for r in requests if r.agent == "critic")
        assert "## The leading hypothesis (attack this one)" in critic.user
        rebuttal = next(r for r in requests if r.agent == "rebuttal")
        assert rebuttal.user.count("Claim challenged:") == 5  # every objection is put to it

    def test_the_report_is_written_from_what_was_cited(self, recorded):
        _, requests = recorded
        reporter = next(r for r in requests if r.agent == "reporter")
        assert "Evidence the investigation cites:" in reporter.system
        assert "[V1-C2 " in reporter.system  # cited by a hypothesis
        assert "[V1-C60 " not in reporter.system  # nobody cited it
        assert "## What the investigation concluded" in reporter.user
        assert "## The Investigator's findings" in reporter.user
        assert "## Movement reconstruction" in reporter.user
        # Objections that brought an earlier explanation down are told with
        # that explanation, not as doubts about the conclusion (which, here,
        # took the lead after the last round and has none).
        assert "## Other explanations that were considered, and why each is not" in reporter.user
        assert "(not adopted): 5 objection(s) to it" in reporter.user
        assert "## The Critic's objections to the conclusion" not in reporter.user

    def test_the_whole_report_is_still_audited(self, recorded):
        report, requests = recorded
        audits = [r for r in requests if r.agent == "verifier"]
        assert audits  # in as many requests as it takes
        verification = report["verification"]
        assert verification["claims_checked"] == 25  # the conclusion, 8 findings, 16 entries
        assert all(r["status"] == "SUPPORTED" for r in verification["results"])


class TestAudit:
    def _state(self, items=40, chars=500):
        index = {
            f"V1-C{n}": {"ref": f"V1-C{n}", "kind": "video_clip", "time": f"14:{n % 60:02d}:00",
                         "text": f"clip {n}: " + "the person carries a crate to the van " * 20,
                         "reliability": 0.85}
            for n in range(1, items + 1)
        }
        for item in index.values():
            item["text"] = item["text"][:chars]
        return {"evidence_index": index}

    def _claim(self, n, refs, kind="finding"):
        return {"claim_id": f"F{n}", "kind": kind, "text": f"Finding {n} about the crates.",
                "evidence": refs, "base": {"claim_id": f"F{n}"}}

    def test_evidence_is_quoted_once_however_many_claims_cite_it(self):
        state = self._state(items=3)
        claims = [self._claim(n, ["V1-C1", "V1-C2"]) for n in range(1, 9)]
        (batch, text), = _audit_requests(state, claims)
        assert len(batch) == 8
        assert text.count("[V1-C1 14:01:00]") == 1 and text.count("[V1-C2 14:02:00]") == 1
        assert "[V1-C3 " not in text  # nobody cites it
        assert "1. Finding 1 about the crates.\n   cites: V1-C1, V1-C2" in text

    def test_an_inference_is_marked_for_the_auditor(self):
        claim = {**self._claim(1, ["V1-C1"]), "declared_inferred": True}
        (_, text), = _audit_requests(self._state(items=2), [claim])
        assert "1. (the report marks this as an inference) Finding 1" in text

    def test_a_long_audit_is_divided_between_requests_that_each_fit(self):
        state = self._state(items=150)
        claims = [self._claim(n, [f"V1-C{5 * n - k}" for k in range(5)]) for n in range(1, 31)]
        requests = _audit_requests(state, claims)
        assert len(requests) >= 2
        assert [c["claim_id"] for batch, _ in requests for c in batch] == [
            f"F{n}" for n in range(1, 31)]  # every claim, once, in order
        system = common.load_prompt("verifier")
        assert all(llm.prompt_tokens(system, text) <= LIMIT for _, text in requests)

    def test_the_evidence_is_quoted_more_briefly_before_the_audit_is_divided(self):
        state = self._state(items=80)
        claims = [self._claim(n, [f"V1-C{5 * n - k}" for k in range(5)]) for n in range(1, 17)]
        in_full = "".join(item["text"][:380] for item in state["evidence_index"].values())
        assert llm.estimate_tokens(in_full) > LIMIT  # quoted in full it would not fit
        requests = _audit_requests(state, claims)
        assert len(requests) == 1
        assert max(len(line) for line in requests[0][1].split("\n")) < 320

    def test_nothing_to_audit(self):
        assert _audit_requests(self._state(), []) == []


# ── The account of a recording of many hours ──────────────────────────────────


class TestAccountOfALongRecording:
    def _periods(self, count, chars=1800):
        return [
            f"### Period {n} ({n:02d}:00:00 - {n:02d}:30:00)\n"
            + (f"P{n % 3 + 1} unloads crate {n} and carries it to the shelf. " * 60)[:chars]
            for n in range(1, count + 1)
        ]

    def test_what_fits_is_sent_as_it_is(self):
        blocks = self._periods(3, chars=300)
        assert vu.fit_blocks(blocks, 5000) == "\n\n".join(blocks)

    def test_every_period_is_kept_each_more_briefly(self):
        blocks = self._periods(24)  # twelve hours of half-hour periods
        assert llm.estimate_tokens("\n\n".join(blocks)) > 5000
        text = vu.fit_blocks(blocks, 5000)
        assert llm.estimate_tokens(text) <= 5000
        assert all(f"### Period {n} (" in text for n in range(1, 25))
        assert "left out" not in text

    def test_days_of_footage_keep_an_even_spread_and_say_so(self):
        blocks = self._periods(400)
        text = vu.fit_blocks(blocks, 5000)
        assert llm.estimate_tokens(text) <= 5000
        assert "This recording has 400 periods" in text and "left out here" in text
        assert "### Period 1 (" in text and "### Period 400 (" in text

    def test_the_request_for_the_account_fits(self, monkeypatch):
        sent = []

        def model(system, user, **kwargs):
            sent.append(llm.prompt_tokens(system, user))
            return {"summary": "A long day."}

        monkeypatch.setattr(vu, "chat_json", model)
        assert vu.synthesize_blocks(self._periods(48)) == {"summary": "A long day."}
        assert sent[0] <= LIMIT


# ── The digest and the context for a question ─────────────────────────────────


def _clip_row(i, start_s):
    begins = START + timedelta(seconds=start_s)
    span = f"{begins:%H:%M:%S}-{begins + timedelta(seconds=30):%H:%M:%S}"
    text = (f"P{i % 3 + 1} carries crate {i} from the van to shelf {i % 7}, at "
            f"{begins:%H:%M:%S} scans label 20{i:04d} and leaves by door {i % 4}. ") * 4
    return SimpleNamespace(
        id=f"clip{i}", type="video_frame", source="BAY", timestamp=begins,
        description=f"[{span}] Camera BAY: {text}", embedding=None, confidence_score=0.85,
        metadata_={"is_video_clip": True, "video_id": "v1", "clip_index": i,
                   "start_s": float(start_s), "end_s": float(start_s + 30),
                   "end_time": (begins + timedelta(seconds=30)).isoformat(),
                   "t_start": f"{begins:%H:%M:%S}",
                   "t_end": f"{begins + timedelta(seconds=30):%H:%M:%S}",
                   "time_kind": "clock", "vision_reviewed": True, "priority": float(i % 5)},
    )


def _long_recording(clips=120):
    summary = SimpleNamespace(
        id="summary", type="video_frame", source="BAY", timestamp=START,
        description="Camera BAY: a day of deliveries.", embedding=None, confidence_score=0.9,
        metadata_={"is_video_summary": True, "video_id": "v1", "duration_s": clips * 90.0,
                   "time_kind": "clock", "start_time": START.isoformat(),
                   "summary": "Deliveries all day.", "clips_total": clips, "clips_vision": clips},
    )
    logs = [
        SimpleNamespace(id=f"log{n}", person_id=f"EMP{n:03d}", person_name=f"Worker {n}",
                        location="Bay door", action="entry",
                        timestamp=START + timedelta(minutes=9 * n), metadata_={})
        for n in range(1, 41)
    ]
    return CaseEvidence([summary] + [_clip_row(i, i * 90) for i in range(clips)], logs)


class TestEvidenceBudgets:
    @pytest.fixture(autouse=True)
    def offline(self, monkeypatch):
        monkeypatch.setattr(cc, "_question_embedding", lambda question: None)

    def test_the_digest_is_held_to_a_number_of_tokens(self):
        evidence = _long_recording()
        unbounded = evidence.digest()
        assert llm.estimate_tokens(unbounded) > common.EVIDENCE_TOKENS  # digits are dear
        bounded = evidence.digest(token_budget=common.EVIDENCE_TOKENS)
        assert llm.estimate_tokens(bounded) <= common.EVIDENCE_TOKENS
        assert "## Video V1: camera BAY" in bounded and "[L1 " in bounded
        assert "### Key moments in full" in bounded

    def test_the_investigator_is_given_more_of_the_case_than_the_others(self):
        evidence = _long_recording()
        standard = evidence.digest(token_budget=common.EVIDENCE_TOKENS)
        detail = evidence.digest(char_budget=22000, max_clips=24,
                                 token_budget=common.INVESTIGATOR_EVIDENCE_TOKENS)
        assert llm.estimate_tokens(detail) <= common.INVESTIGATOR_EVIDENCE_TOKENS
        assert len(detail) > 1.4 * len(standard)
        assert detail.count("\n- [V1-C") > standard.count("\n- [V1-C")  # more clips in full
        # And it fits a request, with the rules and the Investigator's task.
        state = {"case_title": "Loading bay", "evidence_summary": standard,
                 "evidence_detail": detail}
        system, user, shortened = common.compose(
            common._case_head(state), detail, [Part(common.load_prompt("investigator"))])
        assert shortened is False and llm.prompt_tokens(system, user) <= LIMIT

    def test_only_the_investigator_reads_the_fuller_digest(self, monkeypatch):
        seen = {}
        script = Script()

        def model(system, user, **kwargs):
            seen.setdefault(script.agent_for(system, user), system)
            return script(system, user, **kwargs)

        monkeypatch.setattr(llm, "chat_json_full", model)
        monkeypatch.setattr(llm, "is_configured", lambda: True)
        report = run_investigation_sync(
            case_id="c", case_title="Gate", evidence_summary="THE STANDARD DIGEST",
            evidence_detail="THE FULLER DIGEST", evidence_count=3, max_rounds=1,
        )
        assert "error" not in report
        assert "THE FULLER DIGEST" in seen["investigator"]
        assert "THE STANDARD DIGEST" in seen["critic"] and "THE STANDARD DIGEST" in seen["rebuttal"]
        assert "THE FULLER DIGEST" not in seen["critic"]

    def test_without_a_fuller_digest_the_investigator_reads_the_standard_one(self, monkeypatch):
        seen = {}
        script = Script()

        def model(system, user, **kwargs):
            seen.setdefault(script.agent_for(system, user), system)
            return script(system, user, **kwargs)

        monkeypatch.setattr(llm, "chat_json_full", model)
        monkeypatch.setattr(llm, "is_configured", lambda: True)
        run_investigation_sync(case_id="c", case_title="Gate",
                               evidence_summary="THE STANDARD DIGEST", max_rounds=1)
        assert "THE STANDARD DIGEST" in seen["investigator"]

    def test_a_small_case_is_not_shrunk(self):
        evidence = _long_recording(clips=3)
        assert evidence.digest(token_budget=common.EVIDENCE_TOKENS) == evidence.digest()

    def test_the_context_for_a_question_is_held_to_a_number_of_tokens(self):
        evidence = _long_recording()
        context = evidence.question_context("who carried crate 57?", token_budget=2500)
        assert llm.estimate_tokens(context.text) <= 2500
        assert "(match)" in context.text and context.hits


class TestQuestionsAboutABigCase:
    def test_the_request_fits_whatever_the_case_the_report_and_the_conversation(
        self, database, monkeypatch
    ):
        evidence = _long_recording()
        with database.session() as session:
            database.insert_case(
                session, id="big", title="Loading bay", description="Which crate went astray?",
                report_data={"summary": "A crate went to the wrong shelf. " * 40,
                             "primary_conclusion": {"hypothesis": "Crate 57. " * 60,
                                                    "confidence": 0.7},
                             "key_findings": [{"text": "finding " * 60}] * 6,
                             "things_we_are_not_sure_about": ["who signed for it " * 20] * 4},
            )
        monkeypatch.setattr(CaseEvidence, "load", classmethod(lambda cls, s, c: evidence))
        monkeypatch.setattr(cc, "_question_embedding", lambda question: None)
        monkeypatch.setattr(llm, "is_configured", lambda: True)
        sent = []

        def model(system, user, **kwargs):
            sent.append(llm.prompt_tokens(system, user))
            return llm.LLMResult({"answer": "P2 did [V1-C57].", "confidence": "medium",
                                  "evidence_used": ["V1-C57"]}, "qa-model", "{}")

        monkeypatch.setattr(llm, "chat_json_full", model)
        history = [{"question": "what happened in the morning? " * 10,
                    "answer": "a long answer " * 60}] * 3
        result = qa.answer_question("big", "who carried crate 57?", history)
        assert result["answer"] == "P2 did [V1-C57]."
        assert sent and sent[0] <= LIMIT

    def test_a_question_costs_under_half_a_minutes_budget(self, database, monkeypatch):
        # Two questions in a minute must both fit one model's 8,000 tokens.
        evidence = _long_recording()
        with database.session() as session:
            database.insert_case(session, id="big", title="Loading bay")
        monkeypatch.setattr(CaseEvidence, "load", classmethod(lambda cls, s, c: evidence))
        monkeypatch.setattr(cc, "_question_embedding", lambda question: None)
        monkeypatch.setattr(llm, "is_configured", lambda: True)
        sent = []

        def model(system, user, **kwargs):
            sent.append((llm.prompt_tokens(system, user), user))
            return llm.LLMResult({"answer": "P2 did.", "confidence": "medium"}, "qa-model", "{}")

        monkeypatch.setattr(llm, "chat_json_full", model)
        qa.answer_question("big", "who carried crate 57?")
        size, shown = sent[0]
        assert size <= 3700
        # And it still has what matters: the clip asked about, and the index.
        assert "[V1-C58 " in shown and "(match)" in shown
        assert "### Index of all activity in this recording" in shown
