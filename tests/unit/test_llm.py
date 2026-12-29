"""Tests for the LLM gateway: pacing, model fallback and JSON handling.

No network: the HTTP layer is replaced.
"""

from __future__ import annotations

import pytest

from detective_ai import llm
from detective_ai.config import settings


class _Clock:
    """A clock that only moves when something sleeps."""

    def __init__(self):
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def _limiter(limit=6000, **kwargs):
    clock = _Clock()
    return llm.TokenRateLimiter(limit, clock=clock, sleep=clock.sleep, **kwargs), clock


# ── Rate limiting ─────────────────────────────────────────────────────────────


class TestRateLimiter:
    def test_waits_when_the_minute_budget_is_full(self):
        limiter, clock = _limiter(6000)
        limiter.wait(2000)
        limiter.record(5000)
        assert limiter.wait(2000) > 0  # 5000 + 2000 > 6000
        assert clock.slept and clock.now >= 60

    def test_no_wait_under_budget(self):
        limiter, _ = _limiter(6000)
        limiter.record(1000)
        assert limiter.wait(2000) == 0.0

    def test_adopts_reported_limit_with_margin(self):
        limiter, _ = _limiter(6000)
        limiter.update_limit("8000")
        assert limiter.limit == 7600
        assert limiter.input_limit == 6650  # 7/8 of the total, same margin

    def test_a_reservation_is_corrected_to_real_usage(self):
        limiter, _ = _limiter(6000)
        _, reservation = limiter.acquire(3000, 2500)
        assert limiter.used() == 3000
        limiter.settle(reservation, 1200, 1000)
        assert limiter.used() == 1200 and limiter.used_input() == 1000

    def test_input_tokens_have_their_own_limit(self):
        limiter, clock = _limiter(8000, input_per_minute=5000)
        limiter.record(4500, input_tokens=4500)
        assert limiter.time_until(1000, input_estimate=200) == 0.0  # total and input fit
        assert limiter.time_until(1000, input_estimate=900) > 0  # input would not

    def test_waits_only_until_enough_has_expired(self):
        limiter, clock = _limiter(6000)
        limiter.record(3000)
        clock.now = 30.0
        limiter.record(2500)
        # 2000 more fits once the first 3000 leaves the window, at t = 60.
        assert limiter.time_until(2000) == pytest.approx(30.1, abs=0.2)

    def test_a_request_larger_than_the_budget_still_goes(self):
        limiter, _ = _limiter(6000)
        waited, _ = limiter.acquire(50_000, 40_000)
        assert waited == 0.0

    def test_blocking_after_a_429_holds_everyone_back(self):
        limiter, clock = _limiter(6000)
        limiter.block_for(20)
        assert limiter.time_until(500) == pytest.approx(20.1, abs=0.2)
        clock.now = 21.0
        assert limiter.time_until(500) == 0.0

    def test_syncs_to_the_server_when_others_use_the_budget(self):
        limiter, _ = _limiter(8000)
        limiter.record(1000)
        limiter.sync("8000", "3000")  # the server has seen 5000 used
        assert limiter.used() == 5000

    def test_sync_ignores_small_differences_and_bad_headers(self):
        limiter, _ = _limiter(8000)
        limiter.record(1000)
        limiter.sync("8000", "6900")  # 1100 used: within tolerance
        limiter.sync(None, "abc")
        assert limiter.used() == 1000


class TestImageCharge:
    def test_an_image_is_booked_at_the_flat_charge(self):
        # A sheet reported as 1,794 image tokens plus 400 of text.
        total, charged_input = llm._image_charge(
            {"prompt_tokens": 2194, "completion_tokens": 250}
        )
        assert charged_input == llm.IMAGE_RATE_CHARGE + 400
        assert total == charged_input + 250

    def test_a_small_image_costs_the_same(self):
        # Reported as only 770 image tokens: the limiter still charged 2,050.
        _, charged_input = llm._image_charge({"prompt_tokens": 784, "completion_tokens": 1})
        assert charged_input == llm.IMAGE_RATE_CHARGE + 14


class TestDurations:
    @pytest.mark.parametrize("raw,seconds", [
        ("43.6s", 43.6), ("20m9.6s", 1209.6), ("705ms", 0.705), ("12", 12.0),
        ("1h2m", 3720.0), ("7m12s", 432.0),
    ])
    def test_parses_what_groq_sends(self, raw, seconds):
        assert llm._parse_duration(raw) == pytest.approx(seconds)

    def test_rubbish_is_none(self):
        assert llm._parse_duration("soon") is None
        assert llm._parse_duration(None) is None


# ── JSON ──────────────────────────────────────────────────────────────────────


class TestJson:
    def test_plain_object(self):
        assert llm.parse_json_text('{"a": 1}') == {"a": 1}

    def test_fenced_object(self):
        assert llm.parse_json_text('Here you go:\n```json\n{"a": 1}\n```') == {"a": 1}

    def test_text_around_the_object(self):
        assert llm.parse_json_text('Sure. {"a": {"b": 2}} Hope that helps.') == {"a": {"b": 2}}

    def test_cut_off_inside_a_string(self):
        assert llm.parse_json_text('{"summary": "A person walks to the ga') == {
            "summary": "A person walks to the ga"
        }

    def test_cut_off_inside_a_list_of_objects(self):
        text = '{"items": [{"t": "14:00", "e": "enters"}, {"t": "14:05", "e": "lea'
        assert llm.parse_json_text(text) == {
            "items": [{"t": "14:00", "e": "enters"}, {"t": "14:05", "e": "lea"}]
        }

    def test_cut_off_after_a_key_drops_the_unfinished_item(self):
        assert llm.parse_json_text('{"a": "x", "b":') == {"a": "x"}
        assert llm.parse_json_text('{"a": "x", "b') == {"a": "x"}

    def test_escaped_quotes_do_not_confuse_the_repair(self):
        assert llm.parse_json_text('{"a": "he said \\"hi\\"", "b": [1, 2') == {
            "a": 'he said "hi"', "b": [1, 2]
        }

    def test_not_json_at_all(self):
        assert llm.parse_json_text("I cannot answer that.") is None
        assert llm.parse_json_text("") is None
        assert llm.parse_json_text("[1, 2, 3]") is None  # an object is required


# ── Which model answers ───────────────────────────────────────────────────────


@pytest.fixture
def gateway(monkeypatch):
    """Replace the HTTP call. `behaviour[model]` is a reply dict, None (a
    failed call), or an exception to raise."""
    behaviour: dict = {}
    calls: list[str] = []

    def fake_post(payload, what, estimate, input_estimate=0, has_image=False):
        model = payload["model"]
        calls.append(model)
        outcome = behaviour.get(model, {"ok": True})
        if isinstance(outcome, Exception):
            raise outcome
        if outcome is None:
            return None
        content = outcome if isinstance(outcome, str) else '{"answer": "' + model + '"}'
        return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"total_tokens": 10}}

    monkeypatch.setattr(llm, "_post", fake_post)
    monkeypatch.setattr(llm, "_limiters", {})
    monkeypatch.setattr(llm, "_stats", {})
    return behaviour, calls


class TestFallback:
    def test_the_role_decides_the_model(self, gateway):
        _, calls = gateway
        result = llm.chat_json_full("s", "u", role="agent")
        assert result.model == settings.agent_model
        assert calls == [settings.agent_model]

    def test_each_role_has_its_own_first_choice(self):
        assert llm.models_for("agent")[0] == settings.agent_model
        assert llm.models_for("critic")[0] == settings.critic_model
        assert llm.models_for("verifier")[0] == settings.verifier_model
        assert llm.models_for("summary")[0] == settings.video_summary_model
        assert llm.models_for("vision") == [settings.vision_model]
        # No repeats, and a text role always has somewhere to fall back to.
        for role in ("agent", "critic", "verifier", "summary", "qa"):
            models = llm.models_for(role)
            assert len(models) == len(set(models)) and len(models) >= 2

    def test_the_vision_model_is_a_text_jobs_last_resort(self):
        # It is the only model that can look at footage: its budget is for that.
        vision = settings.vision_model
        for role in ("agent", "verifier", "summary", "qa"):
            models = llm.models_for(role)
            if models[0] != vision and vision in models:
                assert models[-1] == vision, role
        # Unless the job was given that model on purpose.
        assert llm.models_for("critic")[0] == settings.critic_model
        assert llm.models_for("agent", preferred=vision)[0] == vision

    def test_a_busy_text_model_is_waited_for_rather_than_spending_the_vision_model(
        self, gateway
    ):
        vision = settings.vision_model
        models = [m for m in llm.models_for("agent") if m != vision]
        if settings.agent_model == vision or not models:
            pytest.skip("the agent role is configured to use the vision model")
        for name in models:
            llm.limiter_for(name).record(llm.limiter_for(name).limit)  # all busy
        ordered = llm._order_by_wait(llm.models_for("agent"), 1000, 800, patience=45.0)
        assert ordered[-1] == vision and ordered[0] in models

    def test_the_vision_model_does_the_text_job_when_the_others_are_spent_for_the_day(
        self, gateway
    ):
        vision = settings.vision_model
        behaviour, calls = gateway
        others = [m for m in llm.models_for("agent") if m != vision]
        if settings.agent_model == vision or not others:
            pytest.skip("the agent role is configured to use the vision model")
        for name in others:
            behaviour[name] = llm.DailyQuotaError("spent", retry_after=3600)
        assert llm.chat_json_full("s", "u", role="agent").model == vision
        calls.clear()
        # Now that they are known to be spent, it goes straight there.
        assert llm.chat_json_full("s", "u", role="agent").model == vision
        assert calls == [vision]

    def test_the_critic_keeps_its_own_model_even_when_that_is_the_vision_model(
        self, gateway
    ):
        ordered = llm._order_by_wait(llm.models_for("critic"), 1000, 800, patience=25.0)
        assert ordered[0] == settings.critic_model

    def test_a_spent_model_is_skipped_and_remembered(self, gateway):
        behaviour, calls = gateway
        behaviour[settings.agent_model] = llm.DailyQuotaError("spent", retry_after=600)
        result = llm.chat_json_full("s", "u", role="agent")
        assert result.data is not None and result.model != settings.agent_model
        assert llm.is_unavailable(settings.agent_model)
        calls.clear()
        llm.chat_json_full("s", "u", role="agent")
        assert settings.agent_model not in calls  # not tried again while set aside

    def test_a_retired_model_is_skipped(self, gateway):
        behaviour, _ = gateway
        behaviour[settings.agent_model] = llm.ModelUnavailableError("decommissioned")
        assert llm.chat_json_full("s", "u", role="agent").data is not None

    def test_a_failed_call_tries_the_next_model(self, gateway):
        behaviour, calls = gateway
        behaviour[settings.agent_model] = None
        result = llm.chat_json_full("s", "u", role="agent")
        assert result.data is not None and len(calls) == 2

    def test_a_reply_that_is_not_json_tries_the_next_model(self, gateway):
        behaviour, calls = gateway
        behaviour[settings.agent_model] = "I would rather not."
        result = llm.chat_json_full("s", "u", role="agent")
        assert result.data is not None and calls[0] == settings.agent_model

    def test_every_model_spent_is_an_error_the_caller_can_report(self, gateway):
        behaviour, _ = gateway
        for model in llm.models_for("agent"):
            behaviour[model] = llm.DailyQuotaError("spent")
        with pytest.raises(llm.DailyQuotaError):
            llm.chat_json_full("s", "u", role="agent")

    def test_every_model_failing_is_an_empty_result_not_an_exception(self, gateway):
        behaviour, _ = gateway
        for model in llm.models_for("agent"):
            behaviour[model] = None
        assert llm.chat_json_full("s", "u", role="agent").data is None

    def test_a_busy_model_gives_way_to_a_free_one(self, gateway):
        _, calls = gateway
        busy = llm.limiter_for(settings.agent_model)
        busy.record(busy.limit)  # its minute is used up
        result = llm.chat_json_full("s", "u", role="agent", patience=5.0)
        assert result.model != settings.agent_model

    def test_patience_keeps_the_preferred_model(self, gateway):
        busy = llm.limiter_for(settings.agent_model)
        busy.record(busy.limit)
        ordered = llm._order_by_wait(llm.models_for("agent"), 1000, 800, patience=120.0)
        assert ordered[0] == settings.agent_model

    def test_usage_is_reported_per_model(self, gateway):
        llm.mark_unavailable("some/model", 600, "daily token budget used up")
        snapshot = llm.usage_snapshot()
        assert snapshot["some/model"]["available"] is False
        assert snapshot["some/model"]["unavailable_for_seconds"] > 500
