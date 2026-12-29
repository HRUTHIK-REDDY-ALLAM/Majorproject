"""One gateway for every LLM call: pacing, retries, model fallback, JSON.

Groq's free tier is the binding constraint of the whole system, and the
limits are per model:

    8,000 tokens per minute   (7,000 of them may be input)
    ~200,000 tokens per day
    1,000 requests per day

So three things matter everywhere a model is called:

1. Pace before sending. Waiting for the per-minute budget is far cheaper
   than a 429 and a blind back-off, and it keeps a long ingestion moving at
   a steady rate instead of stalling.
2. Spread the work. Each role (vision, summaries, investigation, critique,
   audit, question answering) has a preferred model, so they draw on
   separate budgets instead of queueing behind each other.
3. Fall back. When a model's daily budget is spent, or the model has been
   retired, the next model for that role takes over instead of the feature
   failing.

Callers get parsed JSON back (models are always asked for a JSON object)
and never see HTTP details.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field

from detective_ai.config import settings

logger = logging.getLogger(__name__)

_GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

# What one image costs against the rate limit. Measured: Groq deducts this
# from the per-minute allowance for ANY image, whatever its size, shape or
# JPEG quality, and whatever token count the response then reports (a
# 448 x 448 image reports 1,296 prompt tokens and a 1344 x 896 one 1,808;
# both cost 2,050). So an image call must be budgeted at this figure, not at
# its reported usage, and a larger image is free.
IMAGE_RATE_CHARGE = 2050
# The image share of the prompt tokens a response reports, by how many
# tiles the model cut the image into (256 tokens each, plus an overview).
_REPORTED_IMAGE_TOKENS = (1794, 1282, 770)

# Roles, in the order each one tries models. Built lazily from settings so
# tests can change settings before the first call.
ROLES = ("vision", "summary", "agent", "critic", "verifier", "qa")


class DailyQuotaError(RuntimeError):
    """The model's per-day budget is spent.

    Distinct from a per-minute limit: waiting a few seconds will not help,
    so the caller should switch model or stop, not retry.
    """

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class ModelUnavailableError(RuntimeError):
    """The model does not exist for this account (retired or misspelt)."""


# ── Rate limiting ─────────────────────────────────────────────────────────────


class TokenRateLimiter:
    """Keeps requests to one model under its tokens-per-minute limits.

    Tracks a sliding 60-second window of what was sent (total tokens, and
    input tokens separately, because Groq caps input lower than the total).
    A call first reserves its estimated size, then the reservation is
    corrected to the real usage when the response arrives.
    """

    # Groq allows 7/8 of a model's per-minute tokens to be input.
    _INPUT_SHARE = 0.875

    def __init__(
        self,
        tokens_per_minute: int,
        clock=time.monotonic,
        sleep=time.sleep,
        input_per_minute: int | None = None,
    ):
        self.limit = max(500, int(tokens_per_minute))
        self.input_limit = (
            max(400, int(input_per_minute)) if input_per_minute
            else max(400, int(self.limit * self._INPUT_SHARE))
        )
        self._input_limit_known = bool(input_per_minute)
        self._clock = clock
        self._sleep = sleep
        # Each entry is [time, total_tokens, input_tokens]; a list so a
        # reservation can be corrected in place.
        self._used: deque[list[float]] = deque()
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        while self._used and now - self._used[0][0] >= 60.0:
            self._used.popleft()

    def used(self) -> int:
        with self._lock:
            self._prune(self._clock())
            return int(sum(e[1] for e in self._used))

    def used_input(self) -> int:
        with self._lock:
            self._prune(self._clock())
            return int(sum(e[2] for e in self._used))

    def _pause_needed(self, estimate: int, input_estimate: int) -> float:
        """Seconds until `estimate` fits. Caller holds the lock."""
        now = self._clock()
        self._prune(now)
        total = sum(e[1] for e in self._used)
        inputs = sum(e[2] for e in self._used)
        if not self._used or (
            total + estimate <= self.limit and inputs + input_estimate <= self.input_limit
        ):
            return 0.0
        # Walk forward through the window until enough has expired.
        for stamp, tokens, input_tokens in self._used:
            total -= tokens
            inputs -= input_tokens
            if total + estimate <= self.limit and inputs + input_estimate <= self.input_limit:
                return max(0.5, 60.0 - (now - stamp) + 0.1)
        return max(0.5, 60.0 - (now - self._used[-1][0]) + 0.1)

    def _clamp(self, estimate: int, input_estimate: int) -> tuple[int, int]:
        # A request bigger than the whole budget must still be allowed to go
        # (alone, into an empty window) rather than wait forever.
        return (
            min(max(0, int(estimate)), self.limit),
            min(max(0, int(input_estimate)), self.input_limit),
        )

    def time_until(self, estimate: int, input_estimate: int = 0) -> float:
        """How long a request of this size would have to wait (no blocking)."""
        estimate, input_estimate = self._clamp(estimate, input_estimate)
        with self._lock:
            return self._pause_needed(estimate, input_estimate)

    def acquire(self, estimate: int, input_estimate: int = 0) -> tuple[float, list[float]]:
        """Block until the request fits, then reserve it.

        Returns (seconds waited, reservation). Pass the reservation to
        `settle` with the real usage once the response is in.
        """
        estimate, input_estimate = self._clamp(estimate, input_estimate)
        waited = 0.0
        while True:
            with self._lock:
                pause = self._pause_needed(estimate, input_estimate)
                if pause <= 0:
                    entry = [self._clock(), float(estimate), float(input_estimate)]
                    self._used.append(entry)
                    return waited, entry
            # Sleep outside the lock so other threads can still record usage.
            self._sleep(pause)
            waited += pause

    def settle(self, entry: list[float], tokens: int, input_tokens: int | None = None) -> None:
        """Replace a reservation's estimate with what was actually used."""
        with self._lock:
            entry[1] = float(max(0, int(tokens)))
            if input_tokens is not None:
                entry[2] = float(max(0, int(input_tokens)))
            else:
                entry[2] = min(entry[2], entry[1])

    def wait(self, estimate: int, input_estimate: int = 0) -> float:
        """Block until `estimate` more tokens fit; return the seconds waited.

        Does not reserve anything: pair it with `record`.
        """
        estimate, input_estimate = self._clamp(estimate, input_estimate)
        waited = 0.0
        while True:
            with self._lock:
                pause = self._pause_needed(estimate, input_estimate)
            if pause <= 0:
                return waited
            self._sleep(pause)
            waited += pause

    def record(self, tokens: int, input_tokens: int = 0) -> None:
        with self._lock:
            self._used.append(
                [self._clock(), float(max(0, int(tokens))), float(max(0, int(input_tokens)))]
            )

    def block_for(self, seconds: float) -> None:
        """Treat the budget as full for the next `seconds` (after a 429).

        Adds an entry the size of the whole budget, back-dated so that it
        leaves the 60-second window exactly `seconds` from now.
        """
        seconds = max(0.5, min(60.0, float(seconds)))
        with self._lock:
            stamp = self._clock() - (60.0 - seconds)
            entry = [stamp, float(self.limit), float(self.input_limit)]
            position = 0
            while position < len(self._used) and self._used[position][0] <= stamp:
                position += 1
            self._used.insert(position, entry)

    def update_limit(self, header_value: str | None) -> None:
        """Adopt the per-minute limit Groq reports, keeping a 5% margin.

        The margin is slim on purpose: usage is settled to the exact figure
        after every call, so only the one call in flight is an estimate, and
        a miss costs a single retried request. A wider margin would cost a
        whole extra minute on every run of four image calls.
        """
        try:
            reported = int(float(header_value)) if header_value else 0
        except ValueError:
            return
        if reported > 0:
            self.limit = max(500, int(reported * 0.95))
            if not self._input_limit_known:
                self.input_limit = max(400, int(reported * self._INPUT_SHARE * 0.95))

    def update_input_limit(self, reported: int) -> None:
        if reported > 0:
            self.input_limit = max(400, int(reported * 0.95))
            self._input_limit_known = True

    def sync(self, limit_header: str | None, remaining_header: str | None) -> None:
        """Adopt the server's view when it has seen more use than we have.

        Another process (or the same account used elsewhere) spends from the
        same budget. Groq reports what is left after every call; if that is
        less than our own bookkeeping implies, record the difference so the
        next call is paced correctly.
        """
        try:
            limit = int(float(limit_header)) if limit_header else 0
            remaining = int(float(remaining_header)) if remaining_header else -1
        except ValueError:
            return
        if limit <= 0 or remaining < 0:
            return
        server_used = limit - remaining
        with self._lock:
            self._prune(self._clock())
            local_used = sum(e[1] for e in self._used)
            extra = server_used - local_used
            if extra > 200:
                self._used.append([self._clock(), float(extra), 0.0])


_limiters: dict[str, TokenRateLimiter] = {}
_limiters_lock = threading.Lock()


def limiter_for(model: str) -> TokenRateLimiter:
    with _limiters_lock:
        if model not in _limiters:
            _limiters[model] = TokenRateLimiter(settings.groq_tpm_limit)
        return _limiters[model]


# ── Bookkeeping ───────────────────────────────────────────────────────────────


@dataclass
class ModelStats:
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    errors: int = 0
    last_error: str = ""
    unavailable_until: float = 0.0  # wall-clock time
    unavailable_reason: str = ""
    requests_left_today: int | None = None


_stats: dict[str, ModelStats] = {}
_stats_lock = threading.Lock()


def _stat(model: str) -> ModelStats:
    with _stats_lock:
        if model not in _stats:
            _stats[model] = ModelStats()
        return _stats[model]


def mark_unavailable(model: str, seconds: float, reason: str) -> None:
    stat = _stat(model)
    stat.unavailable_until = time.time() + max(30.0, seconds)
    stat.unavailable_reason = reason
    logger.warning(f"{model} set aside for {seconds / 60:.0f} min: {reason}")


def is_unavailable(model: str) -> bool:
    return _stat(model).unavailable_until > time.time()


def usage_snapshot() -> dict[str, dict]:
    """Per-model usage since the process started, for the status endpoint."""
    now = time.time()
    with _stats_lock:
        items = list(_stats.items())
    out = {}
    for model, stat in items:
        limiter = _limiters.get(model)
        out[model] = {
            "requests": stat.requests,
            "input_tokens": stat.input_tokens,
            "output_tokens": stat.output_tokens,
            "errors": stat.errors,
            "last_error": stat.last_error,
            "tokens_per_minute_limit": limiter.limit if limiter else None,
            "tokens_used_last_minute": limiter.used() if limiter else 0,
            "requests_left_today": stat.requests_left_today,
            "available": stat.unavailable_until <= now,
            "unavailable_for_seconds": max(0, int(stat.unavailable_until - now)),
            "unavailable_reason": stat.unavailable_reason if stat.unavailable_until > now else "",
        }
    return out


# ── Models per role ───────────────────────────────────────────────────────────


def models_for(role: str | None, preferred: str | None = None) -> list[str]:
    """Models to try for a role, best first, without repeats.

    The vision model is the only one that can look at footage, and its
    daily budget is what limits how much video can be described. So a text
    job falls back to it last of all, unless it is that job's own model
    (the Critic's, by default).
    """
    by_role = {
        "vision": [settings.vision_model],
        "summary": [settings.video_summary_model, settings.verifier_model,
                    settings.agent_model],
        "agent": [settings.agent_model, settings.verifier_model, settings.critic_model],
        "critic": [settings.critic_model, settings.verifier_model, settings.agent_model],
        "verifier": [settings.verifier_model, settings.agent_model, settings.critic_model],
        "qa": [settings.qa_model, settings.agent_model, settings.verifier_model,
               settings.critic_model],
    }
    candidates = [preferred] if preferred else []
    candidates += by_role.get(role or "", [])
    if role != "vision":
        candidates.append(settings.groq_model)
    seen: list[str] = []
    for name in candidates:
        if name and name not in seen:
            seen.append(name)
    if role != "vision" and settings.vision_model in seen[1:]:
        seen.remove(settings.vision_model)
        seen.append(settings.vision_model)
    return seen


def is_configured() -> bool:
    return bool(settings.groq_api_key)


# ── HTTP ──────────────────────────────────────────────────────────────────────


def _is_daily_limit(response) -> bool:
    body = (response.text or "").lower()
    return "per day" in body or "tpd" in body or "rpd" in body


_DURATION_RE = re.compile(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m(?!s))?(?:(\d+(?:\.\d+)?)s)?")


def _parse_duration(raw: str | None) -> float | None:
    """'43.6s', '20m9.6s', '1h2m', '705ms' or a plain number of seconds."""
    if not raw:
        return None
    raw = str(raw).strip()
    try:
        return float(raw)
    except ValueError:
        pass
    if raw.endswith("ms"):
        try:
            return float(raw[:-2]) / 1000.0
        except ValueError:
            return None
    match = _DURATION_RE.fullmatch(raw)
    if not match or not any(match.groups()):
        return None
    hours, minutes, seconds = (float(g) if g else 0.0 for g in match.groups())
    return hours * 3600 + minutes * 60 + seconds


def _retry_after_seconds(response, cap: float = 60.0) -> float | None:
    for header in ("retry-after", "x-ratelimit-reset-tokens"):
        value = _parse_duration(response.headers.get(header))
        if value is not None:
            return min(cap, max(1.0, value))
    return None


_TRY_AGAIN_RE = re.compile(r"try again in ([0-9hms.]+)", re.IGNORECASE)
_TOO_LARGE_RE = re.compile(r"Limit (\d+), Requested (\d+)")
_ITPM_RE = re.compile(r"input tokens per minute \(ITPM\): Limit (\d+)", re.IGNORECASE)


def _image_charge(usage: dict) -> tuple[int, int]:
    """(total, input) tokens an image call cost against the rate limit,
    from the usage it reports: the flat image charge plus its text."""
    prompt = int(usage.get("prompt_tokens") or 0)
    image = next((k for k in _REPORTED_IMAGE_TOKENS if prompt >= k + 5), 0)
    charged_input = IMAGE_RATE_CHARGE + max(0, prompt - image)
    return charged_input + int(usage.get("completion_tokens") or 0), charged_input


def _post(payload: dict, what: str, estimate: int, input_estimate: int = 0,
          has_image: bool = False) -> dict | None:
    """POST to Groq, paced by the model's budget.

    Returns the response JSON, or None for a failure worth trying another
    model for. Raises DailyQuotaError / ModelUnavailableError when waiting
    cannot help.
    """
    import httpx

    model = payload.get("model", "")
    limiter = limiter_for(model)
    stat = _stat(model)

    for attempt in range(4):
        waited, reservation = limiter.acquire(estimate, input_estimate)
        if waited >= 1:
            logger.info(f"{what}: paced {waited:.0f}s to stay under {model}'s per-minute limit.")
        try:
            response = httpx.post(
                _GROQ_URL,
                headers={"Authorization": f"Bearer {settings.groq_api_key}"},
                json=payload,
                timeout=120,
            )
        except Exception as e:  # network trouble: one more try, then give up
            limiter.settle(reservation, 0, 0)
            stat.errors += 1
            stat.last_error = f"request failed: {e}"
            logger.warning(f"{what}: request to {model} failed: {e}")
            if attempt < 1:
                time.sleep(2.0)
                continue
            return None

        limiter.update_limit(response.headers.get("x-ratelimit-limit-tokens"))
        try:
            left = response.headers.get("x-ratelimit-remaining-requests")
            stat.requests_left_today = int(float(left)) if left else stat.requests_left_today
        except ValueError:
            pass

        if response.status_code == 200:
            data = response.json()
            usage = data.get("usage") or {}
            total = usage.get("total_tokens") or estimate
            prompt = usage.get("prompt_tokens")
            if has_image and usage:
                # Book what the limiter was charged, not what was reported.
                limiter.settle(reservation, *_image_charge(usage))
            else:
                limiter.settle(reservation, total, prompt)
            limiter.sync(
                response.headers.get("x-ratelimit-limit-tokens"),
                response.headers.get("x-ratelimit-remaining-tokens"),
            )
            stat.requests += 1
            stat.input_tokens += int(prompt or 0)
            stat.output_tokens += int(usage.get("completion_tokens") or 0)
            return data

        text = response.text or ""
        stat.errors += 1
        stat.last_error = f"HTTP {response.status_code}: {text[:160]}"

        if response.status_code == 429:
            limiter.settle(reservation, 0, 0)
            if _is_daily_limit(response):
                match = _TRY_AGAIN_RE.search(text)
                retry = _parse_duration(match.group(1)) if match else None
                retry = retry or _parse_duration(response.headers.get("retry-after"))
                logger.error(f"{what}: {model} has used its free daily budget.")
                raise DailyQuotaError(
                    f"Groq daily limit reached for {model}", retry_after=retry
                )
            itpm = _ITPM_RE.search(text)
            if itpm:
                limiter.update_input_limit(int(itpm.group(1)))
            if attempt < 3:
                pause = _retry_after_seconds(response) or 20.0
                logger.info(
                    f"{what}: {model} per-minute limit hit, waiting {pause:.0f}s "
                    f"(attempt {attempt + 1}/4)."
                )
                # The server's window is fuller than ours (the account is in
                # use elsewhere): hold the budget so parallel callers wait too.
                limiter.block_for(pause)
                continue
            return None

        limiter.settle(reservation, 0, 0)
        lowered = text.lower()
        if response.status_code in (400, 404) and (
            "model_not_found" in lowered or "does not exist" in lowered
            or "decommissioned" in lowered
        ):
            raise ModelUnavailableError(f"{model} is not available: {text[:160]}")
        if response.status_code == 413 or "request too large" in lowered:
            sizes = _TOO_LARGE_RE.search(text)
            logger.error(
                f"{what}: {model} refused the request as too large"
                + (f" ({sizes.group(2)} tokens requested, limit {sizes.group(1)}; "
                   f"estimated {input_estimate})" if sizes else f": {text[:200]}")
                + "."
            )
            return None
        if response.status_code >= 500 and attempt < 2:
            time.sleep(3.0 * (attempt + 1))
            continue
        logger.warning(f"{what}: {model} returned HTTP {response.status_code} {text[:200]}")
        return None
    return None


# ── JSON handling ─────────────────────────────────────────────────────────────


def _repair_candidates(text: str):
    """Ways to close a JSON object that was cut off mid-reply.

    First what is there with every open string and bracket closed; then,
    in case the cut fell inside a key or after a colon, the same thing cut
    back to each of the last few commas (dropping the unfinished item).
    """
    stack: list[str] = []
    in_string = False
    escaped = False
    cuts: list[tuple[int, str]] = []  # (position of a comma, closers needed there)
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if stack:
                stack.pop()
        elif ch == ",":
            cuts.append((i, "".join(reversed(stack))))
    closers = "".join(reversed(stack))
    body = (text + '"') if in_string else text
    yield body.rstrip().rstrip(",") + closers
    for position, tail in reversed(cuts[-8:]):
        yield text[:position] + tail


def parse_json_text(text: str) -> dict | None:
    """Pull a JSON object out of a model reply, tolerating fences and cut-offs."""
    if not text:
        return None
    text = text.strip()
    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0]
    elif text.startswith("```"):
        text = text.split("```", 2)[1] if text.count("```") >= 2 else text.strip("`")
    start = text.find("{")
    if start < 0:
        return None
    end = text.rfind("}")
    candidates = []
    if end > start:
        candidates.append(text[start:end + 1])
    candidates.extend(_repair_candidates(text[start:]))
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except ValueError:  # includes json.JSONDecodeError
            continue
        if isinstance(value, dict):
            return value
    return None


# Kept under the old private name for callers and tests that import it.
_parse_json_text = parse_json_text


@dataclass
class LLMResult:
    data: dict | None
    model: str = ""
    text: str = ""
    usage: dict = field(default_factory=dict)
    truncated: bool = False


# The largest prompt one request may carry. Measured on Groq's free tier: a
# model admits 8,000 tokens a minute, of which 7,000 may be input, and a
# request whose prompt is larger than that is refused outright (HTTP 413)
# however long it waits. The size of the reply does not count towards
# admission. Everything that builds a prompt keeps it under this.
PROMPT_TOKEN_LIMIT = 6400
# What the chat format itself adds to a request (measured: 71 to 75 tokens).
_MESSAGE_OVERHEAD = 80


def estimate_tokens(*texts: str) -> int:
    """How many tokens some text is, from what it is made of.

    Fitted to counts the API reported for evidence digests, JSON and prose:
    a letter is about a quarter of a token, a digit nearly a whole one (so
    timestamps are expensive), punctuation about half, and spaces are free.
    That fit is within 1% on all of them; 4% is added, because an estimate
    that is too low costs a refused request and one too high costs nothing.
    """
    tokens = 0.0
    for text in texts:
        if not text:
            continue
        letters = sum(1 for c in text if c.isalpha())
        digits = sum(1 for c in text if c.isdigit())
        spaces = sum(1 for c in text if c.isspace())
        other = len(text) - letters - digits - spaces
        tokens += 0.255 * letters + 0.917 * digits + 0.505 * other
    return int(tokens * 1.04) + 8


def prompt_tokens(system: str, user: str) -> int:
    """The size of a whole request's prompt: both messages and the format."""
    return estimate_tokens(system, user) + _MESSAGE_OVERHEAD


# A text model that is busy is free again within a minute. Using the vision
# model for a text job instead saves that wait but spends budget that could
# have described footage: it is treated as this many seconds further away,
# which is more than a busy text model can ever be.
_VISION_RELUCTANCE = 90.0


def _order_by_wait(models: list[str], estimate: int, input_estimate: int,
                   patience: float) -> list[str]:
    """Prefer the first model that can go within `patience` seconds; if none
    can, start with whichever is free soonest.

    The vision model, when it is only a fallback, counts as further away
    than it is: a busy text model is waited for rather than replaced by it.
    It is still used when the text models are out of budget for the day.
    """
    usable = [m for m in models if not is_unavailable(m)] or list(models)
    waits = {m: limiter_for(m).time_until(estimate, input_estimate) for m in usable}
    if models and models[0] != settings.vision_model and len(usable) > 1:
        if settings.vision_model in waits:
            waits[settings.vision_model] += _VISION_RELUCTANCE
    for name in usable:
        if waits[name] <= patience:
            return [name] + [m for m in usable if m != name]
    return sorted(usable, key=lambda m: waits[m])


def chat_json_full(
    system: str,
    user: str,
    *,
    role: str | None = None,
    model: str | None = None,
    max_tokens: int = 1200,
    expect_output: int | None = None,
    temperature: float = 0.0,
    reasoning_effort: str = "low",
    patience: float = 25.0,
    what: str = "LLM call",
) -> LLMResult:
    """Text-only JSON completion with model fallback.

    Args:
        role: which job this is (see `models_for`); decides the model order.
        model: try this model first.
        max_tokens: hard cap on the reply. Reasoning models spend part of it
            thinking, so leave room.
        expect_output: typical reply size, for pacing (defaults to half the cap).
        patience: seconds to wait for the preferred model's per-minute budget
            before using the next one that is free.

    Raises DailyQuotaError only when every candidate model is out of budget.
    """
    candidates = models_for(role, model)
    input_estimate = prompt_tokens(system, user)
    estimate = input_estimate + (expect_output if expect_output is not None else max_tokens // 2)
    out_of_budget = 0
    if input_estimate > PROMPT_TOKEN_LIMIT + 300:
        # The caller should have kept it smaller; say so where it can be seen.
        logger.error(
            f"{what}: the prompt is about {input_estimate} tokens, more than one request "
            f"can carry ({PROMPT_TOKEN_LIMIT}). It will probably be refused."
        )

    ordered = _order_by_wait(candidates, estimate, input_estimate, patience)
    for name in ordered:
        payload: dict = {
            "model": name,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }
        if name.startswith("openai/gpt-oss"):
            # Reasoning tokens count against max_tokens and the quota.
            payload["reasoning_effort"] = reasoning_effort
        try:
            data = _post(payload, what, estimate, input_estimate)
        except DailyQuotaError as e:
            out_of_budget += 1
            mark_unavailable(name, e.retry_after or 1800, "daily token budget used up")
            continue
        except ModelUnavailableError as e:
            mark_unavailable(name, 24 * 3600, str(e)[:120])
            continue
        if not data:
            continue
        try:
            choice = data["choices"][0]
            text = choice["message"].get("content") or ""
        except (KeyError, IndexError, TypeError):
            continue
        truncated = choice.get("finish_reason") == "length"
        parsed = parse_json_text(text)
        if parsed is not None:
            if truncated:
                logger.warning(f"{what}: {name} reply was cut off at {max_tokens} tokens.")
            return LLMResult(parsed, name, text, data.get("usage") or {}, truncated)
        logger.warning(
            f"{what}: {name} returned no usable JSON"
            + (" (reply cut off)" if truncated else "") + "."
        )

    if out_of_budget and out_of_budget == len(ordered):
        raise DailyQuotaError("Every model for this task has used its free daily budget")
    return LLMResult(None)


def chat_json(
    system: str,
    user: str,
    *,
    model: str | None = None,
    role: str | None = None,
    max_tokens: int = 1200,
    what: str = "LLM call",
    **kwargs,
) -> dict | None:
    """`chat_json_full` returning just the parsed object (or None)."""
    return chat_json_full(
        system, user, model=model, role=role, max_tokens=max_tokens, what=what, **kwargs
    ).data


def chat_vision_json(
    prompt: str,
    image_b64: str,
    *,
    max_tokens: int = 500,
    what: str = "Vision call",
) -> LLMResult:
    """Show one JPEG (base64) to the vision model and get a JSON object back.

    Raises DailyQuotaError when the vision model's daily budget is spent:
    there is only one vision model, so there is nothing to fall back to.
    """
    name = settings.vision_model
    # Text is about 4 characters a token; the image is a flat charge.
    input_estimate = IMAGE_RATE_CHARGE + len(prompt) // 4 + 20
    estimate = input_estimate + max_tokens * 3 // 5
    payload = {
        "model": name,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
        ]}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }
    try:
        data = _post(payload, what, estimate, input_estimate, has_image=True)
    except ModelUnavailableError as e:
        mark_unavailable(name, 24 * 3600, str(e)[:120])
        return LLMResult(None, name)
    if not data:
        return LLMResult(None, name)
    try:
        choice = data["choices"][0]
        text = (choice["message"].get("content") or "").strip()
    except (KeyError, IndexError, TypeError):
        return LLMResult(None, name)
    return LLMResult(
        parse_json_text(text), name, text, data.get("usage") or {},
        choice.get("finish_reason") == "length",
    )
