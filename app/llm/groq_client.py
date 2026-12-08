"""Groq LLM client — wrapper over the OpenAI-compatible chat completions API.

Features:
- Native tool calling (``tools`` / ``tool_choice`` / parallel tool calls)
- Multi-key rotation, most-rested key first
- Proactive per-key throttling (thread-safe) to avoid 429s
- On 429, the key is benched for Groq's "try again in Xs" hint and the
  request moves to another key; it only waits when every key is benched
- Counts successful calls into the current request's stats
- Tracks the shared keys' free-tier quota (see app/llm/quota.py)
- A visitor's own key (set per request in app.request_context) bypasses the
  shared pool entirely and is never stored or logged
"""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any, Mapping

import httpx

from app.config import Settings
from app.llm.quota import QuotaTracker, parse_duration
from app.request_context import current_stats, current_user_api_key

logger = logging.getLogger(__name__)

_DEFAULT_RETRY_DELAY = 1.0  # fallback delay (seconds) when Groq gives no hint
_MAX_KEY_WAIT_S = 30.0      # longest a request waits for a benched key; beyond that, fail fast
_MAX_BENCH_S = 3600.0       # longest a key is benched (daily limits can be hours away)
_USER_KEY_RETRIES = 3

# Shape of a Groq API key (used to reject junk before it reaches Groq)
USER_KEY_RE = re.compile(r"^gsk_[A-Za-z0-9]{20,200}$")

Message = dict[str, Any]


class ToolUseFailedError(RuntimeError):
    """The model produced a malformed tool call (Groq ``tool_use_failed``)."""


class RateLimitedError(RuntimeError):
    """Every usable API key is rate-limited for longer than a request should wait."""

    def __init__(self, retry_after: float, own_key: bool = False) -> None:
        whose = "Your Groq API key is" if own_key else "All Groq API keys are"
        super().__init__(f"{whose} rate-limited; retry in {retry_after:.0f}s")
        self.retry_after = retry_after
        self.own_key = own_key


class InvalidApiKeyError(RuntimeError):
    """Groq rejected the visitor's own API key."""


def _supports_reasoning_effort(model_id: str) -> bool:
    """gpt-oss models accept low/medium/high reasoning effort on Groq."""
    return model_id.startswith("openai/gpt-oss")


class GroqClient:
    """Synchronous client for the Groq chat completions endpoint."""

    def __init__(self, settings: Settings) -> None:
        self._api_keys: list[str] = list(settings.groq_api_keys) or [settings.groq_api_key]
        self._key_index: int = 0
        self._model: str = settings.groq_model
        self._url: str = settings.groq_api_url
        self._reasoning_effort = settings.reasoning_effort
        self._timeout = settings.llm_timeout_s
        self._min_gap = settings.llm_min_request_gap_s
        # Enough attempts to try every key and still wait for benched ones
        self._max_retries = max(1, settings.llm_max_retries, len(self._api_keys) + 4)
        # Track last-use time PER KEY so each key gets proper rest
        self._key_last_used: dict[int, float] = {i: 0.0 for i in range(len(self._api_keys))}
        # When a key may be used again after a 429 (monotonic time; 0 = now)
        self._key_blocked_until: dict[int, float] = {i: 0.0 for i in range(len(self._api_keys))}
        # Guards key selection + timestamps; requests run in parallel threads
        self._lock = threading.Lock()
        self._daily_token_limit = settings.groq_daily_token_limit
        self.quota = QuotaTracker(len(self._api_keys), settings.groq_daily_token_limit)
        self._probe_lock = threading.Lock()
        logger.info("GroqClient initialized with %d API key(s)", len(self._api_keys))

    @property
    def model(self) -> str:
        return self._model

    # ----- public API -----

    def complete(
        self,
        messages: list[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        parallel_tool_calls: bool = True,
        model: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> Message:
        """Send a conversation and return the assistant message dict.

        The returned dict has ``content`` (str or None) and, when the model
        called tools, ``tool_calls`` in the OpenAI format.

        Raises:
            ToolUseFailedError: the model emitted an invalid tool call.
            RuntimeError: network/API errors (after retries for 429).
        """
        model_id = model or self._model
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self._reasoning_effort and _supports_reasoning_effort(model_id):
            payload["reasoning_effort"] = self._reasoning_effort
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice or "auto"
            payload["parallel_tool_calls"] = parallel_tool_calls
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        data = self._post(payload)
        message = self._extract_message(data)
        stats = current_stats()
        if stats is not None:
            stats.add(llm_calls=1)
        return message

    def chat(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        json_mode: bool = False,
        model: str | None = None,
    ) -> str:
        """Multi-turn chat without tools; returns the assistant text."""
        message = self.complete(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
            model=model,
        )
        return message.get("content") or ""

    def generate_response(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        model: str | None = None,
    ) -> str:
        """Single-shot convenience wrapper around :meth:`chat`."""
        messages: list[Message] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages, temperature=temperature, max_tokens=max_tokens, model=model)

    # ----- HTTP -----

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        user_key = current_user_api_key()
        if user_key:
            return self._post_with_user_key(payload, user_key)

        tracks_quota = payload.get("model") == self._model  # quota meter = answering model
        key_idx, current_key = self._acquire_key()
        headers = {
            "Authorization": f"Bearer {current_key}",
            "Content-Type": "application/json",
        }
        last_exc: Exception | None = None

        for attempt in range(1, self._max_retries + 1):
            try:
                response = httpx.post(
                    self._url, json=payload, headers=headers, timeout=self._timeout,
                )
                response.raise_for_status()
                data = response.json()
                if tracks_quota:
                    self.quota.record_response(key_idx, response.headers, _total_tokens(data))
                return data

            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                body = exc.response.text

                if status == 400 and "tool_use_failed" in body:
                    logger.warning("Groq rejected a malformed tool call from the model")
                    raise ToolUseFailedError("Model produced an invalid tool call") from exc

                if status == 429 and tracks_quota:
                    self.quota.record_rate_limit(key_idx, body)

                if status == 429 and attempt < self._max_retries:
                    # Groq's hint, but at least an exponential backoff: when parallel
                    # requests compete for the same per-minute token budget, short
                    # hints alone just lead to another 429.
                    delay = max(
                        self._parse_retry_delay(body, attempt),
                        _DEFAULT_RETRY_DELAY * 2 ** (attempt - 1),
                    )
                    self._bench_key(key_idx, delay)
                    logger.warning(
                        "Rate limited (429) on key %d, attempt %d/%d — key benched for %.1fs",
                        key_idx + 1, attempt, self._max_retries, delay,
                    )
                    key_idx, current_key = self._acquire_key()
                    headers["Authorization"] = f"Bearer {current_key}"
                    last_exc = exc
                    continue

                logger.error("Groq API returned %s: %s", status, body[:500])
                raise RuntimeError(f"Groq API error (HTTP {status})") from exc

            except httpx.RequestError as exc:
                logger.error("Network error contacting Groq: %s", exc)
                raise RuntimeError("Failed to reach Groq API") from exc

        raise RateLimitedError(self._seconds_until_a_key_frees()) from last_exc

    def _post_with_user_key(self, payload: dict[str, Any], user_key: str) -> dict[str, Any]:
        """Call Groq with a visitor's own key: no pool rotation, no shared quota.

        The key's quota (from the response headers) is attached to the current
        request's stats so the response can show it. The key itself is never
        logged; error messages don't include it.
        """
        headers = {"Authorization": f"Bearer {user_key}", "Content-Type": "application/json"}
        for attempt in range(1, _USER_KEY_RETRIES + 1):
            try:
                response = httpx.post(self._url, json=payload, headers=headers, timeout=self._timeout)
            except httpx.RequestError as exc:
                logger.error("Network error contacting Groq: %s", type(exc).__name__)
                raise RuntimeError("Failed to reach Groq API") from None

            if response.status_code == 200:
                stats = current_stats()
                if stats is not None and payload.get("model") == self._model:
                    stats.set_own_key_quota(self._own_key_snapshot(response.headers))
                return response.json()

            body = response.text
            if response.status_code == 401:
                logger.warning("Visitor's own Groq key was rejected (401)")
                raise InvalidApiKeyError("Groq rejected the API key")
            if response.status_code == 400 and "tool_use_failed" in body:
                raise ToolUseFailedError("Model produced an invalid tool call")
            if response.status_code == 429:
                delay = self._parse_retry_delay(body, attempt)
                if delay > _MAX_KEY_WAIT_S or attempt == _USER_KEY_RETRIES:
                    raise RateLimitedError(delay, own_key=True)
                logger.warning("Visitor's own key rate-limited; retrying in %.1fs", delay)
                time.sleep(delay)
                continue
            logger.error("Groq API returned %s for a visitor's key: %s", response.status_code, body[:300])
            raise RuntimeError(f"Groq API error (HTTP {response.status_code})")
        raise RateLimitedError(_DEFAULT_RETRY_DELAY, own_key=True)  # pragma: no cover

    # ----- quota -----

    def quota_snapshot(self) -> dict[str, Any]:
        """Free-tier status of the shared key pool, for the quota meter."""
        now = time.monotonic()
        with self._lock:
            waits = [max(0.0, self._key_blocked_until[i] - now) for i in range(len(self._api_keys))]
        return self.quota.snapshot(waits)

    def probe_stale_keys(self, max_age_s: float = 600.0) -> int:
        """Refresh quota data for shared keys not heard from in *max_age_s*.

        One tiny request per stale key (a few dozen tokens). Returns how many
        keys were probed; concurrent calls don't probe twice.
        """
        if not self._probe_lock.acquire(blocking=False):
            return 0
        try:
            cutoff = time.time() - max_age_s
            stale = [i for i in range(len(self._api_keys)) if self.quota.last_observed(i) < cutoff]
            for idx in stale:
                try:
                    response = self._probe(self._api_keys[idx])
                except httpx.RequestError:
                    continue
                if response.status_code == 200:
                    self.quota.record_probe(idx, response.headers)
                elif response.status_code == 429:
                    self.quota.record_rate_limit(idx, response.text)
                    self._bench_key(idx, self._parse_retry_delay(response.text, 1))
            return len(stale)
        finally:
            self._probe_lock.release()

    def check_user_key(self, user_key: str) -> dict[str, Any]:
        """Validate a visitor's key with one tiny request and return its quota.

        Raises InvalidApiKeyError if Groq rejects it.
        """
        try:
            response = self._probe(user_key)
        except httpx.RequestError:
            raise RuntimeError("Failed to reach Groq API") from None
        if response.status_code == 401:
            raise InvalidApiKeyError("Groq rejected the API key")
        if response.status_code == 429:
            snapshot = self._own_key_snapshot(response.headers)
            snapshot.update(status="exhausted", available_in_s=round(
                self._parse_retry_delay(response.text, 1)))
            return snapshot
        if response.status_code != 200:
            raise RuntimeError(f"Groq API error (HTTP {response.status_code})")
        return self._own_key_snapshot(response.headers)

    def _probe(self, key: str) -> httpx.Response:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 8,
        }
        if self._reasoning_effort and _supports_reasoning_effort(self._model):
            payload["reasoning_effort"] = self._reasoning_effort
        return httpx.post(
            self._url, json=payload, timeout=self._timeout,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )

    def _own_key_snapshot(self, headers: Mapping[str, str]) -> dict[str, Any]:
        tracker = QuotaTracker(1, self._daily_token_limit)
        tracker.record_probe(0, headers)
        return tracker.snapshot(mode="own_key")

    # ----- key rotation / throttling -----

    def _acquire_key(self) -> tuple[int, str]:
        """Reserve the most-rested key for one API call (thread-safe).

        Skips keys benched after a 429, picks the one with the oldest
        last-use time and enforces the per-key minimum gap. If every key is
        benched, it waits for the one that frees up first, unless that is
        more than ``_MAX_KEY_WAIT_S`` away (e.g. a daily limit), in which case
        it raises :class:`RateLimitedError` instead of hanging. The slot is
        reserved under the lock (its timestamp is set to when the call will
        actually go out), so concurrent callers spread across keys instead
        of piling onto one; the wait itself happens outside the lock.
        """
        with self._lock:
            now = time.monotonic()
            free = [i for i, until in self._key_blocked_until.items() if until <= now]
            if free:
                idx = min(free, key=lambda i: self._key_last_used[i])
                ready_at = now
            else:
                idx = min(self._key_blocked_until, key=lambda i: self._key_blocked_until[i])
                ready_at = self._key_blocked_until[idx]
                if ready_at - now > _MAX_KEY_WAIT_S:
                    raise RateLimitedError(ready_at - now)
            last_used = self._key_last_used[idx]
            if last_used > 0:
                ready_at = max(ready_at, last_used + self._min_gap)
            wait = min(max(0.0, ready_at - now), _MAX_KEY_WAIT_S)
            self._key_last_used[idx] = now + wait
            self._key_index = idx

        if wait > 0:
            logger.debug("Throttling key %d: waiting %.2fs", idx, wait)
            time.sleep(wait)
        return idx, self._api_keys[idx]

    def _bench_key(self, idx: int, seconds: float) -> None:
        """Don't use key *idx* for *seconds* (after a 429)."""
        with self._lock:
            until = time.monotonic() + min(seconds, _MAX_BENCH_S)
            self._key_blocked_until[idx] = max(self._key_blocked_until[idx], until)

    def _seconds_until_a_key_frees(self) -> float:
        with self._lock:
            return max(0.0, min(self._key_blocked_until.values()) - time.monotonic())

    def _most_rested_idx(self) -> int:
        """Index of the key with the oldest last-use timestamp."""
        return min(self._key_last_used, key=lambda i: self._key_last_used[i])

    def _next_key(self) -> str:
        """Pick the API key that has rested the longest (most-rested-first)."""
        with self._lock:
            self._key_index = self._most_rested_idx()
            return self._api_keys[self._key_index]

    def _mark_key_used(self) -> None:
        """Record that the current key was just used."""
        with self._lock:
            self._key_last_used[self._key_index] = time.monotonic()

    # ----- parsing helpers -----

    @staticmethod
    def _extract_message(data: dict[str, Any]) -> Message:
        """Pull the assistant message from the API response."""
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            logger.error("Unexpected Groq response shape: %s", str(data)[:500])
            raise RuntimeError("Unexpected response from Groq API") from exc
        if not isinstance(message, dict):
            raise RuntimeError("Unexpected response from Groq API")
        return message

    @staticmethod
    def _parse_retry_delay(body: str, attempt: int) -> float:
        """Extract the retry delay from Groq's 429 message, else back off.

        Groq writes durations like "470ms", "3.65s", "12m0.576s" or "1h2m3s".
        """
        match = re.search(r"try again in ([0-9hms.]+)", body or "", re.IGNORECASE)
        delay = parse_duration(match.group(1)) if match else None
        if delay is not None:
            return delay + 0.5  # small buffer to avoid hitting the limit again
        return _DEFAULT_RETRY_DELAY * (2 ** (attempt - 1))


def _total_tokens(data: dict[str, Any]) -> int | None:
    usage = data.get("usage") if isinstance(data, dict) else None
    total = usage.get("total_tokens") if isinstance(usage, dict) else None
    return total if isinstance(total, int) else None
