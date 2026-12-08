"""Free-tier quota tracking for Groq keys.

What Groq tells us, per key and per model:
  • requests per day: limit, remaining, time to reset (exact, every response)
  • tokens per minute: limit, remaining (every response)
  • tokens per day: only inside a 429 error ("Limit 200000, Used 198299")

Daily tokens are what usually run out, so they're estimated as the highest of:
  • tokens counted from responses in the last 24 h (lost on restart)
  • requests used today × average tokens per request (survives restarts,
    because the request count comes from Groq)
  • the exact figure from a recent 429, when there is one

All of Groq's windows are rolling: capacity comes back gradually as old usage
ages out, not at midnight.
"""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Mapping

_WINDOW_S = 24 * 3600
_REPORT_FRESH_S = 30 * 60            # trust a 429's "Used N" figure for this long
_DEFAULT_TOKENS_PER_REQUEST = 1500   # until we've seen real traffic
_LOW_PERCENT = 15
_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")
_TPD_RE = re.compile(r"tokens per day \(TPD\): Limit (\d+), Used (\d+)", re.IGNORECASE)


def parse_duration(text: str | None) -> float | None:
    """Seconds in a Groq duration like "470ms", "3.65s", "12m0.5s" or "1h2m3s"."""
    if not text:
        return None
    units = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
    parts = _DURATION_PART_RE.findall(text.lower())
    if not parts:
        return None
    return sum(float(value) * units[unit] for value, unit in parts)


def _int_header(headers: Mapping[str, str], name: str) -> int | None:
    try:
        return int(headers[name])
    except (KeyError, TypeError, ValueError):
        return None


@dataclass
class KeyQuota:
    """What we know about one key's daily quota."""

    requests_limit: int | None = None
    requests_remaining: int | None = None
    observed_at: float = 0.0                       # time.time() of the last observation
    tpd_limit: int | None = None                   # learned from a 429
    tpd_used: int | None = None                    # from a 429, with its time
    tpd_reported_at: float = 0.0
    token_events: deque = field(default_factory=deque)  # (time, tokens)

    def record_headers(self, headers: Mapping[str, str], now: float) -> None:
        limit = _int_header(headers, "x-ratelimit-limit-requests")
        remaining = _int_header(headers, "x-ratelimit-remaining-requests")
        if limit is not None and remaining is not None:
            self.requests_limit, self.requests_remaining = limit, remaining
            self.observed_at = now

    def requests_used(self) -> int | None:
        if self.requests_limit is None or self.requests_remaining is None:
            return None
        return max(0, self.requests_limit - self.requests_remaining)


class QuotaTracker:
    """Daily quota of a set of keys (thread-safe)."""

    def __init__(self, key_count: int, daily_token_limit: int) -> None:
        self._keys = [KeyQuota() for _ in range(max(1, key_count))]
        self._daily_token_limit = daily_token_limit
        self._lock = threading.Lock()
        self._tokens_seen = 0
        self._requests_seen = 0

    # ── Recording ──────────────────────────────────────────────────────

    def record_response(self, idx: int, headers: Mapping[str, str], total_tokens: int | None) -> None:
        now = time.time()
        with self._lock:
            key = self._keys[idx]
            key.record_headers(headers, now)
            if total_tokens:
                key.token_events.append((now, total_tokens))
                self._tokens_seen += total_tokens
                self._requests_seen += 1

    def record_probe(self, idx: int, headers: Mapping[str, str]) -> None:
        """Headers from a tiny status request (its tokens don't skew the average)."""
        with self._lock:
            self._keys[idx].record_headers(headers, time.time())

    def record_rate_limit(self, idx: int, body: str) -> None:
        """Learn the exact daily token figures when Groq reports them in a 429."""
        match = _TPD_RE.search(body or "")
        if not match:
            return
        with self._lock:
            key = self._keys[idx]
            key.tpd_limit = int(match.group(1))
            key.tpd_used = int(match.group(2))
            key.tpd_reported_at = time.time()

    def last_observed(self, idx: int) -> float:
        with self._lock:
            return self._keys[idx].observed_at

    # ── Reporting ──────────────────────────────────────────────────────

    def snapshot(self, unavailable_for: list[float] | None = None, mode: str = "shared") -> dict[str, Any]:
        """Pool summary for the UI.

        unavailable_for: per key, seconds until it may be used again after a
        429 (0 when usable). Supplied by the client that benches keys.
        """
        now = time.time()
        waits = unavailable_for or [0.0] * len(self._keys)
        with self._lock:
            avg = (
                self._tokens_seen / self._requests_seen
                if self._requests_seen else _DEFAULT_TOKENS_PER_REQUEST
            )
            tokens_used = tokens_limit = 0
            req_used = req_limit = 0
            reported_keys = 0
            for key in self._keys:
                while key.token_events and key.token_events[0][0] < now - _WINDOW_S:
                    key.token_events.popleft()
                limit = key.tpd_limit or self._daily_token_limit
                estimates = [sum(t for _, t in key.token_events)]
                used_requests = key.requests_used()
                if used_requests is not None:
                    estimates.append(int(used_requests * avg))
                    req_used += used_requests
                    req_limit += key.requests_limit or 0
                    reported_keys += 1
                if key.tpd_used is not None and now - key.tpd_reported_at < _REPORT_FRESH_S:
                    estimates.append(key.tpd_used)
                tokens_used += min(limit, max(estimates))
                tokens_limit += limit

        fractions_left = [1 - tokens_used / tokens_limit] if tokens_limit else []
        if req_limit:
            fractions_left.append(1 - req_used / req_limit)
        percent_left = max(0, round(100 * min(fractions_left))) if fractions_left else 100

        available = sum(1 for w in waits if w <= 0)
        soonest = min((w for w in waits if w > 0), default=0.0)
        if available == 0:
            status = "exhausted"
        elif available < len(waits):
            status = "limited"
        elif percent_left <= _LOW_PERCENT:
            status = "low"
        else:
            status = "ok"

        return {
            "mode": mode,
            "status": status,
            "percent_left": percent_left,
            "tokens": {"used": tokens_used, "limit": tokens_limit, "estimated": True},
            "requests": (
                {"used": req_used, "limit": req_limit, "keys_reporting": reported_keys}
                if reported_keys else None
            ),
            "keys": {"total": len(waits), "available": available},
            "available_in_s": round(soonest) if available == 0 else 0,
            "refill": "rolling_24h",
            "updated_at": int(now),
        }
