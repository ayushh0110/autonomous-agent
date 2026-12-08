"""Per-request context: a request id for log correlation and usage counters.

Both live in ``contextvars`` so any code running for a request (including
worker threads started through :func:`submit_in_context`) can read them
without passing them through every call.
"""

from __future__ import annotations

import contextvars
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

T = TypeVar("T")

_request_id: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")
_stats: contextvars.ContextVar["RequestStats | None"] = contextvars.ContextVar(
    "request_stats", default=None,
)
# A visitor's own Groq key for this request only (None → the shared key pool).
_user_api_key: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "user_api_key", default=None,
)
# Where progress events for the current request go (see app.agent.types.EventSink).
# Lets code deep in the call stack, like the deep_research tool, report progress
# without the sink being threaded through every signature.
_event_sink: contextvars.ContextVar[Callable[[dict[str, Any]], None] | None] = (
    contextvars.ContextVar("event_sink", default=None)
)


@dataclass
class RequestStats:
    """Thread-safe usage counters for one request."""

    llm_calls: int = 0
    tool_calls: int = 0
    cache_hits: int = 0
    own_key_quota: dict[str, Any] | None = None  # quota of the visitor's key, if used
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, *, llm_calls: int = 0, tool_calls: int = 0, cache_hits: int = 0) -> None:
        with self._lock:
            self.llm_calls += llm_calls
            self.tool_calls += tool_calls
            self.cache_hits += cache_hits

    def set_own_key_quota(self, snapshot: dict[str, Any]) -> None:
        with self._lock:
            self.own_key_quota = snapshot


def start_request(request_id: str | None = None, user_api_key: str | None = None) -> str:
    """Begin a request in the current context: new id, fresh counters, and the
    visitor's own API key if they supplied one."""
    rid = request_id or uuid.uuid4().hex[:8]
    _request_id.set(rid)
    _stats.set(RequestStats())
    _user_api_key.set(user_api_key or None)
    return rid


def current_user_api_key() -> str | None:
    return _user_api_key.get()


def current_request_id() -> str:
    return _request_id.get()


def current_stats() -> RequestStats | None:
    return _stats.get()


def set_event_sink(sink: Callable[[dict[str, Any]], None] | None) -> contextvars.Token:
    """Install the current request's event sink; returns a token for reset_event_sink."""
    return _event_sink.set(sink)


def reset_event_sink(token: contextvars.Token) -> None:
    _event_sink.reset(token)


def current_event_sink() -> Callable[[dict[str, Any]], None] | None:
    return _event_sink.get()


def submit_in_context(
    pool: ThreadPoolExecutor, fn: Callable[..., T], *args: Any, **kwargs: Any,
) -> Future[T]:
    """Submit *fn* to *pool* so it runs with a copy of the caller's context.

    Plain ``pool.submit`` would run it with an empty context, losing the
    request id and counters. Each call gets its own context copy, because one
    Context object cannot be entered by two threads at once.
    """
    ctx = contextvars.copy_context()
    return pool.submit(ctx.run, fn, *args, **kwargs)
