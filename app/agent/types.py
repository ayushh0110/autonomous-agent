"""Types shared by the orchestrator, the tool agent and deep research."""

from __future__ import annotations

import re
import threading
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

# A pipeline reports progress by calling this with small JSON-able dicts,
# e.g. {"type": "tool_call", "tool": "weather", "args": {...}}.
# The streaming endpoint forwards them to the browser as SSE events.
EventSink = Callable[[dict[str, Any]], None]


_EMPHASIS_RE = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1")


def plain_text(answer: str) -> str:
    """Strip **bold** / __bold__ markers; the chat UI renders raw text."""
    return _EMPHASIS_RE.sub(r"\2", answer)


def emit_event(sink: EventSink | None, event_type: str, **payload: Any) -> None:
    """Send an event if a sink is attached; never let a sink error break a request."""
    if sink is None:
        return
    try:
        sink({"type": event_type, **payload})
    except Exception:  # pragma: no cover - defensive
        pass


class EventCollector:
    """An event sink that keeps every event and forwards it to another sink.

    The orchestrator wraps the request's sink in one of these so it can build
    the trace afterwards, including events from tools running in other
    threads (deep_research topics).
    """

    def __init__(self, forward: EventSink | None = None) -> None:
        self._forward = forward
        self._lock = threading.Lock()
        self.events: list[dict[str, Any]] = []

    def __call__(self, event: dict[str, Any]) -> None:
        with self._lock:
            self.events.append(event)
        if self._forward is not None:
            try:
                self._forward(event)
            except Exception:  # pragma: no cover - defensive
                pass

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self.events)


@dataclass
class TraceStep:
    """One observable step of a request (shown in the UI's trace)."""

    kind: str                      # "tool" | "topic" | "answer" | "critic" | "refine"
    label: str                     # human-readable description
    tool: str | None = None
    args: dict[str, Any] | None = None
    output: str | None = None      # truncated preview
    ok: bool = True
    cached: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class ChatTurn:
    """One prior message of the conversation."""

    role: str      # "user" | "assistant"
    content: str


@dataclass
class PipelineResult:
    """Final result of handling one query."""

    answer: str
    decision: str                              # what the LLM chose: "direct" | "tools" | "research"
    source: str = "agent"                      # "agent" | "fallback" | "error"
    plan: list[str] = field(default_factory=list)   # actions taken, in order
    trace: list[TraceStep] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    confidence: str = "unverified"             # "high" | "medium" | "low" | "unverified"
    refinements: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    cache_hits: int = 0
    latency_ms: int = 0
    request_id: str = ""
    quota: dict[str, Any] | None = None        # quota meter snapshot after this request

    @property
    def steps_taken(self) -> int:
        return len(self.trace)
