"""Pydantic models for API request / response payloads."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from app.agent.types import PipelineResult

MAX_HISTORY_MESSAGES = 20
MAX_HISTORY_MESSAGE_CHARS = 4000


class HistoryMessage(BaseModel):
    """One earlier message of the conversation."""

    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=MAX_HISTORY_MESSAGE_CHARS)


class ChatRequest(BaseModel):
    """Incoming chat request."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The user's question or instruction.",
        examples=["What is Python?"],
    )
    history: list[HistoryMessage] = Field(
        default_factory=list,
        max_length=MAX_HISTORY_MESSAGES,
        description=(
            "Earlier messages of this conversation, oldest first, not including "
            "the current query. The server uses the most recent MAX_HISTORY_TURNS."
        ),
    )
    profile_context: list[dict[str, Any]] | None = Field(
        default=None,
        description="User profile memory entries from localStorage (name, preferences, etc.).",
    )
    session_context: list[dict[str, Any]] | None = Field(
        default=None,
        description="Session context entries from sessionStorage (references, tasks).",
    )


class TraceStepModel(BaseModel):
    """One step of what the agent did (tool call, answer check, …)."""

    kind: str
    label: str
    tool: str | None = None
    args: dict[str, Any] | None = None
    output: str | None = None
    ok: bool = True
    cached: bool = False


class ChatResponse(BaseModel):
    """Outgoing chat response with agent metadata."""

    response: str = Field(..., description="The agent's answer.")
    source: str = Field(
        default="agent",
        description="'agent' normally; 'fallback' or 'error' when no proper answer was produced.",
    )
    decision: str = Field(
        default="direct",
        description=(
            "What the LLM chose to do: 'direct' (answered itself), 'tools' (called tools) "
            "or 'research' (called deep_research)."
        ),
    )
    tools_used: list[str] = Field(default_factory=list, description="Tools called for this request.")
    steps_taken: int = Field(default=0, description="Number of steps in the trace.")
    plan: list[str] = Field(default_factory=list, description="The actions taken, in order.")
    trace: list[TraceStepModel] = Field(default_factory=list, description="Detailed steps.")
    confidence: str = Field(
        default="unverified",
        description=(
            "Critic verdict 'high' | 'medium' | 'low' when the answer was checked against "
            "tool results; 'unverified' when there was nothing to check or the check failed."
        ),
    )
    refinements: int = Field(default=0, description="Rewrites applied after the answer check.")
    llm_calls: int = Field(default=0, description="LLM API calls made for this request.")
    tool_calls: int = Field(default=0, description="Tool executions (excluding cache hits).")
    cache_hits: int = Field(default=0, description="Tool calls served from the request cache.")
    latency_ms: int = Field(default=0, description="Server-side processing time.")
    request_id: str = Field(default="", description="Id that tags this request's log lines.")
    quota: dict[str, Any] | None = Field(
        default=None,
        description="Free-tier quota after this request: the shared pool, or the visitor's own key.",
    )
    memory_extraction: dict[str, Any] | None = Field(
        default=None,
        description="Extracted memory from this message (for the frontend to store).",
    )

    @classmethod
    def from_result(
        cls, result: "PipelineResult", memory_extraction: dict[str, Any] | None = None,
    ) -> "ChatResponse":
        return cls(
            response=result.answer,
            source=result.source,
            decision=result.decision,
            tools_used=result.tools_used,
            steps_taken=result.steps_taken,
            plan=result.plan,
            trace=[TraceStepModel(**step.to_dict()) for step in result.trace],
            confidence=result.confidence,
            refinements=result.refinements,
            llm_calls=result.llm_calls,
            tool_calls=result.tool_calls,
            cache_hits=result.cache_hits,
            latency_ms=result.latency_ms,
            request_id=result.request_id,
            quota=result.quota,
            memory_extraction=memory_extraction,
        )
