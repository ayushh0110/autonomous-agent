"""Tool-calling agent built on the LLM's native function calling.

One loop replaces the old planner → per-step agent → synthesizer chain:

    turn 1..N:  LLM (with tool definitions) → either a final answer, or one
                or more tool calls → tools run (in parallel) → results go
                back as ``tool`` messages
    last turn:  tools are withheld, so the model must answer

Limits: ``max_steps`` LLM turns and ``max_tool_calls`` tool executions per
run. Calls beyond the budget get an error result instead of running, so
every tool call id still receives a response (the API requires that).
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Sequence

from app.agent.prompts import FORCE_FINAL_MESSAGE, TOOL_LIMIT_RESULT
from app.agent.types import EventSink, emit_event
from app.llm.groq_client import GroqClient, InvalidApiKeyError, RateLimitedError, ToolUseFailedError
from app.request_context import current_stats, submit_in_context
from app.tools.base_tool import BaseTool
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

_UNAVAILABLE_ANSWER = "The AI service is currently unavailable. Please try again in a moment."
_FALLBACK_ANSWER = (
    "I wasn't able to put together a complete answer this time. "
    "Could you try rephrasing the question?"
)
_MAX_TOOL_USE_FAILURES = 2  # after this many malformed tool calls, stop offering tools


@dataclass
class ToolCallRecord:
    """One tool call made during a run."""

    id: str
    tool: str
    args: dict[str, Any]
    output: str          # what the LLM saw (truncated)
    ok: bool
    cached: bool = False
    executed: bool = True  # False when rejected (budget) or arguments were invalid


@dataclass
class AgentRun:
    """Outcome of one agent run."""

    answer: str
    status: str                       # "ok" | "fallback" | "error"
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    turns: int = 0

    @property
    def successful_calls(self) -> list[ToolCallRecord]:
        return [c for c in self.tool_calls if c.ok]

    @property
    def executed_count(self) -> int:
        return sum(1 for c in self.tool_calls if c.executed and not c.cached)


class ToolAgent:
    """Runs an LLM conversation with native tool calling."""

    def __init__(
        self,
        llm: GroqClient,
        tools: Sequence[BaseTool],
        *,
        max_steps: int = 5,
        max_tool_calls: int = 4,
        tool_result_max_chars: int = 4000,
        tool_workers: int = 8,
    ) -> None:
        self._llm = llm
        self.registry = ToolRegistry(tools)
        self._specs = self.registry.function_specs()
        self._max_steps = max(1, max_steps)
        self._max_tool_calls = max(0, max_tool_calls)
        self._result_max_chars = tool_result_max_chars
        self._pool = ThreadPoolExecutor(max_workers=tool_workers, thread_name_prefix="tool")
        logger.info(
            "ToolAgent ready | tools=%s | max_steps=%d | max_tool_calls=%d",
            self.registry.tool_names, self._max_steps, self._max_tool_calls,
        )

    # ── Public API ─────────────────────────────────────────────────────

    def run(
        self,
        messages: list[dict[str, Any]],
        *,
        use_tools: bool = True,
        require_tool_first: bool = False,
        tool_cache: dict[str, str] | None = None,
        emit: EventSink | None = None,
        max_steps: int | None = None,
        max_tool_calls: int | None = None,
        temperature: float = 0.3,
        max_tokens: int = 1500,
    ) -> AgentRun:
        """Run the loop on *messages* (``[system, *history, user]``).

        Args:
            use_tools: offer tools at all (False → a single plain answer).
            require_tool_first: force at least one tool call on the first
                turn (``tool_choice="required"``).
            tool_cache: request-scoped dedup cache; None → fresh per run.
            emit: optional event sink for live progress.
        """
        steps = max_steps or self._max_steps
        budget = self._max_tool_calls if max_tool_calls is None else max(0, max_tool_calls)
        cache = tool_cache if tool_cache is not None else {}
        msgs = list(messages)
        records: list[ToolCallRecord] = []
        tool_use_failures = 0

        for turn in range(1, steps + 1):
            remaining = budget - sum(1 for r in records if r.executed and not r.cached)
            offer_tools = (
                use_tools
                and bool(self._specs)
                and remaining > 0
                and turn < steps
                and tool_use_failures < _MAX_TOOL_USE_FAILURES
            )
            force_tool = (
                offer_tools and require_tool_first and not records and tool_use_failures == 0
            )

            try:
                message = self._llm.complete(
                    msgs,
                    tools=self._specs if offer_tools else None,
                    tool_choice=("required" if force_tool else "auto") if offer_tools else None,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except ToolUseFailedError:
                tool_use_failures += 1
                logger.warning("Turn %d: model produced a malformed tool call (%d)", turn, tool_use_failures)
                continue
            except RuntimeError as exc:
                logger.error("Turn %d: LLM call failed: %s", turn, exc)
                return AgentRun(_unavailable_answer(exc), "error", records, turn)

            calls = message.get("tool_calls") or []
            if not calls or not offer_tools:
                content = (message.get("content") or "").strip()
                if content:
                    logger.info(
                        "Answered on turn %d after %d tool call(s)", turn, len(records),
                    )
                    return AgentRun(content, "ok", records, turn)
                logger.warning("Turn %d: empty answer, asking again", turn)
                msgs.append({"role": "user", "content": FORCE_FINAL_MESSAGE})
                continue

            seen_text = "\n".join(str(m.get("content") or "") for m in msgs)
            msgs.append(_assistant_message(message, calls))
            for record in self._execute_calls(calls, remaining, cache, emit, seen_text):
                records.append(record)
                msgs.append({"role": "tool", "tool_call_id": record.id, "content": record.output})

        return self._force_final(msgs, records, steps, temperature, max_tokens)

    # ── Tool execution ─────────────────────────────────────────────────

    def _execute_calls(
        self,
        calls: list[dict[str, Any]],
        remaining: int,
        cache: dict[str, str],
        emit: EventSink | None,
        seen_text: str = "",
    ) -> list[ToolCallRecord]:
        """Run the model's tool calls; results keep the model's call order.

        *seen_text* is everything in the conversation so far; tools that
        declare ``known_url_arg`` may only be given URLs that appear in it.
        """
        stats = current_stats()
        results: list[ToolCallRecord | None] = [None] * len(calls)
        pending: list[tuple[int, str, str, dict[str, Any], str]] = []
        slots_left = remaining  # only real executions use the budget

        for i, call in enumerate(calls):
            fn = call.get("function") or {}
            name = str(fn.get("name") or "")
            call_id = str(call.get("id") or f"call_{i}")
            args, error = _parse_arguments(fn.get("arguments"))

            emit_event(emit, "tool_call", id=call_id, tool=name, args=args)
            logger.info("Tool call %s(%s)", name, _short_json(args))

            if not error:
                error = _unknown_url_error(self.registry.get(name), args, seen_text)
            if error:
                results[i] = ToolCallRecord(call_id, name, args, f"Error: {error}", ok=False, executed=False)
                continue
            key = _cache_key(name, args)
            if key in cache:
                results[i] = ToolCallRecord(call_id, name, args, cache[key], ok=True, cached=True)
                if stats:
                    stats.add(cache_hits=1)
            elif slots_left <= 0:
                results[i] = ToolCallRecord(call_id, name, args, TOOL_LIMIT_RESULT, ok=False, executed=False)
            else:
                pending.append((i, call_id, name, args, key))
                slots_left -= 1

        # Execute: inline for one call, in parallel for several.
        if len(pending) == 1:
            i, call_id, name, args, key = pending[0]
            results[i] = self._run_tool(call_id, name, args, key, cache)
        elif pending:
            futures = [
                (i, submit_in_context(self._pool, self._run_tool, call_id, name, args, key, cache))
                for i, call_id, name, args, key in pending
            ]
            for i, future in futures:
                results[i] = future.result()
        if stats and pending:
            stats.add(tool_calls=len(pending))

        records = [r for r in results if r is not None]
        for r in records:
            emit_event(
                emit, "tool_result", id=r.id, tool=r.tool, ok=r.ok, cached=r.cached,
                preview=r.output[:240],
            )
        return records

    def _run_tool(
        self, call_id: str, name: str, args: dict[str, Any], key: str, cache: dict[str, str],
    ) -> ToolCallRecord:
        output = self.registry.execute(name, args)
        ok = not output.startswith("Error:")
        tool = self.registry.get(name)
        limit = (tool.max_output_chars if tool else None) or self._result_max_chars
        if len(output) > limit:
            output = output[:limit] + "\n…(truncated)"
        if ok:
            cache[key] = output
        else:
            logger.warning("Tool %s failed: %s", name, output[:200])
        return ToolCallRecord(call_id, name, args, output, ok=ok)

    # ── Fallback ───────────────────────────────────────────────────────

    def _force_final(
        self,
        msgs: list[dict[str, Any]],
        records: list[ToolCallRecord],
        steps: int,
        temperature: float,
        max_tokens: int,
    ) -> AgentRun:
        """Ask once more for an answer with tools withheld."""
        try:
            message = self._llm.complete(
                msgs + [{"role": "user", "content": FORCE_FINAL_MESSAGE}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = (message.get("content") or "").strip()
            if content:
                return AgentRun(content, "ok", records, steps + 1)
        except RuntimeError as exc:
            logger.error("Forced final answer failed: %s", exc)
        return AgentRun(_FALLBACK_ANSWER, "fallback", records, steps + 1)


# ── Helpers ────────────────────────────────────────────────────────────────

def _unavailable_answer(exc: Exception) -> str:
    if isinstance(exc, InvalidApiKeyError):
        return (
            "Groq rejected your API key. Check it in the quota panel at the top right, "
            "or remove it to use the free demo quota."
        )
    if isinstance(exc, RateLimitedError):
        minutes = max(1, round(exc.retry_after / 60))
        wait = f"about {minutes} minute{'s' if minutes != 1 else ''}"
        if exc.own_key:
            return f"Your Groq key has hit its rate limit. Please try again in {wait}."
        return (
            f"The free demo quota is used up for now; it frees up in {wait}. "
            "You can also add your own free Groq key from the quota panel at the top right."
        )
    return _UNAVAILABLE_ANSWER


def _assistant_message(message: dict[str, Any], calls: list[dict[str, Any]]) -> dict[str, Any]:
    """Echo the model's tool-call turn back in the exact shape the API expects."""
    clean_calls = []
    for i, call in enumerate(calls):
        fn = call.get("function") or {}
        clean_calls.append({
            "id": str(call.get("id") or f"call_{i}"),
            "type": "function",
            "function": {"name": fn.get("name", ""), "arguments": fn.get("arguments") or "{}"},
        })
    return {"role": "assistant", "content": message.get("content"), "tool_calls": clean_calls}


def _parse_arguments(raw: Any) -> tuple[dict[str, Any], str | None]:
    """Parse a tool call's ``arguments`` (a JSON string, or already a dict)."""
    if isinstance(raw, dict):
        return raw, None
    if raw in (None, ""):
        return {}, None
    try:
        value = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return {}, "tool arguments were not valid JSON"
    if not isinstance(value, dict):
        return {}, "tool arguments must be a JSON object"
    return value, None


def _unknown_url_error(tool: BaseTool | None, args: dict[str, Any], seen_text: str) -> str | None:
    """Reject a URL argument that never appeared in the conversation."""
    if tool is None or not tool.known_url_arg:
        return None
    url = str(args.get(tool.known_url_arg) or "").strip()
    if url and url.rstrip("/") in seen_text:
        return None
    return (
        f"{tool.name} can only read URLs the user gave or that appeared in earlier "
        "tool results. Search first, then read one of the returned links."
    )


def _cache_key(name: str, args: dict[str, Any]) -> str:
    return f"{name}:{json.dumps(args, sort_keys=True, default=str).lower()}"


def _short_json(args: dict[str, Any], limit: int = 160) -> str:
    text = json.dumps(args, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + "…"
