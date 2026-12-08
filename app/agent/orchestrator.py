"""Orchestrator: hands every query to the LLM, which decides what to do.

    query ─► ToolAgent (all tools offered, including deep_research)
               the LLM either answers directly, calls tools (several at once
               when parts are independent), or calls deep_research, which
               researches topics in parallel and returns notes
          ─► Critic (only when tools returned data) ─► refine once?

There is no separate router: deciding is the LLM's job. ``decision`` in the
result just reports what it chose: "direct", "tools" or "research".
"""

from __future__ import annotations

import json
import logging
from typing import Any

from app.agent.context import ChatContext, build_messages, today_str
from app.agent.critic import Critic
from app.agent.prompts import AGENT_SYSTEM_PROMPT
from app.agent.tool_agent import AgentRun, ToolAgent, ToolCallRecord
from app.agent.types import (
    EventCollector,
    EventSink,
    PipelineResult,
    TraceStep,
    emit_event,
    plain_text,
)
from app.config import Settings
from app.request_context import current_stats, reset_event_sink, set_event_sink, start_request

logger = logging.getLogger(__name__)

DEEP_RESEARCH = "deep_research"


class Orchestrator:
    """Entry point for one query: let the LLM work, then verify the answer."""

    def __init__(self, agent: ToolAgent, settings: Settings, critic: Critic | None = None) -> None:
        self.agent = agent
        self._settings = settings
        self._critic = critic if settings.critic_enabled else None

    def execute(
        self,
        query: str,
        *,
        ctx: ChatContext | None = None,
        emit: EventSink | None = None,
    ) -> PipelineResult:
        ctx = ctx or ChatContext()
        if current_stats() is None:  # called outside agent_service (tests, evals)
            start_request()
        logger.info("Query %r (history=%d turns)", query[:200], len(ctx.history))

        # Every event of this request, including those from tools running in
        # other threads (deep_research topics), passes through the collector.
        events = EventCollector(emit)
        token = set_event_sink(events)
        try:
            messages = build_messages(
                AGENT_SYSTEM_PROMPT.format(today=today_str()), query, ctx,
                max_history_turns=self._settings.max_history_turns,
            )
            emit_event(events, "status", message="Thinking")
            run = self.agent.run(
                messages,
                tool_cache={},
                emit=events,
                max_tokens=self._settings.answer_max_tokens,
            )

            trace = _build_trace(run, events.snapshot())
            trace.append(TraceStep(kind="answer", label="Wrote the answer", ok=run.status == "ok"))
            answer, confidence, refinements = self._verify(query, run, trace, events)
        finally:
            reset_event_sink(token)

        result = PipelineResult(
            answer=plain_text(answer),
            decision=_decision(run),
            source="agent" if run.status == "ok" else run.status,
            plan=[step.label for step in trace],
            trace=trace,
            tools_used=_tools_used(run, events.snapshot()),
            confidence=confidence,
            refinements=refinements,
        )
        stats = current_stats()
        if stats is not None:
            result.llm_calls = stats.llm_calls
            result.tool_calls = stats.tool_calls
            result.cache_hits = stats.cache_hits
        logger.info(
            "Done: decision=%s source=%s tools=%s confidence=%s llm_calls=%d",
            result.decision, result.source, result.tools_used, result.confidence,
            result.llm_calls,
        )
        return result

    # ── Verification ───────────────────────────────────────────────────

    def _verify(
        self,
        query: str,
        run: AgentRun,
        trace: list[TraceStep],
        emit: EventSink | None,
    ) -> tuple[str, str, int]:
        """Critic + refinement, only when tool results exist to check against.

        Returns ``(answer, confidence, refinements)``. Confidence is
        "unverified" when the critic didn't run or failed.
        """
        evidence = [
            f"{r.tool}({json.dumps(r.args, ensure_ascii=False)}): {r.output}"
            for r in run.successful_calls
        ]
        if self._critic is None or run.status != "ok" or not evidence:
            return run.answer, "unverified", 0

        answer = run.answer
        confidence = "unverified"
        refinements = 0
        max_rounds = max(0, self._settings.max_refinements)

        for round_no in range(max_rounds + 1):
            emit_event(emit, "status", message="Checking the answer against the sources")
            critique = self._critic.evaluate(query, answer, evidence)
            if critique is None:
                confidence = "unverified"
                trace.append(TraceStep(kind="critic", label="Answer check unavailable", ok=False))
                break

            confidence = critique.confidence
            needs_fix = critique.needs_refinement()
            trace.append(TraceStep(
                kind="critic",
                label=f"Checked against sources: {confidence} confidence"
                      + (f", {len(critique.issues)} issue(s)" if critique.issues else ""),
                ok=not needs_fix,
            ))
            emit_event(
                emit, "critic", confidence=confidence, issues=len(critique.issues),
                refine=needs_fix and round_no < max_rounds,
            )
            if not needs_fix or round_no == max_rounds:
                break

            emit_event(emit, "status", message="Fixing issues the check found")
            refined = self._critic.refine(query, answer, evidence, critique)
            if refined is None:
                break
            answer = refined
            refinements += 1
            trace.append(TraceStep(kind="refine", label="Rewrote the answer to fix issues"))

        return answer, confidence, refinements


# ── Helpers ────────────────────────────────────────────────────────────────

def _decision(run: AgentRun) -> str:
    """What the LLM chose to do: answer directly, use tools, or deep research."""
    if any(r.tool == DEEP_RESEARCH and r.executed for r in run.tool_calls):
        return "research"
    if any(r.executed or r.cached for r in run.tool_calls):
        return "tools"
    return "direct"


def _tools_used(run: AgentRun, events: list[dict[str, Any]]) -> list[str]:
    """Tools the LLM called, plus those called inside deep_research."""
    names = [r.tool for r in run.tool_calls if r.executed or r.cached]
    names += [e["tool"] for e in events if e.get("type") == "tool_call" and e.get("topic")]
    return list(dict.fromkeys(names))


def _build_trace(run: AgentRun, events: list[dict[str, Any]]) -> list[TraceStep]:
    """Trace steps for the LLM's tool calls; deep_research expands into its topics."""
    trace: list[TraceStep] = []
    for record in run.tool_calls:
        trace.append(_tool_step(record))
        if record.tool == DEEP_RESEARCH:
            trace.extend(_research_steps(events))
    return trace


def _research_steps(events: list[dict[str, Any]]) -> list[TraceStep]:
    """Topic results and the tool calls made while researching them."""
    calls = {
        e["id"]: e for e in events
        if e.get("type") == "tool_call" and e.get("topic") and e.get("id")
    }
    steps: list[TraceStep] = []
    for e in events:
        if e.get("type") == "aspect" and e.get("status") != "started":
            steps.append(TraceStep(
                kind="topic", label=f"Researched {e['name']}: {e['status'].replace('_', ' ')}",
                ok=e["status"] == "done",
            ))
        elif e.get("type") == "tool_result" and e.get("topic"):
            args = (calls.get(e.get("id")) or {}).get("args") or {}
            steps.append(TraceStep(
                kind="tool", label=f"  {e['tool']}: {_describe_args(args)}", tool=e["tool"],
                args=args, output=e.get("preview"), ok=bool(e.get("ok")),
                cached=bool(e.get("cached")),
            ))
    return steps


def _tool_step(record: ToolCallRecord) -> TraceStep:
    return TraceStep(
        kind="tool",
        label=f"{record.tool}: {_describe_args(record.args)}",
        tool=record.tool,
        args=record.args,
        output=record.output[:500],
        ok=record.ok,
        cached=record.cached,
    )


def _describe_args(args: dict[str, Any]) -> str:
    """Short human-readable form of tool arguments for the trace."""
    if not args:
        return "(no input)"
    values = []
    for value in args.values():
        if value in (None, ""):
            continue
        values.append(", ".join(map(str, value)) if isinstance(value, list) else str(value))
    text = " · ".join(values)
    return text if len(text) <= 100 else text[:100] + "…"
