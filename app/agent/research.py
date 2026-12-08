"""Deep research: a tool the answering LLM calls for big, multi-part requests.

The LLM decides when a request needs it and which topics to research::

    deep_research(goal="3-day budget trip to Lisbon",
                  topics=["cheap flights to Lisbon", "budget hotels in central Lisbon",
                          "free things to do in Lisbon", "Lisbon public transport passes"])

Every topic is researched IN PARALLEL by a research agent: the same
tool-calling loop with the normal tools, but without deep_research itself,
so research can't recurse. All topics share one tool budget, and a topic
that comes back weak is retried with a broader search. The tool returns the
notes; the answering LLM writes the final answer from them.

If the LLM calls it without topics, one LLM call splits the goal into topics.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

from app.agent.context import today_str
from app.agent.jsonutil import parse_json_object
from app.agent.prompts import (
    DECOMPOSITION_PROMPT,
    RESEARCH_NOTES_FOOTER,
    RESEARCH_RETRY_HINT,
    RESEARCH_SYSTEM_PROMPT,
    RESEARCH_USER_TEMPLATE,
)
from app.agent.tool_agent import ToolAgent, ToolCallRecord
from app.agent.types import EventSink, emit_event
from app.config import Settings
from app.llm.groq_client import GroqClient
from app.request_context import current_event_sink, submit_in_context
from app.tools.base_tool import BaseTool

logger = logging.getLogger(__name__)

_TOOL_CALLS_PER_ATTEMPT = 2
_RESEARCH_STEPS = 3
_MIN_NOTES_CHARS = 50
_TOPIC_NOTES_CHARS = 2000
_MAX_TOPIC_CHARS = 120


@dataclass
class TopicResult:
    """What research found for one topic."""

    topic: str
    status: str = "pending"            # "done" | "not_found" | "skipped"
    notes: list[str] = field(default_factory=list)
    calls: list[ToolCallRecord] = field(default_factory=list)


class _ToolBudget:
    """Tool calls shared by all topics of one research run (thread-safe)."""

    def __init__(self, total: int) -> None:
        self._left = max(0, total)
        self._lock = threading.Lock()

    def reserve(self, n: int) -> int:
        with self._lock:
            granted = min(n, self._left)
            self._left -= granted
            return granted

    def refund(self, n: int) -> None:
        if n > 0:
            with self._lock:
                self._left += n


class DeepResearch:
    """Researches several topics of one goal in parallel."""

    def __init__(self, llm: GroqClient, agent: ToolAgent, settings: Settings) -> None:
        self._llm = llm
        self._agent = agent
        self._settings = settings

    def run(
        self,
        goal: str,
        topics: list[str] | None = None,
        emit: EventSink | None = None,
    ) -> list[TopicResult]:
        topics = _clean_topics(topics, self._settings.research_max_topics)
        if not topics:
            topics = self._decompose(goal)
        logger.info("Deep research on %r: %d topics: %s", goal[:80], len(topics), topics)
        emit_event(emit, "plan", steps=[{"name": t, "kind": "research"} for t in topics])

        results = [TopicResult(topic=t) for t in topics]
        # At least two tool calls per topic, so no topic starves before it starts
        budget = _ToolBudget(max(self._settings.research_max_tool_calls, 2 * len(results)))
        workers = max(1, min(self._settings.research_parallelism, len(results)))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="research") as pool:
            futures = {
                submit_in_context(pool, self._research_topic, goal, r, budget, emit): r
                for r in results
            }
            for future in as_completed(futures):
                result = futures[future]
                try:
                    future.result()
                except Exception:  # one topic failing must not sink the others
                    logger.exception("Research on %r crashed", result.topic)
                    result.status = "not_found"
        return results

    # ── Topics ─────────────────────────────────────────────────────────

    def _decompose(self, goal: str) -> list[str]:
        prompt = DECOMPOSITION_PROMPT.format(
            max_topics=self._settings.research_max_topics, conversation="", goal=goal,
        )
        try:
            raw = self._llm.chat(
                [{"role": "user", "content": prompt}],
                temperature=0.2, max_tokens=600, json_mode=True,
            )
        except RuntimeError as exc:
            logger.warning("Topic decomposition failed: %s", exc)
            raw = None
        data = parse_json_object(raw) or {}
        topics = _clean_topics(data.get("topics"), self._settings.research_max_topics)
        return topics or [goal[:_MAX_TOPIC_CHARS]]

    def _research_topic(
        self, goal: str, result: TopicResult, budget: _ToolBudget, emit: EventSink | None,
    ) -> None:
        """Research one topic (runs in a worker thread)."""
        topic_emit = _tag_events(emit, result.topic)
        emit_event(emit, "aspect", name=result.topic, status="started")
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": RESEARCH_SYSTEM_PROMPT.format(today=today_str())},
            {"role": "user", "content": RESEARCH_USER_TEMPLATE.format(goal=goal, topic=result.topic)},
        ]
        attempts = 1 + max(0, self._settings.research_retries_per_topic)

        for attempt in range(attempts):
            granted = budget.reserve(_TOOL_CALLS_PER_ATTEMPT)
            if granted == 0:
                if result.status == "pending":
                    result.status = "skipped"
                logger.info("Topic %r: tool budget exhausted", result.topic)
                break

            run = self._agent.run(
                messages if attempt == 0 else messages + [{"role": "user", "content": RESEARCH_RETRY_HINT}],
                use_tools=True,
                require_tool_first=True,
                max_steps=_RESEARCH_STEPS,
                max_tool_calls=granted,
                emit=topic_emit,
            )
            budget.refund(granted - run.executed_count)
            result.calls.extend(run.tool_calls)

            if run.status == "ok" and run.successful_calls and len(run.answer.strip()) > _MIN_NOTES_CHARS:
                result.notes.append(run.answer.strip())
                result.status = "done"
                break
            logger.info("Topic %r: weak result on attempt %d", result.topic, attempt + 1)

        if result.status == "pending":
            result.status = "not_found"
        emit_event(emit, "aspect", name=result.topic, status=result.status)


class DeepResearchTool(BaseTool):
    """Exposes :class:`DeepResearch` to the answering LLM as a tool."""

    max_output_chars = 13_000  # up to 6 topics x 2,000 chars of notes

    def __init__(self, engine: DeepResearch) -> None:
        self._engine = engine

    @property
    def name(self) -> str:
        return "deep_research"

    @property
    def description(self) -> str:
        return (
            "Research several topics IN PARALLEL and get back notes per topic. Use it "
            "instead of searching one by one whenever a request needs three or more things "
            "looked up: trip plans and itineraries, research reports, study or training plans, "
            "comparisons that depend on current prices, reviews or availability. Give the "
            "overall goal and 2-6 separate topics. You then write the final answer from the "
            "notes. Not for one or two quick lookups: call those tools directly."
        )

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "goal": {
                "type": "string",
                "description": "The user's overall goal, e.g. '3-day budget trip to Lisbon in May'.",
            },
            "topics": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "2-6 distinct things to research, each a short search topic, e.g. "
                    "['budget hotels in central Lisbon', 'free things to do in Lisbon']."
                ),
                "required": False,
            },
        }

    def run(self, **kwargs: Any) -> str:
        goal = str(kwargs.get("goal", "")).strip()
        if not goal:
            return "Error: 'goal' is required."
        topics = kwargs.get("topics")
        results = self._engine.run(
            goal, topics if isinstance(topics, list) else None, emit=current_event_sink(),
        )
        return format_notes(goal, results)


# ── Helpers ────────────────────────────────────────────────────────────────

def format_notes(goal: str, results: list[TopicResult]) -> str:
    """Render research results as the tool's output for the answering LLM."""
    if not any(r.notes for r in results):
        return f"Error: research found nothing useful for any topic of: {goal}"
    parts = [f"Research notes for: {goal}"]
    for r in results:
        notes = "\n".join(r.notes)
        if len(notes) > _TOPIC_NOTES_CHARS:
            notes = notes[:_TOPIC_NOTES_CHARS] + "…"
        parts.append(f"\n{r.topic}:\n{notes or 'Nothing useful found.'}")
    parts.append(f"\n{RESEARCH_NOTES_FOOTER}")
    return "\n".join(parts)


def _clean_topics(topics: Any, limit: int) -> list[str]:
    if not isinstance(topics, list):
        return []
    cleaned: list[str] = []
    for topic in topics:
        text = " ".join(str(topic).split())[:_MAX_TOPIC_CHARS]
        if text and text.lower() not in {t.lower() for t in cleaned}:
            cleaned.append(text)
    return cleaned[: max(1, limit)]


def _tag_events(emit: EventSink | None, topic: str) -> EventSink | None:
    """Mark events from a topic's research so the UI and trace can nest them."""
    if emit is None:
        return None
    return lambda event: emit({**event, "topic": topic})
