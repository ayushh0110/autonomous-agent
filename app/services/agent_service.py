"""Service layer — builds the components once and runs requests.

Per request:
    • the memory analyzer (1 LLM call) runs in a background thread,
      concurrently with the main pipeline
    • the Orchestrator hands the query to the LLM, which decides whether to
      answer directly, call tools, or call deep_research
    • ``stream_chat`` runs the same thing and yields Server-Sent Events
      (tool calls, research topics, answer check, …) as they happen
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterator

from app.agent.context import ChatContext
from app.agent.critic import Critic
from app.agent.memory_analyzer import MemoryAnalyzer
from app.agent.orchestrator import Orchestrator
from app.agent.research import DeepResearch, DeepResearchTool
from app.agent.tool_agent import ToolAgent
from app.agent.types import ChatTurn, EventSink, PipelineResult
from app.config import Settings, get_settings
from app.llm.groq_client import GroqClient
from app.request_context import current_stats, start_request, submit_in_context
from app.schemas.request import ChatResponse
from app.tools.calculator_tool import CalculatorTool
from app.tools.datetime_tool import DateTimeTool
from app.tools.dictionary_tool import DictionaryTool
from app.tools.search_tool import SearchTool
from app.tools.translation_tool import TranslationTool
from app.tools.unit_converter_tool import UnitConverterTool
from app.tools.weather_tool import WeatherTool
from app.tools.web_reader import WebReaderTool
from app.tools.wikipedia_tool import WikipediaTool

logger = logging.getLogger(__name__)

_ANALYZER_TIMEOUT_S = 20.0       # extra wait for the analyzer after the pipeline ends
_STREAM_KEEPALIVE_S = 15.0       # SSE comment sent when nothing happened for this long
_STREAM_ERROR_MESSAGE = "An internal error occurred. Please try again later."
# Tools the research agent inside deep_research gets. Research is about finding
# information, and each tool definition costs prompt tokens on every call
# (Groq's free tier allows 8,000 tokens per minute per key).
RESEARCH_TOOL_NAMES = {"web_search", "web_reader", "wikipedia", "weather"}

_analyzer_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="analyzer")


@dataclass(frozen=True)
class Components:
    settings: Settings
    orchestrator: Orchestrator
    analyzer: MemoryAnalyzer
    llm: Any = None  # the GroqClient (quota tracking, key checks)


def default_tools() -> list:
    return [
        SearchTool(),
        WebReaderTool(),
        WeatherTool(),
        CalculatorTool(),
        WikipediaTool(),
        DictionaryTool(),
        UnitConverterTool(),
        DateTimeTool(),
        TranslationTool(),
    ]


def build_components(settings: Settings, llm: GroqClient, tools: list | None = None) -> Components:
    """Wire the pipeline from explicit parts (used by the app and the evals).

    The answering agent gets every tool plus deep_research. The research
    agent inside deep_research gets only the search-type tools, and never
    deep_research itself, so research can't recurse.
    """
    base_tools = tools if tools is not None else default_tools()
    research_tools = [t for t in base_tools if t.name in RESEARCH_TOOL_NAMES] or base_tools
    research_agent = ToolAgent(
        llm, research_tools, tool_result_max_chars=settings.tool_result_max_chars,
    )
    deep_research = DeepResearchTool(DeepResearch(llm, research_agent, settings))
    agent = ToolAgent(
        llm,
        [*base_tools, deep_research],
        max_steps=settings.max_agent_steps,
        max_tool_calls=settings.max_tool_calls,
        tool_result_max_chars=settings.tool_result_max_chars,
    )
    orchestrator = Orchestrator(
        agent=agent,
        settings=settings,
        critic=Critic(llm, model=settings.effective_critic_model),
    )
    return Components(settings, orchestrator, MemoryAnalyzer(llm=llm), llm)


@lru_cache(maxsize=1)
def get_components() -> Components:
    """The application's singleton pipeline."""
    settings = get_settings()
    return build_components(settings, GroqClient(settings))


def warm_up() -> None:
    """Build the pipeline ahead of traffic.

    Failures are logged, not raised, so a missing key still lets the app
    start (requests then fail with a clear error, as before).
    """
    started = time.monotonic()
    try:
        components = get_components()
        _probe_in_background(components)  # fill the quota meter without delaying startup
        logger.info("Warm-up finished in %.1fs", time.monotonic() - started)
    except Exception as exc:
        logger.warning("Warm-up failed (requests will retry lazily): %s", exc)


# ── Request handling ───────────────────────────────────────────────────────

def chat(
    query: str,
    *,
    history: list[ChatTurn] | None = None,
    profile_context: list[dict[str, Any]] | None = None,
    session_context: list[dict[str, Any]] | None = None,
    emit: EventSink | None = None,
    user_api_key: str | None = None,
) -> tuple[PipelineResult, dict[str, Any] | None]:
    """Handle one query. Returns ``(result, memory_extraction or None)``.

    With *user_api_key*, every LLM call of this request uses the visitor's own
    Groq key instead of the shared pool.
    """
    request_id = start_request(user_api_key=user_api_key)
    started = time.monotonic()
    components = get_components()

    # Memory extraction runs alongside the pipeline instead of before it.
    analysis = submit_in_context(_analyzer_pool, _analyze, components.analyzer, query)

    ctx = ChatContext(
        history=list(history or []),
        profile=profile_context,
        session=session_context,
    )
    result = components.orchestrator.execute(query, ctx=ctx, emit=emit)

    extraction = _await_analysis(analysis)
    stats = current_stats()
    if stats is not None:  # final totals, now including the analyzer's call
        result.llm_calls = stats.llm_calls
        result.tool_calls = stats.tool_calls
        result.cache_hits = stats.cache_hits
    result.request_id = request_id
    result.latency_ms = int((time.monotonic() - started) * 1000)
    if user_api_key:
        result.quota = stats.own_key_quota if stats is not None else None
    elif hasattr(components.llm, "quota_snapshot"):
        result.quota = components.llm.quota_snapshot()
    logger.info("Request finished in %d ms (llm_calls=%d)", result.latency_ms, result.llm_calls)
    return result, extraction


def stream_chat(**kwargs: Any) -> Iterator[str]:
    """Run :func:`chat` in a worker thread and yield SSE frames as it progresses.

    Event types: status, tool_call, tool_result, plan, aspect, critic, then a
    final ``result`` (the full ChatResponse) or ``error``.
    """
    events: queue.Queue = queue.Queue()
    done = object()

    def worker() -> None:
        try:
            result, extraction = chat(emit=events.put, **kwargs)
            response = ChatResponse.from_result(result, extraction)
            events.put({"type": "result", "data": response.model_dump()})
        except Exception:
            logger.exception("Streaming request failed")
            events.put({"type": "error", "message": _STREAM_ERROR_MESSAGE})
        finally:
            events.put(done)

    threading.Thread(target=worker, name="chat-stream", daemon=True).start()

    while True:
        try:
            event = events.get(timeout=_STREAM_KEEPALIVE_S)
        except queue.Empty:
            yield ": keep-alive\n\n"
            continue
        if event is done:
            return
        payload = json.dumps(event, ensure_ascii=False, default=str)
        yield f"event: {event.get('type', 'message')}\ndata: {payload}\n\n"


def quota_status(user_api_key: str | None = None) -> dict[str, Any]:
    """Quota for the meter: the visitor's own key, or the shared pool.

    For the pool, keys with stale data are re-checked in the background (one
    tiny request each), so the next call shows fresher numbers.
    Raises InvalidApiKeyError when the visitor's key is rejected.
    """
    components = get_components()
    if user_api_key:
        return components.llm.check_user_key(user_api_key)
    _probe_in_background(components)
    return components.llm.quota_snapshot()


# ── Helpers ────────────────────────────────────────────────────────────────

def _probe_in_background(components: Components) -> None:
    if hasattr(components.llm, "probe_stale_keys"):
        threading.Thread(
            target=components.llm.probe_stale_keys, name="quota-probe", daemon=True,
        ).start()


def _analyze(analyzer: MemoryAnalyzer, query: str) -> dict[str, Any] | None:
    extraction = analyzer.analyze(query)
    if not extraction.store:
        return None
    logger.info(
        "Memory extraction: %s/%s key=%s confidence=%.2f",
        extraction.memory_type, extraction.intent,
        extraction.data.get("key"), extraction.confidence,
    )
    return extraction.to_dict()


def _await_analysis(future: Future) -> dict[str, Any] | None:
    try:
        return future.result(timeout=_ANALYZER_TIMEOUT_S)
    except FutureTimeout:
        logger.warning("Memory analyzer timed out; continuing without extraction")
    except Exception as exc:
        logger.warning("Memory analyzer failed (non-fatal): %s", exc)
    return None
