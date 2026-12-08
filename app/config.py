"""Application configuration — every tunable comes from the environment.

Defaults are chosen for the Groq free tier. Each field lists its env var.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the app directory (or project root)
_env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=_env_path)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Settings:
    """Immutable application settings sourced from environment variables."""

    # ── LLM provider ──
    groq_api_key: str = field(repr=False, default="")              # GROQ_API_KEY
    groq_api_keys: tuple[str, ...] = field(repr=False, default=())  # GROQ_API_KEY, GROQ_API_KEY_2..9
    groq_model: str = "openai/gpt-oss-20b"                         # GROQ_MODEL
    critic_model: str = "openai/gpt-oss-120b"                      # GROQ_CRITIC_MODEL ("" → groq_model)
    reasoning_effort: str = "low"     # LLM_REASONING_EFFORT for reasoning models ("" → provider default)
    groq_api_url: str = "https://api.groq.com/openai/v1/chat/completions"
    llm_timeout_s: float = 30.0                                    # LLM_TIMEOUT_S
    llm_min_request_gap_s: float = 1.0                             # LLM_MIN_REQUEST_GAP_S (per key)
    llm_max_retries: int = 5                                       # LLM_MAX_RETRIES (on HTTP 429)
    groq_daily_token_limit: int = 200_000  # GROQ_DAILY_TOKEN_LIMIT: per key, for the quota meter
                                           # (corrected automatically when a 429 reports it)

    # ── Tool-calling agent ──
    max_agent_steps: int = 5          # MAX_AGENT_STEPS: LLM turns per agent run
    max_tool_calls: int = 4           # MAX_TOOL_CALLS: tool executions per agent run
    tool_result_max_chars: int = 4000  # TOOL_RESULT_MAX_CHARS: tool output fed back to the LLM
                                       # (a tool can set its own max_output_chars)
    answer_max_tokens: int = 3000     # ANSWER_MAX_TOKENS: room for long structured answers

    # ── Conversation ──
    max_history_turns: int = 8        # MAX_HISTORY_TURNS: prior messages sent to the LLM

    # ── Critic ──
    critic_enabled: bool = True       # CRITIC_ENABLED: only runs when tools produced data
    max_refinements: int = 1          # MAX_REFINEMENTS

    # ── deep_research tool ──
    research_max_topics: int = 6          # RESEARCH_MAX_TOPICS
    research_max_tool_calls: int = 8      # RESEARCH_MAX_TOOL_CALLS (whole research run)
    research_parallelism: int = 4         # RESEARCH_PARALLELISM: topics researched at once
    research_retries_per_topic: int = 1   # RESEARCH_RETRIES_PER_TOPIC

    @property
    def effective_critic_model(self) -> str:
        return self.critic_model or self.groq_model

    def validate(self) -> None:
        """Raise if required configuration is missing."""
        if not self.groq_api_key:
            raise EnvironmentError(
                "GROQ_API_KEY is not set. "
                "Add it to your .env file or export it as an environment variable."
            )


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw not in (None, "") else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw in (None, ""):
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def get_settings() -> Settings:
    """Build and validate a Settings instance from the current environment."""
    primary_key = os.getenv("GROQ_API_KEY", "")

    # Auto-detect all API keys: GROQ_API_KEY, GROQ_API_KEY_2, GROQ_API_KEY_3, ...
    all_keys: list[str] = []
    if primary_key:
        all_keys.append(primary_key)
    for i in range(2, 10):  # supports up to 9 keys
        key = os.getenv(f"GROQ_API_KEY_{i}", "")
        if key:
            all_keys.append(key)

    d = Settings()
    settings = Settings(
        groq_api_key=primary_key,
        groq_api_keys=tuple(all_keys),
        groq_model=os.getenv("GROQ_MODEL", d.groq_model),
        critic_model=os.getenv("GROQ_CRITIC_MODEL", d.critic_model),
        reasoning_effort=os.getenv("LLM_REASONING_EFFORT", d.reasoning_effort),
        llm_timeout_s=_env_float("LLM_TIMEOUT_S", d.llm_timeout_s),
        llm_min_request_gap_s=_env_float("LLM_MIN_REQUEST_GAP_S", d.llm_min_request_gap_s),
        llm_max_retries=_env_int("LLM_MAX_RETRIES", d.llm_max_retries),
        groq_daily_token_limit=_env_int("GROQ_DAILY_TOKEN_LIMIT", d.groq_daily_token_limit),
        max_agent_steps=_env_int("MAX_AGENT_STEPS", d.max_agent_steps),
        max_tool_calls=_env_int("MAX_TOOL_CALLS", d.max_tool_calls),
        tool_result_max_chars=_env_int("TOOL_RESULT_MAX_CHARS", d.tool_result_max_chars),
        answer_max_tokens=_env_int("ANSWER_MAX_TOKENS", d.answer_max_tokens),
        max_history_turns=_env_int("MAX_HISTORY_TURNS", d.max_history_turns),
        critic_enabled=_env_bool("CRITIC_ENABLED", d.critic_enabled),
        max_refinements=_env_int("MAX_REFINEMENTS", d.max_refinements),
        research_max_topics=_env_int("RESEARCH_MAX_TOPICS", d.research_max_topics),
        research_max_tool_calls=_env_int("RESEARCH_MAX_TOOL_CALLS", d.research_max_tool_calls),
        research_parallelism=_env_int("RESEARCH_PARALLELISM", d.research_parallelism),
        research_retries_per_topic=_env_int(
            "RESEARCH_RETRIES_PER_TOPIC", d.research_retries_per_topic,
        ),
    )
    settings.validate()
    logger.info(
        "Settings loaded (model=%s, critic_model=%s, api_keys=%d)",
        settings.groq_model, settings.effective_critic_model, len(all_keys),
    )
    return settings
