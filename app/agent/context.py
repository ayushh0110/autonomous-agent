"""Builds the LLM message list for a request.

Layout:
    system:    instructions + user profile + session context
    history:   the last N turns of the conversation (truncated per message)
    user:      the current query
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from app.agent.prompts import CONTEXT_RULES
from app.agent.types import ChatTurn

_MAX_USER_TURN_CHARS = 2000
_MAX_ASSISTANT_TURN_CHARS = 1500


@dataclass
class ChatContext:
    """Everything known about the conversation besides the query itself."""

    history: list[ChatTurn] = field(default_factory=list)
    profile: list[dict[str, Any]] | None = None
    session: list[dict[str, Any]] | None = None


def today_str() -> str:
    return datetime.now(timezone.utc).strftime("%A, %d %B %Y")


def build_messages(
    system_prompt: str,
    query: str,
    ctx: ChatContext,
    *,
    max_history_turns: int,
) -> list[dict[str, Any]]:
    """Assemble ``[system, *history, user]`` for one LLM conversation."""
    blocks = [system_prompt.strip()]
    profile_block = format_profile(ctx.profile)
    session_block = format_session(ctx.session)
    extras = [b for b in (profile_block, session_block) if b]
    if extras:
        blocks.extend(extras)
        blocks.append(CONTEXT_RULES)

    messages: list[dict[str, Any]] = [{"role": "system", "content": "\n\n".join(blocks)}]
    messages.extend(history_messages(ctx.history, max_history_turns))
    messages.append({"role": "user", "content": query})
    return messages


def history_messages(history: list[ChatTurn], max_turns: int) -> list[dict[str, str]]:
    """Last *max_turns* turns as chat messages, each truncated.

    Leading assistant turns are dropped so the slice starts with the user.
    """
    if max_turns <= 0 or not history:
        return []
    recent = history[-max_turns:]
    while recent and recent[0].role != "user":
        recent = recent[1:]
    out: list[dict[str, str]] = []
    for turn in recent:
        limit = _MAX_USER_TURN_CHARS if turn.role == "user" else _MAX_ASSISTANT_TURN_CHARS
        content = turn.content.strip()
        if len(content) > limit:
            content = content[:limit] + "…"
        if content:
            out.append({"role": turn.role, "content": content})
    return out


def history_as_text(history: list[ChatTurn], max_turns: int) -> str:
    """Compact transcript for prompts that aren't chat-shaped (e.g. decomposition)."""
    lines = [
        f"{m['role'].capitalize()}: {m['content'][:400]}"
        for m in history_messages(history, max_turns)
    ]
    return "\n".join(lines)


def format_profile(profile: list[dict[str, Any]] | None) -> str:
    if not profile:
        return ""
    lines = ["## User profile"]
    for entry in profile:
        key = str(entry.get("key", "unknown"))
        value = entry.get("value", "")
        if isinstance(value, list):
            value = ", ".join(str(v) for v in value)
        lines.append(f"- {key.replace('_', ' ').title()}: {str(value)[:200]}")
    return "\n".join(lines)


def format_session(session: list[dict[str, Any]] | None) -> str:
    if not session:
        return ""
    lines = ["## Session context"]
    for entry in session:
        intent = entry.get("intent", "reference")
        lines.append(f"- [{intent}] {str(entry.get('value', ''))[:200]}")
    return "\n".join(lines)

