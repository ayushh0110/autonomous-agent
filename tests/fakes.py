"""Test doubles: a scripted LLM, simple tools and a settings factory."""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable

from app.config import Settings
from app.request_context import current_stats
from app.tools.base_tool import BaseTool


def make_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "groq_api_key": "test-key",
        "groq_api_keys": ("test-key",),
        "llm_min_request_gap_s": 0.0,
    }
    base.update(overrides)
    return Settings(**base)


def answer(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": text}


def tool_calls(*calls: tuple[str, dict[str, Any]], raw_args: str | None = None) -> dict[str, Any]:
    """An assistant message requesting tool calls ``(name, args)``."""
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": f"call_{i}_{name}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": raw_args if raw_args is not None else json.dumps(args),
                },
            }
            for i, (name, args) in enumerate(calls)
        ],
    }


Responder = Callable[[list[dict[str, Any]], dict[str, Any]], Any]


class FakeLLM:
    """Stands in for GroqClient.

    Either replays a script (list of messages / exceptions, popped in order)
    or delegates to a ``responder(messages, kwargs)`` callable, which is
    handy when calls happen in parallel and order isn't fixed.
    """

    def __init__(
        self,
        script: list[Any] | None = None,
        responder: Responder | None = None,
        default: str = "ok",
    ) -> None:
        self.script = list(script or [])
        self.responder = responder
        self.default = default
        self.calls: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []
        self._lock = threading.Lock()

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            self.calls.append(([dict(m) for m in messages], dict(kwargs)))
            item: Any
            if self.responder is not None:
                item = None
            elif self.script:
                item = self.script.pop(0)
            else:
                item = answer(self.default)
        if self.responder is not None:
            item = self.responder(messages, kwargs)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, str):
            item = answer(item)
        stats = current_stats()
        if stats is not None:
            stats.add(llm_calls=1)
        return item

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        return self.complete(messages, **kwargs).get("content") or ""

    def generate_response(self, prompt: str, **kwargs: Any) -> str:
        return self.chat([{"role": "user", "content": prompt}], **kwargs)


class EchoTool(BaseTool):
    """Returns a fixed text (optionally after a delay) and counts calls."""

    def __init__(self, name: str, output: str = "result", delay: float = 0.0,
                 schema: dict[str, Any] | None = None) -> None:
        self._name = name
        self._output = output
        self._delay = delay
        self._schema = schema or {"query": {"type": "string", "description": "input"}}
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return f"Fake {self._name} tool."

    @property
    def input_schema(self) -> dict[str, Any]:
        return self._schema

    def run(self, **kwargs: Any) -> str:
        with self._lock:
            self.calls.append(kwargs)
        if self._delay:
            time.sleep(self._delay)
        return self._output
