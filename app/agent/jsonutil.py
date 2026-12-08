"""Lenient JSON extraction for LLM outputs (fences, prose around the object)."""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?\s*```$", re.DOTALL)


def strip_markdown_fences(text: str) -> str:
    """Remove ```json ... ``` or ``` ... ``` wrappers."""
    match = _FENCE_RE.match(text.strip())
    return match.group(1).strip() if match else text


def extract_json_object(text: str) -> str | None:
    """Return the first balanced top-level ``{ ... }`` in *text*, if any."""
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape_next = False
    for i in range(start, len(text)):
        ch = text[i]
        if escape_next:
            escape_next = False
            continue
        if ch == "\\":
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def parse_json_object(text: str | None) -> dict[str, Any] | None:
    """Parse the first JSON object in *text*; None if there isn't a valid one."""
    if not text:
        return None
    candidate = extract_json_object(strip_markdown_fences(text))
    if candidate is None:
        return None
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None
