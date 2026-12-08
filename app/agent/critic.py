"""Critic — checks an answer against the tool results it was built from.

Scope (deliberately narrow):
- Only runs when tools returned data; there is nothing to ground against
  otherwise.
- Checks grounding/faithfulness, completeness and specificity.
- Fails closed: if the critic call or its JSON fails, the caller reports the
  answer as "unverified" rather than pretending it passed.
- Can use a different (stronger) model than the answering model
  (``GROQ_CRITIC_MODEL``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from app.agent.jsonutil import parse_json_object
from app.agent.prompts import CRITIC_SYSTEM_PROMPT, CRITIC_USER_TEMPLATE, REFINE_PROMPT
from app.llm.groq_client import GroqClient

logger = logging.getLogger(__name__)

_VALID_CONFIDENCE_LEVELS = {"high", "medium", "low"}
_VALID_ISSUE_TYPES = {"grounding", "completeness", "specificity", "redundancy", "faithfulness"}
_VALID_SEVERITIES = {"high", "medium", "low"}

_EVIDENCE_ITEM_CHARS = 1500
_EVIDENCE_TOTAL_CHARS = 8000
_REGRESSION_LENGTH_RATIO = 0.6  # a refinement shorter than this vs. the original is rejected


@dataclass(frozen=True)
class CriticIssue:
    """A single typed, severity-tagged issue found by the Critic."""

    type: str
    severity: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {"type": self.type, "severity": self.severity, "detail": self.detail}


@dataclass(frozen=True)
class CriticResult:
    """Structured evaluation from the Critic."""

    is_valid: bool
    issues: list[CriticIssue]
    suggestions: list[str]
    confidence: str  # "high" | "medium" | "low"

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "issues": [issue.to_dict() for issue in self.issues],
            "suggestions": self.suggestions,
            "confidence": self.confidence,
        }

    def has_high_severity(self) -> bool:
        return any(issue.severity == "high" for issue in self.issues)

    def needs_refinement(self) -> bool:
        """Refine on any high-severity issue, or an invalid low-confidence verdict."""
        return self.has_high_severity() or (not self.is_valid and self.confidence == "low")


class Critic:
    """Evaluates answers against evidence and produces refinements."""

    def __init__(self, llm: GroqClient, model: str | None = None) -> None:
        self._llm = llm
        self._model = model

    def evaluate(self, query: str, answer: str, evidence: list[str]) -> CriticResult | None:
        """Return the critique, or None if the critic couldn't produce one."""
        user_msg = CRITIC_USER_TEMPLATE.format(
            query=query, evidence=format_evidence(evidence), answer=answer,
        )
        try:
            raw = self._llm.chat(
                [
                    {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.1,
                max_tokens=800,
                json_mode=True,
                model=self._model,
            )
        except RuntimeError as exc:
            logger.warning("Critic call failed: %s", exc)
            return None

        data = parse_json_object(raw)
        if data is None:
            logger.warning("Critic returned no valid JSON")
            return None
        result = _validate_critique(data)
        logger.info(
            "Critic: valid=%s confidence=%s issues=%s",
            result.is_valid, result.confidence,
            [f"{i.severity}/{i.type}" for i in result.issues],
        )
        return result

    def refine(
        self, query: str, answer: str, evidence: list[str], critique: CriticResult,
    ) -> str | None:
        """Rewrite *answer* to fix the critique; None if the rewrite is unusable."""
        issues = "\n".join(
            f"- [{i.severity}] [{i.type}] {i.detail}" for i in critique.issues
        ) or "(none listed)"
        suggestions = "\n".join(f"- {s}" for s in critique.suggestions) or "(none)"
        prompt = REFINE_PROMPT.format(
            query=query,
            evidence=format_evidence(evidence),
            previous_answer=answer,
            issues=issues,
            suggestions=suggestions,
        )
        try:
            refined = self._llm.generate_response(prompt, temperature=0.3, max_tokens=1500).strip()
        except RuntimeError as exc:
            logger.warning("Refinement failed: %s", exc)
            return None

        if len(refined) < 20:
            logger.warning("Refinement discarded: too short (%d chars)", len(refined))
            return None
        if len(refined) < _REGRESSION_LENGTH_RATIO * len(answer.strip()):
            logger.warning(
                "Refinement discarded: %d chars vs %d before (likely dropped content)",
                len(refined), len(answer.strip()),
            )
            return None
        return refined


def format_evidence(evidence: list[str]) -> str:
    """Number and truncate evidence items to keep the prompt bounded."""
    if not evidence:
        return "(no tool results)"
    parts: list[str] = []
    total = 0
    for i, item in enumerate(evidence, 1):
        text = item if len(item) <= _EVIDENCE_ITEM_CHARS else item[:_EVIDENCE_ITEM_CHARS] + "…"
        if total + len(text) > _EVIDENCE_TOTAL_CHARS:
            parts.append(f"[{i}+] (further results omitted)")
            break
        parts.append(f"[{i}] {text}")
        total += len(text)
    return "\n\n".join(parts)


def _validate_critique(data: dict[str, Any]) -> CriticResult:
    is_valid = data.get("is_valid")
    if not isinstance(is_valid, bool):
        is_valid = False  # fail closed: an unclear verdict is not a pass

    suggestions = data.get("suggestions", [])
    if not isinstance(suggestions, list):
        suggestions = [str(suggestions)] if suggestions else []
    suggestions = [str(s) for s in suggestions if s]

    confidence = data.get("confidence")
    if not isinstance(confidence, str) or confidence.lower() not in _VALID_CONFIDENCE_LEVELS:
        confidence = "low" if not is_valid else "medium"
    else:
        confidence = confidence.lower()

    return CriticResult(
        is_valid=is_valid,
        issues=_validate_issues(data.get("issues", [])),
        suggestions=suggestions,
        confidence=confidence,
    )


def _validate_issues(raw_issues: Any) -> list[CriticIssue]:
    if not isinstance(raw_issues, list):
        return []
    validated: list[CriticIssue] = []
    for item in raw_issues:
        if isinstance(item, dict):
            issue_type = str(item.get("type", "")).lower()
            if issue_type not in _VALID_ISSUE_TYPES:
                issue_type = "completeness"
            severity = str(item.get("severity", "medium")).lower()
            if severity not in _VALID_SEVERITIES:
                severity = "medium"
            detail = str(item.get("detail", "")).strip()
            if detail:
                validated.append(CriticIssue(type=issue_type, severity=severity, detail=detail))
        elif isinstance(item, str) and item.strip():
            validated.append(CriticIssue(type="completeness", severity="medium", detail=item.strip()))
    return validated
