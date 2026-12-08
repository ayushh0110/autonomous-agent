"""Evaluation runner: does the LLM choose the right tools, and are its answers right?

Every case runs through the real pipeline with the live LLM, which decides by
itself whether to answer directly, call tools, or call deep_research. Network
tools (web_search, wikipedia, weather, dictionary, translate, web_reader)
replay outputs recorded in ``evals/fixtures/<case>.json`` so results don't
drift with the web; calculator, unit_converter and datetime always run for real.

Usage
-----
    python -m evals.run_eval --record                 # first run / refresh fixtures (live tools)
    python -m evals.run_eval                          # replay recorded tool outputs
    python -m evals.run_eval --category research      # one category
    python -m evals.run_eval --case percent --case joke

A JSON report is written to evals/reports/ (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
CASES_PATH = ROOT / "cases.jsonl"
FIXTURES_DIR = ROOT / "fixtures"
REPORTS_DIR = ROOT / "reports"

PURE_TOOLS = {"calculator", "unit_converter", "datetime"}
TOOL_NAMES = {
    "web_search", "web_reader", "weather", "calculator", "wikipedia", "dictionary",
    "unit_converter", "datetime", "translate", "deep_research",
}
DECISIONS = ("direct", "tools", "research")


# ── Cases ──────────────────────────────────────────────────────────────────

@dataclass
class Case:
    id: str
    query: str
    category: str = "other"
    history: list[dict[str, str]] = field(default_factory=list)
    tools: list[str] | None = None         # each entry must be called; "a|b" accepts either
    no_tools: bool = False                  # must answer without calling any tool
    forbid: list[str] = field(default_factory=list)   # tools that must not be called
    tool_args_include: dict[str, str | list[str]] = field(default_factory=dict)
    must_include: list[str] = field(default_factory=list)  # answer substrings, "a|b" alternatives

    @property
    def expected_decision(self) -> str | None:
        """What the LLM should choose, or None when any choice is acceptable."""
        if self.no_tools:
            return "direct"
        if not self.tools:
            return None
        if any(entry == "deep_research" for entry in self.tools):
            return "research"
        if any("deep_research" in entry.split("|") for entry in self.tools):
            return None  # e.g. "deep_research|web_search": either choice is fine
        return "tools"


def load_cases(path: Path = CASES_PATH) -> list[Case]:
    cases: list[Case] = []
    seen: set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        case = Case(**json.loads(line))
        where = f"{path.name}:{line_no}"
        if case.id in seen:
            raise ValueError(f"{where}: duplicate case id {case.id!r}")
        if case.no_tools and case.tools:
            raise ValueError(f"{where}: a case can't have both 'tools' and 'no_tools'")
        named = [n for entry in (case.tools or []) for n in entry.split("|")]
        named += case.forbid + list(case.tool_args_include)
        unknown = set(named) - TOOL_NAMES
        if unknown:
            raise ValueError(f"{where}: unknown tool(s) {sorted(unknown)}")
        seen.add(case.id)
        cases.append(case)
    return cases


def _matches_any(text: str, alternatives: str) -> bool:
    return any(alt.strip().lower() in text.lower() for alt in alternatives.split("|"))


# ── Recorded tool outputs ──────────────────────────────────────────────────

def _words(value: Any) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", json.dumps(value, ensure_ascii=False).lower()))


class FixtureStore:
    """Recorded network-tool outputs, one JSON file per case."""

    def __init__(self, directory: Path = FIXTURES_DIR) -> None:
        self._dir = directory
        self._lock = threading.Lock()

    def _path(self, case_id: str) -> Path:
        return self._dir / f"{case_id}.json"

    def load(self, case_id: str) -> list[dict[str, Any]]:
        path = self._path(case_id)
        if not path.exists():
            return []
        return json.loads(path.read_text(encoding="utf-8")).get("calls", [])

    def lookup(self, case_id: str, tool: str, args: dict[str, Any]) -> str | None:
        """The recorded output whose arguments are most similar to *args*.

        The model rarely phrases a query the same way twice, so an exact
        match is preferred but the closest recorded call (by word overlap)
        is used otherwise.
        """
        calls = [c for c in self.load(case_id) if c["tool"] == tool]
        if not calls:
            return None
        exact = next((c for c in calls if c["args"] == args), None)
        if exact:
            return exact["output"]
        wanted = _words(args)

        def similarity(call: dict[str, Any]) -> float:
            words = _words(call["args"])
            return len(wanted & words) / (len(wanted | words) or 1)

        return max(calls, key=similarity)["output"]

    def record(self, case_id: str, tool: str, args: dict[str, Any], output: str) -> None:
        with self._lock:
            calls = [c for c in self.load(case_id) if not (c["tool"] == tool and c["args"] == args)]
            calls.append({"tool": tool, "args": args, "output": output})
            self._dir.mkdir(parents=True, exist_ok=True)
            self._path(case_id).write_text(
                json.dumps({"case": case_id, "calls": calls}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )


class ReplayTool:
    """Wraps a real tool: replays recorded output, or records it with --record."""

    def __init__(self, tool: Any, store: FixtureStore, record: bool) -> None:
        self._tool = tool
        self._store = store
        self._record = record
        self.case_id = ""
        self.name = tool.name
        self.description = tool.description
        self.input_schema = tool.input_schema
        self.max_output_chars = tool.max_output_chars
        self.known_url_arg = tool.known_url_arg

    def schema(self) -> dict[str, Any]:
        return self._tool.schema()

    def function_spec(self) -> dict[str, Any]:
        return self._tool.function_spec()

    def run(self, **kwargs: Any) -> str:
        if self.name in PURE_TOOLS:
            return self._tool.run(**kwargs)
        if self._record:
            output = self._tool.run(**kwargs)
            self._store.record(self.case_id, self.name, kwargs, output)
            return output
        output = self._store.lookup(self.case_id, self.name, kwargs)
        if output is None:
            return (
                f"Error: no recorded output for {self.name} in eval case {self.case_id!r}. "
                "Run the eval with --record."
            )
        return output


# ── Running ────────────────────────────────────────────────────────────────

@dataclass
class CaseResult:
    id: str
    category: str
    passed: bool
    checks: dict[str, bool]
    expected_decision: str | None
    decision: str
    tools_used: list[str]
    tool_args: dict[str, list[dict[str, Any]]]
    confidence: str
    llm_calls: int
    tool_calls: int
    latency_ms: int
    answer: str


def check_case(case: Case, decision: str, tools_used: list[str],
               tool_args: dict[str, list[dict[str, Any]]], answer: str, source: str) -> dict[str, bool]:
    """All pass/fail checks for one case (pure function, unit-tested)."""
    checks: dict[str, bool] = {}
    if case.no_tools:
        checks["no_tools"] = not tools_used
    for entry in case.tools or []:
        allowed = {name.strip() for name in entry.split("|")}
        checks[f"tool:{entry}"] = any(used in allowed for used in tools_used)
    for tool in case.forbid:
        checks[f"forbid:{tool}"] = tool not in tools_used
    for tool, expected in case.tool_args_include.items():
        blob = json.dumps(tool_args.get(tool, []), ensure_ascii=False)
        for needle in ([expected] if isinstance(expected, str) else expected):
            checks[f"args:{tool}:{needle}"] = _matches_any(blob, needle)
    for needle in case.must_include:
        checks[f"answer:{needle}"] = _matches_any(answer, needle)
    checks["answered"] = source == "agent" and bool(answer.strip())
    return checks


def run_cases(cases: list[Case], record: bool) -> list[CaseResult]:
    from app.agent.context import ChatContext
    from app.agent.types import ChatTurn
    from app.config import get_settings
    from app.llm.groq_client import GroqClient
    from app.request_context import start_request
    from app.services.agent_service import build_components, default_tools

    settings = get_settings()
    store = FixtureStore()
    tools = [ReplayTool(t, store, record) for t in default_tools()]
    components = build_components(settings, GroqClient(settings), tools=tools)

    results: list[CaseResult] = []
    for case in cases:
        for t in tools:
            t.case_id = case.id
        start_request(f"eval-{case.id}"[:24])
        started = time.monotonic()
        ctx = ChatContext(history=[ChatTurn(m["role"], m["content"]) for m in case.history])
        result = components.orchestrator.execute(case.query, ctx=ctx)
        latency_ms = int((time.monotonic() - started) * 1000)

        tool_args: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for step in result.trace:
            if step.kind == "tool" and step.tool:
                tool_args[step.tool].append(step.args or {})

        checks = check_case(case, result.decision, result.tools_used, tool_args,
                            result.answer, result.source)
        results.append(CaseResult(
            id=case.id, category=case.category, passed=all(checks.values()), checks=checks,
            expected_decision=case.expected_decision, decision=result.decision,
            tools_used=result.tools_used, tool_args=dict(tool_args),
            confidence=result.confidence, llm_calls=result.llm_calls,
            tool_calls=result.tool_calls, latency_ms=latency_ms, answer=result.answer,
        ))
        failed = [k for k, v in checks.items() if not v]
        print(
            f"{'PASS' if not failed else 'FAIL'}  {case.id:<22} {result.decision:<8} "
            f"tools={result.tools_used} llm={result.llm_calls} {latency_ms / 1000:.1f}s"
            + (f"  failed={failed}" if failed else ""),
            flush=True,
        )
    return results


# ── Reporting ──────────────────────────────────────────────────────────────

def summarize(results: list[CaseResult]) -> dict[str, Any]:
    if not results:
        return {"total": 0}
    passed = sum(r.passed for r in results)

    by_category: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in results:
        by_category[r.category][0] += r.passed
        by_category[r.category][1] += 1

    matrix: dict[str, Counter] = defaultdict(Counter)
    for r in results:
        if r.expected_decision:
            matrix[r.expected_decision][r.decision] += 1
    judged = [r for r in results if r.expected_decision]
    decision_ok = sum(r.decision == r.expected_decision for r in judged)

    def median(values: list[int]) -> int:
        values = sorted(values)
        return values[len(values) // 2] if values else 0

    return {
        "total": len(results),
        "passed": passed,
        "pass_rate": passed / len(results),
        "decision_accuracy": decision_ok / len(judged) if judged else None,
        "decision_matrix": {k: dict(v) for k, v in matrix.items()},
        "by_category": {k: {"passed": v[0], "total": v[1]} for k, v in sorted(by_category.items())},
        "avg_llm_calls": sum(r.llm_calls for r in results) / len(results),
        "median_latency_ms": median([r.latency_ms for r in results]),
        "median_latency_ms_by_decision": {
            d: median([r.latency_ms for r in results if r.decision == d]) for d in DECISIONS
        },
    }


def print_summary(summary: dict[str, Any]) -> None:
    if not summary.get("total"):
        print("No cases selected.")
        return
    print(f"\nPassed {summary['passed']}/{summary['total']} = {summary['pass_rate']:.1%}")
    if summary["decision_accuracy"] is not None:
        print(f"Decision (direct / tools / research) chosen correctly: {summary['decision_accuracy']:.1%}")
        print("\nexpected \\ chose".ljust(18) + "".join(d.rjust(10) for d in DECISIONS))
        for expected in DECISIONS:
            row = summary["decision_matrix"].get(expected, {})
            print(expected.ljust(17) + "".join(str(row.get(d, 0)).rjust(10) for d in DECISIONS))
    print("\nBy category:")
    for name, c in summary["by_category"].items():
        print(f"  {name:<13} {c['passed']}/{c['total']}")
    lat = summary["median_latency_ms_by_decision"]
    print(
        f"\nAvg LLM calls {summary['avg_llm_calls']:.1f} | median latency "
        f"{summary['median_latency_ms'] / 1000:.1f}s (direct {lat['direct'] / 1000:.1f}s, "
        f"tools {lat['tools'] / 1000:.1f}s, research {lat['research'] / 1000:.1f}s)"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", action="append", default=[], help="run only these case ids")
    parser.add_argument("--category", action="append", default=[], help="run only these categories")
    parser.add_argument("--record", action="store_true", help="call live tools and record their outputs")
    parser.add_argument("--min-pass", type=float, default=0.0, help="exit 1 below this pass rate (0-1)")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cases = load_cases()
    if args.case or args.category:  # union: any listed case or category
        cases = [c for c in cases if c.id in set(args.case) or c.category in set(args.category)]

    import logging

    from app.logging_setup import configure_logging
    configure_logging("WARNING")
    logging.getLogger("app").setLevel(logging.ERROR)

    results = run_cases(cases, record=args.record)
    summary = summarize(results)
    print_summary(summary)

    REPORTS_DIR.mkdir(exist_ok=True)
    path = REPORTS_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(
        {"record": args.record, "summary": summary, "results": [asdict(r) for r in results]},
        ensure_ascii=False, indent=2, default=str,
    ), encoding="utf-8")
    print(f"Report: {path}")
    return 0 if summary.get("pass_rate", 0) >= args.min_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
