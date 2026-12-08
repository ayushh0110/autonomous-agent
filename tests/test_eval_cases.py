"""Offline checks for the eval set and its runner (no API calls)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evals.run_eval import Case, FixtureStore, check_case, load_cases  # noqa: E402


def test_cases_are_well_formed():
    cases = load_cases()
    assert len(cases) >= 50
    decisions = {c.expected_decision for c in cases}
    assert {"direct", "tools", "research"} <= decisions


def test_expected_decision_rules():
    assert Case(id="a", query="q", no_tools=True).expected_decision == "direct"
    assert Case(id="b", query="q", tools=["weather"]).expected_decision == "tools"
    assert Case(id="c", query="q", tools=["deep_research"]).expected_decision == "research"
    assert Case(id="d", query="q", tools=["deep_research|web_search"]).expected_decision is None
    assert Case(id="e", query="q").expected_decision is None


def test_check_case_tool_rules():
    case = Case(id="x", query="q", tools=["weather"], forbid=["deep_research"],
                tool_args_include={"weather": ["paris", "berlin"]}, must_include=["°C|degrees"])
    args = {"weather": [{"location": "Paris"}, {"location": "Berlin"}]}
    ok = check_case(case, "tools", ["weather"], args, "It's 3 °C.", "agent")
    assert all(ok.values()), ok

    bad = check_case(case, "research", ["deep_research", "weather"],
                     {"weather": [{"location": "Paris"}]}, "cold", "agent")
    assert not bad["forbid:deep_research"]
    assert not bad["args:weather:berlin"] and not bad["answer:°C|degrees"]


def test_check_case_no_tools_and_errors():
    case = Case(id="x", query="q", no_tools=True)
    assert check_case(case, "direct", [], {}, "Hi!", "agent")["no_tools"]
    assert not check_case(case, "tools", ["web_search"], {}, "Hi!", "agent")["no_tools"]
    assert not check_case(case, "direct", [], {}, "sorry", "error")["answered"]


def test_fixture_lookup_prefers_exact_then_closest(tmp_path):
    store = FixtureStore(tmp_path)
    store.record("c", "web_search", {"query": "budget hotels in Lisbon"}, "HOTELS")
    store.record("c", "web_search", {"query": "free things to do in Lisbon"}, "SIGHTS")
    assert store.lookup("c", "web_search", {"query": "free things to do in Lisbon"}) == "SIGHTS"
    assert store.lookup("c", "web_search", {"query": "cheap hotels Lisbon"}) == "HOTELS"
    assert store.lookup("c", "weather", {"location": "Lisbon"}) is None
