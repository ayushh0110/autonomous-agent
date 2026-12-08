"""Quota meter and visitors' own API keys (offline: Groq HTTP is faked)."""

import logging
import os
import sys

import httpx
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fakes import EchoTool, make_settings  # noqa: E402

from app.llm import groq_client  # noqa: E402
from app.llm.quota import QuotaTracker, parse_duration  # noqa: E402
from app.request_context import current_stats, start_request  # noqa: E402

USER = [{"role": "user", "content": "hi"}]
OWN_KEY = "gsk_" + "A1b2C3d4" * 6
REQ = httpx.Request("POST", "https://x")


def ok_response(remaining=900, limit=1000, tokens=500):
    return httpx.Response(
        200,
        json={"choices": [{"message": {"role": "assistant", "content": "hi"}}],
              "usage": {"total_tokens": tokens}},
        headers={"x-ratelimit-limit-requests": str(limit),
                 "x-ratelimit-remaining-requests": str(remaining)},
        request=REQ,
    )


def capture_posts(monkeypatch, *responses):
    sent = []
    queue = list(responses)

    def fake_post(url, json=None, headers=None, timeout=None):
        sent.append({"auth": headers["Authorization"], "model": json["model"]})
        return queue.pop(0) if len(queue) > 1 else queue[0]

    monkeypatch.setattr(groq_client.httpx, "post", fake_post)
    return sent


# ── Tracker ────────────────────────────────────────────────────────────────

class TestQuotaTracker:

    def test_parse_duration(self):
        assert parse_duration("12m0.5s") == pytest.approx(720.5)
        assert parse_duration("470ms") == pytest.approx(0.47)
        assert parse_duration("nonsense") is None

    def test_fresh_pool_is_full(self):
        snap = QuotaTracker(3, 200_000).snapshot()
        assert snap["percent_left"] == 100 and snap["status"] == "ok"
        assert snap["tokens"] == {"used": 0, "limit": 600_000, "estimated": True}
        assert snap["requests"] is None  # no key has reported yet

    def test_estimate_uses_requests_from_groq_times_average_tokens(self):
        tracker = QuotaTracker(1, 200_000)
        headers = {"x-ratelimit-limit-requests": "1000", "x-ratelimit-remaining-requests": "900"}
        tracker.record_response(0, headers, total_tokens=1000)  # average = 1000 tokens/request
        snap = tracker.snapshot()
        # 100 requests used today × 1000 tokens = 100k of 200k
        assert snap["tokens"]["used"] == 100_000
        assert snap["requests"] == {"used": 100, "limit": 1000, "keys_reporting": 1}
        assert snap["percent_left"] == 50

    def test_exact_daily_figure_from_a_429_wins(self):
        tracker = QuotaTracker(1, 200_000)
        tracker.record_rate_limit(0, "tokens per day (TPD): Limit 250000, Used 240000. Please try again in 5m")
        snap = tracker.snapshot()
        assert snap["tokens"] == {"used": 240_000, "limit": 250_000, "estimated": True}
        assert snap["percent_left"] == 4 and snap["status"] == "low"

    def test_status_reflects_benched_keys(self):
        tracker = QuotaTracker(2, 200_000)
        assert tracker.snapshot([0, 30])["status"] == "limited"
        snap = tracker.snapshot([600, 120])
        assert snap["status"] == "exhausted" and snap["available_in_s"] == 120


# ── Client: shared pool vs own key ─────────────────────────────────────────

class TestClientQuota:

    def test_pool_responses_feed_the_meter_but_critic_calls_dont(self, monkeypatch):
        capture_posts(monkeypatch, ok_response(remaining=990))
        client = groq_client.GroqClient(make_settings())
        client.complete(USER)                                # answering model
        client.complete(USER, model="openai/gpt-oss-120b")   # critic model
        snap = client.quota_snapshot()
        assert snap["requests"]["used"] == 10 and snap["mode"] == "shared"

    def test_own_key_bypasses_the_pool_and_reports_its_own_quota(self, monkeypatch):
        sent = capture_posts(monkeypatch, ok_response(remaining=995))
        client = groq_client.GroqClient(make_settings(groq_api_keys=("pool1", "pool2")))
        start_request(user_api_key=OWN_KEY)
        client.complete(USER)

        assert sent[0]["auth"] == f"Bearer {OWN_KEY}"
        own = current_stats().own_key_quota
        assert own["mode"] == "own_key" and own["requests"]["used"] == 5
        assert client.quota_snapshot()["requests"] is None  # shared meter untouched
        start_request()  # back to the pool for later tests

    def test_rejected_own_key_raises_a_clear_error(self, monkeypatch):
        capture_posts(monkeypatch, httpx.Response(
            401, json={"error": {"code": "invalid_api_key"}}, request=REQ))
        client = groq_client.GroqClient(make_settings())
        start_request(user_api_key=OWN_KEY)
        with pytest.raises(groq_client.InvalidApiKeyError):
            client.complete(USER)
        start_request()

    def test_own_key_never_appears_in_logs(self, monkeypatch, caplog):
        capture_posts(monkeypatch,
                      httpx.Response(429, text="Please try again in 1m", request=REQ),
                      httpx.Response(401, text="Invalid API Key", request=REQ))
        client = groq_client.GroqClient(make_settings())
        caplog.set_level(logging.DEBUG)
        start_request(user_api_key=OWN_KEY)
        with pytest.raises(RuntimeError):
            client.complete(USER)
        start_request()
        assert OWN_KEY not in caplog.text

    def test_agent_explains_key_problems_in_plain_words(self, monkeypatch):
        from app.agent.tool_agent import ToolAgent
        capture_posts(monkeypatch, httpx.Response(401, text="Invalid API Key", request=REQ))
        client = groq_client.GroqClient(make_settings())
        start_request(user_api_key=OWN_KEY)
        run = ToolAgent(client, [EchoTool("search")]).run(USER)
        start_request()
        assert run.status == "error" and "rejected your API key" in run.answer

    def test_check_user_key_validates_with_one_request(self, monkeypatch):
        sent = capture_posts(monkeypatch, ok_response(remaining=999))
        client = groq_client.GroqClient(make_settings())
        snap = client.check_user_key(OWN_KEY)
        assert len(sent) == 1 and sent[0]["auth"] == f"Bearer {OWN_KEY}"
        assert snap["mode"] == "own_key" and snap["percent_left"] == 99


# ── API ────────────────────────────────────────────────────────────────────

class FakeQuotaLLM:
    def __init__(self):
        self.checked = []

    def quota_snapshot(self):
        return {"mode": "shared", "status": "ok", "percent_left": 80}

    def probe_stale_keys(self, max_age_s=600.0):
        return 0

    def check_user_key(self, key):
        self.checked.append(key)
        if key.endswith("BAD" * 7):
            raise groq_client.InvalidApiKeyError("rejected")
        return {"mode": "own_key", "status": "ok", "percent_left": 99}


@pytest.fixture
def api(monkeypatch):
    from fastapi.testclient import TestClient
    from app import main
    from app.services import agent_service

    llm = FakeQuotaLLM()
    components = agent_service.Components(make_settings(), None, None, llm)
    monkeypatch.setattr(agent_service, "get_components", lambda: components)
    return TestClient(main.app), llm, main


class TestQuotaApi:

    def test_shared_quota(self, api):
        client, _, _ = api
        assert client.get("/quota").json()["percent_left"] == 80

    def test_own_key_is_validated(self, api):
        client, llm, _ = api
        data = client.get("/quota", headers={"X-Groq-Api-Key": OWN_KEY}).json()
        assert data["mode"] == "own_key" and llm.checked == [OWN_KEY]

    def test_rejected_and_malformed_keys(self, api):
        client, _, _ = api
        bad = "gsk_" + "BAD" * 7
        assert client.get("/quota", headers={"X-Groq-Api-Key": bad}).status_code == 401
        assert client.get("/quota", headers={"X-Groq-Api-Key": "not-a-key"}).status_code == 400

    def test_chat_passes_the_key_through(self, api, monkeypatch):
        from app.agent.types import PipelineResult
        client, _, main = api
        seen = {}

        def fake_chat(**kwargs):
            seen.update(kwargs)
            return PipelineResult(answer="ok", decision="direct", quota={"mode": "own_key"}), None

        monkeypatch.setattr(main.agent_service, "chat", fake_chat)
        data = client.post("/chat", json={"query": "hi"}, headers={"X-Groq-Api-Key": OWN_KEY}).json()
        assert seen["user_api_key"] == OWN_KEY and data["quota"] == {"mode": "own_key"}
        client.post("/chat", json={"query": "hi"})
        assert seen["user_api_key"] is None
