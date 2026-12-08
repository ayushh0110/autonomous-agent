"""Regression tests for: concurrency, optional tool
inputs, calculator resource limits, and web_reader SSRF protection.

All tests run offline (LLM, DNS and HTTP are faked).
"""

import inspect
import os
import socket
import sys
import threading
import time

import httpx
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from fakes import FakeLLM, answer, make_settings, tool_calls  # noqa: E402


# ═══════════════════════════════════════════════════════════════════════════
# 2. Concurrency
# ═══════════════════════════════════════════════════════════════════════════

class TestConcurrency:

    def test_chat_endpoint_is_sync(self):
        from app import main
        assert not inspect.iscoroutinefunction(main.chat)

    def test_slow_requests_run_in_parallel(self, monkeypatch):
        from fastapi.testclient import TestClient
        from app import main
        from app.agent.types import PipelineResult

        def slow_chat(**kwargs):
            time.sleep(0.5)
            return PipelineResult(answer="done", decision="direct_answer"), None

        monkeypatch.setattr(main.agent_service, "chat", slow_chat)
        client = TestClient(main.app)

        statuses = []
        def post():
            statuses.append(client.post("/chat", json={"query": "x"}).status_code)

        threads = [threading.Thread(target=post) for _ in range(3)]
        start = time.monotonic()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        elapsed = time.monotonic() - start

        assert statuses == [200, 200, 200]
        assert elapsed < 1.2, f"requests were serialized ({elapsed:.2f}s)"

    def test_tool_cache_is_request_scoped(self):
        from app.agent.tool_agent import ToolAgent
        from app.tools.calculator_tool import CalculatorTool

        llm = FakeLLM([tool_calls(("calculator", {"expression": "2+2"})), answer("4")])
        agent = ToolAgent(llm, [CalculatorTool()])
        cache: dict = {}
        run = agent.run([{"role": "user", "content": "what is 2+2"}], tool_cache=cache)

        assert run.answer == "4"
        assert len(cache) == 1
        assert not hasattr(agent, "_tool_cache")

    def test_groq_key_reservations_respect_gap_across_threads(self):
        from app.llm import groq_client

        client = groq_client.GroqClient(make_settings(
            groq_api_key="k1", groq_api_keys=("k1", "k2"), llm_min_request_gap_s=0.1,
        ))

        uses: list[tuple[int, float]] = []
        lock = threading.Lock()
        def worker():
            idx, _ = client._acquire_key()
            with lock:
                uses.append((idx, time.monotonic()))

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        for key in (0, 1):
            times = sorted(t for i, t in uses if i == key)
            assert len(times) == 3, "calls should spread evenly over both keys"
            gaps = [b - a for a, b in zip(times, times[1:])]
            assert all(g >= 0.09 for g in gaps), gaps


# ═══════════════════════════════════════════════════════════════════════════
# 3. Optional tool inputs
# ═══════════════════════════════════════════════════════════════════════════

class TestRegistryOptionalInputs:

    def setup_method(self):
        from app.tools.registry import ToolRegistry
        from app.tools.datetime_tool import DateTimeTool
        from app.tools.unit_converter_tool import UnitConverterTool
        self.registry = ToolRegistry([DateTimeTool(), UnitConverterTool()])

    def test_optional_inputs_may_be_omitted(self):
        result = self.registry.execute("datetime", {"action": "now"})
        assert not result.startswith("Error:"), result

    def test_optional_input_may_be_null(self):
        result = self.registry.execute("datetime", {"action": "now", "timezone": None})
        assert not result.startswith("Error:"), result

    def test_required_inputs_still_enforced(self):
        result = self.registry.execute("unit_converter", {"value": 5, "from_unit": "km"})
        assert result.startswith("Error:") and "to_unit" in result

    def test_translate_from_lang_is_optional(self):
        from app.tools.translation_tool import TranslationTool
        schema = TranslationTool().input_schema
        assert schema["from_lang"]["required"] is False
        assert schema["text"].get("required", True) is True


# ═══════════════════════════════════════════════════════════════════════════
# 4. Calculator resource limits
# ═══════════════════════════════════════════════════════════════════════════

class TestCalculatorLimits:

    def setup_method(self):
        from app.tools.calculator_tool import CalculatorTool
        self.tool = CalculatorTool()

    @pytest.mark.parametrize("expr", [
        "9**9**9**9",
        "factorial(100000000)",
        "2**10000*2**10000",
        "pow(10, 400)",
        "1" * 400,
    ])
    def test_huge_computations_rejected_quickly(self, expr):
        start = time.monotonic()
        result = self.tool.run(expression=expr)
        assert result.startswith("Error:"), result
        assert time.monotonic() - start < 1.0

    @pytest.mark.parametrize("expr", [
        "(1).real", "x + 1", "sqrt", "True + 1", "round(x=1)",
    ])
    def test_non_math_rejected(self, expr):
        assert self.tool.run(expression=expr).startswith("Error:")

    @pytest.mark.parametrize("expr,expected", [
        ("7//2", "3"), ("-5 % 3", "1"), ("2**-3", "0.125"),
        ("round(2.567, 2)", "2.57"), ("max(1, 2, 3)", "3"), ("10**300", "1" + "0" * 300),
    ])
    def test_normal_math_still_works(self, expr, expected):
        assert self.tool.run(expression=expr).endswith(f"= {expected}")


# ═══════════════════════════════════════════════════════════════════════════
# 5. web_reader SSRF protection
# ═══════════════════════════════════════════════════════════════════════════

def _fake_dns(mapping):
    def getaddrinfo(host, port, *args, **kwargs):
        if host not in mapping:
            raise socket.gaierror("unknown host")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (mapping[host], port))]
    return getaddrinfo


class TestWebReaderSSRF:

    @pytest.mark.parametrize("url", [
        "http://127.0.0.1/", "http://localhost/", "http://169.254.169.254/latest/",
        "http://10.1.2.3/", "http://192.168.0.1/", "http://[::1]/",
        "http://[::ffff:127.0.0.1]/", "http://0.0.0.0/",
    ])
    def test_private_addresses_blocked(self, url, monkeypatch):
        from app.tools import web_reader
        monkeypatch.setattr(
            web_reader.socket, "getaddrinfo",
            _fake_dns({"localhost": "127.0.0.1"}) if "localhost" in url
            else socket.getaddrinfo,
        )
        with pytest.raises(ValueError, match="non-public"):
            web_reader._ensure_public_url(httpx.URL(url))

    def test_hostname_resolving_to_private_ip_blocked(self, monkeypatch):
        from app.tools import web_reader
        monkeypatch.setattr(web_reader.socket, "getaddrinfo", _fake_dns({"evil.example": "10.0.0.7"}))
        with pytest.raises(ValueError, match="non-public"):
            web_reader._ensure_public_url(httpx.URL("https://evil.example/page"))

    def _patch_http(self, monkeypatch, handler, dns):
        from app.tools import web_reader
        monkeypatch.setattr(web_reader.socket, "getaddrinfo", _fake_dns(dns))
        real_client = httpx.Client
        monkeypatch.setattr(
            web_reader.httpx, "Client",
            lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
        )
        return web_reader.WebReaderTool

    def test_redirect_to_private_address_blocked(self, monkeypatch):
        requested = []
        def handler(request):
            requested.append(str(request.url))
            return httpx.Response(302, headers={"location": "http://internal.example/secret"})

        tool_cls = self._patch_http(
            monkeypatch, handler,
            {"public.example": "93.184.216.34", "internal.example": "10.0.0.8"},
        )
        result = tool_cls().run(url="https://public.example/start")
        assert result.startswith("Error:") and "non-public" in result
        assert requested == ["https://public.example/start"]

    def test_oversized_body_rejected(self, monkeypatch):
        def handler(request):
            return httpx.Response(
                200, headers={"content-type": "text/html"}, content=b"a" * 600_000,
            )
        tool_cls = self._patch_http(monkeypatch, handler, {"big.example": "93.184.216.34"})
        result = tool_cls().run(url="https://big.example/")
        assert result.startswith("Error:") and "too large" in result

    def test_public_page_still_read(self, monkeypatch):
        html = (
            "<html><head><title>T</title></head><body><article>"
            + "<p>The Example Corporation reported revenue of 42 million dollars in 2024 "
              "according to its annual filing.</p>" * 5
            + "</article></body></html>"
        )
        def handler(request):
            if request.url.path == "/":
                return httpx.Response(301, headers={"location": "/article"})
            return httpx.Response(200, headers={"content-type": "text/html"}, text=html)

        tool_cls = self._patch_http(monkeypatch, handler, {"news.example": "93.184.216.34"})
        result = tool_cls().run(url="https://news.example/")
        assert result.startswith("Content extracted from"), result
        assert "42 million" in result
