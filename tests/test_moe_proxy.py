"""The proxy of the portable router: /v1/chat/completions (src/moe_router/app.py, proxy.py), with
fake classifiers and fake model servers (httpx.MockTransport)."""
import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from moe_router.app import create_app
from moe_router.health import HealthMonitor
from moe_router.proxy import Unavailable, Upstreams, upstream_body
from moe_router.registry import Model
from moe_router.settings import Settings
from router.classifier import ComplexityPrediction, DomainPrediction

REGISTRY = """
defaults:
  api_key_env: MODELS_KEY
  max_output_tokens: 256
default_model: general
models:
  - name: general
    url: http://general:8000/v1
    categories: [open-qa]
  - name: coder
    url: http://coder:8000/v1
    served_name: Qwen/Coder-7B
    categories: [coding]
"""

SSE = [b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n',
       b'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n',
       b"data: [DONE]\n\n"]


class FakeServers:
    """GET /models and POST /chat/completions per base url; `fail` = {url: exception or status}."""

    def __init__(self, fail=None):
        self.fail = fail or {}
        self.calls = []

    def served(self, base):
        return {"http://general:8000/v1": [{"id": "meta/Llama-8B"}],
                "http://coder:8000/v1": [{"id": "Qwen/Coder-7B"}]}[base]

    def __call__(self, request: httpx.Request):
        url = str(request.url)
        if url.endswith("/models"):
            return httpx.Response(200, json={"data": self.served(url.removesuffix("/models"))})
        base = url.removesuffix("/chat/completions")
        body = json.loads(request.content)
        self.calls.append((base, body, request.headers.get("authorization")))
        fail = self.fail.get(base)
        if isinstance(fail, Exception):
            raise fail
        if isinstance(fail, int):
            return httpx.Response(fail, json={"error": {"message": f"upstream {fail}"}})
        if body.get("stream"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=b"".join(SSE))
        return httpx.Response(200, json={"id": "x", "model": body["model"],
                                         "choices": [{"message": {"role": "assistant", "content": f"from {base}"}}]})


def classifier(category="coding", level="high"):
    seen = []

    def factory():
        def classify(text):
            seen.append(text)
            return (DomainPrediction(category, 0.9, {category: 0.9}, "full"),
                    ComplexityPrediction(level, 0.8, {}, "full"))
        return classify
    factory.seen = seen
    return factory


@pytest.fixture
def registry_file(tmp_path):
    path = tmp_path / "registry.yaml"
    path.write_text(REGISTRY)
    return path


def make_client(registry_file, servers, category="coding", queue_timeout=1.0):
    transport = httpx.MockTransport(servers)
    settings = Settings(registry=registry_file, reload_seconds=3600, health_seconds=3600)
    cls = classifier(category)
    app = create_app(settings, classifier=cls, monitor=HealthMonitor(transport=transport),
                     upstreams=Upstreams(queue_timeout=queue_timeout, transport=transport))
    return TestClient(app), app.state.router, cls


def chat(client, model="auto", **extra):
    return client.post("/v1/chat/completions",
                       json={"model": model, "messages": [{"role": "user", "content": "write a sort"}], **extra})


# ------------------------------------------------------------------ routed requests
def test_auto_goes_to_the_routed_model_under_its_served_name(registry_file, monkeypatch):
    monkeypatch.setenv("MODELS_KEY", "k")
    servers = FakeServers()
    client, _, cls = make_client(registry_file, servers)
    with client:
        r = chat(client, temperature=0.2)
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"] == "from http://coder:8000/v1"
    assert (r.headers["x-moe-router-model"], r.headers["x-moe-router-reason"]) == ("coder", "match")
    assert (r.headers["x-moe-router-category"], r.headers["x-moe-router-complexity"]) == ("coding", "high")
    base, body, auth = servers.calls[-1]
    assert body["model"] == "Qwen/Coder-7B" and body["temperature"] == 0.2
    assert body["max_tokens"] == 256 and auth == "Bearer k"
    assert cls.seen == ["write a sort"]


def test_a_model_named_by_the_client_is_used_without_classifying(registry_file):
    servers = FakeServers()
    client, _, cls = make_client(registry_file, servers)
    with client:
        r = chat(client, model="general", max_tokens=5)
    assert r.headers["x-moe-router-model"] == "general" and r.headers["x-moe-router-reason"] == "requested"
    assert "x-moe-router-category" not in r.headers
    assert servers.calls[-1][1]["max_tokens"] == 5 and servers.calls[-1][1]["model"] == "meta/Llama-8B"
    assert cls.seen == []


def test_unknown_model_is_404_in_openai_format(registry_file):
    client, _, _ = make_client(registry_file, FakeServers())
    with client:
        r = chat(client, model="gpt-5")
    assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"


@pytest.mark.parametrize("body", [{}, {"messages": []}, {"messages": "hi"},
                                  {"model": "auto", "messages": [{"role": "system", "content": "x"}]}])
def test_bad_requests_are_400(registry_file, body):
    client, _, _ = make_client(registry_file, FakeServers())
    with client:
        r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 400 and "message" in r.json()["error"]


def test_stream_is_passed_through_and_frees_the_slot(registry_file):
    client, state, _ = make_client(registry_file, FakeServers())
    with client:
        with client.stream("POST", "/v1/chat/completions",
                           json={"model": "auto", "stream": True,
                                 "messages": [{"role": "user", "content": "x"}]}) as r:
            assert r.headers["content-type"].startswith("text/event-stream")
            assert r.headers["x-moe-router-model"] == "coder"
            data = b"".join(r.iter_bytes())
        assert data == b"".join(SSE)
        coder = state.registry.get("coder")
        assert not state.upstreams._slot(coder).locked()


# ------------------------------------------------------------------ failures
def test_unreachable_model_falls_back_to_the_default_and_is_marked_down(registry_file):
    servers = FakeServers(fail={"http://coder:8000/v1": httpx.ConnectError("refused")})
    client, state, _ = make_client(registry_file, servers)
    with client:
        r = chat(client)
        assert r.status_code == 200
        assert (r.headers["x-moe-router-model"], r.headers["x-moe-router-reason"]) == ("general", "fallback:unreachable")
        assert state.monitor.statuses["coder"].up is False
        # the next request skips it without trying
        servers.calls.clear()
        r = chat(client)
        assert r.headers["x-moe-router-reason"] == "fallback:unavailable"
        assert [c[0] for c in servers.calls] == ["http://general:8000/v1"]


def test_5xx_falls_back_but_4xx_is_the_clients_answer(registry_file):
    client, _, _ = make_client(registry_file, FakeServers(fail={"http://coder:8000/v1": 503}))
    with client:
        r = chat(client)
    assert r.status_code == 200 and r.headers["x-moe-router-reason"] == "fallback:upstream-5xx"

    client, _, _ = make_client(registry_file, FakeServers(fail={"http://coder:8000/v1": 400}))
    with client:
        r = chat(client)
    assert r.status_code == 400 and r.json() == {"error": {"message": "upstream 400"}}
    assert r.headers["x-moe-router-model"] == "coder"


def test_a_named_model_that_fails_is_503_without_fallback(registry_file):
    servers = FakeServers(fail={"http://coder:8000/v1": 502})
    client, _, _ = make_client(registry_file, servers)
    with client:
        r = chat(client, model="coder")
    assert r.status_code == 503 and r.json()["error"]["code"] == "model_unavailable"
    assert [c[0] for c in servers.calls] == ["http://coder:8000/v1"]


def test_everything_failing_is_503(registry_file):
    servers = FakeServers(fail={"http://coder:8000/v1": httpx.ConnectError("x"),
                                "http://general:8000/v1": httpx.ReadTimeout("slow")})
    client, _, _ = make_client(registry_file, servers)
    with client:
        r = chat(client)
    assert r.status_code == 503
    assert "coder" in r.json()["error"]["message"] and "general" in r.json()["error"]["message"]


# ------------------------------------------------------------------ concurrency (proxy.py)
def test_a_model_takes_at_most_max_concurrency_requests():
    release = asyncio.Event()

    async def slow_stream():
        yield b"data: 1\n\n"
        await release.wait()
        yield b"data: [DONE]\n\n"

    def handler(request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=slow_stream())

    model = Model("m", "http://m/v1", max_concurrency=1)

    async def go():
        ups = Upstreams(queue_timeout=0.05, transport=httpx.MockTransport(handler))
        first = await ups.forward(model, "m", {"messages": []}, stream=True)
        with pytest.raises(Unavailable) as e:
            await ups.forward(model, "m", {"messages": []}, stream=True)
        assert e.value.reason == "busy"
        release.set()
        assert b"".join([c async for c in first.stream]) == b"data: 1\n\ndata: [DONE]\n\n"
        await first.close()                                     # idempotent
        second = await ups.forward(model, "m", {"messages": []}, stream=False)
        assert second.status_code == 200
        await ups.close()

    asyncio.run(go())


def test_a_stream_never_read_frees_its_slot_on_close():
    model = Model("m", "http://m/v1", max_concurrency=1)

    async def go():
        ups = Upstreams(queue_timeout=0.01, transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"x")))
        reply = await ups.forward(model, "m", {}, stream=True)
        await reply.close()                                     # the client left before the first byte
        await ups.forward(model, "m", {}, stream=False)          # the slot is free again
        await ups.close()

    asyncio.run(go())


def test_busy_model_named_by_the_client_is_429(registry_file):
    client, state, _ = make_client(registry_file, FakeServers(), queue_timeout=0.01)
    with client:
        coder = state.registry.get("coder")
        sem = state.upstreams._slot(coder)
        for _ in range(coder.max_concurrency):                  # every slot taken
            client.portal.call(sem.acquire)
        r = chat(client, model="coder")
    assert r.status_code == 429 and r.json()["error"]["code"] == "model_busy"


def test_upstream_body_keeps_the_clients_limit():
    m = Model("m", "u", max_output_tokens=100)
    assert upstream_body({"model": "auto"}, "real", m) == {"model": "real", "max_tokens": 100}
    assert upstream_body({"max_completion_tokens": 7}, "real", m) == {"model": "real", "max_completion_tokens": 7}


def test_headers_and_a_key_file_reach_the_server_for_chat_and_health(tmp_path):
    token = tmp_path / "token"
    token.write_text("sa-token")
    model = Model("worker", "https://inference.example/ns/worker/v1", ("open-qa",), served_name="Worker",
                  api_key_file=str(token), headers=(("x-gateway-model-name", "Worker"),))
    seen = []

    def handler(request: httpx.Request):
        seen.append((request.url.path, request.headers.get("authorization"),
                     request.headers.get("x-gateway-model-name")))
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "Worker"}]})
        return httpx.Response(200, json={"choices": []})

    from moe_router.registry import parse_registry
    reg = parse_registry(f"""
default_model: worker
models:
  - name: worker
    url: {model.url}
    served_name: Worker
    api_key_file: {token}
    headers: {{ x-gateway-model-name: Worker }}
    categories: [open-qa]
""")
    assert reg.get("worker") == model

    async def run():
        ups = Upstreams(transport=httpx.MockTransport(handler))
        monitor = HealthMonitor(transport=httpx.MockTransport(handler))
        await ups.forward(model, "Worker", {"messages": []}, stream=False)
        await monitor.check(reg)
        await ups.close()
        await monitor.close()
        return monitor

    monitor = asyncio.run(run())
    assert seen == [("/ns/worker/v1/chat/completions", "Bearer sa-token", "Worker"),
                    ("/ns/worker/v1/models", "Bearer sa-token", "Worker")]
    assert monitor.statuses["worker"].up
