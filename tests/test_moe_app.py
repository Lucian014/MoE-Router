"""The portable router's HTTP API and model checks (src/moe_router/app.py, health.py), with fake
classifiers and fake model servers (httpx.MockTransport)."""
import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from moe_router.app import create_app, last_user_text
from moe_router.health import HealthMonitor, status_of
from moe_router.registry import Model, parse_registry
from moe_router.settings import Settings
from router.classifier import ComplexityPrediction, DomainPrediction

REGISTRY = """
defaults:
  api_key_env: MODELS_KEY
default_model: general
models:
  - name: general
    url: http://general:8000/v1
    categories: [open-qa]
  - name: coder
    url: http://coder:8000/v1
    categories: [coding, math]
    tier: high
  - name: coder-small
    url: http://coder:8000/v1
    served_name: Qwen/Coder-1.5B
    categories: [coding]
    tier: low
"""

# what each fake server serves; a url missing here is down
SERVED = {
    "http://general:8000/v1": [{"id": "meta/Llama-8B", "max_model_len": 32768}],
    "http://coder:8000/v1": [{"id": "coder"}, {"id": "Qwen/Coder-1.5B", "max_model_len": 16384}],
}


def fake_servers(served, seen_keys=None):
    def handler(request: httpx.Request):
        base = str(request.url).removesuffix("/models")
        if seen_keys is not None:
            seen_keys.append(request.headers.get("authorization"))
        if base not in served:
            raise httpx.ConnectError("connection refused")
        return httpx.Response(200, json={"object": "list", "data": served[base]})
    return httpx.MockTransport(handler)


def fake_classifier(category="coding", level="high"):
    def classify(text):
        probs = {category: 0.9, "open-qa": 0.1}
        return (DomainPrediction(category, 0.9, probs, "full"),
                ComplexityPrediction(level, 0.8 if level == "high" else 0.2, {}, "full"))
    seen = []

    def factory():
        def wrapped(text):
            seen.append(text)
            return classify(text)
        return wrapped
    factory.seen = seen
    return factory


@pytest.fixture
def registry_file(tmp_path):
    path = tmp_path / "registry.yaml"
    path.write_text(REGISTRY)
    return path


def make_client(registry_file, classifier=None, served=SERVED):
    settings = Settings(registry=registry_file, reload_seconds=3600, health_seconds=3600)
    app = create_app(settings, classifier=classifier or fake_classifier(),
                     monitor=HealthMonitor(transport=fake_servers(served)))
    return TestClient(app), app.state.router


# ------------------------------------------------------------------ health.py
def test_status_resolves_the_served_name_and_context():
    up = status_of(Model("general", "http://g/v1"), SERVED["http://general:8000/v1"], 0)
    assert (up.up, up.served_name, up.context_window) == (True, "meta/Llama-8B", 32768)
    by_name = status_of(Model("coder", "http://c/v1"), SERVED["http://coder:8000/v1"], 0)
    assert (by_name.up, by_name.served_name, by_name.context_window) == (True, "coder", None)
    explicit = status_of(Model("x", "http://c/v1", served_name="Qwen/Coder-1.5B"), SERVED["http://coder:8000/v1"], 0)
    assert (explicit.up, explicit.context_window) == (True, 16384)


def test_status_down_when_the_server_serves_several_others():
    s = status_of(Model("missing", "http://c/v1"), SERVED["http://coder:8000/v1"], 0)
    assert not s.up and "served_name" in s.error


def check_once(monitor, reg):
    async def run():
        try:
            return await monitor.check(reg)
        finally:
            await monitor.close()
    return asyncio.run(run())


def test_monitor_asks_each_server_once_with_its_key(monkeypatch):
    monkeypatch.setenv("MODELS_KEY", "k1")
    keys = []
    monitor = HealthMonitor(transport=fake_servers(SERVED, keys))
    reg = parse_registry(REGISTRY)
    changed = check_once(monitor, reg)
    assert keys == ["Bearer k1", "Bearer k1"]                 # 2 urls for 3 models
    assert set(changed) == {"general", "coder", "coder-small"}
    assert monitor.up(reg) == {"general", "coder", "coder-small"}


def test_monitor_marks_an_unreachable_server_down():
    monitor = HealthMonitor(transport=fake_servers({"http://general:8000/v1": SERVED["http://general:8000/v1"]}))
    reg = parse_registry(REGISTRY)
    assert monitor.up(reg) == {"general", "coder", "coder-small"}     # not checked yet: up
    check_once(monitor, reg)
    assert monitor.up(reg) == {"general"}
    assert "connection refused" in monitor.statuses["coder"].error
    assert reg.select("coding", "high", monitor.up(reg)) == (reg.get("general"), "fallback:unavailable")


# ------------------------------------------------------------------ the API
def test_health_ready_and_models(registry_file):
    client, state = make_client(registry_file)
    with client:
        client.portal.call(state.check_health)
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/ready").status_code == 200
        data = client.get("/v1/models").json()["data"]
        assert [m["id"] for m in data] == ["auto", "general", "coder", "coder-small"]
        general = data[1]["moe_router"]
        assert general["default"] and general["up"] and general["context_window"] == 32768
        assert data[2]["moe_router"]["categories"] == ["coding", "math"]
        assert data[2]["moe_router"]["context_window"] == 4096          # not given by the server: default


@pytest.mark.parametrize("category, level, model, reason", [
    ("coding", "high", "coder", "match"),
    ("coding", "low", "coder-small", "match"),
    ("math", "low", "coder", "other-level"),
    ("translation", "high", "general", "fallback:no-model"),
])
def test_route(registry_file, category, level, model, reason):
    client, state = make_client(registry_file, fake_classifier(category, level))
    with client:
        client.portal.call(state.check_health)
        body = client.post("/v1/route", json={"model": "auto", "messages": [{"role": "user", "content": "x"}]}).json()
    assert (body["model"], body["reason"], body["category"], body["complexity"]) == (model, reason, category, level)


def test_route_reports_the_served_name(registry_file):
    client, state = make_client(registry_file, fake_classifier("coding", "low"))
    with client:
        client.portal.call(state.check_health)
        body = client.post("/v1/route", json={"prompt": "fix this"}).json()
    assert body["served_name"] == "Qwen/Coder-1.5B" and body["context_window"] == 16384


def test_route_classifies_the_last_user_message(registry_file):
    classifier = fake_classifier()
    client, _ = make_client(registry_file, classifier)
    messages = [{"role": "system", "content": "be brief"},
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": [{"type": "text", "text": "second"},
                                             {"type": "image_url", "image_url": {"url": "x"}}]}]
    with client:
        assert client.post("/v1/route", json={"messages": messages}).status_code == 200
    assert classifier.seen[-1] == "second"


@pytest.mark.parametrize("body", [{}, {"messages": []}, {"messages": [{"role": "system", "content": "x"}]},
                                  {"prompt": "   "}])
def test_route_without_a_prompt_is_400(registry_file, body):
    client, _ = make_client(registry_file)
    with client:
        assert client.post("/v1/route", json=body).status_code == 400


def test_route_skips_a_down_model(registry_file):
    served = {"http://general:8000/v1": SERVED["http://general:8000/v1"]}
    client, state = make_client(registry_file, fake_classifier("coding", "high"), served)
    with client:
        client.portal.call(state.check_health)
        body = client.post("/v1/route", json={"prompt": "x"}).json()
    assert (body["model"], body["reason"]) == ("general", "fallback:unavailable")


def test_last_user_text():
    assert last_user_text([]) is None
    assert last_user_text([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]) == "a"


# ------------------------------------------------------------------ hot reload
def test_registry_reload_swaps_a_valid_file_and_keeps_the_old_on_errors(registry_file):
    client, state = make_client(registry_file)
    with client:
        first = state.registry
        assert client.portal.call(state.reload_registry) is False        # unchanged

        registry_file.write_text(REGISTRY.replace("tier: high", "tier: medium"))
        assert client.portal.call(state.reload_registry) is False
        assert state.registry is first and "tier must be one of" in state.registry_error
        assert client.get("/ready").json()["registry_error"]

        registry_file.write_text(REGISTRY + "  - name: writer\n    url: http://w/v1\n    categories: [creative-writing]\n")
        assert client.portal.call(state.reload_registry) is True
        assert state.registry.get("writer") and state.registry_error is None
        assert "writer" in [m["id"] for m in client.get("/v1/models").json()["data"]]


def test_invalid_registry_at_start_up_fails(tmp_path):
    path = tmp_path / "registry.yaml"
    path.write_text("default_model: x\nmodels: []\n")
    client, _ = make_client(path)
    with pytest.raises(Exception, match="invalid registry"):
        with client:
            pass
