"""The gateway's /api/generate (src/gateway/main.py): session ids, with a fake RabbitMQ client.
Every test runs on /api/generate and on its pre-/api alias /generate."""
import uuid

import pytest
from fastapi.testclient import TestClient

from gateway import main
from shared.rabbitmq import RpcError


class FakeMQ:
    is_connected = True
    callback_queue = object()

    def __init__(self):
        self.calls = []

    async def call(self, payload, routing_key, timeout):
        self.calls.append(payload)
        return {"response": "ok", "model": "gemma3:1b"}


@pytest.fixture(params=["/api/generate", "/generate"])
def generate_path(request):
    return request.param


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("RABBITMQ_USER", "u")
    monkeypatch.setenv("RABBITMQ_PASS", "p")
    main.get_rabbitmq_settings.cache_clear()
    mq = FakeMQ()
    monkeypatch.setattr(main, "mq_client", mq)
    yield TestClient(main.app), mq        # no `with`: the startup hook (real RabbitMQ) doesn't run
    main.get_rabbitmq_settings.cache_clear()


def test_new_conversation_gets_a_session_id(client, generate_path):
    http, mq = client
    body = http.post(generate_path, json={"prompt": "salut"}).json()

    session_id = uuid.UUID(body["session_id"])          # a valid uuid
    assert mq.calls == [{"prompt": "salut", "session_id": str(session_id)}]
    assert body["response"] == "ok"


def test_given_session_id_is_passed_through(client, generate_path):
    http, mq = client
    sid = str(uuid.uuid4())
    body = http.post(generate_path, json={"prompt": "continua", "session_id": sid}).json()
    assert body["session_id"] == sid
    assert mq.calls[0]["session_id"] == sid


def test_variant_is_passed_only_when_given(client, generate_path):
    http, mq = client
    http.post(generate_path, json={"prompt": "x", "variant": "V1"})
    http.post(generate_path, json={"prompt": "y"})
    assert mq.calls[0]["variant"] == "V1"
    assert "variant" not in mq.calls[1]


@pytest.mark.parametrize("payload", [
    {"prompt": "x", "session_id": "not-a-uuid"},
    {"prompt": "x", "variant": "best"},
    {"prompt": ""},
    {"session_id": str(uuid.uuid4())},
])
def test_invalid_requests_are_rejected(client, generate_path, payload):
    http, mq = client
    assert http.post(generate_path, json=payload).status_code == 422
    assert mq.calls == []


def test_probes_stay_at_the_root(client):
    http, _ = client
    assert http.get("/health").status_code == 200
    assert http.get("/api/health").status_code == 404


@pytest.mark.parametrize("code, status", [("conflict", 409), (None, 502)])
def test_rpc_errors_become_http_statuses(client, generate_path, code, status):
    http, mq = client

    async def fail(payload, routing_key, timeout):
        raise RpcError("conversation already has a request in progress", code=code)

    mq.call = fail
    reply = http.post(generate_path, json={"prompt": "x", "session_id": str(uuid.uuid4())})
    assert reply.status_code == status
    assert "in progress" in reply.json()["detail"]


# ------------------------------------------------------------------ the interface on /
@pytest.fixture
def ui(client, tmp_path):
    (tmp_path / "index.html").write_text("<h1>llm-router</h1>")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "index-abc123.js").write_text("console.log(1)")
    assert main.mount_ui(tmp_path)
    yield client
    main.app.router.routes.pop()          # the mount is the last route; leave main.app as it was


def test_ui_is_served_on_the_root(ui):
    http, _ = ui
    page = http.get("/")
    assert page.status_code == 200 and "llm-router" in page.text
    assert page.headers["cache-control"] == "no-cache"
    asset = http.get("/assets/index-abc123.js")
    assert asset.status_code == 200
    assert "immutable" in asset.headers["cache-control"]


def test_routes_win_over_the_ui(ui, generate_path):
    http, mq = ui
    assert http.post(generate_path, json={"prompt": "salut"}).json()["response"] == "ok"
    assert http.get("/health").json() == {"status": "ok"}
    assert http.get("/missing.js").status_code == 404


def test_no_build_no_ui(tmp_path):
    assert main.mount_ui(tmp_path / "missing") is False
