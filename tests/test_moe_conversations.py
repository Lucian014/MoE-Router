"""/v1/conversations (src/moe_router/conversations.py, indexing.py).

The stream parsing runs without a database. The rest runs the whole app against a real Postgres
with pgvector (skipped without POSTGRES_TEST_PORT, see test_database_memory.py), with fake
classifiers, fake model servers and a fake embedding model; the indexer runs in the app.
"""
import json
import os
import subprocess
import sys
import time
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from moe_router.auth import hash_key, trusted_names
from moe_router.conversations import StreamCapture, answer_of, title_of

# ------------------------------------------------------------------ without a database
SSE_EVENTS = [b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n',
              b'data: {"choices":[{"index":0,"delta":{"content":"Hel"}}]}\n\n',
              b'data: {"choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":"stop"}]}\n\n',
              b"data: [DONE]\n\n"]


def test_stream_capture_reads_the_text_and_holds_back_done():
    cap = StreamCapture()
    raw = b"".join(SSE_EVENTS)
    out = b"".join(cap.feed(raw[i:i + 7]) for i in range(0, len(raw), 7))     # cut anywhere
    out += cap.tail()
    assert out == b"".join(SSE_EVENTS[:-1])                                  # everything but [DONE]
    assert (cap.text, cap.finish_reason, cap.done, cap.complete) == ("Hello", "stop", True, True)


def test_stream_capture_crlf_usage_and_other_choices():
    cap = StreamCapture()
    cap.feed(b'data: {"choices":[{"index":1,"delta":{"content":"other"}}]}\r\n\r\n'
             b'data: {"choices":[{"index":0,"delta":{"content":"mine"}}]}\r\n\r\n'
             b'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":1}}\r\n\r\n'
             b": a comment\r\n\r\n")
    assert cap.text == "mine" and cap.usage["prompt_tokens"] == 5
    assert not cap.complete                                                  # no finish, no [DONE]


def test_answer_of_and_title_of():
    body = json.dumps({"choices": [{"message": {"content": "hi"}}], "usage": {"completion_tokens": 1}}).encode()
    assert answer_of(body) == ("hi", {"completion_tokens": 1})
    assert answer_of(b"not json") == (None, {})
    assert answer_of(b'{"choices": [{"message": {"tool_calls": []}}]}') == (None, {})
    assert title_of("\n  Prima linie  \na doua") == "Prima linie"
    assert len(title_of("x" * 500)) == 80 and title_of("x" * 500).endswith("…")


# ------------------------------------------------------------------ against Postgres
def needs_postgres(test):
    test = pytest.mark.postgres(test)
    return pytest.mark.skipif("POSTGRES_TEST_PORT" not in os.environ, reason="POSTGRES_TEST_PORT not set")(test)


REGISTRY = """
default_model: general
models:
  - name: general
    url: http://general:8000/v1
    categories: [open-qa]
  - name: coder
    url: http://coder:8000/v1
    categories: [coding]
"""


class FakeModels:
    """GET /models and POST /chat/completions; the answer repeats the last user message."""

    def __init__(self):
        self.calls, self.fail = [], {}

    def __call__(self, request: httpx.Request):
        url = str(request.url)
        base = url.removesuffix("/models").removesuffix("/chat/completions")
        name = base.split("//")[1].split(":")[0]
        if url.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": name, "max_model_len": 8192}]})
        body = json.loads(request.content)
        self.calls.append((name, body))
        if name in self.fail:
            return httpx.Response(self.fail[name], json={"error": {"message": "bad"}})
        answer = f"{name} answers: {body['messages'][-1]['content']}"
        if body.get("stream"):
            events = [{"choices": [{"index": 0, "delta": {"content": answer[:5]}}]},
                      {"choices": [{"index": 0, "delta": {"content": answer[5:]}, "finish_reason": "stop"}]}]
            raw = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events) + b"data: [DONE]\n\n"
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=raw)
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": answer}}],
                                         "usage": {"prompt_tokens": 10, "completion_tokens": 3}})


class FakeEmbedder:
    model = "fake-embed"

    async def embed(self, texts):
        from test_database_memory import onehot
        return [onehot(0) for _ in texts]

    async def close(self):
        pass


@pytest.fixture(scope="module")
def migrated():
    from test_database_memory import DATABASE_DIR, _env
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=DATABASE_DIR,
                   env={**os.environ, **_env()}, check=True, capture_output=True)


def make_user(name):
    """A user and a key, written with the test's own engine. Returns (user id, key)."""
    from test_database_memory import db, run

    from database import ApiKeyRepository, UserRepository
    from moe_router.auth import hash_key, key_prefix, new_key

    async def go():
        key = new_key()
        async with db() as s:
            user = await UserRepository(s).get_or_create(name)
            await ApiKeyRepository(s).create(user.id, key_prefix(key), hash_key(key))
        return user.id, key
    return run(go())


def sql(query, **params):
    from test_database_memory import db, run

    async def go():
        async with db() as s:
            result = await s.execute(text(query), params)
            return result.all() if result.returns_rows else None
    return run(go())


@pytest.fixture
def app(migrated, tmp_path, monkeypatch):
    yield from _app(tmp_path, monkeypatch, "keys")


@pytest.fixture
def trusted_app(migrated, tmp_path, monkeypatch):
    yield from _app(tmp_path, monkeypatch, "trusted")


def _app(tmp_path, monkeypatch, auth):
    """The app against the test database, a client with one user's key (`client.other`: a second
    user's headers). keys: the users made beforehand; trusted: made by their first request."""
    from test_database_memory import _env
    from test_moe_proxy import classifier

    from database import session as db_session
    from moe_router.app import create_app
    from moe_router.health import HealthMonitor
    from moe_router.proxy import Upstreams
    from moe_router.settings import Settings
    from shared import config
    from shared.memory import tokens

    for key, value in _env().items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(tokens, "_tokenizer", lambda: None)       # no tokenizer download: estimate
    for cached in (config.get_postgres_settings, config.get_retrieval_settings, db_session.get_engine,
                   db_session._session_factory):
        cached.cache_clear()

    registry = tmp_path / "registry.yaml"
    registry.write_text(REGISTRY)
    models = FakeModels()
    transport = httpx.MockTransport(models)
    cls = classifier("coding")
    settings = Settings(registry=registry, reload_seconds=3600, health_seconds=3600, auth=auth, memory=True,
                        index_poll_seconds=0.05)
    application = create_app(settings, classifier=cls, monitor=HealthMonitor(transport=transport),
                             upstreams=Upstreams(1.0, transport=transport), embedder=FakeEmbedder())
    if auth == "keys":
        names = [f"u-{uuid.uuid4().hex[:10]}" for _ in range(2)]
        (uid, key), (_, other_key) = make_user(names[0]), make_user(names[1])
    else:                                       # keys issued elsewhere, any format
        key, other_key, uid = f"sk-{uuid.uuid4().hex}", f"gw-{uuid.uuid4().hex}", None
        names = [trusted_names(hash_key(k))[0] for k in (key, other_key)]
    with TestClient(application) as client:
        client.headers["authorization"] = f"Bearer {key}"
        client.other = {"authorization": f"Bearer {other_key}"}
        client.models, client.classified, client.user_id = models, cls.seen, uid
        yield client
    sql("DELETE FROM users WHERE name = ANY(:n)", n=names)
    for cached in (config.get_postgres_settings, db_session.get_engine, db_session._session_factory):
        cached.cache_clear()


def new_conversation(client, **body):
    r = client.post("/v1/conversations", json=body or None)
    assert r.status_code == 200, r.text
    return r.json()["id"]


def say(client, cid, content, **extra):
    return client.post(f"/v1/conversations/{cid}/messages", json={"content": content, **extra})


def wait_indexed(cid, turns, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        (n,), = sql("SELECT count(DISTINCT turn) FROM chunks WHERE session_id = :s", s=uuid.UUID(cid))
        if n >= turns:
            return
        time.sleep(0.05)
    raise AssertionError(f"turns of {cid} not indexed in {timeout}s")


@needs_postgres
def test_a_conversation_remembers_its_turns(app):
    cid = new_conversation(app)

    r = say(app, cid, "Scrie o funcție Python care sortează o listă")
    assert r.status_code == 200, r.text
    assert r.headers["x-moe-router-model"] == "coder" and r.headers["x-moe-router-turn"] == "1"
    assert r.headers["x-moe-router-routing"] == "first-turn"
    first_answer = r.json()["choices"][0]["message"]["content"]

    r = say(app, cid, "și descrescător?")                         # short: keeps the conversation's routing
    assert r.status_code == 200, r.text
    assert (r.headers["x-moe-router-turn"], r.headers["x-moe-router-routing"]) == ("2", "short-prompt")
    assert app.classified == ["Scrie o funcție Python care sortează o listă"]
    sent = app.models.calls[-1][1]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "user"]
    assert sent[1]["content"].startswith("Scrie o funcție") and sent[2]["content"] == first_answer
    assert sent[-1]["content"] == "și descrescător?"

    got = app.get(f"/v1/conversations/{cid}").json()
    assert got["title"] == "Scrie o funcție Python care sortează o listă"
    assert [(t["turn"], t["model"]) for t in got["turns"]] == [(1, "coder"), (2, "coder")]
    listed = app.get("/v1/conversations").json()
    assert listed["data"][0]["id"] == cid and listed["has_more"] is False


@needs_postgres
def test_turns_are_indexed_and_the_next_message_retrieves(app):
    cid = new_conversation(app, title="memorie")
    assert say(app, cid, "Cum verific o parolă cu bcrypt în Python?").status_code == 200
    wait_indexed(cid, 1)
    assert say(app, cid, "Și cum o generez prima dată, cu ce cost?").status_code == 200
    rows = sql("SELECT turn, rag_variant, recent_turns, prompt_tokens FROM turns WHERE session_id = :s ORDER BY turn",
               s=uuid.UUID(cid))
    assert [(r[0], r[1]) for r in rows] == [(1, "V0"), (2, "V2")]      # turn 1 had nothing to retrieve
    assert rows[1][2] == 1 and rows[1][3] == 10
    wait_indexed(cid, 2)
    assert sql("SELECT count(*) FROM index_jobs j JOIN turns t ON t.id = j.turn_id WHERE t.session_id = :s",
               s=uuid.UUID(cid)) == [(0,)]
    assert app.get(f"/v1/conversations/{cid}").json()["title"] == "memorie"


@needs_postgres
def test_a_stream_is_relayed_and_stored_before_it_ends(app):
    cid = new_conversation(app)
    r = say(app, cid, "Scrie un haiku", stream=True)
    assert r.status_code == 200
    assert r.text.endswith("data: [DONE]\n\n") and r.text.count("[DONE]") == 1
    turns = app.get(f"/v1/conversations/{cid}").json()["turns"]
    assert turns[0]["assistant"] == "coder answers: Scrie un haiku"
    assert say(app, cid, "altul").status_code == 200                # released: the next one goes through


@needs_postgres
def test_one_message_at_a_time(app):
    cid = new_conversation(app)
    sql("UPDATE sessions SET busy_request = 'other', busy_until = now() + interval '1 minute' WHERE id = :s",
        s=uuid.UUID(cid))
    r = say(app, cid, "salut")
    assert r.status_code == 409 and r.json()["error"]["code"] == "conversation_busy"


@needs_postgres
def test_a_conversation_is_only_its_users(app):
    cid = new_conversation(app)
    for call in (lambda h: app.get(f"/v1/conversations/{cid}", headers=h),
                 lambda h: app.post(f"/v1/conversations/{cid}/messages", json={"content": "x"}, headers=h),
                 lambda h: app.delete(f"/v1/conversations/{cid}", headers=h)):
        r = call(app.other)
        assert r.status_code == 404 and r.json()["error"]["code"] == "conversation_not_found"
    assert app.get("/v1/conversations", headers=app.other).json()["data"] == []
    assert app.delete(f"/v1/conversations/{cid}").json()["deleted"] is True
    assert app.get(f"/v1/conversations/{cid}").status_code == 404
    assert app.get("/v1/conversations/not-a-uuid").status_code == 404
    assert app.get("/v1/conversations").status_code == 200
    assert app.post("/v1/conversations", headers={"authorization": "Bearer nope"}).status_code == 401


@needs_postgres
def test_trusted_keys_each_key_is_its_own_user(trusted_app):
    app = trusted_app
    cid = new_conversation(app)                                     # the key's first request: its user
    assert say(app, cid, "Write a Python function that checks for primes").status_code == 200
    assert app.get(f"/v1/conversations/{cid}", headers=app.other).status_code == 404     # another key
    assert app.get("/v1/conversations", headers=app.other).json()["data"] == []
    listed = app.get("/v1/conversations").json()["data"]                                # the same key again
    assert [c["id"] for c in listed] == [cid]
    (name,), = sql("SELECT u.name FROM sessions s JOIN users u ON u.id = s.user_id WHERE s.id = :s",
                   s=uuid.UUID(cid))
    assert name == trusted_names(hash_key(app.headers["authorization"].split()[1]))[0]
    r = app.get("/v1/conversations", headers={"authorization": ""})
    assert r.status_code == 401 and r.json()["error"]["code"] == "missing_api_key"


@needs_postgres
def test_bad_messages(app):
    cid = new_conversation(app)
    r = app.post(f"/v1/conversations/{cid}/messages", json={"messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 400 and "don't send `messages`" in r.json()["error"]["message"]
    assert say(app, cid, "  ").status_code == 400
    r = say(app, cid, "x", model="nope")
    assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"
    assert app.post(f"/v1/conversations/{cid}/messages", content=b"{", headers={
        "content-type": "application/json"}).status_code == 400


@needs_postgres
def test_a_model_by_name_and_an_upstream_4xx(app):
    cid = new_conversation(app)
    r = say(app, cid, "Ce este fotosinteza?", model="general", temperature=0.2)
    assert r.status_code == 200
    assert r.headers["x-moe-router-reason"] == "requested" and "x-moe-router-category" not in r.headers
    assert app.models.calls[-1][1]["temperature"] == 0.2 and app.classified == []
    (domain,), = sql("SELECT domain FROM sessions WHERE id = :s", s=uuid.UUID(cid))
    assert domain is None                                         # a named model doesn't set the routing

    app.models.fail["general"] = 400
    r = say(app, cid, "din nou", model="general")
    assert r.status_code == 400                                   # the server's answer, as it is
    assert len(app.get(f"/v1/conversations/{cid}").json()["turns"]) == 1
    del app.models.fail["general"]
    assert say(app, cid, "acum", model="general").status_code == 200      # released after the 4xx

