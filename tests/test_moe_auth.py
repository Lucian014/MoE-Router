"""API keys (src/moe_router/auth.py) and their use by the app, with a fake key lookup (no database)."""
import asyncio
import uuid

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from test_moe_app import SERVED, fake_classifier, fake_servers, registry_file  # noqa: F401

from moe_router import app as app_module
from moe_router.app import create_app
from moe_router.auth import (
    KEY_PREFIX,
    KeyStore,
    Principal,
    bearer_token,
    hash_key,
    key_prefix,
    new_key,
    register_in_database,
    trusted_names,
)
from moe_router.health import HealthMonitor
from moe_router.settings import Settings

ALICE = Principal(uuid.uuid4(), "alice", uuid.uuid4())


def test_keys_are_random_prefixed_and_hashed():
    a, b = new_key(), new_key()
    assert a != b and a.startswith(KEY_PREFIX) and len(a) > 40
    assert hash_key(a) == hash_key(a) != hash_key(b) and len(hash_key(a)) == 64
    assert key_prefix(a) == a[:11]


@pytest.mark.parametrize("header,token", [
    ("Bearer mr-abc", "mr-abc"), ("bearer   mr-abc ", "mr-abc"), ("Basic xyz", None), ("Bearer", None),
    ("", None), (None, None),
])
def test_bearer_token(header, token):
    assert bearer_token(header) == token


class FakeLookup:
    def __init__(self, known):
        self.known, self.calls = known, 0

    async def __call__(self, digest):
        self.calls += 1
        return self.known.get(digest)


def test_a_valid_key_is_cached_for_its_ttl():
    key = new_key()
    lookup, now = FakeLookup({hash_key(key): ALICE}), [0.0]
    store = KeyStore(60, lookup, clock=lambda: now[0])

    async def go():
        assert await store.authenticate(key) == ALICE
        assert await store.authenticate(key) == ALICE
        assert lookup.calls == 1
        now[0] = 61                                     # expired: looked up again
        assert await store.authenticate(key) == ALICE
        assert lookup.calls == 2
        lookup.known.clear()                            # revoked
        now[0] = 200
        assert await store.authenticate(key) is None
    asyncio.run(go())


def test_unknown_keys_are_not_cached_and_foreign_formats_not_looked_up():
    lookup = FakeLookup({})
    store = KeyStore(60, lookup)

    async def go():
        assert await store.authenticate("mr-unknown") is None
        assert await store.authenticate("mr-unknown") is None
        assert lookup.calls == 2
        assert await store.authenticate("sk-openai-style") is None
        assert lookup.calls == 2
    asyncio.run(go())


def test_trusted_mode_accepts_any_format_and_the_cache_is_bounded(monkeypatch):
    from moe_router import auth
    monkeypatch.setattr(auth, "CACHE_MAX", 3)
    lookup, now = FakeLookup({}), [0.0]
    store = KeyStore(10, lookup, clock=lambda: now[0], prefix="")

    async def go():
        for i in range(3):
            lookup.known[hash_key(f"sk-{i}")] = ALICE
            assert await store.authenticate(f"sk-{i}") == ALICE
        now[0] = 11                                     # all three expired
        lookup.known[hash_key("openshift-key")] = ALICE
        assert await store.authenticate("openshift-key") == ALICE
        assert list(store._cache) == [hash_key("openshift-key")]
        assert await store.authenticate("") is None
    asyncio.run(go())


def test_the_store_of_each_mode():
    assert KeyStore.for_mode("none", 60) is None
    assert KeyStore.for_mode("keys", 60)._prefix == KEY_PREFIX
    trusted = KeyStore.for_mode("trusted", 60)
    assert trusted._prefix == "" and trusted._lookup is register_in_database
    assert trusted_names("ab" * 32) == ("key-" + "ab" * 8, "sha256:" + "ab" * 4)


def test_memory_needs_keys():
    with pytest.raises(ValidationError, match="MOE_ROUTER_AUTH=keys or trusted"):
        Settings(memory=True, auth="none")
    assert Settings(memory=True, auth="keys").uses_database
    assert Settings(memory=True, auth="trusted").uses_database
    assert not Settings().uses_database


@pytest.fixture
def client(registry_file, monkeypatch):  # noqa: F811
    key = new_key()

    async def no_database_error():
        return None
    monkeypatch.setattr(app_module, "database_error", no_database_error)
    settings = Settings(registry=registry_file, reload_seconds=3600, health_seconds=3600, auth="keys")
    app = create_app(settings, classifier=fake_classifier(), monitor=HealthMonitor(transport=fake_servers(SERVED)),
                     keys=KeyStore(60, FakeLookup({hash_key(key): ALICE})))
    with TestClient(app) as c:
        c.key = key
        yield c


def test_v1_needs_a_valid_key(client):
    for path in ("/v1/models",):
        r = client.get(path)
        assert r.status_code == 401 and r.json()["error"]["code"] == "missing_api_key"
        r = client.get(path, headers={"authorization": f"Bearer {new_key()}"})
        assert r.status_code == 401 and r.json()["error"]["code"] == "invalid_api_key"
        assert client.get(path, headers={"authorization": f"Bearer {client.key}"}).status_code == 200
    r = client.post("/v1/route", json={"prompt": "x"})
    assert r.status_code == 401
    r = client.post("/v1/route", json={"prompt": "x"}, headers={"authorization": f"Bearer {client.key}"})
    assert r.status_code == 200


def test_health_and_ready_need_no_key(client):
    assert client.get("/health").status_code == 200
    r = client.get("/ready")
    assert r.status_code == 200 and r.json()["database_error"] is None


def test_a_lookup_that_fails_is_503_not_401(registry_file, monkeypatch):  # noqa: F811
    async def broken(digest):
        raise ConnectionError("database down")
    settings = Settings(registry=registry_file, reload_seconds=3600, health_seconds=3600, auth="keys")
    app = create_app(settings, classifier=fake_classifier(), monitor=HealthMonitor(transport=fake_servers(SERVED)),
                     keys=KeyStore(60, broken))
    with TestClient(app) as c:
        r = c.get("/v1/models", headers={"authorization": f"Bearer {new_key()}"})
    assert r.status_code == 503 and r.json()["error"]["code"] == "auth_unavailable"


def test_validation_errors_are_400_in_openai_format(client):
    r = client.post("/v1/route", json={"prompt": 3}, headers={"authorization": f"Bearer {client.key}"})
    assert r.status_code == 400 and "prompt" in r.json()["error"]["message"]
