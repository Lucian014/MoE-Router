"""
The tables (users, api_keys, sessions, turns, chunks, index_jobs), against a real
Postgres with pgvector. The migrations are applied first, so this also checks that they run.

Skipped unless POSTGRES_TEST_PORT is set. Locally:

    podman run -d --rm --name memory-test-pg -p 55432:5432 -e POSTGRES_USER=test \\
        -e POSTGRES_PASSWORD=test -e POSTGRES_DB=moe_router docker.io/pgvector/pgvector:pg16
    POSTGRES_TEST_PORT=55432 pytest tests/test_database_memory.py

Optional: POSTGRES_TEST_HOST (localhost), POSTGRES_TEST_USER / POSTGRES_TEST_PASSWORD (test / test),
POSTGRES_TEST_DB (moe_router). Every test works with its own user (and conversation) and deletes it
afterwards.
"""
import asyncio
import os
import subprocess
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.engine import URL
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from database import (
    BUSY,
    CLAIMED,
    MISSING,
    ApiKeyRepository,
    ChatSessionRepository,
    ChunkRepository,
    IndexJobRepository,
    TurnAlreadyExistsError,
    TurnRepository,
    UserRepository,
)
from database.models.chunk.schema import EMBEDDING_DIM

pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif("POSTGRES_TEST_PORT" not in os.environ, reason="POSTGRES_TEST_PORT not set"),
]

DATABASE_DIR = Path(__file__).resolve().parents[1] / "src" / "database"


def _env() -> dict[str, str]:
    return {
        "POSTGRES_HOST": os.getenv("POSTGRES_TEST_HOST", "localhost"),
        "POSTGRES_PORT": os.getenv("POSTGRES_TEST_PORT", "5432"),
        "POSTGRES_USER": os.getenv("POSTGRES_TEST_USER", "test"),
        "POSTGRES_PASSWORD": os.getenv("POSTGRES_TEST_PASSWORD", "test"),
        "POSTGRES_DB": os.getenv("POSTGRES_TEST_DB", "moe_router"),
    }


@pytest.fixture(scope="module", autouse=True)
def migrated():
    """alembic upgrade head, in a subprocess so the app's cached settings are not touched."""
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=DATABASE_DIR,
                   env={**os.environ, **_env()}, check=True, capture_output=True)


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, timeout=30))


@asynccontextmanager
async def db():
    """A session on its own engine; commits on success like database.session.get_session()."""
    e = _env()
    engine = create_async_engine(URL.create(
        "postgresql+asyncpg", username=e["POSTGRES_USER"], password=e["POSTGRES_PASSWORD"],
        host=e["POSTGRES_HOST"], port=int(e["POSTGRES_PORT"]), database=e["POSTGRES_DB"]))
    session = async_sessionmaker(engine, expire_on_commit=False)()
    try:
        yield session
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    finally:
        await session.close()
        await engine.dispose()


@pytest.fixture
def user():
    """A fresh user, deleted (with their keys, conversations, turns, chunks) after the test."""
    name = f"test-{uuid.uuid4().hex[:12]}"

    async def create():
        async with db() as s:
            return await UserRepository(s).get_or_create(name)
    u = run(create())
    yield u

    async def cleanup():
        async with db() as s:
            await UserRepository(s).delete(name)
    run(cleanup())


@pytest.fixture
def sid(user):
    """A fresh conversation of `user`."""
    async def create():
        async with db() as s:
            return (await ChatSessionRepository(s).create(user.id)).id
    return run(create())


def onehot(i: int) -> list[float]:
    v = [0.0] * EMBEDDING_DIM
    v[i] = 1.0
    return v


def chunk_row(sid, turn_id, turn, ord_, vec, **over):
    row = dict(turn_id=turn_id, session_id=sid, turn=turn, ord=ord_, source="response", kind="prose",
               content=f"chunk {turn}.{ord_}", content_hash=f"h{turn}{ord_}", tokens=10,
               terms=["chunk", f"t{turn}"], embedding=vec, embedding_model="bge-m3", chunker_version="1")
    row.update(over)
    return row


async def add_turns(sid, n):
    async with db() as s:
        turns = TurnRepository(s)
        return [await turns.create(sid, t, f"q{t}", f"a{t}") for t in range(1, n + 1)]


# ------------------------------------------------------------------ sessions and turns
def test_recent_turns_come_back_oldest_first(sid):
    async def go():
        await add_turns(sid, 3)
        async with db() as s:
            turns = TurnRepository(s)
            recent = await turns.list_recent(sid, limit=2)
            assert [t.turn for t in recent] == [2, 3]
            assert await turns.last_turn_number(sid) == 3
            assert await turns.last_turn_number(uuid.uuid4()) == 0      # unknown session = empty
    run(go())


def test_routing_state_and_title_are_stored(sid, user):
    async def go():
        async with db() as s:
            repo = ChatSessionRepository(s)
            await repo.update_routing_state(sid, "coding", 0.91, 0.84)
            await repo.set_title_if_empty(sid, "first")
            await repo.set_title_if_empty(sid, "second")                 # kept: the first one stays
        async with db() as s:
            row = await ChatSessionRepository(s).get(sid)
            assert (row.user_id, row.domain, row.title) == (user.id, "coding", "first")
            assert row.complexity_score == pytest.approx(0.84)
    run(go())


def test_a_conversation_is_only_its_users(sid, user):
    async def go():
        async with db() as s:
            other = await UserRepository(s).get_or_create(f"other-{uuid.uuid4().hex[:8]}")
            repo = ChatSessionRepository(s)
            assert await repo.get_for_user(sid, user.id) is not None
            assert await repo.get_for_user(sid, other.id) is None
            assert await repo.claim(sid, other.id, "r", 60) == MISSING
            assert not await repo.delete(sid, other.id)
            assert [c.id for c in await repo.list_for_user(user.id, 10)] == [sid]
            assert await repo.list_for_user(other.id, 10) == []
            await UserRepository(s).delete(other.name)
    run(go())


def test_conversations_list_most_recent_first_with_pages(user):
    async def go():
        async with db() as s:
            repo = ChatSessionRepository(s)
            ids = [(await repo.create(user.id, f"c{i}")).id for i in range(3)]   # all at the same now()
        async with db() as s:
            await ChatSessionRepository(s).touch(ids[0])                 # later: now the most recent
        async with db() as s:
            repo = ChatSessionRepository(s)
            page = await repo.list_for_user(user.id, 2)
            assert page[0].id == ids[0] and len(page) == 2
            rest = await repo.list_for_user(user.id, 2, after=page[-1].id)
            assert len(rest) == 1 and {c.id for c in page + rest} == set(ids)   # the tie on time is no problem
    run(go())


# ------------------------------------------------------------------ users and keys
def test_keys_authenticate_until_revoked(user):
    async def go():
        async with db() as s:
            key = await ApiKeyRepository(s).create(user.id, "mr-abcdefgh", "h" * 64, "laptop")
        async with db() as s:
            found = await ApiKeyRepository(s).authenticate("h" * 64)
            assert found[1].name == user.name and found[0].name == "laptop"
            assert await ApiKeyRepository(s).authenticate("x" * 64) is None
        async with db() as s:
            repo = ApiKeyRepository(s)
            (listed, owner), = await repo.list(user.name)
            assert listed.last_used_at is not None and owner == user.name
            assert [k.id for k in await repo.find_active("mr-abcdefgh")] == [key.id]
            assert [k.id for k in await repo.find_active(str(key.id))] == [key.id]
            await repo.revoke(key.id)
        async with db() as s:
            repo = ApiKeyRepository(s)
            assert await repo.authenticate("h" * 64) is None
            assert await repo.list(user.name) == []
            assert len(await repo.list(user.name, include_revoked=True)) == 1
            summary = next(u for u in await UserRepository(s).list() if u.user.name == user.name)
            assert (summary.active_keys, summary.conversations) == (0, 0)
    run(go())


def test_a_trusted_key_registers_its_user_once_and_stays_revoked():
    digest = uuid.uuid4().hex * 2                      # a key's SHA-256: 64 hex digits
    name, prefix = f"key-{digest[:16]}", f"sha256:{digest[:8]}"

    async def register():
        async with db() as s:
            return await ApiKeyRepository(s).authenticate_or_register(digest, name, prefix)

    async def go():
        try:
            results = await asyncio.gather(*(register() for _ in range(5)))     # first requests at once
            assert len({u.id for _, u in results}) == 1 and len({k.id for k, _ in results}) == 1
            key, user = results[0]
            assert (user.name, key.prefix, key.name) == (name, prefix, "auto")
            assert (await register())[1].id == user.id                         # later: the same user
            async with db() as s:
                repo = ApiKeyRepository(s)
                assert [k.id for k in await repo.find_active("the key itself", key_hash=digest)] == [key.id]
                await repo.revoke(key.id)
            assert await register() is None                                    # revoked: not made again
        finally:
            async with db() as s:
                await UserRepository(s).delete(name)
    run(go())


def test_get_or_create_user_is_idempotent(user):
    async def go():
        async with db() as s:
            again = await UserRepository(s).get_or_create(user.name)
            assert again.id == user.id
    run(go())


# ------------------------------------------------------------------ the indexing queue
def test_index_jobs_are_claimed_once_retried_and_given_up(sid):
    async def go():
        t1, t2 = await add_turns(sid, 2)
        async with db() as s:
            await IndexJobRepository(s).enqueue([t1, t2])
        async with db() as s:
            jobs = IndexJobRepository(s)
            first = await jobs.claim(lease_seconds=60, max_attempts=2)
            second = await jobs.claim(lease_seconds=60, max_attempts=2)
            assert {first[0], second[0]} == {t1, t2} and first[1] == second[1] == 1
            assert await jobs.claim(lease_seconds=60, max_attempts=2) is None      # both leased
            await jobs.done(t1)
            await jobs.failed(t2, "boom", retry_seconds=0)
        async with db() as s:
            jobs = IndexJobRepository(s)
            assert await jobs.claim(60, 2) == (t2, 2)                            # retried
            await jobs.failed(t2, "boom again", retry_seconds=0)
            assert await jobs.claim(60, 2) is None                               # out of attempts
            counts = await jobs.counts(2)
            assert counts.failed >= 1
            assert any(j.turn_id == t2 and j.last_error == "boom again" for j in await jobs.list_failed(2, 1000))
            await jobs.enqueue([t2])                                             # --reindex: starts over
            assert await jobs.claim(60, 2) == (t2, 1)
    run(go())


def test_two_indexers_never_take_the_same_job(sid):
    async def claim():
        async with db() as s:
            return await IndexJobRepository(s).claim(60, 3)

    async def go():
        ids = await add_turns(sid, 5)
        async with db() as s:
            await IndexJobRepository(s).enqueue(ids)
        got = await asyncio.gather(*(claim() for _ in range(8)))
        taken = [g[0] for g in got if g is not None]
        assert sorted(taken) == sorted(ids)                                     # each once, none twice
    run(go())


def test_duplicate_turn_number_raises_without_breaking_the_transaction(sid):
    async def go():
        await add_turns(sid, 1)
        async with db() as s:
            turns = TurnRepository(s)
            with pytest.raises(TurnAlreadyExistsError):
                await turns.create(sid, 1, "again", "again")
            assert await turns.last_turn_number(sid) == 1                # session still usable
    run(go())


def test_turn_create_rejects_unknown_columns(sid):
    async def go():
        async with db() as s:
            with pytest.raises(ValueError, match="no_such_column"):
                await TurnRepository(s).create(sid, 1, "q", "a", no_such_column=1)
    run(go())


# ------------------------------------------------------------------ chunks
def test_chunk_insert_is_idempotent(sid):
    async def go():
        (t1,) = await add_turns(sid, 1)
        rows = [chunk_row(sid, t1, 1, 0, onehot(0)), chunk_row(sid, t1, 1, 1, onehot(1))]
        async with db() as s:
            assert await ChunkRepository(s).insert_many(rows) == 2
        async with db() as s:
            assert await ChunkRepository(s).insert_many(rows) == 0      # redelivered message
            assert [c.ord for c in await ChunkRepository(s).list_for_turn(t1)] == [0, 1]
    run(go())


def test_candidates_carry_distance_and_skip_newer_turns(sid):
    async def go():
        t1, t2, _ = await add_turns(sid, 3)
        async with db() as s:
            await ChunkRepository(s).insert_many([
                chunk_row(sid, t1, 1, 0, onehot(0)),
                chunk_row(sid, t1, 1, 1, onehot(1)),
                chunk_row(sid, t2, 2, 0, onehot(2)),
            ])
        async with db() as s:
            chunks = ChunkRepository(s)
            got = {(c.turn, c.ord): c for c in await chunks.list_candidates(sid, 3, onehot(0))}
            assert set(got) == {(1, 0), (1, 1), (2, 0)}
            assert got[(1, 0)].distance == pytest.approx(0.0)           # same direction
            assert got[(1, 1)].distance == pytest.approx(1.0)           # orthogonal
            assert got[(1, 0)].terms == ["chunk", "t1"]

            older = await chunks.list_candidates(sid, 2, onehot(0))     # turn 2 is excluded
            assert {c.turn for c in older} == {1}

            no_dense = await chunks.list_candidates(sid, 3, None)       # BM25 only
            assert all(c.distance is None for c in no_dense)

            other_model = await chunks.list_candidates(sid, 3, onehot(0), embedding_model="other-model")
            assert other_model == []

            await TurnRepository(s).set_header(t2, "only a log", from_answer=True)
            fragment = (await chunks.get_fragments([got[(2, 0)].id]))[got[(2, 0)].id]
            assert (fragment.turn, fragment.ord, fragment.content) == (2, 0, "chunk 2.0")
            assert (fragment.header, fragment.header_from_answer) == ("only a log", True)
            assert await chunks.get_fragments([]) == {}
    run(go())


def test_contextual_candidates_only_include_contextualized_chunks(sid):
    async def go():
        (t1,) = await add_turns(sid, 1)
        async with db() as s:
            await ChunkRepository(s).insert_many([chunk_row(sid, t1, 1, 0, onehot(0)),
                                                  chunk_row(sid, t1, 1, 1, onehot(1))])
        async with db() as s:
            chunks = ChunkRepository(s)
            first = (await chunks.list_for_turn(t1))[0]
            await chunks.set_context(first.id, "context", ["ctx"], onehot(5), "qwen2.5:3b")
        async with db() as s:
            got = await ChunkRepository(s).list_candidates(sid, 2, onehot(5), contextual=True)
            assert [(c.ord, c.terms) for c in got] == [(0, ["ctx"])]
            assert got[0].distance == pytest.approx(0.0)
    run(go())


def test_check_constraints_reject_bad_chunks(sid):
    async def go():
        (t1,) = await add_turns(sid, 1)
        for bad in ({"kind": "image"}, {"source": "system"}, {"tokens": 0}):
            with pytest.raises(IntegrityError):
                async with db() as s:
                    await ChunkRepository(s).insert_many([chunk_row(sid, t1, 1, 0, onehot(0), **bad)])
    run(go())


def test_turns_to_index(sid):
    async def go():
        t1, t2, t3 = await add_turns(sid, 3)
        async with db() as s:
            await ChunkRepository(s).insert_many([
                chunk_row(sid, t2, 2, 0, onehot(0)),                                  # up to date
                chunk_row(sid, t3, 3, 0, onehot(0), chunker_version="0"),             # old chunker
            ])
        async with db() as s:
            pending = {t.id for t in await TurnRepository(s).list_to_index("1", "bge-m3", limit=10_000)}
            assert {t1, t3} <= pending and t2 not in pending
    run(go())


def test_deleting_a_session_cascades(sid):
    async def go():
        (t1,) = await add_turns(sid, 1)
        async with db() as s:
            await ChunkRepository(s).insert_many([chunk_row(sid, t1, 1, 0, onehot(0))])
            await ChatSessionRepository(s).delete(sid)
        async with db() as s:
            left = await s.execute(text("SELECT (SELECT count(*) FROM turns WHERE session_id = :s)"
                                        " + (SELECT count(*) FROM chunks WHERE session_id = :s)"),
                                   {"s": sid})
            assert left.scalar_one() == 0
    run(go())


# ------------------------------------------------------------------ the indexer (W2)
class FakeEmbedder:
    def __init__(self, model="fake-embed"):
        self.model, self.calls = model, []

    async def embed(self, texts):
        self.calls.append(texts)
        return [onehot(i % EMBEDDING_DIM) for i in range(len(texts))]


@pytest.fixture
def app_db(monkeypatch):
    """Point the application's own get_session() at the test database."""
    from database import session as db_session
    from shared import config

    def fresh():
        config.get_postgres_settings.cache_clear()
        db_session.get_engine.cache_clear()
        db_session._session_factory.cache_clear()

    for key, value in _env().items():
        monkeypatch.setenv(key, value)
    fresh()
    yield db_session
    fresh()


ANSWER = ("Folosește passlib cu bcrypt.\n\n```python\nfrom passlib.context import CryptContext\n\n"
          "pwd_context = CryptContext(schemes=['bcrypt'])\n\ndef verify_password(plain, hashed):\n"
          "    return pwd_context.verify(plain, hashed)\n```\n")


def test_indexer_writes_chunks_once_and_reindexes_on_new_rules(sid, app_db):
    from memory.indexer import index_turn

    async def go():
        try:
            async with app_db.get_session() as s:
                turn_id = await TurnRepository(s).create(sid, 1, "cum verific parola la login?", ANSWER)

            first = await index_turn(turn_id, FakeEmbedder())
            again = await index_turn(turn_id, FakeEmbedder())                    # redelivered message
            other_model = await index_turn(turn_id, FakeEmbedder("other-embed"))
            missing = await index_turn(10**12, FakeEmbedder())
        finally:
            await app_db.dispose_engine()

        assert first.status == "indexed" and first.chunks >= 1
        assert (again.status, again.chunks) == ("skipped", first.chunks)
        assert other_model.status == "reindexed"
        assert missing.status == "missing"

        async with db() as s:
            turn = await TurnRepository(s).get(turn_id)
            chunks = await ChunkRepository(s).list_for_turn(turn_id)
        assert turn.header == "cum verific parola la login?"
        assert "".join(c.content for c in chunks if c.source == "response") == ANSWER
        assert {c.embedding_model for c in chunks} == {"other-embed"}
        assert any("verify_password" in c.terms for c in chunks)

    run(go())


def test_indexer_recomputes_only_the_terms_when_only_the_analyzer_changed(sid, app_db):
    from memory.indexer import index_turn
    from shared.memory.chunking import CHUNKER_VERSION, index_version

    embedder = FakeEmbedder()

    async def go():
        try:
            async with app_db.get_session() as s:
                turn_id = await TurnRepository(s).create(sid, 1, "cum verific parola la login?", ANSWER)
            await index_turn(turn_id, embedder)
            async with db() as s:            # rows written before the analyzer was versioned, stale terms
                await s.execute(text("UPDATE chunks SET chunker_version = :v, terms = '{stale}' "
                                     "WHERE turn_id = :t"), {"v": CHUNKER_VERSION, "t": turn_id})
                before = {c.id: list(c.embedding) for c in await ChunkRepository(s).list_for_turn(turn_id)}
            calls = len(embedder.calls)
            result = await index_turn(turn_id, embedder)
        finally:
            await app_db.dispose_engine()

        assert result.status == "reanalyzed" and result.chunks == len(before)
        assert len(embedder.calls) == calls                                  # no embedding call
        async with db() as s:
            chunks = await ChunkRepository(s).list_for_turn(turn_id)
        assert {c.id: list(c.embedding) for c in chunks} == before          # same rows, same vectors
        assert {c.chunker_version for c in chunks} == {index_version()}
        assert all(c.terms != ["stale"] for c in chunks) and any("verify_password" in c.terms for c in chunks)

    run(go())


# ------------------------------------------------------------------ one request at a time per conversation
def test_a_conversation_is_claimed_by_one_request_at_a_time(sid, user):
    async def claim(request_id, seconds=60):
        async with db() as s:
            return await ChatSessionRepository(s).claim(sid, user.id, request_id, seconds) == CLAIMED

    async def release(request_id):
        async with db() as s:
            await ChatSessionRepository(s).release(sid, request_id)

    async def scenario():
        assert await claim("r1")
        assert not await claim("r2")                    # r1 still answering
        await release("r2")                             # not the holder: no effect
        assert not await claim("r2")
        await release("r1")
        assert await claim("r2")
        async with db() as s:
            row = await ChatSessionRepository(s).get(sid)
            assert (row.busy_request, row.domain) == ("r2", None)
    run(scenario())


def test_an_expired_claim_can_be_taken_over(sid, user):
    async def scenario():
        async with db() as s:
            assert await ChatSessionRepository(s).claim(sid, user.id, "crashed", 0.05) == CLAIMED
            assert await ChatSessionRepository(s).claim(sid, user.id, "too-soon", 60) == BUSY
        await asyncio.sleep(0.2)
        async with db() as s:
            assert await ChatSessionRepository(s).claim(sid, user.id, "next", 60) == CLAIMED
            assert await ChatSessionRepository(s).claim(uuid.uuid4(), user.id, "x", 60) == MISSING
    run(scenario())


def test_two_simultaneous_claims_one_wins(sid, user):
    async def claim(request_id):
        async with db() as s:
            return await ChatSessionRepository(s).claim(sid, user.id, request_id, 60) == CLAIMED

    async def scenario():
        return await asyncio.gather(*(claim(f"r{i}") for i in range(5)))
    assert sorted(run(scenario())) == [False, False, False, False, True]
