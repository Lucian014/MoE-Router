"""
Session memory tables (sessions, turns, chunks) and the context limits on `models`, against a real
Postgres with pgvector. The migrations are applied first, so this also checks that they run.

Skipped unless POSTGRES_TEST_PORT is set. Locally:

    podman run -d --rm --name memory-test-pg -p 55432:5432 -e POSTGRES_USER=test \\
        -e POSTGRES_PASSWORD=test -e POSTGRES_DB=model_registry docker.io/pgvector/pgvector:pg16
    POSTGRES_TEST_PORT=55432 pytest tests/test_database_memory.py

Optional: POSTGRES_TEST_HOST (localhost), POSTGRES_TEST_USER / POSTGRES_TEST_PASSWORD (test / test),
POSTGRES_TEST_DB (model_registry). Every test works in its own session id and deletes it afterwards.
"""
import asyncio
import json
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
    ChatSessionRepository,
    ChunkRepository,
    ModelRepository,
    TurnAlreadyExistsError,
    TurnRepository,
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
        "POSTGRES_DB": os.getenv("POSTGRES_TEST_DB", "model_registry"),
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
def sid():
    """A fresh session id, deleted (with its turns and chunks) after the test."""
    session_id = uuid.uuid4()
    yield session_id

    async def cleanup():
        async with db() as s:
            await ChatSessionRepository(s).delete(session_id)
    run(cleanup())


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
        await ChatSessionRepository(s).ensure(sid)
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


def test_ensure_is_idempotent_and_routing_state_is_stored(sid):
    async def go():
        async with db() as s:
            repo = ChatSessionRepository(s)
            await repo.ensure(sid, user_id="u1")
            await repo.ensure(sid, user_id="ignored")                   # second call: no error, no change
            await repo.update_routing_state(sid, "coding", 0.91, 0.84)
        async with db() as s:
            row = await ChatSessionRepository(s).get(sid)
            assert (row.user_id, row.domain) == ("u1", "coding")
            assert row.complexity_score == pytest.approx(0.84)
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
            await ChatSessionRepository(s).ensure(sid)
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


# ------------------------------------------------------------------ models: context limits
def test_model_context_limits():
    model_id = f"test-{uuid.uuid4().hex[:8]}"

    async def go():
        try:
            async with db() as s:
                repo = ModelRepository(s)
                entry = await repo.create(model_id, "ollama", enabled=False)
                assert (entry.context_window, entry.max_output_tokens) == (4096, 512)
                with pytest.raises(ValueError):
                    await repo.update(model_id, max_output_tokens=4096)          # no room for the prompt
                updated = await repo.update(model_id, context_window=8192, max_output_tokens=1024)
                assert updated.to_dict()["context_window"] == 8192
            with pytest.raises(IntegrityError):                                 # the DB enforces it too
                async with db() as s:
                    await s.execute(text("UPDATE models SET max_output_tokens = 0 WHERE model_id = :m"),
                                    {"m": model_id})
        finally:
            async with db() as s:
                await s.execute(text("DELETE FROM models WHERE model_id = :m"), {"m": model_id})
    run(go())


# ------------------------------------------------------------------ the worker's turn store (W1)
def test_worker_stores_numbered_turns_and_the_routing_state(sid, monkeypatch):
    from database import session as db_session
    from engine import ChatResult
    from shared import config
    from worker import worker

    def fresh_settings():
        config.get_postgres_settings.cache_clear()
        db_session.get_engine.cache_clear()
        db_session._session_factory.cache_clear()

    for key, value in _env().items():
        monkeypatch.setenv(key, value)
    fresh_settings()
    payload = {"prompt": "q1", "session_id": str(sid), "task_type": "coding",
               "task_type_confidence": 0.91, "complexity_score": 0.2}

    async def go():
        try:
            turn1, id1 = await worker.store_turn(payload, "q1", ChatResult("a1", 10, 2), "gemma3:1b")
            turn2, id2 = await worker.store_turn({**payload, "prompt": "q2"}, "q2", ChatResult("a2"), "gemma3:1b")
            assert (turn1, turn2) == (1, 2) and id2 > id1
        finally:
            await db_session.dispose_engine()
        async with db() as s:
            t1, t2 = await TurnRepository(s).list_recent(sid, 10)
            assert (t1.user_content, t1.assistant_content, t1.model_id) == ("q1", "a1", "gemma3:1b")
            assert (t1.prompt_tokens, t1.completion_tokens) == (10, 2)
            assert (t1.predicted_domain, t1.effective_domain, t1.inherited) == ("coding", "coding", False)
            assert t2.turn == 2
            state = await ChatSessionRepository(s).get(sid)
            assert (state.domain, state.complexity_score) == ("coding", pytest.approx(0.2))

    try:
        run(go())
    finally:
        fresh_settings()


# ------------------------------------------------------------------ the memory service's indexer (W2)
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
                await ChatSessionRepository(s).ensure(sid)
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
                await ChatSessionRepository(s).ensure(sid)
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


# ------------------------------------------------------------------ the router's retrieval (R2 + R3)
class TopicEmbedder(FakeEmbedder):
    """Texts about tokens point one way, everything else another."""

    async def embed(self, texts):
        return [onehot(1) if "token" in t.lower() else onehot(2) for t in texts]


def test_router_retrieves_the_relevant_older_turn(sid, app_db, monkeypatch):
    from memory.indexer import index_turn
    from router import router
    from shared.memory.presets import PRESETS

    embedder = TopicEmbedder("topic-embed")
    monkeypatch.setattr(router, "_embedder", embedder)
    turns = [
        ("cum sortez o listă în Python?", "Folosește `sorted(lista)`; pentru ordine inversă, `reverse=True`."),
        ("cum creez un token JWT?", "Cu PyJWT: `jwt.encode({'sub': user_id}, SECRET, algorithm='HS256')`."),
        ("și cum citesc un CSV?", "Cu `csv.DictReader(f)` sau `pandas.read_csv(path)`."),
    ]

    async def go():
        try:
            async with app_db.get_session() as s:
                await ChatSessionRepository(s).ensure(sid)
                ids = [await TurnRepository(s).create(sid, n, q, a) for n, (q, a) in enumerate(turns, 1)]
            for turn_id in ids:
                await index_turn(turn_id, embedder)
            v1 = await router.retrieve(sid, 4, "cum era codul pentru token?", PRESETS["V1"])
            v2 = await router.retrieve(sid, 4, "csv DictReader", PRESETS["V2"])
            older = await router.retrieve(sid, 2, "cum era codul pentru token?", PRESETS["V1"])
        finally:
            await app_db.dispose_engine()

        assert v1.candidates == 3
        top = v1.fragments[0]
        assert (top.turn, top.header, top.header_from_answer) == (2, "cum creez un token JWT?", False)
        assert "jwt.encode" in top.content
        assert set(v1.timings) == {"embed_ms", "search_ms", "rank_ms", "fetch_ms"}
        assert v2.fragments[0].turn == 3                     # BM25 on the exact names
        assert [f.turn for f in older.fragments] == [1]      # only turns before `before_turn`

    run(go())


# ------------------------------------------------------------------ scripts/rag_eval/cluster_eval.py
def test_cluster_eval_seeds_and_clones_sessions(app_db):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "rag_eval"))
    import cluster_eval
    from dataset import load_dataset

    session = next(s for s in load_dataset() if s.id.startswith("s03"))
    question = session.questions[0]

    async def go():
        created = []
        try:
            template = await cluster_eval.seed(session, FakeEmbedder())
            created.append(template)
            copy = await cluster_eval.clone(template)
            created.append(copy)
            async with app_db.get_session() as s:
                originals = await TurnRepository(s).list_recent(template, 100)
                copies = await TurnRepository(s).list_recent(copy, 100)
                original_chunks = [c for t in originals for c in await ChunkRepository(s).list_for_turn(t.id)]
                copied_chunks = [c for t in copies for c in await ChunkRepository(s).list_for_turn(t.id)]
                state = await ChatSessionRepository(s).get(copy)
            gold = await cluster_eval.gold_chunk_ids(copy, session, question)
        finally:
            await cluster_eval.delete_sessions(created)
            await app_db.dispose_engine()

        assert [t.turn for t in copies] == list(range(1, len(session.turns) + 1))
        assert [(t.user_content, t.header) for t in copies] == [(t.user_content, t.header) for t in originals]
        assert len(copied_chunks) == len(original_chunks) > 0
        assert {c.turn_id for c in copied_chunks} == {t.id for t in copies}       # re-pointed to the copies
        assert state.domain == "math"
        gold_turns = {g.turn for g in question.gold}
        assert gold and all(c.turn in gold_turns for c in copied_chunks if c.id in gold)

    run(go())


def test_cluster_eval_ask_reads_presence_from_the_reply(app_db):
    import httpx

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "rag_eval"))
    import cluster_eval
    from dataset import load_dataset

    session = next(s for s in load_dataset() if s.id.startswith("s03"))
    recent = 2                                               # the gateway reports 2 whole turns
    question = next(q for q in session.questions                # every gold turn older than those
                    if all(g.turn <= len(session.turns) - recent for g in q.gold))
    sent = []

    async def go():
        created = []
        try:
            template = await cluster_eval.seed(session, FakeEmbedder())
            created.append(template)

            async def gateway(request):
                body = json.loads(request.content)
                sent.append(body)
                gold = await cluster_eval.gold_chunk_ids(uuid.UUID(body["session_id"]), session, question)
                return httpx.Response(200, json={"response": "16.7%", "model": "m", "latency_ms": 900.0, "routing": {
                    "rag_variant": body["variant"], "recent_turns": recent, "retrieved_chunk_ids": sorted(gold),
                    "context_tokens": 2000, "classify_ms": 30.0, "retrieval": {"embed_ms": 80.0}}})

            async with httpx.AsyncClient(transport=httpx.MockTransport(gateway)) as http:
                row = await cluster_eval.ask(http, "http://gw", session, question, template, "V2")
            created.append(uuid.UUID(row["session_id"]))
        finally:
            await cluster_eval.delete_sessions(created)
            await app_db.dispose_engine()
        return row

    row = run(go())
    assert sent[0]["variant"] == "V2" and sent[0]["session_id"] == row["session_id"]
    assert (row["present"], row["via"]) == (True, "fragment") and row["fragments"] >= 1
    assert "| V2 | 1 | V2 |" in cluster_eval.report([row], ["V2"])


# ------------------------------------------------------------------ one request at a time per conversation
def test_a_conversation_is_claimed_by_one_request_at_a_time(sid):
    async def claim(request_id, seconds=60):
        async with db() as s:
            return await ChatSessionRepository(s).claim(sid, request_id, seconds)

    async def release(request_id):
        async with db() as s:
            await ChatSessionRepository(s).release(sid, request_id)

    async def scenario():
        assert await claim("r1")                        # a new conversation: its row is created
        assert not await claim("r2")                    # r1 still answering
        await release("r2")                             # not the holder: no effect
        assert not await claim("r2")
        await release("r1")
        assert await claim("r2")
        async with db() as s:
            row = await ChatSessionRepository(s).get(sid)
            assert (row.busy_request, row.domain) == ("r2", None)
    run(scenario())


def test_an_expired_claim_can_be_taken_over(sid):
    async def scenario():
        async with db() as s:
            assert await ChatSessionRepository(s).claim(sid, "crashed", 0.05)
        await asyncio.sleep(0.2)
        async with db() as s:
            assert await ChatSessionRepository(s).claim(sid, "next", 60)
    run(scenario())


def test_two_simultaneous_claims_one_wins(sid):
    async def claim(request_id):
        async with db() as s:
            return await ChatSessionRepository(s).claim(sid, request_id, 60)

    async def scenario():
        return await asyncio.gather(*(claim(f"r{i}") for i in range(5)))
    assert sorted(run(scenario())) == [False, False, False, False, True]
