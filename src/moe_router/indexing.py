"""The indexer: turns queued in Postgres `index_jobs` -> chunks (header, embeddings, BM25 terms). Runs inside
`serve` or as `moe-router index` (any number of replicas); conversations work without it, from recent turns only."""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from database import ChunkRepository, IndexJobRepository, TurnRepository, get_session
from shared.config import get_memory_settings
from shared.memory.analyzer import analyze
from shared.memory.chunking import chunk_turn, embedding_input, index_version, same_chunks, terms_input
from shared.memory.embedding import EmbeddingClient, OpenAIEmbeddingClient
from shared.memory.header import extract_question

log = logging.getLogger("moe_router.indexer")

RETRY_BASE_SECONDS = 10.0
RETRY_MAX_SECONDS = 600.0


@dataclass(frozen=True)
class IndexResult:
    turn_id: int
    status: str          # indexed | reindexed | reanalyzed (terms only) | skipped (up to date) | missing
    chunks: int = 0


def _prepare(turn) -> tuple[str, bool, list, list[list[str]]]:
    """CPU-bound (Markdown parsing, tokenizer): run in a thread so an in-process indexer doesn't block the router."""
    header, from_answer = extract_question(turn.user_content, turn.assistant_content)
    drafts = chunk_turn(turn.user_content, turn.assistant_content)
    terms = [analyze(terms_input(header, d.content)) for d in drafts]
    return header, from_answer, drafts, terms


async def index_turn(turn_id: int, embedder: EmbeddingClient, force: bool = False) -> IndexResult:
    """Idempotent: up to date -> skipped; only the BM25 analyzer changed -> terms recomputed, no embedding call.
    Embeddings are computed outside the transaction; header + chunks are written in one, so a turn is all or nothing."""
    async with get_session() as session:
        turn = await TurnRepository(session).get(turn_id)
        existing = await ChunkRepository(session).list_for_turn(turn_id) if turn else []
    if turn is None:
        return IndexResult(turn_id, "missing")
    version = index_version()
    same_model = existing and all(c.embedding_model == embedder.model for c in existing)
    if not force and same_model and all(c.chunker_version == version for c in existing):
        return IndexResult(turn_id, "skipped", len(existing))

    if not force and same_model and all(same_chunks(c.chunker_version) for c in existing):
        header, _ = await asyncio.to_thread(extract_question, turn.user_content, turn.assistant_content)
        terms = await asyncio.to_thread(lambda: [analyze(terms_input(header, c.content)) for c in existing])
        async with get_session() as session:
            chunks = ChunkRepository(session)
            for c, t in zip(existing, terms):
                await chunks.set_terms(c.id, t, version)
        return IndexResult(turn_id, "reanalyzed", len(existing))

    header, from_answer, drafts, terms = await asyncio.to_thread(_prepare, turn)
    vectors = await embedder.embed([embedding_input(header, d.content) for d in drafts])
    rows = [
        dict(turn_id=turn.id, session_id=turn.session_id, turn=turn.turn, ord=d.ord, source=d.source,
             kind=d.kind, lang=d.lang, content=d.content, content_hash=d.content_hash, tokens=d.tokens,
             terms=t, embedding=vector, embedding_model=embedder.model, chunker_version=version)
        for d, t, vector in zip(drafts, terms, vectors)
    ]

    async with get_session() as session:
        chunks = ChunkRepository(session)
        if existing:
            await chunks.delete_for_turn(turn.id)
        await TurnRepository(session).set_header(turn.id, header, from_answer)
        await chunks.insert_many(rows)
    return IndexResult(turn_id, "reindexed" if existing else "indexed", len(rows))


def make_embedder() -> OpenAIEmbeddingClient:
    cfg = get_memory_settings()
    key = cfg.embedding_api_key.get_secret_value() if cfg.embedding_api_key else None
    return OpenAIEmbeddingClient(cfg.embedding_url, cfg.embedding_model, api_key=key)


def retry_delay(attempt: int) -> float:
    return min(RETRY_BASE_SECONDS * 2 ** (attempt - 1), RETRY_MAX_SECONDS)


class Indexer:
    def __init__(self, embedder: EmbeddingClient, max_attempts: int, poll_seconds: float, lease_seconds: float,
                 index: Callable[[int, EmbeddingClient], Awaitable[IndexResult]] = index_turn):
        self.embedder, self.max_attempts = embedder, max_attempts
        self.poll_seconds, self.lease_seconds = poll_seconds, lease_seconds
        self._index = index
        self._wake = asyncio.Event()
        self._stopping = False

    def notify(self) -> None:
        """A turn was queued: look now instead of at the next poll."""
        self._wake.set()

    def stop(self) -> None:
        """Finish the turn in progress, then return from run()."""
        self._stopping = True
        self._wake.set()

    async def run_once(self) -> bool:
        """Index one queued turn; False when none was due."""
        async with get_session() as session:
            job = await IndexJobRepository(session).claim(self.lease_seconds, self.max_attempts)
        if job is None:
            return False
        turn_id, attempt = job
        try:
            result = await self._index(turn_id, self.embedder)
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            async with get_session() as session:
                await IndexJobRepository(session).failed(turn_id, error, retry_delay(attempt))
            if attempt >= self.max_attempts:
                log.error("turn %d: attempt %d/%d failed, giving up (`moe-router index --reindex` retries it): %s",
                          turn_id, attempt, self.max_attempts, error)
            else:
                log.warning("turn %d: attempt %d/%d failed, retrying in %.0f s: %s",
                            turn_id, attempt, self.max_attempts, retry_delay(attempt), error)
            return True
        async with get_session() as session:
            await IndexJobRepository(session).done(turn_id)
        log.info("turn %d: %s%s", turn_id, result.status, f", {result.chunks} chunk(s)" if result.chunks else "")
        return True

    async def run(self) -> None:
        log.info("indexer started (embeddings: %s, index v%s)", self.embedder.model, index_version())
        while not self._stopping:
            try:
                if await self.run_once():
                    continue
            except Exception as e:          # e.g. the database is down: retry at the next poll
                log.warning("indexer: %s: %s", type(e).__name__, e)
            self._wake.clear()
            if self._stopping:
                break
            try:
                await asyncio.wait_for(self._wake.wait(), self.poll_seconds)
            except asyncio.TimeoutError:
                pass
        log.info("indexer stopped")


async def enqueue_stale(embedding_model: str) -> int:
    """Queues every turn not indexed with the current rules and embedding model, including those out of attempts.
    Returns how many."""
    async with get_session() as session:
        turns = await TurnRepository(session).list_to_index(index_version(), embedding_model)
        await IndexJobRepository(session).enqueue([t.id for t in turns])
    return len(turns)


async def reindex_all(embedder: EmbeddingClient) -> tuple[int, int]:
    """Rebuilds every turn's chunks in-process (for rule changes the versions don't show). -> (done, failed)."""
    async with get_session() as session:
        ids = await TurnRepository(session).list_ids()
    done = failed = 0
    for turn_id in ids:
        try:
            result = await index_turn(turn_id, embedder, force=True)
            done += 1
            log.info("turn %d: %s, %d chunk(s)", turn_id, result.status, result.chunks)
        except Exception as e:
            failed += 1
            log.error("turn %d: %s: %s", turn_id, type(e).__name__, e)
    return done, failed
