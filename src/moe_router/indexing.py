"""
moe_router/indexing.py -- the indexer: stored turns -> chunks, from the `index_jobs` queue in Postgres.

    conversation answered -> turn + index job, one transaction -> Indexer.run_once():
        claim (FOR UPDATE SKIP LOCKED) -> memory.indexer.index_turn -> job deleted
                                                          (fails)  -> retried after 10 s, 20 s, 40 s, ...

Runs inside `moe-router serve` (MOE_ROUTER_INDEXER=true: the conversations wake it as soon as a
turn is stored) or as its own process, `moe-router index`, any number of replicas. A job taken by
an indexer that died comes back after MOE_ROUTER_INDEX_LEASE_SECONDS. A turn that fails
MEMORY_MAX_ATTEMPTS times stays in the queue with its error until `moe-router index --reindex`.

The conversations work without it, only with less memory: a turn not indexed yet is still in the
recent turns, it just can't be found by retrieval.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

from database import IndexJobRepository, TurnRepository, get_session
from memory.indexer import IndexResult, index_turn
from shared.config import get_memory_settings
from shared.memory.chunking import index_version
from shared.memory.embedding import EmbeddingClient, OpenAIEmbeddingClient

log = logging.getLogger("moe_router.indexer")

RETRY_BASE_SECONDS = 10.0
RETRY_MAX_SECONDS = 600.0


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
        """A turn was just queued: look now instead of at the next poll."""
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
            except Exception as e:          # the database is down, ...: try again at the next poll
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
    """Queues every turn without chunks or with chunks from older rules or another embedding
    model -- including the turns that ran out of attempts. Returns how many."""
    async with get_session() as session:
        turns = await TurnRepository(session).list_to_index(index_version(), embedding_model, limit=None)
        await IndexJobRepository(session).enqueue([t.id for t in turns])
    return len(turns)


async def reindex_all(embedder: EmbeddingClient) -> tuple[int, int]:
    """Rebuilds every turn's chunks here and now (rules changed in a way the versions don't show).
    Returns (turns done, turns failed)."""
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
