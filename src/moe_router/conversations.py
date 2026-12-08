"""
moe_router/conversations.py -- /v1/conversations: conversations the router remembers (MOE_ROUTER_MEMORY).

    POST   /v1/conversations                 {"title"?}                  -> the new conversation
    GET    /v1/conversations                 ?limit=20&after=<id>        -> the user's, most recently active first
    GET    /v1/conversations/{id}            ?limit=50                   -> the conversation + its last turns
    DELETE /v1/conversations/{id}                                        -> with its turns and memory
    POST   /v1/conversations/{id}/messages   {"content", "model"?, "stream"?, + any chat-completions
                                              parameter: temperature, max_tokens, ...}
                                             -> the model's answer, exactly as /v1/chat/completions

The client sends only the new message; the history comes from the router (docs/rag-planv2.md):

    claim the conversation (one request at a time: else 409)
    -> its routing state + last RAG_RECENT_TURNS_MAX turns
    -> routing (model "auto": a short or ambiguous follow-up keeps the conversation's category,
       router/session_routing.py) and, at the same time, retrieval over its indexed turns
    -> the context, in the chosen model's budget: recent turns whole + retrieved excerpts
    -> the model (fallback to default_model as in /v1/chat/completions; the context is rebuilt
       for that model's budget)
    -> the turn stored, with an index job, BEFORE the answer ends (a stream's final
       `data: [DONE]` is held back until then), so the next message always sees it

A conversation belongs to the user of the API key that created it; another user's id is answered
as if it didn't exist. Without the embedding model (or before a turn is indexed) the conversation
still works, from the recent turns only.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from fastapi import Depends, FastAPI, Query, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel
from starlette.background import BackgroundTask

from database import (
    BUSY,
    MISSING,
    ChatSessionRepository,
    ChunkRepository,
    IndexJobRepository,
    TurnRepository,
    get_session,
)
from moe_router.auth import Principal
from moe_router.errors import ApiError
from moe_router.proxy import Forwarded, Unavailable
from moe_router.registry import AUTO, Model, Registry
from router.session_routing import RoutingDecision, RoutingRules, SessionState, decide
from shared.config import get_classifier_settings, get_retrieval_settings, get_router_settings
from shared.memory.analyzer import analyze
from shared.memory.assembly import AssembledContext, Budget, Fragment, PromptTooLongError, TurnText, build_messages
from shared.memory.embedding import EmbeddingClient
from shared.memory.header import build_dense_query
from shared.memory.presets import get_preset
from shared.memory.retrieval import RankParams, rank
from shared.prompts import SYSTEM_PROMPT

log = logging.getLogger("moe_router.conversations")

# body fields of a message that are the router's, not the model's
CONTROL_FIELDS = {"content", "model", "messages"}      # `stream` goes on: the server must stream too
TITLE_MAX_CHARS = 80


# ------------------------------------------------------------------ small helpers
_background: set[asyncio.Task] = set()


def spawn(coro: Awaitable) -> asyncio.Task:
    """Run `coro` on its own, outside the request: cleanup that must happen even when the
    request is cancelled (the client left)."""
    task = asyncio.get_running_loop().create_task(coro)
    _background.add(task)
    task.add_done_callback(_background.discard)
    return task


def title_of(prompt: str) -> str:
    line = next((ln.strip() for ln in prompt.splitlines() if ln.strip()), "")
    return line if len(line) <= TITLE_MAX_CHARS else line[:TITLE_MAX_CHARS - 1].rstrip() + "…"


def routing_rules() -> RoutingRules:
    cfg = get_router_settings()
    return RoutingRules(short_prompt_max_words=cfg.short_prompt_max_words, min_confidence=cfg.domain_min_confidence,
                        min_margin=cfg.domain_min_margin,
                        complexity_threshold=get_classifier_settings().complexity_threshold)


def answer_of(body: bytes) -> tuple[str | None, dict]:
    """The text of a chat.completion's first choice, and its usage."""
    try:
        data = json.loads(body)
        content = data["choices"][0]["message"].get("content")
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return None, {}
    return (content if isinstance(content, str) else None), (data.get("usage") or {})


class StreamCapture:
    """Reads an OpenAI SSE stream as it passes to the client: the text of the first choice, its
    finish_reason, the usage. The final `data: [DONE]` is held back (feed() doesn't return it),
    so the turn can be stored before the client sees the end."""

    _EVENT_END = re.compile(rb"\r?\n\r?\n")

    def __init__(self):
        self._buffer = b""
        self._parts: list[str] = []
        self.finish_reason: str | None = None
        self.done = False
        self.usage: dict = {}

    @property
    def text(self) -> str:
        return "".join(self._parts)

    @property
    def complete(self) -> bool:
        return self.done or self.finish_reason is not None

    def feed(self, chunk: bytes) -> bytes:
        """The bytes to pass on now: every complete event, except [DONE]."""
        self._buffer += chunk
        out = []
        while (end := self._EVENT_END.search(self._buffer)) is not None:
            event, self._buffer = self._buffer[:end.start()], self._buffer[end.end():]
            if self._read(event):
                out.append(event + b"\n\n")
        return b"".join(out)

    def tail(self) -> bytes:
        """What is left after the stream ended (an event without its blank line)."""
        rest, self._buffer = self._buffer, b""
        return rest if rest.strip() and self._read(rest) else b""

    def _read(self, event: bytes) -> bool:
        data = b"\n".join(line[5:].lstrip() for line in event.splitlines() if line.startswith(b"data:"))
        if not data:
            return True
        if data.strip() == b"[DONE]":
            self.done = True
            return False
        try:
            obj = json.loads(data)
        except ValueError:
            return True
        if not isinstance(obj, dict):
            return True
        for choice in obj.get("choices") or []:
            if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta") or {}
            if isinstance(delta.get("content"), str):
                self._parts.append(delta["content"])
            if choice.get("finish_reason"):
                self.finish_reason = choice["finish_reason"]
        if obj.get("usage"):
            self.usage = obj["usage"]
        return True


# ------------------------------------------------------------------ the conversation of one request
@dataclass
class Retrieved:
    fragments: list[Fragment]
    candidates: int
    timings: dict[str, float] = field(default_factory=dict)


@dataclass
class Exchange:
    """One message being answered."""

    principal: Principal
    session_id: uuid.UUID
    request_id: str
    prompt: str
    state: SessionState | None = None
    turns: list[TurnText] = field(default_factory=list)
    decision: RoutingDecision | None = None     # None: a model asked by name
    rag_variant: str = "V0"
    fragments: list[Fragment] = field(default_factory=list)

    @property
    def turn(self) -> int:
        return (self.turns[-1].turn if self.turns else 0) + 1


def _ms(since: float) -> float:
    return round((time.perf_counter() - since) * 1000, 1)


def _r(x: float | None, digits: int = 4) -> float | None:
    return None if x is None else round(x, digits)


def conversation_json(row) -> dict:
    return {"id": str(row.id), "object": "conversation", "title": row.title,
            "created_at": row.created_at.isoformat(), "last_activity_at": row.last_activity_at.isoformat()}


class Conversations:
    """`router`: the app's State (registry, model checks, upstreams, classifiers)."""

    def __init__(self, router, embedder: EmbeddingClient, notify_indexer: Callable[[], None] | None = None):
        self.router = router
        self.embedder = embedder
        self.notify_indexer = notify_indexer or (lambda: None)
        self.retrieval = get_retrieval_settings()       # validated here: an error stops the start-up
        self.preset = get_preset(self.retrieval.variant)
        self.rules = routing_rules()

    # ---------------------------------------------------------------- CRUD
    async def create(self, principal: Principal, title: str | None) -> dict:
        async with get_session() as s:
            row = await ChatSessionRepository(s).create(principal.user_id, title)
        return conversation_json(row)

    async def list(self, principal: Principal, limit: int, after: uuid.UUID | None) -> dict:
        async with get_session() as s:
            rows = await ChatSessionRepository(s).list_for_user(principal.user_id, limit + 1, after)
        data = [conversation_json(r) for r in rows[:limit]]
        return {"object": "list", "data": data, "has_more": len(rows) > limit,
                "first_id": data[0]["id"] if data else None, "last_id": data[-1]["id"] if data else None}

    async def get(self, principal: Principal, session_id: uuid.UUID, limit: int) -> dict:
        async with get_session() as s:
            row = await ChatSessionRepository(s).get_for_user(session_id, principal.user_id)
            turns = await TurnRepository(s).list_recent(session_id, limit) if row else []
        if row is None:
            raise _not_found(session_id)
        return {**conversation_json(row), "turns": [
            {"turn": t.turn, "user": t.user_content, "assistant": t.assistant_content, "model": t.model_id,
             "created_at": t.created_at.isoformat()} for t in turns]}

    async def delete(self, principal: Principal, session_id: uuid.UUID) -> dict:
        async with get_session() as s:
            deleted = await ChatSessionRepository(s).delete(session_id, principal.user_id)
        if not deleted:
            raise _not_found(session_id)
        return {"id": str(session_id), "object": "conversation.deleted", "deleted": True}

    # ---------------------------------------------------------------- a message
    def lease_seconds(self, registry: Registry) -> float:
        """How long a request may hold its conversation: the longest a model may take, plus the
        wait for a slot. Only matters when a router dies mid-answer: the claim then ends by itself."""
        longest = max((m.timeout_seconds for m in registry.enabled), default=300.0)
        return longest + self.router.settings.queue_timeout_seconds + self.router.settings.connect_timeout_seconds

    async def message(self, principal: Principal, session_id: uuid.UUID, body: dict) -> Response:
        content = body.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ApiError(400, "`content` (the new user message, a string) is required"
                           + ("; the history comes from the conversation, don't send `messages`"
                              if "messages" in body else ""))
        reg = self.router.registry
        requested = body.get("model") or AUTO
        if requested == AUTO:
            if self.router.classify is None:
                raise ApiError(503, "the classifiers are still loading", "server_error")
        elif (named := reg.get(str(requested))) is None or not named.enabled:
            raise ApiError(404, f"model {requested!r} does not exist; GET /v1/models lists them ({AUTO!r} = routed)",
                           code="model_not_found")

        ex = Exchange(principal, session_id, uuid.uuid4().hex, content)
        async with get_session() as s:
            claim = await ChatSessionRepository(s).claim(session_id, principal.user_id, ex.request_id,
                                                         self.lease_seconds(reg))
        if claim == MISSING:
            raise _not_found(session_id)
        if claim == BUSY:
            raise ApiError(409, "the conversation is still answering a previous message", code="conversation_busy",
                           headers={"retry-after": "1"})

        handed_over = False         # the stream (or the stored turn) releases the conversation now
        try:
            response, handed_over = await self._answer(ex, reg, requested, body)
            return response
        finally:
            if not handed_over:
                await self._release(ex)

    async def _answer(self, ex: Exchange, reg: Registry, requested: str, body: dict) -> tuple[Response, bool]:
        t0 = time.perf_counter()
        stream = bool(body.get("stream"))
        ex.state, ex.turns = await self._load(ex.session_id)

        async def route():
            if requested != AUTO:
                return None
            return await asyncio.to_thread(decide, ex.prompt, ex.state, self.router.predict, self.rules)

        use_rag = self.preset.retrieves and bool(ex.turns)
        ex.decision, retrieved = await asyncio.gather(route(), self._retrieve_or_error(ex) if use_rag else _none())
        if isinstance(retrieved, Exception):
            log.warning("conversation %s: retrieval failed, recent turns only: %s: %s",
                        ex.session_id, type(retrieved).__name__, retrieved)
        elif retrieved is not None:
            ex.rag_variant, ex.fragments = self.preset.name, retrieved.fragments

        if ex.decision is None:
            first, reason = reg.get(requested), "requested"
            candidates = [first]
        else:
            first, reason = reg.select(ex.decision.domain, ex.decision.complexity_level, self.router.monitor.up(reg))
            candidates = [first] + ([reg.default] if first.name != reg.default_model else [])

        failures: list[Unavailable] = []
        too_long: list[str] = []
        for model in candidates:
            try:
                context = await asyncio.to_thread(self._assemble, model, reg, ex, body)
            except PromptTooLongError as e:
                too_long.append(f"{model.name}: {e}")
                continue
            upstream = {k: v for k, v in body.items() if k not in CONTROL_FIELDS}
            upstream["messages"] = context.messages
            try:
                reply = await self.router.upstreams.forward(model, self.router.monitor.served_name(model),
                                                            upstream, stream)
            except Unavailable as e:
                failures.append(e)
                if e.reason == "unreachable" and self.router.monitor.mark_down(model.name, str(e)):
                    log.warning("model %s is down: %s", model.name, e)
                continue
            used_reason = reason if not failures and not too_long else \
                f"fallback:{failures[-1].reason if failures else 'context'}"
            headers = {**reply.headers, **self._headers(ex, model, used_reason)}
            log.info("conversation %s turn %d (%s) -> %s [%s]%s: HTTP %d, %d/%d turns + %d excerpts [%s], "
                     "~%d tokens, %.0f ms%s", ex.session_id, ex.turn, ex.principal.user, model.name, used_reason,
                     f" {ex.decision.domain}/{ex.decision.complexity_level} ({ex.decision.reason})"
                     if ex.decision else "", reply.status_code, context.recent_turns, len(ex.turns),
                     len(context.fragment_ids), ex.rag_variant, context.input_tokens,
                     (time.perf_counter() - t0) * 1000, " (to the first byte)" if reply.stream else "")
            return await self._respond(ex, model, context, reply, headers)

        if too_long and not failures:
            raise ApiError(400, "the message doesn't fit the model's context: " + "; ".join(too_long),
                           code="context_length_exceeded")
        busy = failures and all(e.reason == "busy" for e in failures)
        raise ApiError(429 if busy else 503, "no model could answer: " + "; ".join(map(str, failures + too_long)),
                       "server_error", code="model_busy" if busy else "model_unavailable",
                       headers={"retry-after": "1"})

    async def _respond(self, ex: Exchange, model: Model, context: AssembledContext, reply: Forwarded,
                       headers: dict) -> tuple[Response, bool]:
        """(the response, whether it took over releasing the conversation)."""
        if reply.stream is None:
            response = Response(reply.body, status_code=reply.status_code, headers=headers)
            if reply.status_code >= 400:
                return response, False
            answer, usage = answer_of(reply.body)
            if not answer:
                log.warning("conversation %s: the answer has no text, turn not stored", ex.session_id)
                return response, False
            # stored before the answer is sent; shielded: a client that leaves meanwhile doesn't
            # cancel it (it releases the conversation either way)
            await asyncio.shield(spawn(self._store(ex, model, context, answer, usage)))
            return response, True

        capture = StreamCapture()
        released = False

        async def cleanup():
            nonlocal released
            await _safe(reply.close())
            if not released:
                released = True
                await self._release(ex)

        async def relay():
            nonlocal released
            try:
                async for chunk in reply.stream:
                    if out := capture.feed(chunk):
                        yield out
                if tail := capture.tail():
                    yield tail
                if capture.complete and capture.text:
                    released = True             # _store releases, even when it fails
                    await asyncio.shield(spawn(self._store(ex, model, context, capture.text, capture.usage)))
                elif not capture.complete:
                    log.warning("conversation %s: the stream ended early, turn not stored", ex.session_id)
                if capture.done:
                    yield b"data: [DONE]\n\n"
            finally:
                spawn(cleanup())

        return StreamingResponse(relay(), status_code=reply.status_code, headers=headers,
                                 background=BackgroundTask(cleanup)), True

    # ---------------------------------------------------------------- steps
    async def _load(self, session_id: uuid.UUID) -> tuple[SessionState | None, list[TurnText]]:
        async with get_session() as s:
            row = await ChatSessionRepository(s).get(session_id)
            turns = await TurnRepository(s).list_recent(session_id, self.retrieval.recent_turns_max)
        state = SessionState(row.domain, row.domain_confidence, row.complexity_score) if row else None
        return state, [TurnText(t.turn, t.user_content, t.assistant_content) for t in turns]

    async def _retrieve_or_error(self, ex: Exchange) -> Retrieved | Exception:
        try:
            return await self.retrieve(ex.session_id, ex.turn, ex.prompt)
        except Exception as e:
            return e

    async def retrieve(self, session_id: uuid.UUID, before_turn: int, prompt: str) -> Retrieved:
        """Query -> candidates (Postgres) -> rank -> the pool's texts. Runs before the model is
        known: build_messages cuts the pool to top-k once the turns included whole are known."""
        cfg, preset = self.retrieval, self.preset
        timings: dict[str, float] = {}
        vector, model = None, None
        if preset.dense:
            t = time.perf_counter()
            (vector,) = await self.embedder.embed([build_dense_query(prompt, cfg.dense_query_max_tokens)])
            model = self.embedder.model
            timings["embed_ms"] = _ms(t)
        query_terms = await asyncio.to_thread(analyze, prompt) if preset.bm25 else []

        async with get_session() as s:
            chunks = ChunkRepository(s)
            t = time.perf_counter()
            candidates = await chunks.list_candidates(session_id, before_turn, vector,
                                                      contextual=preset.contextual, embedding_model=model)
            timings["search_ms"] = _ms(t)
            pool = rank(candidates, query_terms, preset,
                        RankParams(candidates=cfg.candidates, pool=cfg.pool, dedup=cfg.dedup, jaccard=cfg.dedup_jaccard,
                                   neighbor_turns=cfg.neighbor_turns, neighbor_from_top=cfg.neighbor_from_top,
                                   gate_similarity=cfg.gate_similarity, min_similarity=cfg.min_similarity))
            texts = await chunks.get_fragments([r.id for r in pool])
        fragments = [Fragment(r.id, f.turn, f.ord, f.content, f.header, f.header_from_answer)
                     for r in pool if (f := texts.get(r.id))]
        return Retrieved(fragments, len(candidates), timings)

    def _assemble(self, model: Model, reg: Registry, ex: Exchange, body: dict) -> AssembledContext:
        cfg = self.retrieval
        # the answer's reserve: the client's limit if it set one, else the model's
        reserve = body.get("max_tokens") or body.get("max_completion_tokens") or model.max_output_tokens
        budget = Budget(self.router.monitor.context_window(model, reg), int(reserve), margin=cfg.context_margin,
                        recent_max_share=cfg.recent_max_share, last_turn_max_share=cfg.last_turn_max_share,
                        max_context_tokens=cfg.max_context_tokens)
        return build_messages(SYSTEM_PROMPT, ex.turns, ex.prompt, budget, fragments=ex.fragments,
                              top_k=cfg.top_k, max_per_turn=cfg.max_chunks_per_turn)

    async def _store(self, ex: Exchange, model: Model, context: AssembledContext, answer: str, usage: dict) -> bool:
        """The turn, the conversation's new state, its index job and the end of the claim: one
        transaction. On failure the user still has the answer; the turn is missing from the memory."""
        d = ex.decision
        try:
            async with get_session() as s:
                turn_id = await TurnRepository(s).create(
                    ex.session_id, ex.turn, ex.prompt, answer, model_id=model.name,
                    predicted_domain=d.predicted_domain if d else None,
                    predicted_complexity=_r(d.predicted_complexity) if d else None,
                    effective_domain=d.domain if d else None,
                    effective_complexity=_r(d.complexity_score) if d else None,
                    inherited=d.inherited if d else False,
                    rag_variant=ex.rag_variant, recent_turns=context.recent_turns,
                    retrieved_chunk_ids=context.fragment_ids,
                    prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"))
                sessions = ChatSessionRepository(s)
                if d is not None:
                    await sessions.update_routing_state(ex.session_id, d.domain, _r(d.domain_confidence),
                                                        _r(d.complexity_score))
                else:
                    await sessions.touch(ex.session_id)
                await sessions.set_title_if_empty(ex.session_id, title_of(ex.prompt))
                await IndexJobRepository(s).enqueue([turn_id])
                await sessions.release(ex.session_id, ex.request_id)
        except Exception as e:
            log.error("conversation %s: turn %d not stored: %s: %s", ex.session_id, ex.turn, type(e).__name__, e)
            await self._release(ex)
            return False
        self.notify_indexer()
        return True

    async def _release(self, ex: Exchange) -> None:
        """Best effort: if it fails, the claim still ends at its lease."""
        try:
            async with get_session() as s:
                await ChatSessionRepository(s).release(ex.session_id, ex.request_id)
        except Exception as e:
            log.warning("conversation %s not released: %s: %s", ex.session_id, type(e).__name__, e)

    def _headers(self, ex: Exchange, model: Model, reason: str) -> dict[str, str]:
        h = {"x-moe-router-model": model.name, "x-moe-router-reason": reason,
             "x-moe-router-conversation": str(ex.session_id), "x-moe-router-turn": str(ex.turn)}
        if ex.decision is not None:
            h["x-moe-router-category"] = ex.decision.domain
            h["x-moe-router-complexity"] = ex.decision.complexity_level
            h["x-moe-router-routing"] = ex.decision.reason
        return h


async def _none():
    return None


class NewConversation(BaseModel):
    title: str | None = None


def _conversation_id(raw: str) -> uuid.UUID:
    try:
        return uuid.UUID(raw)
    except ValueError:
        raise _not_found(raw) from None


def add_routes(app: FastAPI, conversations: Callable[[], Conversations], principal) -> None:
    """`principal`: the app's dependency that authenticates the request."""

    @app.post("/v1/conversations")
    async def create_conversation(body: NewConversation | None = None, p: Principal = Depends(principal)):
        return await conversations().create(p, body.title if body else None)

    @app.get("/v1/conversations")
    async def list_conversations(limit: int = Query(20, ge=1, le=100), after: str | None = None,
                                 p: Principal = Depends(principal)):
        return await conversations().list(p, limit, _conversation_id(after) if after else None)

    @app.get("/v1/conversations/{conversation_id}")
    async def get_conversation(conversation_id: str, limit: int = Query(50, ge=1, le=1000),
                               p: Principal = Depends(principal)):
        return await conversations().get(p, _conversation_id(conversation_id), limit)

    @app.delete("/v1/conversations/{conversation_id}")
    async def delete_conversation(conversation_id: str, p: Principal = Depends(principal)):
        return await conversations().delete(p, _conversation_id(conversation_id))

    @app.post("/v1/conversations/{conversation_id}/messages")
    async def add_message(conversation_id: str, request: Request, p: Principal = Depends(principal)):
        session_id = _conversation_id(conversation_id)
        try:
            body = await request.json()
        except ValueError:
            raise ApiError(400, "the body is not valid JSON") from None
        if not isinstance(body, dict):
            raise ApiError(400, "the body must be a JSON object")
        return await conversations().message(p, session_id, body)


async def _safe(coro: Awaitable) -> None:
    try:
        await coro
    except Exception as e:
        log.debug("cleanup: %s: %s", type(e).__name__, e)


def _not_found(session_id: uuid.UUID | str) -> ApiError:
    return ApiError(404, f"conversation {session_id} does not exist", code="conversation_not_found")
