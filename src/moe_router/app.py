"""
moe_router/app.py -- the HTTP API (OpenAI-compatible).

    POST /v1/chat/completions   the request goes to a model and its answer comes back as the server
                                gave it (JSON, or SSE with "stream": true).
                                  model "auto" (or none): routed -- the last user message is
                                    classified (domain + complexity) and the registry picks the
                                    model; if that model can't answer, default_model does
                                  model "<name>" from GET /v1/models: that model, no fallback
                                The decision is in the response headers: x-moe-router-model,
                                -reason, -category, -complexity
    POST /v1/route              the same decision, without calling the model (JSON body: a
                                chat-completions body or {"prompt": "..."})
    GET  /v1/models             "auto" + every enabled model, with its categories, tier and whether
                                its server answers (field `moe_router`)
    /v1/conversations           conversations the router remembers (MOE_ROUTER_MEMORY=true):
                                conversations.py
    GET  /health                liveness: the process answers
    GET  /ready                 readiness: a registry is loaded, the classifiers are ready (and
                                the database answers, when keys or memory are on)

/v1/chat/completions is stateless: the client sends the whole conversation. With
MOE_ROUTER_AUTH=keys every /v1 request needs `Authorization: Bearer <key>` (auth.py).

Background tasks: the registry file is re-read every MOE_ROUTER_RELOAD_SECONDS and swapped in
when it changed and is valid (an invalid one is logged and the previous registry kept); every
model's server is checked every MOE_ROUTER_HEALTH_SECONDS (health.py); with memory, the indexer
runs here too unless MOE_ROUTER_INDEXER=false (indexing.py).
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict
from starlette.background import BackgroundTask

from moe_router.auth import KeyStore, Principal, bearer_token
from moe_router.errors import ApiError, openai_error
from moe_router.health import HealthMonitor
from moe_router.proxy import Unavailable, Upstreams
from moe_router.registry import AUTO, Model, Registry, RegistryError, load_registry, parse_registry
from moe_router.settings import Settings, get_settings

log = logging.getLogger("moe_router")

# text -> (domain prediction, complexity prediction), as router/classifier.py returns them
Classify = Callable[[str], tuple]


def laya_classifier() -> Classify:
    """The two Laya classifiers (router/classifier.py), loaded once (slow: seconds)."""
    from router.classifier import load_classifiers, predict_complexity, predict_domain
    load_classifiers()
    return lambda text: (predict_domain(text), predict_complexity(text))


@dataclass
class Routed:
    model: Model
    reason: str                         # match | other-level | fallback:* | requested
    domain: object | None = None        # the classifiers' predictions (None: model asked by name)
    complexity: object | None = None
    classify_ms: float = 0.0

    def headers(self, model: Model, reason: str) -> dict[str, str]:
        h = {"x-moe-router-model": model.name, "x-moe-router-reason": reason}
        if self.domain is not None:
            h["x-moe-router-category"] = self.domain.category
            h["x-moe-router-complexity"] = self.complexity.level
        return h


class State:
    def __init__(self, settings: Settings, monitor: HealthMonitor, upstreams: Upstreams,
                 keys: KeyStore | None = None):
        self.settings = settings
        self.monitor = monitor
        self.upstreams = upstreams
        self.keys = keys                            # None: MOE_ROUTER_AUTH=none
        self.conversations = None                   # Conversations, with memory on
        self.indexer = None                         # Indexer, when it runs in this process
        self.registry: Registry | None = None
        self.registry_error: str | None = None      # the last rejected version of the file
        self._rejected: str | None = None           # its digest: logged once, not on every poll
        self.classify: Classify | None = None
        # one prediction at a time: the tokenizers are not safe to share between threads
        self._classify_lock = threading.Lock()

    # ---------------------------------------------------------------- routing
    def predict(self, text: str):
        """The classifiers, one call at a time (call it from a thread)."""
        with self._classify_lock:
            return self.classify(text)

    async def route(self, registry: Registry, text: str) -> Routed:
        t = time.perf_counter()
        domain, complexity = await asyncio.to_thread(self.predict, text)
        classify_ms = round((time.perf_counter() - t) * 1000, 1)
        model, reason = registry.select(domain.category, complexity.level, self.monitor.up(registry))
        return Routed(model, reason, domain, complexity, classify_ms)

    # ---------------------------------------------------------------- registry + checks
    def use_registry(self, registry: Registry, how: str) -> None:
        self.registry, self.registry_error, self._rejected = registry, None, None
        log.info("registry %s from %s: %s", how, self.settings.registry,
                 "\n".join(registry.describe(self.monitor.up(registry))))

    async def check_health(self) -> None:
        changed = await self.monitor.check(self.registry)
        for name, (_, now) in changed.items():
            if now.up:
                log.info("model %s is up (served as %s)", name, now.served_name)
            else:
                log.warning("model %s is down: %s", name, now.error)

    async def reload_registry(self) -> bool:
        """Re-reads the file; True when a new registry was swapped in."""
        try:
            raw = await asyncio.to_thread(self.settings.registry.read_bytes)
        except OSError as e:
            log.warning("registry %s not readable, keeping the loaded one: %s", self.settings.registry, e)
            return False
        digest = hashlib.sha256(raw).hexdigest()
        if digest == self.registry.digest:
            self.registry_error = self._rejected = None    # e.g. a bad edit reverted
            return False
        if digest == self._rejected:
            return False
        try:
            registry = parse_registry(raw)
        except RegistryError as e:
            self.registry_error, self._rejected = str(e), digest
            log.error("registry changed but is not valid, keeping the loaded one: %s", e)
            return False
        self.use_registry(registry, "reloaded")
        await self.check_health()
        return True

    async def watch_registry(self) -> None:
        while True:
            await asyncio.sleep(self.settings.reload_seconds)
            await self.reload_registry()

    async def watch_health(self) -> None:
        while True:
            try:
                await self.check_health()
            except Exception:
                log.exception("health check failed")
            await asyncio.sleep(self.settings.health_seconds)


class RouteRequest(BaseModel):
    model_config = ConfigDict(extra="allow")        # a whole chat-completions body is accepted
    messages: list[dict] | None = None
    prompt: str | None = None


def last_user_text(messages: list) -> str | None:
    for msg in reversed(messages):
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):          # [{"type": "text", "text": ...}, {"type": "image_url", ...}]
            return "\n".join(p.get("text") or "" for p in content
                             if isinstance(p, dict) and p.get("type") == "text")
        return None
    return None


def _r(x: float | None, digits: int = 4) -> float | None:
    return None if x is None else round(x, digits)


async def database_error() -> str | None:
    """None when Postgres answers, else why not."""
    from sqlalchemy import text

    from database import get_session
    try:
        async with asyncio.timeout(3):
            async with get_session() as session:
                await session.execute(text("SELECT 1"))
    except Exception as e:
        return f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
    return None


def create_app(settings: Settings | None = None, classifier: Callable[[], Classify] = laya_classifier,
               monitor: HealthMonitor | None = None, upstreams: Upstreams | None = None,
               keys: KeyStore | None = None, embedder=None) -> FastAPI:
    """`keys` and `embedder` replace the database's key lookup and the EMBEDDING_* client (tests)."""
    settings = settings or get_settings()
    if keys is None:
        keys = KeyStore.for_mode(settings.auth, settings.key_cache_seconds)
    state = State(settings,
                  monitor or HealthMonitor(settings.health_timeout_seconds),
                  upstreams or Upstreams(settings.queue_timeout_seconds, settings.connect_timeout_seconds),
                  keys if settings.auth != "none" else None)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # an invalid registry at start-up stops the start (the errors are in the log); later
        # an invalid edit only keeps the previous one
        state.use_registry(load_registry(settings.registry), "loaded")
        state.classify = await asyncio.to_thread(classifier)
        tasks = [asyncio.create_task(state.watch_registry()), asyncio.create_task(state.watch_health())]
        memory_embedder = None
        if settings.memory:
            from moe_router.conversations import Conversations
            from moe_router.indexing import Indexer, make_embedder
            from shared.config import get_memory_settings

            memory_embedder = embedder or make_embedder()
            if settings.indexer:
                state.indexer = Indexer(memory_embedder, get_memory_settings().max_attempts,
                                        settings.index_poll_seconds, settings.index_lease_seconds)
                indexer_task = asyncio.create_task(state.indexer.run())
            state.conversations = Conversations(state, memory_embedder,
                                                state.indexer.notify if state.indexer else None)
            log.info("memory on: conversations at /v1/conversations, embeddings %s at %s, indexer %s",
                     memory_embedder.model, getattr(memory_embedder, "url", "?"),
                     "in this process" if state.indexer else "in `moe-router index`")
        try:
            yield
        finally:
            if state.indexer is not None:
                state.indexer.stop()
                try:                            # the turn in progress, then it stops
                    await asyncio.wait_for(indexer_task, 10)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    pass
            for t in tasks:
                t.cancel()
            for t in tasks:
                with suppress(asyncio.CancelledError):
                    await t
            await state.monitor.close()
            await state.upstreams.close()
            if memory_embedder is not None and hasattr(memory_embedder, "close"):
                await memory_embedder.close()
            if settings.uses_database:
                from database import dispose_engine
                await dispose_engine()

    app = FastAPI(title="MoE Router", lifespan=lifespan)
    app.state.router = state

    @app.exception_handler(ApiError)
    async def api_error(request: Request, e: ApiError):
        return e.response()

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, e: RequestValidationError):
        problems = "; ".join(f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}" for err in e.errors())
        return openai_error(400, problems or "invalid request")

    async def principal(request: Request) -> Principal | None:
        """The key's user; None when MOE_ROUTER_AUTH=none."""
        if state.keys is None:
            return None
        token = bearer_token(request.headers.get("authorization"))
        if token is None:
            raise ApiError(401, "no API key: send `Authorization: Bearer <key>`", code="missing_api_key")
        try:
            found = await state.keys.authenticate(token)
        except Exception as e:
            log.error("API key not checked: %s: %s", type(e).__name__, e)
            raise ApiError(503, "the API key can't be checked right now", "server_error",
                           code="auth_unavailable") from None
        if found is None:
            raise ApiError(401, "invalid or revoked API key", code="invalid_api_key")
        request.state.principal = found
        return found

    authenticated = [Depends(principal)]

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready():
        ok = state.registry is not None and state.classify is not None
        body = {"ready": ok, "registry_error": state.registry_error}
        if settings.uses_database:
            body["database_error"] = await database_error()
            ok = body["ready"] = ok and body["database_error"] is None
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.get("/v1/models", dependencies=authenticated)
    async def models():
        reg = state.registry
        data = [{"id": AUTO, "object": "model", "created": 0, "owned_by": "moe-router"}]
        for m in reg.enabled:
            s = state.monitor.statuses.get(m.name)
            data.append({
                "id": m.name, "object": "model", "created": 0, "owned_by": "moe-router",
                "moe_router": {
                    "categories": list(m.categories),
                    "tier": m.tier,
                    "default": m.name == reg.default_model,
                    "up": None if s is None else s.up,           # None: not checked yet
                    "error": s.error if s else None,
                    "context_window": state.monitor.context_window(m, reg),
                    "max_output_tokens": m.max_output_tokens,
                    "max_concurrency": m.max_concurrency,
                },
            })
        return {"object": "list", "data": data}

    @app.post("/v1/route", dependencies=authenticated)
    async def route(req: RouteRequest):
        if state.classify is None:
            return openai_error(503, "the classifiers are still loading", "server_error")
        text = req.prompt if req.prompt is not None else last_user_text(req.messages or [])
        if not text or not text.strip():
            return openai_error(400, "no prompt: send `messages` with a user message, or `prompt`")
        reg = state.registry                    # one registry for the whole request
        routed = await state.route(reg, text)
        model, domain, complexity = routed.model, routed.domain, routed.complexity
        return {
            "model": model.name,
            "served_name": state.monitor.served_name(model),
            "reason": routed.reason,            # match | other-level | fallback:no-model | fallback:unavailable
            "category": domain.category,
            "category_confidence": _r(domain.confidence),
            "category_probabilities": {k: _r(v) for k, v in domain.probabilities.items()},
            "complexity": complexity.level,
            "complexity_score": _r(complexity.score),
            "classifier_input": getattr(domain, "input", None),   # full | edges | cut
            "context_window": state.monitor.context_window(model, reg),
            "classify_ms": routed.classify_ms,
        }

    @app.post("/v1/chat/completions", dependencies=authenticated)
    async def chat_completions(request: Request):
        try:
            body = await request.json()
        except ValueError:
            return openai_error(400, "the body is not valid JSON")
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
            return openai_error(400, "`messages` must be a non-empty list")
        stream = bool(body.get("stream"))
        reg = state.registry
        requested = body.get("model") or AUTO
        t0 = time.perf_counter()

        if requested == AUTO:
            if state.classify is None:
                return openai_error(503, "the classifiers are still loading", "server_error")
            text = last_user_text(body["messages"])
            if not text or not text.strip():
                return openai_error(400, f"model {AUTO!r} routes on the last user message, and there is none")
            routed = await state.route(reg, text)
            candidates = [routed.model] + ([reg.default] if routed.model.name != reg.default_model else [])
        else:
            model = reg.get(str(requested))
            if model is None or not model.enabled:
                return openai_error(404, f"model {requested!r} does not exist; GET /v1/models lists them "
                                         f"({AUTO!r} = routed)", code="model_not_found")
            routed = Routed(model, "requested")
            candidates = [model]

        failures: list[Unavailable] = []
        for model in candidates:
            try:
                reply = await state.upstreams.forward(model, state.monitor.served_name(model), body, stream)
            except Unavailable as e:
                failures.append(e)
                if e.reason == "unreachable" and state.monitor.mark_down(model.name, str(e)):
                    log.warning("model %s is down: %s", model.name, e)
                continue
            reason = routed.reason if not failures else f"fallback:{failures[-1].reason}"
            headers = {**reply.headers, **routed.headers(model, reason)}
            who = getattr(request.state, "principal", None)
            log.info("%s%s %s -> %s [%s]%s: HTTP %d, %.0f ms%s",
                     "stream" if stream else "chat", f" ({who.user})" if who else "", requested, model.name, reason,
                     f" {routed.domain.category}/{routed.complexity.level}" if routed.domain else "",
                     reply.status_code, (time.perf_counter() - t0) * 1000,
                     " (to the first byte)" if reply.stream else "")
            if reply.stream is not None:
                return StreamingResponse(reply.stream, status_code=reply.status_code, headers=headers,
                                         background=BackgroundTask(reply.close))
            return Response(reply.body, status_code=reply.status_code, headers=headers)

        log.warning("%s -> no model answered: %s", requested, "; ".join(map(str, failures)))
        busy = all(e.reason == "busy" for e in failures)
        return openai_error(429 if busy else 503, "no model could answer: " + "; ".join(map(str, failures)),
                            "server_error", code="model_busy" if busy else "model_unavailable",
                            headers={**routed.headers(routed.model, routed.reason), "retry-after": "1"})

    if settings.memory:
        from moe_router.conversations import add_routes
        add_routes(app, lambda: state.conversations, principal)

    return app
