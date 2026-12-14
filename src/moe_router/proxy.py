"""Forwards a chat-completions request to the chosen model's server, with a per-model concurrency limit
(per router replica). Unavailable is raised only before anything reached the client; 4xx answers pass through."""
from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass

import httpx

from moe_router.registry import Model
from shared.tls import ssl_context

# hop-by-hop or recomputed headers: not copied from the server's answer
_DROP = {"content-length", "content-encoding", "transfer-encoding", "connection", "keep-alive", "server", "date"}


class Unavailable(Exception):
    def __init__(self, reason: str, message: str):
        self.reason = reason            # busy | unreachable | timeout | upstream-5xx
        super().__init__(message)


@dataclass
class Forwarded:
    status_code: int
    headers: dict[str, str]
    body: bytes | None = None
    stream: AsyncIterator[bytes] | None = None
    close: Callable[[], Awaitable[None]] | None = None


def upstream_body(body: dict, served_name: str, model: Model) -> dict:
    out = dict(body, model=served_name)
    if out.get("max_tokens") is None and out.get("max_completion_tokens") is None:
        out["max_tokens"] = model.max_output_tokens
    return out


class Upstreams:
    def __init__(self, queue_timeout: float = 30.0, connect_timeout: float = 5.0,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.queue_timeout = queue_timeout
        self.connect_timeout = connect_timeout
        self._client = httpx.AsyncClient(transport=transport, timeout=None, verify=ssl_context(),
                                         limits=httpx.Limits(max_connections=None, max_keepalive_connections=100))
        self._slots: dict[str, tuple[int, asyncio.Semaphore]] = {}

    async def close(self) -> None:
        await self._client.aclose()

    def _slot(self, model: Model) -> asyncio.Semaphore:
        size, sem = self._slots.get(model.name, (None, None))
        if size != model.max_concurrency:
            # a changed limit applies to new requests; the ones in flight finish on the old one
            sem = asyncio.Semaphore(model.max_concurrency)
            self._slots[model.name] = (model.max_concurrency, sem)
        return sem

    async def forward(self, model: Model, served_name: str, body: dict, stream: bool) -> Forwarded:
        """Raises Unavailable (the caller may try another model). A stream holds its slot until it ends or close()."""
        sem = self._slot(model)
        if sem.locked():                # busy: wait up to queue_timeout for a slot
            try:
                await asyncio.wait_for(sem.acquire(), self.queue_timeout)
            except TimeoutError:
                raise Unavailable("busy", f"{model.name}: all {model.max_concurrency} slots busy for "
                                          f"{self.queue_timeout:g}s") from None
        else:
            await sem.acquire()
        try:
            reply = await self._send(model, served_name, body, stream, sem)
        except BaseException:
            sem.release()
            raise
        if reply.stream is None:
            sem.release()
        return reply

    async def _send(self, model: Model, served_name: str, body: dict, stream: bool,
                    sem: asyncio.Semaphore) -> Forwarded:
        headers = {**dict(model.headers), "content-type": "application/json"}
        if key := model.api_key():
            headers["authorization"] = f"Bearer {key}"
        request = self._client.build_request(
            "POST", f"{model.url}/chat/completions", headers=headers,
            content=json.dumps(upstream_body(body, served_name, model)).encode(),
            timeout=httpx.Timeout(model.timeout_seconds, connect=self.connect_timeout),
        )
        try:
            response = await self._client.send(request, stream=True)
        except httpx.ConnectTimeout:
            raise Unavailable("unreachable", f"{model.name}: no connection in {self.connect_timeout:g}s") from None
        except httpx.TimeoutException as e:
            raise Unavailable("timeout", f"{model.name}: {type(e).__name__} after "
                                         f"{model.timeout_seconds:g}s") from None
        except httpx.TransportError as e:
            raise Unavailable("unreachable", f"{model.name}: {type(e).__name__}: {e}") from None

        out_headers = {k: v for k, v in response.headers.items() if k.lower() not in _DROP}
        if not stream or response.status_code >= 400:
            try:
                content = await response.aread()
            except httpx.HTTPError as e:
                raise Unavailable("unreachable", f"{model.name}: answer cut: {type(e).__name__}") from None
            finally:
                await response.aclose()
            if response.status_code >= 500:
                raise Unavailable("upstream-5xx", f"{model.name}: HTTP {response.status_code}: "
                                                  f"{content[:300].decode(errors='replace')}")
            return Forwarded(response.status_code, out_headers, body=content)

        closed = False

        async def close() -> None:
            nonlocal closed
            if not closed:
                closed = True
                sem.release()
                await response.aclose()

        async def chunks() -> AsyncIterator[bytes]:
            try:
                async for chunk in response.aiter_bytes():
                    yield chunk
            except httpx.HTTPError:
                pass                    # the start is already sent: just end the stream
            finally:
                await close()

        return Forwarded(response.status_code, out_headers, stream=chunks(), close=close)
