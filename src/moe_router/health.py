"""Polls each model server's GET /models (one call per url + key): up/down, plus served_name and context
window (vLLM's max_model_len) when the registry omits them. A model not checked yet counts as up."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass

import httpx

from moe_router.registry import Model, Registry
from shared.tls import ssl_context


@dataclass(frozen=True)
class Status:
    up: bool
    served_name: str | None = None
    context_window: int | None = None
    error: str | None = None


async def list_served(client: httpx.AsyncClient, url: str, api_key: str | None, timeout: float,
                      headers: tuple[tuple[str, str], ...] = ()) -> list[dict]:
    headers = {**dict(headers), **({"Authorization": f"Bearer {api_key}"} if api_key else {})}
    r = await client.get(f"{url}/models", headers=headers, timeout=timeout)
    r.raise_for_status()
    data = r.json().get("data")
    if not isinstance(data, list):
        raise ValueError("no `data` list in the answer")
    return [d for d in data if isinstance(d, dict) and d.get("id")]


def status_of(model: Model, served: list[dict]) -> Status:
    """Without served_name: the model's name if the server lists it, else the server's only model."""
    by_id = {d["id"]: d for d in served}
    if model.served_name:
        name = model.served_name if model.served_name in by_id else None
    elif model.name in by_id:
        name = model.name
    else:
        name = next(iter(by_id)) if len(by_id) == 1 else None
    if name is None:
        wanted = model.served_name or model.name
        hint = "" if model.served_name else " (named differently there? set served_name)"
        return Status(False, error=f"{wanted!r} is not served by {model.url}{hint}; "
                                   f"it serves {sorted(by_id)[:10]}")
    ctx = by_id[name].get("max_model_len")
    return Status(True, name, int(ctx) if isinstance(ctx, int) and ctx > 0 else None)


class HealthMonitor:
    def __init__(self, timeout: float = 5.0, transport: httpx.AsyncBaseTransport | None = None):
        self.timeout = timeout
        self._client = httpx.AsyncClient(transport=transport, verify=ssl_context())
        self.statuses: dict[str, Status] = {}

    async def close(self) -> None:
        await self._client.aclose()

    async def check(self, registry: Registry) -> dict[str, tuple[Status | None, Status]]:
        """-> {name: (previous, new)} for the models whose up/down changed."""
        groups: dict[tuple[str, str | None, tuple[tuple[str, str], ...]], list[Model]] = {}
        for m in registry.enabled:
            groups.setdefault((m.url, m.api_key(), m.headers), []).append(m)

        async def probe(url, key, headers):
            try:
                return await list_served(self._client, url, key, self.timeout, headers)
            except Exception as e:
                return e

        answers = await asyncio.gather(*(probe(*group) for group in groups))
        statuses, changed = {}, {}
        for ((url, _, _), models), answer in zip(groups.items(), answers):
            for m in models:
                if isinstance(answer, Exception):
                    reason = str(answer) or type(answer).__name__
                    statuses[m.name] = Status(False, error=f"{url}: {reason}")
                else:
                    statuses[m.name] = status_of(m, answer)
                before = self.statuses.get(m.name)
                if before is None or before.up != statuses[m.name].up:
                    changed[m.name] = (before, statuses[m.name])
        self.statuses = statuses
        return changed

    def mark_down(self, name: str, error: str) -> bool:
        """Down until the next check finds it up; True when it was up."""
        s = self.statuses.get(name)
        if s is not None and not s.up:
            return False
        self.statuses[name] = Status(False, s.served_name if s else None, s.context_window if s else None, error)
        return True

    def up(self, registry: Registry) -> set[str]:
        """Enabled models up at the last check, or not checked yet."""
        return {m.name for m in registry.enabled
                if (s := self.statuses.get(m.name)) is None or s.up}

    def served_name(self, model: Model) -> str:
        s = self.statuses.get(model.name)
        return model.served_name or (s.served_name if s and s.served_name else model.name)

    def context_window(self, model: Model, registry: Registry) -> int:
        s = self.statuses.get(model.name)
        return model.context_window or (s.context_window if s else None) or registry.defaults.context_window
