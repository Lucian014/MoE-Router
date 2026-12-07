"""scripts/load_test/load_test.py against a fake gateway (httpx.MockTransport)."""
import asyncio
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "load_test"))
import load_test  # noqa: E402

PROMPTS = ["p0", "p1", "p2"]


def fake_gateway(busy_for_s=0.05):
    """Answers after `busy_for_s`; a second prompt in a conversation that is still busy gets 409."""
    busy, seen = set(), []

    async def handler(request: httpx.Request):
        body = json.loads(request.content)
        sid = body.get("session_id") or f"new-{len(seen)}"
        seen.append(body)
        if sid in busy:
            return httpx.Response(409, json={"detail": "already has a request in progress"})
        busy.add(sid)
        await asyncio.sleep(busy_for_s)
        busy.discard(sid)
        return httpx.Response(200, json={
            "response": "ok", "model": "m:1b", "latency_ms": 30.0, "completion_tokens": 5, "session_id": sid,
            "routing": {"classify_ms": 4.0, "session_routing": "first-turn", "effective_domain": "coding",
                        "complexity": "low"}})
    return handler, seen


def level(users, requests, mode):
    handler, seen = fake_gateway()

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            return await load_test.run_level(http, "http://gw/api/generate", PROMPTS, users, requests, mode, 0)
    return asyncio.run(go()), seen


def test_own_conversations_continue_and_never_collide():
    lvl, seen = level(users=2, requests=2, mode="own")
    assert [r.status for r in lvl.results] == [200] * 4
    first, second = seen[:2], seen[2:]
    assert all("session_id" not in b for b in first)              # new conversations
    assert all(b["session_id"].startswith("new-") for b in second)  # then continued
    s = load_test.summarize(lvl)
    assert (s["ok"], s["errors"], s["models"]) == (4, {}, {"m:1b": 4})
    assert s["generation_p50_ms"] == 30.0 and s["wait_p50_ms"] > 0


def test_a_shared_conversation_gets_409s():
    lvl, _ = level(users=3, requests=1, mode="same")
    assert sorted(r.status for r in lvl.results) == [200, 409, 409]
    assert load_test.summarize(lvl)["errors"] == {409: 2}


def test_prompts_go_round_robin_without_repeats_inside_a_round():
    _, seen = level(users=3, requests=1, mode="fresh")
    assert sorted(b["prompt"] for b in seen) == PROMPTS


def test_percentiles_are_nearest_rank():
    values = list(range(1, 21))
    assert (load_test.pct(values, 50), load_test.pct(values, 95), load_test.pct([7], 95)) == (10, 19, 7)
    assert load_test.pct([], 50) is None
