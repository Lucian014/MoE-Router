"""
Load test through the gateway (docs/roadmap.md 5): N simulated users at once, each sending its
prompts one after another (closed loop: the next one after the reply), for every N in --users.

Measures, per level: throughput, client latency p50 / p95, how much of it was generation (the
worker's latency_ms) and how much was waiting + overhead (queues, routing, RAG, network), errors
by HTTP status. Run it before and after a change (prefetch, OLLAMA_NUM_PARALLEL, replicas) with
the same prompts and compare the reports.

    python scripts/load_test/load_test.py --users 1 2 4 8 --requests 3
    python scripts/load_test/load_test.py --gateway http://localhost:8000 --users 4 --fresh
    python scripts/load_test/load_test.py --users 4 --requests 1 --same-conversation   # expect 409s

Conversations:
  default              every user has its own conversation (realistic chat; its history grows)
  --fresh              a new conversation for every request (no history, no RAG)
  --same-conversation  all users of a level share one conversation: every prompt sent while another
                       one is being answered gets 409 (one request at a time per conversation)

The models load on first use: --warmup K sends K requests first (not measured), e.g. one per
prompt, so that the first level doesn't pay for the cold starts. The conversations it creates stay
in the database. Writes scripts/load_test/results/<timestamp>/{requests.jsonl, summary.json, report.md}.
"""
import argparse
import asyncio
import datetime
import json
import math
import statistics
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent


@dataclass
class Result:
    users: int                      # the level
    user: int
    seq: int
    status: int                     # HTTP status; 0 = no HTTP reply (connection error, client timeout)
    client_ms: float
    started_s: float                # since the level started
    model: str | None = None
    generation_ms: float | None = None          # the worker's latency_ms
    classify_ms: float | None = None
    completion_tokens: int | None = None
    session_routing: str | None = None
    domain: str | None = None
    complexity: str | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == 200

    @property
    def wait_ms(self) -> float | None:
        """Everything that is not generation: queues, routing (classifiers, RAG), network."""
        return None if self.generation_ms is None else max(self.client_ms - self.generation_ms, 0.0)


@dataclass
class Level:
    users: int
    wall_s: float
    results: list[Result] = field(default_factory=list)


def load_prompts(path: Path) -> list[str]:
    prompts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    prompts = [p for p in prompts if p and not p.startswith("#")]
    if not prompts:
        raise SystemExit(f"no prompts in {path}")
    return prompts


async def send(http: httpx.AsyncClient, url: str, prompt: str, session_id: str | None) -> tuple[int, dict, float]:
    body = {"prompt": prompt}
    if session_id:
        body["session_id"] = session_id
    t = time.perf_counter()
    try:
        r = await http.post(url, json=body)
        ms = (time.perf_counter() - t) * 1000
        try:
            data = r.json()
        except ValueError:
            data = {"detail": r.text[:200]}
        return r.status_code, data, ms
    except httpx.HTTPError as e:
        return 0, {"detail": f"{type(e).__name__}: {e}"}, (time.perf_counter() - t) * 1000


def to_result(users, user, seq, started_s, status, data, ms) -> Result:
    res = Result(users=users, user=user, seq=seq, status=status, client_ms=round(ms, 1), started_s=round(started_s, 3))
    if status == 200:
        routing = data.get("routing") or {}
        res.model = data.get("model")
        res.generation_ms = data.get("latency_ms")
        res.completion_tokens = data.get("completion_tokens")
        res.classify_ms = routing.get("classify_ms")
        res.session_routing = routing.get("session_routing")
        res.domain = routing.get("effective_domain")
        res.complexity = routing.get("complexity")
    else:
        res.error = str(data.get("detail", data))[:300]
    return res


async def run_level(http, url, prompts, users, requests, mode, think) -> Level:
    shared = str(uuid.uuid4()) if mode == "same" else None
    t0 = time.perf_counter()

    async def user(i: int) -> list[Result]:
        session_id = shared
        out = []
        for seq in range(requests):
            prompt = prompts[(i + seq * users) % len(prompts)]
            started = time.perf_counter() - t0
            status, data, ms = await send(http, url, prompt, session_id)
            if mode == "own" and status == 200:
                session_id = data.get("session_id", session_id)      # continue the conversation
            out.append(to_result(users, i, seq, started, status, data, ms))
            if think:
                await asyncio.sleep(think)
        return out

    per_user = await asyncio.gather(*(user(i) for i in range(users)))
    level = Level(users=users, wall_s=time.perf_counter() - t0)
    level.results = sorted((r for rs in per_user for r in rs), key=lambda r: r.started_s)
    return level


# ------------------------------------------------------------------ the report
def pct(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile; None for no values."""
    if not values:
        return None
    s = sorted(values)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]


def summarize(level: Level) -> dict:
    ok = [r for r in level.results if r.ok]
    client = [r.client_ms for r in ok]
    gen = [r.generation_ms for r in ok if r.generation_ms is not None]
    wait = [r.wait_ms for r in ok if r.wait_ms is not None]
    tokens = sum(r.completion_tokens or 0 for r in ok)
    return {
        "users": level.users,
        "requests": len(level.results),
        "ok": len(ok),
        "errors": dict(Counter(r.status for r in level.results if not r.ok)),
        "wall_s": round(level.wall_s, 1),
        "throughput_per_min": round(len(ok) / level.wall_s * 60, 2) if level.wall_s else None,
        "client_p50_ms": pct(client, 50), "client_p95_ms": pct(client, 95), "client_max_ms": max(client, default=None),
        "generation_p50_ms": pct(gen, 50), "generation_p95_ms": pct(gen, 95),
        "wait_p50_ms": pct(wait, 50), "wait_p95_ms": pct(wait, 95),
        "completion_tokens_per_s": round(tokens / level.wall_s, 2) if level.wall_s else None,
        "models": dict(Counter(r.model for r in ok)),
        "mean_classify_ms": round(statistics.mean(c), 1) if (c := [r.classify_ms for r in ok if r.classify_ms]) else None,
    }


def _s(ms) -> str:
    return "-" if ms is None else f"{ms / 1000:.1f}"


def report(summaries: list[dict], args) -> str:
    lines = [
        f"# Load test {datetime.datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"Gateway `{args.gateway}`, {args.requests} request(s) per user, conversations: {args.mode_name}, "
        f"think time {args.think:g}s, prompts `{args.prompts}`.",
        "",
        "Times in seconds. *wait* = client latency − generation: queues, routing (classifiers, RAG), network.",
        "",
        "| users | ok / sent | errors | wall | req/min | client p50 | client p95 | generation p50 | wait p50 | wait p95 | tokens/s |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        errors = ", ".join(f"{k or 'no reply'}×{v}" for k, v in sorted(s["errors"].items())) or "-"
        lines.append(
            f"| {s['users']} | {s['ok']} / {s['requests']} | {errors} | {s['wall_s']:.0f} | {s['throughput_per_min']} | "
            f"{_s(s['client_p50_ms'])} | {_s(s['client_p95_ms'])} | {_s(s['generation_p50_ms'])} | "
            f"{_s(s['wait_p50_ms'])} | {_s(s['wait_p95_ms'])} | {s['completion_tokens_per_s']} |")
    lines += ["", "Models that answered, per level:", ""]
    for s in summaries:
        lines.append(f"- {s['users']} user(s): " + (", ".join(f"`{m}` ×{n}" for m, n in s["models"].items()) or "-"))
    return "\n".join(lines) + "\n"


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gateway", default="http://llm-router", help="gateway base URL (default: the ingress)")
    ap.add_argument("--users", type=int, nargs="+", default=[1, 2, 4], help="levels: simultaneous users")
    ap.add_argument("--requests", type=int, default=3, help="requests per user, one after another")
    ap.add_argument("--prompts", type=Path, default=HERE / "prompts.txt")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--fresh", action="store_true", help="a new conversation for every request")
    mode.add_argument("--same-conversation", action="store_true", help="all users share one conversation")
    ap.add_argument("--think", type=float, default=0.0, help="seconds a user waits before its next prompt")
    ap.add_argument("--warmup", type=int, default=0, help="requests sent first, not measured")
    ap.add_argument("--timeout", type=float, default=330.0, help="client timeout (> the gateway's 300 s)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    args.mode = "fresh" if args.fresh else "same" if args.same_conversation else "own"
    args.mode_name = {"own": "one per user", "fresh": "new for every request", "same": "one shared by all users"}[args.mode]
    if min(args.users) < 1 or args.requests < 1:
        raise SystemExit("--users and --requests must be >= 1")

    prompts = load_prompts(args.prompts)
    url = args.gateway.rstrip("/") + "/api/generate"
    out = args.out or HERE / "results" / f"{datetime.datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)

    limits = httpx.Limits(max_connections=max(args.users) + 1, max_keepalive_connections=max(args.users) + 1)
    async with httpx.AsyncClient(timeout=args.timeout, limits=limits) as http:
        for i in range(args.warmup):
            status, data, ms = await send(http, url, prompts[i % len(prompts)], None)
            print(f"warmup {i + 1}/{args.warmup}: {status} in {ms / 1000:.1f}s ({data.get('model', data.get('detail'))})")

        summaries = []
        with (out / "requests.jsonl").open("w", encoding="utf-8") as f:
            for users in args.users:
                print(f"--- {users} user(s) x {args.requests} request(s)")
                level = await run_level(http, url, prompts, users, args.requests, args.mode, args.think)
                for r in level.results:
                    f.write(json.dumps({**asdict(r), "wait_ms": r.wait_ms}, ensure_ascii=False) + "\n")
                    print(f"  user {r.user} #{r.seq}: {r.status} in {r.client_ms / 1000:.1f}s "
                          f"{r.model or r.error}")
                s = summarize(level)
                summaries.append(s)
                print(f"  => {s['ok']}/{s['requests']} ok, {s['throughput_per_min']} req/min, "
                      f"client p50 {_s(s['client_p50_ms'])}s / p95 {_s(s['client_p95_ms'])}s, "
                      f"wait p50 {_s(s['wait_p50_ms'])}s")

    (out / "summary.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    text = report(summaries, args)
    (out / "report.md").write_text(text, encoding="utf-8")
    print("\n" + text + f"\nWritten to {out}")


if __name__ == "__main__":
    asyncio.run(main())
