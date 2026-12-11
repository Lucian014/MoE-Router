"""The evaluation harness (research/rag_eval/): the dataset is valid, gold quotes map to chunks, and the
harness runs end to end with a fake embedding model (no Ollama)."""
import asyncio
import hashlib
import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rag_eval"))

from dataset import Gold, Turn, check, gold_ords, load_dataset  # noqa: E402
from harness import (  # noqa: E402
    CachedEmbedder,
    ModelProfile,
    ablation_configs,
    evaluate,
    index_sessions,
    main_configs,
)
from ollama_embedding import OllamaEmbeddingClient, model_is_listed  # noqa: E402
from report import write_report  # noqa: E402

from shared.memory.analyzer import analyze  # noqa: E402
from shared.memory.chunking import chunk_turn  # noqa: E402

SESSIONS = load_dataset()


class BagOfWordsEmbedder:
    """Deterministic stand-in for bge-m3: hashed bag of terms, so related texts are close."""
    model = "bag-of-words"

    def __init__(self):
        self.calls = 0

    async def embed(self, texts):
        self.calls += len(texts)
        out = []
        for t in texts:
            v = [0.0] * 256
            for term in analyze(t):
                v[int(hashlib.md5(term.encode()).hexdigest(), 16) % 256] += 1.0
            out.append(v)
        return out


@pytest.mark.parametrize("session", SESSIONS, ids=[s.id for s in SESSIONS])
def test_dataset_is_valid(session):
    assert check(session) == []
    assert session.questions


def test_gold_maps_to_the_overlapping_chunks():
    answer = "Intro paragraph.\n\n```python\ndef f():\n    return 1\n```\n\nClosing words."
    turn = Turn("short question?", answer)
    drafts = chunk_turn(turn.user, turn.assistant)
    ords = gold_ords(turn, drafts, Gold(1, "return 1"))
    assert ords and all("return 1" in drafts[o].content for o in ords)
    assert gold_ords(turn, drafts, Gold(1, "not there")) == []


def test_harness_runs_end_to_end(tmp_path):
    sessions = [s for s in SESSIONS if s.id.startswith(("s01", "s03"))]
    fake = BagOfWordsEmbedder()
    embedder = CachedEmbedder(fake, cache_dir=tmp_path)
    models = [ModelProfile("small", 4096, 512), ModelProfile("large", 32768, 2048)]
    configs = main_configs([5, 10]) + ablation_configs()

    async def go():
        indexed = await index_sessions(sessions, embedder, ("header", "plain"))
        return indexed, await evaluate(indexed, configs, models, embedder)
    indexed, rows = asyncio.run(go())

    questions = sum(len(s.questions) for s in sessions)
    assert len(rows) == questions * len(configs)
    assert all(ids for s in indexed for ids in s.gold_ids.values())       # every gold maps to a chunk
    v0 = [r for r in rows if r["config"] == "V0"]
    assert all(r["retrieval"] is None and r["context"]["small"]["fragments"] == 0 for r in v0)
    v2 = [r for r in rows if r["config"] == "V2@10"]
    assert all(0 <= r["retrieval"]["rr"] <= 1 for r in v2)
    assert any(r["context"]["small"]["via"] == "fragment" for r in v2)

    # a second run embeds nothing new: everything is in the cache
    before = fake.calls
    asyncio.run(index_sessions(sessions, CachedEmbedder(fake, cache_dir=tmp_path), ("header", "plain")))
    assert fake.calls == before

    meta = {"sessions": 2, "turns": 24, "questions": questions, "chunks": 1, "chunker_version": "1",
            "embedding_model": "bag-of-words", "models": [m.__dict__ for m in models]}
    text = write_report(rows, meta, tmp_path / "report.md")
    assert "| V2@10 |" in text and "## Ablations" in text


# ------------------------------------------------------------------ judge_retrieval.py (no network)
def test_parse_grades_tolerates_thinking_fences_and_prose():
    from judge_retrieval import parse_grades
    reply = ('<think>maybe {"grades": [{"id": 1, "grade": 0}]}</think>\nSure:\n```json\n'
             '{"grades": [{"id": 1, "grade": 2, "reason": "the budget"}, {"id": "2", "grade": 1}, '
             '{"id": 3, "grade": 7}, {"grade": 2}]}\n```')
    assert parse_grades(reply) == {1: (2, "the budget"), 2: (1, "")}
    assert parse_grades("no json at all") == {}


def test_ndcg():
    from judge_retrieval import ndcg
    # dcg([2, 0, 1]) = 3/1 + 0 + 1/2 = 3.5, ideal dcg([2, 1, 0]) = 3 + 1/log2(3) = 3.631
    assert ndcg([2, 0, 1], [2, 1, 0], 3) == pytest.approx(0.9639, abs=1e-3)
    assert ndcg([2, 1], [2, 1], 2) == 1.0
    assert ndcg([0, 0], [0, 0], 2) == 0.0


def test_judge_retrieval_end_to_end(tmp_path):
    import re

    from judge_retrieval import GradeCache, judge_retrieval
    from judge_retrieval import write_report as write_judge_report
    sessions = [s for s in SESSIONS if s.id.startswith(("s01", "s03"))]
    embedder = CachedEmbedder(BagOfWordsEmbedder(), cache_dir=tmp_path)
    calls = []

    async def fake_judge(prompt):                    # grades every excerpt 1, the first one 2
        calls.append(prompt)
        ids = [int(i) for i in re.findall(r"^\[id (\d+)\]", prompt, re.M)]
        return json.dumps({"grades": [{"id": i, "grade": 2 if i == 1 else 1, "reason": "x"} for i in ids]})

    async def go():
        indexed = await index_sessions(sessions, embedder)
        return await judge_retrieval(indexed, main_configs([5, 10]), embedder, fake_judge,
                                     GradeCache("fake", cache_dir=tmp_path), batch=4)
    metrics, judged = asyncio.run(go())

    questions = sum(len(s.questions) for s in sessions)
    assert len(metrics) == questions * 4                   # V1@5, V1@10, V2@5, V2@10: V0 is skipped
    assert all(m["unjudged"] == 0 for m in metrics)
    assert all(m["judge_hit"] for m in metrics if m["config"].endswith("@10"))
    assert any(j["gold"] for j in judged)

    # a second run asks the judge nothing: every grade is cached
    before = len(calls)
    asyncio.run(go())
    assert len(calls) == before

    text = write_judge_report(metrics, judged, {"sessions": 2, "questions": questions, "judged": len(judged),
                                                "judge_model": "fake"}, tmp_path / "report.md")
    assert "| V2@10 |" in text and "## Judge vs gold labels" in text


# ------------------------------------------------------------------ ollama_embedding.py
def test_ollama_embedding_client_batches_and_checks_the_count():
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2]] * len(body["input"])})

    client = OllamaEmbeddingClient("http://ollama:11434", transport=httpx.MockTransport(handler))
    assert asyncio.run(client.embed(["a", "b"])) == [[0.1, 0.2], [0.1, 0.2]]
    assert seen == [{"model": "bge-m3", "input": ["a", "b"], "truncate": False}]
    assert asyncio.run(client.embed([])) == []

    broken = OllamaEmbeddingClient("http://o", transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"embeddings": [[0.1]]})))
    with pytest.raises(RuntimeError, match="asked for 2"):
        asyncio.run(broken.embed(["a", "b"]))


def test_embedding_health_needs_the_model_pulled():
    def tags(models):
        return httpx.MockTransport(lambda request: httpx.Response(200, json={"models": [{"name": m} for m in models]}))

    asyncio.run(OllamaEmbeddingClient("http://o", "bge-m3", transport=tags(["bge-m3:latest"])).health())
    with pytest.raises(RuntimeError, match="not pulled"):
        asyncio.run(OllamaEmbeddingClient("http://o", "bge-m3", transport=tags(["gemma3:1b"])).health())


@pytest.mark.parametrize("model, names, expected", [
    ("gemma3:1b", ["gemma3:1b", "qwen2.5:3b"], True),
    ("gemma3:4b", ["gemma3:1b"], False),
    ("llama3", ["llama3:latest"], True),           # pulled without a tag
    ("llama3:8b", ["llama3:latest"], False),
])
def test_ollama_model_is_listed(model, names, expected):
    assert model_is_listed({"models": [{"name": n} for n in names]}, model) is expected


def test_ollama_model_is_listed_empty_response():
    assert model_is_listed({}, "gemma3:1b") is False
