"""Ranking a session's chunk candidates into the pool (pure, no I/O): dense + BM25 fused with RRF,
dedup keeping the newest version, similarity gate/floor, next-turn neighbours.
Ties go to the newer turn, then the earlier chunk."""
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

from shared.memory.presets import Preset

DEDUP_MODES = ("off", "hash", "near")
BM25_K1 = 1.2
BM25_B = 0.75


class Candidate(Protocol):
    id: int
    turn: int
    ord: int
    content_hash: str
    terms: list[str]
    distance: float | None    # pgvector cosine distance; None without dense search
    source: str               # prompt | response


@dataclass(frozen=True)
class TermStats:
    """Document frequencies over every indexed chunk (only the query's terms are needed)."""

    docs: int
    df: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class RankParams:
    candidates: int = 50          # per method, before fusion
    pool: int = 30                # after dedup
    rrf_k: int = 60
    dedup: str = "near"
    jaccard: float = 0.8          # "near" dedup threshold
    neighbor_turns: int = 0       # 0 = off
    neighbor_from_top: int = 3
    gate_similarity: float = 0.0  # 0 = off
    min_similarity: float = 0.0   # 0 = off

    def __post_init__(self):
        if self.dedup not in DEDUP_MODES:
            raise ValueError(f"dedup must be one of {DEDUP_MODES}, got {self.dedup!r}")


@dataclass(frozen=True)
class Ranked:
    candidate: Candidate
    score: float
    dense_rank: int | None = None     # 1-based, None = not in that method's top
    bm25_rank: int | None = None

    @property
    def id(self) -> int:
        return self.candidate.id

    @property
    def turn(self) -> int:
        return self.candidate.turn


def _newest_first(c: Candidate) -> tuple[int, int]:
    return -c.turn, c.ord


def bm25_scores(query_terms: Sequence[str], docs: Sequence[Sequence[str]],
                k1: float = BM25_K1, b: float = BM25_B, corpus: TermStats | None = None) -> list[float]:
    """Okapi BM25 per doc; each distinct query term counts once (a pasted traceback repeats words).
    With `corpus`, IDF comes from it (on one session's chunks, function words can look rare)."""
    n = len(docs)
    if not n or not query_terms:
        return [0.0] * n
    lengths = [len(d) for d in docs]
    avgdl = (sum(lengths) / n) or 1.0
    df = Counter(t for d in docs for t in set(d))
    query = [t for t in dict.fromkeys(query_terms) if t in df]
    total = max(corpus.docs, n) if corpus else n
    corpus_df = corpus.df if corpus else {}
    idf = {}
    for t in query:
        d = max(df[t], corpus_df.get(t, 0))
        idf[t] = math.log(1 + (total - d + 0.5) / (d + 0.5))
    scores = []
    for doc, length in zip(docs, lengths):
        tf = Counter(doc)
        s = 0.0
        for t in query:
            f = tf.get(t, 0)
            if f:
                s += idf[t] * f * (k1 + 1) / (f + k1 * (1 - b + b * length / avgdl))
        scores.append(s)
    return scores


def dense_order(candidates: Sequence[Candidate]) -> list[Candidate]:
    return sorted((c for c in candidates if c.distance is not None),
                  key=lambda c: (c.distance, *_newest_first(c)))


def bm25_order(candidates: Sequence[Candidate], query_terms: Sequence[str],
               corpus: TermStats | None = None) -> list[Candidate]:
    scores = bm25_scores(query_terms, [c.terms for c in candidates], corpus=corpus)
    scored = [(s, c) for s, c in zip(scores, candidates) if s > 0]
    return [c for s, c in sorted(scored, key=lambda x: (-x[0], *_newest_first(x[1])))]


def rank(candidates: Sequence[Candidate], query_terms: Sequence[str], preset: Preset,
         params: RankParams = RankParams(), corpus: TermStats | None = None) -> list[Ranked]:
    """The pool, best first. `corpus`: BM25 document frequencies over every indexed chunk (else the session's)."""
    lists: dict[str, list[Candidate]] = {}
    if preset.dense:
        lists["dense"] = dense_order(candidates)[:params.candidates]
    if preset.bm25:
        lists["bm25"] = bm25_order(candidates, query_terms, corpus)[:params.candidates]

    by_id: dict[int, Candidate] = {}
    score: dict[int, float] = {}
    ranks: dict[str, dict[int, int]] = {}
    for method, ordered in lists.items():
        ranks[method] = {}
        for r, c in enumerate(ordered, start=1):
            by_id[c.id] = c
            score[c.id] = score.get(c.id, 0.0) + 1.0 / (params.rrf_k + r)
            ranks[method][c.id] = r
    fused = sorted(by_id.values(), key=lambda c: (-score[c.id], *_newest_first(c)))
    ranked = [Ranked(c, score[c.id], ranks.get("dense", {}).get(c.id), ranks.get("bm25", {}).get(c.id))
              for c in fused]
    pool = deduplicate(ranked, params.dedup, params.jaccard)[:params.pool]
    pool = relevant(pool, candidates, params.gate_similarity, params.min_similarity)
    return add_neighbors(pool, candidates, params.neighbor_turns, params.neighbor_from_top)


def similarity(c: Candidate) -> float | None:
    return None if c.distance is None else 1.0 - c.distance


def relevant(pool: Sequence[Ranked], candidates: Sequence[Candidate], gate: float = 0.0,
             floor: float = 0.0) -> list[Ranked]:
    """Gate: nothing if even the closest chunk is below `gate` (dense only: BM25/RRF scores aren't absolute).
    Floor: each chunk at least `floor`; neighbours are added later, so they're exempt. No-op without dense."""
    sims = [s for c in candidates if (s := similarity(c)) is not None]
    if not sims:
        return list(pool)
    if gate > 0 and max(sims) < gate:
        return []
    if floor > 0:
        return [r for r in pool if (s := similarity(r.candidate)) is None or s >= floor]
    return list(pool)


def add_neighbors(pool: Sequence[Ranked], candidates: Sequence[Candidate], turns: int = 1,
                  from_top: int = 3) -> list[Ranked]:
    """Multi-hop: after each of the first `from_top` chunks, the first answer chunk (else prompt chunk) of each of
    its next `turns` turns, scored like the chunk that brought it ("why did X fail?" is answered after X).
    A chunk already placed keeps its first position."""
    if turns <= 0 or not pool:
        return list(pool)
    by_turn: dict[int, list[Candidate]] = defaultdict(list)
    for c in candidates:
        by_turn[c.turn].append(c)

    def answer_start(turn: int) -> Candidate | None:
        chunks = by_turn.get(turn)
        return min(chunks, key=lambda c: (c.source != "response", c.ord)) if chunks else None

    out: list[Ranked] = []
    placed: set[int] = set()
    for i, r in enumerate(pool):
        if r.id in placed:
            continue
        out.append(r)
        placed.add(r.id)
        if i >= from_top:
            continue
        for d in range(1, turns + 1):
            n = answer_start(r.turn + d)
            if n is not None and n.id not in placed:
                out.append(Ranked(n, r.score))
                placed.add(n.id)
    return out


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def deduplicate(ranked: Sequence[Ranked], mode: str = "near", threshold: float = 0.8) -> list[Ranked]:
    """Best first; a duplicate replaces the kept one if newer (taking its position and score), else is dropped,
    so an old version of rewritten code never wins. "near" compares across turns only (one turn's chunks share its header)."""
    if mode == "off":
        return list(ranked)
    kept: list[Ranked] = []
    term_sets: list[set[str]] = []
    for r in ranked:
        terms = set(r.candidate.terms)
        dup = next((i for i, k in enumerate(kept)
                    if k.candidate.content_hash == r.candidate.content_hash
                    or (mode == "near" and k.turn != r.turn and jaccard(term_sets[i], terms) >= threshold)),
                   None)
        if dup is None:
            kept.append(r)
            term_sets.append(terms)
        elif (r.candidate.turn, -r.candidate.ord) > (kept[dup].candidate.turn, -kept[dup].candidate.ord):
            kept[dup] = replace(r, score=kept[dup].score)
            term_sets[dup] = terms
    return kept
