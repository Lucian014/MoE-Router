"""RAG variants as presets of which retrieval methods run: V0 recent turns only, V1 dense, V2 dense + BM25 (RRF)."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Preset:
    name: str
    dense: bool = False
    bm25: bool = False

    @property
    def retrieves(self) -> bool:
        return self.dense or self.bm25


PRESETS: dict[str, Preset] = {p.name: p for p in (
    Preset("V0"),
    Preset("V1", dense=True),
    Preset("V2", dense=True, bm25=True),
)}


def get_preset(name: str) -> Preset:
    try:
        return PRESETS[name]
    except KeyError:
        raise ValueError(f"unknown RAG variant {name!r} (known: {', '.join(PRESETS)})") from None
