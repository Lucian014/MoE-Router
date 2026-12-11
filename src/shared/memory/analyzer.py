"""BM25 terms for indexing and search: lowercase, no diacritics, identifiers kept whole and split,
configurable Snowball stemmers. No stopword lists: corpus-wide IDF makes function words weigh ~nothing.
Changing any rule means bumping ANALYZER_VERSION (the stemmers are fingerprinted in version())."""
import hashlib
import re
import unicodedata
from collections.abc import Sequence
from functools import lru_cache

ANALYZER_VERSION = "2"

_LATEX_COMMAND = re.compile(r"\\[A-Za-z]+")
_TOKEN = re.compile(r"\w+(?:\.\w+)*")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def configured_stemmers() -> tuple[str, ...]:
    from shared.config import get_retrieval_settings

    return get_retrieval_settings().bm25_stemmer_list


@lru_cache(maxsize=8)
def _stemmers(languages: tuple[str, ...]):
    import snowballstemmer

    return tuple(snowballstemmer.stemmer(lang) for lang in languages)


def version(languages: Sequence[str] | None = None) -> str:
    """ANALYZER_VERSION plus a short fingerprint of the stemmers (stored in chunks.chunker_version)."""
    languages = tuple(languages) if languages is not None else configured_stemmers()
    digest = hashlib.sha1(",".join(languages).encode()).hexdigest()[:6]
    return f"a{ANALYZER_VERSION}-{digest}"


def strip_diacritics(text: str) -> str:
    # both the cedilla (ş ţ) and comma (ș ț) forms decompose to base letter + mark
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def analyze(text: str, languages: Sequence[str] | None = None) -> list[str]:
    """Terms of `text` in order, with repetitions (BM25 needs term frequencies).
    `languages`: Snowball stemmers to apply; default RAG_BM25_STEMMERS."""
    stemmers = _stemmers(tuple(languages) if languages is not None else configured_stemmers())
    text = strip_diacritics(_LATEX_COMMAND.sub(" ", text))
    terms: list[str] = []
    for token in _TOKEN.findall(text):
        for name in token.split("."):                     # jwt.decode -> jwt, decode
            if not name:
                continue
            lower = name.lower()
            parts = [p.lower() for p in re.split(r"_+", name) for p in _CAMEL.findall(p)]
            is_identifier = "_" in name or any(c.isdigit() for c in name) or len(parts) > 1
            if is_identifier:
                terms.append(lower)
                terms.extend(p for p in parts if p != lower)
            elif lower.isalpha():
                terms.extend(dict.fromkeys(s.stemWord(lower) for s in stemmers) or (lower,))
            else:
                terms.append(lower)
    return [t for t in terms if t.strip("_")]
