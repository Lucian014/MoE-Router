"""Chunking a turn: segment, split what is too long, merge what is too small.
Changing any constant or rule here means bumping CHUNKER_VERSION, so chunks cut by different rules never mix."""
import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass

from shared.memory.analyzer import version as analyzer_version
from shared.memory.header import HEADER_MAX_TOKENS, prose_of
from shared.memory.segment import segment
from shared.memory.splitters import SPLITTERS
from shared.memory.tokens import count_tokens

CHUNKER_VERSION = "2"


def index_version() -> str:
    """chunks.chunker_version: "<chunker>+<analyzer>"; only the chunker part affects chunks and embeddings."""
    return f"{CHUNKER_VERSION}+{analyzer_version()}"


def same_chunks(stored_version: str) -> bool:
    """Chunks stored under `stored_version` are cut as the current chunker would (the analyzer may differ)."""
    return stored_version.split("+", 1)[0] == CHUNKER_VERSION


MIN_TOKENS = 50
MAX_TOKENS = 400          # a target, not a hard limit: merging and atomic blocks can go a little over

Count = Callable[[str], int]


@dataclass(frozen=True)
class ChunkDraft:
    source: str           # prompt | response
    kind: str             # prose | code | log | math | list | table
    lang: str | None
    ord: int              # position in the turn: prompt chunks first, then the answer's
    content: str
    tokens: int
    content_hash: str


def chunk_text(text: str, count: Count = count_tokens, keep_prose: bool = True) -> list[tuple[str, str | None, str]]:
    """(kind, lang, content) pieces of one text; keep_prose=False drops prose (when it serves as the header)."""
    pieces: list[tuple[str, str | None, str]] = []
    for seg in segment(text):
        if seg.kind == "prose" and not keep_prose:
            continue
        parts = [seg.text] if count(seg.text) <= MAX_TOKENS else SPLITTERS[seg.kind].split(seg, MAX_TOKENS, count)
        pieces.extend((seg.kind, seg.lang, p) for p in parts)
    return normalize(pieces, count)


def normalize(pieces: list[tuple[str, str | None, str]], count: Count) -> list[tuple[str, str | None, str]]:
    """Merge pieces under MIN_TOKENS into the next (the last into the previous). A merged piece takes the
    kind of its largest non-prose part, so "Here's the function:" joins its code as a code chunk."""
    groups: list[list[tuple[str, str | None, str]]] = []
    pending: list[tuple[str, str | None, str]] = []
    for p in pieces:
        pending.append(p)
        if count("".join(x[2] for x in pending)) >= MIN_TOKENS:
            groups.append(pending)
            pending = []
    if pending:
        if groups:
            groups[-1].extend(pending)
        else:
            groups.append(pending)
    return [_merge(g, count) for g in groups if "".join(x[2] for x in g).strip()]


def _merge(group: list[tuple[str, str | None, str]], count: Count) -> tuple[str, str | None, str]:
    non_prose = [p for p in group if p[0] != "prose"]
    main = max(non_prose, key=lambda p: count(p[2])) if non_prose else group[0]
    return main[0], main[1], "".join(p[2] for p in group)


def chunk_turn(user_content: str, assistant_content: str, count: Count = count_tokens) -> list[ChunkDraft]:
    """The answer always; the prompt's code/logs/formulas/tables; its prose only when longer than a header."""
    long_prose = count(prose_of(user_content)) > HEADER_MAX_TOKENS
    drafts = [("prompt", *p) for p in chunk_text(user_content, count, keep_prose=long_prose)]
    drafts += [("response", *p) for p in chunk_text(assistant_content, count)]
    return [
        ChunkDraft(source=source, kind=kind, lang=lang, ord=i, content=content,
                   tokens=max(1, count(content)), content_hash=content_hash(content))
        for i, (source, kind, lang, content) in enumerate(drafts)
    ]


def content_hash(content: str) -> str:
    """sha256 ignoring whitespace noise (trailing spaces, line endings, blank-line runs)."""
    lines = [line.rstrip() for line in content.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def embedding_input(header: str, content: str) -> str:
    return f"Question: {header}\n{content}" if header else content


def terms_input(header: str, content: str) -> str:
    return f"{header}\n{content}" if header else content
