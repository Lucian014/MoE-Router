"""Turn header (what a turn was about, prefixed to its chunks) and dense query, both from the prompt's prose:
question sentences first, then from the end, within a token cap. A prompt with no prose uses its last tokens
(a traceback's exception is at the end; Ollama would truncate the end instead)."""
import re
from collections.abc import Callable

from shared.config import DENSE_QUERY_MAX_TOKENS
from shared.memory.segment import segment
from shared.memory.tokens import count_tokens

HEADER_MAX_TOKENS = 150

Count = Callable[[str], int]

_SENTENCE = re.compile(r"[^.!?…\n]+(?:[.!?…]+|\n|$)")


def prose_of(text: str) -> str:
    """The prompt without its code, logs, formulas and tables, whitespace collapsed."""
    prose = " ".join(s.text for s in segment(text) if s.kind in ("prose", "list"))
    return " ".join(prose.split())


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.findall(text) if s.strip()]


def select_sentences(prose: str, max_tokens: int, count: Count = count_tokens) -> str:
    if count(prose) <= max_tokens:
        return prose
    sents = sentences(prose)
    order = [i for i, s in enumerate(sents) if "?" in s]
    order += [i for i in reversed(range(len(sents))) if i not in order]
    chosen: set[int] = set()
    for i in order:
        candidate = " ".join(sents[j] for j in sorted(chosen | {i}))
        if count(candidate) <= max_tokens:
            chosen.add(i)
    if not chosen and sents:                 # one huge sentence: keep its end
        return tail_tokens(sents[order[0]], max_tokens, count)
    return " ".join(sents[j] for j in sorted(chosen))


def extract_question(user_content: str, assistant_content: str,
                     count: Count = count_tokens) -> tuple[str, bool]:
    """(header, from_answer): from the prompt's prose, else the answer's first sentence."""
    prose = prose_of(user_content)
    if prose:
        return select_sentences(prose, HEADER_MAX_TOKENS, count), False
    answer = sentences(prose_of(assistant_content))
    return (select_sentences(answer[0], HEADER_MAX_TOKENS, count) if answer else ""), True


def build_dense_query(prompt: str, max_tokens: int = DENSE_QUERY_MAX_TOKENS,
                      count: Count = count_tokens) -> str:
    prose = prose_of(prompt)
    if prose:
        return select_sentences(prose, HEADER_MAX_TOKENS, count)
    return tail_tokens(prompt.strip(), max_tokens, count)


def tail_tokens(text: str, max_tokens: int, count: Count = count_tokens) -> str:
    """The longest suffix of `text` within max_tokens, starting at a line or word boundary."""
    if count(text) <= max_tokens:
        return text
    lo, hi = 0, len(text)
    while lo < hi:                           # smallest start index that fits
        mid = (lo + hi) // 2
        if count(text[mid:]) <= max_tokens:
            hi = mid
        else:
            lo = mid + 1
    newline = text.find("\n", lo)
    if 0 <= newline < lo + 200:
        return text[newline + 1:]
    space = text.find(" ", lo)
    return text[space + 1:] if 0 <= space < lo + 50 else text[lo:]
