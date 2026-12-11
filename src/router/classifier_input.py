"""What a classifier is given when a prompt exceeds its ~250-token window (Laya silently keeps the start).
`edges` (default): a short first/last paragraph, usually the request, + the start of the rest (domain accuracy
on long prompts 81% -> 97%); `raw`: the prompt as is. Shapes only, no word lists."""
from collections.abc import Callable

EDGE_MAX_TOKENS = 60                   # a paragraph this short at either end is taken as the request
GAP = "\n[…]\n"

Count = Callable[[str], int]


def paragraphs(text: str) -> list[str]:
    """Blocks of text separated by blank lines."""
    out, current = [], []
    for line in text.splitlines():
        if line.strip():
            current.append(line)
        elif current:
            out.append("\n".join(current))
            current = []
    if current:
        out.append("\n".join(current))
    return out


def head(text: str, budget: int, count: Count) -> str:
    """The longest prefix within `budget` tokens (cut on characters, so no re-decoded token text)."""
    if count(text) <= budget:
        return text
    lo, hi = 0, len(text)
    while lo < hi:                           # largest end index that fits
        mid = (lo + hi + 1) // 2
        if count(text[:mid]) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]


def tail(text: str, budget: int, count: Count) -> str:
    """The longest suffix within `budget` tokens."""
    if count(text) <= budget:
        return text
    lo, hi = 0, len(text)
    while lo < hi:                           # smallest start index that fits
        mid = (lo + hi) // 2
        if count(text[mid:]) <= budget:
            hi = mid
        else:
            lo = mid + 1
    return text[lo:]


def head_tail(text: str, budget: int, count: Count) -> str:
    if count(text) <= budget:
        return text
    half = max(1, (budget - count(GAP)) // 2)
    return head(text, half, count) + GAP + tail(text, half, count)


def edges(text: str, budget: int, count: Count, edge_max: int = EDGE_MAX_TOKENS) -> str:
    """A short first and/or last paragraph + the start of what is between; head_tail if neither end is short."""
    if count(text) <= budget:
        return text
    paras = paragraphs(text)
    if len(paras) < 2:
        return head_tail(text, budget, count)
    request, body = [], paras
    if count(paras[0]) <= edge_max:
        request.append(paras[0])
        body = body[1:]
    if count(paras[-1]) <= edge_max and len(body) > 1:
        request.append(paras[-1])
        body = body[:-1]
    if not request:
        return head_tail(text, budget, count)
    asked = "\n\n".join(request)
    room = budget - count(asked + "\n\n")
    if room <= 0:
        return asked
    return asked + "\n\n" + head("\n\n".join(body), room, count)


def classifier_text(prompt: str, budget: int, count: Count, strategy: str = "edges") -> tuple[str, str]:
    """(text, how): "full" (fits), "edges" (shaped here) or "cut" (given raw: Laya keeps its start)."""
    if count(prompt) <= budget:
        return prompt, "full"
    if strategy == "raw":
        return prompt, "cut"
    return edges(prompt, budget, count), "edges"
