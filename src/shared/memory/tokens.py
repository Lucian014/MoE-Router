"""Token counts with one reference tokenizer (Qwen2.5): an estimate, since the pool's models tokenize differently.
Falls back to a conservative characters-per-token estimate when the tokenizer can't be loaded."""
import math
import os
from functools import lru_cache

REFERENCE_TOKENIZER = "Qwen/Qwen2.5-0.5B-Instruct"

# measured ~3.4 chars/token (Romanian prose), ~4 (code): 3 overestimates, the safe side for a budget
_CHARS_PER_TOKEN_FALLBACK = 3.0

# chat-template role markers and separators per message
MESSAGE_OVERHEAD_TOKENS = 4


@lru_cache(maxsize=1)
def _tokenizer():
    try:
        from tokenizers import Tokenizer

        # the image ships the file and runs offline
        path = os.environ.get("TOKENIZER_FILE")
        if path and os.path.exists(path):
            return Tokenizer.from_file(path)
        return Tokenizer.from_pretrained(REFERENCE_TOKENIZER)
    except Exception as e:
        print(f"[warn] reference tokenizer unavailable ({type(e).__name__}: {e}); "
              f"estimating {_CHARS_PER_TOKEN_FALLBACK} characters per token")
        return None


def count_tokens(text: str) -> int:
    if not text:
        return 0
    tok = _tokenizer()
    if tok is None:
        return math.ceil(len(text) / _CHARS_PER_TOKEN_FALLBACK)
    return len(tok.encode(text, add_special_tokens=False).ids)


if __name__ == "__main__":      # image builds: python tokens.py <dir> -> <dir>/tokenizer.json
    import sys

    from huggingface_hub import hf_hub_download

    hf_hub_download(REFERENCE_TOKENIZER, "tokenizer.json", local_dir=sys.argv[1])
