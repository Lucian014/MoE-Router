"""Ollama's own /api/embed, for the evaluation scripts (the router uses any OpenAI-compatible
/embeddings: shared/memory/embedding.py)."""
import httpx

from shared.config import DEFAULT_EMBEDDING_MODEL
from shared.memory.embedding import EmbeddingClient, with_latest_tag


def model_is_listed(tags: dict, model: str) -> bool:
    """True if `model` is in an Ollama /api/tags response."""
    names = {m.get("name") for m in tags.get("models", [])}
    return model in names or with_latest_tag(model) in names


class OllamaEmbeddingClient(EmbeddingClient):
    """Ollama /api/embed, one call per batch. truncate=False: a text longer than the model's
    context is an error, not silently cut at the end (callers size their inputs: chunks are
    ~400 tokens, the dense query at most 512)."""

    def __init__(self, host: str, model: str = DEFAULT_EMBEDDING_MODEL, keep_alive: str | None = None,
                 transport: httpx.AsyncBaseTransport | None = None, timeout: float = 120.0):
        self.host, self.model, self.keep_alive = host, model, keep_alive
        self._transport, self._timeout = transport, timeout

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        body = {"model": self.model, "input": texts, "truncate": False}
        if self.keep_alive:
            body["keep_alive"] = self.keep_alive
        async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as client:
            response = await client.post(f"{self.host}/api/embed", json=body)
            response.raise_for_status()
            vectors = response.json().get("embeddings") or []
        if len(vectors) != len(texts):
            raise RuntimeError(f"{self.model}: asked for {len(texts)} embeddings, got {len(vectors)}")
        return vectors

    async def health(self) -> None:
        async with httpx.AsyncClient(timeout=5.0, transport=self._transport) as client:
            response = await client.get(f"{self.host}/api/tags")
            response.raise_for_status()
        if not model_is_listed(response.json(), self.model):
            raise RuntimeError(f"embedding model '{self.model}' is not pulled on {self.host}")
