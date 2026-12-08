"""Embedding clients (docs/rag-planv2.md 4.4). The indexer, the conversations and the evaluation
harness talk to this interface, so the model or the server can change without touching them.
Changing the model means reindexing: every chunk row records the embedding_model it was produced with.

    OpenAIEmbeddingClient   POST {url}/embeddings: vLLM, TEI, Ollama's /v1, ... (the router)
    OllamaEmbeddingClient   Ollama's own /api/embed (the evaluation scripts)
"""
from abc import ABC, abstractmethod

import httpx

from shared.config import DEFAULT_EMBEDDING_MODEL, EMBEDDING_DIM
from shared.utils import model_is_listed, with_latest_tag


class EmbeddingClient(ABC):
    model: str

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """One vector per text, in order."""
        raise NotImplementedError

    @abstractmethod
    async def health(self) -> None:
        """Return if the server is up and has the model; raise (with the reason) otherwise."""
        raise NotImplementedError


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


class OpenAIEmbeddingClient(EmbeddingClient):
    """An OpenAI-compatible /embeddings endpoint. `url` ends in /v1, as in the registry. `dim`: the
    vectors must have this length (the chunks.embedding column); another model is an error here,
    not a failed INSERT later."""

    def __init__(self, url: str, model: str = DEFAULT_EMBEDDING_MODEL, api_key: str | None = None,
                 dim: int | None = EMBEDDING_DIM, transport: httpx.AsyncBaseTransport | None = None,
                 timeout: float = 60.0):
        self.url, self.model, self.dim = url.rstrip("/"), model, dim
        headers = {"authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(timeout=timeout, transport=transport, headers=headers)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = await self._client.post(f"{self.url}/embeddings", json={"model": self.model, "input": texts})
        response.raise_for_status()
        data = sorted(response.json().get("data") or [], key=lambda d: d.get("index", 0))
        vectors = [d["embedding"] for d in data]
        if len(vectors) != len(texts):
            raise RuntimeError(f"{self.model}: asked for {len(texts)} embeddings, got {len(vectors)}")
        if self.dim is not None and any(len(v) != self.dim for v in vectors):
            raise RuntimeError(f"{self.model} returns {len(vectors[0])} dimensions, the chunks table "
                               f"stores {self.dim}: use a {self.dim}-dimension model (or migrate and reindex)")
        return vectors

    async def health(self) -> None:
        response = await self._client.get(f"{self.url}/models")
        response.raise_for_status()
        served = {m.get("id") for m in response.json().get("data") or []}
        if self.model not in served and with_latest_tag(self.model) not in served:
            raise RuntimeError(f"embedding model '{self.model}' is not served by {self.url} "
                               f"(it serves {sorted(s for s in served if s)})")

    async def close(self) -> None:
        await self._client.aclose()
