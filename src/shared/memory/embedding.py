"""Embedding clients. Changing the model means reindexing: each chunk row records its embedding_model."""
from abc import ABC, abstractmethod

import httpx

from shared.config import DEFAULT_EMBEDDING_MODEL, EMBEDDING_DIM
from shared.tls import ssl_context


def with_latest_tag(model_id: str) -> str:
    """Ollama lists a model pulled without a tag as '<name>:latest'."""
    return model_id if ":" in model_id else f"{model_id}:latest"


class EmbeddingClient(ABC):
    model: str

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """One vector per text, in order."""
        raise NotImplementedError

    @abstractmethod
    async def health(self) -> None:
        """Raise (with the reason) unless the server is up and serves the model."""
        raise NotImplementedError


class OpenAIEmbeddingClient(EmbeddingClient):
    """OpenAI-compatible POST {url}/embeddings (`url` ends in /v1). Vectors not of length `dim` (the
    chunks.embedding column) raise here rather than as a failed INSERT later."""

    def __init__(self, url: str, model: str = DEFAULT_EMBEDDING_MODEL, api_key: str | None = None,
                 dim: int | None = EMBEDDING_DIM, transport: httpx.AsyncBaseTransport | None = None,
                 timeout: float = 60.0):
        self.url, self.model, self.dim = url.rstrip("/"), model, dim
        headers = {"authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(timeout=timeout, transport=transport, headers=headers,
                                         verify=ssl_context())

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
