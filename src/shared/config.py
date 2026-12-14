"""Settings of the classifiers, memory and Postgres, from env vars or .env (env vars win).
The getters are lazy: a process only validates the settings it uses (without memory, no POSTGRES_USER needed)."""
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

if TYPE_CHECKING:
    from sqlalchemy.engine import URL

# defaults shared with the DB schema, the memory library and the eval scripts: import, don't repeat
DEFAULT_CONTEXT_WINDOW = 4096
DEFAULT_MAX_OUTPUT_TOKENS = 512
DEFAULT_EMBEDDING_MODEL = "bge-m3"
EMBEDDING_DIM = 1024                    # tied to bge-m3: the chunks.embedding column
DENSE_QUERY_MAX_TOKENS = 512            # prompts with no prose: their last N tokens
# checkpoint folder names under CHECKPOINT_DIR and HF repo names
HF_NAMESPACE = "Lucian04"
DOMAIN_CHECKPOINT_NAME = "laya-domain-v4"
COMPLEXITY_CHECKPOINT_NAME = "laya-complexity-v2"
# pinned commits: a new classifier version = a new pin (and a new image)
DOMAIN_REVISION = "02250b3903caf889024797b1837b81f16fdaaf6d"
COMPLEXITY_REVISION = "8e7e13af1ecb3a5298b4ef57bc05f5ad33c0bcbd"


class _Settings(BaseSettings):
    # one shared .env holds the keys of every class below
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


class PostgresSettings(_Settings):
    model_config = SettingsConfigDict(env_prefix="POSTGRES_")

    host: str = "postgres"
    port: int = 5432
    db: str = "moe_router"
    user: str
    password: SecretStr

    def _url(self, driver: str) -> "URL":
        # lazy: importing the settings must not need SQLAlchemy
        from sqlalchemy.engine import URL

        # URL.create escapes special characters in the password (@, /, :, ...)
        return URL.create(
            drivername=driver,
            username=self.user,
            password=self.password.get_secret_value(),
            host=self.host,
            port=self.port,
            database=self.db,
        )

    @property
    def async_url(self) -> "URL":      # asyncpg, used by the application
        return self._url("postgresql+asyncpg")

    @property
    def sync_url(self) -> "URL":       # psycopg2, used by Alembic
        return self._url("postgresql+psycopg2")


class MemorySettings(_Settings):
    """Embedding model and indexer; queries must be embedded with the same model as the chunks."""

    # any OpenAI-compatible server (vLLM, TEI, Ollama .../v1)
    embedding_url: str = Field("http://localhost:11434/v1", validation_alias="EMBEDDING_URL")
    embedding_model: str = Field(DEFAULT_EMBEDDING_MODEL, validation_alias="EMBEDDING_MODEL")
    embedding_api_key: SecretStr | None = Field(None, validation_alias="EMBEDDING_API_KEY")
    # tries per turn before it waits for `index --reindex`
    max_attempts: int = Field(3, ge=1, validation_alias="MEMORY_MAX_ATTEMPTS")


class TLSSettings(_Settings):
    # a CA added to the default ones for every outgoing HTTPS call (models, embeddings), e.g. OpenShift's
    # ingress CA for https://*.apps.<cluster> routes; SSL_CERT_FILE would replace the defaults instead
    extra_ca_file: str | None = Field(None, validation_alias="EXTRA_CA_FILE")


class LifecycleSettings(_Settings):
    # the readinessProbe is `test -f <ready_file>`
    ready_file: str = Field("/tmp/ready", validation_alias="READY_FILE")


class RouterSettings(_Settings):
    """When a conversation turn inherits the session's routing instead of its own."""
    short_prompt_max_words: int = Field(3, ge=0, validation_alias="SHORT_PROMPT_MAX_WORDS")
    domain_min_confidence: float = Field(0.5, ge=0, le=1, validation_alias="DOMAIN_MIN_CONFIDENCE")
    # top two domains closer than this: ambiguous
    domain_min_margin: float = Field(0.15, ge=0, le=1, validation_alias="DOMAIN_MIN_MARGIN")


class RetrievalSettings(_Settings):
    """Context assembly and retrieval."""

    # turns read per request
    recent_turns_max: int = Field(20, ge=1, validation_alias="RAG_RECENT_TURNS_MAX")
    # shares of the room left for history: whole turns when there are fragments / the last turn before it's cut
    recent_max_share: float = Field(0.6, gt=0, le=1, validation_alias="RAG_RECENT_MAX_SHARE")
    last_turn_max_share: float = Field(0.5, gt=0, le=1, validation_alias="RAG_LAST_TURN_MAX_SHARE")
    # share of the context window kept free for tokenizer differences
    context_margin: float = Field(0.1, ge=0, lt=1, validation_alias="RAG_CONTEXT_MARGIN")
    variant: str = Field("V2", validation_alias="RAG_VARIANT")
    top_k: int = Field(10, ge=0, validation_alias="RAG_TOP_K")
    pool: int = Field(30, ge=1, validation_alias="RAG_POOL")
    # per method, before fusion
    candidates: int = Field(50, ge=1, validation_alias="RAG_CANDIDATES")
    dedup: Literal["off", "hash", "near"] = Field("near", validation_alias="RAG_DEDUP")
    dedup_jaccard: float = Field(0.8, gt=0, le=1, validation_alias="RAG_DEDUP_JACCARD")
    # 0 = no cap
    max_chunks_per_turn: int = Field(0, ge=0, validation_alias="RAG_MAX_CHUNKS_PER_TURN")
    # each of the first neighbor_from_top pool chunks brings the first answer chunk of its next N turns; 0 = off
    neighbor_turns: int = Field(1, ge=0, validation_alias="RAG_NEIGHBOR_TURNS")
    neighbor_from_top: int = Field(3, ge=1, validation_alias="RAG_NEIGHBOR_FROM_TOP")
    # dense similarities; 0 = off. 0.46 is tuned for bge-m3 (research/rag_eval/threshold_eval.py)
    gate_similarity: float = Field(0.0, ge=0, le=1, validation_alias="RAG_GATE_SIMILARITY")
    min_similarity: float = Field(0.46, ge=0, le=1, validation_alias="RAG_MIN_SIMILARITY")
    dense_query_max_tokens: int = Field(DENSE_QUERY_MAX_TOKENS, ge=16, validation_alias="RAG_DENSE_QUERY_MAX_TOKENS")
    # comma-separated Snowball stemmers, all applied to every word (no language detection);
    # changing it means recomputing the stored terms (`moe-router index --reindex`)
    bm25_stemmers: str = Field("romanian,english", validation_alias="RAG_BM25_STEMMERS")

    @property
    def bm25_stemmer_list(self) -> tuple[str, ...]:
        return tuple(s.strip() for s in self.bm25_stemmers.split(",") if s.strip())

    @model_validator(mode="after")
    def _known_stemmers(self):
        import snowballstemmer

        unknown = set(self.bm25_stemmer_list) - set(snowballstemmer.algorithms())
        if unknown:
            raise ValueError(f"RAG_BM25_STEMMERS: unknown Snowball stemmers {sorted(unknown)}; "
                             f"available: {', '.join(snowballstemmer.algorithms())}")
        return self

    @model_validator(mode="after")
    def _known_variant(self):
        from shared.memory.presets import get_preset

        get_preset(self.variant)            # ValueError for an unknown name
        return self


class ClassifierSettings(_Settings):
    # None: <checkpoint_dir>/<name>, then src/router/checkpoints/<name>, else the HF repo
    domain_checkpoint: str | None = Field(None, validation_alias="DOMAIN_CHECKPOINT")
    complexity_checkpoint: str | None = Field(None, validation_alias="COMPLEXITY_CHECKPOINT")
    checkpoint_dir: str | None = Field(None, validation_alias="CHECKPOINT_DIR")
    device: str = Field("cpu", validation_alias="CLASSIFIER_DEVICE")
    complexity_threshold: float = Field(0.5, validation_alias="COMPLEXITY_THRESHOLD")
    # what a classifier reads of a prompt longer than its window
    input_strategy: Literal["edges", "raw"] = Field("edges", validation_alias="CLASSIFIER_INPUT")


class CheckpointSettings(_Settings):
    """Where download_checkpoints.py gets the classifiers and puts them (checkpoint_dir None: src/router/checkpoints)."""

    hf_token: SecretStr | None = Field(None, validation_alias="HF_TOKEN")
    checkpoint_dir: str | None = Field(None, validation_alias="CHECKPOINT_DIR")
    domain_repo: str = Field(f"{HF_NAMESPACE}/{DOMAIN_CHECKPOINT_NAME}", validation_alias="DOMAIN_REPO")
    domain_revision: str = Field(DOMAIN_REVISION, validation_alias="DOMAIN_REVISION")
    complexity_repo: str = Field(f"{HF_NAMESPACE}/{COMPLEXITY_CHECKPOINT_NAME}", validation_alias="COMPLEXITY_REPO")
    complexity_revision: str = Field(COMPLEXITY_REVISION, validation_alias="COMPLEXITY_REVISION")


@lru_cache
def get_checkpoint_settings() -> CheckpointSettings:
    return CheckpointSettings()


@lru_cache
def get_postgres_settings() -> PostgresSettings:
    return PostgresSettings()


@lru_cache
def get_tls_settings() -> TLSSettings:
    return TLSSettings()


@lru_cache
def get_lifecycle_settings() -> LifecycleSettings:
    return LifecycleSettings()


@lru_cache
def get_router_settings() -> RouterSettings:
    return RouterSettings()


@lru_cache
def get_retrieval_settings() -> RetrievalSettings:
    return RetrievalSettings()


@lru_cache
def get_memory_settings() -> MemorySettings:
    return MemorySettings()


@lru_cache
def get_classifier_settings() -> ClassifierSettings:
    return ClassifierSettings()
