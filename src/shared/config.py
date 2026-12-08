"""
shared/config.py -- the settings of the classifiers, the memory and Postgres (env vars, or a .env
file in the working directory; real env vars win). The router's own settings (MOE_ROUTER_*) are in
moe_router/settings.py.

    from shared.config import get_retrieval_settings
    rag = get_retrieval_settings()          # validated on first call, then cached

The getters are lazy on purpose: nothing is validated at import time, and a process only validates
the settings it uses (without memory the router never needs POSTGRES_USER).

Variable                 Used by              Default
-----------------------  -------------------  ------------------------------------------
POSTGRES_HOST            memory               postgres
POSTGRES_PORT                                 5432
POSTGRES_DB                                   moe_router
POSTGRES_USER                                 (required)
POSTGRES_PASSWORD                             (required)
EMBEDDING_URL            memory               http://localhost:11434/v1 (OpenAI-compatible: POST {url}/embeddings)
EMBEDDING_MODEL                               bge-m3 (the name at that server; 1024 dimensions)
EMBEDDING_API_KEY                             (none; sent as a Bearer token when set)
MEMORY_MAX_ATTEMPTS                           3 (tries per turn, then it waits for `index --reindex`)
SHORT_PROMPT_MAX_WORDS   conversations        3 (shorter prompts inherit the session's routing)
DOMAIN_MIN_CONFIDENCE                         0.5 (below: ambiguous domain, inherit)
DOMAIN_MIN_MARGIN                             0.15 (top two closer than this: ambiguous, inherit)
RAG_RECENT_TURNS_MAX     memory (context)     20 (turns read per request; most turns kept whole)
RAG_RECENT_MAX_SHARE                          0.6 (of the budget for whole turns when there are fragments)
RAG_LAST_TURN_MAX_SHARE                       0.5 (the last turn is cut beyond this share)
RAG_CONTEXT_MARGIN                            0.1 (of the context window, for tokenizer differences)
RAG_VARIANT                                   V2 (V0 = recent turns only, V1 dense, V2 dense + BM25)
ALLOW_VARIANT_OVERRIDE                        false (true: a request's `variant` picks the preset; tests)
RAG_TOP_K                                     10 (fragments at most, after the whole turns are known)
RAG_POOL                                      30 (candidates kept after fusion + dedup)
RAG_CANDIDATES                                50 (per method, before fusion)
RAG_DEDUP                                     near (off | hash | near)
RAG_DEDUP_JACCARD                             0.8 ("near": Jaccard on the terms)
RAG_MAX_CHUNKS_PER_TURN                       0 (= no cap)
RAG_NEIGHBOR_TURNS                            1 (0 = off; each top chunk brings the first answer chunk of its next N turns: multi-hop)
RAG_NEIGHBOR_FROM_TOP                         3 (how many of the first chunks of the pool do)
RAG_GATE_SIMILARITY                           0 (= off; no fragments at all when the best chunk's dense similarity is below it)
RAG_MIN_SIMILARITY                            0.46 (0 = off; each fragment at least this dense similarity, next-turn
                                              neighbors exempt; for bge-m3, from research/rag_eval/threshold_eval.py)
RAG_DENSE_QUERY_MAX_TOKENS                    512 (prompts with no prose: their last N tokens)
RAG_MAX_CONTEXT_TOKENS                        0 (= off; else a cap on the context, an experiment)
RAG_BM25_STEMMERS        memory               romanian,english (Snowball stemmers, all applied; change = terms recomputed)
DOMAIN_CHECKPOINT        router (classifier)  <CHECKPOINT_DIR>/laya-domain-v4, router/checkpoints/..., else HF repo
COMPLEXITY_CHECKPOINT                         <CHECKPOINT_DIR>/laya-complexity-v2, router/checkpoints/..., else HF repo
CLASSIFIER_DEVICE                             cpu
COMPLEXITY_THRESHOLD                          0.5
CLASSIFIER_INPUT                              edges (long prompts: the request + the document's start; raw)
CHECKPOINT_DIR           download_            src/router/checkpoints (the image: /checkpoints, then copied into
                         checkpoints.py       the image; the router looks there first too)
DOMAIN_REPO                                   Lucian04/laya-domain-v4 (public)
DOMAIN_REVISION                               the pinned commit below (every image gets the same weights)
COMPLEXITY_REPO                               Lucian04/laya-complexity-v2 (public)
COMPLEXITY_REVISION                           the pinned commit below
HF_TOKEN                                      (none; only for a private fork of the repos)
READY_FILE               indexer              /tmp/ready (exists while it is ready)
SHUTDOWN_GRACE_SECONDS                        25 (on SIGTERM: wait this long for in-flight work)
"""
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

if TYPE_CHECKING:
    from sqlalchemy.engine import URL

# Defaults that code outside this file needs too (the DB schema, the memory library, the eval
# scripts): defined once here and imported, never repeated.
DEFAULT_CONTEXT_WINDOW = 4096           # models.context_window
DEFAULT_MAX_OUTPUT_TOKENS = 512         # models.max_output_tokens
DEFAULT_EMBEDDING_MODEL = "bge-m3"
EMBEDDING_DIM = 1024                    # of DEFAULT_EMBEDDING_MODEL: the chunks.embedding column
DENSE_QUERY_MAX_TOKENS = 512            # the dense query of a prompt with no prose (header.py)
# the classifiers: folder names under CHECKPOINT_DIR and the Hugging Face repos they come from
HF_NAMESPACE = "Lucian04"
DOMAIN_CHECKPOINT_NAME = "laya-domain-v4"
COMPLEXITY_CHECKPOINT_NAME = "laya-complexity-v2"
# the commits the image is built with: a new classifier version = a new pin (and a new image)
DOMAIN_REVISION = "02250b3903caf889024797b1837b81f16fdaaf6d"
COMPLEXITY_REVISION = "8e7e13af1ecb3a5298b4ef57bc05f5ad33c0bcbd"


class _Settings(BaseSettings):
    # extra="ignore": one shared .env holds the keys of every class below
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


class PostgresSettings(_Settings):
    """Postgres connection (POSTGRES_* env vars)."""

    model_config = SettingsConfigDict(env_prefix="POSTGRES_")

    host: str = "postgres"
    port: int = 5432
    db: str = "moe_router"
    user: str
    password: SecretStr

    def _url(self, driver: str) -> "URL":
        # imported here: importing the settings must not need SQLAlchemy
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
    """The embedding model and the indexer (stored turns -> chunks). The conversations embed
    the query with the same model: a distance between vectors of two models means nothing."""

    # any OpenAI-compatible server: vLLM, TEI, Ollama (.../v1), ...
    embedding_url: str = Field("http://localhost:11434/v1", validation_alias="EMBEDDING_URL")
    embedding_model: str = Field(DEFAULT_EMBEDDING_MODEL, validation_alias="EMBEDDING_MODEL")
    embedding_api_key: SecretStr | None = Field(None, validation_alias="EMBEDDING_API_KEY")
    # tries per turn before it is given up
    max_attempts: int = Field(3, ge=1, validation_alias="MEMORY_MAX_ATTEMPTS")


class LifecycleSettings(_Settings):
    """Readiness and shutdown of a process without an HTTP server (the indexer)."""

    # the readinessProbe is `test -f <ready_file>`
    ready_file: str = Field("/tmp/ready", validation_alias="READY_FILE")
    # keep below the pod's terminationGracePeriodSeconds
    shutdown_grace_seconds: float = Field(25, ge=0, validation_alias="SHUTDOWN_GRACE_SECONDS")


class RouterSettings(_Settings):
    """Conversations: which domain / complexity a turn is routed on (router/session_routing.py)."""
    short_prompt_max_words: int = Field(3, ge=0, validation_alias="SHORT_PROMPT_MAX_WORDS")
    domain_min_confidence: float = Field(0.5, ge=0, le=1, validation_alias="DOMAIN_MIN_CONFIDENCE")
    domain_min_margin: float = Field(0.15, ge=0, le=1, validation_alias="DOMAIN_MIN_MARGIN")


class RetrievalSettings(_Settings):
    """Context assembly (shared/memory/assembly.py) and retrieval (shared/memory/retrieval.py)."""

    recent_turns_max: int = Field(20, ge=1, validation_alias="RAG_RECENT_TURNS_MAX")
    recent_max_share: float = Field(0.6, gt=0, le=1, validation_alias="RAG_RECENT_MAX_SHARE")
    last_turn_max_share: float = Field(0.5, gt=0, le=1, validation_alias="RAG_LAST_TURN_MAX_SHARE")
    context_margin: float = Field(0.1, ge=0, lt=1, validation_alias="RAG_CONTEXT_MARGIN")
    # the preset (shared/memory/presets.py); the router runs the online ones (V0-V2)
    variant: str = Field("V2", validation_alias="RAG_VARIANT")
    # a request's `variant` overrides `variant` only when this is on (evaluation environments)
    allow_variant_override: bool = Field(False, validation_alias="ALLOW_VARIANT_OVERRIDE")
    top_k: int = Field(10, ge=0, validation_alias="RAG_TOP_K")
    pool: int = Field(30, ge=1, validation_alias="RAG_POOL")
    candidates: int = Field(50, ge=1, validation_alias="RAG_CANDIDATES")
    dedup: Literal["off", "hash", "near"] = Field("near", validation_alias="RAG_DEDUP")
    dedup_jaccard: float = Field(0.8, gt=0, le=1, validation_alias="RAG_DEDUP_JACCARD")
    max_chunks_per_turn: int = Field(0, ge=0, validation_alias="RAG_MAX_CHUNKS_PER_TURN")
    neighbor_turns: int = Field(1, ge=0, validation_alias="RAG_NEIGHBOR_TURNS")
    neighbor_from_top: int = Field(3, ge=1, validation_alias="RAG_NEIGHBOR_FROM_TOP")
    gate_similarity: float = Field(0.0, ge=0, le=1, validation_alias="RAG_GATE_SIMILARITY")
    min_similarity: float = Field(0.46, ge=0, le=1, validation_alias="RAG_MIN_SIMILARITY")
    dense_query_max_tokens: int = Field(DENSE_QUERY_MAX_TOKENS, ge=16, validation_alias="RAG_DENSE_QUERY_MAX_TOKENS")
    max_context_tokens: int = Field(0, ge=0, validation_alias="RAG_MAX_CONTEXT_TOKENS")
    # Snowball stemmers for the BM25 terms (shared/memory/analyzer.py), comma-separated; every one
    # is applied to every word, so the languages of the conversations need not be detected.
    # Changing it makes the memory service recompute the stored terms.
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
    def _known_online_variant(self):
        from shared.memory.presets import get_preset

        if not get_preset(self.variant).online:
            raise ValueError(f"RAG_VARIANT={self.variant} needs offline chunk context; the router runs V0-V2")
        return self


class ClassifierSettings(_Settings):
    # None -> classifier.py looks for <checkpoint_dir>/<name> (the pod's volume), then
    # src/router/checkpoints/<name> (local runs), else the HF repo
    domain_checkpoint: str | None = Field(None, validation_alias="DOMAIN_CHECKPOINT")
    complexity_checkpoint: str | None = Field(None, validation_alias="COMPLEXITY_CHECKPOINT")
    checkpoint_dir: str | None = Field(None, validation_alias="CHECKPOINT_DIR")
    device: str = Field("cpu", validation_alias="CLASSIFIER_DEVICE")
    complexity_threshold: float = Field(0.5, validation_alias="COMPLEXITY_THRESHOLD")
    # what a classifier reads of a prompt longer than its window (router/classifier_input.py)
    input_strategy: Literal["edges", "raw"] = Field("edges", validation_alias="CLASSIFIER_INPUT")


class CheckpointSettings(_Settings):
    """Where router/download_checkpoints.py gets the classifiers from (public repos, pinned
    commits) and puts them (None: src/router/checkpoints, next to the script)."""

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
