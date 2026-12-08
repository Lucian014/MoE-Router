"""
moe_router/settings.py -- the router's own settings (env vars MOE_ROUTER_*, or a .env file).

Variable                          Default
--------------------------------  -----------------------------------------------
MOE_ROUTER_REGISTRY               /etc/moe-router/registry.yaml (the model catalog; re-read when it changes)
MOE_ROUTER_HOST                   0.0.0.0
MOE_ROUTER_PORT                   8080
MOE_ROUTER_RELOAD_SECONDS         10 (how often the registry file is compared with the loaded one)
MOE_ROUTER_HEALTH_SECONDS         15 (how often every model's server is asked GET /models)
MOE_ROUTER_HEALTH_TIMEOUT_SECONDS 5
MOE_ROUTER_QUEUE_TIMEOUT_SECONDS  30 (how long a request waits for a slot of its model: max_concurrency)
MOE_ROUTER_CONNECT_TIMEOUT_SECONDS 5 (to a model's server; the answer's limit is the model's timeout_seconds)
MOE_ROUTER_SHUTDOWN_GRACE_SECONDS 60 (on SIGTERM: no new connections, the running requests and streams get
                                  this long to finish; keep it below the pod's terminationGracePeriodSeconds)
MOE_ROUTER_AUTH                   none | keys | trusted (every /v1 request needs `Authorization: Bearer <key>`.
                                  keys: the router's, `moe-router keys create`; trusted: issued and checked
                                  by a gateway in front, any key is accepted, one user per key)
MOE_ROUTER_KEY_CACHE_SECONDS      60 (a key found valid is not looked up again for this long, so a
                                  revoked key works at most this much longer)
MOE_ROUTER_MEMORY                 false (true: /v1/conversations, the conversations remembered in
                                  Postgres; needs MOE_ROUTER_AUTH=keys or trusted)
MOE_ROUTER_INDEXER                true (with memory: index the stored turns inside `serve`; false:
                                  run `moe-router index` as its own process)
MOE_ROUTER_INDEX_POLL_SECONDS     2 (how often an idle indexer looks for work in Postgres)
MOE_ROUTER_INDEX_LEASE_SECONDS    300 (a turn taken by an indexer that died is retried after this)

With keys or memory on, the database comes from POSTGRES_* and the embedding model from
EMBEDDING_* (shared/config.py), as do the memory's knobs (RAG_*, SHORT_PROMPT_MAX_WORDS, ...).
The classifiers keep their settings there too (DOMAIN_CHECKPOINT, CLASSIFIER_DEVICE,
COMPLEXITY_THRESHOLD, CLASSIFIER_INPUT, ...).
"""
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MOE_ROUTER_", env_file=".env", extra="ignore")

    registry: Path = Path("/etc/moe-router/registry.yaml")
    host: str = "0.0.0.0"
    port: int = Field(8080, gt=0, lt=65536)
    reload_seconds: float = Field(10, gt=0)
    health_seconds: float = Field(15, gt=0)
    health_timeout_seconds: float = Field(5, gt=0)
    queue_timeout_seconds: float = Field(30, ge=0)
    connect_timeout_seconds: float = Field(5, gt=0)
    shutdown_grace_seconds: float = Field(60, ge=0)
    auth: Literal["none", "keys", "trusted"] = "none"
    key_cache_seconds: float = Field(60, ge=0)
    memory: bool = False
    indexer: bool = True
    index_poll_seconds: float = Field(2, gt=0)
    index_lease_seconds: float = Field(300, gt=0)

    @model_validator(mode="after")
    def _memory_needs_keys(self):
        if self.memory and self.auth == "none":
            raise ValueError("MOE_ROUTER_MEMORY=true needs MOE_ROUTER_AUTH=keys or trusted: "
                             "a conversation belongs to a user")
        return self

    @property
    def uses_database(self) -> bool:
        return self.auth != "none" or self.memory


@lru_cache
def get_settings() -> Settings:
    return Settings()
