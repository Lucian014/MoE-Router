"""Router settings from MOE_ROUTER_* env vars (or .env); database, memory and classifier settings are in
shared/config.py."""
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
    queue_timeout_seconds: float = Field(30, ge=0)          # wait for a free max_concurrency slot
    connect_timeout_seconds: float = Field(5, gt=0)         # the answer's limit is the model's timeout_seconds
    shutdown_grace_seconds: float = Field(60, ge=0)         # keep below the pod's terminationGracePeriodSeconds
    auth: Literal["none", "keys", "trusted"] = "none"       # trusted: a gateway in front issues and checks keys
    key_cache_seconds: float = Field(60, ge=0)              # a revoked key keeps working up to this long
    memory: bool = False
    indexer: bool = True                                    # false: run `moe-router index` as its own process
    index_poll_seconds: float = Field(2, gt=0)
    index_lease_seconds: float = Field(300, gt=0)           # a job held by a dead indexer is retried after this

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
