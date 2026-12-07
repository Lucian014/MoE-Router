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

The classifiers keep their settings from shared/config.py (DOMAIN_CHECKPOINT, CLASSIFIER_DEVICE,
COMPLEXITY_THRESHOLD, CLASSIFIER_INPUT, ...).
"""
from functools import lru_cache
from pathlib import Path

from pydantic import Field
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


@lru_cache
def get_settings() -> Settings:
    return Settings()
