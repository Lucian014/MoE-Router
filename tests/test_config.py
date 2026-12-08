"""The central settings module (src/shared/config.py)."""
import pytest
from pydantic import ValidationError

from shared import config
from shared.config import ClassifierSettings, LifecycleSettings, PostgresSettings, RouterSettings

ALL_VARS = [
    "POSTGRES_HOST", "POSTGRES_PORT", "POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD",
    "DOMAIN_CHECKPOINT", "COMPLEXITY_CHECKPOINT", "CLASSIFIER_DEVICE", "COMPLEXITY_THRESHOLD",
    "SHORT_PROMPT_MAX_WORDS", "READY_FILE", "SHUTDOWN_GRACE_SECONDS",
    "HF_TOKEN", "CHECKPOINT_DIR", "DOMAIN_REPO", "DOMAIN_REVISION", "COMPLEXITY_REPO", "COMPLEXITY_REVISION",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    """No inherited env vars, no .env from the repo, no cached settings between tests."""
    for var in ALL_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
    for getter in (config.get_postgres_settings, config.get_router_settings, config.get_classifier_settings,
                   config.get_lifecycle_settings, config.get_checkpoint_settings):
        getter.cache_clear()
    yield


# ------------------------------------------------------------------ Postgres
def test_postgres_defaults(monkeypatch):
    monkeypatch.setenv("POSTGRES_USER", "u")
    monkeypatch.setenv("POSTGRES_PASSWORD", "p")
    s = PostgresSettings()
    assert (s.host, s.port, s.db) == ("postgres", 5432, "moe_router")


def test_postgres_user_and_password_are_required():
    with pytest.raises(ValidationError) as exc:
        PostgresSettings()
    missing = {err["loc"][0] for err in exc.value.errors()}
    assert missing == {"user", "password"}


def test_postgres_url_escapes_special_characters(monkeypatch):
    monkeypatch.setenv("POSTGRES_USER", "u")
    monkeypatch.setenv("POSTGRES_PASSWORD", "p%@/:x")
    s = PostgresSettings()
    assert s.sync_url.render_as_string(hide_password=False) == \
        "postgresql+psycopg2://u:p%25%40%2F%3Ax@postgres:5432/moe_router"
    assert s.async_url.drivername == "postgresql+asyncpg"
    assert s.async_url.password == "p%@/:x"


def test_postgres_password_is_hidden_in_repr(monkeypatch):
    monkeypatch.setenv("POSTGRES_USER", "u")
    monkeypatch.setenv("POSTGRES_PASSWORD", "hunter2")
    assert "hunter2" not in repr(PostgresSettings())


# ------------------------------------------------------------------ services
def test_lifecycle_settings(monkeypatch):
    s = LifecycleSettings()
    assert (s.ready_file, s.shutdown_grace_seconds) == ("/tmp/ready", 25)
    monkeypatch.setenv("SHUTDOWN_GRACE_SECONDS", "80")
    assert LifecycleSettings().shutdown_grace_seconds == 80



def test_router_and_classifier_defaults():
    assert RouterSettings().short_prompt_max_words == 3
    c = ClassifierSettings()
    assert (c.domain_checkpoint, c.complexity_checkpoint, c.device, c.complexity_threshold) == \
        (None, None, "cpu", 0.5)


def test_checkpoint_settings_need_no_token_and_pin_the_commits(monkeypatch):
    s = config.CheckpointSettings()
    assert (s.hf_token, s.checkpoint_dir, s.domain_repo) == (None, None, "Lucian04/laya-domain-v4")
    assert (s.domain_revision, s.complexity_revision) == (config.DOMAIN_REVISION, config.COMPLEXITY_REVISION)
    assert all(len(r) == 40 for r in (s.domain_revision, s.complexity_revision))     # commits, not branches
    monkeypatch.setenv("HF_TOKEN", "hf_secret")                                     # a private fork
    assert "hf_secret" not in repr(config.CheckpointSettings())


def test_classifier_threshold_is_parsed_as_float(monkeypatch):
    monkeypatch.setenv("COMPLEXITY_THRESHOLD", "0.3")
    assert ClassifierSettings().complexity_threshold == 0.3


# ------------------------------------------------------------------ sources and caching
def test_dotenv_file_is_read_and_unknown_keys_are_ignored(tmp_path):
    (tmp_path / ".env").write_text("POSTGRES_USER=fromfile\nPOSTGRES_PASSWORD=x\nSOMETHING_ELSE=1\n")
    assert PostgresSettings().user == "fromfile"


def test_real_env_wins_over_dotenv(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text("POSTGRES_USER=fromfile\nPOSTGRES_PASSWORD=x\n")
    monkeypatch.setenv("POSTGRES_USER", "fromenv")
    assert PostgresSettings().user == "fromenv"


def test_getters_are_cached(monkeypatch):
    monkeypatch.setenv("CLASSIFIER_DEVICE", "cpu")
    first = config.get_classifier_settings()
    monkeypatch.setenv("CLASSIFIER_DEVICE", "cuda")
    assert config.get_classifier_settings() is first


def test_services_import_without_any_env():
    # importing needs no env at all: the settings are validated on first use
    import database  # noqa: F401
    import moe_router.app  # noqa: F401
