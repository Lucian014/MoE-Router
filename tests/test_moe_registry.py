"""The YAML model registry of the portable router (src/moe_router/registry.py)."""
from pathlib import Path

import pytest

from moe_router.registry import RegistryError, load_registry, parse_registry
from router.domain_schema import LABELS as CATEGORIES

EXAMPLE = Path(__file__).resolve().parents[1] / "src" / "moe_router" / "registry.example.yaml"

BASE = """
defaults:
  url: http://models:8000/v1
default_model: general
models:
  - name: general
    categories: [open-qa]
"""


def registry(extra: str = "", base: str = BASE):
    return parse_registry(base + extra)


def errors_of(text: str) -> list[str]:
    with pytest.raises(RegistryError) as e:
        parse_registry(text)
    return e.value.errors


def pick(reg, category, level, up=None):
    model, reason = reg.select(category, level, up)
    return model.name, reason


# ------------------------------------------------------------------ the example file
def test_the_example_registry_is_valid():
    reg = load_registry(EXAMPLE)
    assert reg.default_model == "gemma3:4b"
    assert set(reg.routing_table()) == set(CATEGORIES)


# ------------------------------------------------------------------ defaults
def test_defaults_fill_what_a_model_leaves_out():
    reg = registry("""
  - name: coder
    url: http://coder:8000/v1/
    categories: [coding]
    max_output_tokens: 4096
""", base=BASE.replace("defaults:\n", "defaults:\n  max_output_tokens: 256\n  max_concurrency: 3\n"))
    coder, general = reg.get("coder"), reg.get("general")
    assert coder.url == "http://coder:8000/v1"                # trailing slash dropped
    assert general.url == "http://models:8000/v1"
    assert (coder.max_output_tokens, general.max_output_tokens) == (4096, 256)
    assert coder.max_concurrency == general.max_concurrency == 3
    assert coder.context_window is None                       # left for discovery / the default


def test_api_key_comes_from_the_named_env_var(monkeypatch):
    reg = registry("""
  - name: coder
    categories: [coding]
    api_key_env: CODER_KEY
""")
    assert reg.get("general").api_key() is None
    assert reg.get("coder").api_key() is None
    monkeypatch.setenv("CODER_KEY", "secret")
    assert reg.get("coder").api_key() == "secret"



def test_api_key_file_is_read_again_when_it_changes(tmp_path):
    token = tmp_path / "token"
    reg = registry(f"""
  - name: coder
    categories: [coding]
    api_key_file: {token}
""")
    coder = reg.get("coder")
    assert coder.api_key() is None                            # not there (yet): no key, no crash
    token.write_text("first\n")
    assert coder.api_key() == "first"
    token.write_text("second-and-longer\n")                  # the kubelet rotating the token
    assert coder.api_key() == "second-and-longer"


def test_a_models_own_key_replaces_the_defaults_key(tmp_path, monkeypatch):
    monkeypatch.setenv("SHARED_KEY", "shared")
    (tmp_path / "token").write_text("own")
    reg = registry(f"""
  - name: coder
    categories: [coding]
    api_key_file: {tmp_path / "token"}
""", base=BASE.replace("defaults:\n", "defaults:\n  api_key_env: SHARED_KEY\n"))
    assert reg.get("general").api_key() == "shared"
    assert (reg.get("coder").api_key_env, reg.get("coder").api_key()) == (None, "own")


def test_api_key_env_and_file_on_one_model_is_an_error():
    errors = errors_of(BASE + """
  - name: coder
    categories: [coding]
    api_key_env: CODER_KEY
    api_key_file: /var/run/token
""")
    assert any("api_key_env and api_key_file" in e for e in errors)


def test_headers_from_defaults_and_model_are_merged():
    reg = registry("""
  - name: coder
    categories: [coding]
    headers: { x-gateway-model-name: Coder, x-team: ai }
""", base=BASE.replace("defaults:\n", "defaults:\n  headers: { x-team: all, x-env: dev }\n"))
    assert dict(reg.get("general").headers) == {"x-team": "all", "x-env": "dev"}
    assert dict(reg.get("coder").headers) == {"x-team": "ai", "x-env": "dev", "x-gateway-model-name": "Coder"}


def test_headers_the_router_sets_are_refused():
    errors = errors_of(BASE.replace("defaults:\n", "defaults:\n  headers: { Authorization: Bearer x }\n"))
    assert any("'Authorization' is set by the router" in e for e in errors)

# ------------------------------------------------------------------ selection
def test_one_model_serves_several_categories():
    reg = registry("""
  - name: thinker
    categories: [math, coding]
    tier: high
""")
    assert pick(reg, "math", "high") == ("thinker", "match")
    assert pick(reg, "coding", "high") == ("thinker", "match")
    assert pick(reg, "coding", "low") == ("thinker", "other-level")
    assert pick(reg, "translation", "low") == ("general", "fallback:no-model")


def test_a_model_without_tier_serves_both_tiers():
    reg = registry("""
  - name: coder
    categories: [coding]
""")
    assert pick(reg, "coding", "low") == ("coder", "match")
    assert pick(reg, "coding", "high") == ("coder", "match")


def test_tiers_of_a_category_go_to_their_models():
    reg = registry("""
  - name: small
    categories: [coding, math]
    tier: low
  - name: big
    categories: [coding]
    tier: high
""")
    assert pick(reg, "coding", "low") == ("small", "match")
    assert pick(reg, "coding", "high") == ("big", "match")
    assert pick(reg, "math", "high") == ("small", "other-level")


def test_down_models_are_skipped():
    reg = registry("""
  - name: small
    categories: [coding]
    tier: low
  - name: big
    categories: [coding]
    tier: high
""")
    assert pick(reg, "coding", "high", up={"general", "small"}) == ("small", "other-level")
    assert pick(reg, "coding", "high", up={"general"}) == ("general", "fallback:unavailable")


def test_disabled_models_are_never_selected():
    reg = registry("""
  - name: coder
    categories: [coding]
    enabled: false
""")
    assert pick(reg, "coding", "high") == ("general", "fallback:no-model")
    assert [m.name for m in reg.enabled] == ["general"]


# ------------------------------------------------------------------ validation
def test_two_models_on_the_same_category_and_tier_are_an_error():
    errs = errors_of(BASE + """
  - name: a
    categories: [coding]
    tier: high
  - name: b
    categories: [math, coding]
""")
    assert any("coding / high" in e and "a and b" in e for e in errs)


def test_a_disabled_model_does_not_conflict():
    registry("""
  - name: a
    categories: [coding]
  - name: b
    categories: [coding]
    enabled: false
""")


@pytest.mark.parametrize("extra, expected", [
    ("  - name: x\n    categories: [cooking]\n", "unknown category 'cooking'"),
    ("  - name: x\n    categories: [coding]\n    tier: medium\n", "tier must be one of"),
    ("  - name: general\n    categories: [coding]\n", "defined twice"),
    ("  - name: auto\n    categories: [coding]\n", "reserved"),
    ("  - name: x\n    categories: [coding, coding]\n", "listed twice"),
    ("  - name: x\n    categories: [coding]\n    max_tokens: 5\n", "models.1.max_tokens"),     # typo
])
def test_invalid_models(extra, expected):
    assert any(expected in e for e in errors_of(BASE + extra)), errors_of(BASE + extra)


def test_missing_url_is_an_error():
    errs = errors_of("default_model: a\nmodels:\n  - name: a\n    categories: [coding]\n")
    assert any("no url" in e for e in errs)


def test_the_default_model_must_exist_and_be_enabled():
    assert any("not one of the models" in e for e in errors_of(BASE.replace("default_model: general",
                                                                          "default_model: nope")))
    assert any("is disabled" in e for e in errors_of(BASE + "    enabled: false\n"))


@pytest.mark.parametrize("text", ["", "- a\n- b\n", "models: [\n", "default_model: x\n"])
def test_malformed_files(text):
    assert errors_of(text)


def test_warnings_for_gaps():
    reg = registry("""
  - name: idle
  - name: coder
    categories: [coding]
    tier: low
""")
    assert any("idle" in w and "never routed" in w for w in reg.warnings)
    assert any("'coding' has only a low model" in w for w in reg.warnings)
    assert any("'math' has no model" in w for w in reg.warnings)


def test_describe_shows_every_category():
    lines = registry().describe()
    assert all(any(line.strip().startswith(c) for line in lines) for c in CATEGORIES)
    assert any("fallback:no-model" in line for line in lines)
