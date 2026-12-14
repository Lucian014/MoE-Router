"""The model catalog from one YAML file (format: registry.example.yaml): at most one enabled model per
category + complexity tier; selection falls back to another model of the category, then to default_model."""
from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from router.complexity_schema import LABELS as LEVELS
from router.domain_schema import LABELS as CATEGORIES
from shared.config import DEFAULT_CONTEXT_WINDOW, DEFAULT_MAX_OUTPUT_TOKENS

AUTO = "auto"                       # the model name clients send to be routed

log = logging.getLogger(__name__)


class RegistryError(ValueError):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("invalid registry:\n  " + "\n  ".join(errors))


class _Strict(BaseModel):
    # a misspelled key is an error, not a silently ignored field
    model_config = ConfigDict(extra="forbid", frozen=True)


class Defaults(_Strict):
    url: str | None = None
    api_key_env: str | None = None
    api_key_file: str | None = None
    headers: dict[str, str] = {}
    context_window: int = Field(DEFAULT_CONTEXT_WINDOW, gt=0)
    max_output_tokens: int = Field(DEFAULT_MAX_OUTPUT_TOKENS, gt=0)
    max_concurrency: int = Field(8, gt=0)
    timeout_seconds: float = Field(120, gt=0)


class _Entry(_Strict):
    name: str = Field(min_length=1)
    url: str | None = None
    served_name: str | None = None
    api_key_env: str | None = None
    api_key_file: str | None = None
    headers: dict[str, str] = {}
    categories: list[str] = []
    tier: str | None = None
    enabled: bool = True
    context_window: int | None = Field(None, gt=0)
    max_output_tokens: int | None = Field(None, gt=0)
    max_concurrency: int | None = Field(None, gt=0)
    timeout_seconds: float | None = Field(None, gt=0)


class _File(_Strict):
    defaults: Defaults = Defaults()
    default_model: str
    models: list[_Entry] = Field(min_length=1)


@dataclass(frozen=True)
class Model:
    name: str
    url: str                        # OpenAI-compatible base URL, e.g. http://host:8000/v1
    categories: tuple[str, ...] = ()
    tier: str | None = None         # None = both tiers
    enabled: bool = True
    served_name: str | None = None  # None = discovered by the health check
    api_key_env: str | None = None
    api_key_file: str | None = None # read again when it changes (a rotated Kubernetes token)
    headers: tuple[tuple[str, str], ...] = ()   # sent with every request to the model's server
    context_window: int | None = None   # None = discovered (vLLM max_model_len), else the default
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    max_concurrency: int = 8
    timeout_seconds: float = 120

    def serves(self, category: str, level: str | None = None) -> bool:
        return category in self.categories and (level is None or self.tier in (None, level))

    def api_key(self) -> str | None:
        if self.api_key_file:
            return _key_files.read(self.api_key_file)
        return (os.environ.get(self.api_key_env) or None) if self.api_key_env else None


class _KeyFiles:
    """api_key_file contents, re-read when the file changes. An unreadable file = no key (the server's 401
    shows up in /ready), logged once per new error."""

    def __init__(self):
        self._cache: dict[str, tuple[tuple[int, int] | str, str | None]] = {}

    def read(self, path: str) -> str | None:
        try:
            st = os.stat(path)
            stamp: tuple[int, int] | str = (st.st_mtime_ns, st.st_size)
            hit = self._cache.get(path)
            if hit is not None and hit[0] == stamp:
                return hit[1]
            with open(path, encoding="utf-8") as f:
                value = f.read().strip() or None
        except OSError as e:
            stamp, value = f"{type(e).__name__}: {e.strerror or e}", None
            if self._cache.get(path, (None,))[0] != stamp:
                log.warning("api_key_file %s can't be read (%s): requests go without a key", path, stamp)
        self._cache[path] = (stamp, value)
        return value


_key_files = _KeyFiles()


@dataclass(frozen=True)
class Registry:
    models: tuple[Model, ...]
    default_model: str
    defaults: Defaults
    digest: str = ""                # sha256 of the file's bytes: what the reload watcher compares
    warnings: tuple[str, ...] = ()

    def get(self, name: str) -> Model | None:
        return next((m for m in self.models if m.name == name), None)

    @property
    def enabled(self) -> list[Model]:
        return [m for m in self.models if m.enabled]

    @property
    def default(self) -> Model:
        return self.get(self.default_model)

    def select(self, category: str, level: str, up: set[str] | None = None) -> tuple[Model, str]:
        """-> (model, reason). `up`: names of the models that answer (None = all)."""
        in_category = [m for m in self.enabled if m.serves(category)]
        usable = [m for m in in_category if up is None or m.name in up]
        for m in usable:
            if m.serves(category, level):
                return m, "match"
        if usable:
            return usable[0], "other-level"
        return self.default, ("fallback:unavailable" if in_category else "fallback:no-model")

    def routing_table(self, up: set[str] | None = None) -> dict[str, dict[str, tuple[str, str]]]:
        """-> {category: {level: (model name, reason)}}"""
        table: dict[str, dict[str, tuple[str, str]]] = {}
        for c in CATEGORIES:
            for lv in LEVELS:
                model, reason = self.select(c, lv, up)
                table.setdefault(c, {})[lv] = (model.name, reason)
        return table

    def describe(self, up: set[str] | None = None) -> list[str]:
        rows = [[c] + [name if reason == "match" else f"{name} ({reason})" for name, reason in row.values()]
                for c, row in self.routing_table(up).items()]
        rows.insert(0, ["category", *LEVELS])
        widths = [max(len(r[i]) for r in rows) + 2 for i in range(len(rows[0]))]
        lines = [f"{len(self.enabled)} enabled model(s), default = {self.default_model}"]
        lines += ["  " + "".join(cell.ljust(w) for cell, w in zip(r, widths)).rstrip() for r in rows]
        lines += [f"  [warn] {w}" for w in self.warnings]
        return lines


def _format_validation(e: ValidationError) -> list[str]:
    out = []
    for err in e.errors():
        where = ".".join(str(p) for p in err["loc"]) or "(top)"
        out.append(f"{where}: {err['msg']}")
    return out


def _resolve(entry: _Entry, d: Defaults) -> Model:
    own_key = entry.api_key_env is not None or entry.api_key_file is not None
    return Model(
        name=entry.name,
        url=(entry.url or d.url or "").rstrip("/"),
        categories=tuple(entry.categories),
        tier=entry.tier,
        enabled=entry.enabled,
        served_name=entry.served_name,
        # a model naming its own key (either way) doesn't inherit the defaults' key
        api_key_env=entry.api_key_env if own_key else d.api_key_env,
        api_key_file=entry.api_key_file if own_key else d.api_key_file,
        headers=tuple({**d.headers, **entry.headers}.items()),
        context_window=entry.context_window,
        max_output_tokens=entry.max_output_tokens or d.max_output_tokens,
        max_concurrency=entry.max_concurrency or d.max_concurrency,
        timeout_seconds=entry.timeout_seconds or d.timeout_seconds,
    )


def validate(models: list[Model], default_model: str) -> tuple[list[str], list[str]]:
    """-> (errors, warnings)"""
    errors, warnings = [], []
    names = [m.name for m in models]
    for name in sorted({n for n in names if names.count(n) > 1}):
        errors.append(f"model {name!r} is defined twice")

    owner: dict[tuple[str, str], str] = {}
    for m in models:
        if m.name == AUTO:
            errors.append(f"{AUTO!r} is reserved (clients send it to be routed), rename the model")
        if not m.url:
            errors.append(f"{m.name}: no url (set it on the model or in defaults)")
        if m.api_key_env and m.api_key_file:
            errors.append(f"{m.name}: api_key_env and api_key_file both set, use one")
        for h, _ in m.headers:
            if h.lower() in ("authorization", "content-type"):
                errors.append(f"{m.name}: header {h!r} is set by the router (the key: api_key_env / api_key_file)")
        if m.tier is not None and m.tier not in LEVELS:
            errors.append(f"{m.name}: tier must be one of {LEVELS} or left out (= both), got {m.tier!r}")
        for c in m.categories:
            if c not in CATEGORIES:
                errors.append(f"{m.name}: unknown category {c!r}, the classifier's are {CATEGORIES}")
        for c in sorted({c for c in m.categories if m.categories.count(c) > 1}):
            errors.append(f"{m.name}: category {c!r} listed twice")
        if not m.enabled:
            continue
        tiers = LEVELS if m.tier is None else [m.tier] if m.tier in LEVELS else []
        for c in dict.fromkeys(m.categories):
            for lv in tiers:
                if (c, lv) in owner:
                    errors.append(f"{c} / {lv}: served by both {owner[(c, lv)]} and {m.name} "
                                  f"(one enabled model per category and tier)")
                else:
                    owner[(c, lv)] = m.name
        if not m.categories and m.name != default_model:
            warnings.append(f"{m.name}: no categories and not the default model -> never routed to")

    default = next((m for m in models if m.name == default_model), None)
    if default is None:
        errors.append(f"default_model {default_model!r} is not one of the models")
    elif not default.enabled:
        errors.append(f"default_model {default_model!r} is disabled")

    for c in CATEGORIES:
        tiers = [lv for lv in LEVELS if (c, lv) in owner]
        if not tiers:
            warnings.append(f"category {c!r} has no model -> the default model")
        elif len(tiers) < len(LEVELS):
            warnings.append(f"category {c!r} has only a {'/'.join(tiers)} model -> used for every tier")
    return errors, warnings


def parse_registry(text: str | bytes) -> Registry:
    raw = text.encode() if isinstance(text, str) else text
    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError as e:
        raise RegistryError([f"not valid YAML: {e}"]) from None
    if not isinstance(data, dict):
        raise RegistryError(["expected a mapping with `default_model` and `models`"])
    try:
        parsed = _File.model_validate(data)
    except ValidationError as e:
        raise RegistryError(_format_validation(e)) from None

    models = [_resolve(e, parsed.defaults) for e in parsed.models]
    errors, warnings = validate(models, parsed.default_model)
    if errors:
        raise RegistryError(errors)
    return Registry(tuple(models), parsed.default_model, parsed.defaults,
                    digest=hashlib.sha256(raw).hexdigest(), warnings=tuple(warnings))


def load_registry(path: str | Path) -> Registry:
    return parse_registry(Path(path).read_bytes())
