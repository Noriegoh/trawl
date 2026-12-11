"""Layered configuration for research runs.

Precedence (highest wins): CLI flags > environment > --config file >
project trawl.toml > user config > presets > built-in defaults.
Secrets are never stored in config files; model credentials come from
environment variables only.
"""

from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

ALL_SOURCES = ("arxiv", "wikipedia", "semantic_scholar", "github", "web")
USER_CONFIG_NAME = "config.toml"
PROJECT_CONFIG_NAME = "trawl.toml"


@dataclass
class Settings:
    sources: list[str] = field(default_factory=lambda: list(ALL_SOURCES))
    depth: int = 1
    max_per_source: int = 3
    output: str = ""  # empty -> runs/<timestamp>
    model: str = ""
    handoff: bool = True
    max_sources: int = 0  # 0 = unlimited
    recency_years: int = 0  # 0 = any year
    allowed_domains: list[str] = field(default_factory=list)
    exclude_domains: list[str] = field(default_factory=list)
    must_include: list[str] = field(default_factory=list)
    audience: str = "engineer"
    max_pages: int = 6
    max_papers: int = 8
    backend: str = "auto"


PRESETS: dict[str, dict] = {
    "quick": {"depth": 1, "max_per_source": 2, "max_sources": 40, "max_pages": 3, "max_papers": 3},
    "survey": {"depth": 2, "max_per_source": 4, "max_sources": 150, "max_pages": 8, "max_papers": 8},
    "deep": {"depth": 4, "max_per_source": 6, "max_sources": 400, "max_pages": 15, "max_papers": 12},
}

_ENV_PREFIX = "TRAWL_"
_ENV_MAP = {
    "TRAWL_SOURCES": "sources",
    "TRAWL_DEPTH": "depth",
    "TRAWL_MAX_PER_SOURCE": "max_per_source",
    "TRAWL_OUTPUT": "output",
    "TRAWL_MODEL": "model",
    "TRAWL_HANDOFF": "handoff",
    "TRAWL_MAX_SOURCES": "max_sources",
    "TRAWL_RECENCY_YEARS": "recency_years",
    "TRAWL_ALLOWED_DOMAINS": "allowed_domains",
    "TRAWL_EXCLUDE_DOMAINS": "exclude_domains",
    "TRAWL_MUST_INCLUDE": "must_include",
    "TRAWL_AUDIENCE": "audience",
    "TRAWL_MAX_PAGES": "max_pages",
    "TRAWL_MAX_PAPERS": "max_papers",
    "TRAWL_BACKEND": "backend",
}


def load_settings(
    cli: dict | None = None,
    config_path: Path | None = None,
    preset: str | None = None,
    task_file: Path | None = None,
    cwd: Path | None = None,
) -> Settings:
    """Merge every layer into one validated Settings object.

    Precedence, lowest to highest: preset < user config < project
    trawl.toml < --config file < --task file config < environment < CLI.
    A task file outranks config files because it is an explicit per-run
    spec, but env vars and CLI flags can still override it.
    """
    cwd = cwd or Path.cwd()
    layers: list[dict] = []

    if preset:
        if preset not in PRESETS:
            raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
        layers.append(PRESETS[preset])

    user_config = _user_config_path()
    if user_config and user_config.exists():
        layers.append(_read_toml(user_config))
    project = _find_project_config(cwd)
    if project:
        layers.append(_read_toml(project))
    if config_path:
        layers.append(_read_toml(config_path))

    task = _read_task(task_file)
    if task.get("config"):
        layers.append(task["config"])

    layers.append(_env_layer())
    if cli:
        layers.append({k: v for k, v in cli.items() if v is not None})

    merged: dict = {}
    for layer in layers:
        merged.update(layer)
    settings = Settings(**{k: v for k, v in merged.items() if k in _field_names()})
    validate(settings)
    return settings


def task_instruction(path: Path) -> str:
    """The instruction embedded in a --task file ("" when absent)."""
    return _read_task(path).get("instruction", "")


def task_plan(path: Path) -> list[dict]:
    """Pre-approved sub-questions from a --task file, if any."""
    return _read_task(path).get("plan", [])


def validate(settings: Settings) -> None:
    unknown = [s for s in settings.sources if s not in ALL_SOURCES and s != "pdf"]
    if unknown:
        raise ValueError(f"unknown source(s) {unknown}; choose from {list(ALL_SOURCES)} or 'pdf'")
    if not 1 <= settings.depth <= 5:
        raise ValueError("depth must be between 1 and 5")
    if settings.max_per_source < 1:
        raise ValueError("max_per_source must be >= 1")
    if settings.backend not in ("auto", "subq", "openai", "offline"):
        raise ValueError("backend must be one of auto, subq, openai, offline")
    if (
        settings.max_sources < 0
        or settings.recency_years < 0
        or settings.max_pages < 1
        or settings.max_papers < 1
    ):
        raise ValueError(
            "max_sources/recency_years must be >= 0 and max_pages/max_papers >= 1"
        )


def describe(settings: Settings) -> str:
    lines = [
        f"sources        : {', '.join(settings.sources) or '(none)'}",
        f"depth          : {settings.depth}",
        f"per source     : {settings.max_per_source}",
        f"max sources    : {settings.max_sources or 'unlimited'}",
        f"recency        : {f'last {settings.recency_years}y' if settings.recency_years else 'any'}",
        f"allowed domains: {', '.join(settings.allowed_domains) or 'unrestricted'}",
        f"exclude domains: {', '.join(settings.exclude_domains) or 'none'}",
        f"must include   : {', '.join(settings.must_include) or 'none'}",
        f"audience       : {settings.audience}",
        f"max pages      : {settings.max_pages}",
        f"max papers     : {settings.max_papers}",
        f"handoff        : {settings.handoff}",
        f"model          : {settings.model or '(default)'} ({settings.backend})",
    ]
    return "\n".join(lines)


def example_config() -> str:
    return """# trawl.toml - project research configuration
[research]
sources = ["arxiv", "wikipedia", "semantic_scholar", "github", "pdf"]
depth = 1
max_per_source = 3

[constraints]
max_sources = 100
recency_years = 0
allowed_domains = []
exclude_domains = []
must_include = []

[output]
dir = "runs"
handoff = true
audience = "engineer"
max_pages = 6
max_papers = 8

[model]
backend = "auto"
model = "subq-savant-latest"
# credentials come from env vars: TRAWL_LLM_BASE_URL / TRAWL_LLM_API_KEY
"""


def write_example(path: Path, force: bool = False) -> Path:
    target = path if path.is_dir() else path.parent
    target.mkdir(parents=True, exist_ok=True)
    file = target / PROJECT_CONFIG_NAME if path.is_dir() else path
    if file.exists() and not force:
        raise FileExistsError(f"{file} already exists (use --force to overwrite)")
    file.write_text(example_config(), encoding="utf-8")
    return file


def _field_names() -> set[str]:
    return {f.name for f in fields(Settings)}


def _read_toml(path: Path) -> dict:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return _flatten(data)


def _flatten(data: dict) -> dict:
    """Accept both flat keys and [section] tables (e.g. [research] depth = 1)."""
    out: dict = {}
    for key, value in data.items():
        if isinstance(value, dict):
            out.update(_flatten(value))
        elif key == "dir":
            out["output"] = value
        else:
            out[key] = value
    return out


def _env_layer() -> dict:
    out: dict = {}
    for env_name, key in _ENV_MAP.items():
        raw = os.environ.get(env_name)
        if raw is None or raw == "":
            continue
        out[key] = _coerce(key, raw)
    return out


def _coerce(key: str, raw: str):
    if key == "sources" or key.endswith("_domains") or key == "must_include":
        return [part.strip() for part in raw.split(",") if part.strip()]
    if key == "handoff":
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if key in (
        "depth", "max_per_source", "max_sources", "recency_years", "max_pages", "max_papers"
    ):
        return int(raw)
    return raw


def _read_task(path: Path | None) -> dict:
    if not path:
        return {}
    if path.suffix in (".json",):
        data = json.loads(path.read_text(encoding="utf-8"))
    elif path.suffix in (".toml",):
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    else:
        raise ValueError("task file must be .json or .toml")
    if not isinstance(data, dict):
        raise ValueError("task file must contain an object")
    return data


def _user_config_path() -> Path | None:
    override = os.environ.get("TRAWL_USER_CONFIG")
    if override:
        return Path(override)
    base = os.environ.get("APPDATA")
    if base:
        return Path(base) / "trawl" / USER_CONFIG_NAME
    return None


def _find_project_config(start: Path) -> Path | None:
    current = start.resolve()
    for directory in (current, *current.parents):
        candidate = directory / PROJECT_CONFIG_NAME
        if candidate.exists():
            return candidate
        if (directory / ".git").exists():
            break
    return None


def _find_project_root(start: Path) -> Path:
    current = start.resolve()
    for directory in (current, *current.parents):
        if (directory / ".git").exists():
            return directory
    return current
