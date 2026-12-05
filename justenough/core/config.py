"""Configuration loading.

``configs/default.yaml`` is the single source of truth for providers, model
roles, presets and paths. Secrets never live in YAML: a provider names the
environment variable that holds its key (``api_key_env``), and ``.env`` is
loaded at startup.

Role names (``S``, ``M``, ``L`` ...) are what the rest of the code refers to,
so swapping a model is a config change, never a code change.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

from justenough.core.policy import PolicyRegistry

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


class ProviderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str  # "ollama" | "openai_compat"
    base_url: str
    api_key_env: str | None = None
    # More keys for the same provider (separate free-tier projects): calls
    # rotate across them per model, and a key that hits its quota is skipped.
    extra_api_key_envs: list[str] = Field(default_factory=list)
    timeout_s: float = 60.0
    retries: int = 1
    max_concurrency: int = 4
    supports_logprobs: bool = False
    extra_headers: dict[str, str] = Field(default_factory=dict)
    min_interval_s: float = 0.0  # free-tier pacing: minimum seconds between calls to one model

    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env) if self.api_key_env else None

    def api_keys(self) -> list[str]:
        envs = ([self.api_key_env] if self.api_key_env else []) + self.extra_api_key_envs
        out: list[str] = []
        for env in envs:
            if (k := os.environ.get(env)) and k not in out:
                out.append(k)
        return out

    @property
    def local(self) -> bool:
        return self.kind == "ollama"


class RoleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str
    max_tokens: int = 512
    keep_alive: str | None = None  # Ollama only
    thinking: bool = False
    reasoning_effort: str | None = None  # cloud thinking models only
    # Models without a reasoning_effort knob (Mistral) drop the parameter; if
    # think_model is set, a thinking request (T5) goes to that model instead.
    supports_reasoning_effort: bool = True
    think_model: str | None = None
    timeout_s: float | None = None  # per-role cap, tighter than the provider's, to fail over sooner
    fallbacks: list[str] = Field(default_factory=list)  # other role names


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    providers: dict[str, ProviderConfig]
    roles: dict[str, RoleConfig]
    presets: dict[str, dict[str, Any]]
    default_preset: str = "balanced"
    pricing_file: str = "configs/pricing.yaml"
    database_url: str = "sqlite+aiosqlite:///runs/justenough.db"
    log_level: str = "INFO"
    log_json: bool = True

    def policies(self) -> PolicyRegistry:
        return PolicyRegistry.from_config(self.presets, self.default_preset)

    def provider_for(self, role: str) -> ProviderConfig:
        return self.providers[self.roles[role].provider]

    def configured_roles(self) -> list[str]:
        """Roles whose provider is usable (local, or cloud with a key present)."""
        out = []
        for name, role in self.roles.items():
            prov = self.providers.get(role.provider)
            if prov is None:
                continue
            if prov.local or prov.api_keys():
                out.append(name)
        return out

    def resolve_path(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else REPO_ROOT / p


def _env_override(raw: dict[str, Any]) -> dict[str, Any]:
    """Allow a few top-level overrides from the environment."""
    if url := os.environ.get("JE_DATABASE_URL"):
        raw["database_url"] = url
    if ollama := os.environ.get("JE_OLLAMA_URL"):  # e.g. http://host.docker.internal:11434 inside Docker
        raw.setdefault("providers", {}).setdefault("ollama", {})["base_url"] = ollama
    if lvl := os.environ.get("JE_LOG_LEVEL"):
        raw["log_level"] = lvl
    if os.environ.get("JE_LOG_JSON", "").lower() in {"0", "false", "no"}:
        raw["log_json"] = False
    return raw


def load_settings(path: Path | str | None = None) -> Settings:
    load_dotenv(REPO_ROOT / ".env", override=False)
    cfg_path = Path(path) if path else Path(os.environ.get("JE_CONFIG") or DEFAULT_CONFIG)
    with cfg_path.open() as fh:
        raw = yaml.safe_load(fh) or {}
    return Settings.model_validate(_env_override(raw))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
