"""Configuration loading: config.yaml + environment overrides."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _env_overrides() -> dict:
    """Apply a small set of env overrides (see .env.example)."""
    overrides: dict[str, Any] = {}
    llm: dict[str, Any] = {}
    if provider := os.getenv("LLM_PROVIDER"):
        llm["provider"] = provider.strip().lower()
    if model := os.getenv("LLM_MODEL"):
        llm["model"] = model.strip()
    if base_url := os.getenv("LLM_BASE_URL"):
        llm["base_url"] = base_url.strip()
    if temp := os.getenv("LLM_TEMPERATURE"):
        try:
            llm["temperature"] = float(temp)
        except ValueError:
            pass
    if timeout := os.getenv("LLM_TIMEOUT_SECONDS"):
        try:
            llm["timeout_seconds"] = float(timeout)
        except ValueError:
            pass
    if llm:
        overrides["llm"] = llm
    api: dict[str, Any] = {}
    if host := os.getenv("LEGAL_API_HOST"):
        api["host"] = host.strip()
    if port := os.getenv("LEGAL_API_PORT"):
        try:
            api["port"] = int(port)
        except ValueError:
            pass
    if api:
        overrides["api"] = api
    return overrides


def load_config(path: str | Path | None = None) -> dict:
    """Load config.yaml, apply .env and env-var overrides, and return a dict."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    cfg_path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = _deep_merge(cfg, _env_overrides())
    cfg["_root"] = str(PROJECT_ROOT)
    return cfg


def resolve_path(path: str | Path, cfg: dict | None = None) -> Path:
    """Resolve a path relative to the project root."""
    p = Path(path)
    if p.is_absolute():
        return p
    root = Path(cfg["_root"]) if cfg and cfg.get("_root") else PROJECT_ROOT
    return root / p


def llm_api_key(cfg: dict) -> str:
    """Read the LLM API key from the env var named in config. Never log it."""
    env_name = cfg["llm"].get("api_key_env", "OPENAI_API_KEY")
    return os.getenv(env_name, "").strip()


def llm_is_configured(cfg: dict) -> bool:
    provider = cfg["llm"].get("provider", "mock")
    if provider == "mock":
        return False
    return bool(llm_api_key(cfg))
