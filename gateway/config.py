"""Gateway configuration: providers.toml (providers) + environment (secrets, tuning)."""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

MAX_TOKENS_PARAMS = ("max_tokens", "max_completion_tokens")
PROVIDER_NAME_RE = re.compile(r"[a-z0-9_-]{1,64}")
# extra_body may not override fields the gateway itself controls.
RESERVED_EXTRA_BODY_KEYS = frozenset({"model", "messages", "stream"})


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    base_url: str
    api_key_env: str
    model: str
    max_tokens_param: str
    timeout_s: float
    extra_body: dict[str, Any] = field(default_factory=dict)
    api_key: str | None = None
    disabled_reason: str | None = None

    @property
    def enabled(self) -> bool:
        return self.disabled_reason is None


@dataclass(frozen=True)
class Settings:
    providers: tuple[ProviderConfig, ...]
    total_timeout_s: float
    breaker_threshold: int
    breaker_cooldown_s: float

    @property
    def enabled_providers(self) -> tuple[ProviderConfig, ...]:
        return tuple(p for p in self.providers if p.enabled)


def _env_number(name: str, default: float, cast=float, minimum: float = 0) -> Any:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return cast(default)
    try:
        value = cast(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from None
    if value <= minimum:
        raise ConfigError(f"{name} must be > {minimum}")
    return value


def _parse_provider(index: int, raw: Any) -> ProviderConfig:
    where = f"providers[{index}]"
    if not isinstance(raw, dict):
        raise ConfigError(f"{where} must be a table")

    def req_str(key: str, allow_empty: bool = False) -> str:
        value = raw.get(key)
        if not isinstance(value, str) or (not allow_empty and not value.strip()):
            raise ConfigError(f"{where}.{key} must be a non-empty string")
        return value.strip()

    name = req_str("name")
    where = f"provider {name!r}"
    if not PROVIDER_NAME_RE.fullmatch(name):
        raise ConfigError(f"{where}: name must match [a-z0-9_-]{{1,64}}")

    base_url = req_str("base_url").rstrip("/")
    if not base_url.startswith(("http://", "https://")):
        raise ConfigError(f"{where}: base_url must start with http:// or https://")

    if "api_key_env" not in raw:
        raise ConfigError(f"{where}: api_key_env is required (use \"\" for no key)")
    api_key_env = req_str("api_key_env", allow_empty=True)

    model = req_str("model")

    max_tokens_param = req_str("max_tokens_param")
    if max_tokens_param not in MAX_TOKENS_PARAMS:
        raise ConfigError(f"{where}: max_tokens_param must be one of {MAX_TOKENS_PARAMS}")

    timeout_s = raw.get("timeout_s")
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
        raise ConfigError(f"{where}: timeout_s must be a number > 0")

    extra_body = raw.get("extra_body", {})
    if not isinstance(extra_body, dict):
        raise ConfigError(f"{where}: extra_body must be a table")
    reserved = RESERVED_EXTRA_BODY_KEYS & extra_body.keys()
    if reserved:
        raise ConfigError(f"{where}: extra_body may not set {sorted(reserved)}")

    api_key: str | None = None
    disabled_reason: str | None = None
    if api_key_env:
        api_key = os.environ.get(api_key_env, "").strip() or None
        if api_key is None:
            disabled_reason = f"missing env var {api_key_env}"

    return ProviderConfig(
        name=name,
        base_url=base_url,
        api_key_env=api_key_env,
        model=model,
        max_tokens_param=max_tokens_param,
        timeout_s=float(timeout_s),
        extra_body=dict(extra_body),
        api_key=api_key,
        disabled_reason=disabled_reason,
    )


def load_settings() -> Settings:
    # Explicitly set environment variables win over .env (tests rely on this).
    load_dotenv(override=False)

    path = Path(os.environ.get("GATEWAY_PROVIDERS_FILE", "").strip() or "providers.toml")
    try:
        with path.open("rb") as f:
            data = tomllib.load(f)
    except FileNotFoundError:
        raise ConfigError(f"providers file not found: {path}") from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"providers file {path} is not valid TOML: {e}") from None

    raw_providers = data.get("providers")
    if not isinstance(raw_providers, list) or not raw_providers:
        raise ConfigError(f"{path}: define at least one [[providers]] entry")

    providers = tuple(_parse_provider(i, p) for i, p in enumerate(raw_providers))
    names = [p.name for p in providers]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ConfigError(f"{path}: duplicate provider names {dupes}")
    if not any(p.enabled for p in providers):
        reasons = ", ".join(f"{p.name}: {p.disabled_reason}" for p in providers)
        raise ConfigError(f"no usable providers ({reasons})")

    return Settings(
        providers=providers,
        total_timeout_s=_env_number("GATEWAY_TOTAL_TIMEOUT_S", 45),
        breaker_threshold=_env_number("GATEWAY_BREAKER_THRESHOLD", 3, cast=int),
        breaker_cooldown_s=_env_number("GATEWAY_BREAKER_COOLDOWN_S", 30),
    )
