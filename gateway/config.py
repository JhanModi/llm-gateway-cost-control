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

# Quality classes, lowest first. A tier is "degraded" when served by a lower class.
QUALITY_CLASSES = ("fast", "premium")
TIER_NAMES = ("fast", "premium")
AUTO = "auto"
MODEL_NAMES = (AUTO, *TIER_NAMES)

# Which router decides model="auto" (GATEWAY_AUTO_ROUTER).
AUTO_ROUTERS = ("rules_v1", "rules_v2", "llm_judge", "always_premium", "always_fast")
DEFAULT_AUTO_ROUTER = "rules_v1"
DEFAULT_JUDGE_TIMEOUT_MS = 1000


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
    quality: str
    max_context_tokens: int | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)
    api_key: str | None = None
    disabled_reason: str | None = None

    @property
    def enabled(self) -> bool:
        return self.disabled_reason is None


@dataclass(frozen=True)
class TierConfig:
    name: str
    providers: tuple[str, ...]
    allow_degraded: bool = True


@dataclass(frozen=True)
class Settings:
    providers: tuple[ProviderConfig, ...]
    tiers: dict[str, TierConfig]
    total_timeout_s: float
    breaker_threshold: int
    breaker_cooldown_s: float
    default_output_reserve: int
    auto_router: str = DEFAULT_AUTO_ROUTER
    judge_timeout_ms: int = DEFAULT_JUDGE_TIMEOUT_MS
    judge_provider: str | None = None   # None = first enabled fast-class provider of the fast tier

    def provider(self, name: str) -> ProviderConfig:
        return next(p for p in self.providers if p.name == name)

    def tier_providers(self, tier: str) -> tuple[ProviderConfig, ...]:
        """Enabled providers for a tier, in order, honouring allow_degraded."""
        cfg = self.tiers[tier]
        min_rank = QUALITY_CLASSES.index(tier) if not cfg.allow_degraded else 0
        out = []
        for name in cfg.providers:
            p = self.provider(name)
            if p.enabled and QUALITY_CLASSES.index(p.quality) >= min_rank:
                out.append(p)
        return tuple(out)

    def judge_provider_config(self) -> ProviderConfig | None:
        """Provider the llm_judge asks: GATEWAY_JUDGE_PROVIDER, else the first enabled
        fast-class provider in the fast tier. None if it is disabled / absent."""
        if self.judge_provider:
            p = self.provider(self.judge_provider)
            return p if p.enabled else None
        for name in self.tiers["fast"].providers:
            p = self.provider(name)
            if p.enabled and p.quality == "fast":
                return p
        return None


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

    quality = req_str("quality")
    if quality not in QUALITY_CLASSES:
        raise ConfigError(f"{where}: quality must be one of {QUALITY_CLASSES}")

    max_context = raw.get("max_context_tokens")
    if max_context is not None and (
        isinstance(max_context, bool) or not isinstance(max_context, int) or max_context <= 0
    ):
        raise ConfigError(f"{where}: max_context_tokens must be a positive integer")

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
        quality=quality,
        max_context_tokens=max_context,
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

    auto_router = os.environ.get("GATEWAY_AUTO_ROUTER", "").strip() or DEFAULT_AUTO_ROUTER
    if auto_router not in AUTO_ROUTERS:
        raise ConfigError(f"GATEWAY_AUTO_ROUTER must be one of {list(AUTO_ROUTERS)}, got {auto_router!r}")
    judge_provider = os.environ.get("GATEWAY_JUDGE_PROVIDER", "").strip() or None
    if judge_provider is not None and judge_provider not in names:
        raise ConfigError(f"GATEWAY_JUDGE_PROVIDER {judge_provider!r} is not a provider in {path}")

    return Settings(
        providers=providers,
        tiers=_parse_tiers(path, data.get("tiers"), set(names)),
        total_timeout_s=_env_number("GATEWAY_TOTAL_TIMEOUT_S", 45),
        breaker_threshold=_env_number("GATEWAY_BREAKER_THRESHOLD", 3, cast=int),
        breaker_cooldown_s=_env_number("GATEWAY_BREAKER_COOLDOWN_S", 30),
        default_output_reserve=_env_number("GATEWAY_DEFAULT_OUTPUT_RESERVE", 512, cast=int),
        auto_router=auto_router,
        judge_timeout_ms=_env_number("GATEWAY_JUDGE_TIMEOUT_MS", DEFAULT_JUDGE_TIMEOUT_MS, cast=int),
        judge_provider=judge_provider,
    )


def _parse_tiers(path: Path, raw: Any, provider_names: set[str]) -> dict[str, TierConfig]:
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: define [tiers.fast] and [tiers.premium]")
    unknown_tiers = sorted(set(raw) - set(TIER_NAMES))
    if unknown_tiers:
        raise ConfigError(f"{path}: unknown tiers {unknown_tiers}; valid: {list(TIER_NAMES)}")

    tiers = {}
    for name in TIER_NAMES:
        t = raw.get(name)
        if not isinstance(t, dict):
            raise ConfigError(f"{path}: missing [tiers.{name}]")
        plist = t.get("providers")
        if not isinstance(plist, list) or not plist or not all(isinstance(p, str) for p in plist):
            raise ConfigError(f"tier {name!r}: providers must be a non-empty list of names")
        unknown = sorted(set(plist) - provider_names)
        if unknown:
            raise ConfigError(f"tier {name!r}: unknown providers {unknown}")
        if len(set(plist)) != len(plist):
            raise ConfigError(f"tier {name!r}: providers listed more than once")
        allow = t.get("allow_degraded", True)
        if not isinstance(allow, bool):
            raise ConfigError(f"tier {name!r}: allow_degraded must be true or false")
        tiers[name] = TierConfig(name=name, providers=tuple(plist), allow_degraded=allow)
    return tiers
