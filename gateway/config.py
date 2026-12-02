"""Gateway configuration, read from environment variables (and .env)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from urllib.parse import urlparse

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    upstream_base_url: str
    upstream_api_key: str
    upstream_model: str
    provider_name: str
    timeout_s: float


def load_settings() -> Settings:
    # Explicitly set environment variables win over .env (tests rely on this).
    load_dotenv(override=False)

    base_url = os.environ.get("UPSTREAM_BASE_URL", "").strip().rstrip("/")
    api_key = os.environ.get("UPSTREAM_API_KEY", "").strip()
    model = os.environ.get("UPSTREAM_MODEL", "").strip()

    missing = [
        name
        for name, value in (
            ("UPSTREAM_BASE_URL", base_url),
            ("UPSTREAM_API_KEY", api_key),
            ("UPSTREAM_MODEL", model),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")

    provider = os.environ.get("UPSTREAM_PROVIDER_NAME", "").strip()
    if not provider:
        provider = urlparse(base_url).hostname or "upstream"

    timeout_raw = os.environ.get("UPSTREAM_TIMEOUT_S", "").strip() or "30"
    timeout_s = float(timeout_raw)

    return Settings(
        upstream_base_url=base_url,
        upstream_api_key=api_key,
        upstream_model=model,
        provider_name=provider,
        timeout_s=timeout_s,
    )
