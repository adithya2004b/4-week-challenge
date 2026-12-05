"""Configuration read from environment variables (and an optional .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL = "claude-sonnet-5-5"
# Estimated list prices in USD per million tokens. These are ASSUMPTIONS used only for the
# cost estimate in the footer; override with DESK_PRICE_IN / DESK_PRICE_OUT.
DEFAULT_PRICE_IN = 3.00
DEFAULT_PRICE_OUT = 15.00


def load_dotenv(path: Path | None = None) -> None:
    """Minimal .env loader (KEY=VALUE lines). Real environment variables win."""
    path = path or Path.cwd() / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    provider: str          # "anthropic" or "mock"
    api_key: str | None
    model: str
    price_in: float
    price_out: float
    timeout_s: float
    max_attempts: int = 3
    base_backoff_s: float = 1.0

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        e = os.environ
        return cls(
            provider=e.get("DESK_PROVIDER", "anthropic").lower(),
            api_key=e.get("ANTHROPIC_API_KEY") or None,
            model=e.get("DESK_MODEL", DEFAULT_MODEL),
            price_in=float(e.get("DESK_PRICE_IN", DEFAULT_PRICE_IN)),
            price_out=float(e.get("DESK_PRICE_OUT", DEFAULT_PRICE_OUT)),
            timeout_s=float(e.get("DESK_TIMEOUT_S", 60)),
            base_backoff_s=float(e.get("DESK_BACKOFF_S", 1.0)),
        )
