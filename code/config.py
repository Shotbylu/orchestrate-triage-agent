"""Runtime settings. Secrets come only from environment variables or a local
secret file outside the repository; values are never printed or logged."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SECRET_FILE = Path.home() / ".config" / "nvidia" / "agent.env"
PLACEHOLDER_MARKERS = ("<", "YOUR_API_KEY", "changeme")


@dataclass(frozen=True)
class Settings:
    api_key: str | None
    base_url: str
    model: str
    temperature: float
    seed: int
    max_steps: int
    max_tokens: int
    request_timeout_s: float
    max_retries: int
    retry_deadline_s: float
    fallback_models: tuple[str, ...]
    workers: int
    data_dir: Path
    cache_dir: Path
    runs_dir: Path

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key) and not any(m in self.api_key for m in PLACEHOLDER_MARKERS)


def _parse_env_line(line: str) -> tuple[str, str] | None:
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None
    key, _, value = line.removeprefix("export ").partition("=")
    return key.strip(), value.strip().strip("'\"")


def load_secret_file(path: Path | None = None) -> bool:
    """Load KEY=VALUE lines into os.environ without overriding variables that
    are already set. Returns True when the file existed and was read."""
    target = path or Path(os.environ.get("NVIDIA_ENV_FILE", DEFAULT_SECRET_FILE))
    if not target.is_file():
        return False
    for raw in target.read_text(encoding="utf-8").splitlines():
        parsed = _parse_env_line(raw)
        if parsed and parsed[0] not in os.environ:
            os.environ[parsed[0]] = parsed[1]
    return True


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


# Tried in order only when the primary model is still overloaded after its
# retry budget. All are served by the same NVIDIA endpoint and key. Set
# AGENT_FALLBACK_MODELS="" to disable.
DEFAULT_FALLBACK_MODELS = "nvidia/nemotron-3-ultra-550b-a55b,z-ai/glm-5.3-flash"


def load_settings() -> Settings:
    load_secret_file()
    return Settings(
        api_key=os.environ.get("NVIDIA_API_KEY"),
        base_url=os.environ.get("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
        model=os.environ.get("AGENT_MODEL", "moonshotai/kimi-k3.1-pro"),
        temperature=float(os.environ.get("AGENT_TEMPERATURE", "0")),
        seed=_env_int("AGENT_SEED", 7),
        max_steps=_env_int("AGENT_MAX_STEPS", 8),
        max_tokens=_env_int("AGENT_MAX_TOKENS", 4096),
        request_timeout_s=float(os.environ.get("AGENT_TIMEOUT_S", "120")),
        max_retries=_env_int("AGENT_MAX_RETRIES", 8),
        retry_deadline_s=float(os.environ.get("AGENT_RETRY_DEADLINE_S", "180")),
        fallback_models=tuple(
            m.strip()
            for m in os.environ.get("AGENT_FALLBACK_MODELS", DEFAULT_FALLBACK_MODELS).split(",")
            if m.strip()
        ),
        workers=_env_int("AGENT_WORKERS", 4),
        data_dir=Path(os.environ.get("AGENT_DATA_DIR", REPO_ROOT / "data")),
        cache_dir=Path(os.environ.get("AGENT_CACHE_DIR", REPO_ROOT / ".cache" / "llm")),
        runs_dir=Path(os.environ.get("AGENT_RUNS_DIR", REPO_ROOT / "runs")),
    )
