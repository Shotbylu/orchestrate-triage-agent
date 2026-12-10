"""Chat-model client for NVIDIA's OpenAI-compatible endpoint (default model:
moonshotai/kimi-k3.1-pro), plus a content-addressed disk cache so repeated runs
on the same inputs are reproducible and free."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from config import Settings

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    name: str
    arguments: dict[str, object]
    raw_arguments: str
    parse_error: str | None = None


@dataclass(frozen=True)
class AssistantTurn:
    content: str
    tool_calls: tuple[ToolCall, ...] = field(default_factory=tuple)
    model: str = ""  # which model produced this turn (audit only, not sent back)

    def as_message(self) -> dict[str, object]:
        message: dict[str, object] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            message["tool_calls"] = [
                {"id": c.call_id, "type": "function", "function": {"name": c.name, "arguments": c.raw_arguments}}
                for c in self.tool_calls
            ]
        return message


class ChatModel(Protocol):
    def complete(
        self, messages: list[dict[str, object]], tools: list[dict[str, object]], tool_choice: object
    ) -> AssistantTurn: ...


def _parse_arguments(raw: str) -> tuple[dict[str, object], str | None]:
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError as exc:
        return {}, f"arguments are not valid JSON: {exc.msg}"
    if not isinstance(parsed, dict):
        return {}, "arguments must be a JSON object"
    return parsed, None


def turn_from_payload(payload: dict[str, object], model: str = "") -> AssistantTurn:
    calls = []
    for i, call in enumerate(payload.get("tool_calls") or []):
        fn = call.get("function", {})
        raw = fn.get("arguments") or "{}"
        args, error = _parse_arguments(raw)
        calls.append(ToolCall(call.get("id") or f"call_{i}", fn.get("name", ""), args, raw, error))
    return AssistantTurn(content=str(payload.get("content") or ""), tool_calls=tuple(calls), model=model)


DEMOTE_SECONDS = 300.0
TRANSIENT_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


def is_transient(exc: BaseException) -> bool:
    """Provider overload, rate limits, timeouts and dropped connections are
    worth waiting out; auth errors and bad requests are not."""
    if getattr(exc, "status_code", None) in TRANSIENT_STATUS:
        return True
    return type(exc).__name__ in {"APIConnectionError", "APITimeoutError", "ConnectError", "ReadTimeout"}


def backoff_delay(attempt: int, retry_after: float | None, base: float = 4.0, cap: float = 60.0) -> float:
    """Exponential backoff with full jitter, so parallel workers that were
    rejected together do not all retry in the same second."""
    if retry_after is not None:
        return min(cap, max(0.0, retry_after))
    return random.uniform(base / 2, min(cap, base * 2**attempt))


def _retry_after(exc: BaseException) -> float | None:
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    try:
        return float(headers.get("retry-after"))
    except (TypeError, ValueError):
        return None


def call_with_retries(
    fn: Callable[[], object],
    max_retries: int,
    deadline_s: float,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> object:
    """Run fn, retrying transient provider errors until max_retries or the
    deadline. Shared free endpoints return 503 "queue max_wait_ms limit
    reached" under load; the SDK's few short retries were not enough."""
    started = clock()
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - re-raised unless transient
            if not is_transient(exc) or attempt >= max_retries:
                raise
            delay = backoff_delay(attempt, _retry_after(exc))
            if clock() - started + delay > deadline_s:
                raise
            log.warning("provider error (%s), retry %d/%d in %.0fs", getattr(exc, "status_code", type(exc).__name__), attempt + 1, max_retries, delay)
            sleep(delay)
            attempt += 1


class NvidiaChatModel:
    def __init__(self, settings: Settings):
        if not settings.has_api_key:
            raise RuntimeError(
                "NVIDIA_API_KEY is not configured. Put it in ~/.config/nvidia/agent.env "
                "(or export it) and re-run. The key is never printed."
            )
        from openai import OpenAI  # imported lazily so offline commands work without it

        self._client = OpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
            timeout=settings.request_timeout_s,
            max_retries=0,  # retries are handled by call_with_retries with longer, jittered backoff
        )
        self._settings = settings
        self._models = (settings.model, *[m for m in settings.fallback_models if m != settings.model])
        self._demoted_until: dict[str, float] = {}
        self._demoted_lock = threading.Lock()
        self._cache_dir = settings.cache_dir
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, request: dict[str, object]) -> Path:
        digest = hashlib.sha256(json.dumps(request, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        return self._cache_dir / f"{digest}.json"

    def complete(
        self, messages: list[dict[str, object]], tools: list[dict[str, object]], tool_choice: object
    ) -> AssistantTurn:
        last_error: Exception | None = None
        for model in self._model_order():
            try:
                return self._complete_with(model, messages, tools, tool_choice)
            except Exception as exc:  # noqa: BLE001 - re-raised below unless a backup can take over
                status = getattr(exc, "status_code", None)
                if not (is_transient(exc) or status == 404) or model == self._models[-1]:
                    raise
                log.warning("model %s unavailable (%s); switching to next model", model, status or type(exc).__name__)
                with self._demoted_lock:
                    self._demoted_until[model] = time.monotonic() + DEMOTE_SECONDS
                last_error = exc
        raise last_error or RuntimeError("no model configured")

    def _model_order(self) -> list[str]:
        """Primary first, but a model that just failed is tried last for a few
        minutes so every call does not wait out the same overloaded queue."""
        now = time.monotonic()
        with self._demoted_lock:
            healthy = [m for m in self._models if self._demoted_until.get(m, 0) <= now]
            demoted = [m for m in self._models if m not in healthy]
        return healthy + demoted

    def _complete_with(
        self, model: str, messages: list[dict[str, object]], tools: list[dict[str, object]], tool_choice: object
    ) -> AssistantTurn:
        request = {
            "model": model,
            "messages": messages,
            "tools": tools,
            "tool_choice": tool_choice,
            "temperature": self._settings.temperature,
            "seed": self._settings.seed,
            "max_tokens": self._settings.max_tokens,
        }
        cache_file = self._cache_path(request)
        cached = self._read_cache(cache_file)
        if cached is not None:
            return turn_from_payload(cached, model)

        response = call_with_retries(
            lambda: self._client.chat.completions.create(**request),
            self._settings.max_retries,
            self._settings.retry_deadline_s,
        )
        message = response.choices[0].message
        payload = {
            "content": message.content or "",
            "tool_calls": [
                {"id": c.id, "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in (message.tool_calls or [])
            ],
        }
        self._write_cache(cache_file, payload)
        return turn_from_payload(payload, model)

    @staticmethod
    def _read_cache(path: Path) -> dict[str, object] | None:
        """A missing or unreadable cache entry is a miss, never an error."""
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    @staticmethod
    def _write_cache(path: Path, payload: dict[str, object]) -> None:
        """Atomic write (temp file + rename) so concurrent workers or a crash
        can never leave a half-written entry behind."""
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp") as tmp:
            json.dump(payload, tmp, ensure_ascii=False)
        os.replace(tmp.name, path)
