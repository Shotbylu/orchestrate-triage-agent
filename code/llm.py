"""Chat-model client for NVIDIA's OpenAI-compatible endpoint (default model:
moonshotai/kimi-k3.1-pro), plus a content-addressed disk cache so repeated runs
on the same inputs are reproducible and free."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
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


def turn_from_payload(payload: dict[str, object]) -> AssistantTurn:
    calls = []
    for i, call in enumerate(payload.get("tool_calls") or []):
        fn = call.get("function", {})
        raw = fn.get("arguments") or "{}"
        args, error = _parse_arguments(raw)
        calls.append(ToolCall(call.get("id") or f"call_{i}", fn.get("name", ""), args, raw, error))
    return AssistantTurn(content=str(payload.get("content") or ""), tool_calls=tuple(calls))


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
            max_retries=settings.max_retries,  # SDK retries 429/5xx/connection errors with backoff
        )
        self._settings = settings
        self._cache_dir = settings.cache_dir
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, request: dict[str, object]) -> Path:
        digest = hashlib.sha256(json.dumps(request, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        return self._cache_dir / f"{digest}.json"

    def complete(
        self, messages: list[dict[str, object]], tools: list[dict[str, object]], tool_choice: object
    ) -> AssistantTurn:
        request = {
            "model": self._settings.model,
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
            return turn_from_payload(cached)

        response = self._client.chat.completions.create(**request)
        message = response.choices[0].message
        payload = {
            "content": message.content or "",
            "tool_calls": [
                {"id": c.id, "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in (message.tool_calls or [])
            ],
        }
        self._write_cache(cache_file, payload)
        return turn_from_payload(payload)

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
