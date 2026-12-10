from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import REPO_ROOT  # noqa: E402
from corpus import Corpus  # noqa: E402
from llm import AssistantTurn, ToolCall  # noqa: E402
from retrieval import BM25Index  # noqa: E402


@pytest.fixture(scope="session")
def corpus() -> Corpus:
    return Corpus.from_dir(REPO_ROOT / "data")


@pytest.fixture(scope="session")
def index(corpus: Corpus) -> BM25Index:
    return BM25Index(corpus)


def call(name: str, **arguments: object) -> AssistantTurn:
    raw = json.dumps(arguments)
    return AssistantTurn(content="", tool_calls=(ToolCall(f"c_{name}", name, arguments, raw),))


class ScriptedModel:
    """Fake ChatModel that replays a fixed list of turns and records requests."""

    def __init__(self, turns: list[AssistantTurn]):
        self.turns = list(turns)
        self.requests: list[list[dict[str, object]]] = []

    def complete(self, messages, tools, tool_choice) -> AssistantTurn:
        self.requests.append(list(messages))
        if not self.turns:
            return AssistantTurn(content="(no more scripted turns)")
        return self.turns.pop(0)
