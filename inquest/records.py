"""Run records: one JSON line per run, and the callback that counts what the run spent."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

# Dollars per million tokens (input, output), at the uncached list rate on 2026-11-13.
RATES: dict[str, tuple[float, float]] = {
    "gpt-oss:20b-cloud": (0.07, 0.30),
    "gpt-oss:120b-cloud": (0.15, 0.60),
    "claude-haiku-5-5": (0.10, 0.50),
    "qwen3:4b": (0.0, 0.0),
}


class Usage(BaseCallbackHandler):
    """Counts model calls, tokens, and tool calls across the main agent and every subagent."""

    def __init__(self) -> None:
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.largest_prompt = 0
        self.tools: list[str] = []

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        for generations in response.generations:
            for g in generations:
                message = getattr(g, "message", None)
                usage = getattr(message, "usage_metadata", None) or {}
                self.calls += 1
                self.input_tokens += int(usage.get("input_tokens", 0))
                self.output_tokens += int(usage.get("output_tokens", 0))
                self.largest_prompt = max(self.largest_prompt, int(usage.get("input_tokens", 0)))
                self.tools += [tc["name"] for tc in getattr(message, "tool_calls", None) or []]


@dataclass
class RunRecord:
    incident: str
    arm: str
    model: str
    repeat: int
    correct: bool
    cites_evidence: bool
    parsed: bool
    model_calls: int
    input_tokens: int
    output_tokens: int
    largest_prompt: int
    seconds: float
    tool_calls: int
    tools: dict[str, int]
    actions: dict[str, int]
    cost_usd: float
    error: str | None = None
    notes: dict[str, Any] = field(default_factory=dict)


def cost(model: str, input_tokens: int, output_tokens: int) -> float:
    rate_in, rate_out = RATES.get(model, (0.0, 0.0))
    return round(input_tokens * rate_in / 1e6 + output_tokens * rate_out / 1e6, 6)


def append(path: Path, record: RunRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(record)) + "\n")


def read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
