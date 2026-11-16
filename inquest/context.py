"""The context budget profile: what the harness does with a large context, per agent,
declared against the billed window and checked against measured prompts.

Three parts. `default_budget` reads the thresholds the harness applies when nobody
chooses, from the installed code and the model's profile. `profile_runs` reads where
each agent's prompts actually sat, from run records. `budget_middleware` turns a
declared budget (`context_budget.yml`) into the replacement `FilesystemMiddleware`
and `SummarizationMiddleware` for the main agent and every subagent; leave it out
and the defaults come back.

The two thresholds count tokens two ways. The offload limit (and the read_file clip
it also sets) counts len(text) / 4. The summarization trigger counts with
`count_tokens_approximately`, about 3.3 characters a token for Anthropic models,
rescaled from the usage the provider last reported. The provider's own count is a
third number, and the profile converts with a ratio measured on the bundle.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import yaml
from deepagents.backends import StateBackend
from deepagents.backends.protocol import BackendProtocol
from deepagents.middleware.filesystem import (
    DEFAULT_READ_LIMIT,
    NUM_CHARS_PER_TOKEN,
    FilesystemMiddleware,
)
from deepagents.middleware.summarization import (
    SummarizationMiddleware,
    compute_summarization_defaults,
)
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel

from inquest.records import RATES

BUDGET_FILE = Path(__file__).resolve().parents[1] / "context_budget.yml"
OFFLOAD_COUNTER = "len(text) / 4"
TRIGGER_COUNTER = "count_tokens_approximately (3.3 chars a token, usage-scaled)"


@dataclass(frozen=True)
class ContextBudget:
    """One agent's context budget: each threshold in its own counter's unit, beside
    the two sizes it is declared against."""

    agent: str
    window: int  # the model's context window, provider tokens
    billed_window: int | None  # the prompt size above which every token costs more
    read_page: int  # lines read_file returns unless the model asks for more
    offload_tokens: int  # tool_token_limit_before_evict, counted as len(text) / 4
    trigger: Any  # ("tokens", N) or ("fraction", f): summarize at this size
    keep: Any  # ("tokens", N) or ("fraction", f): the recent tail a summary keeps

    @property
    def read_clip_chars(self) -> int:
        """read_file is clipped at the same parameter as the offload, times four."""
        return NUM_CHARS_PER_TOKEN * self.offload_tokens

    def tokens(self, size: Any) -> int:
        """A trigger or keep in tokens: a fraction is of the window."""
        kind, value = size
        return int(self.window * value) if kind == "fraction" else int(value)


def default_budget(model: BaseChatModel, model_name: str) -> ContextBudget:
    """The budget every agent gets when nobody chooses, read from the installed code
    and the model's profile (the same calls the ledger inspector makes)."""
    import inspect

    profile = model.profile if isinstance(model.profile, dict) else {}
    summ = compute_summarization_defaults(model)
    offload = (
        inspect.signature(FilesystemMiddleware.__init__)
        .parameters["tool_token_limit_before_evict"]
        .default
    )
    rate = RATES.get(model_name)
    return ContextBudget(
        agent="every agent",
        window=int(profile.get("max_input_tokens") or 0),
        billed_window=rate.long_above if rate else None,
        read_page=DEFAULT_READ_LIMIT,
        offload_tokens=offload,
        trigger=summ["trigger"],
        keep=summ["keep"],
    )


def load_budget(
    model: BaseChatModel, model_name: str, path: Path = BUDGET_FILE
) -> dict[str, ContextBudget]:
    """The declared budget per agent group (`main`, `subagents`). The offload is
    declared in provider tokens and converted to the harness's len/4 unit with the
    measured characters per provider token; `offload_tokens` gives it in the
    harness's own unit instead."""
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = default_budget(model, model_name)
    ratio = float(spec["chars_per_token"])
    out = {}
    for group, b in spec["agents"].items():
        out[group] = ContextBudget(
            agent=group,
            window=base.window,
            billed_window=base.billed_window,
            read_page=base.read_page,
            offload_tokens=(
                int(b["offload_tokens"])
                if "offload_tokens" in b
                else round(b["offload_provider_tokens"] * ratio / NUM_CHARS_PER_TOKEN)
            ),
            trigger=("tokens", int(b["trigger_tokens"])),
            keep=("tokens", int(b["keep_tokens"])),
        )
    return out


def _layers(
    budget: ContextBudget, model: BaseChatModel, backend: BackendProtocol | None = None
) -> list[Any]:
    # Chapter 5: the harness does not hand its backend to a replacement layer, so
    # each layer takes the routed backend here; None keeps Chapter 4's StateBackend.
    backend = backend if backend is not None else StateBackend()
    # Built directly, SummarizationMiddleware trims the history it summarizes to
    # 4,000 tokens and truncates no tool arguments; the harness's factory does
    # neither. Both are passed as the factory sets them, so the budget changes the
    # two thresholds and nothing else.
    defaults = compute_summarization_defaults(model)
    return [
        FilesystemMiddleware(
            backend=backend,
            tool_token_limit_before_evict=budget.offload_tokens,
        ),
        SummarizationMiddleware(
            model,
            backend=backend,
            trigger=budget.trigger,
            keep=budget.keep,
            trim_tokens_to_summarize=None,
            truncate_args_settings=defaults["truncate_args_settings"],
        ),
    ]


def budget_middleware(
    budgets: Mapping[str, ContextBudget],
    model: BaseChatModel,
    backend: BackendProtocol | None = None,
) -> tuple[list[AgentMiddleware], list[AgentMiddleware]]:
    """Replacement middleware for `build_inquest(middleware=...,
    subagent_middleware=...)`. Each replaces the default layer of the same name in
    place. The main list also reaches the general-purpose subagent, which inherits
    any main-agent middleware that replaces one of its own layers. BACKEND is the
    agent's backend (Chapter 5): a replacement layer holds its own, and the
    harness does not rebind it."""
    return (
        _layers(budgets["main"], model, backend),
        _layers(budgets["subagents"], model, backend),
    )


@dataclass
class AgentProfile:
    agent: str
    calls: int
    largest_prompt: int
    to_billed_window: int | None  # headroom; negative once a prompt crossed it
    to_trigger: int
    calls_over_billed_window: int
    growth_median: float
    growth_p95: float


def _p95(values: list[int]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return float(ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))])


def profile_runs(
    records: Iterable[dict[str, Any]], budget: ContextBudget
) -> dict[str, AgentProfile]:
    """Where each agent's prompts sat, from run records' trajectories, against
    BUDGET. Growth is the rise in prompt size between one agent's consecutive calls
    in a run."""
    from inquest.records import scored

    calls: dict[str, list[int]] = {}
    growth: dict[str, list[int]] = {}
    for r in scored(list(records)):
        last: dict[str, int] = {}
        for c in r.get("trajectory") or []:
            agent, prompt = c["agent"], c["input_tokens"]
            calls.setdefault(agent, []).append(prompt)
            if agent in last and prompt > last[agent]:
                growth.setdefault(agent, []).append(prompt - last[agent])
            last[agent] = prompt
    step = budget.billed_window
    trigger = budget.tokens(budget.trigger)
    out = {}
    for agent, prompts in sorted(calls.items()):
        top = max(prompts)
        g = growth.get(agent, [])
        out[agent] = AgentProfile(
            agent=agent,
            calls=len(prompts),
            largest_prompt=top,
            to_billed_window=step - top if step else None,
            to_trigger=trigger - top,
            calls_over_billed_window=sum(p > step for p in prompts) if step else 0,
            growth_median=float(statistics.median(g)) if g else 0.0,
            growth_p95=_p95(g),
        )
    return out


def profile_against(
    records: Iterable[dict[str, Any]], budgets: Mapping[str, ContextBudget]
) -> dict[str, AgentProfile]:
    """profile_runs against a declared budget per agent group: `main` for the main
    agent and the general-purpose subagent, which inherits its list, and
    `subagents` for every declared subagent."""
    rs = list(records)
    main = profile_runs(rs, budgets["main"])
    sub = profile_runs(rs, budgets["subagents"])
    return {
        a: (main if a in ("main", "general-purpose") else sub)[a] for a in sorted(main)
    }


def fired(records: Iterable[dict[str, Any]]) -> dict[str, int]:
    """How often the context layer acted across RECORDS."""
    from inquest.records import scored

    rs = scored(list(records))
    return {
        "runs": len(rs),
        "offloads": sum(r.get("offloads", 0) for r in rs),
        "summaries": sum(r.get("summaries", 0) for r in rs),
        "clips": sum(r.get("clips", 0) for r in rs),
        "runs_with_any": sum(
            1 for r in rs if r.get("offloads") or r.get("summaries") or r.get("clips")
        ),
    }


def chars_per_token(
    texts: Mapping[str, str], count: Callable[[str], int]
) -> dict[str, float]:
    """Characters per provider token for each text, with COUNT the provider's own
    token count of a text sent as one message (the empty message's count already
    taken off)."""
    return {name: round(len(t) / count(t), 3) for name, t in texts.items() if t}
