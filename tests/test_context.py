"""Chapter 4: the context budget profile, its reach, and the drills, offline."""

from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from deepagents.middleware.filesystem import FilesystemMiddleware
from deepagents.middleware.subagents import SubAgentMiddleware
from deepagents.middleware.summarization import SummarizationMiddleware
from langchain_anthropic import ChatAnthropic

from inquest import drills
from inquest.agent import build_inquest
from inquest.context import (
    BUDGET_FILE,
    ContextBudget,
    budget_middleware,
    chars_per_token,
    default_budget,
    load_budget,
    profile_against,
    profile_runs,
)
from inquest.fixtures import load_bundle
from inquest.run import fired
from inquest.tools import Sink


def _model() -> Any:
    chat: Any = ChatAnthropic
    return chat(model_name="claude-haiku-5-5", api_key="offline")


def test_the_default_budget_is_sized_to_the_window() -> None:
    b = default_budget(_model(), "claude-haiku-5-5")
    assert (b.window, b.billed_window) == (1_000_000, 100_000)
    assert (b.read_page, b.offload_tokens, b.read_clip_chars) == (100, 20_000, 80_000)
    # The kept tail alone is the size of the billed window.
    assert (b.tokens(b.trigger), b.tokens(b.keep)) == (850_000, 100_000)


def test_the_declared_offload_is_converted_to_the_harness_unit() -> None:
    main = load_budget(_model(), "claude-haiku-5-5", BUDGET_FILE)["main"]
    # 20,000 provider tokens at 1.96 characters a token, counted as len / 4.
    assert main.offload_tokens == 9_800
    assert main.read_clip_chars == 39_200
    assert (main.tokens(main.trigger), main.tokens(main.keep)) == (70_000, 20_000)


def _layers_per_agent(monkeypatch: pytest.MonkeyPatch, **build: Any) -> dict[str, list[Any]]:
    """Build Inquest and return each agent's middleware stack, by agent name."""
    import deepagents.graph

    graph: Any = deepagents.graph  # create_agent is imported there, not re-exported
    seen: dict[str, Any] = {}
    real = graph.create_agent

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen["main"] = kwargs["middleware"]
        return real(*args, **kwargs)

    monkeypatch.setattr(graph, "create_agent", spy)
    build_inquest(_model(), load_bundle("INC-001"), Sink(Path(tempfile.mkdtemp())), **build)
    out = {"main": list(seen["main"])}
    sub = next(m for m in seen["main"] if isinstance(m, SubAgentMiddleware))
    specs: list[Any] = list(sub._subagents)  # compiled specs carry the middleware key
    for spec in specs:
        out[spec["name"]] = list(spec["middleware"])
    return out


def test_the_budget_reaches_every_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    budgets = load_budget(_model(), "claude-haiku-5-5", BUDGET_FILE)
    main, sub = budget_middleware(budgets, _model())
    stacks = _layers_per_agent(monkeypatch, middleware=main, subagent_middleware=sub)
    assert set(stacks) == {
        "main", "general-purpose", "log-analyst", "deploy-historian", "metrics-reader"
    }
    for agent, layers in stacks.items():
        fs = [m for m in layers if isinstance(m, FilesystemMiddleware)]
        summ = [m for m in layers if isinstance(m, SummarizationMiddleware)]
        # One of each, replaced in place: the default layer is gone.
        assert len(fs) == 1 and len(summ) == 1, agent
        assert fs[0]._tool_token_limit_before_evict == 9_800, agent
        lc = summ[0]._lc_helper  # the LangChain summarizer it wraps
        assert lc.trigger == ("tokens", 70_000), agent
        assert lc.keep == ("tokens", 20_000), agent
        # Everything else as the harness's own factory sets it.
        assert lc.trim_tokens_to_summarize is None, agent
        assert summ[0]._truncate_args_trigger == ("fraction", 0.85), agent


def test_a_budget_passed_to_the_main_agent_alone_misses_three_subagents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    budgets = load_budget(_model(), "claude-haiku-5-5", BUDGET_FILE)
    main, _ = budget_middleware(budgets, _model())
    stacks = _layers_per_agent(monkeypatch, middleware=main)
    limits = {
        agent: next(m for m in layers if isinstance(m, FilesystemMiddleware))
        ._tool_token_limit_before_evict
        for agent, layers in stacks.items()
    }
    assert limits == {
        "main": 9_800, "general-purpose": 9_800,
        "log-analyst": 20_000, "deploy-historian": 20_000, "metrics-reader": 20_000,
    }


def test_a_default_read_of_inc013_shows_100_healthy_lines() -> None:
    r = drills.bounded_read()
    assert (r["log_lines"], r["first_fault_line"], r["fault_lines"]) == (16_996, 6_620, 326)
    assert not r["default_page_has_fault"]
    assert r["full_read_clipped"] and r["full_read_chars"] < 80_000
    assert not r["full_read_has_fault"]


def test_lowering_the_offload_lowers_the_read_clip() -> None:
    def context(model: Any) -> Any:
        b = ContextBudget("drill", 1_000_000, 100_000, 100, 5_000,
                          ("tokens", 850_000), ("tokens", 100_000))
        return budget_middleware({"main": b, "subagents": b}, model)

    state = drills._run(
        [drills._call("read_file", {"file_path": drills.LOG, "limit": 16_996}, 1),
         drills.REPORT],
        context=context,
    )
    assert len(drills._tool_text(state)[0]) < 20_000


def test_a_large_task_reply_is_offloaded_with_head_and_tail() -> None:
    r = drills.offload()
    assert r["saved_to"] == ["/large_tool_results/c1"]
    assert r["model_sees_chars"] < 2_000
    assert "[16986 lines truncated]" in r["preview"]
    assert fired({p: {} for p in r["saved_to"]})["offloads"] == 1


def test_summarization_shrinks_the_view_and_deletes_nothing() -> None:
    r = drills.summarize()
    assert r["summaries"] == 1 and r["history_sections"] == 1
    sent = r["tool_chars_sent_per_call"]
    assert sent[-1] < sent[-2]  # the view after the summary is smaller
    assert r["tool_results_in_state"] == 3 and r["first_page_still_in_state"]


def test_an_overflow_retries_with_the_read_head_sliced() -> None:
    r = drills.overflow()
    assert r["finished"] and r["summaries"] == 0
    rejected, retried = r["tool_chars_sent_per_call"][1:]
    assert retried < rejected / 10


def test_profile_and_ratio_read_records_and_counts() -> None:
    b = default_budget(_model(), "claude-haiku-5-5")
    records = [{"arm": "A", "trajectory": [
        {"agent": "main", "input_tokens": 5_000},
        {"agent": "log-analyst", "input_tokens": 9_000},
        {"agent": "main", "input_tokens": 7_000},
    ]}]
    p = profile_runs(records, b)
    assert p["main"].largest_prompt == 7_000 and p["main"].growth_median == 2_000
    assert p["log-analyst"].to_billed_window == 91_000
    assert chars_per_token({"a": "x" * 200}, lambda t: 100) == {"a": 2.0}


def test_runs_are_measured_against_the_budget_their_arm_loaded() -> None:
    budgets = load_budget(_model(), "claude-haiku-5-5", BUDGET_FILE)
    budgets["subagents"] = replace(budgets["subagents"], trigger=("tokens", 50_000))
    records = [{"arm": "a", "trajectory": [
        {"agent": "main", "input_tokens": 69_282},
        {"agent": "general-purpose", "input_tokens": 1_000},
        {"agent": "log-analyst", "input_tokens": 9_000},
    ]}]
    p = profile_against(records, budgets)
    # main and the general-purpose subagent against `main`, 70,000 in the file;
    # a declared subagent against `subagents`.
    assert p["main"].to_trigger == 718 and p["general-purpose"].to_trigger == 69_000
    assert p["log-analyst"].to_trigger == 41_000


def test_the_ledger_gains_three_context_rows() -> None:
    from inquest.ledger import inspect_defaults

    model = _model()
    agent = build_inquest(model, load_bundle("INC-001"), Sink(Path(tempfile.mkdtemp())))
    rows = {r.id: r.value for r in inspect_defaults(model, agent)}
    # 18 after Chapter 4; Chapter 5 adds context.artifacts_route and
    # context.checkpointer; Chapter 6 context.read_framing and
    # context.write_provenance; Chapter 7 plan.todo_validation; Chapter 8
    # delegate.main_tools and delegate.subagent_model; Chapter 9
    # delegate.async_supervision and delegate.async_delivery; Chapter 10
    # remember.skills_loading and remember.skills_integrity; Chapter 11
    # remember.memory_loading and remember.memory_writes; Chapter 12
    # act.policy_reach.
    assert len(rows) == 44
    assert rows["context.read_page"] == "100 lines; clipped at 80,000 characters"
    assert rows["context.summarization_keep"].startswith("100,000 tokens")
    assert rows["context.overflow_fallback"].startswith("on")
