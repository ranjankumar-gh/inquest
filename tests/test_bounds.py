"""Chapter 14: the run's budget, the meter, the stop, the per-task bound, the approval
loop under the budget, the tenant window, and the replay. Every test runs on a scripted
model with no key and no model call; the two cases on a local Agent Server are marked
`server`."""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from inquest import bounds_drill as drill
from inquest.bounds import (
    TASK_STOPPED,
    Bounds,
    BoundsError,
    RunLimits,
    Stopped,
    TaskLimits,
    refuse_window,
    replay_one,
    worst_call,
)
from inquest.diff import ARMS, finished
from inquest.records import RATES

HAS_SERVER = importlib.util.find_spec("langgraph_api") is not None


def _passes(case: Any) -> bool:
    checks, _ = case()
    return checks is not None and all(checks.values())


def _misses(case: Any) -> bool:
    checks, _ = case()
    return checks is not None and not all(checks.values())


# -- the file --


def test_every_run_number_is_at_or_above_its_derivation() -> None:
    b = Bounds.load()
    d = b.derived()
    assert (b.run.model_calls, d["model_calls"]) == (100, 97)
    assert b.run.tokens == d["tokens"] == 21_800_000
    assert d["per_call_dollars"] == 0.07525 and (b.run.dollars or 0) >= d["dollars"]
    assert b.run.active_seconds == d["active_seconds"] == 300
    assert (b.task.model_calls, b.task.seconds, b.request_timeout) == (12, 120, 60)


def test_a_number_below_its_derivation_is_refused(tmp_path: Path) -> None:
    text = (Path(__file__).resolve().parents[1] / "bounds.yml").read_text(encoding="utf-8")
    path = tmp_path / "bounds.yml"
    path.write_text(text.replace("active_seconds: 300", "active_seconds: 200"), encoding="utf-8")
    with pytest.raises(BoundsError, match="below its derivation"):
        Bounds.load(path)


def test_a_tenant_gets_its_own_budget_and_window() -> None:
    bw = Bounds.load(tenant="brightwater")
    assert (bw.run.model_calls, bw.run.active_seconds, bw.daily_dollars) == (60, 180, 20.0)
    assert refuse_window(bw, "brightwater", 15.48) is None
    refused = refuse_window(bw, "brightwater", 15.49)
    assert refused is not None and refused.endswith("no run started")
    assert Bounds.load(tenant="halyard").daily_dollars is None


def test_the_recursion_limit_is_derived_from_the_run() -> None:
    assert Bounds.load().recursion_limit == 100 * 4 + 20


def test_the_dearest_call_prices_the_prompt_at_the_cache_write_rate() -> None:
    rate = RATES["claude-haiku-5-5"]
    assert worst_call(rate, 90_000, 0) == pytest.approx(90_000 * 0.10 * 1.25 / 1e6)
    assert worst_call(rate, 0, 128_000) == pytest.approx(0.064)


# -- the arm --


def test_the_bounds_arm_is_the_approval_arm_plus_the_bounds() -> None:
    a, b = ARMS["approval"], ARMS["bounds"]
    assert b.bounds == "bounds.yml" and a.bounds is None
    assert replace(b, name="approval", bounds=None) == replace(a, overrides=b.overrides, context=b.context)


def test_the_bounds_change_no_request_until_they_fire() -> None:
    assert _passes(drill.no_request_change)


def test_a_stopped_run_records_no_answer_and_is_not_rerun() -> None:
    assert _passes(drill.the_record)
    assert finished([{"error": "Stopped: model_calls: 100 calls"}])
    assert not finished([{"error": "Tripped: watchdog: step limit 200 model calls"}])


@pytest.mark.parametrize("error, runs", [
    ("Stopped: operator: stop_after task+3s", 1),
    ("Tripped: watchdog: step limit 200 model calls", 2),
])
def test_run_arm_reruns_a_failed_run_but_not_a_stopped_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: str, runs: int
) -> None:
    import inquest.run
    from inquest.diff import run_arm
    from inquest.records import read
    from tests.fakes import final_report, scripted

    def model() -> Any:
        return scripted(final_report("INC-001", "config_change", "checkout-api", "deploys.json"))

    base = inquest.run.run_incident(model, "scripted", "INC-001", budget_path=None)
    fired = {"fired": "operator"} if error.startswith("Stopped: ") else {}
    monkeypatch.setattr(inquest.run, "run_incident",
                        lambda *a, **k: replace(base, error=error, bounds=fired))
    out = tmp_path / "batch.jsonl"
    run_arm(model, "scripted", ARMS["defaults"], out, ["INC-001"], [1], budget_path=None)
    assert len(read(out)) == runs


# -- the meter, the check and the stop --


def test_one_meter_counts_every_agent_and_task_call() -> None:
    assert _passes(drill.one_meter)


def test_the_count_spans_approval_resumes() -> None:
    assert _passes(drill.spans_resumes)


def test_the_check_reserves_the_next_call() -> None:
    assert _passes(drill.reserves)


def test_a_task_over_its_budget_ends_with_the_stated_result() -> None:
    checks, info = drill.task_budget()
    assert checks is not None and all(checks.values())
    assert TASK_STOPPED.format(limit="3 model calls").startswith("stopped: this task's budget")


def test_the_active_clock_leaves_out_the_approver() -> None:
    assert _passes(drill.active_clock)


def test_the_stop_reaches_every_route_and_exit() -> None:
    assert _passes(drill.stop_every_route)


def test_a_stop_answers_the_pending_approval() -> None:
    assert _passes(drill.stop_pending)


def test_main_s_derived_limit_is_the_backstop() -> None:
    assert _passes(drill.recursion_backstop)


def test_stopped_names_its_reason() -> None:
    assert str(Stopped("dollars: $7.53")) == "dollars: $7.53"


# -- the controls fail first --


@pytest.mark.parametrize("case", [drill.main_limit_control, drill.resume_control, drill.receipt_control,
                                  drill.spec_limit_control, drill.timeout_control])
def test_each_control_misses(case: Any) -> None:
    assert _misses(case)


# -- the replay --


def _record(calls: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
    return {"incident": "INC-002", "arm": "x", "repeat": 1, "model": "claude-haiku-5-5",
            "trajectory": calls, "seconds": 30.0, "tenant": "halyard", **kw}


def test_the_replay_stops_before_the_call_that_would_cross() -> None:
    call = {"agent": "main", "input_tokens": 10_000, "output_tokens": 200, "cache_read": 9_000}
    rep = replay_one(_record([call] * 200), Bounds.load())
    assert (rep.fired, rep.at_call) == ("model_calls", 101)
    assert replay_one(_record([call] * 30), Bounds.load()).fired is None


def test_the_replay_counts_task_segments_over_the_per_task_bound() -> None:
    sub = {"agent": "log-analyst", "input_tokens": 5_000, "output_tokens": 100}
    main = {"agent": "main", "input_tokens": 5_000, "output_tokens": 100}
    assert replay_one(_record([main, *[sub] * 13, main]), Bounds.load()).tasks == 1
    assert replay_one(_record([main, *[sub] * 12, main]), Bounds.load()).tasks == 0


def test_the_replay_reads_active_seconds_from_the_run() -> None:
    call = {"agent": "main", "input_tokens": 1_000, "output_tokens": 10}
    assert replay_one(_record([call], seconds=301.0), Bounds.load()).fired == "active_seconds"


def test_an_inline_bounds_has_no_derivation_to_check() -> None:
    b = Bounds(run=RunLimits(5), task=TaskLimits(2))
    b.check()
    assert b.derived() == {} and b.__fingerprint__() == "bounds:inline"


@pytest.mark.server
@pytest.mark.skipif(not HAS_SERVER, reason="the local Agent Server needs `uv sync --group async`")
def test_the_reap_runs_from_the_finally_on_the_server() -> None:
    from inquest.async_server import ASYNC, DRILL_GRAPH, local_server

    before = ASYNC.graph
    ASYNC.graph = DRILL_GRAPH
    try:
        with local_server("async"):
            assert _passes(drill.async_route)
            assert _misses(drill.after_agent_control)
    finally:
        ASYNC.graph = before
