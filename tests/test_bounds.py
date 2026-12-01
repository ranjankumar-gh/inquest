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
    call_distribution_lines,
    nearest_rank,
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


def test_nearest_rank_takes_the_smallest_value_covering_the_percentile() -> None:
    assert nearest_rank(list(range(1, 101)), 99) == 99
    assert nearest_rank([5, 1, 3], 99) == 5
    assert nearest_rank([7], 50) == 7


def test_the_call_distribution_keeps_one_model_and_drops_warmups(tmp_path: Path) -> None:
    import json

    rows = [{"incident": "INC-001", "arm": "warmup", "model": "claude-haiku-5-5", "model_calls": 90},
            {"incident": "INC-001", "arm": "A", "model": "claude-haiku-5-5", "model_calls": 14},
            {"incident": "INC-002", "arm": "A", "model": "claude-haiku-5-5", "model_calls": 40,
             "error": "boom"},
            {"incident": "INC-002", "arm": "A", "model": "gpt-oss:20b-cloud", "model_calls": 200},
            {"ticket": "T-01", "design": "graph", "model": "claude-haiku-5-5", "model_calls": 1}]
    f = tmp_path / "runs.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    lines = call_distribution_lines([str(f)])
    assert "all: 3 runs (2 incident runs, 1 other)" in lines
    assert lines[-1] == "median 14 calls; 99th percentile 40; largest without an error 14"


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


# -- the ledger readers, wired into inspect_defaults --

OWN_ROWS = ("own.recursion_limit", "own.run_bounds", "own.subagent_budget", "own.run_deadline",
            "own.stop_reach")


def _report_model() -> Any:
    from inquest.skills_drill import Recording, _report

    return Recording(messages=iter([_report()]))


def _bounds_build(model: Any) -> Any:
    """The approval build with the bounds arm's TaskBudget on the main agent."""
    from langgraph.checkpoint.memory import InMemorySaver

    from inquest.agent import ACT_PROMPT
    from inquest.approvals import shipped_gates
    from inquest.authority import authority_build, shipped
    from inquest.bounds import RunMeter, RunStop, TaskBudget

    gates = shipped_gates()
    meter = RunMeter(Bounds.load(), RunStop())
    agent, _ = authority_build(
        model, shipped(), middleware=[TaskBudget(meter)],
        overrides={"interrupt_on": gates.per_agent["main"], "checkpointer": InMemorySaver(),
                   "main_prompt": ACT_PROMPT},
        spec_overrides=gates.spec_overrides(),
    )
    return agent


def test_the_own_row_readers_read_the_built_graph() -> None:
    from types import SimpleNamespace

    from inquest.approvals import approval_build
    from inquest.bounds import (
        recursion_limit_value,
        run_bounds_value,
        run_deadline_value,
        stop_reach_value,
        subagent_budget_value,
    )

    bounded = _bounds_build(_report_model())
    plain = approval_build(_report_model())
    timed = SimpleNamespace(default_request_timeout=60)
    assert recursion_limit_value(bounded) == (
        "main's limit derived as 420 on every invoke, every subagent at 9,999")
    assert run_bounds_value(bounded) == (
        "bounds.yml: 100 calls, 21,800,000 tokens, $7.53, 300 active seconds, one meter for "
        "every agent, task call, and resume, checked before each call")
    assert subagent_budget_value(bounded) == (
        "12 calls and 120 seconds per task call, ended with a stated result")
    assert run_deadline_value(timed, bounded) == (
        "300 agent-active seconds, approval waits excluded, and a 60-second request timeout")
    assert stop_reach_value(bounded) == (
        "one RunStop: a raise at every later callback, a drain, the pending approval "
        "rejected, and the reap in a finally")
    assert [recursion_limit_value(plain), run_bounds_value(plain), subagent_budget_value(plain),
            run_deadline_value(_report_model(), plain), stop_reach_value(plain)] == [
        "9,999", "none", "none", "none", "none"]


def test_the_ledger_reads_the_five_own_rows_per_build() -> None:
    import tempfile

    from inquest.agent import build_inquest
    from inquest.diff import MODEL_ROWS
    from inquest.fixtures import load_bundle
    from inquest.ledger import inspect_defaults
    from inquest.tools import Sink

    rows = {r.id: r for r in inspect_defaults(_report_model(), _bounds_build(_report_model()))}
    assert len(rows) == 53
    assert sum(i not in MODEL_ROWS for i in rows) == 48
    for row_id in OWN_ROWS:
        assert rows[row_id].decision == "own" and row_id not in MODEL_ROWS
    assert rows["own.recursion_limit"].value.startswith("main's limit derived as 420")
    assert rows["own.run_bounds"].value.startswith("bounds.yml: 100 calls")
    # The plain build, which `inquest ledger` reads: the defaults, as the chapter prints.
    plain = build_inquest(_report_model(), load_bundle("INC-001"), Sink(Path(tempfile.mkdtemp())))
    values = {r.id: r.value for r in inspect_defaults(_report_model(), plain)}
    assert [values[i] for i in OWN_ROWS] == ["9,999", "none", "none", "none", "none"]
    ids = list(rows)
    start = ids.index(OWN_ROWS[0])
    assert ids[start:start + 5] == list(OWN_ROWS)


def test_the_bounds_arm_moves_ledger_harness_from_approval() -> None:
    a, b = drill._scripted("approval")[0].fingerprint, drill._scripted("bounds")[0].fingerprint
    moved = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k) and k != "incident")
    assert moved == ["arm", "ledger_harness", "middleware"]


def test_the_committed_ledger_has_the_five_own_rows_decided() -> None:
    import yaml

    from inquest.diff import MODEL_ROWS

    root = Path(__file__).parents[1]
    rows = {r["id"]: r for r in yaml.safe_load((root / "ledger.yml").read_text(encoding="utf-8"))}
    assert len(rows) == 53
    assert sum(i not in MODEL_ROWS for i in rows) == 48
    assert sum(i in MODEL_ROWS for i in rows) == 5
    verdicts = ("tune", "override", "override", "override", "override")
    for row_id, rule, verdict in zip(OWN_ROWS, ("R2", "R3", "R4", "R5", "R6"), verdicts):
        row = rows[row_id]
        assert row["decision"] == "own" and row["verdict"] == verdict, row_id
        assert f"by {rule}" in row["evidence"], row_id
        assert "runs/ch14/bounds-drill.txt" in row["evidence"], row_id
        assert row["evidence"].endswith("not decided by a live run"), row_id
        assert not row.get("stale"), row_id
    assert [rows[i]["value"] for i in OWN_ROWS] == ["9,999", "none", "none", "none", "none"]
    # The four new rows follow own.recursion_limit, in the chapter's order.
    ids = list(rows)
    start = ids.index("own.recursion_limit")
    assert tuple(ids[start:start + 5]) == OWN_ROWS
