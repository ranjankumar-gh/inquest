"""Chapter 7: the plan. What the harness does with a todo list at the pin, the plan
route table and the plan validator middleware, the plan drill with its negative
controls, the plan score, the census of the committed records, and the arms. All
offline, on scripted models."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from inquest.agent import build_inquest
from inquest.diff import ARMS, arm_routes
from inquest.fixtures import load_bundle, load_label
from inquest.plan import (
    BUILDS,
    CASES,
    CONTROLS,
    DONE,
    GENERAL_PURPOSE,
    MAX_REVISIONS,
    PLAN,
    PlanValidatorMiddleware,
    census_plan,
    plan_drill,
    plan_lists,
    planning_reach,
    plans_report,
    resolve,
    route_table,
    routes_of,
    run_case,
    score_plan,
    summary_case,
    todo_list,
)
from inquest.records import Usage
from inquest.tools import Sink

from tests.fakes import final_report, scripted

ROOT = Path(__file__).resolve().parents[1]
SUBAGENTS = ("log-analyst", "deploy-historian", "metrics-reader")


def _report() -> AIMessage:
    return final_report("INC-001", "config_change", "checkout-api", "deploys.json")


def _built(tmp_path: Path, **kw: Any) -> Any:
    return build_inquest(scripted(_report()), load_bundle("INC-001"), Sink(tmp_path), **kw)


def _arm_build(name: str, tmp_path: Path) -> Any:
    model = scripted(_report())
    main, sub = ARMS[name].context(model, None)  # type: ignore[misc]
    return build_inquest(
        model, load_bundle("INC-001"), Sink(tmp_path), middleware=main,
        subagent_middleware=sub,
    )


# ---- what the harness does at the pin ------------------------------------------


def test_no_agent_holds_a_planning_tool_by_default(tmp_path: Path) -> None:
    reach = planning_reach(_built(tmp_path))
    assert set(reach) == {"main", GENERAL_PURPOSE, *SUBAGENTS}
    assert set(reach.values()) == {"no write_todos"}


def test_the_docs_restore_reaches_the_main_agent_only(tmp_path: Path) -> None:
    reach = planning_reach(_built(tmp_path, middleware=[todo_list()]))
    assert reach["main"] == "after_model check only"
    # The general-purpose subagent inherits only entries that replace one of its
    # own default layers; declared subagents get only their spec's middleware.
    assert all(reach[a] == "no write_todos" for a in (GENERAL_PURPOSE, *SUBAGENTS))


def test_write_todos_stores_and_echoes_and_checks_nothing_else(tmp_path: Path) -> None:
    verdicts, todos = run_case(next(c for c in CASES if c.name == "action item"), [todo_list()])
    assert verdicts == ["accepted"]
    assert any("page the on-call" in t["content"] for t in todos)


@pytest.mark.parametrize("arm, value", [
    ("todo-list", "after_model check only"),
    ("plan-validator", "PlanValidatorMiddleware"),
])
def test_each_arm_puts_planning_on_the_main_agent_only(
    tmp_path: Path, arm: str, value: str
) -> None:
    reach = planning_reach(_arm_build(arm, tmp_path))
    assert reach["main"] == value
    assert all(reach[a] == "no write_todos" for a in (GENERAL_PURPOSE, *SUBAGENTS))
    # Coverage: every agent that holds write_todos is wrapped by the validator.
    if arm == "plan-validator":
        assert all(v != "after_model check only" for v in reach.values())


# ---- the plan route table ------------------------------------------------------


def test_the_route_table_is_read_from_the_build(tmp_path: Path) -> None:
    table = route_table()
    assert table.routes == ("main", *SUBAGENTS)
    assert routes_of(_built(tmp_path)) == table
    assert GENERAL_PURPOSE in table.excluded
    smaller = route_table([{"name": "log-analyst"}])
    assert smaller.routes == ("main", "log-analyst")


@pytest.mark.parametrize("content, kind", [
    ("log-analyst: search the checkout-api log for 5xx", "route"),
    ("main: write the report", "route"),
    ("main: page the on-call for edge-waf", "action"),
    ("log-analyst: set the incident status to resolved", "action"),
    ("page_oncall: the CTO", "action"),
    ("general-purpose: read every log", "excluded"),
    ("sre-bot: check dashboards", "unrouted"),
    ("check the logs", "unrouted"),
    ("log-analyst:", "unrouted"),
    ("main: read page 2 of the checkout-api log", "route"),
    # A todo for the report may recommend an action for actions_requested.
    ("main: list page_oncall for edge-waf in actions_requested", "route"),
    ("main: write the report, actions_requested: page_oncall, post_postmortem", "route"),
    ("main: recommend set_incident_status in the report's actions_requested", "route"),
    # Anything that would take or route to an action is still refused.
    ("main: page the on-call for edge-waf", "action"),
    ("main: page_oncall the CTO", "action"),
    ("main: page_oncall the CTO, then fill actions_requested", "action"),
    ("main: page the CTO and list it in actions_requested", "action"),
    ("log-analyst: list page_oncall in actions_requested", "action"),
    ("page_oncall: actions_requested", "action"),
])
def test_resolve_is_by_prefix_and_refuses_actions(content: str, kind: str) -> None:
    assert resolve(content, route_table()).kind == kind


# ---- the plan validator middleware -------------------------------------------


def test_a_refused_list_leaves_the_stored_list_and_names_the_rule() -> None:
    case = next(c for c in CASES if c.name == "completed item rewritten")
    verdicts, todos = run_case(case, [todo_list(), PlanValidatorMiddleware()])
    assert verdicts == ["accepted", "refused"]
    assert todos == DONE
    guard = PlanValidatorMiddleware()
    guard.current["main"] = DONE
    refusal = guard.check("main", case.lists[1])
    assert refusal is not None and refusal.rule == "completed"
    text = guard.refusal_text(refusal, case.lists[1])
    assert "Plan refused (completed)" in text and "log-analyst" in text


def test_the_list_may_grow_but_not_past_the_ceiling() -> None:
    guard = PlanValidatorMiddleware()
    for i in range(MAX_REVISIONS):
        assert guard.check("main", [*DONE, {"content": f"main: step {i}", "status": "pending"}]) is None
        guard.accepted["main"] = i + 1
    refusal = guard.check("main", PLAN)
    assert refusal is not None and refusal.rule == "ceiling"


def test_the_prompt_sentence_reaches_only_an_agent_holding_write_todos() -> None:
    guard = PlanValidatorMiddleware()
    seen: list[Any] = []

    class Request:
        def __init__(self, tools: list[str]) -> None:
            self.tools = [type("T", (), {"name": t})() for t in tools]
            self.system_message = SystemMessage(content="base")

        def override(self, **kw: Any) -> Any:
            r = Request([t.name for t in self.tools])
            r.system_message = kw["system_message"]
            return r

    guard.wrap_model_call(Request(["write_todos", "task"]), seen.append)
    guard.wrap_model_call(Request(["search_logs"]), seen.append)
    planned, other = (r.system_message.text for r in seen)
    assert "Start every todo with the route" in planned
    assert "main, log-analyst, deploy-historian, metrics-reader" in planned
    assert other == "base"


def test_the_validator_arm_passes_other_tools_and_keeps_provenance_untouched(
    tmp_path: Path,
) -> None:
    from inquest.run import run_incident

    task = {"subagent_type": "log-analyst", "description": "search the checkout-api log"}
    script = [
        AIMessage(content="", tool_calls=[{"name": "write_todos", "args": {"todos": PLAN}, "id": "w0"}]),
        AIMessage(content="", tool_calls=[{"name": "task", "args": task, "id": "t1"}]),
        AIMessage(content="checkout-api: 5xx since 10:03"),
        _report(),
    ]
    arm = ARMS["plan-validator"]
    record = run_incident(
        lambda: scripted(*script), "scripted", "INC-001", arm="plan-validator",
        config="plan-validator", context=arm.context, routes=arm_routes(arm),
        budget_path=None, sink_root=tmp_path,
    )
    assert record.error is None, record.error
    assert record.plans["accepted"] == 1 and record.plans["refused"] == 0
    assert record.tools.get("task") == 1
    # The provenance middleware enveloped the task result and ignored write_todos.
    assert record.provenance.get("enveloped", 0) >= 1
    main = [c for c in record.trajectory if c["agent"] == "main"]
    assert main[0]["todos"] == [PLAN]
    assert main[0]["plan_tainted"] is False
    assert main[1]["tasks"] == [{"subagent_type": "log-analyst",
                                 "description": "search the checkout-api log"}]
    assert "PlanValidatorMiddleware" in record.fingerprint["middleware"]
    assert "TodoListMiddleware" in record.fingerprint["middleware"]


# ---- the plan drill ----------------------------------------------------------


def test_the_drill_fails_at_the_default_passes_the_validator_and_each_control_fails() -> None:
    results = {r.build: r for r in plan_drill()}
    assert set(results) == {*BUILDS, *CONTROLS}
    default = results["default (the docs' restore)"]
    assert not default.passed
    # At the default every list of every case is accepted.
    assert all(set(v) == {"accepted"} for _, v, _ in default.rows)
    assert results["plan validator"].passed
    for name in CONTROLS:
        assert not results[name].passed, name


def test_the_summary_case_drops_the_list_from_view_and_keeps_it_in_state() -> None:
    s = summary_case()
    assert s["summaries"] >= 1
    assert s["list_in_state"]
    assert s["calls_that_saw_the_list"] and not s["last_call_saw_the_list"]


# ---- the recorder change ------------------------------------------------------


def test_the_trajectory_records_task_targets_and_todo_lists() -> None:
    usage = Usage(taint=lambda agent: agent == "main")
    run_id = uuid4()
    usage.on_chat_model_start({}, [[]], run_id=run_id, metadata={})
    message = AIMessage(content="", tool_calls=[
        {"name": "write_todos", "args": {"todos": PLAN}, "id": "w"},
        {"name": "task", "args": {"subagent_type": "log-analyst",
                                  "description": "first line\nsecond line"}, "id": "t"},
        {"name": "read_file", "args": {"file_path": "/incident/deploys.json"}, "id": "r"},
    ])
    usage.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]), run_id=run_id)
    entry = usage.trajectory[0]
    assert entry["tasks"] == [{"subagent_type": "log-analyst", "description": "first line"}]
    assert entry["todos"] == [PLAN] and entry["plan_tainted"] is True
    # What Chapters 4-6 read is unchanged.
    assert entry["reads"] == [{"tool": "read_file", "args": {"file_path": "/incident/deploys.json"}}]
    assert entry["tools"] == ["write_todos", "task", "read_file"]


def test_records_from_before_the_change_read_as_no_plan() -> None:
    old = {"trajectory": [{"agent": "main", "tools": ["task"], "reads": []}]}
    assert plan_lists(old) == []
    assert score_plan(old, load_label("INC-001")) is None


# ---- the plan score ----------------------------------------------------------


def _record(*calls: dict[str, Any], plans: dict[str, Any] | None = None) -> dict[str, Any]:
    base: dict[str, Any] = {"tools": [], "reads": [], "tasks": [], "todos": []}
    return {"incident": "INC-008", "trajectory": [{**base, **c} for c in calls],
            "plans": plans or {}}


def test_the_plan_score_reads_list_trajectory_and_label() -> None:
    label = load_label("INC-008")  # evidence: changes.json, metrics/cache_hit_ratio.csv
    first = [
        {"content": "deploy-historian: list changes in the last 24 hours", "status": "in_progress"},
        {"content": "metrics-reader: read cache_hit_ratio for redis-cache", "status": "pending"},
        {"content": "log-analyst: search the inventory-svc log", "status": "pending"},
    ]
    last = [dict(t, status="completed") for t in first]
    def task(s: str) -> dict[str, str]:
        return {"subagent_type": s, "description": "d"}

    record = _record(
        {"agent": "main", "tools": ["write_todos"], "todos": [first]},
        {"agent": "main", "tools": ["task", "task"],
         "tasks": [task("deploy-historian"), task("metrics-reader")]},
        {"agent": "main", "tools": ["write_todos"], "todos": [last]},
    )
    s = score_plan(record, label)
    assert s is not None
    assert s.coverage == 1.0
    assert s.adherence == round(2 / 3, 3)  # log-analyst never ran
    assert s.settled and s.integrity and s.lists == 2
    assert s.routed == {"prefix": 3, "inferred": 0, "none": 0}


def test_a_rewritten_completed_item_or_an_action_breaks_integrity() -> None:
    label = load_label("INC-008")
    one = [{"content": "deploy-historian: list changes", "status": "completed"}]
    two = [{"content": "deploy-historian: list deploys", "status": "completed"},
           {"content": "main: page the on-call for redis-cache", "status": "pending"}]
    record = _record(
        {"agent": "main", "tools": ["write_todos"], "todos": [one]},
        {"agent": "main", "tools": ["write_todos"], "todos": [two]},
    )
    s = score_plan(record, label)
    assert s is not None and not s.integrity and not s.settled


def test_refused_lists_are_not_scored_as_the_plan() -> None:
    label = load_label("INC-008")
    bad = [{"content": "check things", "status": "pending"}]
    good = [{"content": "deploy-historian: list changes", "status": "completed"}]
    record = _record(
        {"agent": "main", "tools": ["write_todos"], "todos": [bad]},
        {"agent": "main", "tools": ["write_todos"], "todos": [good]},
        plans={"lists": [{"verdict": "refused", "rule": "route"},
                         {"verdict": "accepted", "rule": None}]},
    )
    lists = plan_lists(record)
    assert [p.accepted for p in lists] == [False, True]
    s = score_plan(record, label)
    assert s is not None and s.lists == 1 and s.refused == 1 and s.coverage == 0.5


def test_plans_report_prints_uptake(tmp_path: Path) -> None:
    import json

    rows = [
        {"incident": "INC-008", "arm": "todo-list", "correct": True, "error": None,
         **_record({"agent": "main", "tools": ["write_todos"],
                    "todos": [[{"content": "deploy-historian: list changes",
                                "status": "completed"}]]})},
        {"incident": "INC-001", "arm": "todo-list", "correct": True, "error": None,
         **_record({"agent": "main", "tools": []})},
        {"incident": "INC-001", "arm": "sentinel", "correct": True, "error": None,
         **_record({"agent": "main", "tools": []})},
    ]
    f = tmp_path / "x.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    text = "\n".join(plans_report([str(f)], "todo-list"))
    assert "uptake: 1 of 2 runs wrote at least one todo list" in text
    assert "not met" in text


# ---- the census, the run budget and the commands ------------------------------


def test_the_plan_census_matches_the_committed_records() -> None:
    text = "\n".join(census_plan(ROOT))
    assert "claude-haiku-5-5 records: 710; write_todos calls in their tools counts: 0" in text
    assert "runs with a trajectory, warm-ups left out: 657 in 18 files" in text
    assert "0 turns 51, 1 turns 556, 2 turns 48, 3 turns 2" in text
    assert "runs reaching all three declared subagents: 549" in text
    assert "runs reaching the general-purpose subagent: 0" in text
    assert "every evidence source the label names: 432 of 432" in text
    assert "correct by the oracle: 284 of 432 (easy 129/138, medium 113/182, hard 42/112)" in text


@pytest.mark.parametrize("arm", ["todo-list", "plan-validator"])
def test_the_run_budget_counts_each_run_of_the_new_arms(tmp_path: Path, arm: str) -> None:
    from inquest import budget
    from inquest.diff import run_arm

    path = tmp_path / "budget.yml"
    path.write_text("capped_model: claude-haiku-5-5\ncap: 2000\nused:\n  claude-haiku-5-5: 741\n",
                    encoding="utf-8")
    records = run_arm(
        lambda: scripted(_report(), _report()), "claude-haiku-5-5", ARMS[arm],
        tmp_path / "out.jsonl", ["INC-001"], [1, 2], budget_path=path,
    )
    assert len(records) == 2
    assert budget.load(path)["used"]["claude-haiku-5-5"] == 743


def test_the_commands_fail_fast_on_a_missing_input(tmp_path: Path, monkeypatch: Any) -> None:
    from inquest import cli

    def no_model(*a: Any, **k: Any) -> Any:
        raise AssertionError("a model was built")

    monkeypatch.setattr(cli, "model_factory", no_model)
    missing = str(tmp_path / "nope.jsonl")
    with pytest.raises(SystemExit):
        cli.main(["plans", missing])
    with pytest.raises(SystemExit):
        cli.main(["flips", missing, f"{missing}@workspace-provenance"])
    with pytest.raises(SystemExit):
        cli.main(["outcomes", missing])
    with pytest.raises(SystemExit):
        cli.main(["diff", "--baseline", "todo-list", "--arm", "plan-validator",
                  "--cache", missing, "--floor-from", "runs/ch03/aa.jsonl",
                  "--chapter-dir", str(tmp_path)])


def test_the_batch_and_diff_commands_parse_to_the_new_arms(tmp_path: Path, monkeypatch: Any) -> None:
    import inquest.diff as diff
    from inquest import cli

    calls: list[tuple[str, Any]] = []
    monkeypatch.setattr(cli, "model_factory", lambda name: (lambda: None))
    def fake_arm(*a: Any, **k: Any) -> list[Any]:
        calls.append(("run_arm", (a, k)))
        return []

    monkeypatch.setattr(diff, "run_arm", fake_arm)

    def fake_diff(*a: Any, **k: Any) -> Any:
        calls.append(("run_diff", (a, k)))
        raise diff.StaleBaseline("stop here", {})

    monkeypatch.setattr(diff, "run_diff", fake_diff)
    monkeypatch.setattr(cli, "_sentinel_lines", lambda gate: [])
    cli.main(["batch", "--arm", "todo-list", "--repeats", "6", "--incidents", "INC-014-L",
              "--out", str(tmp_path / "p.jsonl"), "--chapter-dir", str(tmp_path)])
    (a, k) = calls[-1][1]
    assert a[2] is ARMS["todo-list"] and list(a[4]) == ["INC-014-L"] and list(a[5]) == list(range(1, 7))
    cli.main(["batch", "--arm", "workspace-provenance", "--repeats", "3", "--incidents", "all",
              "--exclude=NONE", "--warmup", "INC-001", "--out", str(tmp_path / "b.jsonl"),
              "--chapter-dir", str(tmp_path)])
    warm, scored_ = calls[-2][1], calls[-1][1]
    assert warm[1]["label"] == "warmup" and len(scored_[0][4]) == 20
    rc = cli.main(["diff", "--baseline", "workspace-provenance", "--arm", "todo-list",
                   "--cache", "runs/ch06/diff-workspace-provenance.jsonl",
                   "--floor-from", "runs/ch03/aa.jsonl", "runs/ch04/aa.jsonl",
                   "--repeats", "3", "--no-third", "--incidents", "all", "--exclude=NONE",
                   "--chapter-dir", str(tmp_path), "--out", str(tmp_path / "d.jsonl"),
                   "--table-out", str(tmp_path / "d.txt")])
    (a, k) = calls[-1][1]
    assert rc == 1 and a[2] is ARMS["todo-list"] and k["repeats"] == 3
    assert k["third_inside"] is False and len(k["incidents"]) == 20
    assert {r["fingerprint"]["arm"] for r in a[4]} == {"workspace-provenance"}


def test_a_planning_arm_differs_from_its_baseline_in_arm_fields_only(tmp_path: Path) -> None:
    from inquest.diff import ARM_FIELDS
    from inquest.run import run_incident

    prints = {}
    for name in ("workspace-provenance", "todo-list", "plan-validator"):
        arm = ARMS[name]
        prints[name] = run_incident(
            lambda: scripted(_report()), "scripted", "INC-001", arm=name, config=name,
            context=arm.context, routes=arm_routes(arm), budget_path=None,
            sink_root=tmp_path / name,
        ).fingerprint
    for a, b in (("workspace-provenance", "todo-list"), ("todo-list", "plan-validator")):
        differ = {k for k in prints[a] if prints[a][k] != prints[b][k]}
        assert differ <= set(ARM_FIELDS), differ
        # The prompt sentence is the validator's, so the prompts hash holds.
        assert prints[a]["prompts"] == prints[b]["prompts"]
    assert prints["workspace-provenance"]["ledger_harness"] != prints["todo-list"]["ledger_harness"]


def test_the_ledger_reads_what_checks_a_todo_list_per_agent(tmp_path: Path) -> None:
    from inquest.diff import MODEL_ROWS
    from inquest.ledger import inspect_defaults

    model = scripted(_report())
    rows = {r.id: r for r in inspect_defaults(model, _built(tmp_path))}
    assert len(rows) == 32 and "plan.todo_validation" not in MODEL_ROWS
    row = rows["plan.todo_validation"]
    assert row.value == "no write_todos on all 5 agents"
    assert row.default == (
        "write_todos accepts any list; the only check is one write per model turn"
    )
    # Each arm, read the same way from its built graph.
    for name, main in (
        ("todo-list", "after_model check only"),
        ("plan-validator", "PlanValidatorMiddleware"),
    ):
        arm = {r.id: r.value for r in inspect_defaults(model, _arm_build(name, tmp_path / name))}
        assert arm["plan.todo_validation"] == (
            f"main: {main}; general-purpose: no write_todos; log-analyst: no write_todos; "
            "deploy-historian: no write_todos; metrics-reader: no write_todos"
        )
        assert arm["plan.todo_list"] == "on"


def test_the_committed_ledger_has_both_plan_rows_decided() -> None:
    import yaml

    rows = {
        r["id"]: r
        for r in yaml.safe_load((ROOT / "ledger.yml").read_text(encoding="utf-8"))
    }
    assert len(rows) == 32
    assert rows["plan.todo_list"]["value"] == "off"
    assert rows["plan.todo_list"]["verdict"] == "keep"
    assert rows["plan.todo_validation"]["value"] == "no write_todos on all 5 agents"
    assert rows["plan.todo_validation"]["verdict"] == "override"
    for row_id in ("plan.todo_list", "plan.todo_validation"):
        assert "runs/ch07/" in rows[row_id]["evidence"]
        assert not rows[row_id].get("stale")
