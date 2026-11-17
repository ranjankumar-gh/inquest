"""Chapter 9: async subagents. The async build, the server graphs, the async
supervision policy's gate, the tail bill and its record, the envelope on the async
report routes, the CLI. Offline on scripted models; the one test that needs the
local Agent Server is marked `server` and skipped without `uv sync --group async`."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from inquest.agent import MAIN_PROMPT, build_inquest
from inquest.async_server import (
    DRILL_USAGE,
    NO_BUNDLE,
    DrillModel,
    _calls,
    async_specs,
    delivered,
    incident_of,
    parent_thread,
    peak,
    server_graph,
)
from inquest.backends import _tools
from inquest.diff import ARM_FIELDS, ARMS, VERDICTS, arm_routes
from inquest.fixtures import load_bundle
from inquest.records import meter_price, price
from inquest.supervise import (
    AsyncSupervisor,
    Policy,
    async_delivery_value,
    async_supervision_value,
)
from inquest.tail import counts, early, tail_usd, unread
from inquest.tools import Sink
from tests.fakes import final_report, scripted

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:1"  # never contacted: building an agent makes no request
ASYNC_TOOLS = {
    "start_async_task", "check_async_task", "update_async_task",
    "cancel_async_task", "list_async_tasks",
}
HAS_SERVER = importlib.util.find_spec("langgraph_api") is not None


def _report() -> AIMessage:
    return final_report("INC-001", "config_change", "checkout-api", "deploys.json")


def _async_build(tmp_path: Path, **kw: Any) -> Any:
    return build_inquest(
        scripted(_report()), load_bundle("INC-001"), Sink(tmp_path),
        delegate="async", async_url=URL, **{**VERDICTS, **kw},
    )


# ---- the build ---------------------------------------------------------------


def test_the_async_build_has_the_five_tools_and_no_task_tool(tmp_path: Path) -> None:
    tools = set(_tools(_async_build(tmp_path)))
    assert ASYNC_TOOLS <= tools
    assert "task" not in tools
    # Scoped as Chapter 8's verdict build: the specialists' tools are not on main.
    assert not tools & {"search_logs", "list_deploys", "list_changes", "query_metrics"}


def test_the_specs_keep_the_declared_names_and_descriptions() -> None:
    from inquest.agent import SUBAGENTS

    specs = async_specs(URL)
    assert [(s["name"], s["description"]) for s in specs] == [
        (s["name"], s["description"]) for s in SUBAGENTS
    ]
    assert all(s["graph_id"] == s["name"] and s["url"] == URL for s in specs)
    assert {s["graph_id"] for s in async_specs(URL, "drill-worker")} == {"drill-worker"}
    # The routing sentence the model reads is unchanged.
    assert "Delegate log reading to log-analyst" in MAIN_PROMPT


def test_an_async_build_without_a_url_refuses(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="url"):
        build_inquest(scripted(_report()), load_bundle("INC-001"), Sink(tmp_path), delegate="async")
    with pytest.raises(ValueError, match="delegate"):
        build_inquest(scripted(_report()), load_bundle("INC-001"), Sink(tmp_path), delegate="later")


def test_the_async_arms_differ_from_the_baseline_in_arm_fields_only(tmp_path: Path) -> None:
    from inquest.async_server import ASYNC
    from inquest.diff import fingerprint

    ASYNC.url = URL
    try:
        prints = {}
        for name in ("delegate-verdicts", "async", "async-supervised"):
            arm = ARMS[name]
            model = scripted(_report())
            main, sub = arm.context(model, None) if arm.context else ([], [])
            agent = build_inquest(
                model, load_bundle("INC-001"), Sink(tmp_path / name),
                middleware=[*arm.middleware(), *main], subagent_middleware=sub, **arm.overrides,
            )
            over = dict(arm.overrides)
            if arm.entrypoint != "invoke":
                over["entrypoint"] = arm.entrypoint
            prints[name] = fingerprint(
                "scripted", model, agent, "INC-001", config=name,
                middleware=[*arm.middleware(), *main], subagent_middleware=sub, overrides=over,
            )
    finally:
        ASYNC.url = None
    base = prints["delegate-verdicts"]
    for name in ("async", "async-supervised"):
        differ = {k for k in base if base[k] != prints[name][k]}
        assert differ <= set(ARM_FIELDS), differ
        assert "delegate=async" in prints[name]["middleware"]
        assert "entrypoint=ainvoke" in prints[name]["middleware"]
        assert prints[name]["prompts"] == base["prompts"]
    assert "AsyncSupervisor" in prints["async-supervised"]["middleware"]
    assert "AsyncSupervisor" not in prints["async"]["middleware"]


def test_the_sync_build_records_the_same_run_on_both_entrypoints(tmp_path: Path) -> None:
    """The middleware's async hooks behave as the sync ones: on the baseline build
    the scripted run gives the same record on invoke and ainvoke."""
    from inquest.run import run_incident

    arm = ARMS["delegate-verdicts"]
    script = [
        AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "/incident/incident.yml"}, "id": "r1"}]),
        AIMessage(content="", tool_calls=[{"name": "task", "args": {"subagent_type": "log-analyst", "description": "read checkout-api"}, "id": "t1"}]),
        AIMessage(content="checkout-api: 5xx since 10:03"),
        _report(),
    ]
    records = {}
    for ep in ("invoke", "ainvoke"):
        records[ep] = run_incident(
            lambda: scripted(*script), "scripted", "INC-001", arm="x", config="delegate-verdicts",
            context=arm.context, routes=arm_routes(arm), budget_path=None,
            sink_root=tmp_path / ep, entrypoint=ep, **arm.overrides,
        )
    a, b = records["invoke"], records["ainvoke"]
    assert a.error is None and b.error is None, (a.error, b.error)
    for field in ("correct", "model_calls", "tools", "reports", "provenance", "offloads", "reply"):
        assert getattr(a, field) == getattr(b, field), field
    assert [t["agent"] for t in a.trajectory] == [t["agent"] for t in b.trajectory]
    assert b.entrypoint == "ainvoke" and a.entrypoint == "invoke"
    assert a.async_tasks == [] and a.meter_cost_usd is None
    differ = {k for k in a.fingerprint if a.fingerprint[k] != b.fingerprint[k]}
    assert differ == {"middleware"}
    assert "entrypoint=ainvoke" in b.fingerprint["middleware"]
    assert "entrypoint" not in a.fingerprint["middleware"]


# ---- the server graphs -------------------------------------------------------


def test_the_parent_thread_names_the_incident() -> None:
    assert parent_thread({"configurable": {"deepagents_parent": {"thread_id": "halyard:INC-004:ab12cd34"}}}) == "halyard:INC-004:ab12cd34"
    assert parent_thread({"metadata": {"parent_thread_id": "halyard:INC-001:x"}}) == "halyard:INC-001:x"
    assert parent_thread(None) == ""
    assert incident_of("halyard:INC-004:ab12cd34") == ("halyard", "INC-004")
    assert incident_of("sup1") is None


def test_a_server_graph_holds_its_tools_and_no_task_tool() -> None:
    graph = server_graph("log-analyst", {}, model=DrillModel(replies=[AIMessage(content="r")]), layers=[])
    held = set(_tools(graph))
    assert "search_logs" in held and "task" not in held and not held & ASYNC_TOOLS


def test_a_server_graph_seeds_the_bundle_from_the_parent_thread() -> None:
    def ls(config: dict[str, Any]) -> str:
        model = DrillModel(replies=[
            AIMessage(content="", tool_calls=[{"name": "ls", "args": {"path": "/incident/"}, "id": "l1"}]),
            AIMessage(content="done"),
        ])
        graph = server_graph("metrics-reader", config, model=model, layers=[])
        state = asyncio.run(graph.ainvoke({"messages": [{"role": "user", "content": "go"}]}))
        return " ".join(str(m.content) for m in state["messages"] if isinstance(m, ToolMessage))

    assert "incident.yml" in ls({"metadata": {"parent_thread_id": "halyard:INC-001:0000test"}})
    assert "incident.yml" not in ls({})
    assert "opened_at" in NO_BUNDLE["incident.yml"]


def test_the_drill_model_reports_its_usage_and_stamps_nothing_itself() -> None:
    model = DrillModel(replies=[AIMessage(content="a"), lambda msgs: AIMessage(content=f"{len(msgs)}")], delays=[0, 0])
    first = model.invoke("x")
    second = model.invoke([HumanMessage("a"), HumanMessage("b")])
    assert first.usage_metadata == DRILL_USAGE
    assert second.content == "2"
    assert len(model.seen) == 2


# ---- reading the tasks back -----------------------------------------------------


def test_calls_are_read_from_either_usage_field_and_dated_against_the_answer() -> None:
    usage = {"input_tokens": 100, "output_tokens": 10, "input_token_details": {"cache_read": 60}}
    messages: list[dict[str, Any]] = [
        {"type": "human"},
        {"type": "ai", "usage_metadata": usage, "response_metadata": {"inquest_at": 10.0}},
        {"type": "ai", "usage_metadata": None, "additional_kwargs": {"usage_metadata": usage},
         "response_metadata": {"inquest_at": 30.0}},
    ]
    calls = _calls(messages, answered_at=20.0)
    assert [c["input_tokens"] for c in calls] == [100, 100]
    assert [c["cache_read"] for c in calls] == [60, 60]
    assert [c["after_answer"] for c in calls] == [False, True]


def test_delivered_finds_checked_and_notified_results_and_model_cancels() -> None:
    from deepagents.middleware.async_subagents import _event, _notification_message

    note = _notification_message(_event("t2", "metrics-reader", "success", "r2", result=[{"type": "text", "text": "ok"}]))
    messages = [
        AIMessage(content="", tool_calls=[
            {"name": "check_async_task", "args": {"task_id": "t1"}, "id": "c1"},
            {"name": "cancel_async_task", "args": {"task_id": "t3"}, "id": "c3"},
        ]),
        ToolMessage('{"status": "success", "thread_id": "t1", "result": "x"}', tool_call_id="c1"),
        ToolMessage("Cancelled async subagent task: t3", tool_call_id="c3"),
        HumanMessage(content=note["content"], additional_kwargs=note["additional_kwargs"]),
    ]
    seen, cancelled = delivered(messages)
    assert seen == {"t1", "t2"} and cancelled == {"t3"}


def _task(at_answer: str, final: str, read: bool, before: float, after: float) -> dict[str, Any]:
    calls = [{"input_tokens": 1000, "output_tokens": 100, "cache_read": 0, "cache_write": 0,
              "at": 1.0, "after_answer": False}]
    if after:
        calls.append({"input_tokens": 2000, "output_tokens": 100, "cache_read": 0,
                      "cache_write": 0, "at": 9.0, "after_answer": True})
    return {"task_id": at_answer + final, "agent": "log-analyst", "status_at_answer": at_answer,
            "final_status": final, "ended_by": "itself", "read": read, "calls": calls,
            "before_usd": before, "after_usd": after,
            "runs": [{"status": final, "created_at": 1.0, "ended_at": 9.0}]}


def _record(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "incident": "INC-001", "arm": "async", "model": "claude-haiku-5-5", "error": None,
        "correct": True, "tools": {"start_async_task": len(tasks)}, "largest_prompt": 10,
        "trajectory": [{"agent": "main", "input_tokens": 500, "output_tokens": 50,
                        "cache_read": 0, "cache_write": 0}],
        "async_tasks": tasks, "supervision": {},
    }


def test_the_tail_bill_the_early_answer_and_the_unread_result() -> None:
    r = _record([_task("running", "success", False, 0.00015, 0.00025), _task("success", "success", True, 0.00015, 0.0)])
    assert early(r) and unread(r) == 1
    assert tail_usd(r) == 0.00025
    # The meter prices the trajectory; the record's price adds the server's calls.
    assert meter_price(r) == pytest.approx(500 * 0.10 / 1e6 + 50 * 0.50 / 1e6)
    assert price(r) == pytest.approx(meter_price(r) + (2 * 1000 + 2000) * 0.10 / 1e6 + 3 * 100 * 0.50 / 1e6)
    c = counts([r])
    assert c["early_answers"] == 1 and c["unfinished_at_answer"] == 1 and c["unread_results"] == 1
    assert peak(r["async_tasks"]) == 2
    quiet = _record([_task("success", "success", True, 0.00015, 0.0)])
    assert not early(quiet) and tail_usd(quiet) == 0.0


def test_a_record_without_tasks_prices_as_before() -> None:
    r = _record([])
    r.pop("async_tasks")
    assert price(r) == meter_price(r)


# ---- the async supervision policy --------------------------------------------


def test_the_policy_file_holds_the_pre_registered_numbers() -> None:
    p = Policy.load()
    assert (p.max_concurrent, p.max_launches, p.deadline_seconds, p.join, p.reap) == (3, 6, 120, True, "server")


def test_the_gate_refuses_past_the_cap_and_past_the_budget() -> None:
    sup = AsyncSupervisor(Policy(max_concurrent=2, max_launches=3), url=lambda: URL)
    call = {"id": "s", "name": "start_async_task", "args": {}}
    assert sup._gate(0, call) is None
    sup._launched(ToolMessage("Launched async subagent. task_id: a", tool_call_id="s"))
    assert sup._gate(1, call) is None
    sup._launched(ToolMessage("Launched async subagent. task_id: b", tool_call_id="s"))
    refusal = sup._gate(2, call)  # two running: the cap
    assert refusal is not None and "concurrency cap" in str(refusal.content)
    assert sup._gate(1, call) is None  # one finished: a slot
    sup._launched(ToolMessage("Launched async subagent. task_id: c", tool_call_id="s"))
    refusal = sup._gate(0, call)  # three launched: the budget
    assert refusal is not None and "launch budget" in str(refusal.content)
    assert sup.refused == {"cap": 1, "budget": 1}
    assert sup.report()["launches"] == 3


def test_a_failed_launch_does_not_use_a_slot() -> None:
    sup = AsyncSupervisor(Policy(max_concurrent=1, max_launches=1), url=lambda: URL)
    call = {"id": "s", "name": "start_async_task", "args": {}}
    assert sup._gate(0, call) is None
    sup._launched(ToolMessage("Failed to launch async subagent 'log-analyst': refused", tool_call_id="s"))
    assert sup._gate(0, call) is None


def test_the_deadline_is_counted_from_each_launch() -> None:
    now = [100.0]
    sup = AsyncSupervisor(Policy(deadline_seconds=10), url=lambda: URL, clock=lambda: now[0])
    sup._launched(ToolMessage("task_id: a", tool_call_id="s"))
    now[0] = 105.0
    sup._launched(ToolMessage("task_id: b", tool_call_id="s"))
    now[0] = 111.0
    assert sup._overdue(["a", "b"]) == ["a"]


def test_the_ledger_values_read_the_build(tmp_path: Path) -> None:
    sync = build_inquest(scripted(_report()), load_bundle("INC-001"), Sink(tmp_path / "s"), **VERDICTS)
    assert async_supervision_value(sync) == "no async subagents"
    assert async_delivery_value(sync) == "no async subagents"
    plain = _async_build(tmp_path / "a")
    assert async_supervision_value(plain).startswith("no cap")
    assert async_delivery_value(plain).startswith("invoke: never pulled")
    assert async_delivery_value(plain, "ainvoke").startswith("ainvoke: pulled before model calls")
    held = _async_build(tmp_path / "b", middleware=[AsyncSupervisor(Policy.load(), url=lambda: URL)])
    assert async_supervision_value(held) == "cap 3, budget 6 launches, deadline 120s, join on answer, reap server"


def test_the_ledger_reads_the_two_rows_per_build_and_entrypoint(tmp_path: Path) -> None:
    from inquest.ledger import inspect_defaults

    model = scripted(_report())
    held = _async_build(tmp_path / "b", middleware=[AsyncSupervisor(Policy.load(), url=lambda: URL)])
    rows = {r.id: r for r in inspect_defaults(model, held, "ainvoke")}
    assert len(rows) == 27
    assert rows["delegate.async_supervision"].decision == "delegate"
    assert rows["delegate.async_supervision"].value == async_supervision_value(held)
    assert rows["delegate.async_delivery"].value == async_delivery_value(held, "ainvoke")
    plain = {r.id: r.value for r in inspect_defaults(model, _async_build(tmp_path / "a"))}
    assert plain["delegate.async_delivery"].startswith("invoke: never pulled")


def test_the_committed_ledger_has_the_two_async_rows_decided() -> None:
    import yaml

    from inquest.diff import MODEL_ROWS

    rows = {r["id"]: r for r in yaml.safe_load((ROOT / "ledger.yml").read_text(encoding="utf-8"))}
    assert len(rows) == 27
    assert sum(i not in MODEL_ROWS for i in rows) == 22
    assert sum(i in MODEL_ROWS for i in rows) == 5
    for row_id, verdict in (
        ("delegate.async_supervision", "override"),
        ("delegate.async_delivery", "tune"),
    ):
        assert rows[row_id]["verdict"] == verdict, row_id
        assert rows[row_id]["value"] == "no async subagents"
        assert "runs/ch09/" in rows[row_id]["evidence"]
        assert not rows[row_id].get("stale")


# ---- the envelope on the async routes -------------------------------------------


def test_the_envelope_reaches_a_notification_and_chapter_six_does_not() -> None:
    from deepagents.middleware.async_subagents import _event, _notification_message

    from inquest.provenance import AsyncProvenance, ProvenanceMiddleware, opened

    note = _notification_message(_event("t1", "log-analyst", "success", "r1", result=[{"type": "text", "text": "5xx since 10:03"}]))
    msg = HumanMessage(content=note["content"], additional_kwargs=note["additional_kwargs"], id="n1")
    guard = AsyncProvenance()
    out = guard._notes([msg, HumanMessage("hello")], "main")
    assert opened(out[0].text)[0]["source"] == "async:log-analyst"
    assert out[1].text == "hello"
    assert guard.counts["async_notifications"] == 1
    assert "async:log-analyst (sources unknown)" in guard.taint["main"]
    assert not hasattr(ProvenanceMiddleware, "_notes")
    assert ProvenanceMiddleware.async_reach is False


# ---- the CLI --------------------------------------------------------------------


def test_an_async_arm_needs_a_server_and_a_sync_arm_does_not(monkeypatch: pytest.MonkeyPatch) -> None:
    from inquest import cli

    calls: list[str] = []

    def ran(*a: Any, **k: Any) -> list[Any]:
        calls.append("ran")
        return []

    monkeypatch.setattr("inquest.diff.run_arm", ran)
    monkeypatch.setattr("inquest.cli._per_run", lambda m: 0.01)
    with pytest.raises(SystemExit, match="--async-server"):
        cli.main(["batch", "--arm", "async", "--repeats", "1", "--incidents", "INC-001", "--out", "x.jsonl"])
    assert calls == []
    from inquest.async_server import ASYNC

    seen: list[str | None] = []

    def saw(*a: Any, **k: Any) -> list[Any]:
        seen.append(ASYNC.url)
        return []

    monkeypatch.setattr("inquest.diff.run_arm", saw)
    cli.main(["batch", "--arm", "async", "--repeats", "1", "--incidents", "INC-001",
              "--out", "x.jsonl", "--async-server", "http://127.0.0.1:9"])
    assert seen == ["http://127.0.0.1:9"] and ASYNC.url is None


def test_the_tail_bill_command_reads_a_run_file(tmp_path: Path) -> None:
    import json

    from inquest import cli

    path = tmp_path / "a.jsonl"
    path.write_text(json.dumps(_record([_task("running", "success", False, 0.0001, 0.0002)])) + "\n", encoding="utf-8")
    out = tmp_path / "tail.txt"
    cli.main(["tail-bill", str(path), "--out", str(out)])
    text = out.read_text(encoding="utf-8")
    assert "early answers 1/1" in text and "tail bill $0.0002" in text


# ---- against the local server ---------------------------------------------------


@pytest.mark.server
@pytest.mark.skipif(not HAS_SERVER, reason="the local Agent Server needs `uv sync --group async`")
def test_on_the_local_server_the_default_answers_early_and_the_tail_is_priced() -> None:
    from inquest.async_drill import case_early_answer
    from inquest.async_server import ASYNC, DRILL_GRAPH, local_server

    ASYNC.graph = DRILL_GRAPH
    try:
        with local_server("async"):
            checks, _ = case_early_answer()
    finally:
        ASYNC.graph = None
    assert all(checks.values()), checks
