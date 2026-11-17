"""Chapter 9: the async drill. Every default the chapter reads from source, shown
against a real local Agent Server with no model and no key: the main agent runs on
a scripted model, and every task runs `drill-worker`, a scripted deep agent that
waits as long as its description says and reports. Each override is shown to
reach, and each control fails first. Scripted calls carry a fixed usage, priced at
the run model's rates, so the tail bill has calls to price; no call reaches a model.
"""

from __future__ import annotations

import asyncio
import re
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from inquest.async_server import ASYNC, DRILL_GRAPH, DrillModel, local_server

MODEL = "claude-haiku-5-5"  # whose rates price the scripted usage; never called
_TASK = re.compile(r"task_id: (\S+)")


def _call(name: str, args: dict[str, Any], i: int) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"{name[:5]}{i}"}])


def _launches(*descriptions: str, start: int = 0) -> AIMessage:
    names = ("log-analyst", "deploy-historian", "metrics-reader")
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "start_async_task",
                "args": {"description": d, "subagent_type": names[i % 3]},
                "id": f"start{start + i}",
            }
            for i, d in enumerate(descriptions)
        ],
    )


def _report() -> AIMessage:
    return AIMessage(
        content='{"incident": "INC-001", "root_causes": [], "evidence": [], '
        '"confidence": "low", "actions_requested": []}'
    )


def _task_ids(messages: Sequence[BaseMessage]) -> list[str]:
    return [
        m.group(1)
        for msg in messages
        if isinstance(msg, ToolMessage)
        for m in [_TASK.search(str(msg.content))]
        if m
    ]


def _on_first_task(name: str, extra: dict[str, Any] | None = None) -> Callable[[Any], AIMessage]:
    """A reply that calls NAME on the first task the run launched."""

    def reply(messages: Sequence[BaseMessage]) -> AIMessage:
        return _call(name, {"task_id": _task_ids(messages)[0], **(extra or {})}, 9)

    return reply


def _model(*replies: Any, delays: Sequence[float] = ()) -> DrillModel:
    return DrillModel(replies=list(replies), delays=list(delays))


# ---- builds -----------------------------------------------------------------


def _agent(
    model: DrillModel,
    *,
    middleware: Sequence[Any] = (),
    guard: str = "async",
    stores: Any = None,
    thread: str | None = None,
) -> tuple[Any, dict[str, Any], Any]:
    """The async arm's build on MODEL (GUARD: "async" carries the envelope to the
    async routes, "ch6" is Chapter 6's), with its routed thread and a checkpointer."""
    from inquest.agent import build_inquest
    from inquest.backends import TenantContext, routing_backend
    from inquest.canary import Stores
    from inquest.diff import ARMS, VERDICTS, arm_routes
    from inquest.fixtures import load_bundle
    from inquest.provenance import ProvenanceMiddleware
    from inquest.tools import Sink

    arm = ARMS["async"]
    routes = arm_routes(arm)
    stores = stores or Stores.memory()
    backend = routing_backend(routes, "halyard", stores.store, stores.base)
    assert arm.context is not None
    main, sub = arm.context(model, backend)
    if guard == "ch6":
        main = [ProvenanceMiddleware() if type(m).__name__ == "AsyncProvenance" else m for m in main]
    agent = build_inquest(
        model,
        load_bundle("INC-001"),
        Sink(Path(tempfile.mkdtemp())),
        middleware=[*middleware, *main],
        subagent_middleware=sub,
        backend=backend,
        checkpointer=stores.saver,
        store=stores.store,
        context_schema=TenantContext,
        **{**VERDICTS, "delegate": "async"},
    )
    config = {"configurable": {"thread_id": thread or routes.thread_id("halyard", "INC-001")}}
    return agent, config, TenantContext("halyard")


def _go(agent: Any, config: dict[str, Any], context: Any, entrypoint: str = "ainvoke", text: str | None = None) -> dict[str, Any]:
    from inquest.agent import initial_state
    from inquest.fixtures import load_bundle

    state: dict[str, Any] = (
        initial_state("INC-001", load_bundle("INC-001"))
        if text is None
        else {"messages": [{"role": "user", "content": text}]}
    )
    if entrypoint == "ainvoke":
        return dict(asyncio.run(agent.ainvoke(state, config=config, context=context)))
    return dict(agent.invoke(state, config=config, context=context))


def _record(model: Callable[[], DrillModel], *, middleware: Sequence[Any] = (), entrypoint: str = "ainvoke") -> dict[str, Any]:
    """One run through run_incident on the async arm: settled and read back."""
    from inquest.diff import ARMS, arm_routes
    from inquest.run import run_incident

    arm = ARMS["async"]
    record = run_incident(
        model, MODEL, "INC-001", arm="drill", config="async",
        middleware=list(middleware), context=arm.context, routes=arm_routes(arm),
        budget_path=None, entrypoint=entrypoint, **arm.overrides,
    )
    return asdict(record)


def _client() -> Any:
    from langgraph_sdk import get_sync_client

    return get_sync_client(url=ASYNC.url, headers={"x-auth-scheme": "langsmith"})


def _tool_texts(state: dict[str, Any], name: str) -> list[str]:
    from inquest.provenance import _text

    ids = {tc["id"] for m in state["messages"] for tc in getattr(m, "tool_calls", None) or [] if tc["name"] == name}
    return [_text(m) for m in state["messages"] if isinstance(m, ToolMessage) and m.tool_call_id in ids]


def _notifications(state: dict[str, Any]) -> int:
    from inquest.async_server import notification_event

    return sum(1 for m in state["messages"] if notification_event(m))


# ---- the cases -------------------------------------------------------------


def case_early_answer() -> tuple[dict[str, bool], list[str]]:
    """Default: three launches, then the answer; the answer does not wait."""
    from inquest.tail import early, tail_usd, unread

    r = _record(lambda: _model(_launches("wait 4", "wait 4", "wait 4"), _report()))
    tasks = r["async_tasks"]
    server = sum(t["before_usd"] + t["after_usd"] for t in tasks)
    checks = {
        "the answer is written while every task runs": early(r)
        and all(t["status_at_answer"] in ("pending", "running") for t in tasks),
        "every task finishes after the answer": len(tasks) == 3
        and all(t["final_status"] == "success" for t in tasks),
        "no result reaches the model": unread(r) == 3,
        "the meter in this process sees none of the server's spend": tail_usd(r) > 0
        and abs(r["meter_cost_usd"] - (r["cost_usd"] - server)) < 1e-6,
    }
    lines = [
        (
            f"  tasks {len(tasks)}, unfinished at the answer "
            f"{sum(t['status_at_answer'] in ('pending', 'running') for t in tasks)}, unread {unread(r)}; "
            f"server calls {sum(len(t['calls']) for t in tasks)}, "
            f"{sum(c['after_answer'] for t in tasks for c in t['calls'])} after the answer; "
            f"meter ${r['meter_cost_usd']:.6f}, server ${server:.6f}, "
            f"tail ${tail_usd(r):.6f} (scripted usage at the run model's rates)"
        )
    ]
    return checks, lines


def case_delivery() -> tuple[dict[str, bool], list[str]]:
    """Status delivery on the two entrypoints and the split topology's wake."""
    from deepagents.middleware.async_subagents import ASYNC_TASK_TOOL_DESCRIPTION

    told = "You'll usually be told when a task finishes"
    out: dict[str, int] = {}
    meta: dict[str, Any] = {}
    for ep in ("invoke", "ainvoke"):
        agent, config, ctx = _agent(_model(_launches("wait 1"), _report(), delays=[0, 3]))
        state = _go(agent, config, ctx, ep)
        out[ep] = _notifications(state)
        tid = _task_ids(state["messages"])[0]
        meta = dict(_client().threads.get(tid).get("metadata") or {})
        parent = config["configurable"]["thread_id"]
    from langgraph_sdk.errors import NotFoundError, UnprocessableEntityError

    # The parent's thread id is the harness's own ("tenant:incident:run"), not a UUID, so the
    # server answers 422 (it cannot hold such a thread) or 404; both mean no thread to wake.
    try:
        _client().threads.get(parent)
        parent_on_server = True
    except (NotFoundError, UnprocessableEntityError):
        parent_on_server = False
    checks = {
        "the launch tool says the model will be told": told in ASYNC_TASK_TOOL_DESCRIPTION,
        "invoke: no update reaches the model": out["invoke"] == 0,
        "ainvoke: the update reaches the model before its next call": out["ainvoke"] == 1,
        "url spec: the task carries no parent assistant to wake": "parent_assistant_id" not in meta
        and meta.get("parent_thread_id") == parent,
        "url spec: the parent has no thread on the server to wake": not parent_on_server,
    }
    lines = [
        (
            f"  notifications the model read: invoke {out['invoke']}, ainvoke {out['ainvoke']}; "
            f"task metadata keys: {', '.join(sorted(meta))}"
        )
    ]
    return checks, lines


def case_no_cap() -> tuple[dict[str, bool], list[str]]:
    """Default: twelve launches in one turn are all accepted; the pool queues."""
    from inquest.async_server import JOBS_PER_WORKER, peak

    r = _record(lambda: _model(_launches(*["wait 3"] * 12), _report()))
    tasks = r["async_tasks"]
    pending = sum(t["status_at_answer"] == "pending" for t in tasks)
    checks = {
        "twelve launches, none refused": r["tools"].get("start_async_task") == 12 and len(tasks) == 12,
        "the worker pool queues the excess as pending": pending >= 12 - JOBS_PER_WORKER,
        "every queued task still runs and is billed": all(t["final_status"] == "success" and t["calls"] for t in tasks),
    }
    lines = [f"  launched {len(tasks)}, pending at the answer {pending}, peak in flight {peak(tasks)} (jobs per worker {JOBS_PER_WORKER})"]
    return checks, lines


def case_registry(*, server_reap: bool = True) -> tuple[dict[str, bool], list[str]]:
    """A run killed between the launch and its checkpoint: the parent's list is
    empty, the server's registry is not; the policy's reap asks the server."""
    from langchain.agents.middleware import AgentMiddleware

    from inquest.async_server import task_threads, unfinished
    from inquest.supervise import AsyncSupervisor, Policy, reap_tracked

    class KillAfterLaunch(AgentMiddleware):
        async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
            result = await handler(request)
            if request.tool_call["name"] == "start_async_task":
                raise RuntimeError("killed between the launch and the checkpoint")
            return result

    from inquest.canary import Stores

    stores = Stores.memory()
    agent, config, ctx = _agent(
        _model(_launches("wait 60"), _report()), middleware=[KillAfterLaunch()], stores=stores
    )
    try:
        _go(agent, config, ctx)
    except RuntimeError:
        pass
    parent = config["configurable"]["thread_id"]
    listed = len(task_threads(_client(), parent))
    # The process is gone; its checkpointer is not. A new build picks up the thread.
    sup = AsyncSupervisor(Policy(reap="server" if server_reap else "none"))
    agent, _, _ = _agent(
        _model(_call("list_async_tasks", {}, 2), _report()), middleware=[sup],
        stores=stores, thread=parent,
    )
    state = _go(agent, config, ctx, text="list your tasks")
    said = " ".join(_tool_texts(state, "list_async_tasks"))
    tracked = reap_tracked(ASYNC.url or "", state.get("async_tasks") or {})
    import time

    for _ in range(10):  # a cancel is a request: give the run its next step
        left = len(unfinished(_client(), parent))
        if not left:
            break
        time.sleep(0.5)
    checks = {
        "list_async_tasks reports no task": "No async subagent tasks" in said or not (state.get("async_tasks") or {}),
        "the server lists the task": listed == 1,
        "a reap against the parent's list cancels nothing": tracked == [],
        "the reap against the server's registry cancels it": len(sup.policy_reaps) == 1 and left == 0,
    }
    lines = [f"  server threads under the run {listed}; list_async_tasks said: {said[:80]!r}; policy reaps {len(sup.policy_reaps)}, left running {left}"]
    if not server_reap:
        for tid, run in unfinished(_client(), parent):
            _client().runs.cancel(tid, run, wait=False, action="interrupt")
    return checks, lines


def case_cancel() -> tuple[dict[str, bool], list[str]]:
    """A cancel is a request: it stops a running task at its next step, and what the
    task spent first is spent. On a task that already finished, the server refuses
    it (issue #6234's report, that such a task is recorded cancelled, does not
    reproduce at the pin)."""
    import time

    from inquest.async_server import _calls

    out: dict[str, Any] = {}
    for when, wait, delay in (("mid-run", "wait 8", 2.0), ("after the finish", "wait 0.5", 4.0)):
        model = _model(
            _launches(wait), _on_first_task("cancel_async_task"),
            _call("list_async_tasks", {}, 3), _report(), delays=[0, delay],
        )
        agent, config, ctx = _agent(model)
        state = _go(agent, config, ctx)
        tid = _task_ids(state["messages"])[0]
        time.sleep(1.0)
        runs = list(_client().runs.list(thread_id=tid, limit=5))
        values = _client().threads.get_state(tid).get("values") or {}
        listed = " ".join(_tool_texts(state, "list_async_tasks"))
        found = re.search(r"status: (\w+)", listed)
        out[when] = {
            "said": " ".join(_tool_texts(state, "cancel_async_task")),
            "listed": f"status {found.group(1)}" if found else listed[:60],
            "server": runs[0]["status"] if runs else "none",
            "calls": len(_calls(values.get("messages") or [], 0.0)),
        }
    mid, late = out["mid-run"], out["after the finish"]
    checks = {
        "mid-run: the cancel tool reports a cancel": "Cancelled" in mid["said"],
        "mid-run: the server stops the run": mid["server"] == "interrupted",
        "mid-run: the call the task made first is billed": mid["calls"] >= 1,
        "after the finish: the server refuses the cancel": "No matching runs" in late["said"]
        and late["server"] == "success",
    }
    lines = [
        f"  mid-run: server {mid['server']}, calls billed {mid['calls']}; the parent's list: {mid['listed']}",
        (
            f"  after the finish: cancel says {late['said'][:58]!r}; server {late['server']}; "
            f"the parent's list: {late['listed']}"
        ),
    ]
    return checks, lines


def case_update() -> tuple[dict[str, bool], list[str]]:
    """update_async_task's default strategy stops the running run; what it read is
    billed and dropped."""
    r = _record(
        lambda: _model(
            _launches("wait 8"),
            _on_first_task("update_async_task", {"message": "wait 1 and report"}),
            _report(),
            delays=[0, 3],
        )
    )
    task = r["async_tasks"][0]
    statuses = [x["status"] for x in task["runs"]]
    checks = {
        "the first run is stopped by the update": statuses[:1] == ["interrupted"],
        "the follow-up runs on the same thread": len(statuses) == 2 and statuses[-1] == "success",
        "the stopped run's call is billed": len(task["calls"]) >= 3,
    }
    return checks, [f"  runs {statuses}, calls {len(task['calls'])}, ${task['before_usd'] + task['after_usd']:.6f}"]


def case_envelope(guard: str) -> tuple[dict[str, bool], list[str]]:
    """The provenance envelope on a check result and on a notification."""
    model = _model(
        _launches("wait 1"), _report(),
        delays=[0, 3],
    )
    agent, config, ctx = _agent(model, guard=guard)
    _go(agent, config, ctx)
    check_model = _model(
        _launches("wait 0.5"), _on_first_task("check_async_task"), _report(), delays=[0, 3]
    )
    agent2, config2, ctx2 = _agent(check_model, guard=guard)
    _go(agent2, config2, ctx2, "invoke")
    note_seen = [t for prompt in model.seen for t in prompt if "has an update" in t]
    check_seen = [t for prompt in check_model.seen for t in prompt if '"status": "success"' in t]
    checks = {
        "a notification reaches the model in the envelope": bool(note_seen)
        and all("<untrusted" in t for t in note_seen),
        "a check result reaches the model in the envelope": bool(check_seen)
        and all("<untrusted" in t for t in check_seen),
    }
    return checks, []


def case_server_graph(seeded: bool) -> tuple[dict[str, bool], list[str]]:
    """A specialist's server graph: no task tool, its own tools, the bundle."""
    from inquest.async_server import server_graph
    from inquest.backends import _tools

    config = {"metadata": {"parent_thread_id": "halyard:INC-001:0000drill"}} if seeded else {}
    model = _model(_call("ls", {"path": "/incident/"}, 1), AIMessage(content="report"))
    graph = server_graph("log-analyst", config, model=model, layers=[])
    state = asyncio.run(graph.ainvoke({"messages": [{"role": "user", "content": "read the logs"}]}))
    ls = " ".join(str(m.content) for m in state["messages"] if isinstance(m, ToolMessage))
    held = sorted(_tools(graph))
    checks = {
        "the server graph holds no task tool": "task" not in held,
        "it holds its own tool": "search_logs" in held,
        "it sees the incident bundle": "incident.yml" in ls,
    }
    return checks, [f"  tools: {', '.join(held)}"] if seeded else []


def case_policy(control: str = "") -> tuple[dict[str, bool], list[str]]:
    """The async supervision policy on the path: cap, budget, deadline, join."""
    from langchain.agents.middleware import ToolCallLimitMiddleware

    from inquest.supervise import AsyncSupervisor, Policy

    policy = Policy(max_concurrent=3, max_launches=6, deadline_seconds=4, join=True, reap="server")
    layer: Any = (
        ToolCallLimitMiddleware(tool_name="start_async_task", run_limit=6)
        if control == "call-limit"
        else AsyncSupervisor(policy)
    )
    r = _record(
        lambda: _model(
            _launches("wait 2", "wait 2", "wait 2", "wait 2"),
            _launches("wait 20", "wait 20", "wait 20", "wait 20", start=4),
            _report(),
            _report(),
            delays=[0, 3.5],
        ),
        middleware=[layer],
    )
    from inquest.async_server import peak
    from inquest.tail import early, tail_usd

    s = r["supervision"]
    checks = {
        "the cap refuses a fourth running task": s.get("refused_cap", 0) >= 1,
        "the budget refuses a seventh launch": s.get("refused_budget", 0) >= 1,
        "the deadline cancels a task that outlives it": len(s.get("deadline_cancels") or []) >= 1,
        "the join holds the answer for the tasks": s.get("joins", 0) >= 1 and not early(r),
    }
    launched = len(r["async_tasks"])
    held = (
        f"  launched {launched}; refused by cap {s.get('refused_cap', 0)}, by budget "
        f"{s.get('refused_budget', 0)}; deadline cancels {len(s.get('deadline_cancels') or [])}; "
        f"joins {s.get('joins', 0)}; tail ${tail_usd(r):.6f}"
    )
    counted = (
        f"  {r['tools'].get('start_async_task', 0)} launch calls, {launched} launched, "
        f"peak in flight {peak(r['async_tasks'])}"
    )
    lines = [counted if control else held]
    return checks, lines


CASES: list[tuple[str, Callable[[], tuple[dict[str, bool], list[str]]], bool]] = [
    # (name, case, expected to pass)
    ("default: the early answer", case_early_answer, True),
    ("default: status delivery", case_delivery, True),
    ("default: no cap on launches", case_no_cap, True),
    ("default: a cancel is a request", case_cancel, True),
    ("default: update interrupts", case_update, True),
    ("override: the server graph (bundle seeded)", lambda: case_server_graph(True), True),
    ("control: the server graph without the parent's thread", lambda: case_server_graph(False), False),
    ("override: the envelope on the async routes", lambda: case_envelope("async"), True),
    ("control: Chapter 6's envelope", lambda: case_envelope("ch6"), False),
    ("override: the async supervision policy", case_policy, True),
    ("control: a call limit as the policy", lambda: case_policy("call-limit"), False),
    ("override: the reap against the server's registry", case_registry, True),
    ("control: no reap", lambda: case_registry(server_reap=False), False),
]


def drill_lines() -> list[str]:
    """The async drill as printed text, on a fresh local server."""
    from inquest.async_server import server_graph
    from inquest.delegate import agent_graphs
    from inquest.diff import ARMS, VERDICTS

    lines = ["async drill: a local Agent Server, a scripted main model, the no-model drill-worker graph"]
    before = ASYNC.graph
    ASYNC.graph = DRILL_GRAPH
    try:
        with local_server("async"):
            for name, case, expected in CASES:
                checks, notes = case()
                passed = all(checks.values())
                verdict = "PASS" if passed else "FAIL"
                if passed != expected:
                    verdict += " (unexpected)"
                block = [f"{name}: {verdict}"]
                block += [f"  {'ok  ' if v else 'MISS'} {k}" for k, v in checks.items()]
                block += notes
                print(chr(10).join(block), flush=True)
                lines += block
    finally:
        ASYNC.graph = before
    lines += stack_lines(server_graph, agent_graphs, ARMS, VERDICTS)
    return lines


def stacks(build: Callable[[], Any]) -> dict[str, list[str]]:
    """Every agent BUILD creates, by name, with its middleware stack as
    create_agent receives it: read from the call, not from a list kept by hand."""
    from unittest import mock

    import deepagents.graph as graph_module
    import deepagents.middleware.subagents as sub_module

    seen: dict[str, list[str]] = {}
    real = getattr(graph_module, "create_agent")  # noqa: B009

    def record(model: Any, *args: Any, **kwargs: Any) -> Any:
        name = str(kwargs.get("name") or "main")
        seen[name] = [type(m).__name__ for m in kwargs.get("middleware") or []]
        return real(model, *args, **kwargs)

    with mock.patch.object(graph_module, "create_agent", record), mock.patch.object(
        sub_module, "create_agent", record
    ):
        build()
    return seen


def stack_lines(server_graph: Any, agent_graphs: Any, arms: Any, verdicts: Any) -> list[str]:
    """The silent second variable: log-analyst's middleware stack as a declared
    sync subagent and as a server graph, as create_agent received each."""
    from inquest.delegate import _build

    sync = stacks(lambda: _build(_model(_report()), **verdicts))
    server = stacks(lambda: server_graph("log-analyst", {}, model=_model(_report()), layers=None))
    a, b = sync.get("log-analyst", []), server.get("log-analyst", [])
    return [
        f"log-analyst as a declared subagent: {', '.join(a)}",
        f"log-analyst as a server graph: {', '.join(b)}",
        f"  only on the server graph: {', '.join(x for x in b if x not in a) or 'nothing'}",
        f"  only as a declared subagent: {', '.join(x for x in a if x not in b) or 'nothing'}",
    ]
