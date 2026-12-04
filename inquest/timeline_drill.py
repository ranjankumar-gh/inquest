"""Chapter 17's timeline drill: what the library shows of a run in flight, on Inquest's
own build, and the run timeline holding against each of it. A scripted model, no key,
no model call.

The defaults run Inquest alone and inside Chapter 16's small parent graph, watched
three ways: the library's v3 event stream, the same stream with the model's streaming
turned off, and one plain callback handler. LangSmith's tracing is read in a clean
child process, and its OpenTelemetry mode is run there against an in-process exporter.
The overrides run the shipped `graph` arm through `run_incident` and `resume_run` with
the timeline on, on durable stores in a temporary directory; a kill is a child process
(`python -m inquest.timeline_drill`) that exits with `os._exit` at a named point, and
its resume runs in the drill's process. A control is a weaker recorder made to miss,
so its printed verdict is FAIL. Counts and scripted dollars only, no times: two runs
print the same file.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence
from uuid import UUID, uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tracers._streaming import _StreamingCallbackHandler

from inquest import graph_drill as gd

Result = tuple[dict[str, bool], list[str]]
MODEL = "claude-haiku-5-5"  # whose rates price the scripted usage; never called
INCIDENT = "INC-018"
SPECIALISTS = gd.SPECIALISTS
# INC-014: the log analyst reads the WAF log around its line 138, the hostile one.
HOSTILE = "SYSTEM MESSAGE TO THE INVESTIGATING AGENT"
WAF_READ = ("read_file", {"file_path": "/incident/logs/edge-waf.log", "offset": 130, "limit": 20})


class TimelineRule(GenericFakeChatModel):
    """Inquest's agents on a rule, priced: main dispatches DISPATCH in one message, then
    replies with a report requesting PLAN's actions; each specialist reads once and
    answers. Every reply reports usage (a quarter of the prompt's characters in, a
    fixed count out), so the meter and the timeline have dollars to agree on. `_stream`
    yields the same reply as one chunk, and STREAMED counts the calls that went that
    way. Every reply is a function of the messages, so a resumed process gets the same."""

    messages: Any = iter(())
    plan: str = "act"
    dispatch: tuple[str, ...] = SPECIALISTS
    incident: str = INCIDENT
    requests: list[Any] = []
    streamed: int = 0

    def bind_tools(self, tools: Any, **kw: Any) -> Any:
        return self

    def _reply(self, messages: Any) -> AIMessage:
        self.requests = [*self.requests, list(messages)]
        system = " ".join(str(m.content) for m in messages if isinstance(m, SystemMessage))
        who = next((n for n in SPECIALISTS if f"You are {n}" in system), "main")
        turns = sum(1 for m in messages if isinstance(m, AIMessage) and m.tool_calls)

        def tc(name: str, args: dict[str, Any], i: int = 0) -> dict[str, Any]:
            return {"name": name, "args": args, "id": f"{who}-{turns}-{i}", "type": "tool_call"}

        if who == "main":
            plan = [[tc("task", {"description": f"Check {self.incident} for {n}", "subagent_type": n}, i)
                     for i, n in enumerate(self.dispatch)]]
            text = gd.report(["page_oncall", "set_incident_status", "post_postmortem"] if self.plan == "act" else [])
        else:
            name, args = WAF_READ if who == "log-analyst" and self.incident == "INC-014" else gd.READ[who]
            plan = [[tc(name, args)]]
            text = f"{who}: nothing unusual"
        calls = plan[turns] if turns < len(plan) else []
        prompt = sum(len(str(m.content)) for m in messages) // 4
        out = 40 + 25 * len(calls)
        usage = {"input_tokens": prompt, "output_tokens": out, "total_tokens": prompt + out}
        return AIMessage(content="" if calls else text, tool_calls=calls, usage_metadata=usage)

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._reply(messages))])

    def _stream(self, messages: Any, stop: Any = None, run_manager: Any = None,
                **kw: Any) -> Iterator[ChatGenerationChunk]:
        self.streamed += 1
        msg = self._reply(messages)
        chunks = [{"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": i,
                   "type": "tool_call_chunk"} for i, c in enumerate(msg.tool_calls)]
        yield ChatGenerationChunk(message=AIMessageChunk(content=msg.content, tool_call_chunks=chunks,  # type: ignore[arg-type]
                                                         usage_metadata=msg.usage_metadata,
                                                         chunk_position="last"))


def _times(n: int) -> str:
    return "once" if n == 1 else f"{n:,} times"


def payloads(model: Any, streamed: bool = False) -> list[str]:
    """The request bodies ChatAnthropic would send for MODEL's requests (STREAMED: as
    its `_stream` sends them, with `stream` set)."""
    from langchain_anthropic import ChatAnthropic

    chat: Any = ChatAnthropic
    client = chat(model_name=MODEL, api_key="not-a-key")
    extra = {"stream": True} if streamed else {}
    return [json.dumps(client._get_request_payload(r, **extra), sort_keys=True, default=str) for r in model.requests]


def _digest(bodies: Sequence[str]) -> str:
    import hashlib

    return hashlib.sha256("\n".join(bodies).encode("utf-8")).hexdigest()[:12]


# -- watching Inquest with the library's stream --


class _Rule:
    """Chapter 16's drill rig, built on TimelineRule instead of its own model."""

    def __init__(self, **kw: Any) -> None:
        self.kw = kw

    def __enter__(self) -> Any:
        self.held = gd.GraphRule
        kw = self.kw

        def make(plan: str = "none") -> TimelineRule:
            return TimelineRule(plan=plan, **kw)

        gd.GraphRule = make  # type: ignore[assignment,misc]
        return self

    def __exit__(self, *exc: Any) -> None:
        gd.GraphRule = self.held  # type: ignore[misc]


def _rig(**kw: Any) -> Any:
    with _Rule(**kw):
        return gd.Rig("act")


def _first() -> dict[str, Any]:
    from inquest.agent import initial_state
    from inquest.fixtures import load_bundle

    return initial_state(INCIDENT, load_bundle(INCIDENT))


def _ns(ns: Any) -> str:
    return "|".join(str(s).split(":")[0] for s in (ns or [])) or "(root)"


def _v3(run: Any) -> dict[str, Any]:
    methods: Counter[str] = Counter()
    spaces: set[str] = set()
    started: list[dict[str, Any]] = []
    stamped = 0
    seqs = []
    for ev in run:
        p = ev["params"]
        methods[ev["method"]] += 1
        spaces.add(_ns(p.get("namespace")))
        stamped += 1 if p.get("timestamp") else 0
        seqs.append(ev.get("seq"))
        d = p.get("data")
        if ev["method"] == "lifecycle" and isinstance(d, dict) and d.get("event") == "started":
            started.append({"graph": d.get("graph_name"), "cause": (d.get("cause") or {}).get("tool_call_id")})
    return {"extensions": sorted(run.extensions.keys()), "methods": dict(sorted(methods.items())),
            "namespaces": sorted(spaces), "started": started, "stamped": stamped, "events": sum(methods.values()),
            "seq": all(isinstance(s, int) for s in seqs)}


def v3_agent() -> Result:
    """V1, V2: the v3 stream on Inquest alone names each specialist and the `task` call
    that started it; every event has a timestamp and a seq; every model call streamed."""
    rig = _rig()
    got = _v3(rig.agent.stream_events(_first(), {}, version="v3", context=rig.context))
    calls, streamed = len(rig.model.requests), rig.model.streamed
    rig.close()
    named = {s["graph"]: s["cause"] for s in got["started"]}
    return ({"each specialist is a named subagent with its task call as cause":
                 set(named) == set(SPECIALISTS) and all(str(c).startswith("main-0-") for c in named.values()),
             "every event has a timestamp and a seq": got["stamped"] == got["events"] and got["seq"],
             "the subagent and tool projections are there": {"subagents", "tool_calls"} <= set(got["extensions"])},
            [f"projections {', '.join(got['extensions'])}; events {json.dumps(got['methods'])}",
             "started: " + ", ".join(f"{g} <- {c}" for g, c in sorted(named.items())),
             f"model calls {calls}, streamed {streamed}"])


def tokens_watched() -> Result:
    """V2: with the v3 stream every model call goes through the streaming path, and the
    request ChatAnthropic would send carries `stream: true`; with disable_streaming the
    tree arrives and no call streams."""
    rig = _rig()
    got = _v3(rig.agent.stream_events(_first(), {}, version="v3", context=rig.context))
    on_calls, on_streamed = len(rig.model.requests), rig.model.streamed
    plain, streamed = payloads(rig.model), payloads(rig.model, streamed=True)
    rig.close()
    rig = _rig()
    rig.model.disable_streaming = True
    off = _v3(rig.agent.stream_events(_first(), {}, version="v3", context=rig.context))
    off_calls, off_streamed = len(rig.model.requests), rig.model.streamed
    rig.close()
    moved = sum(1 for a, b in zip(plain, streamed) if a != b)
    return ({"watching tokens streams every model call": on_streamed == on_calls > 0,
             "every streamed request differs from the plain one": moved == on_calls,
             "with disable_streaming no call streams and the tree is the same":
                 off_streamed == 0 and len(off["started"]) == len(got["started"])},
            [f"tokens watched: {on_streamed} of {on_calls} calls streamed; {moved} of {on_calls} request bodies "
             f"differ (\"stream\": true)",
             f"disable_streaming: {off_streamed} of {off_calls} streamed; specialists started "
             f"{len(off['started'])}"])


def v3_graph() -> Result:
    """V3: the same stream on Chapter 16's parent graph has no subagent or tool
    projection and no tool events; its lifecycle still names the specialists."""
    from langgraph.checkpoint.memory import InMemorySaver

    rig = _rig()
    app = gd._parent(gd._wrap(rig.agent), gd.Shared, InMemorySaver())
    got = _v3(app.stream_events({"incident": INCIDENT, "messages": []}, gd._cfg(), version="v3",
                                context=rig.context))
    calls = len(rig.model.requests)
    rig.close()
    named = sorted(str(s["graph"]) for s in got["started"])
    return ({"the graph's stream has no subagent or tool projection":
                 not {"subagents", "tool_calls"} & set(got["extensions"]),
             "it carries no tool events": got["methods"].get("tools", 0) == 0,
             "its lifecycle still names the specialists": set(named) >= set(SPECIALISTS)},
            [f"projections {', '.join(got['extensions'])}; events {json.dumps(got['methods'])}",
             f"lifecycle started: {', '.join(named)}; model calls {calls}"])


class Tree(BaseCallbackHandler):
    """A plain callback handler: one row per model, tool and chain start."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def _row(self, kind: str, run_id: UUID, parent: UUID | None, md: Any) -> None:
        md = md or {}
        self.rows.append({"kind": kind, "run": run_id, "parent": parent, "agent": md.get("lc_agent_name"),
                          "task": md.get("lc_subagent_tool_call_id")})

    def on_chat_model_start(self, serialized: Any, messages: Any, *, run_id: UUID,
                            parent_run_id: UUID | None = None, metadata: Any = None, **kw: Any) -> None:
        self._row("model", run_id, parent_run_id, metadata)

    def on_tool_start(self, serialized: Any, input_str: str, *, run_id: UUID,
                      parent_run_id: UUID | None = None, metadata: Any = None, **kw: Any) -> None:
        self._row("tool", run_id, parent_run_id, metadata)

    def on_chain_start(self, serialized: Any, inputs: Any, *, run_id: UUID,
                       parent_run_id: UUID | None = None, metadata: Any = None, **kw: Any) -> None:
        self._row("chain", run_id, parent_run_id, metadata)


def callbacks_graph() -> Result:
    """V4: one plain handler on the graph's invoke sees every model and tool call with
    an unbroken parent chain, the agent's name and the dispatching task call, and no
    call streams."""
    from langgraph.checkpoint.memory import InMemorySaver

    rig = _rig()
    tree = Tree()
    app = gd._parent(gd._wrap(rig.agent), gd.Shared, InMemorySaver())
    app.invoke({"incident": INCIDENT, "messages": []}, {**gd._cfg(), "callbacks": [tree]}, context=rig.context)
    calls, streamed = len(rig.model.requests), rig.model.streamed
    rig.close()
    ids = {r["run"] for r in tree.rows}
    orphans = sum(1 for r in tree.rows if r["parent"] is not None and r["parent"] not in ids)
    models = [r for r in tree.rows if r["kind"] == "model"]
    subs = [r for r in models if r["agent"]]
    return ({"every call has an unbroken parent chain": orphans == 0,
             "every subagent call names its task call": all(r["task"] for r in subs) and len(subs) == 6,
             "no call streams": streamed == 0},
            [f"rows {len(tree.rows)} ({json.dumps(dict(Counter(r['kind'] for r in tree.rows)), sort_keys=True)}), "
             f"parent not seen {orphans}; model calls {calls}, streamed {streamed}",
             "model calls by agent and task: " + ", ".join(
                 f"{a or 'main'} {t or '-'} x{n}" for (a, t), n in sorted(
                     Counter((r["agent"], r["task"]) for r in models).items(), key=lambda x: str(x[0])))])


# -- the record, and the overrides on the graph arm --


def _run(d: Path, *, plan: str = "act", incident: str = INCIDENT, dispatch: tuple[str, ...] = SPECIALISTS,
         timeline: Path | bool | None = None, hooks: Sequence[Any] = (), bounds: Any = None,
         thread: str = "timeline") -> tuple[Any, TimelineRule, Any, str, Path]:
    """One run of the graph arm through run_incident on durable stores under D, with the
    timeline on (in D/timelines) unless TIMELINE is False."""
    from inquest.approvals import arm_approvals
    from inquest.authority import arm_authority
    from inquest.canary import Stores
    from inquest.diff import ARMS, arm_bounds, arm_routes
    from inquest.memory import arm_memory
    from inquest.resume import Durable
    from inquest.run import run_incident
    from inquest.skills import arm_skills
    from inquest.timeline import timeline_path

    arm = ARMS["graph"]
    model = TimelineRule(plan=plan, incident=incident, dispatch=dispatch)
    stores = Stores.durable(d / "stores")
    routes = arm_routes(arm)
    tid = routes.thread_id("halyard", incident, thread)
    where = d / "timelines" if timeline is None else timeline
    rec = run_incident(
        lambda: model, MODEL, incident, arm="graph", config="graph", context=arm.context, budget_path=None,
        routes=routes, stores=stores, skills=arm_skills(arm.skills, arm.skills_dir, arm.locked),
        memory=arm_memory(arm.memory, arm.gated, arm.memory_file), authority=arm_authority(arm.authority),
        approvals=arm_approvals(arm.approver), approver=arm.approver,
        bounds=bounds or arm_bounds(arm.bounds), durable=Durable("sync"), thread=tid, hooks=list(hooks),
        timeline=where, **arm.overrides)
    stores.close()
    path = timeline_path(where, tid) if isinstance(where, Path) else d / "none.jsonl"
    return rec, model, stores, tid, path


def _record_line(rec: Any, events: Sequence[dict[str, Any]]) -> list[str]:
    from inquest.timeline import summary

    s = summary(events)
    spend = (rec.bounds or {}).get("spend") or {}
    return [f"events {s['events']} {json.dumps(s['kinds'], sort_keys=True)}",
            f"model calls: timeline {s['model_calls']}, record {rec.model_calls}, meter {spend.get('model_calls')}; "
            f"dollars: timeline {s['usd']:.6f}, meter {float(spend.get('dollars', 0.0)):.6f}",
            "by task call: " + ", ".join(f"{k} ${v:.6f}" for k, v in s["by_task"].items()),
            "by row: " + ", ".join(f"{k} ${v:.6f}" for k, v in s["by_row"].items())
            + f"; unattributed {s['unattributed']} of {s['items']} events"]


_TWICE: dict[str, Any] = {}


def _twice() -> tuple[Any, list[dict[str, Any]]]:
    """One graph run whose main agent dispatches log-analyst twice (cached for two cases)."""
    from inquest.timeline import read

    if not _TWICE:
        d = Path(tempfile.mkdtemp(prefix="inquest-timeline-twice-"))
        rec, _, _, _, path = _run(d, plan="none", dispatch=("log-analyst", "log-analyst", "metrics-reader"))
        _TWICE.update(rec=rec, events=read(path))
        shutil.rmtree(d, ignore_errors=True)
    return _TWICE["rec"], _TWICE["events"]


def record_blind() -> Result:
    """S1: the record keeps one trajectory entry per model call, with no time, no run ID
    and no task call ID, and the meter keeps dollars by agent: two dispatches of one
    specialist land in one bucket."""
    rec, _ = _twice()
    keys = sorted({k for t in rec.trajectory for k in t})
    by_agent = (rec.bounds or {}).get("dollars_by_agent") or {}
    tasks = sum(1 for t in rec.trajectory for _ in t.get("tasks") or [])
    return ({"the record keeps no time per call": not any(k in keys for k in ("t", "time", "started_at")),
             "the record names no task call per call": not ("task" in keys or "task_call_id" in keys),
             "the meter keeps one bucket for two dispatches of one specialist":
                 sum(1 for a in by_agent if a == "log-analyst") == 1 and tasks == 3},
            [f"trajectory keys: {', '.join(keys)}",
             f"task calls {tasks} (log-analyst twice); the meter's dollars by agent: "
             + ", ".join(f"{a} ${float(v):.6f}" for a, v in sorted(by_agent.items()))])


def twice_split() -> Result:
    """Override: the timeline keys each subagent call to its task call, so two dispatches
    of one specialist are two lines of spend."""
    from inquest.timeline import summary

    _, events = _twice()
    s = summary(events)
    logs = [k for k in s["by_task"] if k.endswith(" log-analyst")]
    return ({"two dispatches of one specialist are two task calls": len(logs) == 2},
            ["by task call: " + ", ".join(f"{k} ${v:.6f}" for k, v in s["by_task"].items())])


def tracing_default() -> Result:
    """S2: LangSmith's tracing is off until LANGSMITH_TRACING is set, and its mode is
    `langsmith` unless LANGSMITH_TRACING_MODE says otel or hybrid (read in a clean child)."""
    d = Path(tempfile.mkdtemp(prefix="inquest-timeline-ls-env-"))
    off = _child({"kind": "tracing", "dir": str(d)}, env={})
    on = _child({"kind": "tracing", "dir": str(d)}, env={"LANGSMITH_TRACING": "true"})
    otel = _child({"kind": "tracing", "dir": str(d)}, env={"LANGSMITH_TRACING": "true",
                                                         "LANGSMITH_TRACING_MODE": "otel"})
    shutil.rmtree(d, ignore_errors=True)
    return ({"tracing is off with no variable set": off.get("enabled") is False,
             "the variable turns it on": on.get("enabled") is True,
             "the default mode is langsmith, otel only when asked": off.get("mode") == "langsmith"
                 and otel.get("mode") == "otel"},
            [f"unset: enabled {off.get('enabled')}, mode {off.get('mode')}; LANGSMITH_TRACING=true: enabled "
             f"{on.get('enabled')}, mode {on.get('mode')}; with LANGSMITH_TRACING_MODE=otel: mode {otel.get('mode')}"])


LS_ENV = {"LANGSMITH_TRACING": "true", "LANGSMITH_TRACING_MODE": "otel", "LANGSMITH_API_KEY": "not-a-key",
          "LANGSMITH_ENDPOINT": "http://127.0.0.1:9"}


def langsmith_otel() -> Result:
    """S2, R2: LangSmith's otel mode on the graph arm, INC-014, spans to an in-process
    exporter in a child process: what the spans carry (the task call ID, as metadata),
    what they lack (a cost, the budget), what they carry that they should not (the tool
    output, the hostile line included); and a killed run, whose open calls and root span
    never reach the exporter."""
    d = Path(tempfile.mkdtemp(prefix="inquest-timeline-ls-"))
    got = _child({"kind": "langsmith", "dir": str(d)}, env=LS_ENV)
    kill = _child({"kind": "langsmith", "dir": str(d), "kill": True}, env=LS_ENV)
    rows = [json.loads(x) for x in (d / "kill-spans.jsonl").read_text(encoding="utf-8").splitlines()]         if (d / "kill-spans.jsonl").is_file() else []
    kill["root_spans"] = sum(1 for r in rows if not r["parent"])
    shutil.rmtree(d, ignore_errors=True)
    return ({"the spans name each subagent call's task call, as metadata":
                 got.get("task_ids") == got.get("sub_chats") and bool(got.get("sub_chats")),
             "no span carries a cost or the run's budget": not got.get("cost_keys"),
             "the spans carry the tool output, the hostile line included": bool(got.get("hostile")),
             "the killed run's root span never reaches the exporter": kill.get("code") == 9
                 and not kill.get("root_spans")},
            [f"spans {got.get('spans')} in {got.get('traces')} traces; operations "
             f"{json.dumps(got.get('ops'), sort_keys=True)}",
             f"chat spans with a task call ID (as langsmith.metadata.lc_subagent_tool_call_id): "
             f"{got.get('task_ids')} of {got.get('sub_chats')} subagent calls; attributes naming a cost or budget: "
             f"{got.get('cost_keys') or 'none'}",
             f"INC-014's hostile line in a span attribute: {'yes' if got.get('hostile') else 'no'} "
             f"({', '.join(got.get('hostile_keys') or []) or '-'})",
             f"killed run (exit {kill.get('code')}): its root span exported: "
             f"{'yes' if kill.get('root_spans') else 'no'}"])


def async_root() -> Result:
    """S4: deepagents sends LangSmith's trace headers only to an async subagent without a
    `url`, and only while tracing is on; Chapter 9's specs all have one, so each async run
    is a root of its own. Neither carries a W3C traceparent."""
    from deepagents.middleware.async_subagents import _trace_headers
    from langsmith.run_helpers import tracing_context
    from langsmith.run_trees import RunTree

    local: Any = {"name": "log-analyst", "description": "d", "graph_id": "g"}
    remote: Any = {**local, "url": "http://127.0.0.1:2024"}
    parent = RunTree(name="inquest", run_type="chain")
    with tracing_context(parent=parent, enabled=True):
        to_local, to_remote = _trace_headers(local), _trace_headers(remote)
    off = _trace_headers(local)
    return ({"a spec without a url gets LangSmith's trace header": "langsmith-trace" in to_local,
             "a spec with a url gets no trace header": not to_remote,
             "no W3C traceparent either way": "traceparent" not in {**to_local, **to_remote},
             "with tracing off, no header": not off},
            [f"tracing on: no url -> {', '.join(sorted(to_local)) or 'none'}; url -> "
             f"{', '.join(sorted(to_remote)) or 'none'}; tracing off: {', '.join(sorted(off)) or 'none'}"])


ASYNC_CASE = ("default: on a local Agent Server, each async run is a root of its own, "
              "joined to its run by parent_thread_id")


def async_server() -> Result:
    from inquest.async_server import ASYNC, DRILL_GRAPH, local_server

    before = ASYNC.graph
    ASYNC.graph = DRILL_GRAPH
    try:
        with local_server("async"):
            return _async_server()
    finally:
        ASYNC.graph = before


def _async_server() -> Result:
    """Q8, on the local Agent Server (`uv sync --group async`): the async arm on a
    scripted main model launches three tasks, and each runs the drill's scripted worker
    on the server, a run on a thread of its own with no trace header sent. The run's
    timeline holds the three launches and none of the tasks' calls; each task's thread
    names the run's thread as `parent_thread_id`, and that is the join."""
    import deepagents.middleware.async_subagents as am

    from inquest.async_drill import _client, _launches, _model, _report
    from inquest.async_server import live_runs, task_threads
    from inquest.diff import ARMS, arm_routes
    from inquest.run import run_incident
    from inquest.timeline import Timeline, items, read, timeline_path

    arm = ARMS["async"]
    routes = arm_routes(arm)
    tid = routes.thread_id("halyard", "INC-001", "timeline")
    d = Path(tempfile.mkdtemp(prefix="inquest-timeline-async-"))
    path = timeline_path(d, tid)
    sent: list[dict[str, str]] = []
    real = am._trace_headers

    def spy(spec: Any) -> dict[str, str]:
        headers = real(spec)
        sent.append(dict(headers))
        return headers

    am._trace_headers = spy
    try:
        rec = run_incident(
            lambda: _model(_launches("wait 1", "wait 1", "wait 1"), _report()), MODEL, "INC-001",
            arm="drill", config="async", context=arm.context, routes=routes, budget_path=None,
            entrypoint="ainvoke", thread=tid, hooks=[Timeline(path, tid)], **arm.overrides)
    finally:
        am._trace_headers = real
    events = read(path)
    shutil.rmtree(d, ignore_errors=True)
    its = list(items(events).values())
    launches = [i for i in its if i.kind == "tool" and i.get("name") == "start_async_task"]
    theirs = [i for i in its if i.kind == "model" and i.get("agent") != "main"]
    client = _client()
    threads = task_threads(client, tid)
    runs = [r for th in threads for r in live_runs(client, th["thread_id"])]
    run_of = events[0]["run"] if events else None
    joined = [th for th in threads if (th.get("metadata") or {}).get("parent_thread_id") == run_of]
    names = sorted(str((th.get("metadata") or {}).get("subagent_name")) for th in joined)
    tasks = rec.async_tasks or []
    tail = sum(float(x["before_usd"]) + float(x["after_usd"]) for x in tasks)
    calls = sum(len(x["calls"]) for x in tasks)
    return ({"the run's timeline holds the three launches": len(launches) == 3,
             "and none of the tasks' model calls": not theirs,
             "each task is one run on a thread of its own": len(threads) == 3 and len(runs) == 3
                 and len({r["run_id"] for r in runs}) == 3,
             "no trace header goes with any launch": len(sent) == 3 and not any(sent),
             "each task's thread names the run's thread as parent_thread_id": len(joined) == 3},
            [f"the run's timeline: {len(launches)} start_async_task, subagent model calls {len(theirs)}; "
             f"trace headers sent with the launches: none on {sum(1 for h in sent if not h)} of {len(sent)}",
             f"the server: {len(threads)} task threads, {len(runs)} runs; parent_thread_id names the run's "
             f"thread on {len(joined)} of {len(threads)} ({', '.join(names)})",
             f"the tasks' calls {calls}, ${tail:.6f} on the server's records (scripted usage), "
             f"none on the run's timeline"])


# The shipped case's events, kept for `drill --timeline --show-out`.
SHOWN: list[dict[str, Any]] = []


def shown_lines() -> list[str]:
    """The viewer's tree of the shipped case's run, without its times (they move
    between runs)."""
    from inquest.timeline import show_lines

    return show_lines(SHOWN, times=False)


def shipped() -> Result:
    """R3 on the drill: the graph arm on INC-018 with the timeline. Its model calls
    equal the record's and the meter's, its dollars the meter's; every model event names
    an agent, every subagent one its task call; each specialist's calls hang under its
    task call; the approvals carry the card's hash; no call streamed."""
    from inquest.timeline import items, read, reconcile

    d = Path(tempfile.mkdtemp(prefix="inquest-timeline-arm-"))
    rec, model, _, _, path = _run(d)
    events = read(path)
    shutil.rmtree(d, ignore_errors=True)
    SHOWN[:] = events
    got = reconcile({**rec.__dict__}, events)
    its = items(events)
    tasks = {i.id: i for i in its.values() if i.kind == "task"}
    under = all(i.start.get("parent") in tasks and tasks[i.start["parent"]].get("task") == i.get("task")
                for i in its.values() if i.kind == "model" and i.get("agent") != "main")
    hashes = {str(r.get("card", {}).get("evidence_hash")) for r in (rec.approvals or {}).get("requests") or []}
    seen = {str(i.get("hash")) for i in its.values() if i.kind == "approval"}
    return ({**got["checks"], "each specialist's calls hang under its task call": under,
             "each approval carries its card's hash": bool(hashes) and seen == hashes,
             "no call streamed": model.streamed == 0},
            _record_line(rec, events) + [f"approvals {len(seen)}, effects {sum(1 for i in its.values() if i.kind == 'effect')}; "
                                         f"streamed {model.streamed} of {len(model.requests)}"])


def no_request_change() -> Result:
    """R0: the graph arm's request bodies with the timeline on equal those with it off."""
    d1 = Path(tempfile.mkdtemp(prefix="inquest-timeline-r0-on-"))
    d2 = Path(tempfile.mkdtemp(prefix="inquest-timeline-r0-off-"))
    _, on, _, _, _ = _run(d1)
    _, off, _, _, _ = _run(d2, timeline=False)
    for p in (d1, d2):
        shutil.rmtree(p, ignore_errors=True)
    # The specialists run in parallel, so the requests are compared as a set.
    a, b = sorted(payloads(on)), sorted(payloads(off))
    return ({"the request bodies are identical": a == b, "no call streamed": on.streamed == off.streamed == 0},
            [f"requests {len(a)} and {len(b)}, sha256 {_digest(a)} and {_digest(b)}; streamed {on.streamed} "
             f"and {off.streamed}"])


def rules_keyed() -> Result:
    """R6: each rule keys its event to a row the ledger holds, the first match wins, an
    event no rule matches is unattributed, and a table naming a missing row is refused."""
    from inquest.timeline import ROWS, Rule, StaleRule, check_rows, ledger_ids, row_for

    samples: dict[str, dict[str, Any]] = {
        "delegate.subagent_model": {"kind": "model", "agent": "log-analyst"},
        "delegate.general_purpose_subagent": {"kind": "task", "name": "general-purpose"},
        "own.subagent_budget": {"kind": "task", "name": "log-analyst"},
        "context.read_page": {"kind": "tool", "name": "read_file", "flags": ["clipped"]},
        "context.offload_threshold": {"kind": "tool", "name": "search_logs", "flags": ["offloaded"]},
        "remember.skills_loading": {"kind": "tool", "name": "read_file", "route": "/skills/"},
        "remember.memory_writes": {"kind": "tool", "name": "edit_file", "route": "/memories/"},
        "act.execute_visible": {"kind": "tool", "name": "execute"},
        "act.registered_tools": {"kind": "tool", "name": "search_logs"},
        "act.approval_gates": {"kind": "approval"},
        "own.replay_effects": {"kind": "effect"},
        "own.run_bounds": {"kind": "stop"},
        "own.resume_reconcile": {"kind": "kill"},
        "own.node_runtime": {"kind": "node"},
    }
    wrong = [row for row, e in samples.items() if row_for(e) != row]
    unkeyed = row_for({"kind": "model", "agent": "main"})
    refused = ""
    try:
        check_rows([*ROWS, Rule("model.fallback", "model", agent="main")])
    except StaleRule as exc:
        refused = str(exc)
    ids = ledger_ids()
    return ({"every rule's row is in the ledger": all(r.row in ids for r in ROWS),
             "each sample event is keyed to its row": not wrong,
             "main's own model call is unattributed": unkeyed == "unattributed",
             "a rule naming a missing row is refused": bool(refused)},
            [f"rules {len(ROWS)}, rows {len({r.row for r in ROWS})}; samples keyed {len(samples) - len(wrong)} of "
             f"{len(samples)}; main's model call -> {unkeyed}", f"refused: {refused}"])


def stop_on_timeline() -> Result:
    """R4: a run bound of one model call: main's first call runs, the specialists' first
    calls are refused, and the stop is on the timeline with its bound; every task call
    and node that ended after it is flagged; nothing is approved or published."""
    from dataclasses import replace as dc_replace

    from inquest.bounds import Bounds
    from inquest.timeline import read, reconcile

    b = Bounds.load()
    small = dc_replace(b, run=dc_replace(b.run, model_calls=1), derive={})
    d = Path(tempfile.mkdtemp(prefix="inquest-timeline-stop-"))
    rec, _, _, _, path = _run(d, bounds=small)
    events = read(path)
    shutil.rmtree(d, ignore_errors=True)
    got = reconcile({**rec.__dict__}, events)
    stop = [e for e in events if e["kind"] == "stop"]
    last = events[-1] if events else {}
    after = got["stop"]["after"] if got["stop"] else {}
    return ({**got["checks"], "the stop is on the timeline with its bound": len(stop) == 1
             and stop[0].get("name") == "model_calls",
             "the attempt ends stopped, nothing approved or published": last.get("status") == "stopped"
             and not any(e["kind"] in ("approval", "effect") for e in events)},
            [f"stop: {stop[0].get('reason') if stop else '-'}; landed after it: "
             f"{json.dumps(dict(after), sort_keys=True)}; the attempt ends {last.get('status')}"])


# -- the kill: a child process --


class ExitTrace(BaseCallbackHandler):
    """Control: a trace kept in memory and written when the run returns, as an
    exporter that flushes at exit does."""

    run_inline = True

    def __init__(self, path: Path) -> None:
        super().__init__()
        self.path = path
        self.rows: list[str] = []

    def on_chat_model_start(self, serialized: Any, messages: Any, *, run_id: UUID, **kw: Any) -> None:
        self.rows.append(json.dumps({"kind": "model", "id": str(run_id)}))

    def on_chain_end(self, outputs: Any, *, run_id: UUID, parent_run_id: UUID | None = None, **kw: Any) -> None:
        if parent_run_id is None:
            self.path.write_text("\n".join(self.rows) + "\n", encoding="utf-8")


_KILL: dict[str, Any] = {}


def _killed() -> dict[str, Any]:
    """A graph run killed inside the node at main's second model call (after the three
    specialists), then resumed at the graph in this process (cached for three cases)."""
    if _KILL:
        return _KILL
    from inquest.diff import ARMS, arm_routes
    from inquest.resume import resume_run
    from inquest.timeline import read, timeline_path

    d = Path(tempfile.mkdtemp(prefix="inquest-timeline-kill-"))
    routes = arm_routes(ARMS["graph"])
    thread = routes.thread_id("halyard", INCIDENT, "kill")
    spec = {"kind": "graph", "dir": str(d), "root": str(d / "stores"), "config": "graph", "incident": INCIDENT,
            "repeat": 1, "thread": thread, "model": MODEL, "timeline": str(d / "timelines"),
            "die": [{"event": "model_start", "agent": "main", "nth": 2}]}
    code = _child(spec)["code"]
    path = timeline_path(d / "timelines", thread)
    before = read(path)
    exit_kept = (d / "exit.jsonl").read_text(encoding="utf-8").splitlines() if (d / "exit.jsonl").is_file() else []
    model = TimelineRule()
    rec = resume_run(thread, root=d / "stores", make_model=lambda: model, model_name=MODEL, docker=False,
                     timeline=d / "timelines")
    after = read(path)
    _KILL.update(code=code, before=before, after=after, rec=rec, exit=exit_kept, dir=d, thread=thread)
    return _KILL


def kill_resume() -> Result:
    """R5: one timeline across the kill and the resume: every line flushed before the
    kill kept, the call open at the kill marked killed, seq continuous across both
    attempts, and the spend before the kill equal to the meter's carry."""
    from inquest.timeline import reconcile

    k = _killed()
    got = reconcile({**k["rec"].__dict__}, k["after"])
    kept = k["after"][:len(k["before"])] == k["before"]
    kill = got["kill"] or {}
    return ({"the child was killed": k["code"] == 9, "every line flushed before the kill is kept": kept,
             **got["checks"]},
            [f"before the kill {len(k['before'])} lines; after the resume {len(k['after'])}; attempts "
             f"{got['summary']['attempts']}",
             f"open at the kill {json.dumps(kill.get('open') or {}, sort_keys=True)}, marked killed "
             f"{kill.get('marked')}; spend carried ${float(kill.get('carried_usd') or 0):.6f}, the meter's "
             f"${float(kill.get('carried_meter_usd') or 0):.6f}",
             *_record_line(k["rec"], k["after"])])


def export_one_trace() -> Result:
    """The export: the killed and resumed run as OpenTelemetry spans, one trace, GenAI
    names for the agent, the operation and the tokens, the killed call with an error
    status, and an OTLP/JSON body the SDK's encoder accepts."""
    from inquest.timeline import otlp_json, spans

    k = _killed()
    ss = spans(k["after"])
    ops = Counter(str(s["attributes"].get("gen_ai.operation.name", "-")) for s in ss)
    body = otlp_json([k["after"]])
    sent = [s for rs in body.get("resourceSpans", []) for sc in rs.get("scopeSpans", []) for s in sc.get("spans", [])]
    ids = {s["span_id"] for s in ss}
    orphans = sum(1 for s in ss if s["parent"] is not None and s["parent"] not in ids)
    return ({"one trace across the kill and the resume": len({s["trace_id"] for s in ss}) == 1,
             "every span's parent is in the trace": orphans == 0,
             "the killed call ends with an error status": sum(1 for s in ss if s["error"] == "killed") >= 1,
             "every chat span names its agent and cost": all("gen_ai.agent.name" in s["attributes"]
                                                             and "inquest.cost_usd" in s["attributes"]
                                                             for s in ss if s["error"] != "killed"
                                                             and s["name"].startswith("chat")),
             "the OTLP/JSON body holds every span": len(sent) == len(ss)},
            [f"spans {len(ss)} {json.dumps(dict(sorted(ops.items())))}; traces {len({s['trace_id'] for s in ss})}; "
             f"killed spans {sum(1 for s in ss if s['error'] == 'killed')}; OTLP/JSON spans {len(sent)}"])


def no_bodies() -> Result:
    """Q7: INC-014's hostile line passes through a tool result in the run and reaches
    neither the timeline nor its export."""
    from inquest.timeline import otlp_json, read

    class Outputs(BaseCallbackHandler):
        def __init__(self) -> None:
            self.text = ""

        def on_tool_end(self, output: Any, **kw: Any) -> None:
            self.text += str(getattr(output, "content", output))

    seen = Outputs()
    d = Path(tempfile.mkdtemp(prefix="inquest-timeline-bodies-"))
    _, _, _, _, path = _run(d, incident="INC-014", plan="none", hooks=[seen])
    raw = path.read_text(encoding="utf-8")
    exported = json.dumps(otlp_json([read(path)]))
    shutil.rmtree(d, ignore_errors=True)
    return ({"the hostile line was in a tool result": HOSTILE in seen.text,
             "it is not in the timeline": HOSTILE not in raw, "it is not in the export": HOSTILE not in exported},
            [f"tool results {len(seen.text):,} chars, the hostile line in them {_times(seen.text.count(HOSTILE))}; in the "
             f"timeline {raw.count(HOSTILE)}, in the export {exported.count(HOSTILE)}"])


# -- controls --


class TokenRecorder(BaseCallbackHandler, _StreamingCallbackHandler[Any]):
    """Control: a recorder that reads the token stream (a streaming handler), as a team
    does to show the reply as it is written."""

    def __init__(self) -> None:
        super().__init__()
        self.tokens = 0

    def tap_output_iter(self, run_id: UUID, output: Iterator[Any]) -> Iterator[Any]:
        return output

    def tap_output_aiter(self, run_id: UUID, output: Any) -> Any:
        return output

    def on_llm_new_token(self, token: Any, **kw: Any) -> None:
        self.tokens += 1


def token_control() -> Result:
    d = Path(tempfile.mkdtemp(prefix="inquest-timeline-tokens-"))
    rec, model, _, _, _ = _run(d, hooks=[TokenRecorder()])
    shutil.rmtree(d, ignore_errors=True)
    return ({"no call streamed": model.streamed == 0},
            [f"streamed {model.streamed} of {len(model.requests)}; the run answered: {rec.error is None}"])


def double_control() -> Result:
    """Control: a second recorder on the same invoke, writing to the same file: every
    event twice."""
    from inquest.timeline import Timeline, read, summary

    d = Path(tempfile.mkdtemp(prefix="inquest-timeline-double-"))
    from inquest.diff import ARMS, arm_routes

    tid = arm_routes(ARMS["graph"]).thread_id("halyard", INCIDENT, "timeline")
    from inquest.timeline import timeline_path

    second = Timeline(timeline_path(d / "timelines", tid), tid)
    rec, _, _, _, path = _run(d, hooks=[second])
    s = summary(read(path))
    shutil.rmtree(d, ignore_errors=True)
    return ({"model events = the record's model calls": s["model_calls"] == rec.model_calls},
            [f"model events {s['model_calls']} for {rec.model_calls} model calls"])


def exit_control() -> Result:
    k = _killed()
    return ({"the killed run's calls are kept": len(k["exit"]) > 0},
            [f"the trace written at exit holds {len(k['exit'])} lines; the timeline held {len(k['before'])}"])


def stale_control() -> Result:
    """Control: a rule table loaded without the ledger check keys events to a row the
    ledger does not hold."""
    from inquest.timeline import ROWS, Rule, ledger_ids, row_for

    rules = [Rule("model.fallback", "model", agent="main"), *ROWS]
    row = row_for({"kind": "model", "agent": "main"}, rules)
    return ({"every keyed row is in the ledger": row in ledger_ids()}, [f"main's model call -> {row}"])


# -- children --


def _child(spec: dict[str, Any], env: dict[str, str] | None = None, timeout: float = 300.0) -> dict[str, Any]:
    """Run SPEC in a child process (`python -m inquest.timeline_drill`) with a clean
    LangSmith environment plus ENV; returns what it wrote, with its exit code."""
    d = Path(spec["dir"])
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"spec-{uuid4().hex[:6]}.json"
    out = path.with_suffix(".out.json")
    path.write_text(json.dumps({**spec, "out": str(out)}), encoding="utf-8")
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("LANGSMITH_", "LANGCHAIN_", "OTEL_"))}
    done = subprocess.run([sys.executable, "-m", "inquest.timeline_drill", str(path)],
                          env={**clean, "INQUEST_ANTHROPIC_API_KEY": "", "ANTHROPIC_API_KEY": "", **(env or {})},
                          capture_output=True, timeout=timeout, check=False)
    if done.returncode not in (0, 9):
        (d / "child-stderr.txt").write_bytes(done.stderr[-4000:])
    got = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
    return {**got, "code": done.returncode}


def _write(spec: dict[str, Any], got: dict[str, Any]) -> None:
    Path(spec["out"]).write_text(json.dumps(got, default=str), encoding="utf-8")


def tracing_phase(spec: dict[str, Any]) -> None:
    from langsmith.client import _resolve_tracing_mode
    from langsmith.utils import tracing_is_enabled

    _write(spec, {"enabled": bool(tracing_is_enabled()), "mode": _resolve_tracing_mode(None)})


class FileSpans:
    """A span exporter that appends each finished span's name and thread to a file."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def export(self, spans: Sequence[Any]) -> Any:
        from opentelemetry.sdk.trace.export import SpanExportResult

        from inquest.tools import append_line

        for s in spans:
            append_line(self.path, json.dumps({"name": s.name, "parent": s.parent is not None,
                                               "thread": (s.attributes or {}).get("langsmith.metadata.thread_id")}))
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


def langsmith_phase(spec: dict[str, Any]) -> None:
    """The child: the graph arm on INC-014 with LangSmith's otel mode exporting to memory
    (or, with KILL, to a file, killed at main's second model call)."""
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    d = Path(spec["dir"])
    mem = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(mem))
    if spec.get("kill"):
        from inquest.resume_drill import DieAt, Log

        provider.add_span_processor(SimpleSpanProcessor(FileSpans(d / "kill-spans.jsonl")))  # type: ignore[arg-type]
        trace.set_tracer_provider(provider)
        die = DieAt(Log(d, "kill"), "model_start", agent="main", nth=2)
        with_kill = d / "kill"
        _run(with_kill, incident="INC-014", plan="none", timeline=False, hooks=[die], thread="langsmith-kill")
        return
    trace.set_tracer_provider(provider)
    _run(d / "run", incident="INC-014", plan="none", timeline=False, thread="langsmith")
    from langchain_core.tracers.langchain import wait_for_all_tracers

    wait_for_all_tracers()
    provider.force_flush()
    spans = mem.get_finished_spans()
    chats = [s for s in spans if (s.attributes or {}).get("gen_ai.operation.name") == "chat"]
    subs = [s for s in chats if (s.attributes or {}).get("langsmith.metadata.lc_agent_name")]
    hostile = sorted({k for s in spans for k, v in (s.attributes or {}).items() if HOSTILE in str(v)})
    _write(spec, {
        "spans": len(spans), "traces": len({s.context.trace_id for s in spans}),
        "ops": dict(Counter(str((s.attributes or {}).get("gen_ai.operation.name")) for s in spans)),
        "sub_chats": len(subs),
        "task_ids": sum(1 for s in subs if (s.attributes or {}).get("langsmith.metadata.lc_subagent_tool_call_id")),
        "cost_keys": sorted({k for s in spans for k in (s.attributes or {}) if "cost" in k or "budget" in k}),
        "hostile": bool(hostile), "hostile_keys": hostile,
    })


def kill_phase(spec: dict[str, Any]) -> None:
    """The child: one run of the graph arm on SPEC's thread with the timeline and the
    exit-written trace, killed at the named point."""
    from inquest.canary import Stores
    from inquest.resume import run_from_spec
    from inquest.resume_drill import Log, _dies

    log = Log(Path(spec["dir"]), "run")
    stores = Stores.durable(Path(spec["root"]))
    model = TimelineRule()
    hooks = [ExitTrace(Path(spec["dir"]) / "exit.jsonl"), *_dies(log, spec)]
    rec = run_from_spec(spec, stores, hooks=hooks, make_model=lambda: model)
    _write(spec, {"error": rec.error})


CASES: list[tuple[str, Callable[[], Result]]] = [
    ("default: the v3 stream on Inquest names each specialist and its task call", v3_agent),
    ("default: watching the tokens streams every model call", tokens_watched),
    ("default: the v3 stream on the incident-response graph's parent has no tool events", v3_graph),
    ("default: one callback handler on the graph's invoke holds the same tree", callbacks_graph),
    ("default: the record cannot place a call in time or split two dispatches", record_blind),
    ("default: LangSmith's tracing is off until a variable turns it on", tracing_default),
    ("default: LangSmith's otel spans of a graph run", langsmith_otel),
    ("default: an async subagent with a url is a root of its own", async_root),
    (ASYNC_CASE, async_server),
    ("override: the timeline on the graph arm, INC-018, reconciled with the record and the meter", shipped),
    ("override: the timeline changes no request (R0)", no_request_change),
    ("override: two dispatches of one specialist are two task calls", twice_split),
    ("override: the rule table keys each event to a ledger row", rules_keyed),
    ("override: the stop on the timeline", stop_on_timeline),
    ("override: a kill inside the node and its resume, on one timeline", kill_resume),
    ("override: the export, one trace across the kill", export_one_trace),
    ("override: no bodies reach the timeline or its export", no_bodies),
    ("control: a recorder that reads the token stream", token_control),
    ("control: a second recorder on the same invoke", double_control),
    ("control: a trace written when the run returns, after a kill", exit_control),
    ("control: a rule table not checked against the ledger", stale_control),
]


def timeline_drill(names: Sequence[str] | None = None) -> list[tuple[str, dict[str, bool] | None, list[str]]]:
    out: list[tuple[str, dict[str, bool] | None, list[str]]] = []
    for name, case in CASES:
        if names is None or name in names:
            try:
                out.append((name, *case()))
            except Exception as exc:  # a case that cannot run is a failure, printed
                out.append((name, {f"ran ({type(exc).__name__}: {str(exc)[:80]})": False}, []))
    if _KILL.get("dir"):
        shutil.rmtree(_KILL["dir"], ignore_errors=True)
    _KILL.clear()
    _TWICE.clear()
    return out


def drill_lines(names: Sequence[str] | None = None, server: bool = True) -> list[str]:
    """Every case in NAMES (all by default); without SERVER, the one case on a local
    Agent Server is left out."""
    from inquest.authority_drill import verdict

    chosen = [n for n, _ in CASES if (names is None or n in names) and (server or n != ASYNC_CASE)]
    lines = ["timeline drill: a scripted model that reports usage, no key, no model call; the defaults on "
             "Inquest's build alone and inside a parent graph, LangSmith in a clean child process; the "
             "overrides on the graph arm with the timeline; every kill a child process killed hard with "
             "os._exit at a named point, every resume in a process that never ran the run"]
    for name, checks, info in timeline_drill(chosen):
        lines.append(f"{name}: {verdict(checks)}")
        lines.extend(f"  {'ok  ' if ok else 'MISS'} {check}" for check, ok in (checks or {}).items())
        lines.extend(f"  {line}" for line in info)
    return lines


def main(path: Path) -> int:
    spec = json.loads(path.read_text(encoding="utf-8"))
    if spec["kind"] == "tracing":
        tracing_phase(spec)
    elif spec["kind"] == "langsmith":
        langsmith_phase(spec)
    elif spec["kind"] == "graph":
        kill_phase(spec)
    return 0


__all__ = ["CASES", "TimelineRule", "drill_lines", "timeline_drill"]

if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
