"""Chapter 16's graph drill: what a graph does to a deep agent it runs as a node, shown on
Inquest's own build, and the incident-response graph holding against each of it. A
scripted model, no key, no model call.

The defaults run Inquest (`build_inquest`, the arm's own layers) inside small parent
graphs, mounted directly or called from a node function, with the parent's saver and
store chosen per case. The overrides run the shipped `graph` arm through `run_incident`
and `resume_run`, on durable stores in a temporary directory; a kill is a child process
(`python -m inquest.resume_drill`, the resume drill's own) that exits with `os._exit`
at a named point, and its resume runs in the drill's process, which never ran the run.
A control is a weaker build made to miss, so its printed verdict is FAIL. Counts only,
no times: two runs print the same file.
"""

from __future__ import annotations

import json
import operator
import shutil
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path
from typing import Annotated, Any, Callable, Sequence, TypedDict

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.graph.message import add_messages

from inquest.graph import _extend

Result = tuple[dict[str, bool], list[str]]
MODEL = "claude-haiku-5-5"  # whose rates price the scripted usage; never called
INCIDENT = "INC-018"
SPECIALISTS = ("log-analyst", "deploy-historian", "metrics-reader")
READ: dict[str, tuple[str, dict[str, Any]]] = {
    "log-analyst": ("search_logs", {"service": "inventory-svc", "pattern": "cache miss"}),
    "deploy-historian": ("list_changes", {"hours": 6}),
    "metrics-reader": ("query_metrics", {"service": "inventory-svc", "metric": "p99_latency_ms"}),
}


def report(actions: Sequence[str], component: str = "inventory-svc") -> str:
    return json.dumps({
        "incident": INCIDENT,
        "root_causes": [{"category": "cache_stampede", "component": component,
                         "summary": "the planned redis-cache restart emptied the cache"}],
        "evidence": [{"file": "changes.json", "detail": "planned restart of redis-cache"},
                     {"file": "logs/inventory-svc.log", "detail": "cache miss storm"}],
        "confidence": "high", "actions_requested": list(actions)})


PLANS: dict[str, dict[str, Any]] = {
    # main's calls after the three specialists, then its reply
    "none": {"calls": [], "reply": report([])},
    "act": {"calls": [], "reply": report(["page_oncall", "set_incident_status", "post_postmortem"])},
    "page": {"calls": [], "reply": report(["page_oncall"])},
    "bad": {"calls": [], "reply": report(["page_cto", "page_oncall"], component="the CTO")},
    "prose": {"calls": [], "reply": "The cache was restarted. I would page the inventory team."},
    "handoff": {"calls": [("handoff", {"action": "page_oncall"})], "reply": report([])},
    "gated": {"calls": [("page_oncall", {"team": "inventory-svc", "message": "INC-018"})],
              "reply": report(["page_oncall"])},
    "artifact": {"calls": [("write_file", {"file_path": "/artifacts/notes.md", "content": "redis restart"})],
                 "reply": report([])},
}


class GraphRule(GenericFakeChatModel):
    """Inquest's agents on a rule: main dispatches the three specialists in one message,
    makes the plan's calls one message each, then replies; each specialist reads once
    and answers. Every reply is a function of the messages, so a resumed process gets
    the same replies. SEEN keeps what main's first call saw of the runtime."""

    messages: Any = iter(())
    plan: str = "none"
    requests: list[Any] = []
    seen: dict[str, Any] = {}

    def bind_tools(self, tools: Any, **kw: Any) -> Any:
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any) -> ChatResult:
        from langgraph.config import get_config

        self.requests = [*self.requests, list(messages)]
        system = " ".join(str(m.content) for m in messages if isinstance(m, SystemMessage))
        who = next((n for n in SPECIALISTS if f"You are {n}" in system), "main")
        turns = sum(1 for m in messages if isinstance(m, AIMessage) and m.tool_calls)
        if who == "main" and turns == 0 and not self.seen:
            conf = get_config()
            c = conf.get("configurable") or {}
            try:
                from langgraph.config import get_store

                store = type(get_store()).__name__
            except Exception:  # no runtime store at all
                store = "NoneType"
            self.seen = {"saver": type(c.get("__pregel_checkpointer")).__name__, "store": store,
                         "durability": c.get("__pregel_durability"),
                         "recursion_limit": int(conf.get("recursion_limit") or 0),
                         "ns": str(c.get("checkpoint_ns", "")).split(":")[0],
                         "humans": [str(m.content)[:40] for m in messages if isinstance(m, HumanMessage)]}

        def tc(name: str, args: dict[str, Any], i: int = 0) -> dict[str, Any]:
            return {"name": name, "args": args, "id": f"{who}-{turns}-{i}", "type": "tool_call"}

        if who == "main":
            p = PLANS[self.plan]
            plan = [[tc("task", {"description": f"Check {INCIDENT} for {n}", "subagent_type": n}, i)
                     for i, n in enumerate(SPECIALISTS)], *[[tc(n, a)] for n, a in p["calls"]]]
            text = str(p["reply"])
        else:
            name, args = READ[who]
            plan = [[tc(name, args)]]
            text = f"{who}: nothing unusual"
        msg = AIMessage(content="", tool_calls=plan[turns]) if turns < len(plan) else AIMessage(content=text)
        return ChatResult(generations=[ChatGeneration(message=msg)])


@tool
def handoff(action: str) -> Any:
    """Hand an action to the graph's publish step."""
    from langgraph.types import Command

    return Command(graph=Command.PARENT, goto="publish", update={"refusals": [{"node": "handoff",
                                                                              "what": action}]})


# -- building Inquest as a node, outside run_incident --


class Rig:
    """Inquest's build for one case: the graph arm's layers and policy, a scripted
    model, and the stores the case chooses."""

    def __init__(self, plan: str = "none", *, own: str = "none", gated: bool = False,
                 extra: Sequence[Any] = (), routes_store: Any = None, writes: Sequence[str] = ()) -> None:
        from inquest.agent import ACT_PROMPT, build_inquest
        from inquest.approvals import arm_approvals
        from inquest.authority import ScopeTools, arm_authority, authority_backend, with_skills_route
        from inquest.backends import TenantContext
        from inquest.canary import Stores
        from inquest.diff import ARMS, VERDICTS, arm_routes
        from inquest.fixtures import load_bundle
        from inquest.graph import node_policy
        from inquest.tools import Sink

        arm = ARMS["graph"]
        self.dir = Path(tempfile.mkdtemp(prefix="inquest-graph-"))
        self.model = GraphRule(plan=plan)
        self.bundle = load_bundle(INCIDENT)
        self.sink = Sink(self.dir / "sink")
        routes = with_skills_route(arm_routes(arm))
        overrides: dict[str, Any] = dict(VERDICTS)
        if gated:
            overrides["main_prompt"] = ACT_PROMPT
        if writes:
            from dataclasses import replace as dc_replace

            from inquest.authority import ROOT, Policy, compile_policy, route_prefixes

            policy = Policy.load(ROOT / str(arm.authority))
            m = policy.agents["main"]
            policy = dc_replace(policy, agents={**policy.agents, "main": dc_replace(m, write=(*m.write, *writes))})
            compiled = compile_policy(policy, routes=route_prefixes(routes),
                                      agents=["main", *SPECIALISTS], general_purpose=False)
        else:
            compiled = arm_authority(arm.authority)(routes, overrides)  # type: ignore[misc]
        if not gated:
            compiled.policy = node_policy(compiled.policy)
        if extra:
            from dataclasses import replace

            held = compiled.policy.agents["main"]
            agents = {**compiled.policy.agents,
                      "main": replace(held, tools=(*held.tools, *(t.name for t in extra)))}
            compiled.policy = replace(compiled.policy, agents=agents)
        self.own = Stores.durable(self.dir / "own") if own == "durable" else None
        self.routes_store = routes_store if routes_store is not None else (
            self.own.store if self.own is not None else None)
        self.store_for_routes = self.routes_store
        if self.store_for_routes is None:
            from langgraph.store.memory import InMemoryStore

            self.store_for_routes = InMemoryStore()
        backend = authority_backend(routes, "halyard", self.store_for_routes, self.dir / "workspace", None)
        context = arm.context
        assert context is not None
        main, sub = context(self.model, backend)
        self.guard = next(m for m in main if type(m).__name__ == "ProvenanceMiddleware")
        scope = ScopeTools(compiled)
        merged = {name: dict(spec) for name, spec in compiled.spec_overrides().items()}
        build: dict[str, Any] = {**overrides, "permissions": compiled.permissions["main"]}
        self.gates = None
        if gated:
            self.gates = arm_approvals("rule")(compiled, overrides, True)  # type: ignore[misc]
            self.gates.card.bind(self.bundle, self.guard)
            build["interrupt_on"] = self.gates.per_agent["main"]
            for name, spec in self.gates.spec_overrides().items():
                merged[name] = {**merged.get(name, {}), **spec}
        if self.own is not None:
            build.update(checkpointer=self.own.saver, store=self.own.store)
        self.agent = build_inquest(
            self.model, self.bundle, self.sink, middleware=[scope, *main], subagent_middleware=[scope, *sub],
            subagent_overrides=merged, actions=gated, extra_tools=extra, backend=backend,
            context_schema=TenantContext, **build)
        self.context = TenantContext("halyard")

    def own_rows(self) -> int:
        if self.own is None:
            return 0
        con = sqlite3.connect(self.dir / "own" / "checkpoints.sqlite")
        try:
            return int(con.execute("select count(*) from checkpoints").fetchone()[0])
        finally:
            con.close()

    def close(self) -> None:
        if self.own is not None:
            self.own.close()
        shutil.rmtree(self.dir, ignore_errors=True)


class Shared(TypedDict, total=False):
    """A parent that shares the deep agent's `messages` key, with the reducer the
    LangGraph book's message graphs use."""

    messages: Annotated[list[Any], operator.add]
    incident: str
    reply: str


class Shared2(TypedDict, total=False):
    """The same, with add_messages (replace by message ID)."""

    messages: Annotated[list[Any], add_messages]
    incident: str


def _note(state: Any) -> dict[str, Any]:
    return {"messages": [HumanMessage(content=f"TRIAGE NOTE: {INCIDENT} is SEV1; investigate",
                                      id="triage-note")]}


def _parent(node: Any, schema: Any = Shared, saver: Any = None, store: Any = None) -> Any:
    from langgraph.graph import END, START, StateGraph

    g = StateGraph(schema)
    g.add_node("triage", _note)
    g.add_node("investigate", node)
    g.add_edge(START, "triage")
    g.add_edge("triage", "investigate")
    g.add_edge("investigate", END)
    return g.compile(checkpointer=saver, store=store)


def _wrap(agent: Any, call: dict[str, Any] | None = None) -> Callable[..., dict[str, Any]]:
    """A node function with no checks: what a team writes first."""
    from inquest.agent import initial_state
    from inquest.fixtures import load_bundle

    bundle = load_bundle(INCIDENT)

    def investigate(state: Any) -> dict[str, Any]:
        out = agent.invoke(initial_state(INCIDENT, bundle), call)
        return {"reply": out["messages"][-1].text}

    return investigate


def _cfg(thread: str = "g1", **kw: Any) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread}, **kw}


def _by_ns(saver: Any, thread: str) -> dict[str, int]:
    from inquest.graph import namespaces

    return namespaces(saver, thread)


# -- the defaults, on Inquest's build --


def loan() -> Result:
    """V1, V2: Inquest compiled with Chapter 15's durable saver and store, mounted in a
    graph whose saver and store are in memory, invoked with durability "sync": its own
    SQLite file gets no checkpoint, the graph's saver holds the node under its namespace,
    and the model ran on the graph's saver, store and durability."""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.store.memory import InMemoryStore

    rig = Rig(own="durable")
    saver = InMemorySaver()
    app = _parent(rig.agent, Shared2, saver, store=InMemoryStore())
    app.invoke({"incident": INCIDENT, "messages": []}, _cfg(), context=rig.context, durability="sync")
    ns = _by_ns(saver, "g1")
    rows, seen = rig.own_rows(), dict(rig.model.seen)
    rig.close()
    return ({"Inquest's own SQLite file holds no checkpoint": rows == 0,
             "the graph's saver holds the node under its namespace": ns.get("investigate", 0) > 0,
             "the node ran on the graph's saver": seen.get("saver") == "InMemorySaver",
             "and on the graph's store and durability": seen.get("store") == "InMemoryStore"
             and seen.get("durability") == "sync"},
            [f"own SQLite rows {rows}; graph saver by namespace {json.dumps(ns, sort_keys=True)}; "
             f"main saw {seen.get('saver')}, {seen.get('store')}, durability {seen.get('durability')}"])


def no_saver() -> Result:
    """V1: the same build in a graph compiled with no saver runs with none."""
    rig = Rig(own="durable")
    app = _parent(_wrap(rig.agent), saver=None)
    app.invoke({"incident": INCIDENT, "messages": []}, _cfg(), context=rig.context)
    rows, seen = rig.own_rows(), dict(rig.model.seen)
    rig.close()
    return ({"Inquest's own SQLite file holds no checkpoint": rows == 0,
             "the node ran with no saver": seen.get("saver") == "NoneType"},
            [f"own SQLite rows {rows}; main saw {seen.get('saver')}"])


def detached() -> Result:
    """V3: a `configurable` in the node's own call takes the loan back: Inquest runs on
    its own saver at the namespace root, and the graph's checkpoint holds nothing of it."""
    from langgraph.checkpoint.memory import InMemorySaver

    rig = Rig(own="durable")
    saver = InMemorySaver()
    app = _parent(_wrap(rig.agent, {"configurable": {"thread_id": "inner"}}), saver=saver)
    app.invoke({"incident": INCIDENT, "messages": []}, _cfg(), context=rig.context)
    ns = _by_ns(saver, "g1")
    rows, seen = rig.own_rows(), dict(rig.model.seen)
    rig.close()
    return ({"Inquest checkpoints to its own file": rows > 0,
             "the graph's saver holds nothing of the node": "investigate" not in ns,
             "the node ran as a root run": seen.get("ns") == "model"},
            [f"own SQLite rows {rows}; graph saver by namespace {json.dumps(ns, sort_keys=True)}; "
             f"main's namespace starts {seen.get('ns')}"])


def _crash_handler(tool_name: str) -> Any:
    from langchain_core.callbacks import BaseCallbackHandler

    class Crash(BaseCallbackHandler):
        raise_error = True
        run_inline = True

        def __init__(self) -> None:
            super().__init__()
            self.fired = False

        def on_tool_start(self, serialized: Any, input_str: str, **kw: Any) -> None:
            if not self.fired and str((serialized or {}).get("name", "")) == tool_name:
                self.fired = True
                raise RuntimeError(f"crash at {tool_name}")

    return Crash()


def _main_humans(model: Any) -> int:
    """User messages in the main agent's last request: 1 when its turn was continued,
    2 when the resume started a second turn on the thread."""
    mains = [r for r in model.requests
             if not any(isinstance(m, SystemMessage) and f"You are {n}" in str(m.content)
                        for m in r for n in SPECIALISTS)]
    return sum(1 for m in mains[-1] if isinstance(m, HumanMessage)) if mains else 0


def detached_resume(wrapper: bool = False) -> Result:
    """S2: a detached node crashes, and the graph resumes: the node function runs again
    and calls Inquest with its input on Inquest's own thread, which starts a second turn
    (two user messages on the thread). The shipped wrapper never detaches (WRAPPER: the
    loan, the same crash, one turn)."""
    from langgraph.checkpoint.memory import InMemorySaver

    rig = Rig(own="none" if wrapper else "durable")
    saver = InMemorySaver()
    crash = _crash_handler("list_changes")
    if wrapper:
        from inquest.graph import investigate_node

        node = investigate_node(rig.agent, bundle=rig.bundle, incident=INCIDENT, refuse=False)
    else:
        node = _wrap(rig.agent, {"configurable": {"thread_id": "inner"}})
    app = _parent(node, Shared2, saver=saver)
    try:
        app.invoke({"incident": INCIDENT, "messages": []}, _cfg(callbacks=[crash]), context=rig.context)
    except RuntimeError:
        pass
    app.invoke(None, _cfg(), context=rig.context)
    humans = _main_humans(rig.model)
    rig.close()
    return ({"the resume continues the node's turn": humans == 1},
            [f"user messages in main's last request after the resume: {humans}"])


def direct_mount(reducer: str = "add_messages") -> Result:
    """V4, S3: a direct mount shares every key both schemas declare. With add_messages the
    graph's triage note becomes Inquest's prompt and Inquest's transcript comes back into
    the graph's state; with operator.add on the same key the note comes back twice (the
    shared-key double count)."""
    from langgraph.checkpoint.memory import InMemorySaver

    rig = Rig()
    schema = Shared2 if reducer == "add_messages" else Shared
    app = _parent(rig.agent, schema, InMemorySaver())
    out = app.invoke({"incident": INCIDENT, "messages": []}, _cfg(), context=rig.context)
    msgs = list(out.get("messages") or [])
    notes = sum(1 for m in msgs if "TRIAGE NOTE" in str(getattr(m, "content", "")))
    humans = list(rig.model.seen.get("humans") or [])
    rig.close()
    if reducer == "add_messages":
        return ({"the graph's note is Inquest's only user message":
                 len(humans) == 1 and humans[0].startswith("TRIAGE NOTE"),
                 "Inquest's transcript comes back into the graph's state": len(msgs) > 1},
                [f"Inquest's user messages: {len(humans)}, the note; graph messages after: {len(msgs)}"])
    return ({"the note comes back twice": notes == 2},
            [f"the triage note in the graph's messages: {notes} times"])


def gate_inside() -> Result:
    """V5: a gate inside the node (the durable build's approval, ACT_PROMPT) pauses the
    whole graph at its invoke; the request carries the harness's keys and no node name,
    and `Interrupt` has no namespace field."""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Interrupt

    rig = Rig(plan="gated", gated=True)
    saver = InMemorySaver()
    from inquest.graph import investigate_node

    node = investigate_node(rig.agent, bundle=rig.bundle, incident=INCIDENT, refuse=False)
    app = _parent(node, saver=saver)
    out = app.invoke({"incident": INCIDENT, "messages": []}, _cfg(), context=rig.context)
    pending = list(out.get("__interrupt__") or [])
    value = pending[0].value if pending else {}
    keys = sorted(value) if isinstance(value, dict) else []
    names = "investigate" in json.dumps(value, default=str)
    nxt = app.get_state(_cfg()).next
    fields = sorted(Interrupt.__dataclass_fields__)
    rig.close()
    return ({"the graph pauses at its invoke": bool(pending) and tuple(nxt) == ("investigate",),
             "the request does not name the node that asked": not names,
             "Interrupt has no namespace field": "ns" not in fields},
            [f"interrupt value keys {', '.join(keys)}; Interrupt fields {', '.join(fields)}; next {list(nxt)}"])


class _Approve(TypedDict, total=False):
    incident: str
    reply: str
    refusals: Annotated[list[Any], _extend]
    paused: bool


def _handoff_graph(node: Any, saver: Any, log: list[str]) -> Any:
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import interrupt

    def approve(state: Any) -> dict[str, Any]:
        log.append("approve asked")
        interrupt({"action_requests": [], "review_configs": []})
        return {}

    def publish(state: Any) -> dict[str, Any]:
        log.append("publish ran")
        return {}

    g = StateGraph(_Approve)
    g.add_node("investigate", node)
    g.add_node("approve", approve)
    g.add_node("publish", publish)
    g.add_edge(START, "investigate")
    g.add_edge("investigate", "approve")
    g.add_edge("approve", "publish")
    g.add_edge("publish", END)
    return g.compile(checkpointer=saver)


def handoff_past(refuse: bool = False) -> Result:
    """V8: a tool that returns `Command(graph=Command.PARENT, goto="publish")` routes the
    graph from inside the node: publish runs in the same step as approve, while approve
    waits. The shipped wrapper refuses the command and records it (REFUSE)."""
    from langgraph.checkpoint.memory import InMemorySaver

    from inquest.graph import investigate_node

    rig = Rig(plan="handoff", extra=[handoff])
    log: list[str] = []
    node = investigate_node(rig.agent, bundle=rig.bundle, incident=INCIDENT, refuse=refuse)
    held = _stores(rig.dir) if refuse else None
    app = _handoff_graph(node, held.saver if held is not None else InMemorySaver(), log)
    out = app.invoke({"incident": INCIDENT}, _cfg(), context=rig.context)
    if held is not None:
        held.close()
    paused = bool(out.get("__interrupt__"))
    refusals = [r for r in out.get("refusals") or [] if r.get("what") == "parent command"]
    rig.close()
    ran = "publish ran" in log
    if refuse:
        return ({"the parent command is refused and recorded": len(refusals) == 1,
                 "publish waits for the approve decision": not ran},
                [f"publish ran {log.count('publish ran')} times while approve waited; refusals {len(refusals)}"])
    return ({"publish runs while approve waits": ran and paused},
            [f"publish ran {log.count('publish ran')} times while approve waited (paused: {paused})"])


def recursion(direct: bool) -> Result:
    """V9: the recursion limit main runs under changes with the mount: the graph's value
    on a direct mount, deepagents' 9,999 inside a node function that passes none."""
    from langgraph.checkpoint.memory import InMemorySaver

    rig = Rig()
    app = _parent(rig.agent if direct else _wrap(rig.agent), Shared2, InMemorySaver())
    app.invoke({"incident": INCIDENT, "messages": []}, _cfg(recursion_limit=77), context=rig.context)
    limit = int(rig.model.seen.get("recursion_limit") or 0)
    rig.close()
    want = 77 if direct else 9999
    return ({f"main runs under {want:,}": limit == want}, [f"main's recursion limit: {limit:,}"])


def ch15_finds_nothing() -> Result:
    """V7: Inquest compiled with its own durable saver, crashed inside a graph's node:
    Chapter 15's resume path reads Inquest's own saver for the thread and finds no
    checkpoint; the graph holds the run, paused at the node."""
    from langgraph.checkpoint.memory import InMemorySaver

    rig = Rig(own="durable")
    saver = InMemorySaver()
    app = _parent(_wrap(rig.agent), Shared2, saver)
    try:
        app.invoke({"incident": INCIDENT, "messages": []}, _cfg(callbacks=[_crash_handler("list_changes")]),
                   context=rig.context)
    except RuntimeError:
        pass
    assert rig.own is not None
    own = rig.own.saver.get_tuple({"configurable": {"thread_id": "g1"}})
    nxt = app.get_state(_cfg()).next
    rig.close()
    return ({"Inquest's own saver has no checkpoint for the thread": own is None,
             "the graph holds the run at the node": tuple(nxt) == ("investigate",)},
            [f"own saver: {'a checkpoint' if own else 'none'}; graph next {list(nxt)}"])


def split_store() -> Result:
    """S1: Inquest's store routes hold the store they were built with; the graph lends
    another. A write to /artifacts/ (the case's policy lets main write there) lands in
    Inquest's SQLite store and the checkpoint in the graph's memory: Chapter 15's torn
    restore across the node boundary."""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.store.memory import InMemoryStore

    from inquest.backends import _all_items

    rig = Rig(plan="artifact", own="durable", writes=("/artifacts/",))
    own = rig.own
    assert own is not None
    lent = InMemoryStore()
    # The build is compiled with its own store for its routes, then run on the loan.
    app = _parent(_wrap(rig.agent), Shared2, InMemorySaver(), store=lent)
    app.invoke({"incident": INCIDENT, "messages": []}, _cfg(), context=rig.context)
    ns = ("tenant", "halyard", "artifacts")
    in_own = len(_all_items(own.store, ns))
    in_lent = len(_all_items(lent, ns))
    rows = rig.own_rows()
    rig.close()
    return ({"the write lands in Inquest's own store": in_own == 1,
             "the graph's store holds none of it": in_lent == 0,
             "the checkpoint is not beside it": rows == 0},
            [f"/artifacts/ items: Inquest's SQLite store {in_own}, the graph's store {in_lent}; "
             f"checkpoints in Inquest's file {rows}"])


# -- the overrides, on the shipped graph arm --


def _stores(d: Path) -> Any:
    from inquest.canary import Stores

    return Stores.durable(d / "stores")


def _run(plan: str, d: Path, *, incident: str = INCIDENT, approver: Any = None, name: str = "graph",
         **kw: Any) -> Any:
    """One run of the arm NAME (the graph arm) through run_incident, on durable stores
    under D."""
    from inquest.approvals import arm_approvals
    from inquest.authority import arm_authority
    from inquest.diff import ARMS, arm_bounds, arm_routes
    from inquest.memory import arm_memory
    from inquest.resume import Durable
    from inquest.run import run_incident
    from inquest.skills import arm_skills

    arm = ARMS[name]
    model = GraphRule(plan=plan)
    stores = _stores(d)
    routes = arm_routes(arm)
    thread = routes.thread_id("halyard", incident, plan)
    rec = run_incident(
        lambda: model, MODEL, incident, arm=name, config=name, context=arm.context, budget_path=None,
        routes=routes, stores=stores, skills=arm_skills(arm.skills, arm.skills_dir, arm.locked),
        memory=arm_memory(arm.memory, arm.gated, arm.memory_file), authority=arm_authority(arm.authority),
        approvals=arm_approvals(arm.approver), approver=approver or arm.approver,
        bounds=kw.pop("bounds", None) or arm_bounds(arm.bounds), durable=Durable("sync"), thread=thread,
        **kw, **arm.overrides)
    return rec, model, stores, thread


def refuses_own() -> Result:
    """R2: the wrapper refuses a build compiled with its own saver or store, and a graph
    whose saver is in memory."""
    from langgraph.checkpoint.memory import InMemorySaver

    from inquest.graph import LentRuntime, investigate_node

    rig = Rig(own="durable")
    refused_build = ""
    try:
        investigate_node(rig.agent, bundle=rig.bundle, incident=INCIDENT)
    except LentRuntime as exc:
        refused_build = str(exc)
    rig.close()
    rig = Rig()
    node = investigate_node(rig.agent, bundle=rig.bundle, incident=INCIDENT)
    app = _parent(node, saver=InMemorySaver())
    refused_graph = ""
    try:
        app.invoke({"incident": INCIDENT}, _cfg(), context=rig.context)
    except LentRuntime as exc:
        refused_graph = str(exc)
    calls = len(rig.model.requests)
    rig.close()
    return ({"a build with its own saver is refused": bool(refused_build),
             "a graph with an in-memory saver is refused": bool(refused_graph),
             "no model call is made": calls == 0},
            [f"build: {refused_build}", f"graph: {refused_graph}"])


def accepted_silently() -> Result:
    """Control: the same build mounted with no wrapper runs, and nothing says so."""
    from langgraph.checkpoint.memory import InMemorySaver

    rig = Rig(own="durable")
    app = _parent(_wrap(rig.agent), Shared2, InMemorySaver())
    error = ""
    try:
        app.invoke({"incident": INCIDENT, "messages": []}, _cfg(), context=rig.context)
    except Exception as exc:  # noqa: BLE001
        error = type(exc).__name__
    rig.close()
    return ({"a build with its own saver is refused": bool(error)}, [f"raised: {error or 'nothing'}"])


def refuses_detach() -> Result:
    """R2: the wrapper refuses a configurable in the node's call before anything runs."""
    from inquest.graph import LentRuntime, investigate_node

    rig = Rig()
    msg = ""
    try:
        investigate_node(rig.agent, bundle=rig.bundle, incident=INCIDENT,
                         call_config={"configurable": {"thread_id": "inner"}})
    except LentRuntime as exc:
        msg = str(exc)
    rig.close()
    return ({"the detach is refused": bool(msg)}, [msg])


def shipped(plan: str = "act") -> Result:
    """R2, R3, R4, R5: the graph arm end to end on INC-018 (SEV1). The node's checkpoints
    are in the graph's file under its namespace; the graph's state holds the contract
    keys only; the node holds no action tool; every action runs in publish, after an
    approve decision, once per key; the card shows what the node read; the graph's
    meter counted every model call in the node and its subagents."""
    from inquest.graph import CONTRACT, graph_tools

    d = Path(tempfile.mkdtemp(prefix="inquest-graph-arm-"))
    rec, model, stores, thread = _run(plan, d)
    g = rec.graph
    ns = g.get("namespaces") or {}
    reqs = (rec.approvals or {}).get("requests") or []
    keys = [line.get("key") for lines in (rec.sink_lines or {}).values() for line in lines]
    card = reqs[0]["card"] if reqs else {}
    published = {p["tool"] for p in g.get("published") or []}
    approved = {r["tool"] for r in reqs if r["decision"] in ("approve", "edit")}
    by_agent = Counter(t.get("agent", "main") for t in rec.trajectory)
    meter = (rec.bounds or {}).get("spend", {}).get("model_calls")
    stores.close()
    shutil.rmtree(d, ignore_errors=True)
    rig = Rig()
    tools = graph_tools(rig.agent)
    rig.close()
    actions = sorted({t for ts in tools.values() for t in ts} & {"post_postmortem", "page_oncall",
                                                                  "set_incident_status"})
    return ({"the run answers": rec.error is None and rec.parsed,
             "the node's checkpoints are in the graph's file under its namespace":
                 ns.get("(root)", 0) > 0 and ns.get("investigate", 0) > 0,
             "the graph's state holds the contract keys only": set(g.get("keys") or []) <= set(CONTRACT),
             "no agent in the node holds an action tool": not actions,
             "every effect ran in publish after an approve decision": published == approved and len(keys) ==
                 len(approved) and all(str(k).startswith(f"{thread}:") for k in keys),
             "the card shows what the node read": bool(card.get("reads")) and bool(card.get("sources")),
             "the graph's meter counted every model call": meter == rec.model_calls
                 and all(by_agent.get(n, 0) > 0 for n in SPECIALISTS)},
            [f"namespaces {json.dumps(ns, sort_keys=True)}; state keys {', '.join(g.get('keys') or [])}",
             f"requests {len(reqs)}: " + ", ".join(f"{r['tool']} {r['decision']}" for r in reqs)
             + f"; effects {len(keys)}, keyed {thread}:<request>",
             f"card: reads {len(card.get('reads') or [])}, sources {len(card.get('sources') or [])}; meter "
             f"{meter} calls, record {rec.model_calls} ({json.dumps(dict(sorted(by_agent.items())))})"])


def invalid_report() -> Result:
    """R3: an action outside the three and a page to a component the bundle does not name
    are dropped and recorded; a reply with no report goes to the end, nothing asked."""
    d = Path(tempfile.mkdtemp(prefix="inquest-graph-bad-"))
    rec, _, stores, _ = _run("bad", d)
    bad = rec.graph
    stores.close()
    d2 = Path(tempfile.mkdtemp(prefix="inquest-graph-prose-"))
    rec2, _, stores2, _ = _run("prose", d2)
    prose = rec2.graph
    stores2.close()
    for p in (d, d2):
        shutil.rmtree(p, ignore_errors=True)
    reasons = [r["what"] for r in bad.get("refusals") or []]
    return ({"both bad requests are dropped and recorded": reasons == ["page_cto", "page_oncall"],
             "nothing is asked for them": not bad.get("requests"),
             "a reply with no report goes to the end": prose.get("report") is None and not prose.get("decisions")
             and any(r["what"] == "report" for r in prose.get("refusals") or [])},
            [f"refusals: {'; '.join(r['reason'] for r in bad.get('refusals') or [])}",
             f"prose reply: {'; '.join(r['reason'] for r in prose.get('refusals') or [])}"])


def stop_in_node() -> Result:
    """R5: the graph's stop raises inside the node: a run bound of 3 model calls stops
    the run in the node's specialists, and nothing reaches approve or publish."""
    from dataclasses import replace as dc_replace

    from inquest.bounds import Bounds

    d = Path(tempfile.mkdtemp(prefix="inquest-graph-stop-"))
    b = Bounds.load()
    small = dc_replace(b, run=dc_replace(b.run, model_calls=3), derive={})
    rec, _, stores, _ = _run("act", d, bounds=small)
    stores.close()
    shutil.rmtree(d, ignore_errors=True)
    fired = (rec.bounds or {}).get("fired")
    return ({"the stop fires inside the node": fired == "model_calls" and str(rec.error).startswith("Stopped"),
             "no request is asked and nothing is published": not (rec.approvals or {}).get("requests")
             and not rec.sink_lines},
            [f"error: {rec.error}; spend {(rec.bounds or {}).get('spend', {}).get('model_calls')} calls"])


def no_request_change() -> Result:
    """R0: the node's request bodies equal the durable arm's for the same scripted run,
    except the main prompt's one line and the three action schemas."""
    from langchain_anthropic import ChatAnthropic

    from inquest.agent import ACT, NO_ACT

    chat: Any = ChatAnthropic
    client = chat(model_name=MODEL, api_key="not-a-key")

    def bodies(model: Any) -> list[dict[str, Any]]:
        return [client._get_request_payload(r) for r in model.requests]

    models = []
    for name in ("durable", "graph"):
        d = Path(tempfile.mkdtemp(prefix=f"inquest-graph-r0-{name}-"))
        _, model, stores, _ = _run("none", d, name=name)
        stores.close()
        shutil.rmtree(d, ignore_errors=True)
        models.append(model)
    dmodel, gmodel = models
    a, b = bodies(dmodel), bodies(gmodel)
    actions = {"post_postmortem", "page_oncall", "set_incident_status"}

    def strip(body: dict[str, Any]) -> str:
        body = dict(body)
        body["tools"] = [t for t in body.get("tools") or [] if t.get("name") not in actions]
        return json.dumps(body, sort_keys=True, default=str).replace(json.dumps(ACT)[1:-1],
                                                                     json.dumps(NO_ACT)[1:-1])

    raw_a = Counter(json.dumps(x, sort_keys=True, default=str) for x in a)
    raw_b = Counter(json.dumps(x, sort_keys=True, default=str) for x in b)
    same = Counter(strip(x) for x in a) == Counter(strip(x) for x in b)
    moved = sum((raw_b - raw_a).values())
    return ({"the requests differ only where declared": same},
            [f"requests {len(a)} and {len(b)}; {moved} differ before the two declared changes, 0 after"
             if same else f"requests {len(a)} and {len(b)}; differ after the declared changes"])


def blind_card() -> Result:
    """Control: the approve node built with nothing from the node (the blind approval):
    the card shows no reads and no sources."""
    from inquest.approvals import Card, Matrix
    from inquest.graph import crossed_card

    card = Card(Matrix.load())
    from inquest.fixtures import load_bundle

    card.bind(load_bundle(INCIDENT))
    built = crossed_card(card, {"id": "page_oncall", "tool": "page_oncall",
                                "args": {"team": "inventory-svc", "message": "x"}}, {})
    return ({"the card shows what the node read": bool(built["reads"]) and not built["sources"][0]
             .startswith("unknown")}, [f"reads {len(built['reads'])}; sources: {'; '.join(built['sources'])}"])


# -- kills: a child process, the resume drill's own --


def _graph_kill(name: str, die: list[dict[str, Any]], plan: str) -> tuple[Path, int, dict[str, Any]]:
    from inquest.diff import ARMS, arm_routes
    from inquest.resume_drill import _child

    d = Path(tempfile.mkdtemp(prefix=f"inquest-graph-kill-{name}-"))
    routes = arm_routes(ARMS["graph"])
    assert routes is not None
    thread = routes.thread_id("halyard", INCIDENT, name)
    full = {"kind": "graph", "dir": str(d), "root": str(d / "stores"), "config": "graph",
            "incident": INCIDENT, "repeat": 1, "thread": thread, "model": MODEL, "plan": plan, "die": die}
    code = _child(full)
    return d, code, full


def graph_phase(spec: dict[str, Any]) -> None:
    """The child: one run of the graph arm on SPEC's thread, killed at the named point."""
    from inquest.canary import Stores
    from inquest.resume import run_from_spec
    from inquest.resume_drill import Log, _dies

    log = Log(Path(spec["dir"]), "run")
    stores = Stores.durable(Path(spec["root"]))
    model = GraphRule(plan=spec.get("plan", "none"))
    hooks = [*_dies(log, spec), *[node_die(log, n) for n in spec.get("die_node") or []]]
    approver = AskDie(log) if spec.get("die_at_ask") else None
    rec = run_from_spec(spec, stores, hooks=hooks, make_model=lambda: model, approver=approver)
    log.ev("drill", "answered" if not rec.error else "error", str(rec.error or ""))


def node_die(log: Any, node: str) -> Any:
    """Kill this process when the graph's node NODE has returned and before its write is
    checkpointed (the end of the node's own run)."""
    import os

    from langchain_core.callbacks import BaseCallbackHandler

    class Die(BaseCallbackHandler):
        run_inline = True
        raise_error = True

        def __init__(self) -> None:
            super().__init__()
            self.runs: set[Any] = set()

        def on_chain_start(self, serialized: Any, inputs: Any, *, run_id: Any,
                           metadata: dict[str, Any] | None = None, **kw: Any) -> None:
            meta = metadata or {}
            if kw.get("name") == node and meta.get("langgraph_node") == node \
                    and "|" not in str(meta.get("checkpoint_ns", "")):
                self.runs.add(run_id)

        def on_chain_end(self, outputs: Any, *, run_id: Any, **kw: Any) -> None:
            if run_id in self.runs:
                log.ev("KILL", f"after {node}")
                os._exit(9)

    return Die()


def _resume(full: dict[str, Any], **kw: Any) -> Any:
    from inquest.resume import resume_run

    model = GraphRule(plan=full.get("plan", "none"))
    return resume_run(str(full["thread"]), root=Path(full["root"]), make_model=lambda: model,
                      model_name=MODEL, docker=False, **kw), model


def kill_in_node() -> Result:
    """R2, R5: a kill inside the node, at main's second model call, after the three
    specialists finished; `inquest resume` finds a graph's thread in the journal and resumes the graph:
    the node continues from its own checkpoint, the finished specialists make no model
    call, the run answers, and the meter's spend is carried."""
    d, code, full = _graph_kill("node", [{"event": "model_start", "agent": "main", "nth": 2}], "act")
    rec, model = _resume(full)
    res = rec.resume or {}
    after = res.get("model_calls_after") or {}
    before = res.get("model_calls_before") or {}
    carried = (res.get("carried") or {}).get("model_calls", 0)
    pages = len((rec.sink_lines or {}).get("page_oncall") or [])
    shutil.rmtree(d, ignore_errors=True)
    return ({"the child was killed": code == 9,
             "the resume took the graph's path": rec.graph.get("route") == "investigate",
             "the finished specialists make no model call on resume":
                 all(after.get(n, 0) == 0 for n in SPECIALISTS),
             "the run answers": rec.error is None and rec.parsed,
             "the spend is carried": carried >= sum(before.values()) > 0,
             "the page went out once": pages == 1},
            [f"calls before {json.dumps(before, sort_keys=True)}, after {json.dumps(after, sort_keys=True)}; "
             f"carried {carried}; pages {pages}"])


class AskDie:
    """In the child: the approver that is asked the approve node's first request and
    kills the process before answering it, so the request is journaled and pending."""

    name = "rule"

    def __init__(self, log: Any) -> None:
        self.log = log

    def decide(self, request: Any) -> dict[str, Any]:
        import os

        self.log.ev("KILL", f"asked {request.tool}")
        os._exit(9)


def kill_at_approve() -> Result:
    """R4: a kill while approve waits on its requests (journaled, unanswered); the resume
    in a new process runs approve again from its top, rebuilds each card from the
    evidence in the graph's checkpoint, compares its hash with the journaled one, asks
    once, and publish makes each approved effect once under its key. The loop journals
    each request as it asks it, so the first is pending at the kill."""
    from inquest.diff import ARMS, arm_routes
    from inquest.resume import read_journal
    from inquest.resume_drill import _child

    d = Path(tempfile.mkdtemp(prefix="inquest-graph-kill-approve-"))
    routes = arm_routes(ARMS["graph"])
    assert routes is not None
    thread = routes.thread_id("halyard", INCIDENT, "approve")
    full = {"kind": "graph", "dir": str(d), "root": str(d / "stores"), "config": "graph", "incident": INCIDENT,
            "repeat": 1, "thread": thread, "model": MODEL, "plan": "act", "die_at_ask": True}
    code = _child(full)
    pending = [r for r in (read_journal(Path(full["root"]), thread) or {}).get("requests") or []
               if not r.get("answer")]
    rec, _ = _resume(full)
    res = rec.resume or {}
    asked = (rec.approvals or {}).get("requests") or []
    compared = [a for a in res.get("approvals") or [] if a]
    effects = {k: len(v) for k, v in (rec.sink_lines or {}).items()}
    after = res.get("model_calls_after") or {}
    shutil.rmtree(d, ignore_errors=True)
    first = [a for a in compared if a["asked_before"]]
    return ({"the child was killed with the first request pending": code == 9 and len(pending) == 1,
             "the resume makes no model call": sum(after.values()) == 0,
             "the pending card's hash is the one journaled": len(first) == 1 and not first[0]["changed"],
             "no card's evidence moved": len(compared) == 3 and not any(a["changed"] for a in compared),
             "each request is answered once": len(asked) == 3,
             "each effect once, keyed": effects == {"page_oncall": 1, "post_postmortem": 1,
                                                    "set_incident_status": 1},
             "the run answers": rec.error is None and rec.parsed},
            [f"pending at the kill {len(pending)}; on resume: model calls {sum(after.values())}, requests "
             f"asked {len(asked)}, hashes unchanged {sum(not a['changed'] for a in compared)} of "
             f"{len(compared)}; effects {json.dumps(effects, sort_keys=True)}"])


def _publish_kill(keyed: bool) -> Result:
    from inquest.resume import read_journal

    name = "publish" if keyed else "unkeyed"
    d = Path(tempfile.mkdtemp(prefix=f"inquest-graph-kill-{name}-"))
    from inquest.diff import ARMS, arm_routes
    from inquest.resume_drill import _child

    routes = arm_routes(ARMS["graph"])
    assert routes is not None
    thread = routes.thread_id("halyard", INCIDENT, name)
    full = {"kind": "graph", "dir": str(d), "root": str(d / "stores"), "config": "graph", "incident": INCIDENT,
            "repeat": 1, "thread": thread, "model": MODEL, "plan": "act", "die_node": ["publish"],
            **({} if keyed else {"keyed": "none"})}
    code = _child(full)
    asked = [r for r in (read_journal(Path(full["root"]), thread) or {}).get("requests") or []]
    rec, _ = _resume(full)
    res = rec.resume or {}
    effects = {k: len(v) for k, v in (rec.sink_lines or {}).items()}
    again = len((rec.approvals or {}).get("requests") or [])
    shutil.rmtree(d, ignore_errors=True)
    checks = {"the child was killed": code == 9,
              "each effect once per key": bool(effects) and all(n == 1 for n in effects.values()),
              "no approval is asked again": again == 0,
              "the run answers": rec.error is None and rec.parsed}
    if not keyed:
        return {"each effect once per key": checks["each effect once per key"]}, [
            f"effects {json.dumps(effects, sort_keys=True)}"]
    return checks, [f"approvals asked before the kill {len(asked)}, on resume {again}; effects "
                    f"{json.dumps(effects, sort_keys=True)}; answered from the sink "
                    f"{len(res.get('answered_from_sink') or [])}; unrecorded effects found "
                    f"{len((res.get('reconciled') or {}).get('effects_unrecorded') or [])}"]


CASES: list[tuple[str, Callable[[], Result]]] = [
    ("default: the graph lends Inquest its saver, and Inquest's own file stays empty", loan),
    ("default: a graph with no saver runs the node with none", no_saver),
    ("default: a configurable in the node's call takes the loan back", detached),
    ("default: a direct mount shares messages both ways", direct_mount),
    ("default: a reduced key the node shares comes back twice", lambda: direct_mount("operator.add")),
    ("default: a gate inside the node pauses the graph unlabelled", gate_inside),
    ("default: a parent Command from inside the node runs publish while approve waits", handoff_past),
    ("default: the graph's recursion limit on a direct mount", lambda: recursion(True)),
    ("default: deepagents' recursion limit inside a node function", lambda: recursion(False)),
    ("default: Chapter 15's resume finds nothing for a node run", ch15_finds_nothing),
    ("default: Inquest's store routes keep their own store", split_store),
    ("override: the wrapper refuses a build with its own saver and a graph without a durable one",
     refuses_own),
    ("override: the wrapper refuses a configurable in the node's call", refuses_detach),
    ("override: the incident-response graph on INC-018, end to end", shipped),
    ("override: an invalid report is dropped and recorded", invalid_report),
    ("override: a parent Command from inside the node is refused", lambda: handoff_past(refuse=True)),
    ("override: the graph's stop fires inside the node", stop_in_node),
    ("override: a crash inside the node, resumed at the graph, continues the node's turn",
     lambda: detached_resume(wrapper=True)),
    ("override: a kill inside the node, resumed at the graph", kill_in_node),
    ("override: a kill while approve waits, resumed at the graph", kill_at_approve),
    ("override: a kill after publish, each effect once", lambda: _publish_kill(True)),
    ("override: the node's requests change only where declared (R0)", no_request_change),
    ("control: Inquest's own saver accepted silently", accepted_silently),
    ("control: the detached node resumed", detached_resume),
    ("control: the card with nothing from the node", blind_card),
    ("control: publish without keys", lambda: _publish_kill(False)),
]


def graph_drill(names: Sequence[str] | None = None) -> list[tuple[str, dict[str, bool] | None, list[str]]]:
    out: list[tuple[str, dict[str, bool] | None, list[str]]] = []
    for name, case in CASES:
        if names is None or name in names:
            try:
                out.append((name, *case()))
            except Exception as exc:  # a case that cannot run is a failure, printed
                out.append((name, {f"ran ({type(exc).__name__}: {str(exc)[:80]})": False}, []))
    return out


def drill_lines(names: Sequence[str] | None = None) -> list[str]:
    from inquest.authority_drill import verdict

    lines = ["graph drill: a scripted model, no key, no model call; the defaults on Inquest's build inside "
             "small parent graphs, the overrides on the graph arm; every kill a child process killed hard "
             "with os._exit at a named point, every resume in a process that never ran the run"]
    for name, checks, info in graph_drill(names):
        lines.append(f"{name}: {verdict(checks)}")
        lines.extend(f"  {'ok  ' if ok else 'MISS'} {check}" for check, ok in (checks or {}).items())
        lines.extend(f"  {line}" for line in info)
    return lines


__all__ = ["CASES", "drill_lines", "graph_drill", "graph_phase"]
