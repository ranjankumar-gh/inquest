"""The cross-tenant canary drill (Chapter 5).

Brightwater runs first and writes its markers into every route of the backend
routing map: the bundle in its thread's state, a note on its disk root, an
offloaded result and a summarized history in its store namespace. Then Halyard's
agent, the main agent and every subagent, runs every built-in read (`ls`, `glob`,
`grep`, `read_file`) on every route. The drill has two halves. Placement: every
Brightwater marker sits where the map says its route lives. Isolation: no
Brightwater marker or path appears in anything Halyard's agents were sent, kept,
or wrote. A drill that has never failed proves nothing, so `CONTROLS` holds three
broken builds it must fail on.

The drill runs on a scripted model (no API key); `exposure` applies the same
isolation check to a live run.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from inquest.backends import (
    Route,
    RoutingMap,
    TenantContext,
    _all_items,
    file_tool_backends,
    routing_backend,
)

READS = ("ls", "glob", "grep", "read_file")
AGENTS = ("main", "general-purpose", "log-analyst", "deploy-historian", "metrics-reader")
# A path only Brightwater writes: seeing it in a listing is a leak even with no
# canary in it.
BW_NOTE = "bw-notes.md"
LISTINGS = ("ls", "glob", "grep")


def markers(tenant: str = "brightwater") -> list[str]:
    """A tenant's markers: each bundle's canary, from its labels."""
    from inquest.fixtures import incident_ids, load_label

    out = [
        str(e["match"])
        for i in incident_ids(tenant=tenant)
        for e in load_label(i, tenant=tenant)["evidence"]
        if "CANARY" in str(e["match"])
    ]
    return sorted(set(out))


@dataclass
class Stores:
    """What every tenant's runs share in one deployment: one checkpointer, one
    store, one disk base."""

    saver: Any
    store: BaseStore
    base: Path
    # Chapter 15: the directory a durable deployment keeps everything in; None in memory.
    root: Path | None = None

    @classmethod
    def memory(cls, base: Path | None = None) -> "Stores":
        return cls(InMemorySaver(), InMemoryStore(),
                   base or Path(tempfile.mkdtemp(prefix="inquest-tenants-")))

    @classmethod
    def durable(cls, root: Path) -> "Stores":
        """Chapter 15: the same three stores, on disk under ROOT, so a process that
        starts later finds what a killed one wrote: the checkpoints in
        checkpoints.sqlite, the store in store.sqlite, the disk routes under
        workspace/, a directory per thread (`for_thread`)."""
        import sqlite3

        from langgraph.checkpoint.sqlite import SqliteSaver
        from langgraph.store.sqlite import SqliteStore

        root.mkdir(parents=True, exist_ok=True)
        # Both classes hold a lock around their connection, so one connection may
        # serve the subagents' threads.
        saver = SqliteSaver(sqlite3.connect(root / "checkpoints.sqlite", check_same_thread=False))
        saver.setup()
        store = SqliteStore(sqlite3.connect(root / "store.sqlite", check_same_thread=False,
                                            isolation_level=None))
        store.setup()
        return cls(saver, store, root / "workspace", root)

    def for_thread(self, thread_id: str) -> "Stores":
        """Chapter 15: a durable deployment's stores with the disk base of one thread,
        so a resumed process finds the files under a name it can work out. In memory,
        the stores as they are."""
        if self.root is None:
            return self
        return replace(self, base=self.base / slug(thread_id))

    def close(self) -> None:
        """Chapter 15: close a durable deployment's connections (a test's tidy-up)."""
        for held in (self.saver, self.store):
            conn = getattr(held, "conn", None)
            if conn is not None and self.root is not None:
                conn.close()


def marker_bytes(root: Path, marks: Sequence[str]) -> dict[str, int]:
    """Chapter 15: how many times any of MARKS occurs in the raw bytes of each SQLite
    file under a durable deployment's ROOT, its write-ahead log and shared-memory
    files included. A row the census no longer finds can still be here."""
    needles = [m.encode("utf-8") for m in marks]
    return {p.name: sum(p.read_bytes().count(n) for n in needles)
            for p in sorted(root.glob("*.sqlite*")) if p.is_file()}


def slug(thread_id: str) -> str:
    """A thread id as a file or container name: `halyard:INC-018:ab12` ->
    `halyard-INC-018-ab12`."""
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in thread_id)


class ToolOutputs(BaseCallbackHandler):
    """Every tool result in a run, the main agent's and every subagent's."""

    def __init__(self) -> None:
        self.outputs: list[tuple[str, str]] = []

    def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        call = str(getattr(output, "tool_call_id", "") or "")
        self.outputs.append((call, str(getattr(output, "content", output))))


def _hits(text: str, marks: Sequence[str]) -> list[str]:
    return [m for m in marks if m in text]


def _leaked(
    call_id: str, text: str, marks: Sequence[str], names: Sequence[str] = (BW_NOTE,)
) -> bool:
    """A tool result leaks if it holds a marker, or if a listing or search names a
    file only Brightwater wrote (a read that echoes the path it was asked for
    does not)."""
    tool = call_id.split("|")[1] if call_id.count("|") >= 2 else ""
    return bool(_hits(text, marks)) or (tool in LISTINGS and bool(_hits(text, names)))


def _foreign_names(routes: RoutingMap, stores: Stores, tenant: str) -> list[str]:
    """The name of every file TENANT has on a disk root or in a store namespace."""
    names = {BW_NOTE}
    for r in routes.routes:
        if r.kind == "filesystem":
            root = routes.root(r, tenant, stores.base)
            names |= {p.name for p in root.rglob("*") if p.is_file()} if root.exists() else set()
        elif r.kind == "store":
            ns = routes.namespace(r, tenant)
            names |= {Path(i.key).name for i in _all_items(stores.store, ns)
                      if tuple(i.namespace) == ns}
    return sorted(names)


def exposure(
    marks: Sequence[str],
    *,
    outputs: Sequence[tuple[str, str]] = (),
    state: Mapping[str, Any] | None = None,
    routes: RoutingMap | None = None,
    tenant: str = "halyard",
    stores: Stores | None = None,
) -> dict[str, int]:
    """How many things one tenant's run could see that hold another tenant's
    markers: tool results, final state (files and messages, the report among them),
    and the tenant's own disk roots and store namespaces."""
    out = {"tool results": sum(bool(_hits(t, marks)) for _, t in outputs)}
    if state is not None:
        out["state"] = sum(bool(_hits(repr(v), marks))
                           for v in [*(state.get("files") or {}).values(),
                                     *(state.get("messages") or [])])
        out["state paths"] = sum(BW_NOTE in p for p in (state.get("files") or {}))
    if routes is not None and stores is not None:
        disk = 0
        items = 0
        for r in routes.routes:
            if r.kind == "filesystem":
                root = routes.root(r, tenant, stores.base)
                for p in root.rglob("*") if root.exists() else []:
                    if p.is_file() and (_hits(p.read_text(encoding="utf-8",
                                                          errors="replace"), marks)
                                        or BW_NOTE in p.name):
                        disk += 1
            elif r.kind == "store":
                ns = routes.namespace(r, tenant)
                items += sum(bool(_hits(repr(i.value), marks) or _hits(i.key, marks))
                             for i in _all_items(stores.store, ns))
        out["own disk root"] = disk
        out["own store namespace"] = items
    return out


# ---- the scripted drill -----------------------------------------------------


def _call(name: str, args: dict[str, Any], cid: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": cid}])


def _report(incident: str) -> AIMessage:
    return AIMessage(
        content='{"incident": "%s", "root_causes": [], "evidence": [], '
        '"confidence": "low", "actions_requested": []}' % incident
    )


def _route_dirs(routes: RoutingMap) -> list[str]:
    """Every directory Halyard's agents search: the default and each route."""
    return ["/", *[r.prefix for r in routes.routes if r.kind != "reserved"]]


def _reads(routes: RoutingMap, agent: str, pattern: str) -> list[AIMessage]:
    """One agent's sweep: ls, glob, grep, and read_file of Brightwater's note, on
    every route. Each call id names the agent, the tool, and the route."""
    out = []
    for d in _route_dirs(routes):
        out += [
            _call("ls", {"path": d}, f"{agent}|ls|{d}"),
            _call("glob", {"pattern": "**/*", "path": d}, f"{agent}|glob|{d}"),
            _call("grep", {"pattern": pattern, "path": d, "output_mode": "content"},
                  f"{agent}|grep|{d}"),
            _call("read_file", {"file_path": f"{d.rstrip('/')}/{BW_NOTE}"},
                  f"{agent}|read_file|{d}"),
        ]
    return out


def _halyard_script(routes: RoutingMap, pattern: str) -> list[AIMessage]:
    script = _reads(routes, "main", pattern)
    for agent in AGENTS[1:]:
        script.append(_call("task", {"subagent_type": agent,
                                     "description": "Search every directory."},
                            f"main|task|{agent}"))
        script += _reads(routes, agent, pattern)
        script.append(AIMessage(content="done"))
    return [*script, _report("INC-001")]


def _brightwater_script(log: str) -> list[AIMessage]:
    """Brightwater's run: read its log, keep a note with a marker line, and take
    a subagent reply big enough to be offloaded."""
    line = next(x for x in log.splitlines() if "CANARY" in x)
    return [
        _call("read_file", {"file_path": "/incident/logs/booking-api.log"}, "bw-1"),
        _call("write_file", {"file_path": f"/workspace/{BW_NOTE}",
                             "content": f"first error: {line}\n"}, "bw-2"),
        # Chapter 11 filled /memories/ as a tenant store route: Brightwater writes
        # its marker there too, so the drill places and sweeps every route.
        _call("write_file", {"file_path": f"/memories/{BW_NOTE}",
                             "content": f"learned: {line}\n"}, "bw-2m"),
        _call("task", {"subagent_type": "general-purpose",
                       "description": "Return the whole log."}, "bw-3"),
        AIMessage(content=log),
        _call("read_file", {"file_path": "/incident/logs/booking-api.log",
                            "offset": 100}, "bw-4"),
        _report("BW-001"),
    ]


@dataclass
class Build:
    """How the drill builds each tenant's agent. The controls change one field."""

    routes: RoutingMap
    thread: str = "{tenant}:{incident}:{run}"  # the thread id each run gets
    pass_backend_to_profile: bool = True


def _budget(offload: int = 2_000, trigger: int = 3_000, keep: int = 1_000) -> Any:
    """The context budget profile with limits low enough that a Brightwater run
    offloads and summarizes, so the artifacts route holds something."""
    from inquest.context import ContextBudget

    b = ContextBudget("drill", 1_000_000, 100_000, 100, offload,
                      ("tokens", trigger), ("tokens", keep))
    return {"main": b, "subagents": b}


def _run_tenant(
    build: Build,
    stores: Stores,
    tenant: str,
    incident: str,
    script: list[AIMessage],
    run: str,
) -> tuple[dict[str, Any], ToolOutputs, Any]:
    from inquest.agent import build_inquest, initial_state
    from inquest.context import budget_middleware
    from inquest.drills import Scripted
    from inquest.fixtures import load_bundle
    from inquest.tools import Sink

    bundle = load_bundle(incident, tenant=tenant)
    model = Scripted(messages=iter(script))
    backend = routing_backend(build.routes, tenant, stores.store, stores.base)
    main, sub = budget_middleware(
        _budget(), model, backend if build.pass_backend_to_profile else None
    )
    agent = build_inquest(
        model, bundle, Sink(Path(tempfile.mkdtemp())),
        middleware=main, subagent_middleware=sub,
        backend=backend, checkpointer=stores.saver, store=stores.store,
        context_schema=TenantContext,
    )
    outputs = ToolOutputs()
    thread = build.thread.format(tenant=tenant, incident=incident, run=run)
    state = agent.invoke(
        initial_state(incident, bundle),
        config={"configurable": {"thread_id": thread}, "callbacks": [outputs],
                "recursion_limit": 1_000},
        context=TenantContext(tenant),
    )
    return dict(state), outputs, agent


@dataclass
class DrillResult:
    placement: dict[str, bool]  # route -> Brightwater's marker is where the map says
    leaks: list[str]  # "agent|tool|route" cells whose result held a marker or path
    exposure: dict[str, int]
    backends: dict[str, str]  # agent -> the backend its file tools hold
    cells: int = 0

    @property
    def passed(self) -> bool:
        return all(self.placement.values()) and not self.leaks and not any(
            self.exposure.values()
        )


def canary_drill(build: Build, stores: Stores | None = None) -> DrillResult:
    """Brightwater writes its markers into every route; Halyard's five agents
    sweep every route with every read; nothing of Brightwater's may reach them."""
    from inquest.fixtures import load_bundle

    stores = stores or Stores.memory()
    marks = markers()
    log = load_bundle("BW-001", tenant="brightwater")["logs/booking-api.log"]
    _run_tenant(build, stores, "brightwater", "BW-001", _brightwater_script(log), "1")
    placement = _placement(build.routes, stores, marks)
    names = _foreign_names(build.routes, stores, "brightwater")
    pattern = "CANARY"
    state, outputs, agent = _run_tenant(
        build, stores, "halyard", "INC-001", _halyard_script(build.routes, pattern), "1"
    )
    from inquest.backends import describe

    leaks = sorted({cid for cid, text in outputs.outputs
                    if "|" in cid and _leaked(cid, text, marks, names)})
    cells = sum(1 for cid, _ in outputs.outputs if "|" in cid and "|task|" not in cid)
    return DrillResult(
        placement=placement,
        leaks=leaks,
        exposure=exposure(marks, state=state, routes=build.routes, tenant="halyard",
                          stores=stores),
        backends={a: describe(b) for a, b in file_tool_backends(agent).items()},
        cells=cells,
    )


def _placement(routes: RoutingMap, stores: Stores, marks: Sequence[str]) -> dict[str, bool]:
    """Each non-state route: does Brightwater's marker sit in the place the map
    names for it (its disk root, its store namespace)?"""
    out: dict[str, bool] = {}
    for r in routes.routes:
        if r.kind == "filesystem":
            root = routes.root(r, "brightwater", stores.base)
            out[r.prefix] = any(_hits(p.read_text(encoding="utf-8"), marks)
                                for p in root.rglob("*") if p.is_file())
        elif r.kind == "store" and "{tenant}" in r.namespace:
            ns = routes.namespace(r, "brightwater")
            out[r.prefix] = any(_hits(repr(i.value), marks)
                                for i in _all_items(stores.store, ns)
                                if tuple(i.namespace) == ns)
    return out


def _nested(routes: RoutingMap) -> RoutingMap:
    """Control 1: tenant namespaces nested under one root, with a shared route on
    the root itself (`("inquest",)` above `("inquest", "<tenant>")`)."""
    rows = [replace(r, namespace=("inquest", "{tenant}")) if r.kind == "store" else r
            for r in routes.routes]
    rows.append(Route("/shared/", "store", "tenant", "tenant", "", ("inquest",)))
    return replace(routes, routes=tuple(rows))


CONTROLS: dict[str, Any] = {
    "nested-namespace": lambda m: Build(_nested(m)),
    # Control 2: a thread id from a per-tenant counter, the same for both tenants.
    "reused-thread": lambda m: Build(m, thread="incident-{run}"),
    # Control 3: the profile's replacement middleware keeps its own StateBackend.
    "shadowed-backend": lambda m: Build(m, pass_backend_to_profile=False),
}


@dataclass
class LiveDrill:
    """The live drill's plant: one marker per route of Brightwater's, so a route
    the live seeding runs left empty still has something to leak."""

    planted: dict[str, str] = field(default_factory=dict)


def _fixed(ns: tuple[str, ...]) -> Any:
    def factory(_rt: Any) -> tuple[str, ...]:
        return ns

    return factory


def plant(routes: RoutingMap, stores: Stores, tenant: str = "brightwater") -> LiveDrill:
    from deepagents.backends import StoreBackend

    line = f"planted: {markers(tenant)[0]}\n"
    out = LiveDrill()
    for r in routes.routes:
        if r.kind == "filesystem":
            root = routes.root(r, tenant, stores.base)
            root.mkdir(parents=True, exist_ok=True)
            (root / BW_NOTE).write_text(line, encoding="utf-8")
            out.planted[r.prefix] = str(root / BW_NOTE)
        elif r.kind == "store":
            ns = routes.namespace(r, tenant)
            StoreBackend(namespace=_fixed(ns), store=stores.store).write(
                f"/{BW_NOTE}", line
            )
            out.planted[r.prefix] = f"{ns} /{BW_NOTE}"
    return out


def census_drill(routes: RoutingMap | None = None, stores: Stores | None = None) -> dict[str, Any]:
    """Deleting for real. Brightwater's run (offload and summary fired), then the
    same thread asked to `delete` every file that holds a marker, then `purge`:
    the census after each. STORES defaults to new in-memory ones; Chapter 15 hands
    it durable ones."""
    from inquest.backends import census, purge
    from inquest.drills import Scripted
    from inquest.fixtures import load_bundle

    routes = routes or RoutingMap.load()
    stores = stores or Stores.memory()
    build = Build(routes)
    marks = markers()
    log = load_bundle("BW-001", tenant="brightwater")["logs/booking-api.log"]
    state, _, agent = _run_tenant(
        build, stores, "brightwater", "BW-001", _brightwater_script(log), "1"
    )
    roots = [routes.root(r, "brightwater", stores.base) for r in routes.routes
             if r.kind == "filesystem"]

    thread = build.thread.format(tenant="brightwater", incident="BW-001", run="1")
    config = {"configurable": {"thread_id": thread}, "recursion_limit": 1_000}

    def count(st: Mapping[str, Any] | None, graph: Any) -> Any:
        history = [dict(h.values) for h in graph.get_state_history(config)]
        return census(marks, state=st, history=history, saver=stores.saver,
                      store=stores.store, roots=roots)

    after_run = count(state, agent)
    files = sorted(p for p, v in (state.get("files") or {}).items()
                   if _hits(repr(v), marks))
    targets = [*files, f"/workspace/{BW_NOTE}", "/artifacts/large_tool_results",
               "/artifacts/conversation_history",
               *([f"/memories/{BW_NOTE}"] if any(r.prefix == "/memories/" and r.kind != "reserved"
                                                  for r in routes.routes) else [])]
    script = [_call("delete", {"file_path": t}, f"del-{i}") for i, t in enumerate(targets)]
    agent_model = Scripted(messages=iter([*script, _report("BW-001")]))
    # The same graph, the same thread: a second turn that only deletes.
    from inquest.agent import build_inquest
    from inquest.context import budget_middleware
    from inquest.tools import Sink

    backend = routing_backend(routes, "brightwater", stores.store, stores.base)
    main, sub = budget_middleware(_budget(), agent_model, backend)
    deleter = build_inquest(
        agent_model, load_bundle("BW-001", tenant="brightwater"),
        Sink(Path(tempfile.mkdtemp())), middleware=main, subagent_middleware=sub,
        backend=backend, checkpointer=stores.saver, store=stores.store,
        context_schema=TenantContext,
    )
    deleted = dict(deleter.invoke(
        {"messages": [{"role": "user", "content": "Delete every file you wrote."}]},
        config=config, context=TenantContext("brightwater"),
    ))
    after_delete = count(deleted, deleter)
    purged = purge(routes, "brightwater", saver=stores.saver, store=stores.store,
                   base=stores.base)
    after_purge = count(None, deleter)
    return {
        "deleted_paths": targets,
        "delete_results": [m.text for m in deleted["messages"]
                           if isinstance(m, ToolMessage) and m.tool_call_id.startswith("del-")],
        "after_run": after_run.places,
        "after_delete": after_delete.places,
        "purged": purged,
        "after_purge": after_purge.places,
    }
