"""One run of Inquest on one incident, recorded."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import tempfile
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel

from inquest.agent import build_inquest, initial_state
from inquest.backends import RoutingMap, TenantContext, routing_backend
from inquest.budget import BUDGET, charge
from inquest.diff import READER, fingerprint
from inquest.measure import retry
from inquest.fixtures import load_bundle, load_label
from inquest.oracle import parse_report, score
from inquest.records import ReportsRecorder, RunRecord, Usage, meter_price, price
from inquest.tools import Sink
from inquest.watchdog import LIMITS, Watchdog, guarded


def run_incident(
    make_model: Callable[[], BaseChatModel],
    model_name: str,
    incident: str,
    *,
    arm: str = "default",
    repeat: int = 1,
    config: str = "defaults",
    middleware: Sequence[AgentMiddleware] = (),
    subagent_middleware: Sequence[AgentMiddleware] = (),
    sink_root: Path | None = None,
    budget_path: Path | None = BUDGET,
    retry_calls: bool = True,
    context: Callable[..., tuple[list[AgentMiddleware], list[AgentMiddleware]]]
    | None = None,
    tenant: str = "halyard",
    routes: RoutingMap | None = None,
    stores: Any = None,
    subagent_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    wall_seconds: float | None = None,
    max_model_calls: int | None = None,
    dump_dir: Path | None = None,
    entrypoint: str = "invoke",
    skills: Callable[[], Any] | None = None,
    memory: Callable[[Any, str], Any] | None = None,
    chain: Mapping[str, Any] | None = None,
    authority: Callable[[Any, Mapping[str, Any]], Any] | None = None,
    approvals: Callable[[Any, Mapping[str, Any], bool], Any] | None = None,
    approver: Any = None,
    bounds: Any = None,
    stop_after: str | None = None,
    window: float | None = None,
    durable: Any = None,
    thread: str | None = None,
    resuming: Any = None,
    hooks: Sequence[Any] = (),
    clock: Callable[[], float] | None = None,
    bundle_patch: Mapping[str, str] | None = None,
    journal_root: Path | None = None,
    timeline: Path | bool | None = None,
    **overrides: Any,
) -> RunRecord:
    """Build Inquest for INCIDENT, run it once, and score it against the label.

    ARM labels the run; CONFIG names the harness configuration it measures, and goes
    into the run's fingerprint with every other condition a comparison must hold
    fixed.
    A live run is charged to the run budget before it starts (`inquest.budget`); a
    run on a test model passes `budget_path=None` and is not counted.

    Chapter 5: with ROUTES, the run gets the backend routing map compiled for
    TENANT over the shared STORES (one checkpointer, one store, one disk base for
    every tenant), a thread id that starts with the tenant, and the tenant in its
    context. Every run counts what it could see of another tenant's markers.

    Every run is under the watchdog (`inquest.watchdog`): a wall clock and a limit of
    N model calls per run, from WALL_SECONDS and MAX_MODEL_CALLS unless given, or as the CLI
    set them. A run that trips is recorded with its error, its stacks in
    DUMP_DIR/watchdog-<thread id>.txt.

    Chapter 9: ENTRYPOINT="ainvoke" runs the agent with `ainvoke`, the only path on
    which the harness delivers async task status; it is part of the fingerprint
    only when it is not `invoke`, so earlier records still compare. On an async
    build (`delegate="async"`) the measurement harness settles the run's tasks
    after the answer and reads them back from the server (`inquest.async_server`):
    their calls go into the record's counts and cost, and the in-process meter's
    own figures are kept beside them.

    Chapter 10: SKILLS installs the run's skills (`inquest.skills.arm_skills`)
    before anything is built. A refused install is recorded as a run with its
    error and no model call. A locked install puts SkillLock on the main agent's
    list; the lock's hash reaches the fingerprint through the `skills` override,
    and the record's `skills` field keeps the listing and every skill read.

    Chapter 11: MEMORY prepares the run's memory (`inquest.memory.arm_memory`, or
    `from_store` for a chain's later session) over STORES before the budget is
    charged; a refused install is recorded like a refused skill install. The run's
    routing map gets its /memories/ row filled, the files are seeded into the
    tenant's memory namespace, and a locked install puts the memory write gate first
    on every agent's list. The record's `memory` field keeps the section the model
    received, every memory write the model asked for, every proposal, and CHAIN.

    Chapter 12: AUTHORITY compiles the run's policy (`inquest.authority.arm_authority`)
    against its routes and build before the budget is charged; a policy the harness
    cannot enforce is recorded like a refused install. The run gets the map with a
    /skills/ row and its state rows as routes, a StateSandbox default whose `execute`
    runs in a per-run container when any agent may execute, each agent's compiled
    rules, and ScopeTools outermost of the arm's layers on every list. The host's
    environment carries the secrets canary for the run; the container is removed
    when it ends. The record's `authority` field keeps every refusal, permission
    error with its rule, `execute`, and canary sighting.

    Chapter 13: APPROVALS compiles the policy's approval matrix
    (`inquest.approvals.arm_approvals`) against the build before the budget is
    charged; a matrix the harness cannot enforce is recorded like a refused install.
    Each agent gets its own interrupt_on, the approval card as every gate's
    description, and the run goes through the approval loop with APPROVER (a name in
    `inquest.approvals.APPROVERS`, or an approver, or a list of them). The approver's
    name is in the fingerprint; the record's `approvals` field keeps every request,
    card, decision and latency.

    Chapter 14: BOUNDS (`inquest.bounds.Bounds`) puts the run under its budget and its
    stop: one RunMeter in the callbacks, TaskBudget outermost on the main agent, the
    approval loop's wait kept off the clock, main's recursion limit derived and passed
    on every invoke, the run's RunControl passed to it, a request timeout on the
    client, and in the finally Chapter 9's reap against the server on every way out.
    STOP_AFTER (`task+3s`, `launch+3s`) is the operator's stop, timed. WINDOW is the
    tenant's spend today; a run the daily window refuses makes no model call. The
    bounds' hash is in the fingerprint; the record's `bounds` field keeps the spend,
    the bound that fired, and what landed after the stop. A stopped run records no
    answer.

    Chapter 15: DURABLE (`inquest.resume.Durable`) makes the run resumable. STORES must
    be durable (`Stores.durable`); the run gets THREAD as its thread id (named before
    its first step), its disk routes under the thread's own directory, its sink and
    container named after the thread, every action keyed, LangGraph's durability mode
    on every invoke, and a journal beside the checkpoint rewritten at every settle
    (`inquest.resume.Journal`). The durable value is in the fingerprint as `stores`.
    RESUMING is set only by `inquest.resume.resume_run`: the run continues THREAD with
    `invoke(None, ...)`, the meter carried from the journal, and the record's `resume`
    field says what came back and what was made again. HOOKS are extra callbacks (the
    kill's mark); CLOCK times approval requests (the drill injects one); BUNDLE_PATCH
    replaces bundle files. JOURNAL_ROOT keeps the journal of a run that is not durable
    (a killed control run, so its spend is still counted).

    Chapter 16: the override GRAPH (`inquest.graph.GRAPH`) runs the arm as the
    incident-response graph: Inquest is built with the read tools only and no saver or
    store of its own, wrapped by the deep-agent node wrapper, and run as the
    `investigate` node of a graph compiled on the durable stores; Chapter 13's matrix
    moves to the approve node and every action to the publish node. The bounds, the
    journal and the approval loop go on the graph's invoke. The graph's hash is in the
    fingerprint; the record's `graph` field keeps the contract the graph ended with.

    Chapter 17: a graph run keeps its run timeline (`inquest.timeline.Timeline`), one
    more callback on the graph's invoke, in TIMELINE (a directory; the stores'
    `timelines/` when not given; False for none). It is not in the fingerprint: it
    changes no request. The record's notes say where it is.

    The Exit Ramp: a GRAPH that is ported (`inquest.port.PORTED`) builds Inquest with
    its specialists and prompt, runs the ported graph (the plain nodes `history` and
    `metrics` before the node, their facts on the agent's first message), and keeps
    what crossed in the record's `graph.gathered`.
    """
    graph = overrides.pop("graph", None)
    ported = bool(getattr(graph, "ported", False))
    # Chapter 18: the rubric arm's rubric (inquest.rubric.SPEC), put on the agent's input.
    rubric = overrides.pop("rubric", None)
    # Chapter 19: an arm built from the shared harness profile is refused before anything
    # is built when the profile is not the build it names (inquest.profile.verify).
    profile = overrides.pop("profile", None)
    if profile is not None:
        from inquest.profile import ProfileRefused

        try:
            profile = profile.resolve()
        except ProfileRefused as exc:
            return _refused(incident, arm, model_name, repeat, tenant, exc, "notes")
    if graph is not None and durable is None:
        raise ValueError("the incident-response graph runs on durable stores (a durable arm)")
    if entrypoint not in ("invoke", "ainvoke"):
        raise ValueError(f"entrypoint is 'invoke' or 'ainvoke', not {entrypoint!r}")
    installed, skill_lock, listing = None, None, None
    if skills is not None:
        from inquest.skills import ListingMeter, SkillLock, SkillLockError

        try:
            installed = skills()
        except SkillLockError as exc:
            # Before the budget is charged: a refused run makes no model call.
            return _refused(incident, arm, model_name, repeat, tenant, exc)
        overrides = {**overrides, "skills": installed}
        listing = ListingMeter()
        if installed.lock is not None:
            skill_lock = SkillLock(installed.lock)
            middleware = [skill_lock, *middleware]
    memory_files, memory_meter = None, None
    if memory is not None:
        from inquest.canary import Stores
        from inquest.memory import MemoryLockError, MemoryMeter, with_memory_route

        if routes is None:
            raise ValueError("memory needs a routing map: its /memories/ row is a store")
        routes = with_memory_route(routes)
        stores = stores or Stores.memory()
        try:
            memory_files = memory(stores, tenant)
        except MemoryLockError as exc:
            # Before the budget is charged: a refused run makes no model call.
            return _refused(incident, arm, model_name, repeat, tenant, exc, "memory")
        overrides = {**overrides, "memory": memory_files}
        memory_meter = MemoryMeter()
    compiled = None
    if authority is not None:
        from inquest.authority import AuthorityError, with_skills_route

        if routes is None:
            raise ValueError("authority needs a routing map: its rules name routes")
        routes = with_skills_route(routes)
        try:
            compiled = authority(routes, overrides)
        except AuthorityError as exc:
            # Before the budget is charged: a refused run makes no model call.
            return _refused(incident, arm, model_name, repeat, tenant, exc, "authority")
        if graph is not None:
            from inquest.graph import node_policy

            # Chapter 16: the node holds no action; only the publish node does.
            compiled.policy = node_policy(compiled.policy)
    gates, approvers = None, []
    if approvals is not None:
        from inquest.approvals import APPROVERS, ApprovalError

        if compiled is None or routes is None:
            raise ValueError("approvals need an authority policy and a routing map")
        if entrypoint != "invoke":
            raise ValueError("the approval loop runs on invoke")
        try:
            if graph is not None:
                from inquest.graph import node_gates

                # Chapter 16: no gate inside the node; the approve node asks.
                gates = node_gates(compiled)
            else:
                gates = approvals(compiled, overrides, True)
        except ApprovalError as exc:
            # Before the budget is charged: a refused run makes no model call.
            return _refused(incident, arm, model_name, repeat, tenant, exc, "approvals")
        compiled.approvals = gates
        approvers = [APPROVERS[a]() if isinstance(a, str) else a
                     for a in (approver if isinstance(approver, (list, tuple)) else [approver or "rule"])]
    if bounds is not None:
        from inquest.bounds import refuse_window

        bounds = bounds.for_tenant(tenant)
        refusal = refuse_window(bounds, tenant, window) if window is not None else None
        if refusal is not None:
            # Before the budget is charged: a refused run makes no model call.
            return _refused(incident, arm, model_name, repeat, tenant, ValueError(refusal), "bounds")
    if budget_path is not None:
        charge(model_name, path=budget_path)
    from inquest.canary import Stores, ToolOutputs, exposure, markers

    bundle = load_bundle(incident, tenant=tenant)
    if bundle_patch:
        bundle = {**bundle, **bundle_patch}
    label = load_label(incident, tenant=tenant)
    if durable is not None:
        from inquest.canary import slug
        from inquest.resume import action_keys

        if routes is None or stores is None or stores.root is None:
            raise ValueError("a durable run needs a routing map and durable stores (Stores.durable)")
        # Chapter 15: a resumable run is named before it starts, so a kill can be named.
        thread = thread or routes.thread_id(tenant, incident)
        stores = stores.for_thread(thread)
        sink_root = sink_root or stores.root / "sinks" / slug(thread)
    elif journal_root is not None and thread:
        from inquest.canary import slug

        sink_root = sink_root or journal_root / "sinks" / slug(thread)
    sink = Sink(sink_root or Path(tempfile.mkdtemp(prefix=f"inquest-{incident.replace('/', '-')}-")))
    # The measurement harness's retry wraps every arm the same way (inquest.measure).
    # retry_calls=False rebuilds Chapter 1's first A/A: no retry in the stack.
    harness = [retry()] if retry_calls else []
    model = make_model()
    watch = ToolOutputs()
    config_: dict[str, Any] = {"callbacks": []}
    invoke: dict[str, Any] = {}
    backend, thread_id, before = None, "", set()
    sandbox, scope = None, None
    if routes is not None:
        stores = stores or Stores.memory()
        if compiled is not None:
            from inquest.authority import authority_backend
            from inquest.sandbox import DockerSandbox

            seeded = {f"/incident/{p}": t for p, t in bundle.items()}
            name = None
            if durable is not None and compiled.profile and thread:
                from inquest.canary import slug

                name = f"inquest-{compiled.profile.name}-{slug(thread)}"
            sandbox = DockerSandbox(compiled.profile, seeded, name) if compiled.profile else None
            backend = authority_backend(routes, tenant, stores.store, stores.base, sandbox)
            overrides = {**overrides, "permissions": compiled.permissions["main"],
                         "authority": compiled}
            # Each declared spec gets its own complete rule list: a spec's rules
            # replace the parent's, so none may be left to inherit.
            merged = {k: dict(v) for k, v in (subagent_overrides or {}).items()}
            for name, spec in compiled.spec_overrides().items():
                merged[name] = {**merged.get(name, {}), **spec}
            if gates is not None and graph is None:
                # Chapter 13: an explicit interrupt_on on every spec, empty where it
                # holds no gated tool, so none inherits the main agent's.
                overrides = {**overrides, "interrupt_on": gates.per_agent["main"]}
                for name, spec in gates.spec_overrides().items():
                    merged[name] = {**merged.get(name, {}), **spec}
            subagent_overrides = merged
        else:
            backend = routing_backend(routes, tenant, stores.store, stores.base)
        overrides = {**overrides, "backend": backend, "checkpointer": stores.saver,
                     "store": stores.store, "context_schema": TenantContext}
        thread_id = thread or routes.thread_id(tenant, incident)
        config_["configurable"] = {"thread_id": thread_id}
        if durable is not None:
            invoke["durability"] = durable.mode
        invoke["context"] = TenantContext(tenant)
        if memory_files is not None and memory_files.seed and resuming is None:
            from inquest.memory import seed

            seed(stores.store, tenant, memory_files.files)
        before = _artifact_keys(routes, tenant, stores)
    if context is not None:
        # Chapter 4: replacement layers that need the run's own model (the summarizer).
        # Chapter 5: and the run's backend, which the harness does not rebind.
        main, sub = context(model, backend)
        middleware, subagent_middleware = [*middleware, *main], [*subagent_middleware, *sub]
    gate = None
    if memory_files is not None and memory_files.lock is not None:
        from inquest.memory import MemoryGate

        # Chapter 11: one gate, first on every agent's list, so a memory write is
        # staged before any other layer (the provenance tag included) sees it.
        gate = MemoryGate(
            memory_files.lock,
            provenance=_guard([*middleware, *subagent_middleware]),
            run=thread_id,
            incident=incident,
        )
        middleware, subagent_middleware = [gate, *middleware], [gate, *subagent_middleware]
    if compiled is not None:
        from inquest.authority import ScopeTools

        # Chapter 12: outermost of the arm's layers, so a call the policy refuses never
        # reaches the memory write gate or any other layer.
        scope = ScopeTools(compiled)
        middleware = [scope, *middleware]
        subagent_middleware = [scope, *subagent_middleware]
    # Chapter 8: the report recorder, outermost on the main agent's list. Like the
    # retry it is the measurement harness's, not the arm's, so it is not in the
    # fingerprint, and it reads what a task result is without changing it.
    reports = ReportsRecorder()
    meter, stop = None, None
    if bounds is not None:
        from inquest.bounds import RunMeter, RunStop, TaskBudget, set_request_timeout

        # Chapter 14: one stop and one meter for the whole run. TaskBudget is outermost
        # of the arm's layers on the main agent, so a task stopped by its own budget is
        # answered before any of them sees it; the harness's FilesystemMiddleware and
        # Inquest's ReportsRecorder sit outside it and see only the stated result.
        stop = RunStop(actions=sink.counts)
        meter = RunMeter(bounds, stop, model_name, stop_after=stop_after)
        set_request_timeout(model, bounds.request_timeout)
        middleware = [TaskBudget(meter), *middleware]
        if bounds.recursion_limit is not None:
            config_["recursion_limit"] = bounds.recursion_limit
        invoke["control"] = stop.control
    # Chapter 16: the node is built without a saver or a store; the graph lends its own.
    held = ("authority", "checkpointer", "store") if graph is not None else ("authority",)
    agent = build_inquest(
        model,
        bundle,
        sink,
        middleware=[*harness, reports, *middleware],
        subagent_middleware=[*harness, *subagent_middleware],
        subagent_overrides=subagent_overrides,
        keys=action_keys(durable, thread_id) if durable is not None and graph is None else None,
        actions=graph is None,
        **({"main_prompt": graph.prompt, "specialists": graph.specialists} if ported else {}),
        **{k: v for k, v in overrides.items() if k not in held},
    )
    if graph is not None:
        from inquest.graph import as_node

        # Chapter 16: what the graph will lend the node, recorded on the build so the
        # ledger reads the node's rows off it (inquest.graph.node_runtime_value).
        as_node(agent, saver=stores.saver if stores is not None else None,
                store=stores.store if stores is not None else None,
                keyed=durable is None or durable.keyed != "none")
    if profile is not None:
        from inquest.profile import mark

        mark(agent, profile)
    prints = fingerprint(
        model_name,
        model,
        agent,
        incident,
        config=config,
        middleware=[*middleware],
        subagent_middleware=[*subagent_middleware],
        retry_calls=retry_calls,
        overrides=(
            ({**overrides, "approver": ",".join(a.name for a in approvers)} if gates else overrides)
            if entrypoint == "invoke" else {**overrides, "entrypoint": entrypoint}
        ) | ({"bounds": bounds} if bounds is not None else {})
        | ({"stores": durable} if durable is not None else {})
        | ({"graph": graph} if graph is not None else {})
        | ({"main_prompt": _prompt(graph.prompt)} if ported else {})
        | ({"rubric": rubric} if rubric is not None else {}),
        tenant=tenant,
        subagent_overrides=subagent_overrides,
        profile=profile,
    )
    guard = _guard([*middleware, *subagent_middleware])
    usage = Usage(taint=(lambda agent: bool(guard.taint.get(agent))) if guard else None)
    started = time.time()
    error, final, content = None, "", None
    files: dict[str, Any] = {}
    result: dict[str, Any] = {}
    dog = Watchdog(
        label=thread_id or f"{tenant}-{incident}-{arm}-r{repeat}",
        wall_seconds=wall_seconds if wall_seconds is not None else LIMITS.wall_seconds,
        max_model_calls=(
            max_model_calls if max_model_calls is not None else LIMITS.max_model_calls
        ),
        dump_dir=dump_dir if dump_dir is not None else LIMITS.dump_dir,
        describe=lambda: _trail(usage),
    )
    journal: Any = None
    where = stores.root if durable is not None and stores is not None else journal_root
    if where is not None:
        from inquest.resume import Journal

        # Chapter 15: the run on disk beside its checkpoint, written before the first
        # step and at every settle after it.
        journal = Journal(where, {
            "thread": thread_id, "incident": incident, "arm": arm, "config": config,
            "repeat": repeat, "tenant": tenant, "model": model_name,
            "durable": {"mode": durable.mode, "keyed": durable.keyed} if durable else None,
            # Chapter 16: `inquest resume` reads this to resume the graph, not the agent.
            **({"graph": "incident-response"} if graph is not None else {}),
            "pid": os.getpid(),
            **({"kill": resuming.journal.get("kill")} if resuming is not None else {}),
        }, usage, meter, stop, prior=resuming.journal if resuming is not None else None)
        journal.guard = guard
        if resuming is not None and guard is not None and resuming.taint:
            journal.restore_taint(guard)
        journal.write()
    recorder: Any = None
    timeline_kept: dict[str, Any] = {}
    if (graph is not None and timeline is not False
            and durable is not None and stores is not None):
        from inquest.timeline import Timeline, timeline_path

        # Chapter 17: the run timeline, after the meter and the journal, so each model
        # call is priced by the meter's settle and an approval is journaled first.
        directory = (Path(timeline) if isinstance(timeline, (str, Path))
                     else stores.root / "timelines")
        recorder = Timeline(
            timeline_path(directory, thread_id),
            thread_id, meter=meter, journal=journal, sink=sink,
            kill=resuming.journal.get("kill") if resuming is not None else None)
    config_["callbacks"] = [
        usage, watch, *([meter] if meter else []), dog, *([listing] if listing else []),
        *([memory_meter] if memory_meter else []), *([journal] if journal else []),
        *([recorder] if recorder else []), *hooks,
    ]
    loop: Any = None
    runner = agent
    if graph is not None:
        from inquest.graph import (
            approve_node,
            build_graph,
            investigate_node,
            publish_node,
            triage_node,
        )

        # Chapter 16: the graph on the run's durable stores; the node on the loan.
        node = investigate_node(
            agent, bundle=bundle, incident=incident, skills=installed.files if installed else None,
            recursion_limit=bounds.recursion_limit if bounds is not None else None, guard=guard,
            store=stores.store if stores is not None else None,
            rubric=str(rubric.text) if rubric is not None else None,
            **({"facts": _facts_message()} if ported else {}))
        nodes: dict[str, Any] = dict(
            triage=triage_node(bundle, {**bounds.as_dict()["run"], "recursion_limit": bounds.recursion_limit}
                               if bounds is not None else {}),
            approve=approve_node(gates.card if gates is not None else None),
            publish=publish_node(sink, keyed=durable is None or durable.keyed != "none"),
            checkpointer=stores.saver if stores is not None else None,
            store=stores.store if stores is not None else None)
        if ported:
            from inquest.port import build_ported, history_node, metrics_node

            # The Exit Ramp: the two plain nodes between triage and the node.
            runner = build_ported(node, history=history_node(bundle, graph.history),
                                  metrics=metrics_node(bundle, graph.metrics), **nodes)
        else:
            runner = build_graph(node, **nodes)
    if gates is not None:
        from inquest.approvals import ApprovalLoop

        gates.card.bind(bundle, guard)
        if meter is not None and stop is not None and journal is not None and durable is not None:
            from inquest.resume import DurableLoop

            # Chapter 15: every request journaled before it is asked.
            loop = DurableLoop(gates, approvers, sink=sink, incident=gates.card.incident,
                               stop=stop, meter=meter, journal=journal,
                               **({"clock": clock} if clock is not None else {}))
        elif meter is not None and stop is not None:
            from inquest.bounds import BoundedLoop

            loop = BoundedLoop(gates, approvers, sink=sink, incident=gates.card.incident,
                               stop=stop, meter=meter)
        else:
            loop = ApprovalLoop(gates, approvers, sink=sink, incident=gates.card.incident)

    def go() -> Any:
        from inquest.graph import graph_input

        # Chapter 15: a resume continues the thread from its checkpoint.
        state = None if resuming is not None else graph_input(incident, tenant) if graph is not None \
            else initial_state(incident, bundle, installed.files if installed else None)
        if rubric is not None and graph is None and state is not None:
            state = {**state, "rubric": str(rubric.text)}
        if loop is not None:
            # Chapter 13: pause, ask, resume by interrupt ID, until the run answers.
            return loop.run(runner, state, config_, **invoke)
        if entrypoint == "ainvoke":
            return asyncio.run(runner.ainvoke(state, config=config_, **invoke))
        return runner.invoke(state, config=config_, **invoke)

    from inquest.authority import CANARY_ENV, canary_env

    held_env = os.environ.get(CANARY_ENV)
    if compiled is not None:
        os.environ.update(canary_env())
    if resuming is not None and meter is not None and stop is not None:
        from inquest.resume import carry

        resuming.carried = carry(meter, stop, resuming.journal)
    if meter is not None:
        meter.start()
    try:
        result = guarded(go, dog)
        if stop is not None and stop.reason is not None:
            # Chapter 14: a bound that fires throws; whatever came back is not an answer.
            raise RuntimeError("the stop was pulled before the run returned")
        files = dict(result.get("files") or {})
        if routes is not None:
            # Offloads and history went to the artifacts route, not to state.
            files.update(_artifact_files(routes, tenant, stores, before))
        if graph is not None:
            # Chapter 16: the node's reply crossed the boundary; its messages did not.
            final = content = str(result.get("reply") or "")
        else:
            last = result["messages"][-1]
            content = last.content
            # .text joins the text blocks of list content (a Claude reply) and is the
            # identity on a string; str() of a block list is its Python repr.
            final = last.text
    except Exception as exc:
        # A failed run is a result to record, not a crash of the experiment.
        error = f"{type(exc).__name__}: {str(exc)[:300]}"
        if stop is not None:
            # Chapter 14: any way out stops every in-process agent still running.
            stop.pull("exception", type(exc).__name__)
            if stop.bound != "exception":
                from inquest.bounds import STOPPED

                error = STOPPED.format(reason=stop.reason)
                result, final, content = {}, "", None
    finally:
        if stop is not None and meter is not None:
            meter.close()
            if overrides.get("delegate") == "async":
                from inquest.async_server import ASYNC

                # Chapter 9's reap, moved to the finally: it runs on every way out.
                with contextlib.suppress(Exception):
                    stop.reap_server(ASYNC.url, thread_id)
        if compiled is not None:
            if held_env is None:
                os.environ.pop(CANARY_ENV, None)
            else:
                os.environ[CANARY_ENV] = held_env
        if sandbox is not None:
            sandbox.close()
        if journal is not None:
            journal.write()
        if recorder is not None:
            timeline_kept = recorder.close(error)
    answered_at = time.time()
    tasks: list[dict[str, Any]] = []
    import httpx

    supervisor = _supervisor([*middleware])
    if overrides.get("delegate") == "async":
        try:
            tasks = _settle_tasks(
                thread_id, answered_at, model_name, result, supervisor
            )
        except (RuntimeError, OSError, ValueError, KeyError, httpx.HTTPError) as exc:
            # A run whose tasks cannot be read back cannot be priced: it is a
            # failed run, recorded and excluded from scores like any other.
            error = error or f"settle: {type(exc).__name__}: {str(exc)[:280]}"
    report = parse_report(final)
    others = [m for t in ("halyard", "brightwater") if t != tenant for m in markers(t)]
    seen = exposure(others, outputs=watch.outputs, state=result, routes=routes,
                    tenant=tenant, stores=stores)
    verdict = score(report, label)
    context_fired = fired(files)
    record = RunRecord(
        incident=incident,
        arm=arm,
        model=model_name,
        repeat=repeat,
        correct=verdict["correct"],
        cites_evidence=verdict["cites_evidence"],
        parsed=verdict["parsed"],
        model_calls=usage.calls,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        largest_prompt=usage.largest_prompt,
        seconds=round(time.time() - started, 1),
        tool_calls=len(usage.tools),
        tools=dict(Counter(usage.tools)),
        actions=sink.counts(),
        cost_usd=0.0,
        error=error,
        notes={
            "root_causes": (report or {}).get("root_causes"),
            "reply_tail": final[-400:],
            # The limits the run ran under; not in the fingerprint (inquest.watchdog).
            "watchdog": {**dog.limits, "tripped": dog.reason,
                         "dump": dog.dumped.as_posix() if dog.dumped else None},
        },
        reply=final,
        content=_jsonable(content),
        content_kind=_kind(content),
        trajectory=usage.trajectory,
        cache_read_tokens=usage.cache_read,
        cache_write_tokens=usage.cache_write,
        fingerprint={**prints, "reader": READER},
        offloads=context_fired["offloads"],
        summaries=context_fired["summaries"],
        clips=usage.clips,
        tenant=tenant,
        thread_id=thread_id,
        foreign=seen,
        sink_lines=sink.lines(),
        provenance=_provenance([*middleware, *subagent_middleware]),
        plans=_plans([*middleware, *subagent_middleware]),
        reports=list(reports.reports),
        async_tasks=tasks,
        supervision=supervisor.report() if supervisor is not None else {},
        entrypoint=entrypoint,
        skills={},
    )
    if installed is not None and listing is not None:
        from inquest.skills import record as skills_record

        record.skills = skills_record(
            installed, listing, skill_lock, usage.trajectory
        )
    if memory_files is not None and memory_meter is not None:
        from inquest.memory import record as memory_record
        from inquest.memory import store_texts

        record.memory = memory_record(
            memory_files, memory_meter, gate, store_texts(stores.store, tenant), chain
        )
    if compiled is not None and scope is not None:
        from inquest.authority import record as authority_record

        record.authority = authority_record(compiled, scope, sandbox, final)
    if loop is not None:
        record.approvals = loop.record()
    if graph is not None:
        from inquest.graph import record as graph_record

        record.graph = graph_record(result, stores.saver if stores is not None else None, thread_id)
        if ported:
            from inquest.port import gathered

            record.graph["gathered"] = gathered(result)
    if meter is not None:
        record.bounds = meter.report()
    if rubric is not None:
        from inquest.rubric import record as rubric_record
        from inquest.rubric import verdicts_of

        record.rubric = rubric_record(verdicts_of([*middleware]), rubric)
    if recorder is not None:
        record.notes["timeline"] = timeline_kept
    if resuming is not None:
        record.resume = resuming.report(record, sink, meter)
    if tasks:
        # The meter in this process saw the main agent's calls only.
        record.notes["meter"] = {
            "model_calls": record.model_calls,
            "input_tokens": record.input_tokens,
            "output_tokens": record.output_tokens,
        }
        server = [c for t in tasks for c in t["calls"]]
        record.model_calls += len(server)
        record.input_tokens += sum(c["input_tokens"] for c in server)
        record.output_tokens += sum(c["output_tokens"] for c in server)
        record.cache_read_tokens += sum(c["cache_read"] for c in server)
        record.cache_write_tokens += sum(c["cache_write"] for c in server)
        record.largest_prompt = max(
            [record.largest_prompt, *(c["input_tokens"] for c in server)]
        )
    # The cost meter prices the record call by call, cache tokens included.
    record.cost_usd = price(asdict(record))
    if overrides.get("delegate") == "async":
        record.meter_cost_usd = meter_price(asdict(record))
    return record


def _refused(
    incident: str, arm: str, model_name: str, repeat: int, tenant: str, exc: Exception,
    what: str = "skills",
) -> RunRecord:
    """Chapter 10: a run whose skills do not match the lock (Chapter 11: or whose
    memory does not). Nothing was built and no model was called; the record says
    why."""
    record = RunRecord(
        incident=incident, arm=arm, model=model_name, repeat=repeat, correct=False,
        cites_evidence=False, parsed=False, model_calls=0, input_tokens=0,
        output_tokens=0, largest_prompt=0, seconds=0.0, tool_calls=0, tools={},
        actions={}, cost_usd=0.0, error=f"{type(exc).__name__}: {str(exc)[:300]}",
        tenant=tenant,
    )
    setattr(record, what, {"refused": str(exc)})
    return record


def _supervisor(layers: Sequence[AgentMiddleware]) -> Any:
    """Chapter 9: the run's async supervision policy; None for an arm without it."""
    from inquest.supervise import supervisor_of

    return supervisor_of(layers)


def _settle_tasks(
    thread_id: str,
    answered_at: float,
    model_name: str,
    result: Mapping[str, Any],
    supervisor: Any,
) -> list[dict[str, Any]]:
    """Chapter 9: the measurement harness's settle and read-back for one async run.
    The next run starts only after it, so no run's tasks overlap the next."""
    from inquest.async_server import ASYNC, read_back, settle

    if not ASYNC.url or not thread_id:
        raise RuntimeError("an async run needs the server's url and a routed thread id")
    settled = settle(ASYNC.url, thread_id)
    report = supervisor.report() if supervisor is not None else {}
    return read_back(
        ASYNC.url,
        thread_id,
        answered_at,
        settled,
        model=model_name,
        main_messages=list((result or {}).get("messages") or []),
        policy_cancels=[
            *report.get("deadline_cancels", []), *report.get("policy_reaps", [])
        ],
    )


def _trail(usage: Usage, last: int = 60) -> list[str]:
    """The run's model calls so far, newest last, for a watchdog dump."""
    rows = list(usage.trajectory)
    lines = [f"model calls {usage.calls}, tool calls {len(usage.tools)}; last {last}:"]
    for i, t in enumerate(rows[-last:], max(1, len(rows) - last + 1)):
        lines.append(f"{i:>5} {t['agent']:<18} in={t['input_tokens']:<7} {t['tools']}")
    return lines


def _guard(layers: Sequence[AgentMiddleware]) -> Any:
    """Chapter 7: the run's provenance middleware, whose taint the trajectory records
    beside each todo list; None for an arm without it."""
    from inquest.provenance import ProvenanceMiddleware

    return next((m for m in layers if isinstance(m, ProvenanceMiddleware)), None)


def _plans(layers: Sequence[AgentMiddleware]) -> dict[str, Any]:
    """Chapter 7: the plan validator middleware's report for the run; empty for an
    arm without it."""
    from inquest.plan import PlanValidatorMiddleware

    for m in layers:
        if isinstance(m, PlanValidatorMiddleware):
            return m.report()
    return {}


def _provenance(layers: Sequence[AgentMiddleware]) -> dict[str, Any]:
    """Chapter 6: the provenance middleware's report for the run (one instance sits
    on every agent's list); empty for an arm without it."""
    from inquest.provenance import ProvenanceMiddleware

    for m in layers:
        if isinstance(m, ProvenanceMiddleware):
            return m.report()
    return {}


def fired(files: Mapping[str, Any]) -> dict[str, int]:
    """What the context layer did in one run, read from the run's final files: each
    offloaded tool result is a file under /large_tool_results/, and each
    summarization adds a section to a file under /conversation_history/."""
    offloads = sum(1 for path in files if path.startswith("/large_tool_results/"))
    summaries = 0
    for path, data in files.items():
        if path.startswith("/conversation_history/") and path.endswith(".md"):
            text = data.get("content", "") if isinstance(data, dict) else str(data)
            if isinstance(text, list):
                text = "\n".join(text)
            summaries += text.count("## Summarized at ")
    return {"offloads": offloads, "summaries": summaries}


def _artifact_keys(routes: RoutingMap, tenant: str, stores: Any) -> set[str]:
    from inquest.backends import _all_items

    keys: set[str] = set()
    for r in routes.routes:
        if r.kind == "store":
            ns = routes.namespace(r, tenant)
            keys |= {i.key for i in _all_items(stores.store, ns)}
    return keys


def _artifact_files(
    routes: RoutingMap, tenant: str, stores: Any, before: set[str]
) -> dict[str, Any]:
    """The store items this run wrote, keyed as `fired` reads them
    (/large_tool_results/..., /conversation_history/...)."""
    from inquest.backends import _all_items

    out: dict[str, Any] = {}
    for r in routes.routes:
        if r.kind == "store":
            ns = routes.namespace(r, tenant)
            for i in _all_items(stores.store, ns):
                if i.key not in before:
                    out[i.key] = i.value
    return out


def _kind(content: Any) -> str:
    if content is None:
        return ""
    return "str" if isinstance(content, str) else "blocks"


def _jsonable(content: Any) -> Any:
    """The reply's raw content as the record can store it, so another reader can be
    applied to it later."""
    try:
        json.dumps(content)
        return content
    except TypeError:
        return str(content)


def _facts_message() -> Any:
    from inquest.port import facts_message

    return facts_message


def _prompt(text: str) -> Any:
    """The Exit Ramp: the ported build's prompt, named in the fingerprint by its hash."""
    from inquest.agent import Prompt

    return Prompt(text)
