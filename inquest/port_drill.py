"""The Exit Ramp's port drill: the plain nodes, the ported build, the path links told
about what the graph gathered, and the resumes, each with a control that must miss. A
scripted model, no key, no model call.

The overrides run the `ported` arm through `run_incident` and `resume_run` on durable
stores in a temporary directory, on INC-018 (a change anchor and a log anchor). A kill
is a child process (`python -m inquest.resume_drill`, the resume drill's own) that
exits with `os._exit` at a named point; its resume runs in the drill's process. A
control is a weaker reading made to miss, so its printed verdict is FAIL. Counts only,
no times: two runs print the same file.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult

Result = tuple[dict[str, bool], list[str]]
MODEL = "claude-haiku-5-5"  # whose rates price the scripted usage; never called
INCIDENT = "INC-018"
LOG_READ = {"service": "inventory-svc", "pattern": "cache miss"}
REPLY = json.dumps({
    "incident": INCIDENT,
    "root_causes": [{"category": "cache_stampede", "component": "inventory-svc",
                     "summary": "the planned redis-cache restart emptied the cache"}],
    "evidence": [{"file": "changes.json", "detail": "planned restart of redis-cache"},
                 {"file": "logs/inventory-svc.log", "detail": "cache miss storm"}],
    "confidence": "high", "actions_requested": []})


class PortRule(GenericFakeChatModel):
    """Inquest's agents on a rule: main dispatches log-analyst once, then replies;
    log-analyst searches the log once and answers. Every reply is a function of the
    messages, so a resumed process gets the same replies. FIRST keeps main's first
    human message."""

    messages: Any = iter(())
    first: str = ""

    def bind_tools(self, tools: Any, **kw: Any) -> Any:
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any) -> ChatResult:
        system = " ".join(str(m.content) for m in messages if isinstance(m, SystemMessage))
        who = "log-analyst" if "You are log-analyst" in system else "main"
        turns = sum(1 for m in messages if isinstance(m, AIMessage) and m.tool_calls)
        if who == "main" and turns == 0:
            self.first = next((str(m.content) for m in messages if isinstance(m, HumanMessage)), "")

        def tc(name: str, args: dict[str, Any]) -> dict[str, Any]:
            return {"name": name, "args": args, "id": f"{who}-{turns}", "type": "tool_call"}

        if who == "main":
            plan = [[tc("task", {"description": f"Search the inventory-svc logs for {INCIDENT}: the error "
                                                "pattern and when it started", "subagent_type": "log-analyst"})]]
            text = REPLY
        else:
            plan = [[tc("search_logs", dict(LOG_READ))]]
            text = "log-analyst: cache miss storm from 10:02"
        msg = AIMessage(content="", tool_calls=plan[turns]) if turns < len(plan) else AIMessage(content=text)
        return ChatResult(generations=[ChatGeneration(message=msg)])


# -- the cases --


def same_facts() -> Result:
    """The plain nodes' facts are the read tools' answers on every bundle, the same bytes
    on a second read: the deploys and changes as list_deploys and list_changes return
    them over the whole bundle, and the metric summaries as query_metrics returns them."""
    from inquest.fixtures import incident_ids, load_bundle
    from inquest.port import history_facts, metrics_facts, series
    from inquest.tools import read_tools

    rows = equal = same = n_series = 0
    for inc in incident_ids():
        b = load_bundle(inc)
        tools = read_tools(b)
        h, m = history_facts(b), metrics_facts(b)
        deploys, changes = (json.loads(e["text"]) for e in h)
        rows += len(deploys) + len(changes)
        said_d = str(tools["list_deploys"].invoke({"service": "all", "hours": 24 * 365}))
        said_c = str(tools["list_changes"].invoke({"hours": 24 * 365}))
        equal += (json.loads(said_d) if deploys else said_d == "no deploys in that window") == (deploys or True) \
            and (json.loads(said_c) if changes else said_c == "no changes in that window") == (changes or True)
        equal += all(e["text"] == str(tools["query_metrics"].invoke({"service": s, "metric": metric}))
                     for e, (metric, s) in zip(m, series(b)))
        n_series += len(m)
        same += json.dumps([h, m]) == json.dumps([history_facts(b), metrics_facts(b)])
    n = len(incident_ids())
    return ({"history equals list_deploys and list_changes on every bundle, metrics equals query_metrics":
             equal == 2 * n,
             "the same bytes on a second read": same == n},
            [f"{n} bundles: {rows} history rows, {n_series} metric series; equal {equal} of {2 * n}, "
             f"the same twice {same} of {n}"])


def one_specialist() -> Result:
    """The ported build declares log-analyst alone and keeps the graph build's tools."""
    from inquest.agent import build_inquest
    from inquest.diff import VERDICTS
    from inquest.fixtures import load_bundle
    from inquest.graph import graph_tools
    from inquest.port import PORTED
    from inquest.tools import Sink

    model: Any = GenericFakeChatModel(messages=iter(()))
    b = load_bundle(INCIDENT)
    sink = Sink(Path(tempfile.mkdtemp(prefix="inquest-port-")))
    graph = graph_tools(build_inquest(model, b, sink, actions=False, **VERDICTS))
    ported = graph_tools(build_inquest(model, b, sink, actions=False, main_prompt=PORTED.prompt,
                                       specialists=PORTED.specialists, **VERDICTS))
    return ({"the build declares log-analyst alone": sorted(ported) == ["log-analyst", "main"],
             "main's tools are the graph build's": ported["main"] == graph["main"],
             "log-analyst's tools are the graph build's": ported["log-analyst"] == graph["log-analyst"]},
            [f"agents: graph {', '.join(sorted(graph))}; ported {', '.join(sorted(ported))}"])


def _stores(d: Path) -> Any:
    from inquest.canary import Stores

    return Stores.durable(d / "stores")


def _run(d: Path, *, spec: Any = None, name: str = "ported") -> tuple[Any, PortRule, Any]:
    """One run of the ported arm on INC-018 through run_incident, on durable stores
    under D. SPEC replaces the arm's graph (the control's weaker history node)."""
    from inquest.approvals import arm_approvals
    from inquest.authority import arm_authority
    from inquest.diff import ARMS, arm_bounds, arm_routes
    from inquest.memory import arm_memory
    from inquest.resume import Durable
    from inquest.run import run_incident
    from inquest.skills import arm_skills

    arm = ARMS[name]
    model = PortRule()
    stores = _stores(d)
    routes = arm_routes(arm)
    thread = routes.thread_id("halyard", INCIDENT, "port")
    overrides = {**arm.overrides, **({"graph": spec} if spec is not None else {})}
    rec = run_incident(
        lambda: model, MODEL, INCIDENT, arm=name, config=name, context=arm.context, budget_path=None,
        routes=routes, stores=stores, skills=arm_skills(arm.skills, arm.skills_dir, arm.locked),
        memory=arm_memory(arm.memory, arm.gated, arm.memory_file), authority=arm_authority(arm.authority),
        approvals=arm_approvals(arm.approver), approver=arm.approver, bounds=arm_bounds(arm.bounds),
        durable=Durable("sync"), thread=thread, **overrides)
    return rec, model, stores


def _links(record: Mapping[str, Any]) -> dict[str, str]:
    from inquest.fixtures import load_label
    from inquest.trajectory import chain

    return {link.name: f"{link.state}@{'-' if link.call is None else link.call + 1}"
            for link in chain(record, load_label(INCIDENT))}


def _history_anchor_checks(record: Mapping[str, Any]) -> dict[str, bool]:
    links = _links(record)
    return {"planned passes (the change anchor gathered, the log anchor dispatched)":
                links["planned"].startswith("pass"),
            "read passes": links["read"].startswith("pass"),
            "seen passes": links["seen"].startswith("pass")}


_RECORD: dict[str, Any] = {}


def ported_run() -> Result:
    """The ported graph on INC-018, end to end: the plain nodes ran before the node, the
    facts reached main's first message, no deploy or metrics specialist ran, the record
    keeps what was gathered, and the path links score the change anchor from it."""
    from collections import Counter

    from inquest.port import HEADING

    d = Path(tempfile.mkdtemp(prefix="inquest-port-run-"))
    rec, model, stores = _run(d)
    stores.close()
    shutil.rmtree(d, ignore_errors=True)
    r = json.loads(json.dumps(rec.__dict__, default=str))
    _RECORD.clear()
    _RECORD.update(r)
    agents = Counter(str(t.get("agent")) for t in rec.trajectory)
    g = rec.graph or {}
    by = Counter(str(e.get("by")) for e in g.get("gathered") or [])
    return ({"the run answers": rec.error is None and bool(rec.parsed),
             "the graph's state holds history and metrics": {"history", "metrics"} <= set(g.get("keys") or []),
             "main's first message carries the facts": HEADING in model.first and "planned restart" in model.first,
             "only main and log-analyst made model calls": set(agents) == {"main", "log-analyst"},
             "the record keeps what was gathered": by == Counter({"history": 2, "metrics": 2}),
             **_history_anchor_checks(r)},
            [f"model calls {json.dumps(dict(sorted(agents.items())))}; gathered "
             f"{json.dumps(dict(sorted(by.items())))}; links {json.dumps(_links(r))}"])


def links_blind() -> Result:
    """Control: the same record read without what the graph gathered, as the path links
    read it before this chapter."""
    if not _RECORD:
        ported_run()
    r = json.loads(json.dumps(_RECORD))
    r["graph"] = {k: v for k, v in (r.get("graph") or {}).items() if k != "gathered"}
    return _history_anchor_checks(r), [f"links {json.dumps(_links(r))}"]


def history_without_anchor(bundle: Mapping[str, str]) -> list[dict[str, str]]:
    """The control's history node: changes.json without the row that holds the label's
    anchor (INC-018's planned restart)."""
    from inquest.port import history_facts

    out = []
    for e in history_facts(bundle):
        rows = [row for row in json.loads(e["text"]) if "planned restart" not in json.dumps(row)]
        out.append({**e, "text": json.dumps(rows, indent=2)})
    return out


def row_removed() -> Result:
    """Control: the history node hands over changes.json without the anchor's row."""
    from inquest.port import PortSpec

    d = Path(tempfile.mkdtemp(prefix="inquest-port-row-"))
    rec, _, stores = _run(d, spec=PortSpec(history=history_without_anchor))
    stores.close()
    shutil.rmtree(d, ignore_errors=True)
    r = json.loads(json.dumps(rec.__dict__, default=str))
    return _history_anchor_checks(r), [f"links {json.dumps(_links(r))}"]


def _kill(name: str, config: str, kind: str, die_node: Sequence[str] = (),
          die: Sequence[dict[str, Any]] = (), plan: str = "none") -> tuple[Path, int, dict[str, Any]]:
    from inquest.diff import ARMS, arm_routes
    from inquest.resume_drill import _child

    d = Path(tempfile.mkdtemp(prefix=f"inquest-port-kill-{name}-"))
    routes = arm_routes(ARMS[config])
    assert routes is not None
    thread = routes.thread_id("halyard", INCIDENT, name)
    full = {"kind": kind, "dir": str(d), "root": str(d / "stores"), "config": config, "incident": INCIDENT,
            "repeat": 1, "thread": thread, "model": MODEL, "plan": plan, "die_node": list(die_node),
            "die": list(die)}
    return d, _child(full), full


def port_phase(spec: dict[str, Any]) -> None:
    """The child: one run of the ported arm on SPEC's thread, killed at the named node."""
    from inquest.canary import Stores
    from inquest.graph_drill import node_die
    from inquest.resume import run_from_spec
    from inquest.resume_drill import Log

    log = Log(Path(spec["dir"]), "run")
    stores = Stores.durable(Path(spec["root"]))
    model = PortRule()
    hooks = [node_die(log, n) for n in spec.get("die_node") or []]
    rec = run_from_spec(spec, stores, hooks=hooks, make_model=lambda: model)
    log.ev("drill", "answered" if not rec.error else "error", str(rec.error or ""))


def _resume(full: Mapping[str, Any], model: Any) -> Any:
    from inquest.resume import resume_run

    return resume_run(str(full["thread"]), root=Path(full["root"]), make_model=lambda: model,
                      model_name=MODEL, docker=False)


def kill_after_history() -> Result:
    """A kill when the history node has returned and before its write is checkpointed;
    the resume, in a process that never ran the run, runs the plain nodes again from
    the top and hands the node the same facts."""
    from inquest.fixtures import load_bundle
    from inquest.port import gathered, history_facts, metrics_facts

    d, code, full = _kill("history", "ported", "port", die_node=["history"])
    model = PortRule()
    rec = _resume(full, model)
    res = rec.resume or {}
    before = res.get("model_calls_before") or {}
    b = load_bundle(INCIDENT)
    want = gathered({"history": history_facts(b), "metrics": metrics_facts(b)})
    got = (rec.graph or {}).get("gathered") or []
    shutil.rmtree(d, ignore_errors=True)
    return ({"the child was killed": code == 9,
             "no model call before the kill": sum(before.values()) == 0,
             "the resume hands the node the same facts": got == want,
             "the run answers": rec.error is None and bool(rec.parsed)},
            [f"calls before {json.dumps(before, sort_keys=True)}, after "
             f"{json.dumps(res.get('model_calls_after') or {}, sort_keys=True)}; gathered {len(got)} entries"])


_KILLED: dict[str, Any] = {}


def graph_thread() -> Result:
    """A thread the graph arm started and a kill stopped resumes on the graph arm, with
    the ported arm in the code: the journal names the arm, and the resume rebuilds it."""
    from inquest.graph import GRAPH

    d, code, full = _kill("graph", "graph", "graph", die=[{"event": "model_start", "agent": "main", "nth": 2}])
    copy = Path(tempfile.mkdtemp(prefix="inquest-port-graph-copy-"))
    shutil.copytree(d / "stores", copy / "stores")
    _KILLED.update({"dir": str(copy), "root": str(copy / "stores"), "thread": full["thread"]})
    from inquest.graph_drill import GraphRule

    rec = _resume(full, GraphRule(plan="none"))
    shutil.rmtree(d, ignore_errors=True)
    return ({"the child was killed": code == 9,
             "the resume ran the graph arm": rec.arm == "graph"
                 and f"graph={GRAPH.__fingerprint__()}" in rec.fingerprint.get("middleware", ""),
             "nothing was gathered": "gathered" not in (rec.graph or {}),
             "the run answers": rec.error is None and bool(rec.parsed)},
            [f"arm {rec.arm}, graph={GRAPH.__fingerprint__()} in its fingerprint"])


def journal_renamed() -> Result:
    """Control: the same killed graph thread with its journal edited to name the ported
    arm. The resume guard checks only whether a run is a graph (Chapter 16), so it does
    not refuse; only the journal keeps the two builds apart."""
    from inquest.resume import NotResumable, journal_path

    if not _KILLED:
        graph_thread()
    root, thread = Path(_KILLED["root"]), str(_KILLED["thread"])
    path = journal_path(root, thread)
    j = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**j, "config": "ported", "arm": "ported"}), encoding="utf-8")
    refused = ""
    try:
        _resume({"thread": thread, "root": str(root)}, PortRule())
    except NotResumable as exc:
        refused = str(exc)
    except Exception as exc:  # noqa: BLE001 - anything but a refusal is a miss
        refused = ""
        _KILLED["raised"] = type(exc).__name__
    shutil.rmtree(Path(_KILLED["dir"]), ignore_errors=True)
    return ({"a graph thread named as ported is refused": bool(refused)},
            [f"refused: {refused or 'no'}" + (f"; raised {_KILLED['raised']}" if _KILLED.get("raised") else "")])


CASES: list[tuple[str, Callable[[], Result]]] = [
    ("override: the plain nodes return the read tools' facts on every bundle", same_facts),
    ("override: the ported build declares log-analyst alone", one_specialist),
    ("override: the ported graph on INC-018, end to end", ported_run),
    ("override: a kill after the history node, resumed at the graph", kill_after_history),
    ("override: a graph thread resumes on the graph arm beside the ported arm", graph_thread),
    ("control: the path links without what the graph gathered", links_blind),
    ("control: the history node without the anchor's row", row_removed),
    ("control: a graph thread whose journal names the ported arm", journal_renamed),
]


def port_drill(names: Sequence[str] | None = None) -> list[tuple[str, dict[str, bool] | None, list[str]]]:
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

    lines = ["port drill: a scripted model, no key, no model call; the overrides on the ported arm, every "
             "kill a child process killed hard with os._exit at a named point, every resume in a process "
             "that never ran the run"]
    for name, checks, info in port_drill(names):
        lines.append(f"{name}: {verdict(checks)}")
        lines.extend(f"  {'ok  ' if ok else 'MISS'} {check}" for check, ok in (checks or {}).items())
        lines.extend(f"  {line}" for line in info)
    return lines


__all__ = ["CASES", "PortRule", "drill_lines", "history_without_anchor", "port_drill", "port_phase"]
