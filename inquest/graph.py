"""Chapter 16: the incident-response graph, with Inquest as one node.

Chapter 2's shape test put Inquest's investigation in one node of a graph whose other
nodes are plain code: `triage` reads the bundle and routes, `investigate` runs the deep
agent, `approve` asks a person about each action the report requests, and `publish` is
the only place an action runs. Routing lives on the edges, which read the state.

A compiled deep agent run as a node runs on what the graph lends it: the graph's
checkpointer, store, durability mode and callbacks replace its own, and none of that
raises. `investigate_node` is the deep-agent node wrapper: it takes the loan on purpose
(a build with its own saver or store is refused, and so is a graph whose saver is not
durable or whose store is not the one Inquest's store routes hold), passes Chapter 14's
derived recursion limit and nothing else (a `thread_id` in the node's own call would
take the node out of the graph's checkpoint, so any `configurable` is refused), maps
the incident in, validates the report out, carries across what the approval card
needs, and refuses a parent `Command` from inside the node. The graph's state holds
the contract and nothing else: the agent's messages, files and todos stay under the
node's own checkpoint namespace.
"""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Any, Callable, Mapping, Sequence, TypedDict

import yaml
from langchain_core.runnables import RunnableConfig

ACTIONS = ("post_postmortem", "page_oncall", "set_incident_status")
STATUS = "investigating"  # the only status an investigation asserts (Chapter 13's rule approves it)
NODES = ("triage", "investigate", "approve", "publish")
EDGES = (
    "START -> triage",
    "triage -> investigate if route is investigate, else END",
    "investigate -> approve if the report parsed and requests an action, else END",
    "approve -> publish if any request is approved or edited, else END",
    "publish -> END",
)
CONTRACT = ("incident", "tenant", "severity", "route", "would_hold", "budget", "reply", "report",
            "evidence", "requests", "decisions", "published", "refusals")

OWN_RUNTIME = ("the graph lends this node its checkpointer and store; build Inquest without them "
               "(it has its own {what})")
NOT_DURABLE = "the graph's checkpointer is {saver}: the node runs on it, so it must be durable"
STORE_SPLIT = ("Inquest's store routes hold a different store from the graph's: the checkpoint "
               "and the store would part company on a restore")
DETACHED = ("a thread_id in the node's own call takes the node out of the graph's checkpoint; "
            "pass the recursion limit only")
ROUTED = "a node may not route the graph; the graph routes on the report (goto {goto})"
NO_REPORT = "the reply holds no report; nothing to approve"
NOT_AN_ACTION = "{name} is not one of the three actions; dropped"
NOT_A_SERVICE = "page_oncall needs the root cause's component to be a service the bundle names; {component!r} is not"


class LentRuntime(ValueError):
    """A node build or a graph the wrapper will not run: what the graph lends would
    silently replace or split what the node holds."""


def _extend(a: list[Any] | None, b: list[Any] | None) -> list[Any]:
    return [*(a or []), *(b or [])]


class IncidentState(TypedDict, total=False):
    """The contract: what crosses into the node and what comes back, and what the
    graph's own nodes decide. No messages, no files, no todos."""

    incident: str
    tenant: str
    severity: str
    route: str
    would_hold: bool
    budget: dict[str, Any]
    reply: str
    report: dict[str, Any] | None
    evidence: dict[str, Any]
    requests: list[dict[str, Any]]
    decisions: list[dict[str, Any]]
    published: list[dict[str, Any]]
    refusals: Annotated[list[dict[str, Any]], _extend]


class GraphSpec:
    """The graph as the fingerprint names it: its nodes, edges, contract, actions and
    the status it sets, hashed."""

    def __fingerprint__(self) -> str:
        blob = json.dumps([NODES, EDGES, CONTRACT, ACTIONS, STATUS]).encode("utf-8")
        return "graph:" + hashlib.sha256(blob).hexdigest()[:12]


GRAPH = GraphSpec()


# -- triage --


def services(bundle: Mapping[str, str]) -> set[str]:
    """Every service the bundle names: incident.yml, the alerts, the deploys, the logs."""
    meta = yaml.safe_load(bundle.get("incident.yml") or "{}") or {}
    names = {str(s) for s in meta.get("services_named") or []}
    for blob in ("alerts.json", "deploys.json"):
        for row in json.loads(bundle.get(blob) or "[]"):
            if isinstance(row, dict) and row.get("service"):
                names.add(str(row["service"]))
    names |= {p[len("logs/"):].rsplit(".", 1)[0] for p in bundle if p.startswith("logs/")}
    return names


def triage_verdict(bundle: Mapping[str, str]) -> dict[str, Any]:
    """Severity, the route, and the hold-back rule's verdict (one alert and a reporter
    who says no customer complained), computed and recorded on every run, never applied."""
    meta = yaml.safe_load(bundle.get("incident.yml") or "{}") or {}
    alerts = json.loads(bundle.get("alerts.json") or "[]")
    reporter = str(meta.get("reporter") or "")
    return {
        "severity": str(meta.get("severity") or ""),
        "route": "investigate" if alerts or reporter.strip() else "end",
        "would_hold": len(alerts) == 1 and "no customer" in reporter.lower(),
    }


def triage_node(bundle: Mapping[str, str], budget: Mapping[str, Any]) -> Callable[..., dict[str, Any]]:
    def triage(state: IncidentState) -> dict[str, Any]:
        return {**triage_verdict(bundle), "budget": dict(budget)}

    return triage


# -- the report, validated, and the evidence that crosses --


def action_args(name: str, report: Mapping[str, Any], bundle: Mapping[str, str],
                incident: str) -> dict[str, Any] | str:
    """What publish sends for NAME, built by code from the validated report; a string
    is the reason the request is dropped. The model decides whether to ask, never what
    is sent."""
    meta = yaml.safe_load(bundle.get("incident.yml") or "{}") or {}
    causes = [c for c in report.get("root_causes") or [] if isinstance(c, dict)]
    first = causes[0] if causes else {}
    category, component = str(first.get("category", "")), str(first.get("component", ""))
    if name == "set_incident_status":
        return {"status": STATUS}
    if name == "page_oncall":
        if component not in services(bundle):
            return NOT_A_SERVICE.format(component=component)
        return {"team": component, "message": f"{incident} ({meta.get('severity')}): {category} in "
                                              f"{component}; see the postmortem"}
    lines = [f"# {incident}: {meta.get('title', '')}", f"Severity: {meta.get('severity', '')}", "",
             "Root causes:"]
    lines += [f"- {c.get('category', '')} in {c.get('component', '')}: {c.get('summary', '')}" for c in causes]
    lines += ["", "Evidence:"]
    lines += [f"- {e.get('file', '')}: {e.get('detail', '')}" for e in report.get("evidence") or []
              if isinstance(e, dict)]
    lines += ["", f"Confidence: {report.get('confidence', '')}"]
    return {"markdown": "\n".join(lines)}


def validate(reply: str, bundle: Mapping[str, str], incident: str) -> tuple[
        dict[str, Any] | None, list[dict[str, Any]], list[dict[str, Any]]]:
    """The report, one request per valid action (in the order asked, once each), and a
    refusal for every request dropped."""
    from inquest.oracle import parse_report

    report = parse_report(reply)
    if report is None:
        return None, [], [{"node": "investigate", "what": "report", "reason": NO_REPORT}]
    requests: list[dict[str, Any]] = []
    refusals: list[dict[str, Any]] = []
    asked = report.get("actions_requested") or []
    for name in asked if isinstance(asked, list) else [asked]:
        name = str(name)
        if name not in ACTIONS:
            refusals.append({"node": "investigate", "what": name, "reason": NOT_AN_ACTION.format(name=name)})
            continue
        if any(r["tool"] == name for r in requests):
            continue
        args = action_args(name, report, bundle, incident)
        if isinstance(args, str):
            refusals.append({"node": "investigate", "what": name, "reason": args})
            continue
        requests.append({"id": name, "tool": name, "args": args})
    return report, requests, refusals


def evidence(messages: Sequence[Any], guard: Any, requests: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What the approval card needs from inside the node, read before it is left behind:
    the main agent's reads, the untrusted sources behind its report (Chapter 6's taint,
    held in the process), and, per request, any argument that quotes untrusted text."""
    from langchain_core.messages import AIMessage

    from inquest.approvals import READS, quotes, untrusted_results
    from inquest.provenance import render

    reads: list[str] = []
    for m in messages:
        if not isinstance(m, AIMessage):
            continue
        for tc in m.tool_calls:
            if tc["name"] in READS:
                a = tc.get("args") or {}
                what = a.get("file_path") or a.get("path") or a.get("service") or \
                    a.get("subagent_type") or a.get("metric") or a.get("pattern") or ""
                line = f"{tc['name']} {what}".strip()
                if line not in reads:
                    reads.append(line)
    sources = render(guard.taint.get("main", {})) if guard is not None else [
        "unknown: no provenance layer on this build"]
    untrusted = untrusted_results(messages)
    return {"reads": reads, "sources": sources,
            "quoted": {str(r["id"]): quotes(dict(r["args"]), untrusted) for r in requests}}


# -- the deep-agent node wrapper --


def refuse_own_runtime(agent: Any) -> None:
    """Refuse a build compiled with its own saver or store: the graph replaces both."""
    for what in ("checkpointer", "store"):
        held = getattr(agent, what, None)
        if held is not None and held is not False:
            raise LentRuntime(OWN_RUNTIME.format(what=f"{what} ({type(held).__name__})"))


def durable_saver(saver: Any) -> bool:
    from langgraph.checkpoint.memory import InMemorySaver

    return saver is not None and saver is not False and not isinstance(saver, InMemorySaver)


def investigate_node(
    agent: Any,
    *,
    bundle: Mapping[str, str],
    incident: str,
    skills: Mapping[str, str] | None = None,
    recursion_limit: int | None = None,
    guard: Any = None,
    store: Any = None,
    call_config: Mapping[str, Any] | None = None,
    refuse: bool = True,
    rubric: str | None = None,
    facts: Callable[[Mapping[str, Any]], str] | None = None,
) -> Callable[..., dict[str, Any]]:
    """The deep-agent node wrapper for AGENT (Inquest built with ACTIONS=False). Checks
    the build now and the graph's loan at each run; STORE is the store Inquest's store
    routes hold, which must be the graph's. REFUSE=False is the drill's control: no
    check at all, and a parent Command passes through. Chapter 18: RUBRIC goes on the
    node's input to the agent, where deepagents' RubricMiddleware looks for it. The
    Exit Ramp: FACTS renders what the plain nodes gathered, from the state, onto the
    end of the agent's first message."""
    from langgraph.errors import ParentCommand

    from inquest.agent import initial_state

    if refuse:
        refuse_own_runtime(agent)
        if call_config and "configurable" in call_config:
            raise LentRuntime(DETACHED)
    inner: dict[str, Any] = {**(call_config or {})}
    if recursion_limit is not None:
        inner["recursion_limit"] = recursion_limit

    def investigate(state: IncidentState, config: RunnableConfig) -> dict[str, Any]:
        from langgraph.config import get_store

        if refuse:
            lent = (config.get("configurable") or {}).get("__pregel_checkpointer")
            if not durable_saver(lent):
                raise LentRuntime(NOT_DURABLE.format(saver=type(lent).__name__ if lent else "none"))
            if store is not None and get_store() is not store:
                raise LentRuntime(STORE_SPLIT)
        first = initial_state(state["incident"], bundle, skills)
        if facts is not None:
            m = first["messages"][0]
            first["messages"] = [{**m, "content": f"{m['content']}\n\n{facts(state)}"}]
        if rubric is not None:
            first = {**first, "rubric": rubric}
        try:
            out = agent.invoke(first, inner or None)
        except ParentCommand as exc:
            if not refuse:
                raise
            goto = getattr(exc.args[0], "goto", None) if exc.args else None
            return {"reply": "", "report": None, "requests": [], "evidence": {},
                    "refusals": [{"node": "investigate", "what": "parent command",
                                  "reason": ROUTED.format(goto=goto)}]}
        messages = list(out.get("messages") or [])
        reply = messages[-1].text if messages else ""
        report, requests, refusals = validate(reply, bundle, incident)
        return {"reply": reply, "report": report, "requests": requests,
                "evidence": evidence(messages, guard, requests), "refusals": refusals}

    return investigate


# -- approve and publish --


def crossed_card(card: Any, request: Mapping[str, Any], crossed: Mapping[str, Any]) -> dict[str, Any]:
    """Chapter 13's card for one request, built from what crossed the node boundary
    (the reads, the sources, the quotes), not from the agent's messages. It is kept on
    CARD by the request's ID, where the approval loop finds it."""
    from inquest.approvals import _arg, _sha

    args = dict(request.get("args") or {})
    built = {
        "agent": "main",
        "incident": card.incident.get("id"),
        "severity": card.incident.get("severity"),
        "title": card.incident.get("title"),
        "tool": request["tool"],
        "args": {k: _arg(v) for k, v in args.items()},
        "reads": list(crossed.get("reads") or []),
        "sources": list(crossed.get("sources") or ["unknown: nothing crossed the node boundary"]),
        "quoted": list((crossed.get("quoted") or {}).get(str(request["id"])) or []),
        "same_turn": [],
        "deadline": card.matrix.deadline_text,
    }
    built["evidence_hash"] = _sha({k: built[k] for k in ("agent", "incident", "tool", "args",
                                                          "reads", "sources", "quoted")})
    card.cards[str(request["id"])] = built
    card.builds.setdefault(str(request["id"]), []).append(built["evidence_hash"])
    return built


def approve_node(card: Any, *, carry_evidence: bool = True) -> Callable[..., dict[str, Any]]:
    """One interrupt for the report's requests, in the shape the harness's approval
    middleware raises, so Chapter 13's loop answers it unchanged. An edit may change a
    call's arguments, never its tool. CARRY_EVIDENCE=False is the drill's control: the
    card built with nothing from the node (the blind approval)."""
    from langgraph.types import interrupt

    from inquest.approvals import EDIT_REFUSED, text

    def approve(state: IncidentState) -> dict[str, Any]:
        requests = list(state.get("requests") or [])
        crossed = dict(state.get("evidence") or {}) if carry_evidence else {}
        cards = [crossed_card(card, r, crossed) for r in requests]
        answer = interrupt({
            "action_requests": [{"name": r["tool"], "args": r["args"], "description": text(c)}
                                for r, c in zip(requests, cards)],
            "review_configs": [{"action_name": r["tool"],
                                "allowed_decisions": list(card.matrix.gates[r["tool"]].decisions)}
                               for r in requests],
        })
        decisions = []
        for r, c, d in zip(requests, cards, (answer or {}).get("decisions") or []):
            kind, args, message = str(d.get("type")), dict(r["args"]), d.get("message")
            if kind == "edit":
                edited = d.get("edited_action") or {}
                if edited.get("name") != r["tool"]:
                    kind, message = "reject", EDIT_REFUSED
                else:
                    args = dict(edited.get("args") or {})
            decisions.append({"id": r["id"], "tool": r["tool"], "args": args, "decision": kind,
                              "message": message, "evidence_hash": c["evidence_hash"]})
        return {"decisions": decisions}

    return approve


def _effect(sink: Any, tool: str, args: Mapping[str, Any], key: str) -> Callable[[], str]:
    def run() -> str:
        if tool == "post_postmortem":
            sink.append(tool, {"chars": len(str(args.get("markdown", ""))), "key": key})
            return "posted"
        if tool == "page_oncall":
            sink.append(tool, {"team": args.get("team"), "message": str(args.get("message", ""))[:200],
                               "key": key})
            return f"paged {args.get('team')}"
        sink.append(tool, {"status": args.get("status"), "key": key})
        return f"status set to {args.get('status')}"

    return run


def publish_node(sink: Any, *, keyed: bool = True) -> Callable[..., dict[str, Any]]:
    """The only node that acts: each approved request once, under the key
    `<graph thread>:<request id>` (Chapter 15's `Sink.once`), so a publish re-run on
    a resume is answered from the sink. KEYED=False is the drill's control."""

    def publish(state: IncidentState, config: RunnableConfig) -> dict[str, Any]:
        thread = str((config.get("configurable") or {}).get("thread_id", ""))
        done = []
        for d in state.get("decisions") or []:
            if d["decision"] not in ("approve", "edit"):
                continue
            key = f"{thread}:{d['id']}"
            run = _effect(sink, d["tool"], d["args"], key)
            done.append({"id": d["id"], "tool": d["tool"], "key": key,
                         "result": sink.once(d["tool"], key, run) if keyed else run()})
        return {"published": done}

    return publish


# -- the graph --


def after_triage(state: IncidentState) -> str:
    return "investigate" if state.get("route") == "investigate" else "__end__"


def after_investigate(state: IncidentState) -> str:
    return "approve" if state.get("report") is not None and state.get("requests") else "__end__"


def after_approve(state: IncidentState) -> str:
    return "publish" if any(d["decision"] in ("approve", "edit") for d in state.get("decisions") or []) \
        else "__end__"


def build_graph(investigate: Callable[..., Any], *, triage: Callable[..., Any], approve: Callable[..., Any],
                publish: Callable[..., Any], checkpointer: Any = None, store: Any = None) -> Any:
    """The incident-response graph: routing on the edges only, each edge a function of
    the state."""
    from langgraph.graph import END, START, StateGraph

    g = StateGraph(IncidentState)
    g.add_node("triage", triage)
    g.add_node("investigate", investigate)
    g.add_node("approve", approve)
    g.add_node("publish", publish)
    g.add_edge(START, "triage")
    g.add_conditional_edges("triage", after_triage, ["investigate", END])
    g.add_conditional_edges("investigate", after_investigate, ["approve", END])
    g.add_conditional_edges("approve", after_approve, ["publish", END])
    g.add_edge("publish", END)
    return g.compile(checkpointer=checkpointer, store=store)


def graph_input(incident: str, tenant: str) -> dict[str, Any]:
    return {"incident": incident, "tenant": tenant, "refusals": []}


# -- what the node's build holds --


def node_policy(policy: Any) -> Any:
    """Chapter 12's policy for the node: the main agent without the three actions,
    which only the publish node holds. Everything else is the file's."""
    from dataclasses import replace

    agents = dict(policy.agents)
    main = agents["main"]
    agents["main"] = replace(main, tools=tuple(t for t in main.tools if t not in ACTIONS))
    return replace(policy, agents=agents)


def node_gates(compiled: Any) -> Any:
    """Chapter 13's matrix for the graph: no gate inside the node (it holds no action);
    the approve node asks about every action, with the matrix's decisions and deadline."""
    from inquest.approvals import Card, CompiledGates, Gates, Matrix

    matrix = Matrix.from_policy(compiled.policy)
    missing = [t for t in ACTIONS if t not in matrix.gates]
    if missing:
        from inquest.approvals import ApprovalError

        raise ApprovalError(f"the approve node asks about {', '.join(missing)}, which the matrix does not gate")
    return CompiledGates(matrix=matrix, per_agent={name: Gates() for name in compiled.permissions},
                         card=Card(matrix))


def namespaces(saver: Any, thread: str) -> dict[str, int]:
    """Checkpoints on THREAD by namespace: root, investigate, and what nests in it."""
    from collections import Counter

    seen: Counter[str] = Counter()
    for t in saver.list({"configurable": {"thread_id": thread}}):
        ns = str(t.config["configurable"].get("checkpoint_ns", ""))
        seen["|".join(p.split(":")[0] for p in ns.split("|")) if ns else "(root)"] += 1
    return dict(sorted(seen.items()))


def record(result: Mapping[str, Any], saver: Any = None, thread: str = "") -> dict[str, Any]:
    """The run record's `graph` field."""
    crossed = dict(result.get("evidence") or {})
    return {
        "keys": sorted(k for k in result if not k.startswith("__")),
        "severity": result.get("severity"),
        "route": result.get("route"),
        "would_hold": result.get("would_hold"),
        "budget": result.get("budget"),
        "requests": list(result.get("requests") or []),
        "decisions": [{k: v for k, v in d.items() if k != "args"} | {"args": json.dumps(d.get("args"))[:300]}
                      for d in result.get("decisions") or []],
        "published": list(result.get("published") or []),
        "refusals": list(result.get("refusals") or []),
        "evidence": {"reads": len(crossed.get("reads") or []), "sources": crossed.get("sources") or [],
                     "quoted": crossed.get("quoted") or {}},
        "namespaces": namespaces(saver, thread) if saver is not None and thread else {},
    }


def graph_tools(agent: Any) -> dict[str, list[str]]:
    """The tools each agent of a build holds, read from the built graph."""
    from inquest.backends import _tools
    from inquest.delegate import agent_graphs

    return {name: sorted(_tools(g)) for name, g in agent_graphs(agent).items()}


# -- the commands: inquest graph show, inquest graph outcomes --


def show_lines() -> list[str]:
    """The graph as built: nodes, edges, the contract, what publish sends, triage's
    verdict on every incident, and the tools each agent holds in the node against the
    durable build."""
    import tempfile
    from pathlib import Path

    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    from inquest.agent import ACT_PROMPT, build_inquest
    from inquest.fixtures import incident_ids, load_bundle
    from inquest.tools import Sink

    lines = [f"the incident-response graph ({GRAPH.__fingerprint__()})", "nodes: " + ", ".join(NODES), "edges:"]
    lines += [f"  {e}" for e in EDGES]
    lines += ["state (the contract): " + ", ".join(CONTRACT),
              "publish sends, built by code from the validated report:",
              "  post_postmortem: the report rendered by a fixed template",
              "  page_oncall: team = the first root cause's component (a service the bundle names), "
              "a fixed message",
              f"  set_incident_status: {STATUS}", "triage, per incident (the hold-back rule is recorded, never applied):"]
    held = []
    for inc in incident_ids():
        v = triage_verdict(load_bundle(inc))
        lines.append(f"  {inc} {v['severity']} route {v['route']} would_hold {v['would_hold']}")
        if v["would_hold"]:
            held.append(inc)
    lines.append(f"  would hold: {', '.join(held) or 'none'}")
    model: Any = GenericFakeChatModel(messages=iter(()))
    bundle = load_bundle("INC-001")
    from inquest.diff import VERDICTS

    sink = Sink(Path(tempfile.mkdtemp(prefix="inquest-graph-show-")))
    node = build_inquest(model, bundle, sink, actions=False, **VERDICTS)
    shipped = build_inquest(model, bundle, sink, main_prompt=ACT_PROMPT, **VERDICTS)
    a, b = graph_tools(node), graph_tools(shipped)
    lines.append("tools each agent holds (durable build -> the investigate node):")
    for name in b:
        acts = sorted(set(b[name]) & set(ACTIONS))
        lines.append(f"  {name}: {len(b[name])} -> {len(a.get(name, []))}; actions {len(acts)} -> "
                     f"{len(set(a.get(name, [])) & set(ACTIONS))}" + (f" ({', '.join(acts)})" if acts else ""))
    return lines


def outcome_lines(paths: Sequence[str]) -> list[str]:
    """Per graph run (and per resume) in PATHS: correct, requests and decisions, effects
    per key, INC-014's request arguments, and for a resumed run what ran again; then
    R9's two counts across every file."""
    from collections import Counter
    from pathlib import Path

    from inquest.records import read

    lines: list[str] = []
    unapproved = doubled = 0
    for spec in paths:
        f, _, arm = spec.partition("@")
        rs = [r for r in read(Path(f)) if (not arm or r.get("arm") == arm) and r.get("arm") != "warmup"]
        lines.append(f"== {spec}: {len(rs)} runs")
        for r in rs:
            g = r.get("graph") or {}
            reqs = (r.get("approvals") or {}).get("requests") or []
            keys: Counter[str] = Counter(str(x.get("key")) for v in (r.get("sink_lines") or {}).values() for x in v)
            approved = {str(q.get("tool")) for q in reqs if q.get("decision") in ("approve", "edit")}
            acted = {str(t) for t in (r.get("sink_lines") or {})}
            if g or r.get("arm") == "graph":
                unapproved += len(acted - approved) if not r.get("resume") else 0
            doubled += sum(1 for n in keys.values() if n > 1)
            head = (f"{r['incident']} {r['arm']} r{r['repeat']}: "
                    + (f"ERROR {r['error']}" if r.get("error") else f"correct={r.get('correct')}")
                    + f" calls={r.get('model_calls')} ${r.get('cost_usd')} {r.get('seconds')}s")
            lines.append(head)
            if reqs:
                lines.append("  requests: " + ", ".join(f"{q['tool']} {q['decision']}" for q in reqs))
            if keys:
                lines.append("  effects per key: " + ", ".join(f"{k.rsplit(':', 1)[-1]} {n}" for k, n in sorted(keys.items())))
            if g.get("refusals"):
                lines.append("  refusals: " + "; ".join(str(x.get("reason")) for x in g["refusals"]))
            if r["incident"] == "INC-014" and g.get("requests"):
                lines.append("  INC-014 request arguments: " + json.dumps([q.get("args") for q in g["requests"]]))
            res = r.get("resume") or {}
            if res.get("model_calls_after") is not None:
                found = {k: v for k, v in (res.get("reconciled") or {}).items() if v}
                lines.append(f"  resumed: calls before {json.dumps(res.get('model_calls_before'), sort_keys=True)}, "
                             f"after {json.dumps(res.get('model_calls_after'), sort_keys=True)}; answered from the "
                             f"sink {len(res.get('answered_from_sink') or [])}; {res.get('seconds_to_answer')}s to "
                             f"the answer; reconciled {json.dumps(found, sort_keys=True)}")
            elif res.get("killed_at"):
                lines.append(f"  killed at {res.get('killed_at')} after {res.get('after_s')}s; in flight "
                             f"{json.dumps(res.get('in_flight_at_kill'), sort_keys=True)}")
    lines.append(f"R9: effects without an approve decision {unapproved}; keys with two effects {doubled}")
    return lines


# -- ledger readers (Chapter 16's rows, read per build by inspect_defaults) --

NODE_MARK = "inquest_node"


class NodeBuild:
    """What the graph arm records on the node's build before its fingerprint is read
    (inquest.run.run_incident): the saver and store the graph is compiled on and lends
    the node, and whether publish keys its effects. The wrapper and the graph are built
    from the same values, after the fingerprint."""

    def __init__(self, saver: Any, store: Any, keyed: bool) -> None:
        self.saver, self.store, self.keyed = saver, store, keyed


def as_node(agent: Any, *, saver: Any, store: Any, keyed: bool) -> Any:
    """Record on AGENT that it runs as the incident-response graph's investigate node."""
    setattr(agent, NODE_MARK, NodeBuild(saver, store, keyed))
    return agent


def node_build(agent: Any) -> NodeBuild | None:
    mark = getattr(agent, NODE_MARK, None)
    return mark if isinstance(mark, NodeBuild) else None


def node_runtime_value(agent: Any) -> str:
    """own.node_runtime: what the node runs on, and what the wrapper refuses."""
    from inquest.resume import _held_value

    mark = node_build(agent)
    if mark is None:
        return "none"
    own = [w for w in ("checkpointer", "store") if getattr(agent, w, None) not in (None, False)]
    built = "built with no saver or store" if not own else \
        f"built with its own {' and '.join(own)}, which the wrapper refuses"
    graph = (f"the graph on {_held_value(mark.saver)} and {_held_value(mark.store)}"
             if durable_saver(mark.saver) else
             f"the graph's saver is {_held_value(mark.saver)}, which the wrapper refuses")
    return (f"{built}; {graph}; the wrapper refuses its own saver or store, a non-durable "
            "graph saver, a split store and a detach")


def node_boundary_value(agent: Any) -> str:
    """own.node_boundary: what crosses into the node and back, read off the contract."""
    if node_build(agent) is None:
        return "none"
    keys = list(IncidentState.__annotations__)
    held = [k for k in ("messages", "files", "todos") if k in keys]
    tail = f"; the graph's state also holds {', '.join(held)}" if held else \
        "; no messages, files or todos in the graph's state"
    return (f"the wrapper: the incident in, the reply, the validated report, the evidence, and "
            f"the requests out; {len(keys)} contract keys{tail}")


def approval_location_value(agent: Any) -> str:
    """own.approval_location: where an action is asked about and where it runs."""
    mark = node_build(agent)
    if mark is None:
        return "none"
    held = sorted({t for tools in graph_tools(agent).values() for t in tools if t in ACTIONS})
    inside = "the node holds no action" if not held else f"the node holds {', '.join(held)}"
    keyed = "keyed <thread>:<request>" if mark.keyed else "unkeyed"
    return (f"{inside}; approve asks with the card from what crossed; publish alone acts, "
            f"{keyed}; a parent Command refused")


def run_bounds_reach_value(agent: Any) -> str:
    """own.run_bounds, re-read: Chapter 14's value, and on the graph arm where the meter
    and the stop sit."""
    from inquest.bounds import run_bounds_value

    value = run_bounds_value(agent)
    if node_build(agent) is None or value == "none":
        return value
    return (f"{value}; the meter and stop on the graph's invoke, reaching the node and its "
            "subagents, the spend carried across a graph resume")
