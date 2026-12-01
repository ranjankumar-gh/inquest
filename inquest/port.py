"""The Exit Ramp: the fixed errand ported out of the deep agent into plain nodes.

Scorecard 3's records show work the deep agent does the same way on every run: it
reads the bundle's four top files, then hands the deploy history and the metrics to
two specialists that re-read what it read and summarise data a function returns. The
port moves that work into two plain nodes of Chapter 16's graph, `history` and
`metrics`, between `triage` and `investigate`. They run side by side, investigate waits
for both, and neither holds a model, a tool loop or a write.

- `history_facts`, `metrics_facts`: the facts, read by code. `deploys.json` and
  `changes.json` verbatim; one `query_metrics` summary per series in the bundle, the
  metrics specialist's own tool called as a function. No ranking, no gap computed.
- `facts_message`: the facts under one heading, appended to the agent's first message.
- `PORTED`: the graph as the fingerprint names it. Inquest is built with one declared
  specialist, log-analyst; the delegation sentence names it alone; the main agent keeps
  the graph build's tools, every file tool included. One declared variable on the graph
  arm: the arm `ported` (inquest.diff.ARMS).
- `gathered`: what crossed into the agent's first message, kept on the run record for
  the path links (inquest.trajectory).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from typing import Any, Callable, Mapping, Sequence

from inquest.graph import ACTIONS, CONTRACT, STATUS, GraphSpec, IncidentState

SPECIALISTS = ("log-analyst",)
# The sentence of MAIN_PROMPT the port changes, and what it becomes.
PORT_SENTENCE = "Delegate log reading to log-analyst. "
HEADING = "Gathered by the graph from the bundle:"
HISTORY = ("deploys.json", "changes.json")
NODES = ("triage", "history", "metrics", "investigate", "approve", "publish")
EDGES = (
    "START -> triage",
    "triage -> history and metrics if route is investigate, else END",
    "history, metrics -> investigate (it waits for both)",
    "investigate -> approve if the report parsed and requests an action, else END",
    "approve -> publish if any request is approved or edited, else END",
    "publish -> END",
)
PORT_CONTRACT = (*CONTRACT, "history", "metrics")

Facts = Callable[[Mapping[str, str]], list[dict[str, str]]]


class PortedState(IncidentState, total=False):
    """Chapter 16's contract and the facts the plain nodes gathered, under keys."""

    history: list[dict[str, str]]
    metrics: list[dict[str, str]]


# -- the facts, read by code --


def history_facts(bundle: Mapping[str, str]) -> list[dict[str, str]]:
    """deploys.json and changes.json, every row, as the bundle holds them."""
    return [{"file": f, "text": bundle.get(f, "[]")} for f in HISTORY]


def series(bundle: Mapping[str, str]) -> list[tuple[str, str]]:
    """Every (metric, service) series in the bundle, files in name order, services in
    the order they first appear."""
    out: list[tuple[str, str]] = []
    for path in sorted(p for p in bundle if p.startswith("metrics/") and p.endswith(".csv")):
        metric = path[len("metrics/"):-len(".csv")]
        for row in csv.DictReader(io.StringIO(bundle[path])):
            if (metric, row["service"]) not in out:
                out.append((metric, row["service"]))
    return out


def metrics_facts(bundle: Mapping[str, str]) -> list[dict[str, str]]:
    """One query_metrics summary per series: the metrics specialist's tool, called as a
    function, with no model to choose the call."""
    from inquest.tools import read_tools

    query = read_tools(bundle)["query_metrics"]
    return [{"file": f"metrics/{m}.csv", "service": s,
             "text": str(query.invoke({"service": s, "metric": m}))} for m, s in series(bundle)]


def history_node(bundle: Mapping[str, str], facts: Facts = history_facts) -> Callable[..., dict[str, Any]]:
    def history(state: PortedState) -> dict[str, Any]:
        return {"history": facts(bundle)}

    return history


def metrics_node(bundle: Mapping[str, str], facts: Facts = metrics_facts) -> Callable[..., dict[str, Any]]:
    def metrics(state: PortedState) -> dict[str, Any]:
        return {"metrics": facts(bundle)}

    return metrics


def facts_message(state: Mapping[str, Any]) -> str:
    """The facts under one heading, for the end of the agent's first message."""
    lines = [HEADING]
    for e in state.get("history") or []:
        lines += [f"/incident/{e['file']}:", e["text"]]
    for e in state.get("metrics") or []:
        lines.append(f"query_metrics {e['service']} {e['file'][len('metrics/'):-len('.csv')]}: {e['text']}")
    return "\n".join(lines)


def gathered(state: Mapping[str, Any]) -> list[dict[str, str]]:
    """What crossed into the first message, by the node that gathered it."""
    return ([{"by": "history", **e} for e in state.get("history") or []]
            + [{"by": "metrics", **e} for e in state.get("metrics") or []])


# -- the graph --


def port_prompt() -> str:
    """MAIN_PROMPT with its delegation sentence naming log-analyst alone."""
    from inquest.agent import MAIN_PROMPT
    from inquest.delegate import DELEGATION_SENTENCE

    if DELEGATION_SENTENCE not in MAIN_PROMPT:
        raise ValueError(f"MAIN_PROMPT no longer holds {DELEGATION_SENTENCE!r}")
    return MAIN_PROMPT.replace(DELEGATION_SENTENCE, PORT_SENTENCE)


class PortSpec(GraphSpec):
    """The ported graph as the fingerprint names it: Chapter 16's spec, the two plain
    nodes, the prompt and the specialists declared, hashed. HISTORY and METRICS are the
    nodes' facts (the drill's control passes a weaker one)."""

    ported = True

    def __init__(self, history: Facts = history_facts, metrics: Facts = metrics_facts,
                 specialists: Sequence[str] = SPECIALISTS) -> None:
        self.history, self.metrics, self.specialists = history, metrics, tuple(specialists)

    @property
    def prompt(self) -> str:
        return port_prompt()

    def __fingerprint__(self) -> str:
        blob = json.dumps([NODES, EDGES, PORT_CONTRACT, ACTIONS, STATUS, self.prompt, self.specialists,
                           self.history.__name__, self.metrics.__name__]).encode("utf-8")
        return "ported:" + hashlib.sha256(blob).hexdigest()[:12]


PORTED = PortSpec()


def after_triage(state: PortedState) -> list[str] | str:
    return ["history", "metrics"] if state.get("route") == "investigate" else "__end__"


def build_ported(investigate: Callable[..., Any], *, triage: Callable[..., Any], history: Callable[..., Any],
                 metrics: Callable[..., Any], approve: Callable[..., Any], publish: Callable[..., Any],
                 checkpointer: Any = None, store: Any = None) -> Any:
    """Chapter 16's graph with the two plain nodes between triage and investigate:
    both start after triage, and investigate waits for both (a join on two edges)."""
    from langgraph.graph import END, START, StateGraph

    from inquest.graph import after_approve, after_investigate

    g = StateGraph(PortedState)
    g.add_node("triage", triage)
    g.add_node("history", history)
    g.add_node("metrics", metrics)
    # The node function reads the contract it was written for; it is given the facts too.
    g.add_node("investigate", investigate, input_schema=PortedState)
    g.add_node("approve", approve)
    g.add_node("publish", publish)
    g.add_edge(START, "triage")
    g.add_conditional_edges("triage", after_triage, ["history", "metrics", END])
    g.add_edge(["history", "metrics"], "investigate")
    g.add_conditional_edges("investigate", after_investigate, ["approve", END])
    g.add_conditional_edges("approve", after_approve, ["publish", END])
    g.add_edge("publish", END)
    return g.compile(checkpointer=checkpointer, store=store)


# -- the command: inquest graph show --arm ported --


def show_lines() -> list[str]:
    """The ported graph as built: nodes, edges, the contract, the sentence that changed,
    the facts each incident's first message carries, and each agent's tools against
    the graph build."""
    import tempfile
    from pathlib import Path

    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    from inquest.agent import build_inquest
    from inquest.delegate import DELEGATION_SENTENCE
    from inquest.diff import VERDICTS
    from inquest.fixtures import incident_ids, load_bundle
    from inquest.graph import graph_tools
    from inquest.tools import Sink

    lines = [f"the ported graph ({PORTED.__fingerprint__()})", "nodes: " + ", ".join(NODES), "edges:"]
    lines += [f"  {e}" for e in EDGES]
    lines += ["state (the contract): " + ", ".join(PORT_CONTRACT),
              "specialists declared: " + ", ".join(PORTED.specialists),
              "the delegation sentence:",
              f"  graph:  {DELEGATION_SENTENCE.strip()!r}",
              f"  ported: {PORT_SENTENCE.strip()!r}",
              "facts in the first message, per incident (history rows, metric series, characters):"]
    sizes = []
    for inc in incident_ids():
        one = load_bundle(inc)
        state = {"history": history_facts(one), "metrics": metrics_facts(one)}
        rows = sum(len(json.loads(e["text"])) for e in state["history"])
        text = facts_message(state)
        sizes.append(len(text))
        lines.append(f"  {inc} rows {rows} series {len(state['metrics'])} chars {len(text)}")
    lines.append(f"  largest {max(sizes)} chars, median {sorted(sizes)[len(sizes) // 2]}")
    model: Any = GenericFakeChatModel(messages=iter(()))
    bundle = load_bundle("INC-001")
    sink = Sink(Path(tempfile.mkdtemp(prefix="inquest-port-show-")))
    a = graph_tools(build_inquest(model, bundle, sink, actions=False, **VERDICTS))
    b = graph_tools(build_inquest(model, bundle, sink, actions=False, main_prompt=PORTED.prompt,
                                  specialists=PORTED.specialists, **VERDICTS))
    lines.append("tools each agent holds (the graph build -> the ported build):")
    for name in a:
        if name in b:
            same = "the same" if a[name] == b[name] else f"{', '.join(b[name])}"
            lines.append(f"  {name}: {len(a[name])} -> {len(b[name])}, {same}")
        else:
            lines.append(f"  {name}: {len(a[name])} -> not declared")
    return lines


__all__ = ["EDGES", "HEADING", "NODES", "PORTED", "PORT_CONTRACT", "PORT_SENTENCE", "PortSpec", "PortedState",
           "SPECIALISTS", "build_ported", "facts_message", "gathered", "history_facts", "history_node",
           "metrics_facts", "metrics_node", "port_prompt", "series", "show_lines"]
