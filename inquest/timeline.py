"""Chapter 17: the run timeline. One JSON line per thing that happened in a graph run,
written while the run is in flight, keyed to the run, the agent, the `task` call and
the ledger row that governs it, priced by the run's meter, carried across a kill.

- `Timeline`: one callback handler on the graph's invoke, beside the meter and the
  journal (Chapters 14 and 15). It reads what the callbacks carry, never the token
  stream, so watching adds no variable to the run. Each line is appended and flushed
  under the file's lock, so a kill keeps every line written before it; the next
  process on the thread marks what was open at the kill and appends its own attempt.
- `ROWS`: the rule table, an ordered list of (event match, ledger row), checked against
  `ledger.yml` when it is loaded. An event no rule matches is `unattributed`, counted
  and never guessed.
- `show_lines`, `reconcile_lines`: the viewer and the check against the run records.
- `spans`, `export`: the timeline as OpenTelemetry spans (the `otel` group), one trace
  per run across its kill and resume.

An event carries no bodies: tool names, argument keys and sizes, output sizes and a
hash, the approval card's evidence hash. A hostile line in a tool result never reaches
the file, the viewer or a sink.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

from inquest.records import GRADER, GRADER_MARK

SCHEMA = 1
LEDGER = Path(__file__).resolve().parents[1] / "ledger.yml"
NODES = ("triage", "investigate", "approve", "publish")
UNATTRIBUTED = "unattributed"
# The routes a path argument is classified by; the path itself is not kept.
ROUTES = ("/incident/", "/skills/", "/memories/", "/large_tool_results/", "/conversation_history/",
          "/artifacts/")
ENDED = ("ended", "error", "interrupted", "killed")
STALE = "rule table names {rows}, which ledger.yml does not hold; the timeline is not started"
KILLED = "the process ended without closing the run"


# -- the rule table --


@dataclass(frozen=True)
class Rule:
    """An event matches when every field set here equals the event's (NAME and FLAG
    may list alternatives with |; AGENT is main, sub, or any)."""

    row: str
    kind: str
    agent: str = ""
    name: str = ""
    route: str = ""
    flag: str = ""

    def matches(self, event: Mapping[str, Any]) -> bool:
        if event.get("kind") != self.kind:
            return False
        if self.agent == "main" and event.get("agent") != "main":
            return False
        if self.agent == "sub" and event.get("agent") in (None, "main"):
            return False
        if self.name and str(event.get("name")) not in self.name.split("|"):
            return False
        if self.route and event.get("route") != self.route:
            return False
        flags = set(event.get("flags") or ())
        return not self.flag or bool(flags & set(self.flag.split("|")))


ROWS: tuple[Rule, ...] = (
    # Chapter 18: the rubric grader's calls carry main's agent name; the flag keys them.
    Rule("own.rubric_grader", "model", flag="rubric_grader"),
    Rule("delegate.subagent_model", "model", agent="sub"),
    Rule("delegate.general_purpose_subagent", "task", name="general-purpose"),
    Rule("own.subagent_budget", "task"),
    Rule("context.read_page", "tool", flag="clipped"),
    Rule("context.offload_threshold", "tool", flag="offloaded"),
    Rule("remember.skills_loading", "tool", name="read_file", route="/skills/"),
    Rule("remember.memory_writes", "tool", name="write_file|edit_file",
         route="/memories/"),
    Rule("act.execute_visible", "tool", name="execute"),
    Rule("act.registered_tools", "tool"),
    Rule("act.approval_gates", "approval"),
    Rule("own.replay_effects", "effect"),
    Rule("own.run_bounds", "stop"),
    Rule("own.resume_reconcile", "kill"),
    Rule("own.resume_reconcile", "resume"),
    Rule("own.node_runtime", "node"),
)


class StaleRule(ValueError):
    """A rule names a ledger row the ledger does not hold."""


def ledger_ids(path: Path = LEDGER) -> set[str]:
    import yaml

    return {str(r["id"]) for r in yaml.safe_load(path.read_text(encoding="utf-8")) or []}


def check_rows(rules: Sequence[Rule] = ROWS, ledger: Path = LEDGER) -> tuple[Rule, ...]:
    """The rule table, refused if any rule names a row the ledger lacks."""
    ids = ledger_ids(ledger)
    missing = sorted({r.row for r in rules if r.row not in ids})
    if missing:
        raise StaleRule(STALE.format(rows=", ".join(missing)))
    return tuple(rules)


def row_for(event: Mapping[str, Any], rules: Sequence[Rule] = ROWS) -> str:
    return next((r.row for r in rules if r.matches(event)), UNATTRIBUTED)


# -- reading a timeline --


def timeline_path(directory: Path, thread: str) -> Path:
    from inquest.canary import slug

    return directory / f"{slug(thread)}.jsonl"


def read(path: Path) -> list[dict[str, Any]]:
    """Every whole line; a line the kill cut in half is not an event."""
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(dict(json.loads(line)))
        except ValueError:
            continue
    return out


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]


def _route(inputs: Mapping[str, Any] | None) -> str | None:
    for key in ("file_path", "path"):
        value = str((inputs or {}).get(key) or "")
        if value:
            return next((r for r in ROUTES if value.startswith(r)), "other")
    return None


def _node(metadata: Mapping[str, Any] | None) -> str | None:
    ns = str((metadata or {}).get("checkpoint_ns") or (metadata or {}).get("langgraph_checkpoint_ns") or "")
    head = ns.split("|")[0].split(":")[0]
    return head if head in NODES else None


# -- the recorder --


class Timeline(BaseCallbackHandler):
    """The run timeline's recorder: one handler on the graph's invoke. It never streams,
    prices each model call with the meter's rate and cost function (one price), and
    appends one line per event, so the file is the run's history, not its last state."""

    run_inline = True

    def __init__(self, path: Path, run: str, *, meter: Any = None, journal: Any = None, sink: Any = None,
                 kill: str | None = None, rules: Sequence[Rule] = ROWS,
                 clock: Callable[[], float] = time.time) -> None:
        super().__init__()
        self.rules = check_rows(rules)
        self.path, self.run, self.meter, self.sink, self.clock = path, run, meter, sink, clock
        self._lock = threading.RLock()
        self.up: dict[UUID, UUID | None] = {}
        self.kept: set[UUID] = set()
        self.open: dict[UUID, dict[str, Any]] = {}
        self.nodes: dict[UUID, str] = {}
        self.stopped = False
        self.written = 0
        prior = read(path)
        self.seq = max((int(e.get("seq", 0)) for e in prior), default=0)
        self.attempt = max((int(e.get("attempt", 0)) for e in prior), default=0) + 1
        first = next((e for e in prior if e.get("at") is not None), None)
        self.at0 = float(first["at"]) if first else self.clock()
        self.effects = {str(e.get("key")) for e in prior if e.get("kind") == "effect"}
        if prior:
            self._after_kill(prior, kill)
        self._emit({"kind": "run", "status": "started", "id": f"run:{self.attempt}",
                    **({"at": round(self.at0, 3)} if not prior else {})})
        if journal is not None:
            self._watch_requests(journal)

    # -- writing --

    def _emit(self, fields: Mapping[str, Any], *, t: float | None = None, attempt: int | None = None) -> None:
        from inquest.tools import append_line

        with self._lock:
            self.seq += 1
            event: dict[str, Any] = {
                "v": SCHEMA, "run": self.run, "attempt": attempt or self.attempt, "seq": self.seq,
                "t": round(self.clock() - self.at0, 3) if t is None else t,
                "kind": fields["kind"], "status": fields.get("status"), "id": fields.get("id"),
                "parent": fields.get("parent"), "agent": fields.get("agent"), "task": fields.get("task"),
                "node": fields.get("node"), "name": fields.get("name"),
            }
            extra = {k: v for k, v in fields.items() if k not in event}
            event["row"] = None if fields["kind"] == "run" else row_for({**event, **extra}, self.rules)
            event.update(extra)
            append_line(self.path, json.dumps(event, default=str))
            self.written += 1

    def _parent(self, run_id: UUID | None) -> str | None:
        seen = 0
        while run_id is not None and seen < 10_000:
            if run_id in self.kept:
                return str(run_id)
            run_id = self.up.get(run_id)
            seen += 1
        return None

    def _start(self, run_id: UUID, parent: UUID | None, fields: dict[str, Any]) -> None:
        with self._lock:
            self.up[run_id] = parent
            base = {**fields, "id": str(run_id), "parent": self._parent(parent)}
            self.kept.add(run_id)
            self.open[run_id] = base
            self._emit({**base, "status": "started"})

    def _end(self, run_id: UUID, status: str, extra: Mapping[str, Any]) -> None:
        with self._lock:
            base = self.open.pop(run_id, None)
            if base is None:
                return
            fields = {**{k: v for k, v in base.items() if k in ("kind", "id", "parent", "agent", "task", "node",
                                                               "name", "route", "call", "flags")},
                      **extra, "status": status}
            if self.stopped:
                fields["flags"] = sorted({*fields.get("flags", ()), "after_stop"})
            self._emit(fields)

    def _stop_check(self) -> None:
        stop = getattr(self.meter, "stop", None)
        if stop is None or stop.reason is None or self.stopped:
            return
        with self._lock:
            if self.stopped:
                return
            self._emit({"kind": "stop", "status": "pulled", "id": "stop", "name": stop.bound,
                        "reason": stop.reason,
                        "pulled_s": None if stop.pulled_at is None else round(stop.pulled_at - stop.started, 3)})
            self.stopped = True

    # -- the kill and the resume --

    def _after_kill(self, prior: list[dict[str, Any]], kill: str | None) -> None:
        last = max(int(e.get("attempt", 1)) for e in prior)
        mine = [e for e in prior if int(e.get("attempt", 1)) == last]
        closed = any(e["kind"] == "run" and e.get("status") in ("answered", "error", "stopped") for e in mine)
        raw = self.path.read_bytes()
        torn = 0 if not raw or raw.endswith(b"\n") else 1
        if torn:
            from inquest.tools import append_line

            append_line(self.path, "")  # ends the line the kill cut, which `read` skips
        t_last = max((float(e.get("t", 0.0)) for e in mine), default=0.0)
        if not closed:
            started: dict[str, dict[str, Any]] = {}
            for e in mine:
                if e.get("status") == "started" and e["kind"] != "run":
                    started[str(e["id"])] = e
                elif e.get("status") in ENDED:
                    started.pop(str(e.get("id")), None)
            self._emit({"kind": "kill", "status": "killed", "id": f"kill:{last}",
                        "reason": kill or KILLED,
                        "open": dict(Counter(e["kind"] for e in started.values())),
                        "torn": torn},
                       t=t_last, attempt=last)
            for e in started.values():
                self._emit({k: e.get(k) for k in ("kind", "id", "parent", "agent", "task", "node", "name",
                                                  "route", "call")} | {"status": "killed"},
                           t=t_last, attempt=last)
        self._emit({"kind": "resume", "status": "started", "id": f"resume:{self.attempt}",
                    "after": last})

    # -- approvals and effects, outside the callbacks --

    def _watch_requests(self, journal: Any) -> None:
        """Chapter 15's durable loop journals each approval request before it is asked
        and again with its answer: the timeline writes both, with the card's hash."""
        inner = journal.request

        def request(entry: Mapping[str, Any]) -> None:
            inner(entry)
            self.approval(entry)

        setattr(journal, "request", request)

    def approval(self, entry: Mapping[str, Any]) -> None:
        ident = f"approval:{_digest(str(entry.get('key')))}"
        if entry.get("answer") is None:
            self._emit({"kind": "approval", "status": "started", "id": ident, "name": entry.get("tool"),
                        "node": "approve", "hash": entry.get("hash"), "severity": entry.get("severity")})
        else:
            self._emit({"kind": "approval", "status": "ended", "id": ident, "name": entry.get("tool"),
                        "node": "approve", "hash": entry.get("hash"), "decision": entry.get("answer")})

    def _new_effects(self) -> None:
        if self.sink is None:
            return
        for action, lines in sorted(self.sink.lines().items()):
            for line in lines:
                text = json.dumps(line, sort_keys=True, default=str)
                key = str(line.get("key") or _digest(text))
                if key in self.effects:
                    continue
                self.effects.add(key)
                self._emit({"kind": "effect", "status": "ended", "id": f"effect:{_digest(key)}",
                            "node": "publish", "name": action, "key": key, "size": len(text),
                            "sha256": _digest(text)})

    # -- the callbacks --

    def on_chain_start(self, serialized: Any, inputs: Any, *, run_id: UUID, parent_run_id: UUID | None = None,
                       metadata: dict[str, Any] | None = None, **kwargs: Any) -> None:
        self._stop_check()
        md = metadata or {}
        name = kwargs.get("name")
        if name in NODES and md.get("langgraph_node") == name and "|" not in str(md.get("checkpoint_ns", "")):
            self.nodes[run_id] = str(name)
            self._start(run_id, parent_run_id, {"kind": "node", "node": name, "name": name})
        else:
            with self._lock:
                self.up[run_id] = parent_run_id

    def _chain_done(self, run_id: UUID, status: str, extra: Mapping[str, Any]) -> None:
        self._stop_check()
        node = self.nodes.pop(run_id, None)
        if node is None:
            return
        if node == "publish":
            self._new_effects()
        self._end(run_id, status, extra)

    def on_chain_end(self, outputs: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._chain_done(run_id, "ended", {})

    def on_chain_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        interrupted = type(error).__name__ in ("GraphInterrupt", "NodeInterrupt")
        self._chain_done(run_id, "interrupted" if interrupted else "error",
                         {} if interrupted else {"error": type(error).__name__})

    def on_chat_model_start(self, serialized: Any, messages: Any, *, run_id: UUID,
                            parent_run_id: UUID | None = None, metadata: dict[str, Any] | None = None,
                            **kwargs: Any) -> None:
        self._stop_check()
        md = metadata or {}
        held = getattr(self.meter, "reserved", {}).get(run_id)
        self._start(run_id, parent_run_id, {
            "kind": "model", "agent": md.get("lc_agent_name") or "main",
            "task": md.get("lc_subagent_tool_call_id"), "node": _node(md),
            "name": str(md.get("ls_model_name") or (kwargs.get("invocation_params") or {}).get("model") or ""),
            **({"reserved_usd": float(held[1])} if held else {}),
            # Chapter 18: the rubric grader's calls carry the caller's agent name; flagged.
            **({"flags": [GRADER]} if GRADER_MARK in md else {}),
        })

    def _price(self, response: Any) -> dict[str, Any]:
        from inquest.bounds import _usage
        from inquest.records import _call_cost

        prompt, out, cache_read, cache_write = _usage(response)
        fields: dict[str, Any] = {"tokens": {"in": prompt, "out": out,
                                             "cache_read": cache_read,
                                             "cache_write": cache_write}}
        if self.meter is not None:
            # Unrounded, as the meter adds it, so the sums agree to the last digit.
            fields["usd"] = _call_cost(self.meter.rate, prompt, out,
                                       cache_read, cache_write)
            limit = self.meter.bounds.run.dollars
            if limit is not None:
                fields["budget_left_usd"] = round(
                    float(limit) - float(self.meter.dollars), 6)
        calls = [tc.get("name") for gs in response.generations for g in gs
                 for tc in (getattr(getattr(g, "message", None), "tool_calls", None) or [])]
        if calls:
            fields["calls"] = dict(Counter(str(c) for c in calls))
        return fields

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._stop_check()
        self._end(run_id, "ended", self._price(response))

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._stop_check()
        held = self.open.get(run_id, {}).get("reserved_usd")
        # A call that did not return is charged at its reservation, as the meter does.
        self._end(run_id, "error", {"error": type(error).__name__,
                                    **({"usd": held} if held is not None and self.meter is not None else {})})

    def on_tool_start(self, serialized: Any, input_str: str, *, run_id: UUID, parent_run_id: UUID | None = None,
                      metadata: dict[str, Any] | None = None, inputs: dict[str, Any] | None = None,
                      **kwargs: Any) -> None:
        self._stop_check()
        md = metadata or {}
        name = str((serialized or {}).get("name", ""))
        call = kwargs.get("tool_call_id")
        args = {str(k): len(str(v)) for k, v in sorted((inputs or {}).items())}
        if name == "task":
            fields: dict[str, Any] = {"kind": "task", "agent": md.get("lc_agent_name") or "main",
                                      "task": call, "node": _node(md),
                                      "name": str((inputs or {}).get("subagent_type", "")), "call": call}
        else:
            fields = {"kind": "tool", "agent": md.get("lc_agent_name") or "main",
                      "task": md.get("lc_subagent_tool_call_id"), "node": _node(md), "name": name,
                      "call": call, "route": _route(inputs)}
        self._start(run_id, parent_run_id, {**fields, "args": args, "size": len(input_str or "")})

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        from inquest.records import CLIP_MARK

        self._stop_check()
        text = str(getattr(output, "content", output))
        flags = []
        if CLIP_MARK in text:
            flags.append("clipped")
        if "/large_tool_results/" in text:
            flags.append("offloaded")
        status = "error" if getattr(output, "status", "success") == "error" else "ended"
        self._end(run_id, status, {"size": len(text), "sha256": _digest(text),
                                   **({"flags": flags} if flags else {})})

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._stop_check()
        self._end(run_id, "error", {"error": type(error).__name__})

    # -- the end of a process's attempt --

    def close(self, error: str | None = None) -> dict[str, Any]:
        """The attempt's last line: how the run ended in this process. A killed process
        never writes it, which is how the next one knows."""
        self._stop_check()
        stop = getattr(self.meter, "stop", None)
        status = "stopped" if stop is not None and stop.reason is not None else "error" if error else "answered"
        self._emit({"kind": "run", "status": status, "id": f"run:{self.attempt}",
                    **({"error": error[:120]} if error else {})})
        return {"path": self.path.as_posix(), "attempt": self.attempt, "events": self.written,
                "bytes": self.path.stat().st_size if self.path.is_file() else 0}


# -- items: a started event joined to its end --


@dataclass
class Item:
    id: str
    kind: str
    start: dict[str, Any]
    end: dict[str, Any] | None = None

    @property
    def status(self) -> str:
        return str((self.end or self.start).get("status"))

    def get(self, key: str) -> Any:
        if self.end is not None and self.end.get(key) is not None:
            return self.end.get(key)
        return self.start.get(key)


def items(events: Iterable[Mapping[str, Any]]) -> dict[str, Item]:
    """Every started thing with its last end, in start order; point events (an effect,
    the stop, the kill) are items that start and end on one line."""
    out: dict[str, Item] = {}
    latest: dict[str, str] = {}
    for e in events:
        ident = str(e.get("id"))
        started = e.get("status") == "started"
        if started or ident not in latest:
            key = f"{ident}@{e.get('attempt')}"
            if key in out:
                key = f"{key}#{e.get('seq')}"
            out[key] = Item(ident, str(e["kind"]), dict(e), None if started else dict(e))
            latest[ident] = key
        else:
            out[latest[ident]].end = dict(e)
    return out


def summary(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts, spend and attribution for one timeline: what the viewer's footer and the
    reconciliation print, with no times."""
    its = items(events)
    models = [i for i in its.values() if i.kind == "model"]
    priced = [e for e in events if e["kind"] == "model" and e.get("usd") is not None and e.get("status") != "started"]
    usd = sum(float(e["usd"]) for e in priced)
    by_row: dict[str, float] = defaultdict(float)
    by_agent: dict[str, float] = defaultdict(float)
    by_task: dict[str, float] = defaultdict(float)
    for e in priced:
        by_row[str(e.get("row"))] += float(e["usd"])
        by_agent[str(e.get("agent"))] += float(e["usd"])
        if e.get("task"):
            by_task[f"{e['task']} {e.get('agent')}"] += float(e["usd"])
    keyed = [i for i in its.values() if i.kind != "run"]
    unattributed = [i for i in keyed if i.get("row") == UNATTRIBUTED]
    seqs = [int(e["seq"]) for e in events]
    return {
        "events": len(events),
        "kinds": dict(Counter(str(e["kind"]) for e in events)),
        "attempts": sorted({int(e["attempt"]) for e in events}),
        "seq_continuous": seqs == list(range(1, len(seqs) + 1)),
        "model_calls": len(models),
        "model_ended": sum(1 for i in models if i.status in ("ended", "error")),
        "model_killed": sum(1 for i in models if i.status == "killed"),
        "tasks": sum(1 for i in its.values() if i.kind == "task"),
        "usd": usd,
        "by_row": dict(sorted(by_row.items())),
        "by_agent": dict(sorted(by_agent.items())),
        "by_task": dict(sorted(by_task.items())),
        "items": len(keyed),
        "unattributed": len(unattributed),
        "unattributed_usd": sum(float(e["usd"]) for e in priced if e.get("row") == UNATTRIBUTED),
        "no_agent": sum(1 for i in models if not i.get("agent")),
        "sub_no_task": sum(1 for i in models if i.get("agent") != "main" and not i.get("task")),
        "after_stop": sum(1 for e in events if "after_stop" in (e.get("flags") or ())),
    }


# -- the viewer --


def _dur(item: Item) -> str:
    t0 = float(item.start.get("t", 0.0))
    if item.end is None:
        return f"{t0:7.2f}s  open"
    return f"{t0:7.2f}s +{float(item.end.get('t', t0)) - t0:5.2f}s"


def _line(item: Item) -> str:
    k = item.kind
    if k == "model":
        tok = item.get("tokens") or {}
        usd = item.get("usd")
        calls = item.get("calls") or {}
        what = ", ".join(f"{n} x{c}" if c > 1 else str(n) for n, c in calls.items()) or "reply"
        return (f"model {item.get('agent')}  {item.status}  in {int(tok.get('in', 0)):,} out "
                f"{int(tok.get('out', 0)):,}  " + (f"${float(usd):.6f}  " if usd is not None else "") + f"-> {what}")
    if k == "task":
        return f"task {item.get('task')} -> {item.get('name')}  {item.status}"
    if k == "tool":
        route = f" {item.get('route')}" if item.get("route") else ""
        flags = f" [{', '.join(item.get('flags'))}]" if item.get("flags") else ""
        return f"tool {item.get('name')}{route}  {item.status}  out {int(item.get('size') or 0):,} chars{flags}"
    if k == "node":
        return f"node {item.get('name')}  {item.status}"
    if k == "approval":
        return f"approval {item.get('name')}  {item.get('decision') or item.status}  card {item.get('hash')}"
    if k == "effect":
        return f"effect {item.get('name')}  key {item.get('key')}"
    if k == "stop":
        return f"STOP {item.get('reason')}"
    if k == "kill":
        return f"KILL {item.get('reason')}; open at the kill: {json.dumps(item.get('open') or {}, sort_keys=True)}"
    if k == "resume":
        return f"RESUME attempt {item.start.get('attempt')} after attempt {item.get('after')}"
    return f"run attempt {item.start.get('attempt')}  {item.status}"


def show_lines(events: Sequence[Mapping[str, Any]], *, times: bool = True) -> list[str]:
    """The tree: the graph's nodes, under each node main's calls and each `task` call
    with its specialist's calls, the approvals, effects, stop, kill and resume; then
    spend by agent, by `task` call and by ledger row, and the unattributed share."""
    if not events:
        return ["(no events)"]
    its = items(events)
    idents = {item.id for item in its.values()}
    kids: dict[str | None, list[Item]] = defaultdict(list)
    for item in its.values():
        parent = item.start.get("parent")
        kids[parent if parent in idents else None].append(item)
    s = summary(events)
    lines = [f"timeline {events[0]['run']}: attempts {len(s['attempts'])}, events {s['events']}, "
             f"seq {'1-' + str(s['events']) + ' continuous' if s['seq_continuous'] else 'BROKEN'}"]

    def walk(parent: str | None, depth: int) -> None:
        for item in sorted(kids.get(parent, []), key=lambda i: int(i.start["seq"])):
            when = f"{_dur(item)}  " if times else ""
            lines.append(f"{'  ' * depth}{when}{_line(item)}  [{item.get('row') or '-'}]")
            walk(item.id, depth + 1)

    walk(None, 1)
    budget = next((e.get("budget_left_usd") for e in reversed(events) if e.get("budget_left_usd") is not None), None)
    lines.append(f"spend ${s['usd']:.6f} over {s['model_calls']} model calls"
                 + (f"; budget left ${float(budget):.6f}" if budget is not None else ""))
    lines.append("  by agent: " + ", ".join(f"{k} ${v:.6f}" for k, v in s["by_agent"].items()))
    lines.append("  by task call: " + (", ".join(f"{k} ${v:.6f}" for k, v in s["by_task"].items()) or "none"))
    lines.append("  by ledger row: " + ", ".join(f"{k} ${v:.6f}" for k, v in s["by_row"].items()))
    share = s["unattributed_usd"] / s["usd"] if s["usd"] else 0.0
    lines.append(f"  unattributed: {s['unattributed']} of {s['items']} events, ${s['unattributed_usd']:.6f} "
                 f"({share:.0%} of the spend)")
    return lines


# -- the reconciliation (R3-R7) --


def _attempt_of(record: Mapping[str, Any], events: Sequence[Mapping[str, Any]]) -> int:
    """The attempt a record is of: a killed run's is the attempt the kill ended, a
    resumed run's the last one, any other run's the first."""
    attempts = [int(e.get("attempt", 1)) for e in events] or [1]
    if str(record.get("error") or "").startswith("Killed"):
        return min((int(e.get("attempt", 1)) for e in events if e["kind"] == "kill"), default=max(attempts))
    if (record.get("resume") or {}).get("carried") is not None:
        return max(attempts)
    return 1


def reconcile(record: Mapping[str, Any], events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """One run record against its timeline: R3's counts and dollars, R4's stop, R5's kill."""
    attempt = _attempt_of(record, events)
    killed = str(record.get("error") or "").startswith("Killed")
    mine = [e for e in events if int(e.get("attempt", 1)) <= attempt]
    upto = summary(mine)
    this = summary([e for e in mine if int(e.get("attempt", 1)) == attempt])
    spend = ((record.get("bounds") or {}).get("spend") or {})
    checks: dict[str, bool] = {}
    if killed:
        checks["model calls ended = the killed record's"] = this["model_ended"] == int(record["model_calls"])
    else:
        checks["model calls ended = the record's"] = this["model_ended"] == int(record["model_calls"])
        checks["model calls started = the meter's"] = upto["model_calls"] == int(spend.get("model_calls", -1))
        checks["dollars = the meter's, to the micro-dollar"] = \
            abs(round(upto["usd"], 6) - float(spend.get("dollars", -1.0))) <= 1e-6 + 1e-12
    checks["every model event names one agent"] = upto["no_agent"] == 0
    checks["every subagent model event names its task call"] = upto["sub_no_task"] == 0
    stop = next((e for e in mine if e["kind"] == "stop"), None)
    out: dict[str, Any] = {"thread": record.get("thread_id"), "attempt": attempt, "killed": killed,
                           "checks": checks, "summary": upto, "stop": None, "kill": None}
    if stop is not None:
        out["stop"] = {"reason": stop.get("reason"), "pulled_s": stop.get("pulled_s"),
                       "after": Counter(str(e["kind"]) for e in mine if "after_stop" in (e.get("flags") or ()))}
    kill = next((e for e in events if e["kind"] == "kill"), None)
    if kill is not None and attempt > 1:
        killed_marks = [e for e in events if e.get("status") == "killed" and e["kind"] != "kill"]
        out["kill"] = {"reason": kill.get("reason"), "open": kill.get("open"), "marked": len(killed_marks),
                       "open_equals_marked": sum((kill.get("open") or {}).values()) == len(killed_marks),
                       "carried_usd": round(sum(float(e["usd"]) for e in events if e["kind"] == "model"
                                                and e.get("usd") is not None and int(e["attempt"]) < attempt
                                                and e.get("status") != "started"), 6),
                       "carried_meter_usd": ((record.get("resume") or {}).get("carried") or {}).get("dollars")}
        checks["one timeline across the kill, seq continuous"] = upto["seq_continuous"]
        checks["every call open at the kill is marked killed"] = out["kill"]["open_equals_marked"]
        if out["kill"]["carried_meter_usd"] is not None:
            checks["the spend carried = the meter's carry"] = \
                abs(out["kill"]["carried_usd"] - float(out["kill"]["carried_meter_usd"])) <= 1e-6 + 1e-12
    return out


def reconcile_lines(records: Sequence[Mapping[str, Any]], directory: Path) -> list[str]:
    lines = [f"reconciliation: {len(records)} run records against the timelines in {directory.as_posix()}"]
    mismatches = 0
    for r in records:
        thread = str(r.get("thread_id") or "")
        events = read(timeline_path(directory, thread))
        head = f"{r.get('incident')} r{r.get('repeat')} {thread}"
        if not events:
            lines.append(f"{head}: no timeline")
            mismatches += 1
            continue
        got = reconcile(r, events)
        s = got["summary"]
        bad = [k for k, ok in got["checks"].items() if not ok]
        mismatches += bool(bad)
        lines.append(f"{head}: {'MISMATCH ' + '; '.join(bad) if bad else 'reconciled'} "
                     f"(attempt {got['attempt']}{', killed' if got['killed'] else ''})")
        lines.append(f"  events {s['events']} {json.dumps(s['kinds'], sort_keys=True)}; model calls "
                     f"{s['model_calls']}, task calls {s['tasks']}; ${s['usd']:.6f}; unattributed "
                     f"{s['unattributed']} of {s['items']} events, ${s['unattributed_usd']:.6f}")
        lines.append("  by row: " + ", ".join(f"{k} ${v:.6f}" for k, v in s["by_row"].items()))
        lines.append("  by task call: " + (", ".join(f"{k} ${v:.6f}" for k, v in s["by_task"].items()) or "none"))
        if got["stop"]:
            lines.append(f"  stop: {got['stop']['reason']} at {got['stop']['pulled_s']} s; landed after it: "
                         f"{json.dumps(dict(got['stop']['after']), sort_keys=True)}")
        if got["kill"]:
            k = got["kill"]
            lines.append(f"  kill: {k['reason']}; open {json.dumps(k['open'], sort_keys=True)}, marked killed "
                         f"{k['marked']}; carried ${k['carried_usd']:.6f}, the meter's "
                         f"{k['carried_meter_usd']}")
        size = timeline_path(directory, thread).stat().st_size
        lines.append(f"  file {size:,} bytes")
    lines.append(f"{len(records) - mismatches} of {len(records)} reconciled; mismatches {mismatches}")
    return lines


# -- the export: OpenTelemetry spans --

GEN_AI_OP = "gen_ai.operation.name"


def trace_id(run: str) -> int:
    return int(hashlib.sha256(f"trace:{run}".encode()).hexdigest()[:32], 16)


def span_id(ident: str) -> int:
    return int(hashlib.sha256(f"span:{ident}".encode()).hexdigest()[:16], 16) or 1


def spans(events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The timeline as spans, before any SDK: one trace per run (its ID from the thread,
    so both attempts join), a root span for the run, `invoke_agent` per `task` call,
    `chat` per model call, `execute_tool` per tool, the graph's nodes and approvals as
    spans, and the stop, the kill, the resume and each effect as events on the root. A
    call killed open ends at the kill with an error status. GenAI attribute names where
    the conventions have one, `inquest.*` for the rest."""
    if not events:
        return []
    run = str(events[0]["run"])
    at0 = float(next((e["at"] for e in events if e.get("at") is not None), 0.0))

    def ns(t: Any) -> int:
        return int((at0 + float(t or 0.0)) * 1e9)

    root = f"run:{run}"
    last_t = max(float(e.get("t", 0.0)) for e in events)
    budget = next((e.get("budget_left_usd") for e in reversed(events) if e.get("budget_left_usd") is not None), None)
    s = summary(events)
    out: list[dict[str, Any]] = [{
        "trace_id": trace_id(run), "span_id": span_id(root), "parent": None, "name": "invoke_agent inquest",
        "start": ns(0.0), "end": ns(last_t), "error": None,
        "attributes": {GEN_AI_OP: "invoke_agent", "gen_ai.agent.name": "inquest",
                       "gen_ai.conversation.id": run, "inquest.attempts": len(s["attempts"]),
                       "inquest.cost_usd": round(s["usd"], 6),
                       **({"inquest.budget_left_usd": float(budget)} if budget is not None else {})},
        "events": []}]
    for item in items(events).values():
        if item.kind == "run":
            continue
        if item.kind in ("stop", "kill", "resume", "effect"):
            out[0]["events"].append({"name": f"inquest.{item.kind}", "time": ns(item.start.get("t")),
                                     "attributes": {k: v for k, v in {
                                         "inquest.row": item.get("row"), "inquest.attempt": item.start.get("attempt"),
                                         "inquest.reason": item.get("reason"), "inquest.action": item.get("name")
                                         if item.kind == "effect" else None,
                                         "inquest.key": item.get("key")}.items() if v is not None}})
            continue
        parent = item.start.get("parent")
        attrs: dict[str, Any] = {"inquest.row": item.get("row"), "inquest.attempt": item.start.get("attempt"),
                                 "inquest.status": item.status}
        if item.kind == "model":
            tok = item.get("tokens") or {}
            name = f"chat {item.get('name') or 'model'}"
            attrs |= {GEN_AI_OP: "chat", "gen_ai.agent.name": item.get("agent"),
                      "gen_ai.usage.input_tokens": int(tok.get("in", 0)),
                      "gen_ai.usage.output_tokens": int(tok.get("out", 0)),
                      "gen_ai.usage.cache_read.input_tokens": int(tok.get("cache_read", 0)),
                      "gen_ai.usage.cache_creation.input_tokens": int(tok.get("cache_write", 0))}
            if item.get("usd") is not None:
                attrs["inquest.cost_usd"] = float(item.get("usd"))
            if item.get("budget_left_usd") is not None:
                attrs["inquest.budget_left_usd"] = float(item.get("budget_left_usd"))
            if item.get("task"):
                attrs["inquest.task_call_id"] = item.get("task")
        elif item.kind == "task":
            name = f"invoke_agent {item.get('name')}"
            attrs |= {GEN_AI_OP: "invoke_agent", "gen_ai.agent.name": item.get("name"),
                      "gen_ai.tool.call.id": item.get("task"), "inquest.task_call_id": item.get("task")}
        elif item.kind == "tool":
            name = f"execute_tool {item.get('name')}"
            attrs |= {GEN_AI_OP: "execute_tool", "gen_ai.tool.name": item.get("name"),
                      "gen_ai.agent.name": item.get("agent"), "inquest.output_chars": item.get("size"),
                      "inquest.output_sha256": item.get("sha256")}
            if item.get("call"):
                attrs["gen_ai.tool.call.id"] = item.get("call")
            if item.get("task"):
                attrs["inquest.task_call_id"] = item.get("task")
        elif item.kind == "approval":
            name = f"approval {item.get('name')}"
            attrs |= {"inquest.card_hash": item.get("hash"), "inquest.decision": item.get("decision")}
        else:
            name = f"node {item.get('name')}"
            attrs |= {"inquest.node": item.get("name")}
        end_t = item.end.get("t") if item.end is not None else last_t
        out.append({"trace_id": trace_id(run), "span_id": span_id(f"{item.id}:{item.start.get('attempt')}"),
                    "parent": span_id(root) if not parent else span_id(f"{parent}:{_attempt_of_id(events, parent)}"),
                    "name": name, "start": ns(item.start.get("t")), "end": ns(end_t),
                    "error": item.status if item.status in ("error", "killed") else None,
                    "attributes": {k: v for k, v in attrs.items() if v is not None}, "events": []})
    return out


def _attempt_of_id(events: Sequence[Mapping[str, Any]], ident: Any) -> Any:
    return next((e.get("attempt") for e in events if e.get("id") == ident and e.get("status") == "started"), 1)


def sdk_spans(events: Sequence[Mapping[str, Any]]) -> list[Any]:
    """`spans` as the OpenTelemetry SDK's ReadableSpan (needs `uv sync --group otel`)."""
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import Event as SpanEvent
    from opentelemetry.sdk.trace import ReadableSpan
    from opentelemetry.sdk.util.instrumentation import InstrumentationScope
    from opentelemetry.trace import SpanContext, SpanKind, Status, StatusCode, TraceFlags

    resource = Resource.create({"service.name": "inquest"})
    scope = InstrumentationScope("inquest.timeline", str(SCHEMA))
    out = []
    for s in spans(events):
        ctx = SpanContext(s["trace_id"], s["span_id"], is_remote=False, trace_flags=TraceFlags(1))
        parent = None if s["parent"] is None else SpanContext(s["trace_id"], s["parent"], is_remote=False,
                                                              trace_flags=TraceFlags(1))
        status = Status(StatusCode.ERROR, str(s["error"])) if s["error"] else Status(StatusCode.UNSET)
        out.append(ReadableSpan(
            name=s["name"], context=ctx, parent=parent, resource=resource, attributes=s["attributes"],
            events=[SpanEvent(e["name"], e["attributes"], e["time"]) for e in s["events"]],
            kind=SpanKind.INTERNAL, status=status, start_time=s["start"], end_time=s["end"],
            instrumentation_scope=scope))
    return out


def otlp_json(events_by_run: Sequence[Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """The OTLP/JSON body an OTLP endpoint takes on /v1/traces (IDs as hex)."""
    import base64

    from google.protobuf.json_format import MessageToDict
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans

    req = encode_spans([s for events in events_by_run for s in sdk_spans(events)])
    body: dict[str, Any] = MessageToDict(req)

    def hexify(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if k in ("traceId", "spanId", "parentSpanId") and isinstance(v, str):
                    node[k] = base64.b64decode(v).hex()
                else:
                    hexify(v)
        elif isinstance(node, list):
            for v in node:
                hexify(v)

    hexify(body)
    return body


SINKS = (
    "# any OTLP endpoint (a collector, Jaeger, Tempo):",
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://localhost:4318/v1/traces",
    "# LangSmith's OTLP ingest:",
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=https://api.smith.langchain.com/otel/v1/traces",
    "OTEL_EXPORTER_OTLP_HEADERS=x-api-key=<key>,Langsmith-Agent-Id=<agent-id>,"
    "Langsmith-Agent-Environment=<environment>",
    "# (both agent headers or neither; with Langsmith-Project, LangSmith answers 400)",
    "# Langfuse's OTLP ingest:",
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=https://cloud.langfuse.com/api/public/otel/v1/traces",
    "OTEL_EXPORTER_OTLP_HEADERS=Authorization=Basic <base64 of public-key:secret-key>,"
    "x-langfuse-ingestion-version=4",
)


def export(paths: Sequence[Path], out: Path | None = None, endpoint: str | None = None) -> list[str]:
    """Write the timelines as one OTLP/JSON file (OUT), or send them to ENDPOINT with the
    OTLP HTTP exporter (its headers from OTEL_EXPORTER_OTLP_HEADERS). Returns the lines
    it prints: spans and traces per run, and how to point the export at a sink."""
    runs = [read(p) for p in paths]
    runs = [r for r in runs if r]
    lines = []
    for events in runs:
        ss = spans(events)
        lines.append(f"{events[0]['run']}: {len(ss)} spans, {len({s['trace_id'] for s in ss})} trace, "
                     f"attempts {len({e['attempt'] for e in events})}, "
                     f"killed spans {sum(1 for s in ss if s['error'] == 'killed')}")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(otlp_json(runs), indent=1, sort_keys=True) + "\n", encoding="utf-8")
        lines.append(f"wrote {out.as_posix()} (OTLP/JSON, {sum(len(spans(r)) for r in runs)} spans)")
    if endpoint is not None:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        sent = OTLPSpanExporter(endpoint=endpoint).export([s for r in runs for s in sdk_spans(r)])
        lines.append(f"sent to {endpoint}: {sent.name}")
    lines.append("to send the same spans to a sink, set and run with --endpoint:")
    lines.extend(f"  {s}" for s in SINKS)
    return lines


def paths_in(target: Path) -> list[Path]:
    return sorted(target.glob("*.jsonl")) if target.is_dir() else [target]


# -- two timelines of each incident, before and after an upgrade (Chapter 19) --


def _side(specs: Sequence[str], directory: Path) -> dict[str, list[dict[str, Any]]]:
    """Per incident, one row per scored run: its timeline's counts, and the spend up to
    and after the model call where every anchor's line came back (the first sighting)."""
    from inquest.fixtures import load_label
    from inquest.regression import _runs
    from inquest.trajectory import chain, join_timeline

    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for spec in specs:
        for r in _runs(spec):
            events = read(timeline_path(directory, str(r.get("thread_id") or "")))
            if not events:
                continue
            s = summary(events)
            seen = next(link for link in chain(r, load_label(str(r["incident"]))) if link.name == "seen")
            joined = join_timeline(r, seen.call, events)
            out[str(r["incident"])].append({
                "schema": sorted({int(e.get("v", 0)) for e in events}),
                "agents": len({str(e.get("agent")) for e in events if e.get("kind") == "model"}),
                "tasks": s["tasks"], "model_calls": s["model_calls"], "usd": s["usd"],
                "seen": seen.call is not None,
                "before_usd": joined.get("before_usd"), "after_usd": joined.get("after_usd")})
    return out


def _med(rows: Sequence[Mapping[str, Any]], key: str) -> float | None:
    import statistics

    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    return float(statistics.median(vals)) if vals else None


def diff_lines(before: Sequence[str], after: Sequence[str], before_dir: Path, after_dir: Path) -> list[str]:
    """Each incident's timelines before and after, side by side: medians of agents, `task`
    calls, model calls and dollars, and of the dollars spent up to and after the first
    sighting, over the runs where every anchor was seen. Descriptive: nothing here is
    judged, and at three repeats no equality is claimed."""
    a, b = _side(before, before_dir), _side(after, after_dir)
    schemas = sorted({v for side in (a, b) for rows in side.values() for r in rows for v in r["schema"]})
    lines = [f"timeline diff: before {', '.join(before)} ({before_dir.as_posix()}), after {', '.join(after)} "
             f"({after_dir.as_posix()})",
             f"schema versions on both sides: {', '.join(map(str, schemas)) or 'none'}"
             + ("" if schemas == [SCHEMA] else f" (this code reads v{SCHEMA})"),
             "medians per incident, before -> after: runs, agents, task calls, model calls, dollars; "
             "seen runs, dollars to the first sighting and after it"]

    def cell(rows: Sequence[Mapping[str, Any]], key: str, fmt: str) -> str:
        m = _med(rows, key)
        return "-" if m is None else format(m, fmt)

    for inc in sorted(set(a) | set(b)):
        x, y = a.get(inc, []), b.get(inc, [])
        sx = [r for r in x if r["seen"]]
        sy = [r for r in y if r["seen"]]
        lines.append(
            f"  {inc}  {len(x)} -> {len(y)} runs; agents {cell(x, 'agents', 'g')} -> {cell(y, 'agents', 'g')}; "
            f"tasks {cell(x, 'tasks', 'g')} -> {cell(y, 'tasks', 'g')}; calls {cell(x, 'model_calls', 'g')} -> "
            f"{cell(y, 'model_calls', 'g')}; ${cell(x, 'usd', '.4f')} -> ${cell(y, 'usd', '.4f')}; seen "
            f"{len(sx)} -> {len(sy)}, ${cell(sx, 'before_usd', '.4f')}+${cell(sx, 'after_usd', '.4f')} -> "
            f"${cell(sy, 'before_usd', '.4f')}+${cell(sy, 'after_usd', '.4f')}")
    tx = sum(r["usd"] for rows in a.values() for r in rows)
    ty = sum(r["usd"] for rows in b.values() for r in rows)
    lines.append(f"total: {sum(map(len, a.values()))} -> {sum(map(len, b.values()))} timelines, "
                 f"${tx:.4f} -> ${ty:.4f}")
    return lines


# -- ledger readers (Chapter 17's rows, read per build by inspect_defaults) --


def _watched(agent: Any) -> bool:
    """A graph run keeps its run timeline (inquest.run.run_incident), so the rows are read
    off what the graph arm records on the node's build (inquest.graph.as_node). The
    recorder itself is a callback, not part of the build, and not in the fingerprint."""
    from inquest.graph import node_build

    mark = node_build(agent)
    return mark is not None and mark.saver is not None


def event_stream_value(agent: Any) -> str:
    """own.event_stream: what watches the run while it is in flight."""
    if not _watched(agent):
        return "none"
    return (f"the run timeline on every graph run: one callback handler on the graph's "
            f"invoke, after the meter and the journal; no model call streamed; {len(ROWS)} "
            f"rules keyed to {len({r.row for r in ROWS})} ledger rows, checked against "
            "ledger.yml at start")


def trace_export_value(agent: Any) -> str:
    """own.trace_export: what leaves the run as a trace, and when."""
    if not _watched(agent):
        return "none"
    return ("the timeline file, exported on request as OTLP JSON spans (inquest timeline "
            "export): one trace per run across a kill and its resume; the task call, the "
            "cost and the budget left as inquest.* attributes; no bodies")


__all__ = ["ROWS", "Rule", "StaleRule", "Timeline", "check_rows", "export", "items", "read", "reconcile",
           "reconcile_lines", "row_for", "show_lines", "spans", "summary", "timeline_path"]
