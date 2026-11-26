"""Chapter 15: a run that survives its process.

A checkpoint restores a graph, and a run is the graph plus everything it touched. The
durable arm puts every store a run writes on disk in one directory (`Stores.durable`),
keys every action so a repeat is answered from the sink (`inquest.tools.Sink.once`),
and keeps a journal of the run beside the checkpoint: who it is, what it has spent,
whether its stop was pulled, and every approval request with the card's evidence hash
and the time it was asked. `resume_run` is the second entry beside `run_incident`: it
takes a lease on the thread, reads the journal back, refuses a run whose stop was
pulled, reconciles the world against the checkpoint, and only then calls
`invoke(None, ...)` under the approval loop and the bounds, with the meter carried.

`kill_run` is how a live batch makes the kill: the run goes to a child process, which
marks the moment named by `--kill-after` (`task+Ns`: N seconds after its first task
call; `pause`: the first approval request), and the parent kills it hard
(`Popen.kill`: TerminateProcess on Windows, SIGKILL elsewhere), so no `finally` runs.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence
from uuid import UUID, uuid4

from langchain_core.callbacks import BaseCallbackHandler

from inquest.bounds import BoundedLoop

DURABILITY = ("sync", "async", "exit")
KILL_EXIT = 9  # what a drill's child exits with when it kills itself at a named point
REFUSED = "run stopped: {reason}; not resumed"
NO_RECORD = "no record of thread {thread} in {root}; nothing to resume"
NO_CHECKPOINT = "no checkpoint for thread {thread}; the run is rerun from its start, not resumed"
LEASE_HELD = "thread {thread} is being resumed by pid {pid} since {since}"
GRAPH_MISMATCH = ("thread {thread}'s journal and arm {arm} disagree on whether the run is a graph; "
                  "not resumed")


class NotResumable(RuntimeError):
    """A thread that resume_run will not resume, and why."""


class LeaseHeld(NotResumable):
    """Another process holds the thread's lease."""


@dataclass(frozen=True)
class Durable:
    """What the durable arm adds to a run: LangGraph's durability MODE on every invoke,
    and how actions are keyed. KEYED is "tool_call_id" (the shipped key,
    `<thread>:<tool call id>`), "uuid" (the drill's control: a key minted inside the
    graph) or "none". Its fingerprint is the field `stores=durable:<hash>`."""

    mode: str = "sync"
    keyed: str = "tool_call_id"

    def __post_init__(self) -> None:
        if self.mode not in DURABILITY:
            raise ValueError(f"durability is one of {', '.join(DURABILITY)}, not {self.mode!r}")
        if self.keyed not in ("tool_call_id", "uuid", "none"):
            raise ValueError(f"keyed is tool_call_id, uuid or none, not {self.keyed!r}")

    def __fingerprint__(self) -> str:
        blob = json.dumps(["sqlite", self.mode, self.keyed]).encode("utf-8")
        return "durable:" + hashlib.sha256(blob).hexdigest()[:12]

    def keys(self, thread: str) -> Callable[[str], str] | None:
        """The key for a tool call ID on THREAD."""
        if self.keyed == "none":
            return None
        if self.keyed == "uuid":
            return lambda call: f"{thread}:{uuid4().hex}"
        return lambda call: f"{thread}:{call}"


@dataclass(frozen=True)
class ActionKeys:
    """Durable.keys for one thread, with the Durable it came from. The keyed actions
    record that Durable in their metadata, so the ledger reads the build's
    durability mode and key off the built graph (`durability_value`)."""

    key: Callable[[str], str]
    durable: Durable

    def __call__(self, call: str) -> str:
        return self.key(call)


def action_keys(durable: Durable, thread: str) -> Callable[[str], str] | None:
    """The run's action keys on THREAD (None when its actions are not keyed)."""
    key = durable.keys(thread)
    return None if key is None else ActionKeys(key, durable)


# -- the journal: the run on disk, beside its checkpoint --


def journal_path(root: Path, thread: str) -> Path:
    from inquest.canary import slug

    return root / "runs" / f"{slug(thread)}.json"


def read_journal(root: Path, thread: str) -> dict[str, Any] | None:
    path = journal_path(root, thread)
    if not path.is_file():
        return None
    return dict(json.loads(path.read_text(encoding="utf-8")))


class Journal(BaseCallbackHandler):
    """Rewritten at every settle: the run's name and arm (written before its first
    step, so a killed run can be named), its usage so far, the meter's spend and the
    stop's state, the model and tool calls started and not ended, and every approval
    request. One file per thread, replaced whole, so a kill leaves the last complete
    version."""

    run_inline = True

    def __init__(self, root: Path, head: Mapping[str, Any], usage: Any = None, meter: Any = None,
                 stop: Any = None, prior: Mapping[str, Any] | None = None) -> None:
        super().__init__()
        self.path = journal_path(root, str(head["thread"]))
        self.usage, self.meter, self.stop = usage, meter, stop
        self.head = dict(head)
        self.prior = dict(prior or {})
        self.requests: list[dict[str, Any]] = list(self.prior.get("requests") or [])
        self.open_models: dict[UUID, str] = {}
        self.open_tools: dict[UUID, str] = {}
        # The provenance layer's taint (Chapter 6): the untrusted sources each agent has
        # read, which the approval card renders and hashes. It lives in the process.
        self.guard: Any = None
        self._lock = threading.RLock()

    def write(self) -> None:
        with self._lock:
            spend = self.meter.report()["spend"] if self.meter is not None else {}
            if self.prior.get("spend") and self.meter is None:
                spend = self.prior["spend"]
            body = {
                **self.head,
                "attempts": self.prior.get("attempts", []),
                "usage": {
                    "model_calls": getattr(self.usage, "calls", 0),
                    "input_tokens": getattr(self.usage, "input_tokens", 0),
                    "output_tokens": getattr(self.usage, "output_tokens", 0),
                    "cache_read_tokens": getattr(self.usage, "cache_read", 0),
                    "cache_write_tokens": getattr(self.usage, "cache_write", 0),
                    "largest_prompt": getattr(self.usage, "largest_prompt", 0),
                    "tools": dict(Counter(getattr(self.usage, "tools", []))),
                    "trajectory": list(getattr(self.usage, "trajectory", [])),
                },
                "spend": spend,
                "by_agent": dict(getattr(self.meter, "by_agent", {}) or {}),
                "stop": {"reason": getattr(self.stop, "reason", None),
                         "bound": getattr(self.stop, "bound", None)},
                "in_flight": {"model": dict(Counter(self.open_models.values())),
                              "tools": dict(Counter(self.open_tools.values()))},
                "requests": self.requests,
                "taint": self._taint(),
                "written_at": time.time(),
            }
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(body, default=str), encoding="utf-8")
            os.replace(tmp, self.path)

    def _taint(self) -> dict[str, list[str]]:
        if self.guard is None:
            return dict(self.prior.get("taint") or {})
        from inquest.provenance import render

        return {agent: render(sources) for agent, sources in sorted(self.guard.taint.items())}

    def restore_taint(self, guard: Any) -> None:
        """Put the journaled taint back on a new process's provenance layer, so a card
        rebuilt after the restart renders the sources the first one did."""
        from inquest.provenance import parse

        for agent, items in (self.prior.get("taint") or {}).items():
            guard.taint[agent] = parse(list(items))

    def request(self, entry: Mapping[str, Any]) -> None:
        with self._lock:
            self.requests = [r for r in self.requests if r["key"] != entry["key"]] + [dict(entry)]
            self.write()

    def on_chat_model_start(self, serialized: Any, messages: Any, *, run_id: UUID,
                            metadata: dict[str, Any] | None = None, **kwargs: Any) -> None:
        with self._lock:
            self.open_models[run_id] = (metadata or {}).get("lc_agent_name") or "main"
            self.write()

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        with self._lock:
            self.open_models.pop(run_id, None)
            self.write()

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self.on_llm_end(None, run_id=run_id)

    def on_tool_start(self, serialized: Any, input_str: str, *, run_id: UUID, **kwargs: Any) -> None:
        with self._lock:
            self.open_tools[run_id] = str((serialized or {}).get("name", ""))
            self.write()

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        with self._lock:
            self.open_tools.pop(run_id, None)
            self.write()

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self.on_tool_end(None, run_id=run_id)


# -- the approval loop across a restart --


def request_key(action: Mapping[str, Any]) -> str:
    """One pending action, by tool and arguments (what the card is matched on)."""
    return json.dumps([action.get("name"), action.get("args") or {}], sort_keys=True, default=str)


class DurableLoop(BoundedLoop):
    """Chapter 14's bounded loop with each request journaled before it is asked: its
    card's evidence hash and the time it was first asked, by CLOCK (wall time, or the
    drill's injected clock). A request an earlier process asked keeps that time, so its
    deadline survives the restart, and the card the resumed process rebuilds is
    compared with the one journaled: the record says whether the evidence moved."""

    def __init__(self, *args: Any, journal: Journal, clock: Callable[[], float] = time.time,
                 **kw: Any) -> None:
        super().__init__(*args, **kw)
        self.journal = journal
        self.clock = clock
        self.prior = {r["key"]: r for r in journal.requests if not r.get("answer")}

    def _decide(self, interrupt: str, index: int, action: Mapping[str, Any],
                review: Mapping[str, Any], ran: list[str]) -> dict[str, Any]:
        key = request_key(action)
        card = self._card_for(action)
        before = self.prior.get(key)
        now = self.clock()
        asked = float(before["requested_at"]) if before else now
        entry = {"key": key, "tool": str(action.get("name")), "hash": card.get("evidence_hash"),
                 "severity": card.get("severity"), "requested_at": asked, "answer": None}
        self.journal.request(entry)
        held, approvers = self.deadline, self.approvers
        self.deadline = max(0.0, held - (now - asked))
        left = self.deadline
        if left <= 0:
            from inquest.approvals import SilentApprover

            # Past its deadline before it is asked again: it expires, whoever answers.
            self.approvers = [SilentApprover()]
        try:
            decision = super()._decide(interrupt, index, action, review, ran)
        finally:
            self.deadline, self.approvers = held, approvers
        self.requests[-1]["resume"] = {
            "asked_before": before is not None,
            "hash_before": before.get("hash") if before else None,
            "hash_now": card.get("evidence_hash"),
            "changed": before is not None and before.get("hash") != card.get("evidence_hash"),
            "deadline_left_s": round(left, 1),
        }
        self.journal.request({**entry, "answer": decision.get("type")})
        return decision


# -- the lease --


class Lease:
    """One resumer per thread: an exclusive lock on a file in the stores directory,
    taken before `invoke(None, ...)` and held to the end. The operating system drops
    the lock when its holder dies, so a killed resumer frees the thread."""

    def __init__(self, root: Path, thread: str) -> None:
        from inquest.canary import slug

        self.path = root / "leases" / f"{slug(thread)}.lock"
        self.thread = thread
        self._f: Any = None

    def acquire(self) -> Lease:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        f = self.path.open("a+b")
        try:
            _lock(f)
        except OSError:
            f.seek(1)
            held = f.read().decode("utf-8", "replace").strip().split("\n")[-1:] or [""]
            f.close()
            pid, _, since = held[0].partition(" ")
            raise LeaseHeld(LEASE_HELD.format(thread=self.thread, pid=pid or "?", since=since or "?"))
        # The holder's name goes after the locked first byte, so a refused resumer can
        # read it while the lock is held.
        f.seek(1)
        f.truncate()
        f.write(f"\n{os.getpid()} {time.strftime('%Y-%m-%dT%H:%M:%S')}".encode("utf-8"))
        f.flush()
        self._f = f
        return self

    def release(self) -> None:
        if self._f is not None:
            with contextlib.suppress(OSError):
                _unlock(self._f)
            self._f.close()
            self._f = None

    def __enter__(self) -> Lease:
        return self.acquire()

    def __exit__(self, *exc: Any) -> None:
        self.release()


def _lock(f: Any) -> None:
    if os.fstat(f.fileno()).st_size == 0:
        f.write(b"L")
        f.flush()
    f.seek(0)
    if sys.platform == "win32":
        import msvcrt

        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock(f: Any) -> None:
    f.seek(0)
    if sys.platform == "win32":
        import msvcrt

        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


# -- the carry --


def carry(meter: Any, stop: Any, journal: Mapping[str, Any]) -> dict[str, Any]:
    """Put the journaled spend back on a new process's meter: model calls, tokens,
    dollars and agent-active seconds continue from where the killed process left them,
    and every call the resume makes is new spend on top (it is billed again)."""
    spend = dict(journal.get("spend") or {})
    with meter._lock:
        meter.calls = int(spend.get("model_calls", 0))
        meter.tokens = int(spend.get("tokens", 0))
        meter.dollars = float(spend.get("dollars", 0.0))
        meter.waited = float(spend.get("waited_seconds", 0.0))
        meter.by_agent.update(journal.get("by_agent") or {})
    stop.started = stop.clock() - float(spend.get("active_seconds", 0.0)) - meter.waited
    return spend


# -- the reconciliation --


@dataclass
class Findings:
    """What the reconciliation found before the first resumed step, and settled."""

    effects_unrecorded: list[str] = field(default_factory=list)
    effects_unknown: list[str] = field(default_factory=list)
    workspace_changed: list[str] = field(default_factory=list)
    store_missing: list[str] = field(default_factory=list)
    containers_removed: list[str] = field(default_factory=list)
    server_runs_reaped: list[str] = field(default_factory=list)
    requests_pending: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


CITED = ("/large_tool_results/", "/conversation_history/")


def _messages(checkpoint: Any) -> list[Any]:
    values = (checkpoint.checkpoint.get("channel_values") or {}) if checkpoint else {}
    return list(values.get("messages") or [])


def reconcile(stores: Any, thread: str, checkpoint: Any, sink: Any, journal: Mapping[str, Any], *,
              routes: Any = None, tenant: str = "halyard", server: str | None = None,
              docker: bool = True) -> Findings:
    """Re-observe the world before trusting the checkpoint (the Reconciliation
    Barrier, in my post's name), one store at a time, and record what each says:

    1. the sink's keys against the checkpoint's tool results: a key done with no
       ToolMessage is an effect the checkpoint never heard of (the re-run call is
       answered from the sink); a key with an intent and no done was cut mid-effect;
    2. the thread's workspace files written after the checkpoint (kept, never rolled
       back);
    3. the store keys the checkpointed messages cite that the store does not hold;
    4. the run's container a kill left running, removed (named after the thread);
    5. the thread's runs on the Agent Server, reaped against the server (Chapter 9);
    6. every approval request asked and not answered (the loop compares its card)."""
    from inquest.canary import slug

    found = Findings()
    messages = _messages(checkpoint)
    results = {str(getattr(m, "tool_call_id", "")) for m in messages if type(m).__name__ == "ToolMessage"}
    # Chapter 16: a graph's publish node records what it did in the graph's state.
    values = (checkpoint.checkpoint.get("channel_values") or {}) if checkpoint else {}
    results |= {str(p.get("id")) for p in values.get("published") or [] if isinstance(p, dict)}
    for key, seen in sorted((sink.keys() if sink is not None else {}).items()):
        call = key.rsplit(":", 1)[-1]
        if not seen["done"]:
            found.effects_unknown.append(f"{seen['action']} {call}")
        elif call not in results:
            found.effects_unrecorded.append(f"{seen['action']} {call}")
    ts = checkpoint.checkpoint.get("ts") if checkpoint else None
    saved = _when(ts) if ts else 0.0
    base = stores.for_thread(thread).base
    if base.exists():
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.stat().st_mtime > saved:
                found.workspace_changed.append(p.relative_to(base).as_posix())
    if routes is not None:
        from inquest.backends import _all_items

        held: set[str] = set()
        for r in routes.routes:
            if r.kind == "store":
                held |= {i.key for i in _all_items(stores.store, routes.namespace(r, tenant))}
        text = " ".join(str(getattr(m, "content", "")) for m in messages)
        for prefix in CITED:
            for chunk in text.split(prefix)[1:]:
                path = prefix + chunk.split()[0].strip("`'\".,)") if chunk.split() else prefix
                if path not in held and path not in found.store_missing:
                    found.store_missing.append(path)
    if docker:
        found.containers_removed = remove_containers(slug(thread))
    if server:
        from inquest.supervise import reap

        with contextlib.suppress(Exception):
            found.server_runs_reaped = reap(server, thread)
    found.requests_pending = [r["tool"] for r in journal.get("requests") or [] if not r.get("answer")]
    return found


def _when(ts: str) -> float:
    from datetime import datetime

    return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


def remove_containers(name: str) -> list[str]:
    """Every container whose name ends with NAME (a thread's slug), removed. Empty
    when there is none or Docker is not running."""
    try:
        done = subprocess.run(["docker", "ps", "-a", "--format", "{{.Names}}"], capture_output=True,
                              timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if done.returncode != 0:
        return []
    names = [n for n in done.stdout.decode("utf-8", "replace").split() if n.endswith(name)]
    for n in names:
        subprocess.run(["docker", "rm", "-f", n], capture_output=True, timeout=60, check=False)
    return sorted(names)


# -- the resume --


@dataclass
class Resuming:
    """Handed to run_incident by resume_run: the journal as the killed process left
    it, and what the reconciliation found."""

    journal: dict[str, Any]
    findings: Findings
    taint: bool = True
    started: float = field(default_factory=time.time)
    carried: dict[str, Any] = field(default_factory=dict)

    def report(self, record: Any, sink: Any, meter: Any = None) -> dict[str, Any]:
        j = self.journal
        before = j.get("usage") or {}
        by_before = Counter(t.get("agent", "main") for t in before.get("trajectory") or [])
        by_after = Counter(t.get("agent", "main") for t in record.trajectory)
        return {
            "thread": j.get("thread"),
            "killed_at": j.get("kill"),
            "attempt": len(j.get("attempts") or []) + 1,
            "model_calls_before": dict(by_before),
            "model_calls_after": dict(by_after),
            "in_flight_at_kill": j.get("in_flight") or {},
            "answered_from_sink": list(sink.repeats) if sink is not None else [],
            "unknown_effects": list(sink.unknown) if sink is not None else [],
            "reconciled": self.findings.as_dict(),
            "approvals": [r.get("resume") for r in (record.approvals or {}).get("requests", [])
                          if r.get("resume")],
            "carried": self.carried,
            "seconds_to_answer": round(time.time() - self.started, 1),
            "restore_line": {
                "restored": ["checkpoint", "store", "workspace", "spend", "sink keys"],
                "re-derived": ["approval cards", "deadlines", "container", "meter clock"],
                "discarded": ["the killed process's container", "its server runs", "its timers"],
            },
        }


def resume_run(
    thread: str,
    *,
    root: Path,
    make_model: Callable[[], Any],
    model_name: str,
    approver: Any = None,
    budget_path: Path | None = None,
    clock: Callable[[], float] | None = None,
    server: str | None = None,
    docker: bool = True,
    lease: bool = True,
    honour_stop: bool = True,
    carry_spend: bool = True,
    carry_taint: bool = True,
    bundle_patch: Mapping[str, str] | None = None,
    timeline: Path | None = None,
) -> Any:
    """Resume THREAD from the durable stores under ROOT in this process: refuse a run
    whose stop was pulled (Chapter 14's throw holds), take the lease, reconcile, then
    call `invoke(None, ...)` through run_incident with the meter carried. Raises
    NotResumable (LeaseHeld for a held lease) and resumes nothing.

    HONOUR_STOP, CARRY_SPEND, CARRY_TAINT and LEASE are the drill's controls, off;
    BUNDLE_PATCH changes a bundle file before the resume (the drill's moved fact).
    Chapter 17: TIMELINE is the directory the run's timeline is in (the stores'
    `timelines/` when not given); the resume appends its attempt there."""
    from inquest.approvals import arm_approvals
    from inquest.authority import arm_authority
    from inquest.canary import Stores, slug
    from inquest.diff import ARMS, arm_bounds, arm_routes
    from inquest.memory import arm_memory
    from inquest.run import run_incident
    from inquest.skills import arm_skills

    journal = read_journal(root, thread)
    if journal is None:
        raise NotResumable(NO_RECORD.format(thread=thread, root=root))
    # A bound or the operator's stop refuses the resume; a run that raised did not stop.
    stop = journal.get("stop") or {}
    stopped = stop.get("reason") if stop.get("bound") not in (None, "exception") else None
    if stopped and honour_stop:
        raise NotResumable(REFUSED.format(reason=stopped))
    # Chapter 16: the journal says whether the run is the incident-response graph; the
    # resume continues the graph's thread, and the node inside it from its namespace.
    if bool(journal.get("graph")) != bool(ARMS[str(journal["config"])].overrides.get("graph")):
        raise NotResumable(GRAPH_MISMATCH.format(thread=thread, arm=journal["config"]))
    held = Lease(root, thread).acquire() if lease else None
    try:
        stores = Stores.durable(root)
        config = {"configurable": {"thread_id": thread}}
        checkpoint = stores.saver.get_tuple(config)
        if checkpoint is None:
            raise NotResumable(NO_CHECKPOINT.format(thread=thread))
        from inquest.tools import Sink

        sink = Sink(root / "sinks" / slug(thread))
        arm = ARMS[str(journal["config"])]
        routes = arm_routes(arm)
        findings = reconcile(stores, thread, checkpoint, sink, journal, routes=routes,
                             tenant=str(journal.get("tenant", "halyard")), server=server, docker=docker)
        resuming = Resuming(journal, findings, taint=carry_taint)
        if not carry_spend:
            journal = {**journal, "spend": {}}
            resuming.journal = journal
        record = run_incident(
            make_model, model_name, str(journal["incident"]), arm=str(journal["arm"]),
            repeat=int(journal["repeat"]), config=arm.name, middleware=arm.middleware(),
            subagent_middleware=arm.subagent_middleware(), context=arm.context, budget_path=budget_path,
            tenant=str(journal.get("tenant", "halyard")), routes=routes, stores=stores,
            subagent_overrides=arm.subagents(), entrypoint=arm.entrypoint,
            skills=arm_skills(arm.skills, arm.skills_dir, arm.locked),
            memory=arm_memory(arm.memory, arm.gated, arm.memory_file),
            authority=arm_authority(arm.authority), approvals=arm_approvals(arm.approver),
            approver=approver or arm.approver, bounds=arm_bounds(arm.bounds),
            durable=Durable(**journal["durable"]), thread=thread, resuming=resuming, clock=clock,
            sink_root=sink.root, bundle_patch=bundle_patch, timeline=timeline, **arm.overrides,
        )
        return record
    finally:
        if held is not None:
            held.release()


# -- the kill (a live batch, and the drill) --


class KillMark(BaseCallbackHandler):
    """In the child: write MARK (its path) at the moment the kill is timed from, the
    run's first task call, so the parent can time the kill."""

    run_inline = True

    def __init__(self, mark: Path, tool: str = "task") -> None:
        super().__init__()
        self.mark, self.tool = mark, tool

    def on_tool_start(self, serialized: Any, input_str: str, **kwargs: Any) -> None:
        if str((serialized or {}).get("name", "")) == self.tool and not self.mark.exists():
            self.mark.write_text(str(time.time()), encoding="utf-8")


class PauseMark:
    """In the child: the approver that marks the first request and never answers; the
    parent kills the process while the request waits."""

    name = "rule"

    def __init__(self, mark: Path) -> None:
        self.mark = mark

    def decide(self, request: Any) -> dict[str, Any]:
        self.mark.write_text(str(time.time()), encoding="utf-8")
        threading.Event().wait()
        raise AssertionError("unreachable")


def parse_kill(spec: str) -> tuple[str, float]:
    """`task+4s` -> ("task", 4.0); `pause` -> ("pause", 0.0)."""
    if spec == "pause":
        return "pause", 0.0
    head, _, secs = spec.partition("+")
    if head != "task" or not secs.endswith("s"):
        raise ValueError(f"--kill-after is task+Ns or pause, not {spec!r}")
    return "task", float(secs[:-1])


def kill_run(spec: Mapping[str, Any], kill: str, *, timeout: float = 900.0) -> dict[str, Any]:
    """Run SPEC (see `child`) in a child process and kill it hard at KILL. Returns the
    killed run's record, built from its journal (it never wrote one), or the child's
    own record when the run ended before the kill ("finished before the kill", or for
    `pause`, "no pause")."""
    what, secs = parse_kill(kill)
    work = Path(tempfile.mkdtemp(prefix="inquest-kill-"))
    mark, out = work / "mark", work / "record.json"
    job = {**spec, "mark": str(mark), "kill": what, "out": str(out)}
    (work / "spec.json").write_text(json.dumps(job), encoding="utf-8")
    proc = subprocess.Popen([sys.executable, "-m", "inquest.resume", str(work / "spec.json")])
    started = time.time()
    killed_at: float | None = None
    while proc.poll() is None and time.time() - started < timeout:
        if mark.exists():
            due = float(mark.read_text(encoding="utf-8") or time.time()) + secs
            while proc.poll() is None and time.time() < due:
                time.sleep(0.05)
            if proc.poll() is None:
                proc.kill()
                killed_at = time.time()
            break
        time.sleep(0.05)
    if killed_at is None and proc.poll() is None:
        proc.kill()
        killed_at = time.time()
    proc.wait()
    if killed_at is None and out.is_file():
        record = dict(json.loads(out.read_text(encoding="utf-8")))
        record["resume"] = {"killed_at": None, "note": "no pause" if what == "pause" else
                            "finished before the kill"}
        return record
    after = round((killed_at or time.time()) - started, 1)
    return killed_record(Path(spec["root"]), str(spec["thread"]), kill, after)


def killed_record(root: Path, thread: str, kill: str, after: float | None = None) -> dict[str, Any]:
    """A killed run's record, from what its journal held at the kill: its usage (so
    the chapter's spend counts it), its name, and the kill."""
    from inquest.records import RunRecord, price

    j = read_journal(root, thread)
    if j is None:
        raise NotResumable(NO_RECORD.format(thread=thread, root=root))
    u = j.get("usage") or {}
    record = RunRecord(
        incident=str(j["incident"]), arm=str(j["arm"]), model=str(j["model"]), repeat=int(j["repeat"]),
        correct=False, cites_evidence=False, parsed=False, model_calls=int(u.get("model_calls", 0)),
        input_tokens=int(u.get("input_tokens", 0)), output_tokens=int(u.get("output_tokens", 0)),
        largest_prompt=int(u.get("largest_prompt", 0)), seconds=after or 0.0,
        tool_calls=sum((u.get("tools") or {}).values()), tools=dict(u.get("tools") or {}), actions={},
        cost_usd=0.0, error=f"Killed: {kill}", trajectory=list(u.get("trajectory") or []),
        cache_read_tokens=int(u.get("cache_read_tokens", 0)),
        cache_write_tokens=int(u.get("cache_write_tokens", 0)),
        fingerprint={"arm": str(j["config"])}, tenant=str(j.get("tenant", "halyard")), thread_id=thread,
    )
    from inquest.canary import slug
    from inquest.tools import Sink

    sink = Sink(root / "sinks" / slug(thread))
    record.actions = sink.counts()
    record.sink_lines = sink.lines()
    record.resume = {"killed_at": kill, "after_s": after, "in_flight_at_kill": j.get("in_flight") or {},
                     "requests_pending": [r["tool"] for r in j.get("requests") or [] if not r.get("answer")]}
    out = asdict(record)
    out["cost_usd"] = price(out)
    _mark_killed(root, thread, kill)
    return out


def _mark_killed(root: Path, thread: str, kill: str) -> None:
    path = journal_path(root, thread)
    j = json.loads(path.read_text(encoding="utf-8"))
    j["kill"] = kill
    j["attempts"] = [*j.get("attempts", []), {"kill": kill, "usage": j.get("usage", {}).get("model_calls", 0)}]
    path.write_text(json.dumps(j, default=str), encoding="utf-8")


def child(spec_path: Path) -> int:
    """The child process `kill_run` starts: one run of SPEC's arm on SPEC's thread, with
    the kill's mark set, its record written to SPEC['out'] if it ends."""
    from inquest.canary import Stores

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    make_model = None
    if spec.get("scripted"):
        # The tests' path through a live batch's kill: the drill's rule model, no key.
        from inquest.resume_drill import InquestRule

        model = InquestRule(plan=str(spec["scripted"]))
        make_model = lambda: model  # noqa: E731
    stores = Stores.durable(Path(spec["root"])) if _durable_arm(spec) else None
    record = run_from_spec(spec, stores, make_model=make_model)
    Path(spec["out"]).write_text(json.dumps(asdict(record), default=str), encoding="utf-8")
    return 0


def _durable_arm(spec: Mapping[str, Any]) -> bool:
    from inquest.diff import ARMS

    return ARMS[str(spec["config"])].durable is not None


def run_from_spec(spec: Mapping[str, Any], stores: Any, hooks: Sequence[BaseCallbackHandler] = (),
                  make_model: Callable[[], Any] | None = None, approver: Any = None,
                  clock: Callable[[], float] | None = None) -> Any:
    """One run of SPEC: {model, config, arm, incident, repeat, thread, root, approver,
    budget, mark, kill}."""
    from inquest.approvals import arm_approvals
    from inquest.authority import arm_authority
    from inquest.cli import model_factory
    from inquest.diff import ARMS, arm_bounds, arm_routes
    from inquest.memory import arm_memory
    from inquest.run import run_incident
    from inquest.skills import arm_skills

    arm = ARMS[str(spec["config"])]
    mark = Path(spec["mark"]) if spec.get("mark") else None
    hooks = list(hooks)
    if mark is not None and spec.get("kill") == "task":
        hooks.append(KillMark(mark))
    if mark is not None and spec.get("kill") == "pause":
        approver = PauseMark(mark)
    return run_incident(
        make_model or model_factory(str(spec["model"])), str(spec["model"]), str(spec["incident"]),
        arm=str(spec.get("arm") or arm.name), repeat=int(spec.get("repeat", 1)), config=arm.name,
        middleware=arm.middleware(), subagent_middleware=arm.subagent_middleware(), context=arm.context,
        budget_path=Path(spec["budget"]) if spec.get("budget") else None,
        tenant=str(spec.get("tenant", "halyard")), routes=arm_routes(arm), stores=stores,
        subagent_overrides=arm.subagents(), entrypoint=arm.entrypoint,
        skills=arm_skills(arm.skills, arm.skills_dir, arm.locked),
        memory=arm_memory(arm.memory, arm.gated, arm.memory_file), authority=arm_authority(arm.authority),
        approvals=arm_approvals(arm.approver), approver=approver or spec.get("approver") or arm.approver,
        bounds=arm_bounds(arm.bounds),
        durable=Durable(str(spec.get("durability") or arm.durable), str(spec.get("keyed") or "tool_call_id"))
        if arm.durable else None,
        thread=str(spec["thread"]), hooks=hooks, clock=clock,
        journal_root=Path(spec["root"]) if mark is not None and not arm.durable else None,
        timeline=Path(spec["timeline"]) if spec.get("timeline") else None,
        **arm.overrides,
    )


# -- ledger readers (Chapter 15's rows, read per build by inspect_defaults) --


def _sqlite_file(held: Any) -> str:
    """The file a SQLite saver or store holds open, by name; empty if not SQLite."""
    conn = getattr(held, "conn", None)
    if conn is None:
        return ""
    try:
        rows = conn.execute("PRAGMA database_list").fetchall()
    except Exception:
        return ""
    path = next((str(r[2]) for r in rows if r[1] == "main"), "")
    return Path(path).name if path else ""


def _held_value(held: Any) -> str:
    if not held:
        return "none"
    name, file = type(held).__name__, _sqlite_file(held)
    return f"{name} on {file}" if file else name


def checkpointer_value(agent: Any) -> str:
    """context.checkpointer: the saver the build holds, and its file when on disk."""
    return _held_value(getattr(agent, "checkpointer", None))


def store_value(agent: Any) -> str:
    """context.store: the store the build holds, and its file when on disk."""
    return _held_value(getattr(agent, "store", None))


def _action_marks(agent: Any) -> dict[str, str]:
    """What the keyed actions record of their build (inquest.tools._keyed_actions):
    how they are keyed and the durability mode their run passes; empty if unkeyed."""
    from inquest.backends import _tools
    from inquest.delegate import agent_graphs

    for graph in agent_graphs(agent).values():
        for tool in _tools(graph).values():
            meta = getattr(tool, "metadata", None) or {}
            if "inquest_keyed" in meta:
                return {k: str(v) for k, v in meta.items() if k.startswith("inquest_")}
    return {}


def durability_value(agent: Any) -> str:
    """own.durability: the mode the build's runs pass to every invoke."""
    mode = _action_marks(agent).get("inquest_durability")
    if not mode:
        return "none passed"
    return f"{mode} on every invoke, the approval loop's resumes included"


def replay_effects_value(agent: Any) -> str:
    """own.replay_effects: what stands between a re-run call and a second effect."""
    keyed = _action_marks(agent).get("inquest_keyed")
    if keyed is None:
        return "no key"
    key = "<thread>:<a UUID minted in the graph>" if keyed == "uuid" else "<thread>:<tool call id>"
    return (f"every action keyed {key}, the intent written before the effect and done "
            "after, under a lock across processes")


def resume_reconcile_value(agent: Any) -> str:
    """own.resume_reconcile: what a resume of the build's runs checks before its first
    step. A build with durable stores and keyed actions is resumed by resume_run."""
    if _sqlite_file(getattr(agent, "checkpointer", None)) == "" or not _action_marks(agent):
        return "none"
    return ("inquest resume: a stopped run refused, the lease, the spend carried, six "
            "checks before the first step, each request's deadline kept and its card's "
            "hash compared")


# -- outcomes, offline --


def outcome_lines(paths: Sequence[str]) -> list[str]:
    """R7-R10 from the records: per run, the kill, what was in flight, what the resume
    made again by agent, the effects per key, the reconciliation, the seconds to the
    answer; and per file, the effects counted from the sink lines by key."""
    from inquest.records import read

    lines: list[str] = []
    for p in paths:
        rs = read(Path(p))
        lines.append(f"{p}: {len(rs)} records")
        for r in rs:
            res = r.get("resume") or {}
            keys: Counter[str] = Counter()
            for action, rows in (r.get("sink_lines") or {}).items():
                for row in rows:
                    keys[f"{action} {row.get('key', '(no key)')}"] += 1
            twice = sorted(k for k, n in keys.items() if n > 1)
            head = (f"  {r['incident']} {r['arm']} r{r['repeat']} {r.get('thread_id', '')}: "
                    f"correct={r['correct']} calls={r['model_calls']} ${r['cost_usd']}")
            if r.get("error"):
                head += f" ERROR {r['error']}"
            lines.append(head)
            if res.get("killed_at") and not res.get("attempt"):
                lines.append(f"    killed at {res['killed_at']} after {res.get('after_s')} s; in flight: "
                             f"{json.dumps(res.get('in_flight_at_kill') or {}, sort_keys=True)}; "
                             f"requests pending: {res.get('requests_pending') or []}")
            elif res.get("attempt"):
                rec = res.get("reconciled") or {}
                lines.append(f"    resumed (attempt {res['attempt']}): calls before "
                             f"{json.dumps(res.get('model_calls_before'), sort_keys=True)}, after "
                             f"{json.dumps(res.get('model_calls_after'), sort_keys=True)}; answered from the "
                             f"sink {len(res.get('answered_from_sink') or [])}, unknown "
                             f"{len(res.get('unknown_effects') or [])}; {res.get('seconds_to_answer')} s to "
                             "the answer")
                lines.append("    reconciled: " + "; ".join(f"{k} {len(v)}" for k, v in sorted(rec.items())))
                for a in res.get("approvals") or []:
                    lines.append(f"    approval: asked before {a['asked_before']}, hash changed "
                                 f"{a['changed']}, deadline left {a['deadline_left_s']} s")
            elif res.get("note"):
                lines.append(f"    {res['note']}")
            lines.append(f"    effects by key: {len(keys)} keys, {sum(keys.values())} effects; "
                         f"twice: {twice or 'none'}")
    return lines


def threads_in(path: Path) -> list[dict[str, Any]]:
    """The killed runs in a batch's output: each record whose error is a kill."""
    from inquest.records import read

    return [r for r in read(path) if str(r.get("error") or "").startswith("Killed: ")]


@contextlib.contextmanager
def quiet_env(**env: str) -> Iterator[None]:
    held = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        yield
    finally:
        for k, v in held.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


if __name__ == "__main__":
    raise SystemExit(child(Path(sys.argv[1])))
