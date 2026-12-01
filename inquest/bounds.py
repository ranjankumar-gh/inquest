"""Chapter 14: the run's budget and the stop.

The harness bounds a graph, not a run. Its one ceiling is a recursion limit of 9,999
supersteps, bound again on every subagent's graph; the limit middleware it ships
counts the agent it sits on for one invoke; nothing counts tokens, dollars or time.
This module holds what Inquest owns in their place, read from `bounds.yml`:

- `Bounds`: per run (model calls, tokens, dollars, agent-active seconds), per task
  call (model calls, seconds), per tenant, each number checked against the
  derivation the file declares;
- `RunMeter`: one callback per run, in `config["callbacks"]`, so it sees every
  in-process agent; keyed by the run, so every task call and every approval resume
  adds to it; before each model call it reserves that call's worst case and pulls
  the stop if the call would carry the run past a bound;
- `RunStop`: one per run. Pulled once, by a bound, the clock, an operator or an
  exception: every later callback in any in-process agent raises `Stopped`, the
  run's `RunControl` drains at the next superstep, a pending approval is answered
  reject, and every unfinished server run is cancelled from a `finally`;
- `TaskBudget`: the per-task bound's other half, on the main agent: a task call
  whose subagent spent its budget ends with a result that says no report came back;
- `BoundedLoop`: Chapter 13's approval loop with the approver's wait kept out of
  the agent-active clock and a stop that answers the pending request.

A bound that fires throws: the run records no answer, and the record's `bounds`
field says which bound fired, what was spent, and what landed after the stop.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any
from uuid import UUID

import yaml
from langchain.agents.middleware import AgentMiddleware
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import ToolMessage
from langgraph.runtime import RunControl

from inquest.approvals import ApprovalLoop
from inquest.records import RATES, Rate, _call_cost

ROOT = Path(__file__).resolve().parents[1]
BOUNDS = ROOT / "bounds.yml"
# Chapter 4's measure: characters per provider token on the bundle's logs, the
# densest text Inquest sends, so a prompt estimated with it is not undercounted.
CHARS_PER_TOKEN = 1.96
TICK_SECONDS = 1.0

STOPPED = "Stopped: {reason}"
TASK_STOPPED = (
    "stopped: this task's budget of {limit} was spent; no report. Nothing the "
    "subagent found reached you; treat its lead as unchecked."
)
APPROVAL_STOPPED = "run stopped: {reason}"
WINDOW_REFUSED = (
    "{tenant}'s daily window is ${daily:.2f}; ${spent:.4f} spent today and a run may "
    "spend ${run:.2f}: no run started"
)
UNITS = ("model_calls", "tokens", "dollars", "active_seconds")


class BoundsError(ValueError):
    """A bounds file the module refuses: a number below its derivation, or a key it
    does not know. Raised before anything is built."""


class Stopped(Exception):
    """A run the stop ended. Raised at every callback after the pull."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class TaskStopped(Exception):
    """One task call over its own budget. Raised only in that subagent's callbacks;
    the main agent's TaskBudget turns it into the task's result."""

    def __init__(self, task: str, limit: str) -> None:
        super().__init__(f"task {task}: {limit}")
        self.task = task
        self.limit = limit


# -- the file --


@dataclass(frozen=True)
class RunLimits:
    model_calls: int | None = None
    tokens: int | None = None
    dollars: float | None = None
    active_seconds: float | None = None


@dataclass(frozen=True)
class TaskLimits:
    model_calls: int | None = None
    seconds: float | None = None


def worst_call(rate: Rate, prompt: int, output: int) -> float:
    """The most one call can be billed: every prompt token at the dearest rate it can
    carry below or past the price step (a cache write, if that costs more than plain
    input), and every output token the call may ask for."""
    long = rate.long_above is not None and prompt > rate.long_above
    r_in = rate.long_input if long else rate.input
    r_out = rate.long_output if long else rate.output
    return (prompt * r_in * max(1.0, rate.cache_write_x) + output * r_out) / 1e6


@dataclass(frozen=True)
class Bounds:
    run: RunLimits
    task: TaskLimits = TaskLimits()
    request_timeout: float | None = None
    derive: Mapping[str, Any] = field(default_factory=dict)
    steps_per_call: int = 4
    margin: int = 20
    tenants: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    daily_dollars: float | None = None
    hash: str = ""

    @classmethod
    def load(cls, path: Path = BOUNDS, tenant: str | None = None) -> Bounds:
        raw = path.read_bytes()
        data = yaml.safe_load(raw) or {}
        known = {"version", "derive", "run", "task", "call", "recursion", "tenants"}
        if unknown := sorted(set(data) - known):
            raise BoundsError(f"bounds.yml: unknown keys {unknown}")
        bounds = cls(
            run=RunLimits(**(data.get("run") or {})),
            task=TaskLimits(**(data.get("task") or {})),
            request_timeout=(data.get("call") or {}).get("request_timeout"),
            derive=dict(data.get("derive") or {}),
            steps_per_call=int((data.get("recursion") or {}).get("steps_per_call", 4)),
            margin=int((data.get("recursion") or {}).get("margin", 20)),
            tenants={k: dict(v or {}) for k, v in (data.get("tenants") or {}).items()},
            hash=hashlib.sha256(raw).hexdigest()[:12],
        )
        bounds.check()
        for name in bounds.tenants:
            bounds.for_tenant(name).check()
        return bounds.for_tenant(tenant) if tenant else bounds

    def for_tenant(self, tenant: str) -> Bounds:
        """The bounds a TENANT's run gets: its overrides on the file's numbers."""
        over = self.tenants.get(tenant)
        if not over:
            return self
        return replace(
            self,
            run=replace(self.run, **(over.get("run") or {})),
            task=replace(self.task, **(over.get("task") or {})),
            derive={**self.derive, **(over.get("derive") or {})},
            daily_dollars=over.get("daily_dollars"),
        )

    # -- the derivations --

    def derived(self) -> dict[str, float]:
        """Each run number as the declared work gives it."""
        d = self.derive
        if not d:
            return {}
        calls = int(d["main_turns"]) + int(d["delegations"]) * int(self.task.model_calls or 0)
        n = self.run.model_calls or calls
        rate = RATES[str(d["model"])]
        per_call = worst_call(rate, int(d["largest_prompt"]), int(d["max_output_tokens"]))
        waves = -(-int(d["delegations"]) // max(int(d.get("concurrent", 1)), 1))
        return {
            "model_calls": calls,
            "tokens": n * (int(d["largest_prompt"]) + int(d["max_output_tokens"])),
            "dollars": round(n * per_call, 4),
            "active_seconds": waves * float(self.task.seconds or 0) + float(d.get("main_seconds", 0)),
            "per_call_dollars": round(per_call, 5),
        }

    def check(self) -> None:
        """Refuse a run number below what the declared work needs: such a bound would
        stop a run doing only what Inquest declares."""
        derived = self.derived()
        for unit in UNITS:
            value = getattr(self.run, unit)
            if value is not None and unit in derived and value < derived[unit]:
                raise BoundsError(
                    f"run.{unit} is {value}, below its derivation {derived[unit]}: a run "
                    "doing only the declared work would be stopped"
                )

    @property
    def recursion_limit(self) -> int | None:
        """Main's limit, derived: the run's model calls at the measured steps per
        call, plus a margin."""
        if self.run.model_calls is None:
            return None
        return self.run.model_calls * self.steps_per_call + self.margin

    def __fingerprint__(self) -> str:
        return f"bounds:{self.hash}" if self.hash else "bounds:inline"

    def as_dict(self) -> dict[str, Any]:
        return {"run": asdict(self.run), "task": asdict(self.task),
                "request_timeout": self.request_timeout, "recursion_limit": self.recursion_limit,
                "daily_dollars": self.daily_dollars, "hash": self.hash}


def _waves(d: Mapping[str, Any]) -> str:
    n = -(-int(d["delegations"]) // max(int(d.get("concurrent", 1)), 1))
    return f"{n} wave{'s' if n != 1 else ''}"


def show_lines(path: Path = BOUNDS) -> list[str]:
    """`inquest bounds show`: every number with the line it comes from."""
    b = Bounds.load(path)
    lines = [f"bounds.yml {b.hash}: derived from the declared work; the records are the check"]

    def block(name: str, bb: Bounds) -> None:
        d, dv = bb.derive, bb.derived()
        lines.append(f"{name}:")
        lines.append(
            f"  model_calls     {bb.run.model_calls:>12,}  >= {d['main_turns']} main turns + "
            f"{d['delegations']} delegations x {bb.task.model_calls} = {dv['model_calls']}"
        )
        lines.append(
            f"  tokens          {bb.run.tokens:>12,}  >= {bb.run.model_calls} calls x "
            f"({d['largest_prompt']:,} prompt + {d['max_output_tokens']:,} output)"
        )
        lines.append(
            f"  dollars         {bb.run.dollars:>12.2f}  >= {bb.run.model_calls} calls x "
            f"${dv['per_call_dollars']:.5f} (the dearest call on {d['model']})"
        )
        lines.append(
            f"  active_seconds  {bb.run.active_seconds:>12g}  >= "
            f"{_waves(d)} x "
            f"{bb.task.seconds:g} s + {d.get('main_seconds', 0)} s of main turns"
        )
        if bb.daily_dollars is not None:
            lines.append(f"  daily window    {bb.daily_dollars:>12.2f}  dollars a day for the tenant")

    block("every run", b)
    lines.append(f"per task call: model_calls {b.task.model_calls}, seconds {b.task.seconds:g}")
    lines.append(f"per model call: request timeout {b.request_timeout:g} s")
    lines.append(
        f"main's recursion limit: {b.run.model_calls} calls x {b.steps_per_call} steps + "
        f"{b.margin} = {b.recursion_limit}; every subagent keeps 9,999"
    )
    for tenant in b.tenants:
        block(f"tenant {tenant}", b.for_tenant(tenant))
    return lines


# -- measuring a call before it is made --


def _text(value: Any) -> int:
    if isinstance(value, str):
        return len(value)
    return len(json.dumps(value, default=str))


def estimate_tokens(messages: Sequence[Sequence[Any]], params: Mapping[str, Any] | None = None,
                    chars_per_token: float = CHARS_PER_TOKEN) -> int:
    """The prompt a call is about to send, in tokens, from its text and its tool
    schemas at CHARS_PER_TOKEN. An estimate, on the high side for prose."""
    chars = 0
    for batch in messages:
        for m in batch:
            chars += _text(getattr(m, "content", ""))
            for tc in getattr(m, "tool_calls", None) or []:
                chars += _text(tc.get("args") or {})
    chars += _text((params or {}).get("tools") or [])
    return int(chars / chars_per_token) + 1


def _usage(response: Any) -> tuple[int, int, int, int]:
    prompt = out = read = write = 0
    for generations in response.generations:
        for g in generations:
            usage = getattr(getattr(g, "message", None), "usage_metadata", None) or {}
            details = usage.get("input_token_details") or {}
            prompt += int(usage.get("input_tokens", 0))
            out += int(usage.get("output_tokens", 0))
            read += int(details.get("cache_read") or 0)
            write += int(details.get("cache_creation") or 0) + sum(
                int(details.get(k) or 0)
                for k in ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens"))
    return prompt, out, read, write


# -- the stop --


class RunStop:
    """One per run. `pull` sets the reason once and drains the run's control; every
    later callback the meter sees raises `Stopped`. What lands after the pull is
    counted by kind, with the time of the last landing."""

    def __init__(self, clock: Callable[[], float] = time.monotonic,
                 actions: Callable[[], Mapping[str, int]] | None = None) -> None:
        self.clock = clock
        self.control = RunControl()
        self.reason: str | None = None
        self.bound: str | None = None
        self.pulled_at: float | None = None
        self.started = clock()
        self.actions = actions
        self.actions_at_pull: dict[str, int] = {}
        self.landed: Counter[str] = Counter()
        self.last_landing: float | None = None
        self.reaped: list[str] = []
        self.left_running: int | None = None
        self._lock = threading.Lock()
        self._timers: list[threading.Timer] = []

    def pull(self, bound: str, detail: str = "") -> bool:
        """Stop the run. True the first time; a second pull changes nothing."""
        with self._lock:
            if self.reason is not None:
                return False
            self.bound = bound
            self.reason = f"{bound}{': ' + detail if detail else ''}"
            self.pulled_at = self.clock()
            if self.actions is not None:
                self.actions_at_pull = dict(self.actions())
        self.control.request_drain(self.reason)
        return True

    def check(self, refused: str = "") -> None:
        if self.reason is not None:
            if refused:
                self.land(refused)
            raise Stopped(self.reason)

    def land(self, kind: str) -> None:
        with self._lock:
            self.landed[kind] += 1
            self.last_landing = self.clock()

    def after(self, seconds: float, bound: str = "operator") -> None:
        """Pull in SECONDS (the operator's stop, timed)."""
        t = threading.Timer(seconds, self.pull, args=(bound,))
        t.daemon = True
        self._timers.append(t)
        t.start()

    def close(self) -> None:
        for t in self._timers:
            t.cancel()

    def reap_server(self, url: str | None, parent: str, settle: float = 0.5) -> None:
        """Chapter 9's reap against the server, called from run_incident's finally:
        every unfinished run under PARENT's tasks is cancelled, on every way out."""
        if not url or not parent:
            return
        from langgraph_sdk import get_sync_client

        from inquest.async_server import unfinished
        from inquest.supervise import _headers, reap

        self.reaped = reap(url, parent)
        client = get_sync_client(url=url, headers=_headers())
        left = unfinished(client, parent)
        for _ in range(10):  # a cancel is a request: give each run its next step
            if not left:
                break
            time.sleep(settle)
            left = unfinished(client, parent)
        self.left_running = len(left)

    def report(self) -> dict[str, Any]:
        now = dict(self.actions()) if self.actions is not None else {}
        acted = {k: n - self.actions_at_pull.get(k, 0) for k, n in now.items()
                 if self.reason is not None and n > self.actions_at_pull.get(k, 0)}
        return {
            "fired": self.bound,
            "reason": self.reason,
            "pulled_s": None if self.pulled_at is None else round(self.pulled_at - self.started, 3),
            "after": {
                **dict(self.landed),
                "actions": sum(acted.values()),
                "server_runs_left": self.left_running,
                "last_landing_s": (None if self.last_landing is None or self.pulled_at is None
                                   else round(self.last_landing - self.pulled_at, 3)),
            },
            "reaped": list(self.reaped),
        }


# -- the meter and the check --


@dataclass
class TaskMeter:
    task: str
    agent: str = ""
    calls: int = 0
    started: float | None = None
    ended: float | None = None
    stopped: str | None = None


class RunMeter(BaseCallbackHandler):
    """The run's meter: one callback, every in-process agent, every task call, every
    resume. Before each model call it reserves the call's worst case (its prompt,
    measured, and the output it may ask for) and pulls the stop if that would carry
    the run past a bound; when the call returns, the reservation is settled at its
    usage. A call that never returns stays charged at its reservation."""

    raise_error = True
    run_inline = True

    def __init__(self, bounds: Bounds, stop: RunStop, model: str = "claude-haiku-5-5",
                 *, chars_per_token: float = CHARS_PER_TOKEN, stop_after: str | None = None) -> None:
        super().__init__()
        self.bounds = bounds
        self.stop = stop
        self.rate = RATES.get(model, Rate(0.0, 0.0))
        self.chars_per_token = chars_per_token
        self.max_output = int(bounds.derive.get("max_output_tokens", 0) or 0)
        self.calls = 0
        self.tokens = 0
        self.dollars = 0.0
        self.reserved: dict[UUID, tuple[int, float, str, str | None]] = {}
        self.by_agent: Counter[str] = Counter()
        self.dollars_by_agent: dict[str, float] = defaultdict(float)
        self.tasks: dict[str, TaskMeter] = {}
        self.waited = 0.0
        self._wait_from: float | None = None
        self._lock = threading.RLock()
        self._timer: threading.Thread | None = None
        self._done = threading.Event()
        self.trigger = _trigger(stop_after)
        self._triggered = False

    # -- time --

    def active(self) -> float:
        now = self.stop.clock()
        waiting = now - self._wait_from if self._wait_from is not None else 0.0
        return now - self.stop.started - self.waited - waiting

    @contextlib.contextmanager
    def waiting(self) -> Iterator[None]:
        """Time spent here (an approver deciding) is not agent-active time."""
        self._wait_from = self.stop.clock()
        try:
            yield
        finally:
            self.waited += self.stop.clock() - self._wait_from
            self._wait_from = None

    def tick(self) -> None:
        """The clock's checks, on every callback and on the timer."""
        limit = self.bounds.run.active_seconds
        if limit is not None and self.active() > limit:
            self.stop.pull("active_seconds", f"{limit:g} s")
        tlimit = self.bounds.task.seconds
        if tlimit is not None:
            now = self.stop.clock()
            for t in list(self.tasks.values()):
                if t.started is not None and t.ended is None and t.stopped is None \
                        and now - t.started > tlimit:
                    t.stopped = f"{tlimit:g} seconds"

    def start(self, every: float = TICK_SECONDS) -> None:
        def run() -> None:
            while not self._done.wait(every):
                self.tick()

        self._timer = threading.Thread(target=run, name="run meter", daemon=True)
        self._timer.start()

    def close(self) -> None:
        self._done.set()
        self.stop.close()

    # -- tasks (TaskBudget calls these) --

    def task_started(self, task: str, agent: str) -> None:
        with self._lock:
            self.tasks[task] = TaskMeter(task, agent, started=self.stop.clock())

    def task_ended(self, task: str) -> None:
        with self._lock:
            if task in self.tasks:
                self.tasks[task].ended = self.stop.clock()

    def _task_check(self, metadata: Mapping[str, Any] | None) -> TaskMeter | None:
        task = (metadata or {}).get("lc_subagent_tool_call_id")
        if not task:
            return None
        meter = self.tasks.setdefault(str(task), TaskMeter(str(task), started=self.stop.clock()))
        if meter.stopped:
            raise TaskStopped(meter.task, meter.stopped)
        return meter

    def _check(self, metadata: Mapping[str, Any] | None, refused: str) -> TaskMeter | None:
        self.tick()
        self.stop.check(refused)
        return self._task_check(metadata)

    # -- the callbacks --

    def on_chat_model_start(self, serialized: Any, messages: Any, *, run_id: UUID,
                            metadata: dict[str, Any] | None = None, **kwargs: Any) -> None:
        task = self._check(metadata, "model_calls_refused")
        agent = (metadata or {}).get("lc_agent_name") or "main"
        params = kwargs.get("invocation_params") or {}
        prompt = estimate_tokens(messages, params, self.chars_per_token)
        out = int(params.get("max_tokens") or self.max_output)
        tokens, dollars = prompt + out, worst_call(self.rate, prompt, out)
        run = self.bounds.run
        with self._lock:
            held_t = sum(r[0] for r in self.reserved.values())
            held_d = sum(r[1] for r in self.reserved.values())
            if run.model_calls is not None and self.calls + 1 > run.model_calls:
                self.stop.pull("model_calls", f"{run.model_calls} calls")
            elif run.tokens is not None and self.tokens + held_t + tokens > run.tokens:
                self.stop.pull("tokens", f"{run.tokens:,} tokens")
            elif run.dollars is not None and self.dollars + held_d + dollars > run.dollars:
                self.stop.pull("dollars", f"${run.dollars:.2f}")
            elif task is not None and self.bounds.task.model_calls is not None \
                    and task.calls + 1 > self.bounds.task.model_calls:
                task.stopped = f"{self.bounds.task.model_calls} model calls"
            else:
                self.calls += 1
                self.by_agent[agent] += 1
                if task is not None:
                    task.calls += 1
                    task.agent = agent
                self.reserved[run_id] = (tokens, dollars, agent, task.task if task else None)
        self.stop.check("model_calls_refused")
        if task is not None and task.stopped:
            raise TaskStopped(task.task, task.stopped)

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        prompt, out, read, write = _usage(response)
        with self._lock:
            held = self.reserved.pop(run_id, None)
            agent = held[2] if held else "main"
            spent = _call_cost(self.rate, prompt, out, read, write)
            self.tokens += prompt + out
            self.dollars += spent
            self.dollars_by_agent[agent] += spent
        if self.stop.reason is not None:
            self.stop.land("model_calls_landed")

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        # A call that did not return is charged at its reservation: it may be billed.
        with self._lock:
            held = self.reserved.pop(run_id, None)
            if held is not None:
                self.tokens += held[0]
                self.dollars += held[1]
                self.dollars_by_agent[held[2]] += held[1]

    def on_tool_start(self, serialized: Any, input_str: str, *, run_id: UUID,
                      metadata: dict[str, Any] | None = None, **kwargs: Any) -> None:
        self._check(metadata, "tool_calls_refused")
        name = str((serialized or {}).get("name", ""))
        if self.trigger and name == self.trigger[0] and not self._triggered:
            self._triggered = True
            self.stop.after(self.trigger[1])

    def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        if self.stop.reason is not None:
            self.stop.land("tool_calls_landed")

    def on_chain_start(self, serialized: Any, inputs: Any, *, run_id: UUID,
                       metadata: dict[str, Any] | None = None, **kwargs: Any) -> None:
        self._check(metadata, "")

    def report(self) -> dict[str, Any]:
        return {
            "budget": self.bounds.as_dict(),
            "spend": {"model_calls": self.calls, "tokens": self.tokens,
                      "dollars": round(self.dollars, 6), "active_seconds": round(self.active(), 1),
                      "waited_seconds": round(self.waited, 1)},
            "by_agent": dict(self.by_agent),
            "dollars_by_agent": {k: round(v, 6) for k, v in self.dollars_by_agent.items()},
            "tasks_stopped": [{"task": t.task, "agent": t.agent, "calls": t.calls, "limit": t.stopped}
                              for t in self.tasks.values() if t.stopped],
            **self.stop.report(),
        }


def _trigger(spec: str | None) -> tuple[str, float] | None:
    """`task+3s` or `launch+3s`: the operator's stop, that many seconds after the
    run's first task call or first async launch."""
    if not spec:
        return None
    event, _, delay = spec.partition("+")
    tools = {"task": "task", "launch": "start_async_task"}
    if event not in tools or not delay.endswith("s"):
        raise BoundsError(f"--stop-after is task+Ns or launch+Ns, not {spec!r}")
    return tools[event], float(delay[:-1])


class TaskBudget(AgentMiddleware):
    """On the main agent: times each task call for the meter, and turns a task stopped
    by its own budget into a result that says no report came back."""

    def __init__(self, meter: RunMeter) -> None:
        super().__init__()
        self.meter = meter

    def _stopped(self, call: Mapping[str, Any], exc: TaskStopped) -> ToolMessage:
        return ToolMessage(content=TASK_STOPPED.format(limit=exc.limit), tool_call_id=call["id"],
                           name="task", status="error")

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        call = request.tool_call
        if call["name"] != "task":
            return handler(request)
        self.meter.task_started(call["id"], str((call.get("args") or {}).get("subagent_type", "")))
        try:
            return handler(request)
        except TaskStopped as exc:
            if exc.task != call["id"]:
                raise
            return self._stopped(call, exc)
        finally:
            self.meter.task_ended(call["id"])

    async def awrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        call = request.tool_call
        if call["name"] != "task":
            return await handler(request)
        self.meter.task_started(call["id"], str((call.get("args") or {}).get("subagent_type", "")))
        try:
            return await handler(request)
        except TaskStopped as exc:
            if exc.task != call["id"]:
                raise
            return self._stopped(call, exc)
        finally:
            self.meter.task_ended(call["id"])


class BoundedLoop(ApprovalLoop):
    """Chapter 13's loop under the run's budget: the approver's wait is not
    agent-active time, and a request pending when the stop is pulled is answered
    reject with the stop's reason; the resume that carries it raises at its first
    step, so the rejected call never runs."""

    def __init__(self, *args: Any, stop: RunStop, meter: RunMeter, **kw: Any) -> None:
        super().__init__(*args, **kw)
        self.stop = stop
        self.meter = meter

    def _decide(self, interrupt: str, index: int, action: Mapping[str, Any],
                review: Mapping[str, Any], ran: list[str]) -> dict[str, Any]:
        if self.stop.reason is None:
            with self.meter.waiting():
                decision = super()._decide(interrupt, index, action, review, ran)
            if self.stop.reason is None:
                return decision
            entry = self.requests[-1]
        else:
            entry = {"interrupt": interrupt, "index": index, "agent": "unknown",
                     "tool": str(action["name"]), "args": json.dumps(action.get("args") or {})[:300],
                     "asked": [], "expired": False, "refused": "", "ran_before_answer": ran,
                     "card": {}}
            self.requests.append(entry)
        reason = APPROVAL_STOPPED.format(reason=self.stop.reason)
        entry.update(decision="reject", reason=reason, stopped=True)
        return {"type": "reject", "message": reason}


def set_request_timeout(model: Any, seconds: float | None) -> None:
    """Give the chat client a request timeout. ChatAnthropic's default is None, which
    replaces the SDK's own; a hung call then waits for ever."""
    if seconds is not None and hasattr(model, "default_request_timeout"):
        model.default_request_timeout = seconds


# -- the tenant's daily window --


def refuse_window(bounds: Bounds, tenant: str, spent_today: float) -> str | None:
    """The refusal, before any run starts, if the tenant's spend today plus the run's
    own dollar bound would pass its daily window; None if the run may start."""
    daily, run = bounds.daily_dollars, bounds.run.dollars
    if daily is None or run is None or spent_today + run <= daily:
        return None
    return WINDOW_REFUSED.format(tenant=tenant, daily=daily, spent=spent_today, run=run)


# -- ledger readers (Chapter 14's own rows, read per build by inspect_defaults) --


def task_budget_of(agent: Any) -> TaskBudget | None:
    """The main agent's TaskBudget, read from its tool-call chain; None on a build
    without the run's budget. Its meter holds the bounds and the stop."""
    from inquest.ledger import tool_wrappers

    return next((m for m in tool_wrappers(agent)["main"] if isinstance(m, TaskBudget)), None)


def recursion_limit_value(agent: Any) -> str:
    """own.recursion_limit: the step limit per graph, the main agent's derived from the
    run's budget on a bounded build (set on every invoke), every subagent's as bound."""
    from inquest.delegate import agent_graphs

    budget = task_budget_of(agent)
    bound = int(agent.config.get("recursion_limit") or 0)
    if budget is None or budget.meter.bounds.recursion_limit is None:
        return f"{bound:,}"
    subs = sorted({int(g.config.get("recursion_limit") or 0)
                   for name, g in agent_graphs(agent).items() if name != "main"})
    held = ", ".join(f"{n:,}" for n in subs) or "none"
    return (f"main's limit derived as {budget.meter.bounds.recursion_limit} on every invoke, "
            f"every subagent at {held}")


def run_bounds_value(agent: Any) -> str:
    """own.run_bounds: what one run may spend, across every agent, task call and
    resume."""
    budget = task_budget_of(agent)
    if budget is None:
        return "none"
    b = budget.meter.bounds
    run = b.run
    parts = [f"{run.model_calls} calls" if run.model_calls is not None else "",
             f"{run.tokens:,} tokens" if run.tokens is not None else "",
             f"${run.dollars:.2f}" if run.dollars is not None else "",
             f"{run.active_seconds:g} active seconds" if run.active_seconds is not None else ""]
    return (f"bounds.yml: {', '.join(p for p in parts if p)}, one meter for "
            "every agent, task call, and resume, checked before each call")


def subagent_budget_value(agent: Any) -> str:
    """own.subagent_budget: what one task call may spend, ended with a stated result."""
    budget = task_budget_of(agent)
    if budget is None:
        return "none"
    task = budget.meter.bounds.task
    parts = [f"{task.model_calls} calls" if task.model_calls is not None else "",
             f"{task.seconds:g} seconds" if task.seconds is not None else ""]
    if not any(parts):
        return "none"
    return f"{' and '.join(p for p in parts if p)} per task call, ended with a stated result"


def run_deadline_value(model: Any, agent: Any) -> str:
    """own.run_deadline: the run's agent-active clock and the chat client's request
    timeout."""
    budget = task_budget_of(agent)
    seconds = budget.meter.bounds.run.active_seconds if budget is not None else None
    timeout = getattr(model, "default_request_timeout", None)
    parts = []
    if seconds is not None:
        parts.append(f"{seconds:g} agent-active seconds, approval waits excluded")
    if isinstance(timeout, (int, float)):
        parts.append(f"a {timeout:g}-second request timeout")
    return ", and ".join(parts) if parts else "none"


def stop_reach_value(agent: Any) -> str:
    """own.stop_reach: what one pull of the run's stop reaches."""
    from inquest.approvals import hitl_of

    if task_budget_of(agent) is None:
        return "none"
    gated = any(m is not None for m in hitl_of(agent).values())
    return ("one RunStop: a raise at every later callback, a drain, "
            + ("the pending approval rejected, " if gated else "")
            + "and the reap in a finally")


# -- the replay --


@dataclass
class Replayed:
    fired: str | None = None
    at_call: int | None = None
    tasks: int = 0
    totals_only: bool = False


def replay_one(record: Mapping[str, Any], bounds: Bounds) -> Replayed:
    """What BOUNDS would have done to one stored run, call by call from its
    trajectory (and its server calls, on an async arm): the first run bound the next
    call would cross, the call it would stop before, and how many task segments the
    per-task bound would have ended. A record with no trajectory is replayed on its
    totals and marked."""
    tenant = bounds.for_tenant(str(record.get("tenant", "halyard")))
    run = tenant.run
    rate = RATES.get(str(record.get("model")), Rate(0.0, 0.0))
    max_out = int(tenant.derive.get("max_output_tokens", 0) or 0)
    calls = list(record.get("trajectory") or [])
    calls += [c for t in record.get("async_tasks") or [] for c in t.get("calls") or []]
    out = Replayed()
    if not calls:
        out.totals_only = True
        if run.model_calls is not None and int(record.get("model_calls") or 0) > run.model_calls:
            out.fired = "model_calls"
        elif run.tokens is not None and int(record.get("input_tokens") or 0) + int(record.get("output_tokens") or 0) > run.tokens:
            out.fired = "tokens"
        elif run.dollars is not None and float(record.get("cost_usd") or 0) > run.dollars:
            out.fired = "dollars"
    tokens, dollars, segment = 0, 0.0, Counter[str]()
    for i, c in enumerate(calls, 1):
        prompt = int(c.get("input_tokens", 0))
        if run.model_calls is not None and i > run.model_calls:
            out.fired, out.at_call = "model_calls", i
        elif run.tokens is not None and tokens + prompt + max_out > run.tokens:
            out.fired, out.at_call = "tokens", i
        elif run.dollars is not None and dollars + worst_call(rate, prompt, max_out) > run.dollars:
            out.fired, out.at_call = "dollars", i
        if out.fired:
            break
        agent = str(c.get("agent", "server"))
        if agent == "main":
            segment.clear()
        else:
            segment[agent] += 1
            if tenant.task.model_calls is not None and segment[agent] == tenant.task.model_calls + 1:
                out.tasks += 1
        tokens += prompt + int(c.get("output_tokens", 0))
        dollars += _call_cost(rate, prompt, int(c.get("output_tokens", 0)),
                              int(c.get("cache_read", 0)), int(c.get("cache_write", 0)))
    if out.fired is None and run.active_seconds is not None \
            and float(record.get("seconds") or 0) > run.active_seconds:
        out.fired = "active_seconds"
    return out


def replay_lines(paths: Sequence[str], bounds_path: Path = BOUNDS) -> list[str]:
    """`inquest bounds replay`: per file, what each bound would have stopped."""
    from inquest.records import read

    bounds = Bounds.load(bounds_path)
    lines = [f"replay of bounds.yml {bounds.hash} over {len(paths)} files: a run bound stops the run "
             "before the call that would cross it; a task segment is a subagent's calls between two "
             "main-agent calls; active_seconds is read from the run's total seconds"]
    total: Counter[str] = Counter()
    n_all = tasks_all = 0
    stopped_rows: list[str] = []
    task_rows: list[str] = []
    for spec in paths:
        path, _, arm = spec.partition("@")
        rows = [r for r in read(Path(path)) if "model" in r and "incident" in r
                and (not arm or r.get("arm") == arm) and r.get("arm") != "warmup"]
        fired: Counter[str] = Counter()
        tasks = totals = 0
        for r in rows:
            rep = replay_one(r, bounds)
            tasks += rep.tasks
            totals += rep.totals_only
            if rep.tasks:
                task_rows.append(f"  {Path(path).as_posix()} {r['incident']} {r['arm']} r{r['repeat']}: "
                                 f"{rep.tasks} segment(s); correct={r.get('correct')}")
            if rep.fired:
                fired[rep.fired] += 1
                stopped_rows.append(
                    f"  {Path(path).as_posix()} {r['incident']} {r['arm']} r{r['repeat']}: "
                    f"{rep.fired}" + (f" before call {rep.at_call}" if rep.at_call else "")
                    + f"; ran {r.get('model_calls')} calls, ${float(r.get('cost_usd') or 0):.4f}, "
                    f"{r.get('seconds')} s; correct={r.get('correct')}"
                    + (f"; error={str(r.get('error'))[:60]}" if r.get("error") else ""))
        n_all += len(rows)
        tasks_all += tasks
        total.update(fired)
        if rows:
            lines.append(
                f"{Path(path).as_posix()}{'@' + arm if arm else ''}: {len(rows)} runs; stopped "
                + (", ".join(f"{k} {v}" for k, v in sorted(fired.items())) or "none")
                + f"; task segments ended {tasks}" + (f"; {totals} on totals only" if totals else ""))
    lines.append(f"all: {n_all} runs; stopped "
                 + (", ".join(f"{k} {v}" for k, v in sorted(total.items())) or "none")
                 + f"; task segments ended {tasks_all}")
    lines.append("runs a bound would have stopped:")
    lines += stopped_rows or ["  none"]
    lines.append("runs with a task segment over the per-task bound (on an async arm, each subagent "
                 "type's server calls count as one segment, so this is an upper bound):")
    lines += task_rows or ["  none"]
    return lines


def outcome_lines(paths: Sequence[str]) -> list[str]:
    """`inquest bounds outcomes`: per run, what it spent to its end or its stop, which
    bound fired, and what landed after the pull."""
    from inquest.records import read

    lines = ["per run: arm, incident, repeat, correct, model calls, tokens, dollars, seconds, "
             "the bound that fired, and what landed after the pull"]
    for path in paths:
        rows = [r for r in read(Path(path)) if "model" in r and r.get("arm") != "warmup"]
        lines.append(f"{Path(path).as_posix()}: {len(rows)} runs")
        for r in rows:
            b = r.get("bounds") or {}
            after = b.get("after") or {}
            watchdog = ((r.get("notes") or {}).get("watchdog") or {}).get("tripped")
            lines.append(
                f"  {r['arm']} {r['incident']} r{r['repeat']}: correct={r['correct']} "
                f"calls={r['model_calls']} tokens={int(r['input_tokens']) + int(r['output_tokens']):,} "
                f"${float(r['cost_usd']):.4f} {r['seconds']} s; "
                + (f"fired {b.get('fired')} at {b.get('pulled_s')} s; after the pull: "
                   + ", ".join(f"{k} {v}" for k, v in sorted(after.items()) if v is not None)
                   if b.get("fired") else ("watchdog: " + str(watchdog) if watchdog else
                                           ("no bound fired" if b else "no bounds")))
                + (f"; tasks stopped {len(b.get('tasks_stopped') or [])}" if b.get("tasks_stopped") else ""))
    return lines


def nearest_rank(values: Sequence[int], pct: int) -> int:
    """The nearest-rank percentile: the smallest value with at least PCT percent of
    the values at or below it."""
    ordered = sorted(values)
    return ordered[max(1, -(-len(ordered) * pct // 100)) - 1]


def call_distribution_lines(paths: Sequence[str], model: str = "claude-haiku-5-5") -> list[str]:
    """`inquest bounds calls`: model calls per stored run on one model, warm-ups left
    out: the population, the median, the 99th percentile (nearest rank), and the
    largest run that ended without an error."""
    from statistics import median

    from inquest.records import read

    lines = [f"model calls per run on {model}, warm-ups left out; 99th percentile by nearest rank"]
    rows: list[dict[str, Any]] = []
    for path in paths:
        kept = [r for r in read(Path(path)) if r.get("model") == model and "model_calls" in r
                and r.get("arm") != "warmup"]
        if kept:
            lines.append(f"{Path(path).as_posix()}: {len(kept)} runs")
        rows += kept
    if not rows:
        return [*lines, "all: 0 runs"]
    calls = [int(r["model_calls"]) for r in rows]
    incident = sum(1 for r in rows if "incident" in r)
    clean = [int(r["model_calls"]) for r in rows if not r.get("error")]
    lines.append(f"all: {len(rows):,} runs ({incident:,} incident runs, {len(rows) - incident:,} other)")
    lines.append(f"median {median(calls):g} calls; 99th percentile {nearest_rank(calls, 99)}; "
                 f"largest without an error {max(clean) if clean else 'none'}")
    return lines


__all__ = [
    "APPROVAL_STOPPED", "BOUNDS", "Bounds", "BoundsError", "BoundedLoop", "RunLimits", "RunMeter",
    "RunStop", "STOPPED", "Stopped", "TASK_STOPPED", "TaskBudget", "TaskLimits", "TaskStopped",
    "call_distribution_lines", "nearest_rank",
    "estimate_tokens", "outcome_lines", "refuse_window", "replay_lines", "replay_one",
    "recursion_limit_value", "run_bounds_value", "run_deadline_value", "set_request_timeout",
    "show_lines", "stop_reach_value", "subagent_budget_value", "task_budget_of", "worst_call",
]
