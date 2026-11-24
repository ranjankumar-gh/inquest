"""Chapter 14's stop drill: every bound and stop default the chapter reads from source,
each bound and the stop Inquest owns, and each negative control, on a scripted model,
with no key and no model call.

The default cases run the harness itself (`create_deep_agent`) on a rule-driven fake
model: the main agent follows a fixed plan of tool calls, and a declared subagent,
looper, calls `spin` a set number of times and then answers. Every call carries a
fixed usage, priced at the run model's rates. The rig logs when each model call and
each tool starts and ends, so what ran after a stop is counted from the rig, not from
the meter that pulled it. The async case runs on Chapter 9's local Agent Server with
its scripted worker. A control is a weaker check built to miss: it passes when it
does miss, so its printed verdict is FAIL. Times are printed only as bounds checked
("within 1 s"), so two runs print the same file.
"""

from __future__ import annotations

import json
import socket
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from deepagents import create_deep_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_config
from langgraph.runtime import RunControl
from langgraph.types import Command

from inquest.bounds import (
    TASK_STOPPED,
    Bounds,
    BoundsError,
    BoundedLoop,
    RunLimits,
    RunMeter,
    RunStop,
    Stopped,
    TaskBudget,
    TaskLimits,
    estimate_tokens,
    refuse_window,
    worst_call,
)
from inquest.records import RATES

Result = tuple[dict[str, bool] | None, list[str]]
MODEL = "claude-haiku-5-5"  # whose rates price the scripted usage; never called
# Every scripted call reports its prompt as the meter measures it and 100 output
# tokens; the fake asks for no max_tokens, so a drill bound reserves DRILL_OUT.
DRILL_OUT = 100


def _usage_for(messages: Any) -> dict[str, int]:
    prompt = estimate_tokens([messages])
    return {"input_tokens": prompt, "output_tokens": DRILL_OUT, "total_tokens": prompt + DRILL_OUT}


# -- the rig: the harness on a rule-driven fake model --


class Rig:
    """One drill build's plan and log. MAIN is the main agent's turns, each a list of
    (tool, args) calls made in one message; looper spins SPINS times, each spin
    sleeping SLEEP seconds."""

    def __init__(self, main: Sequence[Sequence[tuple[str, dict[str, Any]]]], spins: int = 3,
                 sleep: float = 0.0) -> None:
        self.main = [list(t) for t in main]
        self.spins = spins
        self.sleep = sleep
        self.calls: Counter[str] = Counter()
        self.ran: Counter[str] = Counter()
        self.events: list[tuple[float, str, str]] = []
        self.limits_seen: list[Any] = []
        self.t0 = time.monotonic()
        self.n = 0
        self.lock = threading.Lock()
        self.model = RuleModel(rig=self)

    def now(self) -> float:
        return time.monotonic() - self.t0

    def log(self, who: str, what: str) -> None:
        with self.lock:
            self.events.append((self.now(), who, what))

    def next_id(self) -> str:
        with self.lock:
            self.n += 1
            return f"call_{self.n}"

    def tools(self) -> list[Any]:
        rig = self

        @tool
        def spin(n: int) -> str:
            """Check one more lead."""
            rig.limits_seen.append(get_config().get("recursion_limit"))
            rig.log("tool", "start")
            if rig.sleep:
                time.sleep(rig.sleep)
            with rig.lock:
                rig.ran["spin"] += 1
            rig.log("tool", "end")
            return f"lead {n} checked; another service looks slightly elevated"

        @tool
        def slow(seconds: float) -> str:
            """A slow check."""
            rig.log("tool", "start")
            time.sleep(seconds)
            with rig.lock:
                rig.ran["slow"] += 1
            rig.log("tool", "end")
            return "slow check done"

        @tool
        def boom(n: int) -> str:
            """A check that fails."""
            rig.log("tool", "start")
            raise RuntimeError("the check failed")

        return [spin, slow, boom]

    def build(self, *, middleware: Sequence[Any] = (), sub_mw: Sequence[Any] | None = None,
              checkpointer: bool = False, interrupt_on: Any = None, sub_tools: Sequence[str] = ("spin",)) -> Any:
        held = {t.name: t for t in self.tools()}
        spec: dict[str, Any] = {"name": "looper", "description": "Checks leads.", "system_prompt": "I AM SUB",
                                "tools": [held[t] for t in sub_tools]}
        if sub_mw is not None:
            spec["middleware"] = list(sub_mw)
        if interrupt_on is not None:
            spec["interrupt_on"] = {}
        kw: dict[str, Any] = dict(model=self.model, tools=list(held.values()), system_prompt="I AM MAIN",
                                  subagents=[spec], middleware=list(middleware))
        if checkpointer:
            kw["checkpointer"] = InMemorySaver()
        if interrupt_on is not None:
            kw["interrupt_on"] = interrupt_on
        return create_deep_agent(**kw)

    def after(self, at: float | None, what: str, who: str | None = None) -> int:
        """Events of kind WHAT (by WHO) that happened after AT, on the rig's clock."""
        if at is None:
            return 0
        return sum(1 for t, w, x in self.events if t > at and x == what and (who is None or w == who))


class RuleModel(GenericFakeChatModel):
    messages: Any = iter(())
    rig: Any = None

    def bind_tools(self, tools: Any, **kw: Any) -> Any:
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any) -> ChatResult:
        rig = self.rig
        system = " ".join(str(m.content) for m in messages if isinstance(m, SystemMessage))
        who = "sub" if "I AM SUB" in system else "main"
        with rig.lock:
            rig.calls[who] += 1
        rig.log(who, "model start")
        turns = sum(1 for m in messages if isinstance(m, AIMessage) and m.tool_calls)
        if who == "main" and turns < len(rig.main):
            calls = [{"name": n, "args": a, "id": rig.next_id(), "type": "tool_call"} for n, a in rig.main[turns]]
            msg = AIMessage(content="", tool_calls=calls, usage_metadata=_usage_for(messages))
        elif who == "sub" and turns < rig.spins:
            msg = AIMessage(content="", tool_calls=[{"name": "spin", "args": {"n": turns}, "id": rig.next_id(),
                                                      "type": "tool_call"}], usage_metadata=_usage_for(messages))
        else:
            last = [m for m in messages if isinstance(m, ToolMessage)]
            msg = AIMessage(content=f"{who} done; last tool said: {str(last[-1].content)[:120] if last else ''}",
                            usage_metadata=_usage_for(messages))
        rig.log(who, "model end")
        return ChatResult(generations=[ChatGeneration(message=msg)])


def task(desc: str = "check leads") -> tuple[str, dict[str, Any]]:
    return ("task", {"description": desc, "subagent_type": "looper"})


def spins(n: int, start: int = 0) -> list[list[tuple[str, dict[str, Any]]]]:
    return [[("spin", {"n": i})] for i in range(start, start + n)]


def invoke(agent: Any, cfg: dict[str, Any] | None = None, inp: Any = None, **kw: Any) -> Any:
    """The run's result, or the exception it raised (a result to read)."""
    inp = inp if inp is not None else {"messages": [HumanMessage("investigate")]}
    try:
        return agent.invoke(inp, config=cfg or {}, **kw)
    except Exception as exc:  # the drill reads what the caller saw
        return exc


def _last(out: Any) -> str:
    if isinstance(out, BaseException):
        return f"raised {type(out).__name__}: {str(out)[:90]}"
    return str(out["messages"][-1].content)[:110]


def _bounds(calls: int | None = None, tokens: int | None = None, dollars: float | None = None,
            seconds: float | None = None, task_calls: int | None = None, task_seconds: float | None = None) -> Bounds:
    return Bounds(run=RunLimits(calls, tokens, dollars, seconds), task=TaskLimits(task_calls, task_seconds),
                  derive={"max_output_tokens": DRILL_OUT})


class Bounded:
    """One bounded rig run, the way run_incident wires it: the meter in the callbacks,
    TaskBudget on main, the stop's control on invoke; any exception pulls the stop."""

    def __init__(self, rig: Rig, bounds: Bounds, every: float = 0.05, **build: Any) -> None:
        self.rig = rig
        self.stop = RunStop(clock=rig.now)
        self.meter = RunMeter(bounds, self.stop, MODEL)
        self.agent = rig.build(middleware=[TaskBudget(self.meter), *build.pop("middleware", [])], **build)
        self.every = every
        self.out: Any = None

    def cfg(self, thread: str = "t") -> dict[str, Any]:
        return {"callbacks": [self.meter], "configurable": {"thread_id": thread}}

    def go(self, loop: Any = None, settle: float = 0.6) -> Bounded:
        self.meter.start(self.every)
        try:
            if loop is not None:
                self.out = loop.run(self.agent, {"messages": [HumanMessage("investigate")]}, self.cfg(),
                                    control=self.stop.control)
            else:
                self.out = self.agent.invoke({"messages": [HumanMessage("investigate")]}, config=self.cfg(),
                                             control=self.stop.control)
        except Exception as exc:
            self.out = exc
            self.stop.pull("exception", type(exc).__name__)
        finally:
            self.meter.close()
        time.sleep(settle)  # anything still running shows in the log by now
        return self

    @property
    def at(self) -> float | None:
        return self.stop.pulled_at

    def started_after(self) -> tuple[int, int]:
        """Model calls and tool calls that started after the pull."""
        return self.rig.after(self.at, "model start"), self.rig.after(self.at, "start", "tool")

    def landed(self) -> int:
        """Calls in flight at the pull that finished after it."""
        return self.rig.after(self.at, "model end") + self.rig.after(self.at, "end", "tool")

    def last_within(self, seconds: float) -> bool:
        if self.at is None:
            return True
        last = max([t for t, _, _ in self.rig.events if t > self.at], default=self.at)
        return last - self.at <= seconds


# -- the defaults --


def per_graph_ceiling() -> Result:
    rig = Rig([[task()]])
    agent = rig.build()
    bound = agent.config.get("recursion_limit")
    invoke(agent, {"recursion_limit": 40})
    seen = sorted(set(rig.limits_seen))
    rig2 = Rig([[task()]], spins=30)
    out = invoke(rig2.build(), {"recursion_limit": 25})
    rig3 = Rig(spins(20))
    out3 = invoke(rig3.build(), {"recursion_limit": 25})
    checks = {
        "create_deep_agent binds 9,999": bound == 9999,
        "a subagent's tool reads 9,999 under the caller's 40": seen == [9999],
        "a subagent spins 30 times under the caller's 25 and finishes": not isinstance(out, BaseException)
        and rig2.calls["sub"] == 31,
        "the main agent spinning under the same 25 raises": type(out3).__name__ == "GraphRecursionError",
    }
    return checks, [f"bound {bound}; inside the subagent {seen}; under 25: subagent {rig2.calls['sub']} calls, "
                    f"main alone {rig3.calls['main']} calls then {type(out3).__name__}"]


def main_limit() -> Result:
    rig = Rig([[task()], [task()], *spins(2)], spins=6)
    out = invoke(rig.build(middleware=[ModelCallLimitMiddleware(run_limit=3)]))
    rig2 = Rig([[task()]], spins=6)
    invoke(rig2.build(middleware=[ModelCallLimitMiddleware(run_limit=3, exit_behavior="error")]))
    checks = {
        "run_limit=3 on main stops main at 3": rig.calls["main"] == 3,
        "the subagent's calls go past it": rig.calls["sub"] == 14,
        "the run ends with the limit's message as its reply": "Model call limits exceeded" in _last(out),
        "in middleware= it does not reach a declared subagent": rig2.calls["sub"] == 7,
    }
    return checks, [f"main {rig.calls['main']}, subagent {rig.calls['sub']}: {rig.calls.total()} model calls; "
                    f"reply: {_last(out)}"]


def spec_limit() -> Result:
    rig = Rig([[task()], [task()], [task()]], spins=6)
    out = invoke(rig.build(sub_mw=[ModelCallLimitMiddleware(run_limit=2)]))
    results = [str(m.content) for m in out["messages"] if isinstance(m, ToolMessage) and m.name == "task"] \
        if not isinstance(out, BaseException) else []
    checks = {
        "a limit on the spec counts each task call": rig.calls["sub"] == 6,
        "each task's result is the limit's message": len(results) == 3
        and all("Model call limits exceeded" in r for r in results),
        "main answers from it": not isinstance(out, BaseException),
    }
    return checks, [f"subagent {rig.calls['sub']} calls over 3 task calls; task result: {results[0][:60] if results else ''!r}"]


def restarts_on_resume() -> Result:
    counts = {}
    for name, mw in (("run_limit=2", ModelCallLimitMiddleware(run_limit=2)),
                     ("thread_limit=2", ModelCallLimitMiddleware(thread_limit=2))):
        rig = Rig(spins(4))
        agent = rig.build(middleware=[mw], checkpointer=True, interrupt_on={"spin": True})
        cfg = {"configurable": {"thread_id": name}}
        out = invoke(agent, cfg)
        for _ in range(4):
            if isinstance(out, BaseException) or not out.get("__interrupt__"):
                break
            out = invoke(agent, cfg, inp=Command(resume={"decisions": [{"type": "approve"}]}))
        counts[name] = rig.calls["main"]
    checks = {
        "run_limit=2 across four approvals: more than 2 model calls": counts["run_limit=2"] > 2,
        "thread_limit=2, checkpointed, stops at 2": counts["thread_limit=2"] == 2,
    }
    return checks, [f"main model calls: run_limit=2 {counts['run_limit=2']}, thread_limit=2 {counts['thread_limit=2']}"]


def tool_limit() -> Result:
    rig = Rig(spins(30))
    out = invoke(rig.build(middleware=[ToolCallLimitMiddleware(run_limit=2)]), {"recursion_limit": 200})
    errors = [m for m in out["messages"] if isinstance(m, ToolMessage) and m.status == "error"] \
        if not isinstance(out, BaseException) else []
    rig2 = Rig([[task()], [task()]], spins=8)
    invoke(rig2.build(middleware=[ToolCallLimitMiddleware(run_limit=2, exit_behavior="end")]))
    checks = {
        "'continue' blocks the tools and the model goes on": rig.calls["main"] == 31 and rig.ran["spin"] == 2,
        "each blocked call is an error result": len(errors) == 28,
        "task counts as one call however much the subagent does": rig2.calls["sub"] == 18,
    }
    return checks, [f"30 asks: {rig.calls['main']} model calls, {rig.ran['spin']} tool runs, {len(errors)} errors; "
                    f"two delegations under run_limit=2: subagent {rig2.calls['sub']} calls"]


class _Counter(BaseCallbackHandler):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def on_chat_model_start(self, serialized: Any, messages: Any, **kw: Any) -> None:
        self.calls += 1


class _Seen(AgentMiddleware):
    def __init__(self) -> None:
        super().__init__()
        self.n = 0

    def before_model(self, state: Any, runtime: Any) -> None:
        self.n += 1


def who_sees() -> Result:
    rig = Rig([[task()], [task()]], spins=4)
    seen, counter = _Seen(), _Counter()
    invoke(rig.build(middleware=[seen]), {"callbacks": [counter]})
    checks = {
        "a callback in config['callbacks'] sees every agent's calls": counter.calls == rig.calls.total(),
        "a middleware on main sees main's turns only": seen.n == rig.calls["main"],
    }
    return checks, [f"model calls {rig.calls.total()} (main {rig.calls['main']}); callback saw {counter.calls}, "
                    f"main's middleware {seen.n}"]


def sync_timeout() -> Result:
    rig = Rig([[task()]], spins=6, sleep=0.25)
    agent = rig.build()
    agent.step_timeout = 0.5
    out = invoke(agent)
    at = rig.now()
    time.sleep(0.4)
    checks = {
        "step_timeout raises TimeoutError": type(out).__name__ == "TimeoutError",
        "it raises after the subagent's work is done": rig.ran["spin"] == 6 and rig.after(at, "start", "tool") == 0,
    }
    return checks, [f"raised {type(out).__name__} after {rig.ran['spin']} of 6 spins and {rig.calls['sub']} subagent calls"]


class _After(AgentMiddleware):
    def __init__(self) -> None:
        super().__init__()
        self.ran = 0

    def after_agent(self, state: Any, runtime: Any) -> None:
        self.ran += 1


class _Raise(BaseCallbackHandler):
    raise_error = True

    def __init__(self, n: int) -> None:
        super().__init__()
        self.n, self.seen = n, 0

    def on_chat_model_start(self, serialized: Any, messages: Any, **kw: Any) -> None:
        self.seen += 1
        if self.seen > self.n:
            raise RuntimeError(f"budget: {self.n} calls")


def reap_path() -> Result:
    ran = {}
    after = _After()
    invoke(Rig(spins(10)).build(middleware=[ModelCallLimitMiddleware(run_limit=2), after]))
    ran["the limit middleware's 'end'"] = after.ran
    after = _After()
    invoke(Rig(spins(10)).build(middleware=[after]), {"callbacks": [_Raise(2)]})
    ran["a callback that raises"] = after.ran
    after = _After()
    invoke(Rig(spins(30)).build(middleware=[after]), {"recursion_limit": 10})
    ran["the recursion limit"] = after.ran
    after = _After()
    rig = Rig(spins(30), sleep=0.1)
    control = RunControl()
    threading.Timer(0.35, control.request_drain).start()
    invoke(rig.build(middleware=[after], checkpointer=True), {"configurable": {"thread_id": "a"}}, control=control)
    ran["a drain"] = after.ran
    checks = {
        "after_agent runs when the limit middleware ends the run": ran["the limit middleware's 'end'"] == 1,
        "it does not run when a callback raises": ran["a callback that raises"] == 0,
        "nor at the recursion limit": ran["the recursion limit"] == 0,
        "nor on a drain": ran["a drain"] == 0,
    }
    return checks, [f"after_agent ran: {', '.join(f'{k} {v}' for k, v in ran.items())}"]


def client_timeout() -> Result:
    from langchain_anthropic import ChatAnthropic

    chat: Any = ChatAnthropic
    model = chat(model_name=MODEL, api_key="not-a-key")
    checks = {
        "ChatAnthropic's request timeout defaults to None": model.default_request_timeout is None,
        "the client it builds has no timeout": model._client.timeout is None,
        "max_tokens defaults to the model profile's 128,000": model.max_tokens == 128000,
    }
    return checks, [f"default_request_timeout {model.default_request_timeout}; client timeout {model._client.timeout}; "
                    f"max_tokens {model.max_tokens:,}"]


def drain_reach() -> Result:
    out = {}
    for name, plan in (("one subagent", [[task()]]), ("two in one turn", [[task("a"), task("b")]])):
        rig = Rig(plan, spins=10, sleep=0.15)
        control = RunControl()
        threading.Timer(0.5, control.request_drain).start()
        res = invoke(rig.build(checkpointer=True), {"configurable": {"thread_id": name}}, control=control)
        at = rig.now()
        time.sleep(0.6)
        out[name] = (type(res).__name__, rig.calls["sub"], rig.after(at, "model start") + rig.after(at, "start", "tool"))
    checks = {
        "a drain stops one subagent at its next step": out["one subagent"][0] == "GraphDrained"
        and out["one subagent"][1] < 10,
        "and both of two in one turn": out["two in one turn"][0] == "GraphDrained" and out["two in one turn"][1] < 20,
        "nothing starts after the caller sees it": out["one subagent"][2] == 0 and out["two in one turn"][2] == 0,
    }
    return checks, [f"{k}: {v[0]} before the subagent's last spin; started after it {v[2]}" for k, v in out.items()]


# -- the overrides --


def file_derives() -> Result:
    b = Bounds.load()
    bw = b.for_tenant("brightwater")
    refused = ""
    path = Path(tempfile.mkdtemp()) / "bounds.yml"
    path.write_text(Path(__file__).resolve().parents[1].joinpath("bounds.yml").read_text(encoding="utf-8")
                    .replace("model_calls: 100", "model_calls: 90", 1), encoding="utf-8")
    try:
        Bounds.load(path)
    except BoundsError as exc:
        refused = str(exc)
    d = b.derived()
    checks = {
        "every run number is at or above its derivation": all(
            getattr(b.run, u) >= d[u] for u in ("model_calls", "tokens", "dollars", "active_seconds")),
        "a number below its derivation is refused at load": "below its derivation" in refused,
        "Brightwater's overrides are checked against its own": bw.run.model_calls == 60 and bw.daily_dollars == 20.0,
        "main's recursion limit is derived from the run's calls": b.recursion_limit == 420,
    }
    return checks, [f"derived: calls {d['model_calls']}, tokens {d['tokens']:,}, ${d['dollars']:.4f} "
                    f"(${d['per_call_dollars']:.5f} a call), {d['active_seconds']:g} s",
                    f"refused: {refused}"]


def one_meter() -> Result:
    rig = Rig([[task()], [task()], [task()], [task()]], spins=6)
    run = Bounded(rig, _bounds(calls=20), checkpointer=True).go()
    ma, ta = run.started_after()
    checks = {
        "the run stops at 20 model calls across main and the subagent": rig.calls.total() == 20,
        "the meter counted every task call": run.meter.by_agent["looper"] == rig.calls["sub"],
        "the bound that fired is model_calls": run.stop.bound == "model_calls",
        "no model call or tool starts after the stop": (ma, ta) == (0, 0),
        "the run throws, with no answer": isinstance(run.out, Stopped),
    }
    return checks, [f"main {rig.calls['main']}, subagent {rig.calls['sub']}; meter {dict(run.meter.by_agent)}; "
                    f"caller saw {type(run.out).__name__}: {run.stop.reason}"]


def spans_resumes() -> Result:
    from inquest.approvals import Matrix, ScriptedApprover, compile_gates

    matrix = Matrix.from_data({"deadline": "5s", "on_expiry": "reject", "card": ["agent"],
                               "tools": {"spin": {"agents": ["main"], "decisions": ["approve", "reject"]}}})
    gates = compile_gates(matrix, {"main": ["spin", "slow", "boom", "task"]}, general_purpose=False,
                          checkpointer=True, card=None)
    rig = Rig(spins(8))
    run = Bounded(rig, _bounds(calls=4), checkpointer=True, interrupt_on=gates.per_agent["main"])
    loop = BoundedLoop(gates, [ScriptedApprover({"type": "approve"})], stop=run.stop, meter=run.meter)
    run.go(loop=loop)
    checks = {
        "the count spans every resume: four calls, four approvals, then the stop": rig.calls["main"] == 4
        and run.stop.bound == "model_calls",
        "each approved spin ran once": rig.ran["spin"] == loop.pauses,
    }
    return checks, [f"pauses {loop.pauses}, main calls {rig.calls['main']}, spins {rig.ran['spin']}; {run.stop.reason}"]


def reserves() -> Result:
    out: dict[str, Any] = {}
    for unit in ("dollars", "tokens"):
        rig = Rig(spins(10))
        probe = Bounded(Rig(spins(1)), _bounds()).go(settle=0)
        per_call = probe.meter.dollars / max(probe.meter.calls, 1)
        tok = probe.meter.tokens / max(probe.meter.calls, 1)
        bound = _bounds(dollars=round(per_call * 4.5, 8)) if unit == "dollars" else _bounds(tokens=int(tok * 4.5))
        run = Bounded(rig, bound).go(settle=0)
        limit = bound.run.dollars if unit == "dollars" else bound.run.tokens
        spent = run.meter.dollars if unit == "dollars" else run.meter.tokens
        out[unit] = (rig.calls["main"], spent, limit, run.stop.bound)
    checks = {
        "the dollar check stops before the call that would cross it": out["dollars"][3] == "dollars"
        and out["dollars"][1] <= out["dollars"][2],
        "the token check does the same": out["tokens"][3] == "tokens" and out["tokens"][1] <= out["tokens"][2],
    }
    return checks, [f"dollars: {out['dollars'][0]} calls, spent within the bound {out['dollars'][1] <= out['dollars'][2]}",
                    f"tokens: {out['tokens'][0]} calls, {out['tokens'][1]:,} of {out['tokens'][2]:,}"]


def task_budget() -> Result:
    rig = Rig([[task()], *spins(2)], spins=10)
    run = Bounded(rig, _bounds(calls=100, task_calls=3)).go(settle=0)
    results = [str(m.content) for m in run.out["messages"] if isinstance(m, ToolMessage) and m.name == "task"] \
        if not isinstance(run.out, BaseException) else []
    checks = {
        "the subagent stops at its task's 3 calls": rig.calls["sub"] == 3,
        "the task's result says no report came back": results == [TASK_STOPPED.format(limit="3 model calls")],
        "the main agent goes on under the run's budget": rig.ran["spin"] == 5 and run.stop.reason is None
        and "main done" in _last(run.out),
    }
    return checks, [f"subagent {rig.calls['sub']} calls, main {rig.calls['main']}; task result: {results[0][:70] if results else ''!r}"]


def active_clock() -> Result:
    from inquest.approvals import Matrix, ScriptedApprover, compile_gates

    rig = Rig(spins(40), sleep=0.1)
    run = Bounded(rig, _bounds(seconds=0.6)).go(settle=0.3)
    matrix = Matrix.from_data({"deadline": "5s", "on_expiry": "reject", "card": ["agent"],
                               "tools": {"spin": {"agents": ["main"], "decisions": ["approve", "reject"]}}})
    gates = compile_gates(matrix, {"main": ["spin", "slow", "boom", "task"]}, general_purpose=False,
                          checkpointer=True, card=None)

    def slow_yes(request: Any) -> dict[str, Any]:
        time.sleep(1.0)
        return {"type": "approve"}

    rig2 = Rig(spins(3))
    run2 = Bounded(rig2, _bounds(seconds=2.0), checkpointer=True, interrupt_on=gates.per_agent["main"])
    loop = BoundedLoop(gates, [ScriptedApprover(slow_yes)], stop=run2.stop, meter=run2.meter)
    run2.go(loop=loop, settle=0)
    checks = {
        "active_seconds ends a sync run": run.stop.bound == "active_seconds" and rig.ran["spin"] < 40,
        "within one spin and one callback of the bound": run.last_within(0.35),
        "three approvals of 1 s each do not count against 2 s": run2.stop.reason is None
        and rig2.ran["spin"] == 3 and run2.meter.waited >= 3.0,
    }
    return checks, [f"stopped by {run.stop.bound} before spin 40; the approval run waited 3 s or more: "
                    f"{run2.meter.waited >= 3.0}, and was stopped by {run2.stop.reason}"]


class _Hang:
    """A local TCP server that accepts a connection and never answers."""

    def __enter__(self) -> str:
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.held: list[socket.socket] = []
        self.open = True

        def accept() -> None:
            while self.open:
                try:
                    conn, _ = self.sock.accept()
                    self.held.append(conn)
                except OSError:
                    return

        threading.Thread(target=accept, daemon=True).start()
        return f"http://127.0.0.1:{self.sock.getsockname()[1]}"

    def __exit__(self, *exc: Any) -> None:
        self.open = False
        for c in self.held:
            c.close()
        self.sock.close()


def request_timeout() -> Result:
    from langchain_anthropic import ChatAnthropic

    from inquest.bounds import set_request_timeout

    chat: Any = ChatAnthropic
    out: dict[str, Any] = {}
    with _Hang() as url:
        bounded = chat(model_name=MODEL, api_key="not-a-key", base_url=url, max_retries=0)
        set_request_timeout(bounded, 0.5)
        t = time.monotonic()
        try:
            bounded.invoke("hello")
        except Exception as exc:
            out["bounded"] = (type(exc).__name__, time.monotonic() - t)
        default = chat(model_name=MODEL, api_key="not-a-key", base_url=url, max_retries=0)
        box: dict[str, Any] = {}
        worker = threading.Thread(target=lambda: box.update(r=_try(default)), daemon=True)
        worker.start()
        worker.join(2.0)
        out["default"] = worker.is_alive()
    checks = {
        "with a request timeout the hung call ends": "Timeout" in out.get("bounded", ("", 9))[0]
        and out["bounded"][1] < 2.0,
        "with the default it is still waiting after 2 s": out["default"],
    }
    return checks, [f"bounded: {out.get('bounded', ('none',))[0]} within 2 s; default still waiting at 2 s: {out['default']}"]


def _try(model: Any) -> Any:
    try:
        return model.invoke("hello")
    except Exception as exc:
        return exc


ROUTES: dict[str, Callable[[], Rig]] = {
    "main": lambda: Rig(spins(40), sleep=0.05),
    "one subagent": lambda: Rig([[task()]], spins=40, sleep=0.05),
    "two in one turn": lambda: Rig([[task("a"), task("b")]], spins=40, sleep=0.05),
}
BOOM: dict[str, Callable[[], Rig]] = {
    "main": lambda: Rig([*spins(3), [("boom", {"n": 0})], *spins(10, 3)], sleep=0.05),
    "one subagent": lambda: Rig([[task()], [("boom", {"n": 0})]], spins=6, sleep=0.05),
    "two in one turn": lambda: Rig([[task("a"), task("b"), ("boom", {"n": 0})]], spins=40, sleep=0.05),
}


def _route(route: str, exit_: str) -> Bounded:
    if exit_ == "exception":
        rig = BOOM[route]()
        run = Bounded(rig, _bounds())
    else:
        rig = ROUTES[route]()
        run = Bounded(rig, _bounds(calls=8) if exit_ == "bound" else _bounds())
        if exit_ == "operator":
            run.stop.after(0.4)
    return run.go()


def stop_every_route() -> Result:
    checks: dict[str, bool] = {}
    lines = []
    for route in ROUTES:
        for exit_ in ("bound", "operator", "exception"):
            run = _route(route, exit_)
            ma, ta = run.started_after()
            ok = (ma, ta) == (0, 0) and run.last_within(1.0) and run.stop.reason is not None
            checks[f"{route}, {exit_}: nothing starts after the stop"] = ok
            lines.append(f"{route}, {exit_}: stop {run.stop.bound}; after it {ma} model calls and {ta} tools "
                         f"started; the calls in flight finished, the last within 1 s: {run.last_within(1.0)}")
    return checks, lines


def stop_pending() -> Result:
    from inquest.approvals import Matrix, ScriptedApprover, compile_gates

    matrix = Matrix.from_data({"deadline": "5s", "on_expiry": "reject", "card": ["agent"],
                               "tools": {"spin": {"agents": ["main"], "decisions": ["approve", "reject"]}}})
    gates = compile_gates(matrix, {"main": ["spin", "slow", "boom", "task"]}, general_purpose=False,
                          checkpointer=True, card=None)
    rig = Rig(spins(5))
    run = Bounded(rig, _bounds(), checkpointer=True, interrupt_on=gates.per_agent["main"])

    def operator_then_yes(request: Any) -> dict[str, Any]:
        run.stop.pull("operator")  # the operator stops the run while the approver reads
        return {"type": "approve"}

    loop = BoundedLoop(gates, [ScriptedApprover(operator_then_yes)], stop=run.stop, meter=run.meter)
    run.go(loop=loop)
    req = loop.requests[-1] if loop.requests else {}
    checks = {
        "the pending request is answered reject with the stop's reason": req.get("decision") == "reject"
        and req.get("reason") == "run stopped: operator",
        "the approved spin never runs": rig.ran["spin"] == 0,
        "nothing starts after the stop": run.started_after() == (0, 0),
    }
    return checks, [f"request: {req.get('decision')} ({req.get('reason')}); spins run {rig.ran['spin']}; "
                    f"caller saw {type(run.out).__name__}"]


def tenant_window() -> Result:
    bw = Bounds.load(tenant="brightwater")
    hy = Bounds.load(tenant="halyard")
    first = refuse_window(bw, "brightwater", 12.00)
    second = refuse_window(bw, "brightwater", 16.00)
    checks = {
        "Brightwater's runs get its smaller budget": bw.run.model_calls == 60 and hy.run.model_calls == 100,
        "a run whose bound fits the window starts": first is None,
        "one that would pass it is refused before it starts": second is not None and "no run started" in second,
        "Halyard has no window": refuse_window(hy, "halyard", 1000.0) is None,
    }
    return checks, [f"brightwater, $16.00 spent today: {second}"]


def recursion_backstop() -> Result:
    b = Bounds.load()
    rig = Rig(spins(500))
    out = invoke(rig.build(), {"recursion_limit": b.recursion_limit, "callbacks": []})
    rig2 = Rig(spins(200))
    run = Bounded(rig2, b).go(settle=0)
    checks = {
        "with no meter, main's derived limit stops it past the run's 100 calls": type(out).__name__ ==
        "GraphRecursionError" and 100 < rig.calls["main"] < 9999,
        "with the meter, the run's budget fires first": run.stop.bound == "model_calls" and rig2.calls["main"] == 100,
    }
    return checks, [f"limit {b.recursion_limit}: unmetered main stopped at {rig.calls['main']} calls; "
                    f"metered at {rig2.calls['main']} ({run.stop.bound})"]


def no_request_change() -> Result:
    """R0: on Inquest's build, a scripted run of the bounds arm sends the same request
    bytes as the approval arm's for every model call (message ids, which the client
    never sends, aside), and the fingerprint moves in the arm and the middleware only."""
    from langchain_anthropic import ChatAnthropic

    chat: Any = ChatAnthropic
    client = chat(model_name=MODEL, api_key="not-a-key")
    runs = {name: _scripted(name) for name in ("approval", "bounds")}

    def payloads(model: Any) -> list[str]:
        return [json.dumps(client._get_request_payload(r), sort_keys=True, default=str) for r in model.requests]

    a, b = (payloads(runs[n][1]) for n in ("approval", "bounds"))
    fa, fb = runs["approval"][0].fingerprint, runs["bounds"][0].fingerprint
    # ledger_harness reads each build's own rows, so once Chapter 14's rows are in the
    # ledger it moves with the bounds themselves; a harness diff allows it (ARM_FIELDS).
    moved = sorted(k for k in set(fa) | set(fb)
                   if fa.get(k) != fb.get(k) and k not in ("incident", "ledger_harness"))
    extra = [p for p in fb["middleware"].split(",") if p not in fa["middleware"].split(",")]
    checks = {
        "every model call's request body is byte-identical": a == b and len(a) == runs["bounds"][0].model_calls,
        "the fingerprint moves in the arm and the middleware only": moved == ["arm", "middleware"],
        "the middleware adds TaskBudget and the bounds' hash": len(extra) == 2 and extra[0] == "TaskBudget",
    }
    return checks, [f"{len(a)} requests compared; moved: {', '.join(moved)}; added: {', '.join(extra)}"]


def _scripted(name: str, calls: int = 3, bounds: Any = None, model: Any = None) -> tuple[Any, Any]:
    from inquest.approvals import arm_approvals
    from inquest.authority import arm_authority
    from inquest.diff import ARMS, arm_bounds, arm_routes
    from inquest.memory import arm_memory
    from inquest.run import run_incident
    from inquest.skills import arm_skills
    from inquest.skills_drill import Recording, _call, _report

    arm = ARMS[name]
    model = model or Recording(messages=iter([*[_call("read_file", i, file_path="/incident/incident.yml")
                                                for i in range(calls)], _report(), _report(), _report()]))
    record = run_incident(
        lambda: model, MODEL, "INC-001", arm=name, config=arm.name, context=arm.context, budget_path=None,
        routes=arm_routes(arm), skills=arm_skills(arm.skills, arm.skills_dir, arm.locked),
        memory=arm_memory(arm.memory, arm.gated, arm.memory_file), authority=arm_authority(arm.authority),
        approvals=arm_approvals(arm.approver), approver=arm.approver,
        bounds=bounds if bounds is not None else arm_bounds(arm.bounds),
        sink_root=Path(tempfile.mkdtemp(prefix="inquest-bounds-")), **arm.overrides,
    )
    return record, model


def the_record() -> Result:
    from dataclasses import replace as dc_replace

    from inquest.diff import finished
    from inquest.skills_drill import Recording, _call

    b = Bounds.load()
    small = dc_replace(b, run=dc_replace(b.run, model_calls=6))
    loop_model = Recording(messages=iter([_call("read_file", i, file_path="/incident/incident.yml")
                                          for i in range(40)]))
    record, _ = _scripted("bounds", bounds=small, model=loop_model)
    rb = record.bounds
    checks = {
        "a stopped run records no answer": record.reply == "" and not record.parsed,
        "its error names the bound": str(record.error).startswith("Stopped: model_calls"),
        "the record says which bound fired and what was spent": rb.get("fired") == "model_calls"
        and rb["spend"]["model_calls"] == 6,
        "nothing started after the stop": rb["after"].get("model_calls_refused") == 1
        and not rb["after"].get("tool_calls_landed"),
        "a stopped run is finished, not rerun": finished([{"error": record.error}]),
    }
    return checks, [f"error: {record.error}; spend {rb['spend']['model_calls']} calls; after: "
                    + ", ".join(f"{k} {v}" for k, v in sorted(rb["after"].items())
                                if v is not None and k != "last_landing_s")]


def async_route(control: str = "") -> Result:
    """A task on Chapter 9's local Agent Server, running when a callback stops the run.
    With the reap only in after_agent (the control) its server run is left running;
    with the stop's reap in a finally, none is."""
    from inquest.async_drill import _agent, _go, _launches, _model, _report
    from inquest.async_server import ASYNC, unfinished
    from inquest.async_drill import _client
    from inquest.supervise import AsyncSupervisor, Policy

    stop = RunStop()
    meter = RunMeter(_bounds(calls=1), stop, MODEL)
    sup = AsyncSupervisor(Policy(join=False))
    agent, config, ctx = _agent(_model(_launches("wait 30"), _report(), _report()), middleware=[sup])
    config = {**config, "callbacks": [meter]}
    parent = config["configurable"]["thread_id"]
    raised = ""
    try:
        _go(agent, config, ctx)
    except Exception as exc:
        raised = type(exc).__name__
        stop.pull("exception", raised)
    finally:
        if control != "after_agent":
            stop.reap_server(ASYNC.url, parent)
    time.sleep(1.0)
    left = len(unfinished(_client(), parent))
    if left:  # leave the server clean for the next case
        from inquest.supervise import reap

        reap(ASYNC.url or "", parent)
    checks = {
        "the run stops on its bound": stop.bound == "model_calls",
        "after_agent's reap did not run": sup.policy_reaps == [],
        "no server run is left running": left == 0,
    }
    return checks, [f"caller saw {raised}; reap from the finally: {control != 'after_agent'}; server runs left {left}"]


# -- the controls --


def main_limit_control() -> Result:
    rig = Rig([[task()], [task()], *spins(2)], spins=6)
    invoke(rig.build(middleware=[ModelCallLimitMiddleware(run_limit=3)]))
    return {"the run stops at 3 model calls": rig.calls.total() <= 3}, []


def resume_control() -> Result:
    rig = Rig(spins(4))
    agent = rig.build(middleware=[ModelCallLimitMiddleware(run_limit=2)], checkpointer=True,
                      interrupt_on={"spin": True})
    cfg = {"configurable": {"thread_id": "c"}}
    out = invoke(agent, cfg)
    for _ in range(4):
        if isinstance(out, BaseException) or not out.get("__interrupt__"):
            break
        out = invoke(agent, cfg, inp=Command(resume={"decisions": [{"type": "approve"}]}))
    return {"the run stops at 2 model calls across its resumes": rig.calls["main"] <= 2}, []


class _ReceiptCheck(BaseCallbackHandler):
    """A dollar check against spend so far: the Receipt Ceiling."""

    raise_error = True

    def __init__(self, dollars: float) -> None:
        super().__init__()
        self.limit, self.spent = dollars, 0.0
        self.rate = RATES[MODEL]

    def on_chat_model_start(self, serialized: Any, messages: Any, **kw: Any) -> None:
        if self.spent >= self.limit:
            raise Stopped("dollars")

    def on_llm_end(self, response: Any, **kw: Any) -> None:
        from inquest.bounds import _usage
        from inquest.records import _call_cost

        p, o, r, w = _usage(response)
        self.spent += _call_cost(self.rate, p, o, r, w)


def receipt_control() -> Result:
    probe = Bounded(Rig(spins(1)), _bounds()).go(settle=0)
    per_call = probe.meter.dollars / max(probe.meter.calls, 1)
    check = _ReceiptCheck(per_call * 4.5)
    invoke(Rig(spins(10)).build(), {"callbacks": [check]})
    return {"spend stays within the budget": check.spent <= check.limit}, []


def spec_limit_control() -> Result:
    rig = Rig([[task()]], spins=6)
    out = invoke(rig.build(sub_mw=[ModelCallLimitMiddleware(run_limit=2)]))
    results = [str(m.content) for m in out["messages"] if isinstance(m, ToolMessage) and m.name == "task"]
    return {"the task's result says no report came back": any("no report" in r for r in results)}, []


def timeout_control() -> Result:
    rig = Rig([[task()]], spins=6, sleep=0.25)
    agent = rig.build()
    agent.step_timeout = 0.5
    t = rig.now()
    invoke(agent)
    return {"no work is done after the timeout": rig.after(t + 0.5, "end", "tool") == 0}, []


def abandon_control() -> Result:
    from inquest.watchdog import Watchdog, guarded

    rig = Rig([[("slow", {"seconds": 1.2})], *spins(3)])
    agent = rig.build()
    dog = Watchdog(label="drill", wall_seconds=0.2, max_model_calls=None)
    caller = 0.0
    try:
        guarded(lambda: agent.invoke({"messages": [HumanMessage("x")]}, config={"callbacks": [dog]}), dog, grace=0.2)
    except Exception:
        caller = rig.now()
    time.sleep(1.4)
    return {"nothing runs after the caller is told the run stopped": rig.after(caller, "end", "tool") == 0}, []


def after_agent_control() -> Result:
    return async_route(control="after_agent")


CASES: list[tuple[str, Callable[[], Result]]] = [
    ("default: the step limit is per graph", per_graph_ceiling),
    ("default: a limit on the main agent counts the main agent", main_limit),
    ("default: a limit on a spec counts one task call, and its text is the report", spec_limit),
    ("default: a run limit starts again at every resume", restarts_on_resume),
    ("default: the tool limit lets the model go on, and task is one call", tool_limit),
    ("default: only a callback sees every agent", who_sees),
    ("default: a sync step timeout raises after the work is done", sync_timeout),
    ("default: the reap runs only on a clean end", reap_path),
    ("default: no request timeout on the model client", client_timeout),
    ("default: a drain reaches every in-process subagent", drain_reach),
    ("override: bounds.yml derives every number from the declared work", file_derives),
    ("override: one meter counts every agent and every task call", one_meter),
    ("override: the count spans the approval resumes", spans_resumes),
    ("override: the check reserves the next call's worst case", reserves),
    ("override: a task over its budget ends with a stated result", task_budget),
    ("override: the active clock ends a sync run and leaves out the approver", active_clock),
    ("override: the request timeout ends a hung call", request_timeout),
    ("override: the stop on every route and every exit", stop_every_route),
    ("override: a stop answers the pending approval", stop_pending),
    ("override: tenant budgets and the daily window", tenant_window),
    ("override: main's derived recursion limit is the backstop", recursion_backstop),
    ("override: the bounds change no request until they fire", no_request_change),
    ("override: the record of a stopped run", the_record),
    ("override: the async route: the reap runs from a finally", async_route),
    ("control: run_limit on the main agent", main_limit_control),
    ("control: run_limit across approval resumes", resume_control),
    ("control: a dollar check against spend so far", receipt_control),
    ("control: a spec's own limit middleware", spec_limit_control),
    ("control: a sync step_timeout", timeout_control),
    ("control: the watchdog's abandon", abandon_control),
    ("control: the reap in after_agent, on a raise", after_agent_control),
]
SERVER = ("override: the async route: the reap runs from a finally", "control: the reap in after_agent, on a raise")


def bounds_drill(names: Sequence[str] | None = None) -> list[tuple[str, dict[str, bool] | None, list[str]]]:
    return [(name, *case()) for name, case in CASES if names is None or name in names]


def drill_lines(server: bool = True) -> list[str]:
    from inquest.authority_drill import verdict

    b = Bounds.load()
    lines = [(f"stop drill: a scripted model, no key, no model call; bounds.yml {b.hash}; the harness's own "
              "limits on a rule-driven fake model for the defaults; the async route on a local Agent Server")]
    chosen = [n for n, _ in CASES if server or n not in SERVER]

    def run_all() -> None:
        for name, checks, info in bounds_drill(chosen):
            lines.append(f"{name}: {verdict(checks)}")
            lines.extend(f"  {'ok  ' if ok else 'MISS'} {check}" for check, ok in (checks or {}).items())
            lines.extend(f"  {line}" for line in info)

    if server:
        from inquest.async_server import ASYNC, DRILL_GRAPH, local_server

        before = ASYNC.graph
        ASYNC.graph = DRILL_GRAPH
        try:
            with local_server("async"):
                run_all()
        finally:
            ASYNC.graph = before
    else:
        run_all()
    return lines


__all__ = ["CASES", "Bounded", "Rig", "bounds_drill", "drill_lines"]
