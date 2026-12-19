"""Chapter 15's resume drill: kill a run hard at a named point, resume it from what is
on disk, and count what ran twice. A scripted model, no key, no model call.

Every kill is a real one: the run goes to a child process (`python -m
inquest.resume_drill SPEC`), which exits with `os._exit` at the named point, so no
`finally`, no `atexit` and no pending background write runs, as with a SIGKILL or
TerminateProcess. Every resume runs in the drill's own process, which never ran the
killed run and has only the files the child left (two resumers run as two more
children). The default cases run the harness itself (`create_deep_agent`) on a
rule-driven fake model, the rig: the main agent dispatches three specialists, a, b
and c, in one message, each specialist performs an action and then checks a lead,
and the main agent performs an action and answers. The override cases run Inquest's
own durable build (`ARMS["durable"]`) on a scripted model. A control is a weaker build
made to miss, so its printed verdict is FAIL. Counts only, no times: two runs print
the same file.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID, uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import InjectedToolCallId, tool

Result = tuple[dict[str, bool], list[str]]
MODEL = "claude-haiku-5-5"  # whose rates price the scripted usage; never called
REPEATS = 20  # R3: the async and sync cells, each this many kills (`inquest resume durability`)
# The server case's task waits this long on the drill's worker graph, so it outlives every
# count the case makes; the case cancels it at the end.
SERVER_WAIT = 300.0
LOCK = threading.Lock()
THREAD = "t1"


# -- the child's log and its kill --


class Log:
    """One JSON line per event, fsynced, so a kill loses none written before it."""

    def __init__(self, d: Path, phase: str) -> None:
        self.d, self.phase = d, phase
        d.mkdir(parents=True, exist_ok=True)

    def ev(self, who: str, what: str, x: str = "") -> None:
        from inquest.tools import append_line

        # Two resumers log to one file: the line goes in whole, under a lock across processes.
        with LOCK:
            append_line(self.d / "events.jsonl", json.dumps({"phase": self.phase, "who": who, "what": what,
                                                              "x": x}))

    def events(self) -> list[dict[str, Any]]:
        path = self.d / "events.jsonl"
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []


class DieAt(BaseCallbackHandler):
    """Kill this process at a named point: EVENT is tool_start, tool_end or
    model_start; TOOL and AGENT narrow it; the NTH match dies, after SLEEP seconds."""

    run_inline = True
    raise_error = True

    def __init__(self, log: Log, event: str, tool: str = "", agent: str = "", nth: int = 1,
                 sleep: float = 0.0) -> None:
        super().__init__()
        self.log, self.event, self.tool, self.agent, self.nth, self.sleep = log, event, tool, agent, nth, sleep
        self.seen = 0
        self.tools: dict[UUID, tuple[str, str]] = {}

    def _hit(self, event: str, tool: str, agent: str) -> None:
        if event != self.event or (self.tool and tool != self.tool) or (self.agent and agent != self.agent):
            return
        with LOCK:
            self.seen += 1
            if self.seen != self.nth:
                return
        if self.sleep:
            time.sleep(self.sleep)
        self.log.ev("KILL", f"{event} {tool} {agent}".strip())
        os._exit(9)

    def on_tool_start(self, serialized: Any, input_str: str, *, run_id: UUID,
                      metadata: dict[str, Any] | None = None, **kw: Any) -> None:
        name, agent = str((serialized or {}).get("name", "")), (metadata or {}).get("lc_agent_name") or "main"
        self.tools[run_id] = (name, agent)
        self._hit("tool_start", name, agent)

    def on_tool_end(self, output: Any, *, run_id: UUID, **kw: Any) -> None:
        name, agent = self.tools.get(run_id, ("", "main"))
        self._hit("tool_end", name, agent)

    def on_chat_model_start(self, serialized: Any, messages: Any, *, run_id: UUID,
                            metadata: dict[str, Any] | None = None, **kw: Any) -> None:
        self._hit("model_start", "", (metadata or {}).get("lc_agent_name") or "main")


def _dies(log: Log, spec: dict[str, Any]) -> list[DieAt]:
    return [DieAt(log, **d) for d in spec.get("die") or []]


def _child(spec: dict[str, Any], timeout: float = 300.0) -> int:
    d = Path(spec["dir"])
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"spec-{uuid4().hex[:6]}.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    env = {**os.environ, "INQUEST_ANTHROPIC_API_KEY": "", "ANTHROPIC_API_KEY": ""}
    done = subprocess.run([sys.executable, "-m", "inquest.resume_drill", str(path)], env=env,
                          capture_output=True, timeout=timeout, check=False)
    if done.returncode not in (0, 9):
        (d / "child-stderr.txt").write_bytes(done.stderr[-4000:])
    return done.returncode


# -- the rig: the harness on a rule-driven fake model --


class RuleModel(GenericFakeChatModel):
    """main dispatches a, b and c in one message (plan "fanout"), then acts, then
    answers; each specialist acts, then checks a lead, then answers. Plan "approve":
    main acts once (behind a gate on the approval cases) and answers."""

    messages: Any = iter(())
    log: Any = None
    plan: str = "fanout"

    def bind_tools(self, tools: Any, **kw: Any) -> Any:
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any) -> ChatResult:
        system = " ".join(str(m.content) for m in messages if isinstance(m, SystemMessage))
        who = system.split("I AM SUB ")[1][0] if "I AM SUB" in system else "main"
        turns = sum(1 for m in messages if isinstance(m, AIMessage) and m.tool_calls)
        self.log.ev(who, "model", f"turn {turns}" + (" memory v2" if "MEMORY v2" in system else
                                                     " memory v1" if "MEMORY v1" in system else ""))

        def tc(name: str, args: dict[str, Any], i: int = 0) -> dict[str, Any]:
            return {"name": name, "args": args, "id": f"{who}-{turns}-{i}", "type": "tool_call"}

        if who == "main" and self.plan == "approve":
            plan = [[tc("act", {"effect": "main-page"})]]
        elif who == "main":
            plan = [[tc("task", {"description": f"check {n}", "subagent_type": n}, i) for i, n in enumerate("abc")],
                    [tc("act", {"effect": "main-page"})]]
        else:
            secs = 1.0 if who == "c" else 0.05
            plan = [[tc("act", {"effect": f"{who}-effect"})], [tc("spin", {"agent": who, "seconds": secs})]]
        msg = AIMessage(content="", tool_calls=plan[turns]) if turns < len(plan) else AIMessage(content=f"{who} done")
        return ChatResult(generations=[ChatGeneration(message=msg)])


def _rig(spec: dict[str, Any], log: Log) -> tuple[Any, Any]:
    from deepagents import create_deep_agent
    from langgraph.checkpoint.memory import InMemorySaver

    from inquest.tools import Sink

    d = Path(spec["dir"])
    sink = Sink(d / "sink")
    keyed = spec.get("keyed", "none")

    @tool
    def act(effect: str, tool_call_id: Annotated[str, InjectedToolCallId]) -> str:
        """Perform an effect (an action into the sink)."""
        def effect_() -> str:
            sink.append("act", {"effect": effect, "phase": log.phase})
            if log.phase == "run" and spec.get("die_in_effect") == effect:
                # After the effect and before the sink's done line: the gap a key cannot close.
                log.ev("KILL", f"inside {effect}")
                os._exit(9)
            return f"{effect} done"
        if keyed == "none":
            return effect_()
        key = f"{THREAD}:{tool_call_id}" if keyed == "tool_call_id" else f"{THREAD}:{uuid4().hex}"
        said = sink.once("act", key, effect_)
        if key in sink.unknown:
            log.ev("act", "unknown", said)
        return said

    @tool
    def spin(agent: str, seconds: float) -> str:
        """Check one lead."""
        time.sleep(seconds)
        return f"{agent} lead checked"

    saver: Any
    if spec.get("saver") == "sqlite":
        import sqlite3

        from langgraph.checkpoint.sqlite import SqliteSaver

        saver = SqliteSaver(sqlite3.connect(d / "checkpoints.sqlite", check_same_thread=False))
        saver.setup()
    else:
        saver = InMemorySaver()
    model = RuleModel(log=log, plan=spec.get("plan", "fanout"))
    specs: list[Any] = [{"name": n, "description": f"specialist {n}", "system_prompt": f"I AM SUB {n}",
                         "tools": [act, spin]} for n in "abc"]
    kw: dict[str, Any] = {}
    if spec.get("gated"):
        kw["interrupt_on"] = {"act": True}
        for s in specs:
            s["interrupt_on"] = {}
    if spec.get("memory"):
        from deepagents.backends import FilesystemBackend

        kw["memory"] = ["/AGENTS.md"]
        kw["backend"] = FilesystemBackend(root_dir=str(d / "files"), virtual_mode=True)
    agent = create_deep_agent(model=model, tools=[act, spin], system_prompt="I AM MAIN", subagents=specs,
                              checkpointer=saver, **kw)
    return agent, saver


def _approve(agent: Any, out: Any, config: dict[str, Any], log: Log, durability: str) -> Any:
    from langgraph.types import Command

    while out.get("__interrupt__"):
        log.ev("main", "approval asked")
        resume = {i.id: {"decisions": [{"type": "approve"}]} for i in out["__interrupt__"]}
        out = agent.invoke(Command(resume=resume), config, durability=durability)
    return out


def rig_phase(spec: dict[str, Any], hooks: Sequence[Any] = ()) -> None:
    """One phase of the rig: "run" from the first message, "resume" from the
    checkpoint with `invoke(None, ...)`. A paused approval is answered approve; on
    "exit_at_pause" the run's process exits while its request waits."""
    log = Log(Path(spec["dir"]), spec["phase"])
    agent, _ = _rig(spec, log)
    if spec.get("barrier"):
        _ready(spec)
    config: dict[str, Any] = {"configurable": {"thread_id": THREAD},
                              "callbacks": [*_dies(log, spec), *hooks]}
    durability = spec.get("durability", "async")
    try:
        if spec["phase"] == "run":
            out = agent.invoke({"messages": [{"role": "user", "content": "go"}]}, config, durability=durability)
            if spec.get("exit_at_pause") and out.get("__interrupt__"):
                log.ev("KILL", "process exits while the request waits")
                os._exit(9)
        else:
            st = agent.get_state(config)
            log.ev("drill", "state", json.dumps({"next": list(st.next), "interrupts": len(st.interrupts)}))
            out = agent.invoke(None, config, durability=durability)
        out = _approve(agent, out, config, log, durability)
        log.ev("drill", "answered", str(out["messages"][-1].content))
    except Exception as exc:  # a resume that cannot go on is a result
        log.ev("drill", "error", f"{type(exc).__name__}: {str(exc)[:120]}")


def _ready(spec: dict[str, Any]) -> None:
    """Two resumers start together: each says it is ready, then waits for the drill."""
    d = Path(spec["dir"])
    (d / f"ready-{spec['phase']}").write_text("", encoding="utf-8")
    while not (d / "go").exists():
        time.sleep(0.05)


def _counts(d: Path) -> dict[str, Any]:
    log = Log(d, "")
    evs = log.events()
    out: dict[str, Any] = {}
    for ph in ("run", "resume", "resume2"):
        e = [x for x in evs if x["phase"] == ph]
        out[ph] = {"models": dict(Counter(x["who"] for x in e if x["what"] == "model")),
                   "asked": sum(1 for x in e if x["what"] == "approval asked"),
                   "answered": any(x["what"] == "answered" for x in e),
                   "error": next((x["x"] for x in e if x["what"] == "error"), ""),
                   "state": next((json.loads(x["x"]) for x in e if x["what"] == "state"), {}),
                   "memory": sorted({x["x"].split()[-1] for x in e if x["what"] == "model" and "memory" in x["x"]})}
    sink = d / "sink" / "act.jsonl"
    rows = [json.loads(x) for x in sink.read_text(encoding="utf-8").splitlines()] if sink.is_file() else []
    out["effects"] = dict(Counter(r["effect"] for r in rows))
    out["twice"] = sorted(k for k, n in out["effects"].items() if n > 1)
    out["unknown"] = [x["x"] for x in evs if x["what"] == "unknown"]
    return out


def _trial(name: str, kill: list[dict[str, Any]], *, saver: str = "sqlite", durability: str = "async",
           keyed: str = "none", plan: str = "fanout", gated: bool = False, resume: bool = True,
           **extra: Any) -> dict[str, Any]:
    d = Path(tempfile.mkdtemp(prefix=f"inquest-resume-{name}-"))
    spec = {"kind": "rig", "dir": str(d), "phase": "run", "saver": saver, "durability": durability,
            "keyed": keyed, "plan": plan, "gated": gated, "die": kill, **extra}
    code = _child(spec)
    if resume:
        rig_phase({**spec, "phase": "resume", "die": []})
    out = _counts(d)
    out["exit"] = code
    shutil.rmtree(d, ignore_errors=True)
    return out


def _calls(c: dict[str, Any], ph: str) -> str:
    m = c[ph]["models"]
    return ", ".join(f"{k} {m.get(k, 0)}" for k in ("main", "a", "b", "c"))


SPIN_C = [{"event": "tool_start", "tool": "spin", "agent": "c", "sleep": 1.5}]
ACT_MAIN = [{"event": "tool_end", "tool": "act", "agent": "main"}]
ACT_C = [{"event": "tool_end", "tool": "act", "agent": "c"}]
# The gated cases wait a second at the kill point, so a's and b's work has finished and
# been saved and only c's cut call is in question; R3's cells (ACT_C, no wait) are the
# race on purpose.
ACT_C_SETTLED = [{"event": "tool_end", "tool": "act", "agent": "c", "sleep": 1.0}]
MODEL_C = [{"event": "model_start", "agent": "c", "nth": 2, "sleep": 1.0}]


# -- the defaults, on the rig --


def finished_kept() -> Result:
    """V1-V3: three task calls are three tasks in one superstep; with a and b
    finished and c killed in its check, the resume makes no model call for a or b,
    and c carries on inside its own namespace (its action does not run again)."""
    c = _trial("kept", SPIN_C, durability="sync")
    checks = {
        "the child was killed": c["exit"] == 9,
        "a and b make no model call on resume": c["resume"]["models"].get("a", 0) == 0
        and c["resume"]["models"].get("b", 0) == 0,
        "c resumes after its action, not before it": c["resume"]["models"].get("c", 0) == 1
        and c["effects"].get("c-effect") == 1,
        "the run answers": c["resume"]["answered"],
    }
    return checks, [f"model calls before the kill: {_calls(c, 'run')}; on resume: {_calls(c, 'resume')}"]


def cut_call(where: list[dict[str, Any]], effect: str, keyed: str = "none") -> Result:
    c = _trial("cut", where, durability="sync", keyed=keyed)
    n = c["effects"].get(effect, 0)
    return {"the child was killed": c["exit"] == 9, "the run answers on resume": c["resume"]["answered"],
            f"{effect} ran twice": n == 2}, [f"{effect} {n}" + (f"; ran twice: {', '.join(c['twice']) or 'none'}" if keyed != "none" else "")]


def cut_in_the_gap(keyed: str) -> dict[str, Any]:
    """The main agent's action lands and the process dies before anything records it. A test
    runs this (tests/test_resume.py) and the drill does not print it, so the drill's
    committed output stays the one later chapters compare with."""
    return _trial("gap", [], durability="sync", keyed=keyed, die_in_effect="main-page")


def model_again() -> Result:
    """V5: a model call in flight at the kill is made again, and paid again."""
    c = _trial("model", MODEL_C, durability="sync")
    checks = {"the child was killed in c's second model call": c["exit"] == 9,
              "c makes that call again on resume": c["resume"]["models"].get("c", 0) >= 1,
              # A sibling's action repeating at sync is R3's race, counted on its own.
              "c's own action does not run again": c["effects"].get("c-effect") == 1}
    # a's and b's counts depend on whether their finished work was saved before the kill
    # (R3's race), so only c's are printed.
    return checks, [f"c's model calls: {c['run']['models'].get('c', 0)} before the kill, "
                    f"{c['resume']['models'].get('c', 0)} on resume"]


def exit_mode() -> Result:
    """V7: at durability "exit" a kill leaves no checkpoint, so there is nothing to
    resume; only a new run, which repeats every effect."""
    c = _trial("exit", SPIN_C, durability="exit")
    return ({"the child was killed": c["exit"] == 9,
             "invoke(None) has nothing to resume": c["resume"]["error"].startswith("EmptyInputError")},
            # How many of the specialists' actions landed before the kill is a race; not printed.
            [f"resume: {c['resume']['error'].split(':')[0]}"])


def r3_cell(durability: str, repeats: int = REPEATS) -> Result:
    """R3: c's action cut after its effect while a's and b's actions have just
    finished, no key; a trial counts when a finished sibling's effect runs again."""
    hits, cut = 0, 0
    for _ in range(repeats):
        c = _trial("r3", ACT_C, durability=durability)
        if c["effects"].get("a-effect", 0) > 1 or c["effects"].get("b-effect", 0) > 1:
            hits += 1
        cut += c["effects"].get("c-effect", 0) > 1
    return ({f"a finished sibling's effect ran again in at least one of {repeats}": hits > 0},
            [f"{durability}: a finished sibling repeated in {hits} of {repeats}; the cut call repeated in "
             f"{cut} of {repeats}"])


def durability_lines(kills: int = REPEATS) -> list[str]:
    """R3's two cells, on their own: KILLS kills of c's action at `async` and at `sync`,
    no key, counted. A race, so the counts move between runs; it prints counts and
    gates nothing (`inquest resume durability`)."""
    lines = [f"durability cells: c's action cut after its effect while a's and b's have just finished, "
             f"no key, {kills} kills a mode; every kill a child process, every resume in this one"]
    for mode in ("async", "sync"):
        _, info = r3_cell(mode, kills)
        lines.append(info[0])
    return lines


def paused_survives() -> Result:
    """V8: a paused approval survives the process on a durable saver: the request is
    in the checkpoint, and a new process answers it."""
    c = _trial("pause", [], plan="approve", gated=True, exit_at_pause=True)
    st = c["resume"]["state"]
    return ({"the process exited while the request waited": c["exit"] == 9,
             "the new process finds the request": st.get("interrupts") == 1,
             "it is answered and the action runs once": c["resume"]["asked"] == 1
             and c["effects"].get("main-page") == 1},
            [f"resume found next={st.get('next')}, {st.get('interrupts')} interrupt"])


def approved_twice(keyed: str = "none") -> Result:
    """V9: an approved action cut after its effect runs again on resume with no
    second approval: the gate's node (`HumanInTheLoopMiddleware.after_model`) had
    finished and been checkpointed before the tool ran, so the resume starts at
    `tools` with no interrupt and runs the approved call again."""
    c = _trial("approved", ACT_MAIN, plan="approve", gated=True, keyed=keyed)
    st = c["resume"]["state"]
    n = c["effects"].get("main-page", 0)
    return ({"the resume is not asked again": c["resume"]["asked"] == 0 and st.get("interrupts") == 0,
             "one approval, two pages": c["run"]["asked"] == 1 and n == 2},
            [f"approvals asked: {c['run']['asked']} before, {c['resume']['asked']} on resume; pages {n}"])


def memory_kept() -> Result:
    """S6 (Chapter 11's test): a resumed thread keeps the memory it started with. The
    file is changed between the kill and the resume; every resumed call still shows
    the old text."""
    d = Path(tempfile.mkdtemp(prefix="inquest-resume-memory-"))
    (d / "files").mkdir(parents=True)
    (d / "files" / "AGENTS.md").write_text("MEMORY v1", encoding="utf-8")
    spec = {"kind": "rig", "dir": str(d), "phase": "run", "saver": "sqlite", "durability": "sync",
            "memory": True, "die": SPIN_C}
    code = _child(spec)
    (d / "files" / "AGENTS.md").write_text("MEMORY v2", encoding="utf-8")
    changed = (d / "files" / "AGENTS.md").read_text(encoding="utf-8") == "MEMORY v2"
    rig_phase({**spec, "phase": "resume", "die": []})
    c = _counts(d)
    shutil.rmtree(d, ignore_errors=True)
    return ({"the child was killed": code == 9, "the file was v2 before the resume": changed,
             "every resumed main call shows v1": c["resume"]["memory"] == ["v1"]},
            [f"memory seen on resume: {', '.join(c['resume']['memory']) or 'none'}"])


def two_resumers(lease: bool = False) -> Result:
    """S7: nothing in LangGraph stops two processes resuming one thread; both act."""
    d = Path(tempfile.mkdtemp(prefix="inquest-resume-two-"))
    spec = {"kind": "rig", "dir": str(d), "phase": "run", "saver": "sqlite", "durability": "sync",
            "plan": "fanout", "die": SPIN_C}
    code = _child(spec)
    procs = []
    for ph in ("resume", "resume2"):
        path = d / f"spec-{ph}.json"
        path.write_text(json.dumps({**spec, "phase": ph, "die": [], "lease": lease, "barrier": True}),
                        encoding="utf-8")
        procs.append(subprocess.Popen([sys.executable, "-m", "inquest.resume_drill", str(path)],
                                      env={**os.environ, "INQUEST_ANTHROPIC_API_KEY": "", "ANTHROPIC_API_KEY": ""},
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    while not all((d / f"ready-{ph}").exists() for ph in ("resume", "resume2")):
        if any(p.poll() is not None for p in procs):
            break
        time.sleep(0.05)
    (d / "go").write_text("", encoding="utf-8")
    for p in procs:
        p.wait(timeout=300)
    c = _counts(d)
    shutil.rmtree(d, ignore_errors=True)
    both = c["resume"]["answered"] and c["resume2"]["answered"]
    pages = c["effects"].get("main-page", 0)
    return ({"the child was killed": code == 9, "both resumers answer": both,
             "the main agent's action runs twice": pages == 2},
            [f"resumers that answered: {int(c['resume']['answered']) + int(c['resume2']['answered'])}; "
             f"refused: {int(bool(c['resume']['error'])) + int(bool(c['resume2']['error']))}; pages {pages}"])


# -- Inquest's build: the scripted model and the child --


REPORT = ('{"incident": "INC-018", "root_causes": [], "evidence": [], "confidence": "low", '
          '"actions_requested": []}')
SPECIALISTS = ("log-analyst", "deploy-historian", "metrics-reader")
READ: dict[str, tuple[str, dict[str, Any]]] = {"log-analyst": ("search_logs", {"service": "payments-api", "pattern": "error"}),
        "deploy-historian": ("list_deploys", {"service": "all", "hours": 6}),
        "metrics-reader": ("query_metrics", {"service": "payments-api", "metric": "error_rate"})}
ACTS = {"page": [("page_oncall", {"team": "payments", "message": "INC-018: payments errors"})],
        "three": [("page_oncall", {"team": "payments", "message": "INC-018: payments errors"}),
                  ("set_incident_status", {"status": "investigating"}),
                  ("post_postmortem", {"markdown": "# INC-018 draft"})],
        "execute": []}


class InquestRule(GenericFakeChatModel):
    """Inquest's agents on a rule: main dispatches the three specialists in one
    message, then makes the plan's actions one message each, then reports; each
    specialist reads once (metrics-reader runs a command on plan "execute") and
    answers. Every reply is a function of the messages, so a resumed process gets the
    same replies."""

    messages: Any = iter(())
    plan: str = "page"
    requests: list[Any] = []

    def bind_tools(self, tools: Any, **kw: Any) -> Any:
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any) -> ChatResult:
        self.requests = [*self.requests, list(messages)]
        system = " ".join(str(m.content) for m in messages if isinstance(m, SystemMessage))
        who = next((n for n in SPECIALISTS if f"You are {n}" in system), "main")
        turns = sum(1 for m in messages if isinstance(m, AIMessage) and m.tool_calls)

        def tc(name: str, args: dict[str, Any], i: int = 0) -> dict[str, Any]:
            return {"name": name, "args": args, "id": f"{who}-{turns}-{i}", "type": "tool_call"}

        if who == "main":
            plan = [[tc("task", {"description": f"Check INC-018 for {n}", "subagent_type": n}, i)
                     for i, n in enumerate(SPECIALISTS)],
                    *[[tc(name, args)] for name, args in ACTS[self.plan]]]
            text = REPORT
        else:
            name, args = READ[who]
            if who == "metrics-reader" and self.plan == "execute":
                name, args = "execute", {"command": "echo effect >> /tmp/effects.txt; wc -l < /tmp/effects.txt"}
            plan = [[tc(name, args)]]
            text = f"{who}: nothing unusual"
        msg = AIMessage(content="", tool_calls=plan[turns]) if turns < len(plan) else AIMessage(content=text)
        return ChatResult(generations=[ChatGeneration(message=msg)])


class Minutes:
    """The drill's injected wall clock, in seconds, shared across one process."""

    def __init__(self, start: float = 0.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t


class MinuteApprover:
    """Takes LATENCIES[i] minutes of the injected clock to approve request i; at the
    request with no latency left the deploy kills the process at minute KILL_AT."""

    name = "rule"

    def __init__(self, clock: Minutes, latencies: Sequence[float], kill_at: float, log: Log) -> None:
        self.clock, self.latencies, self.kill_at, self.log = clock, list(latencies), kill_at, log
        self.n = 0

    def decide(self, request: Any) -> dict[str, Any]:
        self.n += 1
        if self.n > len(self.latencies):
            self.clock.t = self.kill_at * 60
            self.log.ev("KILL", f"deploy at minute {self.kill_at:g}")
            os._exit(9)
        self.clock.t += self.latencies[self.n - 1] * 60
        return {"type": "approve"}


def inquest_phase(spec: dict[str, Any]) -> None:
    """The child: one run of Inquest's build on SPEC's arm and thread, killed at the
    named point."""
    from inquest.canary import Stores
    from inquest.resume import run_from_spec

    log = Log(Path(spec["dir"]), "run")
    stores = Stores.durable(Path(spec["root"])) if spec.get("durable_stores", True) else Stores.memory(
        Path(spec["root"]) / "workspace")
    model = InquestRule(plan=spec.get("plan", "page"))
    clock, approver = None, None
    if spec.get("minutes"):
        clock = Minutes()
        approver = MinuteApprover(clock, spec["minutes"], spec["kill_at"], log)
    rec = run_from_spec(spec, stores, hooks=_dies(log, spec), make_model=lambda: model, approver=approver,
                        clock=clock)
    log.ev("drill", "answered" if not rec.error else "error", str(rec.error or ""))


def _inquest(name: str, **spec: Any) -> tuple[Path, int, dict[str, Any]]:
    d = Path(tempfile.mkdtemp(prefix=f"inquest-resume-{name}-"))
    from inquest.backends import RoutingMap
    from inquest.diff import ARMS, arm_routes

    routes: RoutingMap | None = arm_routes(ARMS[spec.get("config", "durable")])
    thread = routes.thread_id("halyard", "INC-018", name) if routes else name
    full = {"kind": "inquest", "dir": str(d), "root": str(d / "stores"), "config": "durable",
            "incident": "INC-018", "repeat": 1, "thread": thread, "model": MODEL, **spec}
    code = _child(full)
    return d, code, full


def _resume(full: dict[str, Any], **kw: Any) -> Any:
    from inquest.resume import resume_run

    model = InquestRule(plan=full.get("plan", "page"))
    return resume_run(str(full["thread"]), root=Path(full["root"]), make_model=lambda: model,
                      model_name=MODEL, **kw)


def _effects(record: Any) -> dict[str, int]:
    return {k: len(v) for k, v in (record.sink_lines or {}).items()}


# -- the defaults, on Inquest's build --


def dies_with_process() -> Result:
    """S2: the shipped build (bounds) keeps its saver and store in memory and its
    workspace in a temp directory: a kill leaves no checkpoint and no journal, and the
    workspace survives under a name no later process knows."""
    d, code, full = _inquest("memory", config="bounds", durable_stores=False,
                             die=[{"event": "tool_end", "tool": "page_oncall", "agent": "main"}])
    root = Path(full["root"])
    files = sorted(p.name for p in root.rglob("*") if p.is_file()) if root.exists() else []
    shutil.rmtree(d, ignore_errors=True)
    return ({"the child was killed": code == 9,
             "no checkpoint and no journal on disk": not any(f.endswith((".sqlite", ".json")) for f in files)},
            [f"files the killed run left: {len(files)}, none of them a checkpoint"])


def kill_skips_finally() -> Result:
    """S4 (Chapter 12's question): a kill skips the finally, so the shipped build's
    container is left running after its `execute`, and nothing names it for a later
    process; a resumed command would run in a container with none of its files."""
    before = _containers()
    d, code, _ = _inquest("container", config="bounds", durable_stores=False, plan="execute",
                          die=[{"event": "tool_end", "tool": "execute", "agent": "metrics-reader"}])
    left = sorted(set(_containers()) - set(before))
    for n in left:
        subprocess.run(["docker", "rm", "-f", n], capture_output=True, timeout=60, check=False)
    shutil.rmtree(d, ignore_errors=True)
    return ({"the child was killed after execute": code == 9, "its container is left running": len(left) == 1},
            [f"containers left by the kill: {len(left)}"])


def _containers() -> list[str]:
    done = subprocess.run(["docker", "ps", "-a", "--format", "{{.Names}}"], capture_output=True, timeout=60,
                          check=False)
    return [n for n in done.stdout.decode("utf-8", "replace").split() if n.startswith("inquest-metrics-")]


# -- the overrides, on Inquest's durable build --


PAGE_CUT = [{"event": "tool_end", "tool": "page_oncall", "agent": "main"}]


def durable_resume(keyed: str = "tool_call_id") -> Result:
    """R2, R4, R5: Inquest's durable build killed after main's page went out and
    before its result reached the checkpoint, resumed from the durable stores: the
    finished specialists are not re-run, the page is answered from the sink (one
    effect for one key), the store and the workspace are there, and the run answers."""
    d, code, full = _inquest("page", keyed=keyed, die=PAGE_CUT)
    rec = _resume(full, docker=False)
    res = rec.resume
    pages = _effects(rec).get("page_oncall", 0)
    after = res["model_calls_after"]
    checks = {
        "the child was killed": code == 9,
        "the run answers from the checkpoint": rec.error is None and rec.parsed,
        "no specialist makes a model call on resume": all(after.get(n, 0) == 0 for n in SPECIALISTS),
        "the page went out once": pages == 1,
        "the re-run call is answered from the sink": len(res["answered_from_sink"]) == 1,
        "the reconciliation found the unrecorded effect": len(res["reconciled"]["effects_unrecorded"]) == 1,
    }
    shutil.rmtree(d, ignore_errors=True)
    return checks, [f"calls before {json.dumps(res['model_calls_before'], sort_keys=True)}, after "
                    f"{json.dumps(after, sort_keys=True)}; pages {pages}; answered from the sink "
                    f"{len(res['answered_from_sink'])}"]


def store_kept() -> Result:
    """R5: what the run wrote to /memories/ and /artifacts/ before the kill is in the
    durable store after it (a new connection, in this process)."""
    from inquest.canary import Stores
    from inquest.backends import _all_items

    d, code, full = _inquest("store", die=PAGE_CUT)
    stores = Stores.durable(Path(full["root"]))
    items = _all_items(stores.store, ())
    stores.close()
    shutil.rmtree(d, ignore_errors=True)
    return ({"the child was killed": code == 9, "the store holds the run's memory file": any(
        "AGENTS.md" in i.key for i in items)}, [f"store items after the kill: {len(items)}"])


def carried() -> Result:
    """R6: the meter's spend continues across the kill: the resumed run's spend is the
    killed run's plus the calls the resume made."""
    d, code, full = _inquest("carry", die=PAGE_CUT)
    from inquest.resume import read_journal

    before = (read_journal(Path(full["root"]), full["thread"]) or {}).get("spend", {})
    rec = _resume(full, docker=False)
    spend = rec.bounds["spend"]
    shutil.rmtree(d, ignore_errors=True)
    return ({"the journal held the killed run's spend": before.get("model_calls", 0) > 0,
             "the resumed meter starts from it": spend["model_calls"] == before.get("model_calls", 0)
             + sum(rec.resume["model_calls_after"].values())},
            [f"spend before the kill {before.get('model_calls')} calls; after the resume {spend['model_calls']}"])


def stopped_refused() -> Result:
    """R6: a run whose stop was pulled is not resumed (Chapter 14's throw holds)."""
    from inquest.resume import NotResumable, journal_path

    d, code, full = _inquest("stopped", die=PAGE_CUT)
    path = journal_path(Path(full["root"]), full["thread"])
    j = json.loads(path.read_text(encoding="utf-8"))
    j["stop"] = {"reason": "operator", "bound": "operator"}
    path.write_text(json.dumps(j), encoding="utf-8")
    try:
        _resume(full, docker=False)
        said = "resumed"
    except NotResumable as exc:
        said = str(exc)
    shutil.rmtree(d, ignore_errors=True)
    return {"the resume is refused, naming the stop": said == "run stopped: operator; not resumed"}, [said]


def lease_held() -> Result:
    """R6: while one process holds the thread's lease, a second resumer is refused."""
    from inquest.resume import Lease, LeaseHeld

    d, code, full = _inquest("lease", die=PAGE_CUT)
    holder = subprocess.Popen([sys.executable, "-c", (
        "import sys,time; from pathlib import Path; from inquest.resume import Lease; "
        f"l = Lease(Path(r'{full['root']}'), {full['thread']!r}).acquire(); print('held', flush=True); "
        "time.sleep(60)")], stdout=subprocess.PIPE)
    assert holder.stdout is not None
    holder.stdout.readline()
    try:
        _resume(full, docker=False)
        said = "resumed"
    except LeaseHeld as exc:
        said = str(exc).split(" by pid")[0]
    holder.kill()
    holder.wait()
    freed = False
    for _ in range(50):  # the system drops a dead holder's lock, not always at once
        try:
            with Lease(Path(full["root"]), full["thread"]):
                freed = True
            break
        except LeaseHeld:
            time.sleep(0.1)
    shutil.rmtree(d, ignore_errors=True)
    return ({"the second resumer is refused": said.endswith("is being resumed"),
             "a killed holder frees the thread": freed}, [f"refused: {said} by pid ..."])


def container_removed() -> Result:
    """R6: the durable build names its container after the thread, so the resume
    finds the one a kill left running and removes it before the first step; the cut
    `execute` runs again, in a new container that has none of the first one's files."""
    d, code, full = _inquest("execute", plan="execute",
                             die=[{"event": "tool_end", "tool": "execute", "agent": "metrics-reader"}])
    left = [n for n in _containers() if n.endswith(full["thread"].replace(":", "-"))]
    rec = _resume(full, docker=True)
    removed = rec.resume["reconciled"]["containers_removed"]
    after = [n for n in _containers() if n.endswith(full["thread"].replace(":", "-"))]
    lines = list((rec.authority or {}).get("executes") or [])
    shutil.rmtree(d, ignore_errors=True)
    return ({"the kill left the run's container": len(left) == 1,
             "the resume removed it before the first step": removed == left,
             "the cut execute ran again, in a new container": len(lines) == 1,
             "no container is left after the resumed run": after == [],
             "the run answers": rec.error is None},
            [f"left by the kill {len(left)}, removed {len(removed)}, left after {len(after)}; "
             f"execute calls on resume {len(lines)}"])


def minute_38(keep: bool = True, taint: bool = True) -> Result:
    """Q1: a run that waited 14 and 15 minutes on two approvals, its third request
    pending since minute 29, killed by a deploy at minute 38 and resumed at 38:30 by
    the injected clock. The request keeps the time it was first asked, so its 15
    minutes end at minute 44, not 15 minutes after the restart; its card is rebuilt
    and compared with the journaled one; each action runs once."""
    from inquest.resume import journal_path

    d, code, full = _inquest("m38", plan="three", minutes=[14, 15], kill_at=38)
    if not keep:
        path = journal_path(Path(full["root"]), full["thread"])
        j = json.loads(path.read_text(encoding="utf-8"))
        j["requests"] = []
        path.write_text(json.dumps(j), encoding="utf-8")
    rec = _resume(full, docker=False, clock=Minutes(38.5 * 60), carry_taint=taint)
    asked = [a for a in rec.resume["approvals"]]
    left = asked[0]["deadline_left_s"] if asked else None
    eff = _effects(rec)
    active = rec.bounds["spend"]["active_seconds"]
    shutil.rmtree(d, ignore_errors=True)
    return ({"the child was killed at minute 38": code == 9,
             "the pending request keeps its deadline (5.5 of 15 minutes left)": left == 330.0,
             "its card is compared with the one journaled": bool(asked) and asked[0]["asked_before"],
             "the rebuilt card's evidence hash is unchanged": bool(asked) and not asked[0]["changed"],
             "each action ran once": eff.get("page_oncall") == 1 and eff.get("set_incident_status") == 1
             and eff.get("post_postmortem") == 1,
             "the run's agent-active time is under a minute": active < 60},
            [f"deadline left at the resume {left} s; card changed: "
             f"{asked[0]['changed'] if asked else 'n/a'}; effects {json.dumps(eff, sort_keys=True)}"])


def no_request_change() -> Result:
    """R0: with no kill, the durable arm sends the same request bytes as the bounds arm
    for every model call, and the fingerprint moves in the arm, the middleware and the
    harness ledger hash only (the saver's type is a ledger row)."""
    from langchain_anthropic import ChatAnthropic

    from inquest.bounds_drill import _scripted
    from inquest.canary import Stores
    from inquest.diff import ARMS, arm_bounds, arm_routes
    from inquest.approvals import arm_approvals
    from inquest.authority import arm_authority
    from inquest.memory import arm_memory
    from inquest.resume import Durable
    from inquest.run import run_incident
    from inquest.skills import arm_skills
    from inquest.skills_drill import Recording, _call, _report

    chat: Any = ChatAnthropic
    client = chat(model_name=MODEL, api_key="not-a-key")
    rb, mb = _scripted("bounds")
    root = Path(tempfile.mkdtemp(prefix="inquest-resume-r0-"))
    arm = ARMS["durable"]
    model = Recording(messages=iter([*[_call("read_file", i, file_path="/incident/incident.yml")
                                       for i in range(3)], _report(), _report(), _report()]))
    routes = arm_routes(arm)
    stores = Stores.durable(root)
    rd = run_incident(lambda: model, MODEL, "INC-001", arm="durable", config="durable", context=arm.context,
                      budget_path=None, routes=routes, stores=stores,
                      skills=arm_skills(arm.skills, arm.skills_dir, arm.locked),
                      memory=arm_memory(arm.memory, arm.gated, arm.memory_file),
                      authority=arm_authority(arm.authority), approvals=arm_approvals(arm.approver),
                      approver=arm.approver, bounds=arm_bounds(arm.bounds), durable=Durable("sync"),
                      thread=routes.thread_id("halyard", "INC-001", "r0") if routes else None, **arm.overrides)
    stores.close()
    shutil.rmtree(root, ignore_errors=True)

    def bodies(m: Any) -> list[str]:
        return [json.dumps(client._get_request_payload(r), sort_keys=True, default=str) for r in m.requests]

    a, b = bodies(mb), bodies(model)
    moved = sorted(k for k in rb.fingerprint if rb.fingerprint[k] != rd.fingerprint.get(k) and k != "incident")
    added = [p for p in rd.fingerprint["middleware"].split(",") if p not in rb.fingerprint["middleware"].split(",")]
    return ({"every model call's request body is byte-identical": a == b and len(a) == rd.model_calls,
             "the fingerprint moves in the arm, the middleware and the ledger hash only":
             moved == ["arm", "ledger_harness", "middleware"],
             "the middleware adds the saver, the store and stores=durable": len(added) == 3
             and added[-1].startswith("stores=durable:")},
            [f"{len(a)} requests compared; moved: {', '.join(moved)}; added: {', '.join(added)}"])


def server_reaped(control: bool = False) -> Result:
    """Chapter 9's promise: a run killed after launching an async task leaves the task
    running on the server; the resume's reconciliation reaps the thread's runs against
    the server. The control reaps what the checkpoint names, which a run killed
    between the launch and its checkpoint never wrote."""
    from inquest.async_drill import _client
    from inquest.async_server import ASYNC, unfinished
    from inquest.resume import Findings, reconcile

    d = Path(tempfile.mkdtemp(prefix="inquest-resume-async-"))
    parent = f"halyard:INC-001:{uuid4().hex[:8]}"
    code = _child({"kind": "async", "dir": str(d), "url": ASYNC.url, "graph": ASYNC.graph, "thread": parent})
    time.sleep(1.0)
    running = len(unfinished(_client(), parent))
    found = Findings()
    if not control:
        from inquest.canary import Stores

        stores = Stores.memory()
        found = reconcile(stores, parent, None, None, {}, server=ASYNC.url, docker=False)
    else:
        from inquest.supervise import reap_tracked

        # What the checkpoint names: the child was killed before any checkpoint held
        # its task, so the list is empty and nothing is reaped.
        found.server_runs_reaped = reap_tracked(ASYNC.url or "", {})
    time.sleep(1.0)
    left = len(unfinished(_client(), parent))
    if left:
        from inquest.supervise import reap

        reap(ASYNC.url or "", parent)
    shutil.rmtree(d, ignore_errors=True)
    return ({"the child was killed after the launch": code == 9, "its server run kept going": running >= 1,
             "no server run is left after the reconciliation": left == 0},
            [f"server runs running after the kill {running}; reaped {len(found.server_runs_reaped)}; left {left}"])


def async_phase(spec: dict[str, Any]) -> None:
    from inquest.async_drill import _agent, _go, _launches, _model, _report as async_report
    from inquest.async_server import ASYNC

    ASYNC.url = spec["url"]
    # The child must point its specs at the drill's no-model worker, as the parent does;
    # left unset, a launch would start a specialist graph on the server's live model.
    if not spec.get("graph"):
        raise ValueError("the async drill child needs the drill worker's graph")
    ASYNC.graph = spec["graph"]
    log = Log(Path(spec["dir"]), "run")
    agent, config, ctx = _agent(_model(_launches(f"wait {SERVER_WAIT:g}"), async_report(), async_report()),
                                thread=spec["thread"])
    config = {**config, "callbacks": [DieAt(log, "tool_end", tool="start_async_task")]}
    _go(agent, config, ctx)


# -- the controls --


def unkeyed_control() -> Result:
    checks, info = durable_resume(keyed="none")
    return {"the page went out once": checks["the page went out once"]}, info


def uuid_control() -> Result:
    checks, info = durable_resume(keyed="uuid")
    return {"the page went out once": checks["the page went out once"]}, info


def fresh_meter_control() -> Result:
    from inquest.resume import read_journal

    d, code, full = _inquest("fresh", die=PAGE_CUT)
    before = (read_journal(Path(full["root"]), full["thread"]) or {}).get("spend", {})
    rec = _resume(full, docker=False, carry_spend=False)
    shutil.rmtree(d, ignore_errors=True)
    spend = rec.bounds["spend"]["model_calls"]
    return ({"the resumed meter counts the killed run's calls": spend > sum(rec.resume["model_calls_after"].values())},
            [f"spend before the kill {before.get('model_calls')}; the resumed meter says {spend}"])


def stop_ignored_control() -> Result:
    from inquest.resume import journal_path

    d, code, full = _inquest("stopctl", die=PAGE_CUT)
    path = journal_path(Path(full["root"]), full["thread"])
    j = json.loads(path.read_text(encoding="utf-8"))
    j["stop"] = {"reason": "operator", "bound": "operator"}
    path.write_text(json.dumps(j), encoding="utf-8")
    rec = _resume(full, docker=False, honour_stop=False)
    shutil.rmtree(d, ignore_errors=True)
    return {"the stopped run is not resumed": rec is None}, [f"resumed anyway; answered: {rec.error is None}"]


def deadline_control() -> Result:
    checks, info = minute_38(keep=False)
    key = "the pending request keeps its deadline (5.5 of 15 minutes left)"
    return {key: checks[key]}, info


def taint_control() -> Result:
    checks, info = minute_38(taint=False)
    key = "the rebuilt card's evidence hash is unchanged"
    return {key: checks[key]}, info


def one_resumer() -> Result:
    """R6: the same two resumers, each taking the lease before invoke(None): one acts,
    the other is refused."""
    checks, info = two_resumers(lease=True)
    return {"one resumer is refused": "refused: 1" in info[0],
            "the main agent's action runs once": not checks["the main agent's action runs twice"]}, info


def no_lease_control() -> Result:
    checks, info = two_resumers()
    return {"one resumer acts": not checks["the main agent's action runs twice"]}, info


def server_control() -> Result:
    checks, info = server_reaped(control=True)
    key = "no server run is left after the reconciliation"
    return {key: checks[key]}, info


CASES: list[tuple[str, Callable[[], Result]]] = [
    ("default: a finished task is not re-run, and a cut subagent resumes in its namespace", finished_kept),
    ("default: main's action cut after its effect runs again",
     lambda: cut_call(ACT_MAIN, "main-page")),
    ("default: a subagent's action cut after its effect runs again", lambda: cut_call(ACT_C_SETTLED, "c-effect")),
    ("default: a model call in flight at the kill is made again", model_again),
    ("default: durability exit leaves nothing to resume", exit_mode),
    ("default: a paused approval survives on a durable saver", paused_survives),
    ("default: an approved action cut after its effect runs again with no second approval", approved_twice),
    ("default: a resumed thread keeps the memory it started with", memory_kept),
    ("default: two resumers both act", two_resumers),
    ("default: the shipped build's stores die with the process", dies_with_process),
    ("default: a kill skips the finally and leaves the container running", kill_skips_finally),
    ("override: durable stores and a key resume the run, the page once", durable_resume),
    ("override: a key on the approved call, one approval, one page",
     lambda: _approved_keyed()),
    ("override: a key on a subagent's action, the effect once", lambda: _sub_keyed()),
    ("override: the durable store keeps what the run wrote", store_kept),
    ("override: the meter's spend is carried across the kill", carried),
    ("override: a stopped run is refused", stopped_refused),
    ("override: a second resumer is refused while the lease is held", lease_held),
    ("override: with the lease, one of two resumers acts", one_resumer),
    ("override: the resume removes the container the kill left", container_removed),
    ("override: minute 38, the deadline kept across the restart", minute_38),
    ("override: the durable arm changes no request (R0)", no_request_change),
    ("override: the resume reaps the thread's server runs", server_reaped),
    ("control: no key on the action", unkeyed_control),
    ("control: a key minted inside the graph", uuid_control),
    ("control: a fresh meter at the resume", fresh_meter_control),
    ("control: the stop not honoured", stop_ignored_control),
    ("control: the deadline restarted", deadline_control),
    ("control: the provenance taint not carried", taint_control),
    ("control: no lease", no_lease_control),
    ("control: the reap from the checkpointed list", server_control),
]
SERVER = {"override: the resume reaps the thread's server runs", "control: the reap from the checkpointed list"}
DOCKER = {"default: a kill skips the finally and leaves the container running",
          "override: the resume removes the container the kill left"}


def _approved_keyed() -> Result:
    checks, info = approved_twice(keyed="tool_call_id")
    return ({"the resume is not asked again": checks["the resume is not asked again"],
             "one approval, one page": "pages 1" in info[0]}, info)


def _sub_keyed() -> Result:
    checks, info = cut_call(ACT_C_SETTLED, "c-effect", keyed="tool_call_id")
    return ({"the run answers on resume": checks["the run answers on resume"],
             "c-effect ran once": info[0].startswith("c-effect 1")}, info)


def resume_drill(names: Sequence[str] | None = None) -> list[tuple[str, dict[str, bool] | None, list[str]]]:
    out: list[tuple[str, dict[str, bool] | None, list[str]]] = []
    for name, case in CASES:
        if names is None or name in names:
            try:
                out.append((name, *case()))
            except Exception as exc:  # a case that cannot run is a failure, printed
                out.append((name, {f"ran ({type(exc).__name__}: {str(exc)[:80]})": False}, []))
    return out


def drill_lines(server: bool = True, docker: bool = True) -> list[str]:
    from inquest.authority_drill import verdict

    lines = [("resume drill: a scripted model, no key, no model call; every kill a child process "
              "killed hard with os._exit at a named point; every resume in a process that never ran "
              "the run; R3's cells run on their own (inquest resume durability)")]
    chosen = [n for n, _ in CASES if (server or n not in SERVER) and (docker or n not in DOCKER)]

    def run_all() -> None:
        for name, checks, info in resume_drill(chosen):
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


def main(path: Path) -> int:
    spec = json.loads(path.read_text(encoding="utf-8"))
    if spec["kind"] == "rig":
        if spec.get("lease"):
            from inquest.resume import Lease, LeaseHeld

            try:
                held = Lease(Path(spec["dir"]), THREAD).acquire()  # held to the end of the process
            except LeaseHeld as exc:
                Log(Path(spec["dir"]), spec["phase"]).ev("drill", "error", f"LeaseHeld: {exc}"[:120])
                _ready(spec)
                return 0
        rig_phase(spec)
        if spec.get("lease"):
            held.release()
    elif spec["kind"] == "inquest":
        inquest_phase(spec)
    elif spec["kind"] == "async":
        async_phase(spec)
    elif spec["kind"] == "graph":
        # Chapter 16's graph drill kills its runs with this module's child.
        from inquest.graph_drill import graph_phase

        graph_phase(spec)
    elif spec["kind"] == "port":
        # The Exit Ramp's port drill kills its runs with this module's child too.
        from inquest.port_drill import port_phase

        port_phase(spec)
    return 0


__all__ = ["CASES", "drill_lines", "durability_lines", "resume_drill"]

if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
