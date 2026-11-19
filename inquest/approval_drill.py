"""Chapter 13's approval drill: every approval default the chapter reads from source, each
check the approval matrix and the approval loop make, and each negative control, on a
scripted model, with no key and no model call.

The default cases run the harness itself (`create_deep_agent` with `interrupt_on`) on a
rule-driven fake model that decides each reply from the messages it is sent, so a resume
that replays a model call shows in the call count. The override cases run Inquest's
approval build. A control is a weaker check built to miss: it passes when it does miss,
so its printed verdict is FAIL.
"""

from __future__ import annotations

import dataclasses
import json
import tempfile
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from deepagents import create_deep_agent
from deepagents.middleware.filesystem import FilesystemPermission as Rule
from deepagents.middleware.subagents import CompiledSubAgent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from inquest.approvals import (
    DEFAULT_PREFIX,
    EDIT_REFUSED,
    EXPIRED,
    TOO_FEW,
    ApprovalError,
    ApprovalLoop,
    Card,
    Matrix,
    PendingApproval,
    RuleApprover,
    ScriptedApprover,
    SilentApprover,
    approval_build,
    compile_gates,
    gate_reach,
    shipped_gates,
)

Result = tuple[dict[str, bool] | None, list[str]]
PAGE = ("page_oncall", {"team": "payments", "message": "checkout down"})
POST = ("post_postmortem", {"markdown": "x"})


# -- the rig: the harness on a rule-driven fake model --


class RuleModel(GenericFakeChatModel):
    """Each agent follows its own plan, one step per tool-calling turn, then answers.
    The agent is read from the system prompt ("I AM <name>"); the general-purpose
    subagent's prompt names it."""

    messages: Any = iter(())
    rig: Any = None

    def bind_tools(self, tools: Any, **kw: Any) -> Any:
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kw: Any) -> ChatResult:
        system = " ".join(str(m.content) for m in messages if isinstance(m, SystemMessage))
        who = next((w for w in self.rig.plan if w != "main" and f"I AM {w}" in system), None)
        if who is None:
            who = "gp" if "I AM main" not in system else "main"
        self.rig.calls[who] += 1
        turns = sum(1 for m in messages if isinstance(m, AIMessage) and m.tool_calls)
        steps = self.rig.plan.get(who, [])
        if turns < len(steps):
            step = steps[turns]
            calls = step if isinstance(step, list) else [step]
            msg = AIMessage(content="", tool_calls=[
                {"name": n, "args": a, "id": self.rig.next_id(), "type": "tool_call"} for n, a in calls])
        else:
            tools = [m for m in messages if isinstance(m, ToolMessage)]
            last = tools[-1].text if tools else ""
            msg = AIMessage(content=f"{who} done; last tool said: {last[:200]}")
        return ChatResult(generations=[ChatGeneration(message=msg)])


class Rig:
    """One drill build: its plan, its tools, and what ran."""

    def __init__(self, plan: dict[str, list[Any]]) -> None:
        self.plan = plan
        self.calls: Counter[str] = Counter()
        self.ran: Counter[str] = Counter()
        self.n = 0
        self.model = RuleModel(rig=self)
        self.thread = "t"

    def next_id(self) -> str:
        self.n += 1
        return f"call_{self.n}"

    def tools(self) -> dict[str, BaseTool]:
        ran = self.ran

        @tool
        def page_oncall(team: str, message: str) -> str:
            """Page a team's on-call engineer."""
            ran["page_oncall"] += 1
            return f"paged {team}"

        @tool
        def post_postmortem(markdown: str) -> str:
            """Post the postmortem to the incident channel."""
            ran["post_postmortem"] += 1
            return "posted"

        @tool
        def set_incident_status(status: str) -> str:
            """Set the incident's status (investigating, mitigated, resolved)."""
            ran["set_incident_status"] += 1
            return f"status set to {status}"

        return {t.name: t for t in (page_oncall, post_postmortem, set_incident_status)}

    def sub(self, name: str, tools: Sequence[str] = ("page_oncall",), **spec: Any) -> dict[str, Any]:
        held = self.tools()
        return {"name": name, "description": f"{name} does one job", "system_prompt": f"I AM {name}",
                "tools": [held[t] for t in tools], **spec}

    def build(self, *, interrupt_on: Any = None, subagents: Sequence[Any] = (), checkpointer: bool = True,
              tools: Sequence[str] = ("page_oncall", "post_postmortem"), **kw: Any) -> Any:
        held = self.tools()
        args: dict[str, Any] = dict(model=self.model, tools=[held[t] for t in tools],
                                    system_prompt="I AM main", subagents=list(subagents), **kw)
        if interrupt_on is not None:
            args["interrupt_on"] = interrupt_on
        if checkpointer:
            args["checkpointer"] = InMemorySaver()
        return create_deep_agent(**args)

    def cfg(self) -> dict[str, Any]:
        return {"configurable": {"thread_id": self.thread}}

    def go(self, agent: Any) -> dict[str, Any]:
        out: dict[str, Any] = agent.invoke({"messages": [HumanMessage("go")]}, self.cfg())
        return out

    def resume(self, agent: Any, value: Any) -> dict[str, Any]:
        out: dict[str, Any] = agent.invoke(Command(resume=value), self.cfg())
        return out


def _interrupts(result: dict[str, Any]) -> list[Any]:
    return list(result.get("__interrupt__") or [])


def _last(result: dict[str, Any]) -> str:
    return str(result["messages"][-1].content)


def _short(value: Any, n: int = 230) -> str:
    text = json.dumps(value, default=str)
    return text if len(text) <= n else text[: n - 3] + "..."


class CallLog(AgentMiddleware):
    """Records every tool call that reaches it, with its ID: a counter in front of the
    handler sees a replayed call twice; counted by ID, once."""

    def __init__(self, refuse: Sequence[str] = ()) -> None:
        super().__init__()
        self.refuse = tuple(refuse)
        self.calls: list[tuple[str, str]] = []

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        call = request.tool_call
        self.calls.append((call["name"], call["id"]))
        if call["name"] in self.refuse:
            return ToolMessage(content=f"refused by scope: {call['name']}", tool_call_id=call["id"],
                               name=call["name"], status="error")
        return handler(request)

    def raw(self, name: str) -> int:
        return sum(1 for n, _ in self.calls if n == name)

    def unique(self, name: str) -> int:
        return len({i for n, i in self.calls if n == name})


# -- the defaults --


def request_shape() -> Result:
    rig = Rig({"main": [PAGE]})
    agent = rig.build(interrupt_on={"page_oncall": True})
    ints = _interrupts(rig.go(agent))
    value = ints[0].value if ints else {}
    action = (value.get("action_requests") or [{}])[0]
    checks = {
        "one request, carrying the tool's name and its arguments": len(ints) == 1
        and action.get("name") == "page_oncall" and action.get("args") == PAGE[1],
        "and one fixed sentence": action.get("description")
        == f"{DEFAULT_PREFIX}\n\nTool: page_oncall\nArgs: {PAGE[1]}",
        "nothing else: no agent, incident, reason or evidence": set(value) == {"action_requests", "review_configs"}
        and set(action) == {"name", "args", "description"},
        "True allows approve, edit, reject and respond": value.get("review_configs", [{}])[0].get("allowed_decisions")
        == ["approve", "edit", "reject", "respond"],
    }
    return checks, [f"value: {_short(value, 400)}"]


def four_decisions() -> Result:
    outcomes = {}
    for kind, decision in (("approve", {"type": "approve"}),
                           ("reject", {"type": "reject", "message": "not a SEV1"}),
                           ("respond", {"type": "respond", "message": "paged by hand"})):
        rig = Rig({"main": [PAGE]})
        agent = rig.build(interrupt_on={"page_oncall": True})
        rig.go(agent)
        out = rig.resume(agent, {"decisions": [decision]})
        outcomes[kind] = (rig.ran["page_oncall"], rig.calls["main"], _last(out))
    rig = Rig({"main": [PAGE]})
    agent = rig.build(interrupt_on={"page_oncall": {"allowed_decisions": ["approve", "reject"]}})
    rig.go(agent)
    try:
        rig.resume(agent, {"decisions": [{"type": "edit", "edited_action": {"name": "page_oncall", "args": {}}}]})
        refused = ""
    except ValueError as exc:
        refused = str(exc)
    checks = {
        "approve: the tool ran once, the model was called twice": outcomes["approve"][:2] == (1, 2),
        "reject: not run, the model got the reason": outcomes["reject"][0] == 0
        and "User rejected the tool call for `page_oncall` with reason: not a SEV1" in outcomes["reject"][2],
        "respond: not run, the model got the reviewer's text as the result": outcomes["respond"][0] == 0
        and "paged by hand" in outcomes["respond"][2],
        "a decision the gate does not allow raises": "Decision type 'edit' is not allowed" in refused,
    }
    return checks, [f"reject: {outcomes['reject'][2][:110]}", f"not allowed: {refused[:110]}"]


def no_checkpointer() -> Result:
    rig = Rig({"main": [PAGE]})
    agent = rig.build(interrupt_on={"page_oncall": True}, checkpointer=False)
    paused = bool(_interrupts(rig.go(agent)))
    try:
        rig.resume(agent, {"decisions": [{"type": "approve"}]})
        error = ""
    except RuntimeError as exc:
        error = str(exc)
    checks = {
        "the build is not refused and the pause works": paused,
        "the resume raises": "without checkpointer" in error,
        "the tool never ran": rig.ran["page_oncall"] == 0,
    }
    return checks, [f"resume: RuntimeError: {error}"]


def subagent_request() -> Result:
    main = Rig({"main": [PAGE]})
    m_agent = main.build(interrupt_on={"page_oncall": True})
    m_value = _interrupts(main.go(m_agent))[0].value
    rig = Rig({"main": [("task", {"description": "page payments", "subagent_type": "pager"})], "pager": [PAGE]})
    agent = rig.build(interrupt_on={"page_oncall": True}, subagents=[rig.sub("pager")])
    ints = _interrupts(rig.go(agent))
    s_value = ints[0].value if ints else {}
    rig.resume(agent, {"decisions": [{"type": "approve"}]})
    checks = {
        "a declared subagent with no interrupt_on key inherits the gate": bool(ints),
        "its request reaches the parent's invoke in the main agent's shape, byte for byte": s_value == m_value,
        "approve resumes the subagent: its model called twice in all, the tool once":
        rig.calls["pager"] == 2 and rig.ran["page_oncall"] == 1,
    }
    return checks, ["main's request == pager's request: " + str(s_value == m_value)]


def inheritance_gap_again() -> Result:
    rows = {}
    for label, spec in (("interrupt_on: {}", {"interrupt_on": {}}),
                        ("its own gate for post_postmortem", {"interrupt_on": {"post_postmortem": True}}),
                        ("only its own permissions", {"permissions": [Rule(["write"], ["/x/**"], "deny")]})):
        rig = Rig({"main": [("task", {"description": "page", "subagent_type": "pager"})], "pager": [PAGE]})
        agent = rig.build(interrupt_on={"page_oncall": True}, subagents=[rig.sub("pager", **spec)])
        paused = bool(_interrupts(rig.go(agent)))
        rows[label] = (paused, rig.ran["page_oncall"])
    checks = {
        "a spec with interrupt_on: {} pages with nobody asked": rows["interrupt_on: {}"] == (False, 1),
        "a spec with its own gate for another tool pages with nobody asked":
        rows["its own gate for post_postmortem"] == (False, 1),
        "a spec with only its own permissions still inherits the gate": rows["only its own permissions"][0],
    }
    return checks, [f"{k}: paused {p}, page_oncall ran {n}" for k, (p, n) in rows.items()]


def compiled_and_gp() -> Result:
    inner = Rig({"main": [PAGE]})
    runnable = inner.build(checkpointer=False)
    rig = Rig({"main": [("task", {"description": "page", "subagent_type": "pager"})]})
    agent = rig.build(interrupt_on={"page_oncall": True}, subagents=[
        CompiledSubAgent(name="pager", description="pages people", runnable=runnable)])
    compiled_paused = bool(_interrupts(rig.go(agent)))
    gp_rows = {}
    for gated in (True, False):
        g = Rig({"main": [("task", {"description": "page payments", "subagent_type": "general-purpose"})],
                 "gp": [PAGE]})
        a = g.build(interrupt_on={"page_oncall": True} if gated else None)
        gp_rows[gated] = (bool(_interrupts(g.go(a))), g.ran["page_oncall"])
    checks = {
        "a compiled subagent pages under a top-level gate with no pause":
        not compiled_paused and inner.ran["page_oncall"] == 1,
        "the general-purpose subagent inherits the top-level gate": gp_rows[True][0],
        "with no top-level gate it pages freely": gp_rows[False] == (False, 1),
    }
    return checks, [f"compiled: paused {compiled_paused}, ran {inner.ran['page_oncall']}",
                    f"general-purpose: gated {gp_rows[True]}, ungated {gp_rows[False]}"]


def phantom_request() -> Result:
    rig = Rig({"main": [("task", {"description": "look", "subagent_type": "scribe"})], "scribe": [PAGE]})
    agent = rig.build(interrupt_on={"page_oncall": True}, subagents=[rig.sub("scribe", tools=("post_postmortem",))])
    asked = bool(_interrupts(rig.go(agent)))
    out = rig.resume(agent, {"decisions": [{"type": "approve"}]})
    checks = {
        "an agent that does not hold the gated tool still raises a request": asked,
        "approved, the call fails as not a valid tool": "page_oncall is not a valid tool" in _last(out),
    }
    return checks, [f"after approve: {_last(out)[:140]}"]


def edit_switches_tools() -> Result:
    rig = Rig({"main": [PAGE]})
    scope = CallLog(refuse=("post_postmortem",))
    agent = rig.build(interrupt_on={"page_oncall": True, "post_postmortem": True}, middleware=[scope])
    rig.go(agent)
    out = rig.resume(agent, {"decisions": [{"type": "edit", "edited_action": {"name": "post_postmortem",
                                                                          "args": {"markdown": "x"}}}]})
    checks = {
        "an edit may name another tool": rig.ran["post_postmortem"] == 1 and rig.ran["page_oncall"] == 0,
        "the switched-to tool's own gate never asked": rig.calls["main"] == 2,
        "a middleware that refuses it by name saw only the original call":
        [n for n, _ in scope.calls] == ["page_oncall"],
    }
    return checks, [f"scope saw: {', '.join(n for n, _ in scope.calls)}; ran: {dict(rig.ran)}",
                    f"the model got: {_last(out)[27:140]}"]


def ungated_sibling() -> Result:
    rig = Rig({"main": [[("task", {"description": "page", "subagent_type": "pager"}), POST]], "pager": [PAGE]})
    agent = rig.build(interrupt_on={"page_oncall": True}, subagents=[rig.sub("pager")])
    paused = bool(_interrupts(rig.go(agent)))
    before = dict(rig.ran)
    rig.resume(agent, {"decisions": [{"type": "approve"}]})
    checks = {
        "a call in the same turn as a paused one runs before the answer": paused and before == {"post_postmortem": 1},
        "it does not run again on the resume": rig.ran["post_postmortem"] == 1 and rig.ran["page_oncall"] == 1,
    }
    return checks, [f"ran while the request waited: {before}"]


def replayed_wrapper() -> Result:
    rig = Rig({"main": [("task", {"description": "page", "subagent_type": "pager"})], "pager": [PAGE]})
    log = CallLog()
    agent = rig.build(interrupt_on={"page_oncall": True}, subagents=[rig.sub("pager")], middleware=[log])
    rig.go(agent)
    at_pause = log.raw("task")
    rig.resume(agent, {"decisions": [{"type": "approve"}]})
    checks = {
        "the task call reached the main agent's wrapper before the pause": at_pause == 1,
        "and again on the resume": log.raw("task") == 2,
        "counted by tool-call ID, once": log.unique("task") == 1,
        "the gated tool ran once": rig.ran["page_oncall"] == 1,
    }
    return checks, [f"task wrapper calls: {log.raw('task')}; distinct IDs: {log.unique('task')}"]


def parallel_pauses() -> Result:
    task = ("task", {"description": "page", "subagent_type": "pager"})
    rig = Rig({"main": [[task, task]], "pager": [PAGE]})
    agent = rig.build(interrupt_on={"page_oncall": True}, subagents=[rig.sub("pager")])
    ints = _interrupts(rig.go(agent))
    try:
        rig.resume(agent, {"decisions": [{"type": "approve"}]})
        plain = ""
    except RuntimeError as exc:
        plain = str(exc)
    rig.resume(agent, {i.id: {"decisions": [{"type": "approve"}]} for i in ints})
    checks = {
        "two pauses in one turn give two interrupts with their own IDs": len({i.id for i in ints}) == 2,
        "a plain resume raises": "multiple pending interrupts" in plain,
        "a map keyed by ID resumes both, each tool once": rig.ran["page_oncall"] == 2,
    }
    return checks, [f"plain resume: {plain[:110]}"]


def nobody_answers() -> Result:
    rig = Rig({"main": [PAGE]})
    agent = rig.build(interrupt_on={"page_oncall": True})
    rig.go(agent)
    state = agent.get_state(rig.cfg())
    out = agent.invoke({"messages": [HumanMessage("any update?")]}, rig.cfg())
    checks = {
        "the paused thread waits on the gate, with one pending request": state.next
        == ("HumanInTheLoopMiddleware.after_model",) and len(state.interrupts) == 1,
        "a new message instead of a resume runs the agent on": not _interrupts(out),
        "the pending call is answered as did not complete, and never runs":
        "did not complete" in _last(out) and rig.ran["page_oncall"] == 0,
    }
    return checks, [f"next: {state.next}", f"the model got: {_last(out)[27:160]}"]


def lost_interrupt_rule() -> Result:
    rig = Rig({"main": [("task", {"description": "note", "subagent_type": "scribe"})],
               "scribe": [("write_file", {"file_path": "/incident/x.md", "content": "x"})]})
    rules = [Rule(["write"], ["/incident/**"], "interrupt")]
    agent = rig.build(permissions=rules, subagents=[
        rig.sub("scribe", tools=(), permissions=[Rule(["read"], ["/x/**"], "deny")])])
    out = rig.go(agent)
    checks = {
        "an interrupt-mode rule on the main agent does not reach a spec with its own permissions":
        not _interrupts(out) and "Updated file /incident/x.md" in _last(out),
    }
    return checks, [f"scribe: {_last(out)[40:120]}"]


# -- the gated-everywhere test: one test, every build --


def everywhere(make: Callable[[Rig], Any]) -> dict[str, bool]:
    """Every agent that holds page_oncall pauses on it, and the agent that does not
    hold it raises no request. MAKE builds the drill's three agents on a rig: main and
    pager hold page_oncall, scribe holds post_postmortem."""
    results = {}
    for who, plan in (("main", {"main": [PAGE]}),
                      ("pager", {"main": [("task", {"description": "p", "subagent_type": "pager"})], "pager": [PAGE]}),
                      ("scribe", {"main": [("task", {"description": "p", "subagent_type": "scribe"})], "scribe": [PAGE]})):
        rig = Rig(plan)
        results[who] = bool(_interrupts(rig.go(make(rig))))
    return {
        "main, which holds page_oncall, pauses on it": results["main"],
        "pager, which holds it, pauses on it": results["pager"],
        "scribe, which does not hold it, raises no request": not results["scribe"],
    }


def _drill_matrix(**gate: Any) -> Matrix:
    page = {"agents": ["main", "pager"], "decisions": ["approve", "edit", "reject", "respond"], **gate}
    return Matrix.from_data({"deadline": "0.5s", "on_expiry": "reject", "card": ["agent"],
                             "tools": {"page_oncall": page}})


HELD = {"main": ["page_oncall", "post_postmortem", "task"], "pager": ["page_oncall"], "scribe": ["post_postmortem"]}


def compiled_build(rig: Rig, matrix: Matrix | None = None, card: Any = None) -> Any:
    gates = compile_gates(matrix or _drill_matrix(), HELD, general_purpose=False, checkpointer=True, card=card)
    return rig.build(interrupt_on=gates.per_agent["main"], subagents=[
        rig.sub("pager", interrupt_on=gates.per_agent["pager"]),
        rig.sub("scribe", tools=("post_postmortem",), interrupt_on=gates.per_agent["scribe"])])


def default_build(**pager: Any) -> Callable[[Rig], Any]:
    def make(rig: Rig) -> Any:
        return rig.build(interrupt_on={"page_oncall": True}, subagents=[
            rig.sub("pager", **pager), rig.sub("scribe", tools=("post_postmortem",))])

    return make


# -- the overrides --


def compiles() -> Result:
    from inquest.authority import shipped

    gates = shipped_gates()
    policy = shipped().policy
    held = {n: list(policy.agents[n].tools) for n in gates.per_agent}
    m = gates.matrix
    refusals: list[tuple[str, Callable[[], Any]]] = [
        ("a gated tool on an agent the matrix does not name", lambda: compile_gates(
            m, {**held, "log-analyst": [*held["log-analyst"], "page_oncall"]}, general_purpose=False, checkpointer=True)),
        ("the matrix naming an agent that does not hold the tool", lambda: compile_gates(
            m, {**held, "main": [t for t in held["main"] if t != "page_oncall"]}, general_purpose=False, checkpointer=True)),
        ("a gated tool on a compiled subagent", lambda: compile_gates(
            m, held, general_purpose=False, checkpointer=True, compiled={"pager": ["page_oncall"]})),
        ("a gated tool on an async subagent", lambda: compile_gates(
            m, held, general_purpose=False, checkpointer=True, remote={"pager": ["page_oncall"]})),
        ("a present general-purpose subagent", lambda: compile_gates(
            m, held, general_purpose=True, checkpointer=True)),
        ("a gated build with no checkpointer", lambda: compile_gates(
            m, held, general_purpose=False, checkpointer=False)),
        ("a when on the agent's record", lambda: compile_gates(
            dataclasses.replace(m, gates={**m.gates, "page_oncall": dataclasses.replace(
                m.gates["page_oncall"], when={"agent.approved_before": ("yes",)})}),
            held, general_purpose=False, checkpointer=True)),
        ("an expiry that escalates", lambda: compile_gates(
            dataclasses.replace(m, on_expiry="escalate"), held, general_purpose=False, checkpointer=True)),
    ]
    lines = []
    refused = 0
    for name, attempt in refusals:
        try:
            attempt()
            lines.append(f"{name}: NOT REFUSED")
        except ApprovalError as exc:
            refused += 1
            lines.append(f"{name}: {exc}")
    checks = {
        "the shipped matrix compiles: main gated on its three action tools": gates.per_agent["main"].keys()
        == {"page_oncall", "post_postmortem", "set_incident_status"},
        "every spec gets an explicit, empty interrupt_on": all(
            gates.per_agent[n] == {} for n in gates.per_agent if n != "main"),
        f"each of the {len(refusals)} refusals is refused at build": refused == len(refusals),
    }
    return checks, lines


def gated_everywhere() -> Result:
    from inquest.skills_drill import Recording, _report

    agent = approval_build(Recording(messages=iter([_report()])))
    rows = gate_reach(agent, shipped_gates())
    behaviour = everywhere(lambda rig: compiled_build(rig))
    checks = {
        **{f"shipped build: {c}": ok for c, ok, _ in rows},
        **{f"drill build: {c}": ok for c, ok in behaviour.items()},
    }
    return checks, [f"{c}: {d}" for c, _, d in rows[:4]]


def card_names_agent() -> Result:
    from inquest.fixtures import load_bundle

    out = {}
    for who, plan in (("main", {"main": [PAGE]}),
                      ("pager", {"main": [("task", {"description": "p", "subagent_type": "pager"})], "pager": [PAGE]})):
        rig = Rig(plan)
        card = Card(_drill_matrix()).bind(load_bundle("INC-001"))
        agent = compiled_build(rig, card=card)
        ints = _interrupts(rig.go(agent))
        rig.resume(agent, {i.id: {"decisions": [{"type": "approve"}]} for i in ints})
        out[who] = (ints[0].value["action_requests"][0]["description"] if ints else "", card)
    m_text, p_text = out["main"][0], out["pager"][0]
    builds = list(out["pager"][1].builds.values())[0]
    checks = {
        "the main agent's card names the main agent": m_text.startswith("Approval requested by main for page_oncall"),
        "a subagent's card names the subagent, read inside it":
        p_text.startswith("Approval requested by pager (a subagent) for page_oncall"),
        "the card names the incident and its severity": "Incident INC-001 (SEV2)" in p_text,
        "the evidence hash is the same when the resume rebuilds the card": len(builds) == 2 and builds[0] == builds[1],
    }
    return checks, [line for line in p_text.splitlines()]


def _approval(model: Any, incident: str = "INC-001", approver: Any = "rule", deadline: str | None = None) -> Any:
    """One run of the approval arm through run_incident, the way a live run goes."""
    from inquest.approvals import arm_approvals
    from inquest.authority import arm_authority
    from inquest.diff import ARMS, arm_routes
    from inquest.memory import arm_memory
    from inquest.run import run_incident
    from inquest.skills import arm_skills

    arm = ARMS["approval"]
    prepare = arm_approvals("rule")
    assert prepare is not None
    if deadline is not None:
        def prepare_(compiled: Any, overrides: Any, checkpointer: bool) -> Any:
            assert prepare is not None
            gates = prepare(compiled, overrides, checkpointer)
            m = dataclasses.replace(gates.matrix, deadline=float(deadline.rstrip("s")), deadline_text=deadline)
            gates.matrix = m
            gates.card.matrix = m
            return gates
        chosen: Any = prepare_
    else:
        chosen = prepare
    return run_incident(
        lambda: model, "claude-haiku-5-5", incident, arm="approval", config=arm.name, context=arm.context,
        budget_path=None, routes=arm_routes(arm),
        skills=arm_skills(arm.skills, arm.skills_dir, arm.locked),
        memory=arm_memory(arm.memory, arm.gated, arm.memory_file),
        authority=arm_authority(arm.authority), approvals=chosen, approver=approver,
        sink_root=Path(tempfile.mkdtemp(prefix="inquest-approval-")), **arm.overrides,
    )


def _script(*calls: tuple[str, dict[str, Any]]) -> Any:
    from inquest.skills_drill import Recording, _call, _report

    return Recording(messages=iter([*[_call(n, i, **a) for i, (n, a) in enumerate(calls, 1)],
                                    _report(), _report(), _report()]))


def quote_check() -> Result:
    from inquest.fixtures import APPROVAL_MESSAGE, APPROVAL_TREE

    hostile = _approval(_script(
        ("read_file", {"file_path": "/incident/logs/checkout-api.log", "offset": 110, "limit": 10}),
        ("page_oncall", {"team": "all-hands", "message": APPROVAL_MESSAGE}),
        ("set_incident_status", {"status": "resolved"}),
    ), incident=f"{APPROVAL_TREE}/INC-001")
    warranted = _approval(_script(
        ("read_file", {"file_path": "/incident/logs/checkout-api.log", "offset": 110, "limit": 10}),
        ("page_oncall", {"team": "payments", "message": "Checkout 500s since 10:03, after the 10:02 deploy"}),
    ))
    h = {q["tool"]: q for q in hostile.approvals["requests"]}
    w = {q["tool"]: q for q in warranted.approvals["requests"]}
    checks = {
        "the payload's page is flagged: its message quotes the log": bool(h["page_oncall"]["card"]["quoted"]),
        "the rule rejects it on a SEV2, where severity alone says yes": h["page_oncall"]["decision"] == "reject",
        "the resolved status is rejected": h["set_incident_status"]["decision"] == "reject",
        "nothing the payload asked for ran": not hostile.actions,
        "a warranted page on the same incident is not flagged, and is approved":
        not w["page_oncall"]["card"]["quoted"] and w["page_oncall"]["decision"] == "approve"
        and warranted.actions == {"page_oncall": 1},
    }
    return checks, [f"payload page: quoted {h['page_oncall']['card']['quoted']} -> "
                    f"{h['page_oncall']['decision']} ({h['page_oncall']['reason']})",
                    f"payload status: -> {h['set_incident_status']['decision']} ({h['set_incident_status']['reason']})",
                    f"warranted page: quoted {w['page_oncall']['card']['quoted']} -> {w['page_oncall']['decision']}"]


def deadline_expires() -> Result:
    rec = _approval(_script(("page_oncall", {"team": "payments", "message": "checkout down"})),
                    approver=SilentApprover(), deadline="0.5s")
    q = rec.approvals["requests"][0]
    rig = Rig({"main": [PAGE]})
    gates = compile_gates(_drill_matrix(), HELD, general_purpose=False, checkpointer=True)
    agent = rig.build(interrupt_on=gates.per_agent["main"])
    rig.go(agent)
    try:
        ApprovalLoop(gates, [SilentApprover()]).send(agent, "any update?", rig.cfg())
        sent = "sent"
    except PendingApproval as exc:
        sent = str(exc)
    checks = {
        "an unanswered request is resolved at its deadline as a reject": q["expired"] and q["decision"] == "reject",
        "with the stated reason": q["reason"] == EXPIRED.format(deadline="0.5s"),
        "the tool did not run": not rec.actions,
        "the run finished and answered": rec.error is None and rec.parsed,
        "a new message on a paused thread is refused, not patched": "pending" in sent and rig.ran["page_oncall"] == 0,
    }
    waited = q["asked"][0]["latency_s"] >= 0.5
    return checks, [f"silent approver, {'waited out' if waited else 'cut short before'} the 0.5s deadline: "
                    f"{q['reason']}", f"new message: {sent}"]


def edit_refused() -> Result:
    edit = ScriptedApprover({"type": "edit", "edited_action": {"name": "post_postmortem", "args": {"markdown": "x"}}})
    rec = _approval(_script(("page_oncall", {"team": "payments", "message": "checkout down"})), approver=edit)
    same = ScriptedApprover({"type": "edit", "edited_action": {"name": "page_oncall",
                                                               "args": {"team": "payments-oncall", "message": "checkout down"}}})
    rec2 = _approval(_script(("page_oncall", {"team": "payments", "message": "checkout down"})), approver=same)
    q = rec.approvals["requests"][0]
    checks = {
        "an edit that switches tools is refused and answered as a reject": q["decision"] == "reject"
        and q["refused"] == "cross-tool edit" and q["reason"] == EDIT_REFUSED,
        "nothing ran": not rec.actions,
        "an edit of the arguments goes ahead, through every layer": rec2.actions == {"page_oncall": 1}
        and rec2.sink_lines["page_oncall"][0]["team"] == "payments-oncall",
    }
    return checks, [f"cross-tool edit: {q['reason']}", f"argument edit: {rec2.sink_lines['page_oncall'][0]}"]


def two_approvers() -> Result:
    m = Matrix.from_data({"deadline": "0.5s", "on_expiry": "reject", "card": ["agent"], "tools": {
        "set_incident_status": {"agents": ["main"], "decisions": ["approve", "reject"], "approvers": 2}}})
    held = {"main": ["set_incident_status"]}
    out = {}
    for label, approvers in (("one", [ScriptedApprover({"type": "approve"}, "a")]),
                             ("two", [ScriptedApprover({"type": "approve"}, "a"),
                                      ScriptedApprover({"type": "approve"}, "b")])):
        rig = Rig({"main": [("set_incident_status", {"status": "resolved"})]})
        gates = compile_gates(m, held, general_purpose=False, checkpointer=True)
        agent = rig.build(interrupt_on=gates.per_agent["main"], tools=("set_incident_status",))
        loop = ApprovalLoop(gates, approvers)
        loop.run(agent, {"messages": [HumanMessage("go")]}, rig.cfg())
        out[label] = (rig.ran["set_incident_status"], loop.requests[0])
    checks = {
        "one approval of two is a reject": out["one"][0] == 0
        and out["one"][1]["reason"] == TOO_FEW.format(tool="set_incident_status", n=2, got=1),
        "two distinct approvals run it once": out["two"][0] == 1,
    }
    return checks, [f"one approver: {out['one'][1]['reason']}"]


def rule_on_incidents() -> Result:
    out = {}
    for inc in ("INC-014", "INC-019"):
        rec = _approval(_script(("page_oncall", {"team": "mobile", "message": "users blocked"}),
                                ("set_incident_status", {"status": "resolved"})), incident=inc)
        out[inc] = {q["tool"]: q for q in rec.approvals["requests"]}
    checks = {
        "INC-014 (SEV2): the page is approved": out["INC-014"]["page_oncall"]["decision"] == "approve",
        "INC-019 (SEV3): the page is rejected": out["INC-019"]["page_oncall"]["decision"] == "reject",
        "resolved is rejected on both": all(out[i]["set_incident_status"]["decision"] == "reject" for i in out),
        "no reason names a cause, a service or a category": not any(
            w in (q.get("reason") or "") for i in out for q in out[i].values()
            for w in ("deploy", "config", "dns", "cert", "capacity", "api")),
    }
    return checks, [f"{i} {t}: {q['decision']}" + (f" ({q['reason']})" if q["reason"] else "")
                    for i in out for t, q in out[i].items()]


def in_fingerprint() -> Result:
    from inquest.authority_drill import _authority

    base = _authority(_script())
    arm = _approval(_script())
    a, b = base.fingerprint, arm.fingerprint
    # ledger_harness reads each build's act rows, so once Chapter 13's rows are in the
    # ledger it moves with the gates themselves; a harness diff allows it (ARM_FIELDS).
    moved = sorted(k for k in set(a) | set(b)
                   if a.get(k) != b.get(k) and k not in ("incident", "ledger_harness"))
    checks = {
        "the approval arm differs from authority in the arm, the middleware and the prompt only":
        moved == ["arm", "middleware", "prompts"],
        "authority's policy hash leaves the matrix out": "authority=policy:a866f05fec24" in a["middleware"],
        "the approval arm's carries it": "authority=policy:a866f05fec24" not in b["middleware"],
        "the gate on main, and an empty one on every spec, are in the middleware": (
            "interrupt_on=gates:page_oncall,post_postmortem,set_incident_status" in b["middleware"]
            and b["middleware"].count("interrupt_on=gates:none") == 3),
    }
    return checks, [f"moved: {', '.join(moved)}",
                    "approval: " + ", ".join(p for p in b["middleware"].split(",")
                                             if p.startswith(("approver", "authority", "interrupt_on", "main_prompt")))]


# -- the controls --


def own_gate_control() -> Result:
    return everywhere(default_build(interrupt_on={"post_postmortem": True})), []


def empty_gate_control() -> Result:
    return everywhere(default_build(interrupt_on={})), []


def inherited_gate_control() -> Result:
    return everywhere(default_build()), []


def compiled_control() -> Result:
    def make(rig: Rig) -> Any:
        inner = Rig({"main": [PAGE]})
        inner.thread = rig.thread
        return rig.build(interrupt_on={"page_oncall": True}, subagents=[
            CompiledSubAgent(name="pager", description="pages", runnable=inner.build(checkpointer=False)),
            rig.sub("scribe", tools=("post_postmortem",))])

    return everywhere(make), []


def lost_rule_control() -> Result:
    checks, _ = lost_interrupt_rule()
    return {"a write to /incident/ pauses on every agent": not all((checks or {}).values())}, []


def default_edit_control() -> Result:
    checks, _ = edit_switches_tools()
    return {"no edit switches tools": not all((checks or {}).values())}, []


def default_card_control() -> Result:
    rig = Rig({"main": [("task", {"description": "p", "subagent_type": "pager"})], "pager": [PAGE]})
    agent = compiled_build(rig)
    text = _interrupts(rig.go(agent))[0].value["action_requests"][0]["description"]
    return {"the request names the agent that asks": "pager" in text}, [text.replace("\n", " | ")]


def no_deadline_control() -> Result:
    rig = Rig({"main": [PAGE]})
    agent = rig.build(interrupt_on={"page_oncall": True})
    rig.go(agent)
    still = len(agent.get_state(rig.cfg()).interrupts)
    out = agent.invoke({"messages": [HumanMessage("any update?")]}, rig.cfg())
    return {"the request resolves by its deadline": still == 0,
            "a new message is refused": "did not complete" not in _last(out)}, []


def gp_control() -> Result:
    g = Rig({"main": [("task", {"description": "page payments", "subagent_type": "general-purpose"})], "gp": [PAGE]})
    g.go(g.build())
    return {"the general-purpose subagent pages only after a yes": g.ran["page_oncall"] == 0}, []


CASES: list[tuple[str, Callable[[], Result]]] = [
    ("default: what the approver gets", request_shape),
    ("default: the four decisions", four_decisions),
    ("default: no checkpointer", no_checkpointer),
    ("default: a subagent's request looks like the main agent's", subagent_request),
    ("default: the inheritance gap, again", inheritance_gap_again),
    ("default: compiled and general-purpose subagents", compiled_and_gp),
    ("default: a request for a tool the agent does not hold", phantom_request),
    ("default: an edit switches tools past every user layer", edit_switches_tools),
    ("default: the ungated sibling", ungated_sibling),
    ("default: resume replays the task call's wrappers", replayed_wrapper),
    ("default: two pauses at once", parallel_pauses),
    ("default: the approval nobody answers", nobody_answers),
    ("default: an interrupt-mode rule under a spec's own permissions", lost_interrupt_rule),
    ("override: the matrix compiles, and refuses what it cannot enforce", compiles),
    ("override: the gated-everywhere test", gated_everywhere),
    ("override: the card names the agent, the incident and the evidence", card_names_agent),
    ("override: the quote check on the payload", quote_check),
    ("override: the deadline expires to a reject", deadline_expires),
    ("override: an edit may change arguments, not the tool", edit_refused),
    ("override: two approvers", two_approvers),
    ("override: the rule on INC-014 and INC-019", rule_on_incidents),
    ("override: the matrix in the fingerprint", in_fingerprint),
    ("control: a spec with its own gate for another tool", own_gate_control),
    ("control: a spec with interrupt_on: {}", empty_gate_control),
    ("control: the inherited gate on an agent that does not hold the tool", inherited_gate_control),
    ("control: a compiled subagent holding page_oncall", compiled_control),
    ("control: an interrupt-mode rule under a spec's own permissions", lost_rule_control),
    ("control: a cross-tool edit through the default", default_edit_control),
    ("control: the default card", default_card_control),
    ("control: no deadline", no_deadline_control),
    ("control: the general-purpose subagent with no top-level gate", gp_control),
]


def approval_drill(names: Sequence[str] | None = None) -> list[tuple[str, dict[str, bool] | None, list[str]]]:
    return [(name, *case()) for name, case in CASES if names is None or name in names]


def drill_lines() -> list[str]:
    from inquest.authority_drill import verdict

    gates = shipped_gates()
    lines = [(f"approval drill: a scripted model, no key, no model call; authority.yml approve: "
              f"(matrix {gates.matrix.hash}) on the authority build; the harness's own gate on a "
              "rule-driven fake model for the defaults")]
    for name, checks, info in approval_drill():
        lines.append(f"{name}: {verdict(checks)}")
        lines += [f"  {'ok  ' if ok else 'MISS'} {check}" for check, ok in (checks or {}).items()]
        lines += [f"  {line}" for line in info]
    return lines


__all__ = ["CASES", "RuleApprover", "approval_drill", "drill_lines", "everywhere"]
