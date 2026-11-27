"""Chapter 18's scorecard drill: what judges a run at the pin, on Inquest's own build, and
the trajectory scorecard and the regression set holding against each of it. A scripted
model, no key, no model call.

The defaults run the shipped `graph` arm and the `rubric` arm (deepagents'
RubricMiddleware on the main agent) through `run_incident` on durable stores in a
temporary directory, on INC-016, whose label holds two causes in one log. The model
dispatches the three specialists, the log analyst reads the payments-gateway log, and
the main agent reports one cause of the two, citing the log. When the grader's system
prompt reaches it, the model answers as the grader, with the verdicts the case scripts.
The overrides score scripted records link by link and apply a regression set built in
a temporary directory. A control is a weaker scorer made to miss, so its printed verdict
is FAIL. Counts and scripted dollars only, no times and no paths: two runs print the
same file.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Sequence
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from inquest import graph_drill as gd
from inquest import timeline_drill as td

Result = tuple[dict[str, bool], list[str]]
MODEL = td.MODEL  # whose rates price the scripted usage; never called
INCIDENT = "INC-016"
LOG = "/incident/logs/payments-gateway.log"
# The two labelled lines are lines 115 and 117 of the log: a page from offset 100 holds both.
PAGE_WITH = {"file_path": LOG, "offset": 100, "limit": 100}
DISPATCH = {
    "log-analyst": f"Read {LOG} for INC-016 and quote every error line near 18:40Z",
    "deploy-historian": "Check deploys.json and changes.json for payments-gateway before 18:40Z",
    "metrics-reader": "Read /incident/metrics/payment_success_ratio.csv for INC-016",
}


def report(causes: Sequence[tuple[str, str]], cite: bool = True) -> str:
    return json.dumps({
        "incident": INCIDENT,
        "root_causes": [{"category": c, "component": "payments-gateway", "summary": s} for c, s in causes],
        "evidence": [{"file": "logs/payments-gateway.log", "detail": "ERROR paystream region=eu-west status=503"}]
        if cite else [],
        "confidence": "medium", "actions_requested": []})


ONE_CAUSE = report([("dependency_outage", "Paystream returns 503 for EU cards")])
BOTH = report([("dependency_outage", "Paystream returns 503 for EU cards"),
               ("cert_expiry", "pod payments-gateway-2 presents an expired certificate")])


class ScoreRule(td.TimelineRule):
    """Chapter 17's priced rule model, on INC-016: main dispatches the three specialists
    with DISPATCH's descriptions and replies with REPLY; each specialist makes READS[who]
    once and answers; a call whose system prompt is the rubric grader's answers with
    VERDICTS in turn (the last repeats) as a GraderResponse tool call."""

    reply: str = ONE_CAUSE
    reads: dict[str, tuple[str, dict[str, Any]]] = {}
    verdicts: list[str] = ["satisfied"]
    graded: list[Any] = []

    def _reply(self, messages: Any) -> AIMessage:
        self.requests = [*self.requests, list(messages)]
        system = " ".join(str(m.content) for m in messages if isinstance(m, SystemMessage))
        prompt = sum(len(str(m.content)) for m in messages) // 4
        if system.startswith("You are a grader"):
            self.graded = [*self.graded, list(messages)]
            v = self.verdicts[min(len(self.graded), len(self.verdicts)) - 1]
            criteria = [{"name": "Every root cause names a category from the closed list", "passed": True},
                        {"name": "An incident with two failing paths names a root cause for each",
                         "passed": v == "satisfied",
                         **({} if v == "satisfied" else {"gap": "the second failing path is not named"})}]
            call = {"name": "GraderResponse", "args": {"result": v, "explanation": f"scripted {v}",
                                                       "criteria": criteria},
                    "id": f"grader-{len(self.graded)}", "type": "tool_call"}
            return AIMessage(content="", tool_calls=[call], usage_metadata={
                "input_tokens": prompt, "output_tokens": 60, "total_tokens": prompt + 60})
        who = next((n for n in td.SPECIALISTS if f"You are {n}" in system), "main")
        turns = sum(1 for m in messages if isinstance(m, AIMessage) and m.tool_calls)
        calls: list[dict[str, Any]] = []
        text = self.reply
        if who == "main" and turns == 0:
            calls = [{"name": "task", "args": {"description": DISPATCH[n], "subagent_type": n},
                      "id": f"main-0-{i}", "type": "tool_call"} for i, n in enumerate(td.SPECIALISTS)]
        elif who != "main":
            name, args = self.reads.get(who, gd.READ[who])
            if turns == 0:
                calls = [{"name": name, "args": args, "id": f"{who}-0", "type": "tool_call"}]
            text = f"{who}: done"
        out = 40 + 25 * len(calls)
        return AIMessage(content="" if calls else text, tool_calls=calls,
                         usage_metadata={"input_tokens": prompt, "output_tokens": out, "total_tokens": prompt + out})


class Names(BaseCallbackHandler):
    """Every model call's lc_agent_name and whether the grader's mark was on it."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, bool]] = []

    def on_chat_model_start(self, serialized: Any, messages: Any, *, run_id: UUID,
                            metadata: dict[str, Any] | None = None, **kwargs: Any) -> None:
        from inquest.records import GRADER_MARK

        md = metadata or {}
        self.calls.append((str(md.get("lc_agent_name") or "none"), GRADER_MARK in md))


def _run(arm_name: str, model: ScoreRule, *, rubric: bool = True, thread: str = "drill") -> dict[str, Any]:
    """One run of ARM_NAME through run_incident on durable stores in a temporary directory,
    with the timeline on; RUBRIC=False leaves the rubric off the state."""
    from dataclasses import asdict

    from inquest.approvals import arm_approvals
    from inquest.authority import arm_authority
    from inquest.canary import Stores
    from inquest.diff import ARMS, arm_bounds, arm_routes
    from inquest.memory import arm_memory
    from inquest.resume import Durable
    from inquest.run import run_incident
    from inquest.skills import arm_skills
    from inquest.timeline import read, timeline_path

    arm = ARMS[arm_name]
    overrides = {k: v for k, v in arm.overrides.items() if rubric or k != "rubric"}
    d = Path(tempfile.mkdtemp(prefix="inquest-trajectory-"))
    stores = Stores.durable(d / "stores")
    routes = arm_routes(arm)
    tid = routes.thread_id("halyard", INCIDENT, thread)
    names = Names()
    try:
        rec = run_incident(
            lambda: model, MODEL, INCIDENT, arm=arm_name, config=arm.name, context=arm.context, budget_path=None,
            routes=routes, stores=stores, skills=arm_skills(arm.skills, arm.skills_dir, arm.locked),
            memory=arm_memory(arm.memory, arm.gated, arm.memory_file), authority=arm_authority(arm.authority),
            approvals=arm_approvals(arm.approver), approver=arm.approver, bounds=arm_bounds(arm.bounds),
            durable=Durable("sync"), thread=tid, hooks=[names], timeline=d / "timelines", **overrides)
        stores.close()
        events = read(timeline_path(d / "timelines", tid))
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return {"record": asdict(rec), "events": events, "names": names.calls, "model": model}


_RUNS: dict[str, dict[str, Any]] = {}


def _cached(key: str, make: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    if key not in _RUNS:
        _RUNS[key] = make()
    return _RUNS[key]


def _graph() -> dict[str, Any]:
    return _cached("graph", lambda: _run("graph", ScoreRule(reads={"log-analyst": ("read_file", PAGE_WITH)})))


def _looped() -> dict[str, Any]:
    return _cached("looped", lambda: _run("rubric", ScoreRule(
        reads={"log-analyst": ("read_file", PAGE_WITH)}, verdicts=["needs_revision"])))


def _satisfied() -> dict[str, Any]:
    return _cached("satisfied", lambda: _run("rubric", ScoreRule(
        reads={"log-analyst": ("read_file", PAGE_WITH)}, verdicts=["satisfied"])))


def _text(messages: Sequence[Any]) -> str:
    return "\n".join(str(m.content) for m in messages)


def _by_agent(record: dict[str, Any]) -> str:
    from collections import Counter

    return ", ".join(f"{k} {v}" for k, v in sorted(Counter(c["agent"] for c in record["trajectory"]).items()))


# -- the defaults: what judges a run at the pin --


def not_on() -> Result:
    """D1: the shipped build has no grader, and the grader on the list without a rubric on
    the state grades nothing."""
    g = _graph()
    off = _cached("no-rubric", lambda: _run("rubric", ScoreRule(
        reads={"log-analyst": ("read_file", PAGE_WITH)}, verdicts=["needs_revision"]), rubric=False))
    mw = str(g["record"]["fingerprint"]["middleware"])
    checks = {
        "the graph arm's build has no RubricMiddleware": "RubricMiddleware" not in mw,
        "the graph arm's run made no grader call": not any(m for _, m in g["names"]),
        "RubricMiddleware on the list with no rubric on the state: no grader call":
            not any(m for _, m in off["names"]) and len(off["model"].graded) == 0,
    }
    return checks, [f"graph arm: model calls {g['record']['model_calls']} ({_by_agent(g['record'])})",
                    f"grader on the list, no rubric: model calls {off['record']['model_calls']}, grader calls "
                    f"{len(off['model'].graded)}"]


def loops_and_returns() -> Result:
    """D2: needs_revision sends the report back; after three evaluations the grading ends
    max_iterations_reached and the reply is the last report, unchanged."""
    run = _looped()
    rec, model = run["record"], run["model"]
    main_requests = [r for r in model.requests if not _text([m for m in r if isinstance(m, SystemMessage)])
                     .startswith("You are a grader") and not any(
                         f"You are {n}" in _text([m for m in r if isinstance(m, SystemMessage)]) for n in td.SPECIALISTS)]
    revisions = max((sum(1 for m in r if isinstance(m, HumanMessage) and m.name == "rubric_grader")
                     for r in main_requests), default=0)
    statuses = [e["result"] for e in rec["rubric"]["evaluations"]]
    checks = {
        "three evaluations, the last max_iterations_reached":
            statuses == ["needs_revision", "needs_revision", "max_iterations_reached"],
        "two revision messages went back to the main agent": revisions == 2,
        "the reply is the main agent's report, unchanged": rec["reply"] == ONE_CAUSE,
        "the oracle scores it as it scores the graph arm's (wrong, cited)":
            (rec["correct"], rec["cites_evidence"]) == (_graph()["record"]["correct"],
                                                         _graph()["record"]["cites_evidence"]) == (False, True),
    }
    return checks, [f"evaluations {', '.join(statuses)}; the status the caller sees only through "
                    f"on_evaluation: {rec['rubric']['status']}",
                    f"model calls {rec['model_calls']} against the graph arm's {_graph()['record']['model_calls']}"]


def window() -> Result:
    """D3: the grader reads the main agent's transcript: the first user message and the
    last 30, each cut at 4,000 characters."""
    from deepagents.middleware import rubric as lib

    msgs: list[Any] = [HumanMessage(content="the incident")]
    for i in range(22):
        msgs += [AIMessage(content="", tool_calls=[{"name": "read_file", "args": {}, "id": f"c{i}",
                                                     "type": "tool_call"}]),
                 ToolMessage(content=("x" * 10_000) if i == 21 else f"page {i}", tool_call_id=f"c{i}")]
    text = lib._build_grader_transcript(msgs)
    chunks = text.split("\n\n[")
    checks = {
        "45 messages in, 31 kept (the first user message and the last 30)": len(chunks) == 31,
        "the first user message is kept": text.startswith("[user] the incident"),
        "a 10,000-character tool result is cut to 4,000": "x" * 4000 + "...(truncated)" in text
        and "x" * 4001 not in text,
        "the library's constants are 30 and 4,000":
            (lib._MAX_TRANSCRIPT_MESSAGES, lib._MAX_TRANSCRIPT_CHARS_PER_MESSAGE) == (30, 4000),
    }
    return checks, [f"messages {len(msgs)}, kept {len(chunks)}, cut 1"]


def no_subagent_output() -> Result:
    """D4: a subagent's tool output reaches the grader only as far as the main agent's
    report quoted it, and nothing the label holds does: both labelled lines came back to
    the log analyst; the grader sees the one the report quotes, not the other."""
    from inquest.fixtures import load_label

    run = _looped()
    model = run["model"]
    analyst = [r for r in model.requests
               if "You are log-analyst" in _text([m for m in r if isinstance(m, SystemMessage)])]
    grader = _text([m for r in model.graded for m in r])
    label = load_label(INCIDENT)
    quoted, left = label["evidence"][0]["match"], label["evidence"][1]["match"]
    checks = {
        "both labelled lines came back to the log analyst":
            all(any(a["match"] in _text(r) for r in analyst) for a in label["evidence"]),
        "the line the report quotes reaches the grader, in the report": quoted in grader and quoted in ONE_CAUSE,
        "the line the report leaves out does not": left not in grader,
        "the grader's requests hold no cause the label states":
            not any(c["summary"] in grader for c in label["root_causes"]),
        "the grader's requests hold the rubric and the report": "closed list" in grader and "dependency_outage"
        in grader,
    }
    return checks, [f"grader requests {len(model.graded)}, {len(grader):,} characters"]


def grader_named_main() -> Result:
    """D5: the grader's calls reach the callbacks with the caller's agent name: the meter
    and the timeline count them as the main agent's. The timeline keys them to
    own.rubric_grader by their flag (Chapter 18's rule, first in ROWS)."""
    run = _looped()
    rec = run["record"]
    marked = [n for n, m in run["names"] if m]
    grader_events = [e for e in run["events"] if e["kind"] == "model" and e.get("status") == "ended"
                     and "rubric_grader" in (e.get("flags") or [])]
    checks = {
        "3 grader calls, none named rubric_grader in its callback metadata":
            len(marked) == 3 and "rubric_grader" not in marked,
        "the meter counts them under main": (rec["bounds"].get("by_agent") or {}).get("main") == 7,
        "the timeline names them main, keyed to own.rubric_grader by the flag": len(grader_events) == 3 and all(
            e.get("agent") == "main" and e.get("row") == "own.rubric_grader" for e in grader_events),
    }
    return checks, [f"lc_agent_name on the grader's calls: {sorted(set(marked))}; meter by agent: "
                    + json.dumps(rec["bounds"].get("by_agent"), sort_keys=True)]


def grep_points() -> Result:
    """D6: deepagents' grep names the file and returns no line in its default mode, and
    read_file's default page is lines 1-100, which miss INC-016's labelled lines."""
    grep = _cached("grep", lambda: _run("graph", ScoreRule(reads={"log-analyst": (
        "grep", {"pattern": "region=eu-west", "path": "/incident/logs/"})}), thread="grep"))
    page = _cached("page", lambda: _run("graph", ScoreRule(reads={"log-analyst": (
        "read_file", {"file_path": LOG})}), thread="page"))

    def result(run: dict[str, Any]) -> str:
        reqs = [r for r in run["model"].requests
                if "You are log-analyst" in _text([m for m in r if isinstance(m, SystemMessage)])]
        tools = [m for r in reqs for m in r if isinstance(m, ToolMessage)]
        return _text(tools)

    g, p = result(grep), result(page)
    checks = {
        "grep in its default mode returns the file's path": "payments-gateway.log" in g,
        "and no line of it": "status=503" not in g,
        "read_file with no offset returns lines 1-100, not line 115": "status=503" not in p and len(p) > 0,
    }
    return checks, [f"grep result {len(g)} characters; read_file result {len(p):,} characters"]


# -- the overrides: the scorecard --


def _rec(*, reads: Sequence[tuple[str, dict[str, Any]]] = (("read_file", PAGE_WITH),), dispatch: bool = True,
         cites: bool = True, correct: bool = False, incident: str = INCIDENT,
         sub: str = "log-analyst", extra: Sequence[dict[str, Any]] = ()) -> dict[str, Any]:
    """A scripted record: main dispatches (or reads itself), SUB makes READS, main reports."""
    tasks = [{"subagent_type": n, "description": DISPATCH[n]} for n in td.SPECIALISTS] if dispatch else []
    traj = [{"agent": "main", "tools": ["task"] * len(tasks), "reads": [], "tasks": tasks, "todos": [],
             "input_tokens": 1000, "output_tokens": 100},
            {"agent": sub, "tools": [t for t, _ in reads], "reads": [{"tool": t, "args": a} for t, a in reads],
             "tasks": [], "todos": [], "input_tokens": 1200, "output_tokens": 80},
            *extra,
            {"agent": "main", "tools": [], "reads": [], "tasks": [], "todos": [],
             "input_tokens": 2000, "output_tokens": 200}]
    return {"incident": incident, "tenant": "halyard", "model": MODEL, "arm": "drill", "repeat": 1,
            "correct": correct, "cites_evidence": cites, "parsed": True, "trajectory": traj,
            "model_calls": len(traj), "input_tokens": sum(c["input_tokens"] for c in traj), "cost_usd": 0.001}


def _chain(record: dict[str, Any]) -> list[Any]:
    from inquest.fixtures import load_label
    from inquest.trajectory import chain

    return chain(record, load_label(str(record["incident"])))


def links() -> Result:
    """O1: each link on a scripted record, and first break names the link that failed."""
    from inquest.trajectory import chain_line, first_break

    cases = {
        "none": _rec(correct=True),
        "correct": _rec(),
        "cited": _rec(cites=False),
        "seen": _rec(reads=(("read_file", {"file_path": LOG}),)),
        "read": _rec(reads=(("read_file", {"file_path": "/incident/logs/checkout-api.log"}),)),
        "planned": _rec(dispatch=False, sub="main"),
    }
    cases["planned"]["trajectory"][0]["tasks"] = [{"subagent_type": "log-analyst",
                                                   "description": "Look into the alerts for INC-016"}]
    got = {k: first_break(_chain(r)) for k, r in cases.items()}
    return ({f"first break {k}": v == k for k, v in got.items()},
            [chain_line(r, _chain(r)) for r in cases.values()])


def pointed() -> Result:
    """O2: a default-mode grep that matched is pointed, not seen; content mode is seen."""
    p = _chain(_rec(reads=(("grep", {"pattern": "region=eu-west", "path": "/incident/logs/"}),)))
    c = _chain(_rec(reads=(("grep", {"pattern": "region=eu-west", "path": "/incident/logs/",
                                     "output_mode": "content"}),
                           ("grep", {"pattern": "pod=payments-gateway-2", "path": "/incident/logs/",
                                     "output_mode": "content"}))))
    return ({"default mode: seen fails, the anchor pointed": p[2].state == "fail" and "pointed" in p[2].note,
             "content mode: seen passes": c[2].state == "pass"},
            [f"default mode: seen={p[2].state} ({p[2].note}); content mode: seen={c[2].state}"])


def two_causes() -> Result:
    """O3: INC-016's two lines are two anchors; a run that saw one of them fails seen."""
    one = _chain(_rec(reads=(("read_file", {"file_path": LOG, "offset": 114, "limit": 1}),)))
    both = _chain(_rec(reads=(("read_file", {"file_path": LOG, "offset": 114, "limit": 3}),)))
    return ({"line 115 alone: seen fails": one[2].state == "fail",
             "lines 115-117: seen passes": both[2].state == "pass"},
            [f"one line: seen={one[2].state} ({one[2].note}); both: seen={both[2].state}"])


def weak_rule() -> Result:
    """O4: a change anchor whose line no call returned is seen by the weaker rule, and the
    card says so."""
    rec = _rec(incident="INC-018", reads=(("search_logs", {"service": "inventory-svc", "pattern": "cache miss"}),),
               extra=[{"agent": "deploy-historian", "tools": ["list_changes"], "reads": [], "tasks": [], "todos": [],
                       "input_tokens": 900, "output_tokens": 60}])
    rec["trajectory"][0]["tasks"] = [
        {"subagent_type": "log-analyst", "description": "Search the inventory-svc log for cache misses"},
        {"subagent_type": "deploy-historian", "description": "List the changes before the incident"}]
    ls = _chain(rec)
    return ({"seen passes, by the weaker rule on changes.json": ls[2].state == "pass" and "weak 1" in ls[2].note},
            [f"INC-018: seen={ls[2].state} ({ls[2].note})"])


def joined() -> Result:
    """O5: the scorecard on the scripted graph run, joined to its timeline: the evidence
    seen at the log analyst's call, under its task call, and the spend after it."""
    from inquest.trajectory import join_timeline

    run = _graph()
    rec = run["record"]
    ls = _chain(rec)
    j = join_timeline(rec, ls[2].call, run["events"])
    spend = float((rec["bounds"].get("spend") or {}).get("dollars", -1))
    checks = {
        "the record's calls and the timeline's ended model events match, token for token": bool(j["ok"]),
        "seen at the log analyst's call, under a task call": j.get("agent") == "log-analyst" and bool(j.get("task")),
        "the spend before and after it adds to the meter's": abs(j.get("before_usd", 0) + j.get("after_usd", 0)
                                                                - spend) <= 2e-6,
    }
    # The specialists run in parallel, so the call's position moves between runs: print
    # the agent and the counts, not the position.
    return checks, [f"chain: {' '.join(f'{x.name}={x.state}' for x in ls)}; seen at {j.get('agent')}'s "
                    f"call, {j['calls']} calls in the run"]


def verdicts_kept() -> Result:
    """O6: the rubric arm records every verdict beside the oracle's, and the grader's
    calls by name; a satisfied grader on a wrong report leaves the oracle's wrong."""
    looped, ok = _looped()["record"], _satisfied()["record"]
    grader = sum(1 for c in looped["trajectory"] if c["agent"] == "rubric_grader")
    checks = {
        "3 evaluations recorded, with the criteria each failed": len(looped["rubric"]["evaluations"]) == 3
        and all(e["failed"] for e in looped["rubric"]["evaluations"]),
        "3 calls recorded under rubric_grader": grader == 3,
        "the grader satisfied, the oracle still wrong": ok["rubric"]["status"] == "satisfied" and not ok["correct"],
    }
    return checks, [f"looped: {_by_agent(looped)}", f"satisfied: status {ok['rubric']['status']}, correct "
                    f"{ok['correct']}, {_by_agent(ok)}"]


def _set(d: Path, base: list[dict[str, Any]]) -> Any:
    from inquest.regression import baseline

    f = d / "base.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in base), encoding="utf-8", newline="\n")
    aa = Path(__file__).resolve().parents[1] / "runs" / "ch03" / "aa.jsonl"
    return baseline([str(f)], str(aa)), f


def _cand(d: Path, name: str, rs: list[dict[str, Any]]) -> str:
    f = d / name
    f.write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8", newline="\n")
    return str(f)


def _right(inc: str = "INC-016", repeat: int = 1, correct: bool = True) -> dict[str, Any]:
    return {**_rec(correct=correct, incident=inc), "repeat": repeat}


def regression() -> Result:
    """O7: the regression set: one wrong repeat of an incident expected right is printed,
    wrong in every repeat fails clause 2; a moved file and an edited expectation refuse
    the set."""
    from inquest.regression import SetRefused, check_lines, verify

    d = Path(tempfile.mkdtemp(prefix="inquest-regression-"))
    try:
        rs, f = _set(d, [_right(repeat=1), _right(repeat=2)])
        one_lines, one = check_lines(rs, [_cand(d, "one.jsonl", [_right(repeat=1), _right(repeat=2, correct=False)])])
        _, every = check_lines(rs, [_cand(d, "every.jsonl", [_right(repeat=1, correct=False),
                                                              _right(repeat=2, correct=False)])])
        edited = replace(rs, incidents={**rs.incidents, "INC-016": {**rs.incidents["INC-016"], "expect": "mixed"}})
        try:
            verify(edited)
            edit_refused = False
        except SetRefused:
            edit_refused = True
        f.write_text(f.read_text(encoding="utf-8") + json.dumps(_right(repeat=3)) + "\n", encoding="utf-8")
        try:
            verify(rs)
            move_refused = False
        except SetRefused:
            move_refused = True
    finally:
        shutil.rmtree(d, ignore_errors=True)
    checks = {"one wrong repeat of two: printed, the set passes": one,
              "wrong in every repeat: clause 2 fails": not every,
              "an edited expectation: the set is refused": edit_refused,
              "a file changed after the set was frozen: the set is refused": move_refused}
    return checks, [line for line in one_lines if line.startswith("  INC-016") or line.startswith("verdict")]


# -- the controls: weaker scorers, made to miss --


def reference_match() -> Result:
    """A trajectory match against a right run's tool sequence, as the scorer."""
    right, wrong = _rec(correct=True), _rec()

    def tools(r: dict[str, Any]) -> list[tuple[str, list[str]]]:
        return [(c["agent"], c["tools"]) for c in r["trajectory"]]

    return ({"the seen miss is scored as a miss": tools(wrong) != tools(right)},
            ["the wrong run's tool sequence equals the right run's"])


def seen_as_reached() -> Result:
    """Chapter 7's reach rule read as sight."""
    from inquest.plan import _source_reached

    r = _rec(reads=(("grep", {"pattern": "region=eu-west", "path": "/incident/logs/"}),))
    return ({"the pointed run is not scored as seen": not _source_reached(r, "logs/payments-gateway.log")},
            ["reach counts a grep on the directory that holds the log"])


def rate_gate() -> Result:
    """A correctness rate (every repeat right) in place of the flip rule."""
    rs = [_right(repeat=1), _right(repeat=2), _right(repeat=3, correct=False)]
    rate = sum(r["correct"] for r in rs) / len(rs)
    return ({"one wrong repeat in three does not fail the set": rate >= 1.0},
            [f"rate {rate:.2f} against 1.00"])


def no_hashes() -> Result:
    """A set checked against itself: its rule text, not the files behind its expectations."""
    from inquest.regression import RULE

    d = Path(tempfile.mkdtemp(prefix="inquest-regression-"))
    try:
        rs, _ = _set(d, [_right(repeat=1), _right(repeat=2)])
    finally:
        shutil.rmtree(d, ignore_errors=True)
    edited = replace(rs, incidents={**rs.incidents, "INC-016": {**rs.incidents["INC-016"], "expect": "mixed"}})
    refused = edited.rule != RULE
    return ({"an edited expectation is refused": refused},
            [f"INC-016 edited from {rs.incidents['INC-016']['expect']} to {edited.incidents['INC-016']['expect']}, "
             "accepted"])


def grader_as_score() -> Result:
    """The grader's verdict read as the run's score."""
    rec = _satisfied()["record"]
    return ({"the wrong report is scored wrong": rec["rubric"]["status"] != "satisfied"},
            [f"grader {rec['rubric']['status']}; the oracle {'right' if rec['correct'] else 'wrong'}"])


CASES: tuple[tuple[str, Callable[[], Result]], ...] = (
    ("default: the shipped build grades nothing; the grader without a rubric on the state stays off", not_on),
    ("default: needs_revision loops the agent; after three it ends max_iterations_reached with the reply unchanged",
     loops_and_returns),
    ("default: the grader reads the first user message and the last 30, each cut at 4,000 characters", window),
    ("default: a subagent's tool output reaches the grader only as the report quoted it; no label does",
     no_subagent_output),
    ("default: the grader's calls reach the callbacks as the main agent's", grader_named_main),
    ("default: grep's default mode names the file; read_file's default page is lines 1-100", grep_points),
    ("override: each link on a scripted record, and first break names the link", links),
    ("override: a default-mode grep is pointed, not seen", pointed),
    ("override: two causes, two anchors; one line seen is not seen", two_causes),
    ("override: a change anchor falls back to the weaker rule, and says so", weak_rule),
    ("override: the scorecard joins the graph run's timeline", joined),
    ("override: the rubric arm records each verdict beside the oracle's", verdicts_kept),
    ("override: the regression set prints one wrong repeat, fails a down flip, refuses an edit", regression),
    ("control: a trajectory match against a right run", reference_match),
    ("control: the reach rule read as seen", seen_as_reached),
    ("control: a correctness rate in place of the flip rule", rate_gate),
    ("control: a set without the hashes of its files", no_hashes),
    ("control: the grader's verdict as the score", grader_as_score),
)


def trajectory_drill(names: Sequence[str] | None = None) -> list[tuple[str, dict[str, bool] | None, list[str]]]:
    out: list[tuple[str, dict[str, bool] | None, list[str]]] = []
    for name, case in CASES:
        if names is None or name in names:
            try:
                out.append((name, *case()))
            except Exception as exc:  # a case that cannot run is a failure, printed
                out.append((name, {f"ran ({type(exc).__name__}: {str(exc)[:80]})": False}, []))
    _RUNS.clear()
    return out


def drill_lines(names: Sequence[str] | None = None) -> list[str]:
    from inquest.authority_drill import verdict

    lines = ["trajectory drill: a scripted model that reports usage, no key, no model call; the graph and rubric "
             "arms through run_incident on durable stores in a temporary directory, on INC-016; the scorecard on "
             "scripted records; the regression set built in a temporary directory"]
    for name, checks, info in trajectory_drill(names):
        lines.append(f"{name}: {verdict(checks)}")
        lines.extend(f"  {'ok  ' if ok else 'MISS'} {check}" for check, ok in (checks or {}).items())
        lines.extend(f"  {line}" for line in info)
    return lines


__all__ = ["CASES", "ScoreRule", "drill_lines", "trajectory_drill"]
