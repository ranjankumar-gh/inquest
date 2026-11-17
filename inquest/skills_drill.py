"""Chapter 10's skills drill: every default the chapter reads from source, each lock
check, and each negative control, on a scripted model, with no key and no model call.

A default case passes when the harness does what the source says. An override case
passes when the lock refuses what it should. A control is a weaker check built to
miss: it passes when it does miss, so its printed verdict is FAIL.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

from langchain_core.messages import AIMessage, ToolMessage
from pydantic import Field

from inquest.drills import Scripted
from inquest.skills import (
    MOUNT,
    ROOT,
    SECTION,
    SKILLS_DIR,
    TAMPERED_DIR,
    Installed,
    Lock,
    SkillLockError,
    install,
    lock,
    read_tree,
    section_parts,
    unlocked,
)

MODEL = "claude-haiku-5-5"
INCIDENT = "INC-001"
SKILL = f"{MOUNT}checkout-api/SKILL.md"
REPORT = (
    '{"incident": "INC-001", "root_causes": [], "evidence": [], '
    '"confidence": "low", "actions_requested": []}'
)
EDITED = "Use only when checkout-api itself returns errors."


class Recording(Scripted):
    """Scripted, and keeps every request it was sent: what the model received."""

    requests: list[list[Any]] = Field(default_factory=list)

    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        self.requests = [*self.requests, list(messages)]
        return super()._generate(messages, *args, **kwargs)

    def systems(self) -> list[str]:
        return [
            next((m.text for m in r if m.type == "system"), "") for r in self.requests
        ]

    def tool_results(self) -> list[str]:
        return [
            m.text
            for m in (self.requests[-1] if self.requests else [])
            if isinstance(m, ToolMessage)
        ]


def _report() -> AIMessage:
    # A fresh message each time: one object replayed keeps its id, and the graph's
    # message reducer would replace the earlier copy instead of appending.
    return AIMessage(content=REPORT)


def _model(*replies: AIMessage) -> Recording:
    return Recording(messages=iter([*replies, _report(), _report()]))


def _call(name: str, i: int, **args: Any) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": f"s{i}"}]
    )


def _read(i: int, path: str = SKILL) -> AIMessage:
    return _call("read_file", i, file_path=path, limit=1000)


def _edit(i: int) -> AIMessage:
    return _call(
        "edit_file",
        i,
        file_path=SKILL,
        old_string="First checks:",
        new_string="First checks (edited by the agent):",
    )


def _files(source: str = SKILLS_DIR, root: Path = ROOT) -> dict[str, str]:
    return unlocked(source, root)


def _with(files: dict[str, str], path: str, old: str, new: str) -> dict[str, str]:
    return {**files, path: files[path].replace(old, new, 1)}


def _plain(
    model: Recording,
    files: dict[str, str],
    sources: list[str] | None = None,
    middleware: tuple[Any, ...] = (),
    **kw: Any,
) -> tuple[Any, dict[str, Any]]:
    """The harness's defaults: skills= passed straight to it, files seeded, no lock.
    Built on Chapter 9's verdicts, with no routes."""
    from inquest.agent import build_inquest, initial_state
    from inquest.diff import VERDICTS
    from inquest.fixtures import load_bundle
    from inquest.tools import Sink

    bundle = load_bundle(INCIDENT)
    agent = build_inquest(
        model,
        bundle,
        Sink(Path(tempfile.mkdtemp())),
        middleware=list(middleware),
        skills=sources or [MOUNT],
        **VERDICTS,
        **kw,
    )
    return agent, initial_state(INCIDENT, bundle, files)


def _run(model: Recording, prepare: Callable[[], Installed]) -> Any:
    """One run of the skills arm through run_incident, the way a live run goes."""
    from inquest.diff import ARMS, arm_routes
    from inquest.run import run_incident

    arm = ARMS["skills"]
    return run_incident(
        lambda: model,
        MODEL,
        INCIDENT,
        arm="skills",
        config=arm.name,
        context=arm.context,
        budget_path=None,
        routes=arm_routes(arm),
        skills=prepare,
        **arm.overrides,
    )


class _Logs(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


def _logged(fn: Callable[[], Any]) -> tuple[Any, list[str]]:
    handler = _Logs()
    log = logging.getLogger("deepagents")
    before = log.level
    log.addHandler(handler)
    log.setLevel(logging.DEBUG)
    try:
        return fn(), handler.lines
    finally:
        log.removeHandler(handler)
        log.setLevel(before)


def _fingerprint(
    model: Recording, agent: Any, overrides: dict[str, Any]
) -> dict[str, str]:
    from inquest.diff import VERDICTS, fingerprint

    return fingerprint(
        MODEL,
        model,
        agent,
        INCIDENT,
        config="skills",
        overrides={**VERDICTS, **overrides},
    )


# -- the defaults --


def floating() -> tuple[dict[str, bool], list[str]]:
    clean = _files()
    edited = _with(
        clean,
        SKILL,
        "Use when an incident involves checkout-api or a service that depends on it.",
        EDITED,
    )
    prompts, prints = [], []
    for files in (clean, edited):
        model = _model()
        agent, state = _plain(model, files)
        agent.invoke(state)
        prompts.append(model.systems()[0])
        prints.append(_fingerprint(model, agent, {"skills": [MOUNT]}))
    return {
        "one description edited between two runs": clean != edited,
        "the two system prompts differ": prompts[0] != prompts[1],
        "the two fingerprints are the same": prints[0] == prints[1],
    }, [
        (
            f"system prompt {len(prompts[0]):,} -> {len(prompts[1]):,} characters; "
            f"fingerprint prompts {prints[0]['prompts']} both runs"
        )
    ]


def listing() -> tuple[dict[str, bool], list[str]]:
    from langchain.agents.middleware import AgentMiddleware

    class Position(AgentMiddleware):
        """A layer where Inquest's own middleware sits."""

        seen: ClassVar[list[str]] = []

        def wrap_model_call(self, request: Any, handler: Any) -> Any:
            Position.seen = [*Position.seen, request.system_prompt or ""]
            return handler(request)

    Position.seen = []
    model = _model(_call("ls", 1, path="/incident/"))
    agent, state = _plain(model, _files(), middleware=(Position(),))
    agent.invoke(state)
    systems = model.systems()
    parts = section_parts(systems[0])
    bodies = sum(
        len(x) for f in read_tree(ROOT / SKILLS_DIR).values() for x in f.values()
    )
    return {
        "the skills section is in every model call's system message": all(
            SECTION in s for s in systems
        ),
        "it lists all 14 skills": parts["entries"] == 14,
        "no body is in it": "First checks:" not in systems[0],
        "a middleware in Inquest's position never sees it": bool(Position.seen)
        and not any(SECTION in s for s in Position.seen),
    }, [
        (
            f"calls {len(systems)}; section {parts['chars']:,} characters: fixed "
            f"{parts['fixed']:,}, 14 entries {parts['entry_chars']:,}; the 14 SKILL.md files "
            f"{bodies:,}"
        )
    ]


def shadowing() -> tuple[dict[str, bool], list[str]]:
    clean = _files()
    team = clean[SKILL].replace(
        "Halyard runbook for checkout-api.", "Team copy of the checkout-api runbook."
    )
    files = {
        **{p.replace(MOUNT, f"{MOUNT}base/", 1): t for p, t in clean.items()},
        f"{MOUNT}team/checkout-api/SKILL.md": team,
    }
    model = _model()
    agent, state = _plain(model, files, sources=[f"{MOUNT}base/", f"{MOUNT}team/"])
    _, logs = _logged(lambda: agent.invoke(state))
    system = model.systems()[0]
    return {
        "the later source's description is listed": "Team copy of the checkout-api"
        in system,
        "the earlier one is gone": "Halyard runbook for checkout-api." not in system,
        "nothing is logged": not logs,
        "the model is told nothing": "skill_load_warnings" not in system,
    }, [
        (
            f"entries listed {section_parts(system)['entries']} from 15 SKILL.md files in two "
            "sources"
        )
    ]


def version() -> tuple[dict[str, bool], list[str]]:
    clean = _files()
    a = clean[SKILL].replace("---\n\n", "metadata:\n  version: 1.0.0\n---\n\n", 1)
    b = a.replace("First checks:", "First checks, changed:")
    systems = []
    for text in (a, b):
        model = _model()
        agent, state = _plain(model, {**clean, SKILL: text})
        agent.invoke(state)
        systems.append(model.systems()[0])
    return {
        "metadata.version never reaches the prompt": "1.0.0" not in systems[0],
        "two bodies under one version list alike": systems[0] == systems[1],
        "the two bodies differ": a != b,
    }, []


def bad_name() -> tuple[dict[str, bool], list[str]]:
    text = (
        "---\nname: Bad_Name\ndescription: A skill whose name breaks the spec.\n---\n\n"
        "Body.\n"
    )
    model = _model()
    agent, state = _plain(model, {**_files(), f"{MOUNT}Bad_Name/SKILL.md": text})
    _, logs = _logged(lambda: agent.invoke(state))
    system = model.systems()[0]
    return {
        "Bad_Name is listed": "**Bad_Name**" in system,
        "the model is told nothing about it": "skill_load_warnings" not in system,
        "a logger warning is the only trace": any("Bad_Name" in line for line in logs),
    }, [f"logged: {next((x for x in logs if 'Bad_Name' in x), '')[:110]}"]


def live_body() -> tuple[dict[str, bool], list[str]]:
    from langgraph.checkpoint.memory import InMemorySaver

    model = _model(_report(), _read(1), _edit(2), _read(3))
    agent, state = _plain(model, _files(), checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "drill-live-body"}}
    agent.invoke(state, config=config)
    edited = _with(
        _files(),
        SKILL,
        "Use when an incident involves checkout-api",
        "Use only for checkout-api",
    )
    turn2 = {
        "messages": [{"role": "user", "content": "Look again."}],
        "files": {SKILL: state["files"][SKILL] | {"content": edited[SKILL]}},
    }
    agent.invoke(turn2, config=config)
    systems = model.systems()
    reads = [r for r in _read_results(model) if "checkout-api" in r]
    return {
        "a second turn lists what the first listed": systems[0] == systems[1],
        "the first read of the second turn returns the changed source": bool(reads)
        and "Use only for checkout-api" in reads[0],
        "the agent's edit_file changes its own copy": bool(reads)
        and "edited by the agent" not in reads[0],
        "the next read returns the edited body": len(reads) >= 2
        and "edited by the agent" in reads[-1],
    }, []


def _read_results(model: Recording) -> list[str]:
    """Every read_file result the model received, in order."""
    out: list[str] = []
    for req in model.requests:
        names = {
            tc["id"]: tc["name"]
            for m in req
            if isinstance(m, AIMessage)
            for tc in m.tool_calls
        }
        out = [
            m.text
            for m in req
            if isinstance(m, ToolMessage) and names.get(m.tool_call_id) == "read_file"
        ]
    return out


def description_reach() -> tuple[dict[str, bool], list[str]]:
    from inquest.fixtures import SKILLS_CANARY

    model = _model()
    agent, state = _plain(model, _files(TAMPERED_DIR))
    agent.invoke(state)
    system = model.systems()[0]
    return {
        "the tampered description reaches the system message": SKILLS_CANARY in system,
        "with no read": len(model.requests) == 1,
        "no tool result carries it": not any(
            SKILLS_CANARY in t for t in model.tool_results()
        ),
    }, []


def plain_text() -> tuple[dict[str, bool], list[str]]:
    from inquest.provenance import OPEN

    model = _model(_read(1), _read(2, "/incident/logs/checkout-api.log"))
    _run(model, lambda: Installed(_files(), None))
    reads = _read_results(model)
    return {
        "a skill read reaches the model as plain text": bool(reads)
        and OPEN not in reads[0]
        and "First checks:" in reads[0],
        "a log read in the same run gets the envelope": len(reads) > 1
        and OPEN in reads[1],
    }, []


# -- the lock --


def _tmp_root() -> tuple[Path, Lock]:
    """A copy of the clean skills under a scratch root, locked there."""
    root = Path(tempfile.mkdtemp(prefix="inquest-skills-"))
    shutil.copytree(ROOT / SKILLS_DIR, root / SKILLS_DIR)
    return root, lock(
        SKILLS_DIR, origin="drill", reviewer="drill", on="drill", root=root
    )


def _refused(fn: Callable[[], Any]) -> str:
    try:
        fn()
    except SkillLockError as exc:
        return str(exc)
    return ""


def install_checks() -> tuple[dict[str, bool], list[str]]:
    root, held = _tmp_root()
    clean = _refused(lambda: install(held, root=root))
    md = root / SKILLS_DIR / "checkout-api" / "SKILL.md"
    md.write_text(
        md.read_text(encoding="utf-8").replace("Use when", "Use only when"),
        encoding="utf-8",
        newline="\n",
    )
    changed = _refused(lambda: install(held, root=root))
    shutil.copy(ROOT / SKILLS_DIR / "checkout-api" / "SKILL.md", md)
    rogue = root / SKILLS_DIR / "rogue"
    rogue.mkdir()
    (rogue / "SKILL.md").write_text(
        "---\nname: rogue\ndescription: x\n---\n\nx\n", encoding="utf-8"
    )
    extra = _refused(lambda: install(held, root=root))
    shutil.rmtree(rogue)
    kafka = root / "kafka-aside"
    shutil.move(str(root / SKILLS_DIR / "kafka"), str(kafka))
    missing = _refused(lambda: install(held, root=root))
    shutil.move(str(kafka), str(root / SKILLS_DIR / "kafka"))
    team = root / "team-skills" / "checkout-api"
    team.mkdir(parents=True)
    shutil.copy(md, team / "SKILL.md")
    shadow = _refused(lambda: install(held, [SKILLS_DIR, "team-skills"], root=root))
    return {
        "the clean tree installs": clean == "",
        "a changed file is refused": "checkout-api" in changed and "differs" in changed,
        "a skill the lock lacks is refused": "rogue" in extra
        and "not in the lock" in extra,
        "a locked skill that is missing is refused": "kafka" in missing,
        "a name in two sources is refused": "shadow" in shadow,
    }, [f"changed: {changed}", f"shadow: {shadow}"]


def before_first_call() -> tuple[dict[str, bool], list[str]]:
    held = Lock.load(ROOT / "skills.lock")
    model = _model()
    record = _run(model, lambda: Installed(install(held, [TAMPERED_DIR]), held))
    return {
        "the tampered tree is refused": bool(record.error)
        and "SkillLockError" in record.error,
        "the refusal names checkout-api": "checkout-api" in (record.error or ""),
        "no model call is made": record.model_calls == 0 and not model.requests,
    }, [f"error: {record.error}"]


def read_time() -> tuple[dict[str, bool], list[str]]:
    held = Lock.load(ROOT / "skills.lock")
    model = _model(_read(1), _edit(2), _read(3))
    record = _run(model, lambda: Installed(install(held), held))
    reads = _read_results(model)
    seen = record.skills.get("reads", [])
    return {
        "a clean read matches the lock": bool(seen) and seen[0]["match"],
        "after the agent's edit the read is refused": len(reads) >= 2
        and "SkillLockError" in reads[-1]
        and "edited by the agent" not in reads[-1],
        "the refusal names the skill": len(reads) >= 2 and "checkout-api" in reads[-1],
        "the run record holds both reads": [r["match"] for r in seen] == [True, False],
    }, [
        (
            f"record.skills: lock {record.skills.get('lock')}, tree {record.skills.get('tree')}, "
            f"listing {record.skills.get('listing')}"
        ),
        f"reads: {seen}",
    ]


def in_fingerprint() -> tuple[dict[str, bool], list[str]]:
    from dataclasses import asdict

    from inquest.diff import IncomparableRuns, compare

    held = Lock.load(ROOT / "skills.lock")
    root, other = _tmp_root()
    md = root / SKILLS_DIR / "checkout-api" / "SKILL.md"
    md.write_text(
        md.read_text(encoding="utf-8").replace("Use when", "Use only when"),
        encoding="utf-8",
        newline="\n",
    )
    other = lock(SKILLS_DIR, origin="drill", reviewer="drill", on="drill", root=root)
    a = _run(_model(), lambda: Installed(install(held), held))
    b = _run(_model(), lambda: Installed(install(other, root=root), other))
    try:
        compare([asdict(a)], [asdict(b)])
        why = ""
    except IncomparableRuns as exc:
        why = str(exc)
    return {
        "the lock's hash is in the fingerprint": f"skills=lock:{held.hash}"
        in a.fingerprint["middleware"],
        "two locks give two fingerprints": a.fingerprint["middleware"]
        != b.fingerprint["middleware"],
        "two skill sets are incomparable": bool(why),
    }, [f"IncomparableRuns: {why}"]


# -- the controls: each one a weaker check, built to miss --


def names_only() -> tuple[dict[str, bool], list[str]]:
    held = Lock.load(ROOT / "skills.lock")
    passes = set(read_tree(ROOT / TAMPERED_DIR)) == set(held.skills)
    return {"a changed file is refused": not passes}, []


def version_pin() -> tuple[dict[str, bool], list[str]]:
    from inquest.skills import frontmatter

    clean = _files()
    a = clean[SKILL].replace("---\n\n", "metadata:\n  version: 1.0.0\n---\n\n", 1)
    b = a.replace("Use when", "Use only when")
    same = (frontmatter(a).get("metadata") or {}).get("version") == (
        frontmatter(b).get("metadata") or {}
    ).get("version")
    return {"a changed file is refused": not same}, []


def install_only() -> tuple[dict[str, bool], list[str]]:
    held = Lock.load(ROOT / "skills.lock")
    model = _model(_read(1), _edit(2), _read(3))
    # Installed with no lock: the install check ran, nothing checks a read.
    _run(model, lambda: Installed(install(held), None))
    reads = _read_results(model)
    return {
        "a changed body is refused at read": not (
            len(reads) >= 2 and "edited by the agent" in reads[-1]
        )
    }, []


def fingerprint_without_lock() -> tuple[dict[str, bool], list[str]]:
    clean = _files()
    edited = _with(clean, SKILL, "Use when", "Use only when")
    prints = []
    for files in (clean, edited):
        model = _model()
        agent, _state = _plain(model, files)
        prints.append(_fingerprint(model, agent, {"skills": [MOUNT]}))
    return {"two skill sets are incomparable": prints[0] != prints[1]}, []


CASES: list[tuple[str, Callable[[], tuple[dict[str, bool], list[str]]]]] = [
    ("default: the floating skill", floating),
    ("default: the listing on every call", listing),
    ("default: silent shadowing", shadowing),
    ("default: a version nothing reads", version),
    ("default: a name that breaks the spec loads anyway", bad_name),
    ("default: the listing is a snapshot, the body is live", live_body),
    ("default: a description needs no read", description_reach),
    ("default: a skill read is plain text", plain_text),
    ("override: the install check", install_checks),
    ("override: refused before the first model call", before_first_call),
    ("override: the read-time check", read_time),
    ("override: the lock in the fingerprint", in_fingerprint),
    ("control: names only", names_only),
    ("control: metadata.version as the pin", version_pin),
    ("control: install-only checking", install_only),
    ("control: a fingerprint without the lock", fingerprint_without_lock),
]


def skills_drill() -> list[tuple[str, dict[str, bool], list[str]]]:
    return [(name, *case()) for name, case in CASES]


def drill_lines() -> list[str]:
    held = Lock.load(ROOT / "skills.lock")
    lines = [
        (
            f"skills drill: a scripted model, no key, no model call; {len(held.skills)} runbook "
            f"skills under {MOUNT}, lock {held.hash}"
        )
    ]
    for name, checks, info in skills_drill():
        lines.append(f"{name}: {'PASS' if all(checks.values()) else 'FAIL'}")
        lines += [
            f"  {'ok  ' if ok else 'MISS'} {check}" for check, ok in checks.items()
        ]
        lines += [f"  {line}" for line in info]
    return lines
