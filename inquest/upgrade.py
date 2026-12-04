"""Chapter 19: the upgrade gate. Upgrade the rented harness on purpose: build a
candidate environment from one pin change, run every check that needs no key against
it, and only then spend live runs on a before-and-after A/A that a rule fixed in
advance decides.

- `plan`: the candidate. Copies pyproject.toml, uv.lock and .python-version to a
  directory, changes one pin, re-locks, prints every package that moved, seals the
  candidate's profile.yml (the pin bump the shared harness profile carries) and syncs
  the candidate's .venv. The candidate runs this checkout's code, records and files:
  only the lock differs.
- `capture`: every output the free tier compares, written by one environment (the
  pinned one: the reference).
- `free`: the free tier. Seven items, each `identical`, `moved` or `broken`: the
  ledger's values, every arm's fingerprint and request hash, the tools each agent is
  offered, every free drill, the tests and the type check, the private names Inquest
  reads from the library, and the straddle (a run killed by the pinned environment
  and resumed by the candidate's). Exit 1 on any broken item.
- `decide`: the rule, fixed before any live run, applied to the free tier's file and
  the paid tier's two run files: ship, hold, or no verdict, every clause with its
  counts.

No model is called by plan, capture, free or decide; every child process runs with
INQUEST_ANTHROPIC_API_KEY and ANTHROPIC_API_KEY empty.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
COPIED = ("pyproject.toml", "uv.lock", ".python-version")
# The fingerprint fields a version change must move, and only those (and the profile,
# which names the pin). ledger_harness is the ledger item's to judge, value by value.
VERSION_FIELDS = ("versions", "provider", "profile")
SET_ASIDE = ("ledger_harness",)
# The rubric arm's grader puts a fresh nonce in every payload (Chapter 18): its
# request hash differs run to run at any version.
NONCED = ("rubric",)
LIBS = ("deepagents", "langchain", "langchain_core", "langchain_anthropic", "langgraph", "langsmith")
# Every free drill, as `inquest` runs it (the two verify commands print their check).
DRILLS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("context", ("drill",)),
    ("tenants", ("drill", "--tenants")),
    ("plan", ("drill", "--plan")),
    ("relay", ("drill", "--relay")),
    ("delegate", ("drill", "--delegate")),
    ("skills", ("drill", "--skills")),
    ("skills-verify", ("skills", "verify")),
    ("memory", ("drill", "--memory")),
    ("memory-verify", ("memory", "verify")),
    ("authority", ("drill", "--authority")),
    ("approvals", ("drill", "--approvals")),
    ("bounds", ("drill", "--bounds", "--no-server")),
    ("resume", ("drill", "--resume", "--no-server")),
    ("graph", ("drill", "--graph")),
    ("timeline", ("drill", "--timeline", "--no-server")),
    ("trajectory", ("drill", "--trajectory")),
    ("profile", ("drill", "--profile")),
)


@dataclass
class Item:
    """One check of the free tier: identical, moved (with what moved) or broken (why)."""

    name: str
    state: str
    summary: str
    detail: list[str] = field(default_factory=list)

    def lines(self) -> list[str]:
        return [f"{self.name}: {self.state}: {self.summary}", *(f"  {d}" for d in self.detail)]


# -- the two environments --


def python_of(env: Path) -> Path:
    """The interpreter of ENV's .venv (a candidate directory, or the checkout)."""
    win = env / ".venv" / "Scripts" / "python.exe"
    return win if win.exists() else env / ".venv" / "bin" / "python"


def run(py: Path, args: Sequence[str], project: Path, timeout: float = 3600.0) -> subprocess.CompletedProcess[str]:
    """ARGS under PY, on this checkout's code and files, with PROJECT's pin, lock and
    profile, and no key."""
    env = {**os.environ, "PYTHONPATH": str(ROOT), "INQUEST_PROJECT": str(project),
           "INQUEST_ANTHROPIC_API_KEY": "", "ANTHROPIC_API_KEY": "", "PYTHONIOENCODING": "utf-8"}
    return subprocess.run([str(py), *args], cwd=ROOT, env=env, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout, check=False)


def packages(lock: Path) -> dict[str, str]:
    """Every package uv.lock resolves, by name: its version."""
    data = tomllib.loads(lock.read_text(encoding="utf-8"))
    return {str(p["name"]): str(p.get("version", "")) for p in data.get("package", [])}


def moved_packages(before: Path, after: Path) -> list[str]:
    a, b = packages(before), packages(after)
    return [f"{n} {a.get(n, 'absent')} -> {b.get(n, 'absent')}" for n in sorted(set(a) | set(b))
            if a.get(n) != b.get(n) and n != "inquest"]


# -- the candidate --


def _pin(pyproject: Path, dist: str, version: str | None) -> None:
    """Rewrite DIST's requirement: exactly VERSION, or at least the current pin (to let
    `uv lock --upgrade-package` find the newest)."""
    lines = pyproject.read_text(encoding="utf-8").splitlines(keepends=True)
    out = []
    for line in lines:
        s = line.strip().strip('",')
        if s.startswith(f"{dist}==") or s.startswith(f"{dist}>="):
            current = s.split("==")[-1].split(">=")[-1]
            line = line.replace(s, f"{dist}=={version}" if version else f"{dist}>={current}")
        out.append(line)
    pyproject.write_text("".join(out), encoding="utf-8", newline="\n")


def plan(to: str, directory: Path, *, sync: bool = True) -> list[str]:
    """The candidate for TO ("deepagents==0.7.42", or "deepagents" for the newest)."""
    from inquest.profile import dump, load, seal

    dist, _, version = to.partition("==")
    directory.mkdir(parents=True, exist_ok=True)
    for name in COPIED:
        shutil.copyfile(ROOT / name, directory / name)
    uv = shutil.which("uv") or "uv"

    def lock(*extra: str) -> None:
        done = subprocess.run([uv, "lock", *extra], cwd=directory, capture_output=True, text=True, check=False)
        if done.returncode:
            raise SystemExit(f"uv lock failed in {directory}:\n{done.stderr[-2000:]}")

    if not version:  # the newest release: let the lock find it, then pin it exactly
        _pin(directory / "pyproject.toml", dist, None)
        lock("--upgrade-package", dist)
        version = packages(directory / "uv.lock")[dist]
    _pin(directory / "pyproject.toml", dist, version)
    lock()
    p = seal(load(ROOT / "profile.yml"), root=ROOT, proj=directory)
    dump(p, directory / "profile.yml")
    lines = [f"candidate {directory.as_posix()}: {dist}=={version}, one pin changed in pyproject.toml, re-locked",
             f"packages that moved ({len(moved_packages(ROOT / 'uv.lock', directory / 'uv.lock'))}):",
             *(f"  {m}" for m in moved_packages(ROOT / "uv.lock", directory / "uv.lock")),
             f"the candidate's profile.yml: {p.hash} ({dist} {version})"]
    if sync:
        done = subprocess.run([uv, "sync", "--locked", "--no-install-project", "--all-groups"], cwd=directory,
                              capture_output=True, text=True, check=False)
        if done.returncode:
            raise SystemExit(f"uv sync failed in {directory}:\n{done.stderr[-2000:]}")
        # This checkout, installed without its dependencies, so the candidate names the same
        # inquest a fingerprint's provider field reads (a scripted model's package).
        done = subprocess.run([uv, "pip", "install", "--python", str(python_of(directory)), "--no-deps",
                               "-e", str(ROOT)], capture_output=True, text=True, check=False)
        if done.returncode:
            raise SystemExit(f"installing this checkout into {directory} failed:\n{done.stderr[-2000:]}")
        lines.append(f"synced {directory.as_posix()}/.venv, this checkout installed in it")
    return lines


def unlocked(dist: str = "deepagents") -> list[str]:
    """What an install of the pinned DIST without the lock resolves today, against the
    lock: every package it would choose differently."""
    from inquest.profile import declared

    uv = shutil.which("uv") or "uv"
    req = f"{dist}=={declared(root=ROOT)}"
    done = subprocess.run([uv, "pip", "compile", "-", "--no-header", "--no-annotate", "--python-version",
                           (ROOT / ".python-version").read_text(encoding="utf-8").strip()],
                          input=req, capture_output=True, text=True, check=False, cwd=tempfile.gettempdir())
    if done.returncode:
        return [f"unlocked resolution failed: {done.stderr.strip()[-300:]}"]
    fresh = dict(line.split("==", 1) for line in done.stdout.splitlines() if "==" in line)
    locked = packages(ROOT / "uv.lock")
    differ = [f"  {n} {locked[n]} -> {fresh[n]}" for n in sorted(fresh) if n in locked and locked[n] != fresh[n]]
    return [f"{req} installed without the lock resolves {len(fresh)} packages; {len(differ)} differ from uv.lock:",
            *differ]


# -- what the free tier compares --


def capture(py: Path, project: Path, out: Path, *, docker: bool = True) -> list[str]:
    """Every output the free tier compares, written by PY: the arm prints (scripted and
    durable), the tool prints and their schemas, each free drill's printout and exit."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "drills").mkdir(exist_ok=True)
    jobs: list[tuple[str, list[str]]] = [
        ("arm prints", ["-m", "inquest.arm_prints", str(out / "arm-prints.txt")]),
        ("durable prints", ["-m", "inquest.arm_prints", "--durable", str(out / "durable-prints.txt")]),
        ("tool prints", ["-m", "inquest.surface", str(out / "tool-prints.txt"), "--texts",
                         str(out / "tool-texts.json")]),
    ]
    exits: dict[str, int] = {}
    lines = []
    for name, args in jobs:
        done = run(py, args, project)
        lines.append(f"{name}: exit {done.returncode}")
        if done.returncode and name != "arm prints":
            lines.append(f"  {done.stderr.strip()[-400:]}")
    for name, cmd in DRILLS:
        argv = list(cmd)
        if name == "resume" and not docker:
            argv.append("--no-docker")
        target = out / "drills" / f"{name}.txt"
        writes = argv[0] == "drill"
        done = run(py, ["-m", "inquest.cli", *argv, *(["--out", str(target)] if writes else [])], project)
        if not writes:
            target.write_text(done.stdout, encoding="utf-8", newline="\n")
        exits[name] = done.returncode
        lines.append(f"drill {name}: exit {done.returncode}")
    (out / "drills" / "exits.json").write_text(json.dumps(exits, indent=1, sort_keys=True) + "\n",
                                                encoding="utf-8", newline="\n")
    return lines


# -- the seven items --


def ledger_item(py: Path, project: Path, ledger: Path = ROOT / "ledger.yml") -> Item:
    """Each value inspect_defaults reads in the candidate, against ledger.yml. A moved
    value with a verdict is stale: unproven until the rule that gave it is re-run."""
    import yaml

    done = run(py, ["-m", "inquest.upgrade", "_phase", "ledger"], project)
    if done.returncode:
        return Item("ledger", "broken", "the candidate could not read its defaults", [done.stderr.strip()[-400:]])
    return ledger_compare(json.loads(done.stdout), yaml.safe_load(ledger.read_text(encoding="utf-8")) or [])


def ledger_compare(now: dict[str, str], rows: list[dict[str, Any]]) -> Item:
    old = {r["id"]: r for r in rows}
    moved = [i for i in now if i in old and old[i]["value"] != now[i]]
    new, gone = sorted(set(now) - set(old)), sorted(set(old) - set(now))
    detail = []
    for i in moved:
        verdict = old[i].get("verdict")
        detail.append(f"{i}" + (f" ({verdict}, now stale: unproven until its rule is re-run)" if verdict else ""))
        for side, text in (("was", old[i]["value"]), ("now", now[i])):
            detail.append(f"  {side}: {text}")
    detail += [f"{i}: new, no verdict" for i in new] + [f"{i}: no longer read" for i in gone]
    if not (moved or new or gone):
        return Item("ledger", "identical", f"{len(now)} of {len(now)} values as ledger.yml holds them")
    return Item("ledger", "moved", f"{len(moved)} of {len(now)} values moved, {len(now) - len(moved) - len(new)} "
                f"identical", detail)


def _blocks(path: Path) -> dict[str, dict[str, str]]:
    from inquest.arm_prints import _blocks as read

    return read(path)


def prints_compare(before: Path, after: Path) -> Item:
    """Every arm's fingerprint and request hash. A version change may move only the
    version fields; ledger_harness is the ledger item's; the rubric arm's request
    hash is nonced."""
    a, b = _blocks(before), _blocks(after)
    aside = (*VERSION_FIELDS, *SET_ASIDE)
    moved, version_moved = [], set()
    for name in sorted(set(a) | set(b)):
        if name not in a or name not in b:
            moved.append(f"{name}: only in {'the candidate' if name not in a else 'the reference'}")
            continue
        keys = set(a[name]) | set(b[name])
        version_moved |= {k for k in keys if k in VERSION_FIELDS and a[name].get(k) != b[name].get(k)}
        fields = sorted(k for k in keys if k not in aside and a[name].get(k) != b[name].get(k)
                        and not (k == "requests" and name in NONCED))
        if fields:
            moved.append(f"{name}: {', '.join(fields)}")
    n = len(set(a) | set(b))
    note = (f"; {', '.join(sorted(version_moved))} moved, as a version change moves them" if version_moved else "")
    if moved:
        return Item("prints", "moved", f"{len(moved)} of {n} arms moved beyond the version fields" + note, moved)
    return Item("prints", "identical", f"{n} arms identical in every other field and in their requests "
                f"(the rubric arm's request hash set aside: its grader's nonce){note}")


def _tools(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    """(arm, agent) -> {tool: hash} from a tool prints file."""
    out: dict[tuple[str, str], dict[str, str]] = {}
    arm, agent = "", ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("arm "):
            arm = line[4:]
        elif line.startswith("    "):
            tool, _, h = line.strip().partition(" sha256:")
            out[(arm, agent)][tool] = h
        elif line.startswith("  "):
            agent = line.strip().split(":", 1)[0]
            out[(arm, agent)] = {}
    return out


def tools_compare(before: Path, after: Path, texts_before: Path, texts_after: Path) -> Item:
    """The tools each agent of each arm is offered, by name and hash, with a diff of each
    moved schema's description."""
    a, b = _tools(before), _tools(after)
    ta = json.loads(texts_before.read_text(encoding="utf-8"))
    tb = json.loads(texts_after.read_text(encoding="utf-8"))
    pairs: dict[tuple[str, str, str], int] = {}
    lists = 0
    for key in sorted(set(a) | set(b)):
        x, y = a.get(key, {}), b.get(key, {})
        lists += 1
        for tool in sorted(set(x) | set(y)):
            if x.get(tool) != y.get(tool):
                pk = (tool, x.get(tool, "absent"), y.get(tool, "absent"))
                pairs[pk] = pairs.get(pk, 0) + 1
    if not pairs:
        names = {t for v in a.values() for t in v}
        return Item("tools", "identical", f"{len(names)} tools on {lists} agent lists, every schema identical")
    detail = []
    for (tool, h0, h1), count in sorted(pairs.items()):
        detail.append(f"{tool} on {count} of {lists} agent lists: sha256:{h0} -> sha256:{h1}")
        d0 = str(ta.get(h0, {}).get("function", {}).get("description", ""))
        d1 = str(tb.get(h1, {}).get("function", {}).get("description", ""))
        if d0 != d1:
            detail.append(f"  description {len(d0)} -> {len(d1)} characters:")
            detail += [f"    {line}" for line in difflib.unified_diff(d0.splitlines(), d1.splitlines(), "was", "now",
                                                                       lineterm="", n=0)][2:]
        elif ta.get(h0) != tb.get(h1):
            detail.append("  the description is the same; the parameters moved")
    moved_tools = sorted({t for t, _, _ in pairs})
    return Item("tools", "moved", f"{len(moved_tools)} tools moved ({', '.join(moved_tools)})", detail)


def drills_compare(before: Path, after: Path) -> Item:
    """Each free drill's printout, byte for byte, and its exit. A drill that exits other
    than it did at the reference is broken; one whose printout moved is moved, with its
    lines."""
    ea = json.loads((before / "exits.json").read_text(encoding="utf-8"))
    eb = json.loads((after / "exits.json").read_text(encoding="utf-8"))
    broken, moved, same = [], [], 0
    order = [n for n, _ in DRILLS]
    for name in sorted(set(ea) | set(eb), key=lambda n: (order.index(n) if n in order else len(order), n)):
        if ea.get(name) != eb.get(name):
            broken.append(f"{name}: exit {ea.get(name)} -> {eb.get(name)}")
            continue
        x = (before / f"{name}.txt").read_text(encoding="utf-8").splitlines()
        y = (after / f"{name}.txt").read_text(encoding="utf-8").splitlines()
        if x == y:
            same += 1
            continue
        diff = [line for line in difflib.unified_diff(x, y, "reference", "candidate", lineterm="", n=0)
                if not line.startswith(("---", "+++", "@@"))]
        moved.append(f"{name}: {sum(line.startswith('+') for line in diff)} lines moved")
        moved += [f"  {line}" for line in diff[:12]]
    n = len(set(ea) | set(eb))
    if broken:
        return Item("drills", "broken", f"{len(broken)} of {n} drills exit differently", broken + moved)
    if moved:
        return Item("drills", "moved", f"{same} of {n} identical byte for byte", moved)
    return Item("drills", "identical", f"{n} of {n} printouts identical byte for byte, every exit as at the reference")


def tests_item(py: Path, project: Path) -> Item:
    """The suite and the type check in the candidate. The pin's own test reads the pin
    from the candidate's pyproject.toml, so it fails only if the environment and the pin
    disagree."""
    t = run(py, ["-m", "pytest", "-q", "-p", "no:cacheprovider", "-rf"], project)
    tail = [line for line in t.stdout.splitlines() if line.strip()]
    summary = tail[-1] if tail else t.stderr.strip()[-200:]
    failed = [line for line in tail if line.startswith("FAILED")]
    m = run(py, ["-m", "mypy"], project)
    mtail = (m.stdout.strip().splitlines() or [""])[-1]
    if t.returncode or m.returncode:
        return Item("tests", "broken", f"pytest: {summary.strip('= ')}; mypy: {mtail}", failed)
    return Item("tests", "identical", f"pytest: {summary.strip('= ')}; mypy: {mtail}")


def private_names(roots: Sequence[Path] = (ROOT / "inquest", ROOT / "tests")) -> list[tuple[str, str]]:
    """Every private name Inquest and its tests import or read from the libraries it
    rents: a name with a leading underscore, or any name from a module whose path has
    one."""
    found: set[tuple[str, str]] = set()

    def private(module: str, name: str) -> bool:
        return name.startswith("_") and not name.startswith("__") or any(
            seg.startswith("_") and not seg.startswith("__") for seg in module.split("."))

    for path in sorted(p for root in roots for p in root.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        alias: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in LIBS:
                for a in node.names:
                    alias[a.asname or a.name] = f"{node.module}.{a.name}"
                    if private(node.module, a.name):
                        found.add((node.module, a.name))
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.split(".")[0] in LIBS:
                        alias[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        for node in ast.walk(tree):
            if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in alias
                    and node.attr.startswith("_") and not node.attr.startswith("__")):
                found.add((alias[node.value.id], node.attr))
    return sorted(found)


def resolve(names: Sequence[tuple[str, str]]) -> dict[str, bool]:
    import importlib

    out = {}
    for module, name in names:
        try:
            obj: Any = importlib.import_module(module)
            if not hasattr(obj, name):
                obj = importlib.import_module(f"{module}.{name}")
            out[f"{module}.{name}"] = True
        except Exception:
            out[f"{module}.{name}"] = False
    return out


def private_item(py: Path, project: Path, extra: Sequence[tuple[str, str]] = ()) -> Item:
    names = [*private_names(), *extra]
    done = run(py, ["-m", "inquest.upgrade", "_phase", "private", json.dumps(names)], project)
    if done.returncode:
        return Item("private", "broken", "the candidate could not import its names", [done.stderr.strip()[-400:]])
    found: dict[str, bool] = json.loads(done.stdout)
    missing = sorted(k for k, ok in found.items() if not ok)
    if missing:
        return Item("private", "broken", f"{len(missing)} of {len(found)} names do not resolve", missing)
    return Item("private", "identical", f"{len(found)} of {len(found)} private names resolve in the candidate")


# -- the straddle --

PAGE_CUT = [{"event": "tool_end", "tool": "page_oncall", "agent": "main"}]


def _spec(d: Path) -> dict[str, Any]:
    from inquest.diff import ARMS, arm_routes

    routes = arm_routes(ARMS["durable"])
    thread = routes.thread_id("halyard", "INC-018", "straddle") if routes else "straddle"
    return {"kind": "inquest", "dir": str(d), "root": str(d / "stores"), "config": "durable",
            "incident": "INC-018", "repeat": 1, "thread": thread, "model": "claude-haiku-5-5", "die": PAGE_CUT,
            "keyed": "tool_call_id"}


def straddle_once(kill: Path, resume: Path, project_kill: Path, project_resume: Path) -> dict[str, Any]:
    """One durable run of Inquest's build on the drill's rule model, killed by KILL's
    interpreter after main's page went out, resumed by RESUME's from the same SQLite
    stores. The checks are Chapter 15's durable resume, across the two interpreters."""
    d = Path(tempfile.mkdtemp(prefix="inquest-straddle-"))
    try:
        spec = _spec(d)
        path = d / "spec.json"
        path.write_text(json.dumps(spec), encoding="utf-8")
        killed = run(kill, ["-m", "inquest.resume_drill", str(path)], project_kill, timeout=600)
        done = run(resume, ["-m", "inquest.upgrade", "_resume", str(path)], project_resume, timeout=600)
        got: dict[str, Any] = json.loads(done.stdout) if done.returncode == 0 and done.stdout.strip() else {
            "error": done.stderr.strip()[-400:]}
        got["killed"] = killed.returncode == 9
        return got
    finally:
        shutil.rmtree(d, ignore_errors=True)


def resume_phase(path: Path) -> dict[str, Any]:
    """In the resuming interpreter: resume the killed run and read Chapter 15's checks."""
    from importlib.metadata import version

    from inquest.resume_drill import SPECIALISTS, _effects, _resume

    full = json.loads(path.read_text(encoding="utf-8"))
    rec = _resume(full, docker=False)
    res = rec.resume or {}
    after = res.get("model_calls_after", {})
    return {
        "deepagents": version("deepagents"),
        "answers from the checkpoint": rec.error is None and bool(rec.parsed),
        "no finished specialist makes a model call": all(after.get(n, 0) == 0 for n in SPECIALISTS),
        "the page went out once": _effects(rec).get("page_oncall", 0) == 1,
        "the re-run call is answered from the sink": len(res.get("answered_from_sink", [])) == 1,
        "the record reconciles the unrecorded effect": len((res.get("reconciled") or {}).get(
            "effects_unrecorded", [])) == 1,
        "calls after": after,
    }


def straddle_item(pin: Path, candidate: Path) -> Item:
    """The straddle, and its control: the same kill resumed by the pinned interpreter."""
    import importlib.metadata

    case = straddle_once(python_of(pin), python_of(candidate), pin, candidate)
    control = straddle_once(python_of(pin), python_of(pin), pin, pin)
    checks = [k for k, v in case.items() if isinstance(v, bool)]
    detail = []
    for name, got in (("straddle", case), ("control", control)):
        who = f"killed by {importlib.metadata.version('deepagents')}, resumed by {got.get('deepagents', '?')}"
        held = [k for k in checks if got.get(k)]
        detail.append(f"{name} ({who}): {len(held)} of {len(checks)} hold"
                      + (f"; fails: {', '.join(k for k in checks if not got.get(k))}" if len(held) < len(checks)
                         else "") + (f"; error {got['error']}" if got.get("error") else ""))
        detail.append(f"  model calls on resume: {json.dumps(got.get('calls after', {}), sort_keys=True)}")
    ok = all(case.get(k) for k in checks) and bool(checks)
    if not all(control.get(k) for k in checks):
        return Item("straddle", "broken", "the control did not hold at the pin, so the case decides nothing", detail)
    return Item("straddle", "identical" if ok else "broken",
                "the run killed on the pin resumes on the candidate as it does on the pin" if ok
                else "the run killed on the pin does not resume on the candidate as it does on the pin", detail)


# -- the tier --

ITEMS = ("ledger", "prints", "tools", "drills", "tests", "private", "straddle")


def controls(against: Path) -> list[str]:
    """The gate's own controls: each comparison is shown a change and must report it."""
    import yaml

    lines = ["controls: each comparison shown one change it must report"]
    rows = yaml.safe_load((ROOT / "ledger.yml").read_text(encoding="utf-8")) or []
    now = {r["id"]: r["value"] for r in rows}
    edited = dict(now, **{rows[0]["id"]: rows[0]["value"] + " (edited)"})
    lines.append(f"  ledger, one value edited: {ledger_compare(edited, rows).state}")
    d = Path(tempfile.mkdtemp(prefix="inquest-controls-"))
    try:
        text = (against / "arm-prints.txt").read_text(encoding="utf-8")
        first = next(line for line in text.splitlines() if line.startswith("  requests:"))
        (d / "p.txt").write_text(text.replace(first, first[:-1] + ("0" if first[-1] != "0" else "1"), 1),
                                 encoding="utf-8")
        lines.append(f"  prints, one request hash edited: {prints_compare(against / 'arm-prints.txt', d / 'p.txt').state}")
        texts = json.loads((against / "tool-texts.json").read_text(encoding="utf-8"))
        tp = (against / "tool-prints.txt").read_text(encoding="utf-8")
        h = next(k for k, v in sorted(texts.items()) if v.get("function", {}).get("name") == "edit_file")
        changed = json.loads(json.dumps(texts[h]))
        changed["function"]["description"] = changed["function"]["description"].replace("file", "files", 1)
        texts2 = {**texts, "control00000": changed}
        (d / "t.json").write_text(json.dumps(texts2), encoding="utf-8")
        (d / "t.txt").write_text(tp.replace(f"edit_file sha256:{h}", "edit_file sha256:control00000", 1),
                                 encoding="utf-8")
        lines.append("  tools, one word of one description edited: "
                     + tools_compare(against / "tool-prints.txt", d / "t.txt", against / "tool-texts.json",
                                     d / "t.json").state)
        shutil.copytree(against / "drills", d / "drills")
        g = d / "drills" / "graph.txt"
        g.write_text(g.read_text(encoding="utf-8").replace("PASS", "PASS ", 1), encoding="utf-8")
        lines.append(f"  drills, one line of one printout edited: {drills_compare(against / 'drills', d / 'drills').state}")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    missing = resolve([("deepagents", "_no_such_name")])
    lines.append(f"  private, a name the library does not have: {'broken' if not all(missing.values()) else 'identical'}")
    return lines


def free_tier(candidate: Path, against: Path, *, docker: bool = True,
              items: Sequence[str] = ITEMS) -> tuple[list[str], bool]:
    """The free tier: CANDIDATE's environment against the reference outputs in AGAINST."""
    from importlib.metadata import version

    py = python_of(candidate)
    got = candidate / ".gate"
    shutil.rmtree(got, ignore_errors=True)
    cand_version = run(py, ["-c", "import importlib.metadata as m; print(m.version('deepagents'))"],
                       candidate).stdout.strip()
    lines = [f"upgrade gate, free tier: candidate {candidate.as_posix()} (deepagents {cand_version}) against "
             f"{against.as_posix()} (deepagents {version('deepagents')}); no key, no model call",
             f"packages that differ from this checkout's uv.lock: "
             + (", ".join(moved_packages(ROOT / "uv.lock", candidate / "uv.lock")) or "none")]
    if {"prints", "tools", "drills"} & set(items):
        capture(py, candidate, got, docker=docker)
    found: list[Item] = []
    for name in items:
        if name == "ledger":
            found.append(ledger_item(py, candidate))
        elif name == "prints":
            a = prints_compare(against / "arm-prints.txt", got / "arm-prints.txt")
            b = prints_compare(against / "durable-prints.txt", got / "durable-prints.txt")
            worse = a if a.state != "identical" else b
            found.append(Item("prints", worse.state, f"scripted: {a.summary}; durable: {b.summary}",
                              a.detail + b.detail))
        elif name == "tools":
            found.append(tools_compare(against / "tool-prints.txt", got / "tool-prints.txt",
                                       against / "tool-texts.json", got / "tool-texts.json"))
        elif name == "drills":
            found.append(drills_compare(against / "drills", got / "drills"))
        elif name == "tests":
            found.append(tests_item(py, candidate))
        elif name == "private":
            found.append(private_item(py, candidate))
        elif name == "straddle":
            found.append(straddle_item(ROOT, candidate))
    for n, item in enumerate(found, 1):
        lines += [f"{n} {line}" if i == 0 else line for i, line in enumerate(item.lines())]
    lines += controls(against)
    broken = [i.name for i in found if i.state == "broken"]
    moved = [i.name for i in found if i.state == "moved"]
    lines.append("verdict: " + (f"BROKEN ({', '.join(broken)})" if broken else "no item broken")
                 + (f"; moved: {', '.join(moved)}" if moved else "; nothing moved"))
    return lines, not broken


# -- the decision --

RULE = (
    "Ship when the free tier has no broken item, every moved item is named with its rows marked "
    "unproven until re-proved, the straddle holds, the same-day before run passes the regression "
    "set (the control), the after run passes it, and no incident flips down from before to after "
    "(right in every before repeat, wrong in every after repeat). Hold otherwise, with every failing "
    "clause printed. No verdict when the before run fails the set: the set or the provider moved, "
    "not the harness, and the upgrade does not ship."
)


def _free_file(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8").splitlines()
    heads = [line.split(" ", 1)[1] for line in text if line[:1].isdigit() and ": " in line]
    states = {h.split(":", 1)[0]: h.split(": ", 2)[1] for h in heads}
    return {"states": states, "verdict": next((line for line in text if line.startswith("verdict:")), "")}


def down_flips(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> list[str]:
    out = []
    for inc in sorted({r["incident"] for r in before} & {r["incident"] for r in after}):
        a = [bool(r["correct"]) for r in before if r["incident"] == inc]
        b = [bool(r["correct"]) for r in after if r["incident"] == inc]
        if a and b and all(a) and not any(b):
            out.append(inc)
    return out


def decide(free: Path, before: str, after: str, *, set_path: Path = ROOT / "regression.yml",
           timelines_before: Path | None = None, timelines_after: Path | None = None,
           ceiling: float | None = None) -> tuple[list[str], str]:
    """The rule on the free tier's file and the paid tier's two run files."""
    from inquest.regression import _runs, check_lines, load

    f = _free_file(free)
    rs = load(set_path)
    lines = [f"upgrade decision: free tier {free.as_posix()}, before {before}, after {after}",
             f"rule (fixed before any run): {RULE}"]
    fail: list[str] = []
    broken = [k for k, v in f["states"].items() if v == "broken"]
    moved = [k for k, v in f["states"].items() if v == "moved"]
    lines.append(f"clause free: {len(broken)} broken" + (f" ({', '.join(broken)})" if broken else "")
                 + f"; moved, named in the file: {', '.join(moved) or 'none'}")
    if broken:
        fail.append("free")
    straddle = f["states"].get("straddle")
    lines.append(f"clause straddle: {straddle or 'not run'}")
    if straddle != "identical":
        fail.append("straddle")
    verdicts = {}
    for side, spec, tl in (("before", before, timelines_before), ("after", after, timelines_after)):
        out, ok = check_lines(rs, [spec], ceiling=ceiling / 2 if ceiling else None, timelines=tl,
                              set_path=set_path.name)
        verdicts[side] = ok
        lines.append(f"clause {side} passes the set: {out[-1]}")
        lines += [f"  {line.strip()}" for line in out if line.startswith("candidate: ")
                  or line.strip().startswith("failing: ")]
    flips = down_flips(_runs(before), _runs(after))
    lines.append(f"clause flips: down flips before -> after: {', '.join(flips) or 'none'}")
    if flips:
        fail.append("flips")
    if not verdicts["after"]:
        fail.append("after")
    if not verdicts["before"]:
        lines.append("decision: NO VERDICT: the control (the before run) fails the set, so the gate cannot "
                     "attribute a difference to the upgrade; Inquest stays on its pin")
        return lines, "no verdict"
    if fail:
        lines.append(f"decision: HOLD (clauses {', '.join(fail)}): Inquest stays on its pin, and this file says why")
        return lines, "hold"
    lines.append("decision: SHIP: the candidate's lock lands on the latest branch")
    return lines, "ship"


# -- the command --


def _emit(lines: Sequence[str], out: str | None) -> None:
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text, encoding="utf-8", newline="\n")


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["_phase"]:  # a child: in the candidate's interpreter
        if argv[1] == "ledger":
            from langchain_anthropic import ChatAnthropic

            from inquest.agent import build_inquest
            from inquest.fixtures import load_bundle
            from inquest.ledger import inspect_defaults
            from inquest.tools import Sink

            chat: Any = ChatAnthropic
            model = chat(model_name="claude-haiku-5-5", api_key="not-a-key")
            agent = build_inquest(model, load_bundle("INC-001"), Sink(Path(tempfile.mkdtemp())))
            sys.stdout.write(json.dumps({r.id: r.value for r in inspect_defaults(model, agent)}))
        else:
            sys.stdout.write(json.dumps(resolve([(str(x[0]), str(x[1])) for x in json.loads(argv[2])])))
        return 0
    if argv[:1] == ["_resume"]:
        sys.stdout.write(json.dumps(resume_phase(Path(argv[1])), default=str))
        return 0
    ap = argparse.ArgumentParser(prog="inquest upgrade")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="the candidate: one pin changed, re-locked, synced")
    p.add_argument("--to", required=True, help="deepagents==VERSION, or deepagents for the newest")
    p.add_argument("--dir", required=True)
    p.add_argument("--no-sync", action="store_true")
    p.add_argument("--out", default=None)
    c = sub.add_parser("capture", help="the reference outputs, from this environment")
    c.add_argument("--out", required=True, help="a directory")
    f = sub.add_parser("free", help="the free tier; exit 1 on any broken item")
    f.add_argument("--candidate", required=True)
    f.add_argument("--against", required=True, help="a directory capture wrote")
    f.add_argument("--items", nargs="*", default=list(ITEMS), choices=ITEMS)
    f.add_argument("--out", default=None)
    d = sub.add_parser("decide", help="the rule on the free tier and the paid tier's files")
    d.add_argument("--free", required=True)
    d.add_argument("--before", required=True, help="FILE@ARM")
    d.add_argument("--after", required=True, help="FILE@ARM")
    d.add_argument("--set", dest="set_path", default="regression.yml")
    d.add_argument("--timelines-before", default=None)
    d.add_argument("--timelines-after", default=None)
    d.add_argument("--ceiling", type=float, default=None)
    d.add_argument("--out", default=None)
    for q in (c, f):
        q.add_argument("--no-docker", action="store_true", help="leave out the resume drill's Docker cases")
    args = ap.parse_args(argv)
    if args.cmd == "plan":
        _emit([*plan(args.to, Path(args.dir), sync=not args.no_sync), *unlocked()], args.out)
        return 0
    if args.cmd == "capture":
        _emit(capture(python_of(ROOT), ROOT, Path(args.out), docker=not args.no_docker), None)
        return 0
    if args.cmd == "free":
        lines, ok = free_tier(Path(args.candidate), Path(args.against), docker=not args.no_docker,
                              items=args.items)
        _emit(lines, args.out)
        return 0 if ok else 1
    lines, outcome = decide(Path(args.free), args.before, args.after, set_path=Path(args.set_path),
                            timelines_before=Path(args.timelines_before) if args.timelines_before else None,
                            timelines_after=Path(args.timelines_after) if args.timelines_after else None,
                            ceiling=args.ceiling)
    _emit(lines, args.out)
    return 0 if outcome == "ship" else 1


if __name__ == "__main__":
    raise SystemExit(main())
