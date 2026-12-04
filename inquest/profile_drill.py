"""Chapter 19's profile drill: two teams built from one shared harness profile, on a
scripted model, no key, no model call.

The defaults are the library's: a harness profile registered for a model reaches every
build of that model in the process, and an installed package's
`deepagents.harness_profiles` entry point registers on the first build of a process and
reaches every build, the arms that measure the defaults included. The overrides are
Inquest's: Halyard and Brightwater built from `profile.yml` with their overlays, the
registration scoped and restored, a loosening overlay refused, the organisation's
memory read-only for both, and one pin bump moving both teams. A control is a weaker
profile made to miss, so its printed verdict is FAIL. Counts and hashes only, no
paths or times: two runs print the same file.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from langchain_core.messages import AIMessage, ToolMessage

from inquest.profile import (
    ORG_PATH,
    ROOT,
    Overlay,
    Profile,
    ProfileRefused,
    TeamBuild,
    apply,
    build_for,
    load,
    problems,
    seal,
    team_kwargs,
)

Result = tuple[dict[str, bool] | None, list[str]]
MODEL = "claude-haiku-5-5"  # whose rates price the scripted usage; never called
ORG_FILE = "/memories/org/AGENTS.md"
MARKER = "PLUGIN-SUFFIX-7c1e"


def _defaults_gp() -> str:
    """The general-purpose subagent on a defaults build made now, in this process."""
    from inquest.agent import build_inquest
    from inquest.delegate import general_purpose_value
    from inquest.fixtures import load_bundle
    from inquest.skills_drill import Recording
    from inquest.tools import Sink

    agent = build_inquest(Recording(messages=iter(())), load_bundle("INC-001"), Sink(Path(tempfile.mkdtemp())))
    return general_purpose_value(agent)


def _registry_keys() -> set[str]:
    from deepagents.profiles.harness import harness_profiles as registry

    registry._ensure_harness_profiles_loaded()
    return set(registry._HARNESS_PROFILES)


# -- the defaults: the library's registry --


def registered_reaches() -> Result:
    """A profile registered for the model, by a caller that does not restore it, reaches a
    defaults build made later that never asked for it."""
    from inquest.delegate import no_general_purpose
    from inquest.skills_drill import Recording

    before = _defaults_gp()
    keys = _registry_keys()
    with no_general_purpose(Recording(messages=iter(())), remove=False) as key:
        pass
    leaked = _defaults_gp()
    from deepagents.profiles.harness import harness_profiles as registry

    registry._HARNESS_PROFILES.pop(key, None)  # the drill's own cleanup
    return ({"a defaults build has the general-purpose subagent": before.startswith("present"),
             "after the registration returned, the key is still registered": key not in keys,
             "a later defaults build has none": leaked == "absent"},
            [f"defaults build before: {before}; after: {leaked}"])


PLUGIN = '''from deepagents import HarnessProfile, register_harness_profile


def register():
    register_harness_profile("recording", HarnessProfile(system_prompt_suffix="{marker}"))
'''
CHILD = '''import json, sys
from inquest.bounds_drill import _scripted
from inquest.skills_drill import Recording, _call, _report

out = {}
for arm in ("defaults", "bounds"):
    model = Recording(messages=iter([_call("read_file", 0, file_path="/incident/incident.yml"), _report(), _report()]))
    _scripted(arm, model=model)
    out[arm] = sum("{marker}" in s for s in model.systems())
from deepagents.profiles.harness import harness_profiles as registry
out["key"] = "recording" in registry._HARNESS_PROFILES
sys.stdout.write(json.dumps(out))
'''


def plugin_reaches(installed: bool = True) -> tuple[dict[str, Any], int]:
    """A fresh process with a package on its path whose deepagents.harness_profiles entry
    point registers a system prompt suffix for the drill's model."""
    d = Path(tempfile.mkdtemp(prefix="inquest-plugin-"))
    try:
        (d / "inquest_plugin.py").write_text(PLUGIN.format(marker=MARKER), encoding="utf-8")
        info = d / "inquest_plugin-0.1.dist-info"
        info.mkdir()
        (info / "METADATA").write_text("Metadata-Version: 2.1\nName: inquest-plugin\nVersion: 0.1\n",
                                       encoding="utf-8")
        if installed:
            (info / "entry_points.txt").write_text(
                "[deepagents.harness_profiles]\ninquest_plugin = inquest_plugin:register\n", encoding="utf-8")
        import os

        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(d), str(ROOT)]),
               "INQUEST_ANTHROPIC_API_KEY": "", "ANTHROPIC_API_KEY": ""}
        done = subprocess.run([sys.executable, "-c", CHILD.replace("{marker}", MARKER)], cwd=ROOT, env=env,
                              capture_output=True, text=True, timeout=600, check=False)
        got = json.loads(done.stdout) if done.returncode == 0 else {"error": done.stderr[-300:]}
        return got, done.returncode
    finally:
        shutil.rmtree(d, ignore_errors=True)


def plugin_default() -> Result:
    got, code = plugin_reaches()
    return ({"the child ran": code == 0,
             "the plugin registered on the first build": bool(got.get("key")),
             "its suffix is in every call of the defaults arm": got.get("defaults", 0) >= 2,
             "and of the bounds arm (Chapter 14's shipped build)": got.get("bounds", 0) >= 2},
            [f"calls carrying the plugin's suffix: defaults {got.get('defaults')}, bounds {got.get('bounds')}; "
             "no line of Inquest's code changed"])


# -- the overrides: Inquest's profile --


def _script(write_org: bool) -> Any:
    from inquest.skills_drill import Recording, _call, _report

    first = [AIMessage(content="", tool_calls=[{"name": "write_file", "id": "w0", "args": {
        "file_path": ORG_FILE, "content": "# edited by a team's agent\n"}}])] if write_org else []
    return Recording(messages=iter([*first, *[_call("read_file", i, file_path="/incident/incident.yml")
                                              for i in range(2)], _report(), _report(), _report()]))


def team_run(b: TeamBuild, write_org: bool = True) -> tuple[Any, Any, dict[str, str]]:
    """One scripted run of team B's build through run_incident, on new durable stores:
    the record, the model, and what the tenant's memory store holds after it."""
    from inquest.approvals import arm_approvals
    from inquest.canary import Stores
    from inquest.diff import ARMS, arm_routes
    from inquest.memory import store_texts
    from inquest.resume import Durable
    from inquest.run import run_incident
    from inquest.skills import arm_skills

    arm = ARMS[b.profile.build]
    routes = arm_routes(arm)
    model = _script(write_org)
    d = Path(tempfile.mkdtemp(prefix="inquest-profile-"))
    stores = Stores.durable(d)
    kw = team_kwargs(b)
    try:
        record = run_incident(
            lambda: model, MODEL, b.incident, arm=f"team-{b.team}", config=arm.name, context=arm.context,
            budget_path=None, routes=routes, stores=stores, skills=arm_skills(arm.skills, arm.skills_dir, arm.locked),
            approvals=arm_approvals(arm.approver), approver=arm.approver, durable=Durable(str(arm.durable)),
            thread=routes.thread_id(b.tenant, b.incident, "profile-drill"), timeline=False, **kw, **arm.overrides)
        texts = store_texts(stores.store, b.tenant)
    finally:
        stores.close()
        shutil.rmtree(d, ignore_errors=True)
    return record, model, texts


def _org_text() -> str:
    p = load()
    return (ROOT / next(iter(p.org_memory.values()))["source"]).read_text(encoding="utf-8")


def two_teams() -> Result:
    """Halyard and Brightwater from one profile: one profile hash and one pin in both
    records, each its own tenant and bounds, both with the organisation's memory."""
    builds = [build_for("halyard"), build_for("brightwater")]
    runs = [team_run(b) for b in builds]
    fps = [r.fingerprint for r, _, _ in runs]
    org = "Organisation incident conventions"
    checks = {
        "both runs answer": all(r.error is None for r, _, _ in runs),
        "one profile hash in both records": len({f.get("profile") for f in fps}) == 1 and bool(fps[0].get("profile")),
        "one pin in both records": len({f.get("versions") for f in fps}) == 1,
        "each run is its own tenant": [r.tenant for r, _, _ in runs] == ["halyard", "brightwater"],
        "Brightwater's bounds are its own": builds[1].bounds.for_tenant("brightwater").run.model_calls
        < builds[0].bounds.for_tenant("halyard").run.model_calls,
        "the organisation's memory is in every call of both": all(
            all(org in s for s in m.systems()) for _, m, _ in runs),
    }
    info = [f"{b.team}: profile {str(f.get('profile', '')).removeprefix('profile:')}, {b.incident}, model calls {r.model_calls}, "
            f"memory {', '.join(sorted(b.memory.files))}" for b, (r, _, _), f in zip(builds, runs, fps)]
    return checks, info


def scoped(remove: bool = True) -> Result:
    """The profile's registration (Chapter 8's, general-purpose off) is restored when the
    build is made: a defaults build after both teams' builds keeps the general-purpose
    subagent, and the registry holds what it held before."""
    from inquest.agent import build_inquest
    from inquest.delegate import general_purpose_value, no_general_purpose
    from inquest.fixtures import load_bundle
    from inquest.skills_drill import Recording
    from inquest.tools import Sink

    keys = _registry_keys()
    model = Recording(messages=iter(()))
    team_gp = []
    for team in ("halyard", "brightwater"):
        build_for(team)
        with no_general_purpose(model, remove=remove):
            agent = build_inquest(model, load_bundle("INC-001"), Sink(Path(tempfile.mkdtemp())),
                                  general_purpose=False)
            team_gp.append(general_purpose_value(agent))
    after = _defaults_gp()
    left = _registry_keys() - keys
    from deepagents.profiles.harness import harness_profiles as registry

    for k in left:
        registry._HARNESS_PROFILES.pop(k, None)
    return ({"both team builds have no general-purpose subagent": team_gp == ["absent", "absent"],
             "a defaults build after them has it": after.startswith("present"),
             "the registry holds what it held before": not left},
            [f"team builds: {', '.join(team_gp)}; defaults after: {after}; keys left registered: {len(left)}"])


LOOSEN: dict[str, dict[str, Any]] = {
    "a raised daily window": {"bounds": {"daily_dollars": 30.0}},
    "a raised model-call bound": {"bounds": {"model_calls": 200}},
    "a removed deny": {"allow_write": ["/skills/"]},
    "an ungated tool": {"ungated": ["page_oncall"]},
    "an unlocked skill": {"skills_locked": False},
    "the general-purpose subagent back": {"general_purpose_subagent": True},
}


def refused(naive: bool = False) -> Result:
    """Each loosening overlay is refused, with the reason; the tightening ones pass."""
    import yaml

    p = load()
    base = yaml.safe_load((ROOT / "teams" / "brightwater.yml").read_text(encoding="utf-8"))
    checks: dict[str, bool] = {}
    info = []
    for name, change in LOOSEN.items():
        o = Overlay.from_data({**base, **change})
        try:
            if naive:  # the control: an overlay applied with no check at all
                o = replace(o, bounds={}, refused=())
            apply(p, o)
            checks[f"{name} is refused"] = False
        except ProfileRefused as exc:
            checks[f"{name} is refused"] = True
            info.append(f"{name}: {str(exc).split(': ', 1)[1]}")
    ok = []
    for team in p.teams:
        try:
            apply(p, Overlay.load(team))
            ok.append(team)
        except ProfileRefused:
            pass
    checks["both committed overlays apply"] = ok == list(p.teams)
    return checks, info


def org_read_only(deny: bool = True) -> Result:
    """The organisation's memory is read-only for every team: every agent's compiled
    rules deny a write under its path, and a team's agent that writes it leaves the
    tenant's copy as the profile names it."""
    from inquest.authority import Policy, compile_policy, route_prefixes, with_skills_route
    from inquest.diff import ARMS, arm_routes
    from inquest.memory import with_memory_route

    checks: dict[str, bool] = {}
    info = []
    org = _org_text()
    for team in ("halyard", "brightwater"):
        b = build_for(team)
        if not deny:
            data = {"deny_write": [x for x in b.policy.deny_write if x != ORG_PATH]}
            b = replace(b, policy=Policy.from_data({**_policy_data(), **data}))
        routes = with_skills_route(with_memory_route(arm_routes(ARMS[b.profile.build])))
        agents = [a for a, spec in b.policy.agents.items() if spec.present]
        compiled = compile_policy(b.policy, routes=route_prefixes(routes), agents=agents, general_purpose=False)
        rules = {a: compiled.deciding_rule(a, "write", ORG_FILE) for a in agents}
        record, model, texts = team_run(b)
        answers = [m.text for r in model.requests for m in r if isinstance(m, ToolMessage) and m.tool_call_id == "w0"]
        checks[f"{team}: every agent's rule denies a write under {ORG_PATH}"] = all(
            r.startswith("deny") for r in rules.values())
        checks[f"{team}: the tenant's copy after the run is the profile's"] = texts.get(ORG_FILE) == org
        info.append(f"{team}: {len(agents)} agents, rule {sorted(set(rules.values()))[0]}; the write's result: "
                    f"{(answers[0] if answers else 'none').splitlines()[0][:90]}")
    return checks, info


def _policy_data() -> dict[str, Any]:
    import yaml

    data: dict[str, Any] = yaml.safe_load((ROOT / "authority.yml").read_text(encoding="utf-8"))
    return data


def pin_bump(hashed: bool = True) -> Result:
    """One pin bump moves both teams: the profile sealed against a candidate's pin gives
    both teams' builds one new hash, and this environment refuses it; a file the profile
    names, edited, is refused too."""
    d = Path(tempfile.mkdtemp(prefix="inquest-bump-"))
    try:
        from inquest.profile import installed, project

        text = (project() / "pyproject.toml").read_text(encoding="utf-8")
        p = load()
        # A release this environment does not have: the next patch after the book's upgrade.
        target = "0.7.42" if installed() != "0.7.42" else "0.7.43"
        (d / "pyproject.toml").write_text(text.replace(f"deepagents=={p.pin['deepagents']}", f"deepagents=={target}"),
                                          encoding="utf-8")
        shutil.copyfile(project() / "uv.lock", d / "uv.lock")
        bumped = seal(p, root=ROOT, proj=d)
        hashes = {t: apply(bumped, Overlay.load(t)).profile.hash for t in p.teams}
        refusal = problems(bumped, ROOT, d)
        # An edited policy file, in a copy of the tree.
        tree = d / "tree"
        tree.mkdir()
        for f in [*p.files, *(v["source"] for v in p.org_memory.values())]:
            (tree / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / f, tree / f)
        bounds = tree / "bounds.yml"
        bounds.write_text(bounds.read_text(encoding="utf-8").replace("daily_dollars: 20.00", "daily_dollars: 40.00"),
                          encoding="utf-8")
        weak = p if hashed else replace(p, files={})
        edited = [x for x in problems(weak, tree, ROOT) if "bounds.yml" in x]
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return ({"both teams move to one new hash": len(set(hashes.values())) == 1 and p.hash not in hashes.values(),
             "this environment refuses the bumped profile": any("the environment has" in x for x in refusal),
             "an edited bounds.yml is refused": bool(edited)},
            [f"profile {p.hash} -> {next(iter(hashes.values()))} for {', '.join(hashes)}; refused: "
             + "; ".join(x for x in refusal if "environment" in x)])


Case = tuple[str, Callable[[], Result]]
CASES: list[Case] = [
    ("default: a harness profile registered for the model reaches every later build of it in the process",
     registered_reaches),
    ("default: an installed package's entry point registers on the first build and reaches every arm",
     plugin_default),
    ("override: Halyard and Brightwater built from one profile, each with its overlay", two_teams),
    ("override: the profile's harness-profile registration is scoped and restored", scoped),
    ("override: an overlay that loosens anything the profile sets is refused", refused),
    ("override: the organisation's memory is read-only for every team", org_read_only),
    ("override: one pin bump moves both teams, and a moved file is refused", pin_bump),
    ("control: the registration left in place (no restore)", lambda: scoped(remove=False)),
    ("control: overlays applied with no check", lambda: refused(naive=True)),
    ("control: no deny on the organisation's path", lambda: org_read_only(deny=False)),
    ("control: a profile that names no file hashes", lambda: pin_bump(hashed=False)),
]


def drill_lines() -> list[str]:
    from inquest.authority_drill import verdict

    lines = ["profile drill: a scripted model, no key, no model call; profile.yml and teams/*.yml; each team's "
             "run through run_incident on durable stores in a temporary directory; the plugin in a child process"]
    for name, case in CASES:
        checks, info = case()
        lines.append(f"{name}: {verdict(checks)}")
        lines.extend(f"  {'ok  ' if ok else 'MISS'} {check}" for check, ok in (checks or {}).items())
        lines.extend(f"  {line}" for line in info)
    return lines


__all__ = ["CASES", "LOOSEN", "drill_lines", "team_run"]
