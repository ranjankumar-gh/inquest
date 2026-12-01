"""Chapter 19: the shared harness profile. One hashed file, `profile.yml`, that names the
build every team runs: the pin and the lock it was resolved to, the arm whose build it
is, deepagents' harness profile for that build (Chapter 8's registration, scoped and
restored), every policy file and lock by sha256, and the organisation's memory source.
A deepagents harness profile is one part of it; the routes, permissions, sandbox,
approvals, bounds, durable stores, skills and memory are files a harness profile cannot
carry.

- `load`, `verify`: the profile, and every check that it is the build it names (the
  pin against the project's pyproject.toml and the installed package, the lock, each
  file). A build from a profile that fails any check is refused before its first
  model call.
- `Overlay`, `apply`, `build_for`: a team's overlay (`teams/<team>.yml`) on the
  profile. It may tighten and may not loosen: a raised bound, a removed deny, an
  ungated tool, an unlocked skill, the general-purpose subagent back or a team file
  at the organisation's memory path is refused, with the reason.
- The organisation memory source is in every team's memory, and a deny on writes to
  its path is compiled into every agent's rules (Chapter 12's mechanism), so no team's
  agent writes it; a team's own memory stays behind Chapter 11's write gate.

INQUEST_PROJECT names another directory to read the pin, the lock and the profile from
(an upgrade candidate's, `inquest.upgrade`); the policy files are always the
checkout's.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tomllib
import weakref
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

ROOT = Path(__file__).resolve().parents[1]
PROFILE = "profile.yml"
TEAMS = "teams"
ORG_PATH = "/memories/org/"
PINNED = "deepagents"
# What an overlay may set, and the direction it may move each one.
TIGHTEN_DOWN = ("model_calls", "tokens", "dollars", "active_seconds", "daily_dollars")
OVERLAY_KEYS = {"team", "tenant", "incident", "bounds", "memory", "deny_write"}
REFUSED_KEYS = {
    "allow_write": "removes a deny the profile compiles",
    "ungated": "takes a tool out from behind approval",
    "skills_locked": "installs skills without the lock",
    "general_purpose_subagent": "brings back a subagent no policy reaches",
}


class ProfileRefused(ValueError):
    """The profile is not the build it names, or an overlay would loosen it."""


def project() -> Path:
    """Where the declared pin, the lock and the profile are read from."""
    return Path(os.environ.get("INQUEST_PROJECT") or ROOT)


def sha256(path: Path) -> str:
    """The file's hash with line endings as committed."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def declared(dist: str = PINNED, root: Path | None = None) -> str:
    """The exact version pyproject.toml pins DIST to; raises if it is not pinned exactly."""
    data = tomllib.loads(((root or project()) / "pyproject.toml").read_text(encoding="utf-8"))
    for req in data["project"]["dependencies"]:
        name, sep, version = str(req).partition("==")
        if name.strip() == dist and sep:
            return version.strip()
    raise ProfileRefused(f"pyproject.toml does not pin {dist} exactly")


def installed(dist: str = PINNED) -> str:
    import importlib.metadata

    return importlib.metadata.version(dist)


@dataclass(frozen=True)
class Profile:
    pin: Mapping[str, str]
    build: str
    harness_profile: Mapping[str, Any]
    files: Mapping[str, str]
    org_memory: Mapping[str, Mapping[str, str]]
    teams: tuple[str, ...]
    version: int = 1

    def body(self) -> dict[str, Any]:
        return {"version": self.version, "pin": dict(self.pin), "build": self.build,
                "harness_profile": dict(self.harness_profile), "files": dict(self.files),
                "org_memory": {k: dict(v) for k, v in self.org_memory.items()}, "teams": list(self.teams)}

    @property
    def hash(self) -> str:
        return hashlib.sha256(json.dumps(self.body(), sort_keys=True).encode("utf-8")).hexdigest()[:12]

    def __fingerprint__(self) -> str:
        return f"profile:{self.hash}"


HEAD = ("# The shared harness profile (Chapter 19): the build every team runs, by hash. Written by\n"
        "# `inquest profile seal`, never by hand; `inquest profile check` refuses it when the pin,\n"
        "# the lock or a file it names has moved. Teams overlay it from teams/<team>.yml, and an\n"
        "# overlay may only tighten.\n")


def load(path: Path | None = None) -> Profile:
    d = yaml.safe_load((path or project() / PROFILE).read_text(encoding="utf-8")) or {}
    return Profile(pin=dict(d["pin"]), build=str(d["build"]), harness_profile=dict(d["harness_profile"]),
                   files=dict(d["files"]), org_memory={k: dict(v) for k, v in (d.get("org_memory") or {}).items()},
                   teams=tuple(d.get("teams") or ()), version=int(d.get("version", 1)))


def dump(p: Profile, path: Path) -> None:
    path.write_text(HEAD + yaml.safe_dump(p.body(), sort_keys=False, width=100), encoding="utf-8",
                    newline="\n")


def seal(p: Profile, root: Path = ROOT, proj: Path | None = None, build: str | None = None) -> Profile:
    """P with every hash read again: the pin from PROJ's pyproject.toml, its lock, each file.
    BUILD, when given, is the arm the sealed profile names; it must be one of Inquest's arms."""
    from inquest.diff import ARMS

    if build is not None and build not in ARMS:
        raise ProfileRefused(f"cannot seal build {build!r}: Inquest has no arm by that name")
    proj = proj or project()
    org = {k: {"source": v["source"], "sha256": sha256(root / v["source"])} for k, v in p.org_memory.items()}
    return replace(p, pin={PINNED: declared(root=proj), "lock": sha256(proj / "uv.lock")},
                   files={f: sha256(root / f) for f in sorted(p.files)}, org_memory=org,
                   build=p.build if build is None else build)


def problems(p: Profile, root: Path = ROOT, proj: Path | None = None) -> list[str]:
    """Every way P is not the build it names; empty when it is."""
    from inquest.diff import ARMS

    proj = proj or project()
    out = []
    want = p.pin.get(PINNED)
    if want != declared(root=proj):
        out.append(f"the profile pins {PINNED} {want}; pyproject.toml pins {declared(root=proj)}")
    if want != installed():
        out.append(f"the profile pins {PINNED} {want}; the environment has {installed()}")
    if p.pin.get("lock") != sha256(proj / "uv.lock"):
        out.append("uv.lock is not the lock the profile was sealed with")
    for f, h in sorted(p.files.items()):
        if not (root / f).is_file() or sha256(root / f) != h:
            out.append(f"{f} is not the file the profile names (sha256 {h[:12]})")
    for k, v in sorted(p.org_memory.items()):
        if not k.startswith(ORG_PATH):
            out.append(f"organisation memory {k} is outside {ORG_PATH}")
        if not (root / v["source"]).is_file() or sha256(root / v["source"]) != v["sha256"]:
            out.append(f"organisation memory {v['source']} is not the file the profile names")
    if p.build not in ARMS:
        out.append(f"the profile builds arm {p.build!r}, which Inquest does not have")
    elif bool(ARMS[p.build].overrides.get("general_purpose", True)) != bool(
            p.harness_profile.get("general_purpose_subagent", True)):
        out.append(f"arm {p.build}'s general-purpose subagent disagrees with the profile's harness profile")
    return out


def verify(p: Profile, root: Path = ROOT, proj: Path | None = None) -> Profile:
    found = problems(p, root, proj)
    if found:
        raise ProfileRefused("; ".join(found))
    return p


class ProfileRef:
    """What an arm built from the profile carries in its overrides: the profile loaded
    and verified when the run starts (`inquest.run.run_incident`), not at import."""

    def resolve(self) -> Profile:
        return verify(load())

    def __fingerprint__(self) -> str:
        return load().__fingerprint__()


# -- team overlays --


@dataclass(frozen=True)
class Overlay:
    team: str
    tenant: str
    incident: str
    bounds: Mapping[str, float] = field(default_factory=dict)
    memory: str | None = None  # the team's own memory lock, behind the write gate
    deny_write: tuple[str, ...] = ()
    refused: tuple[str, ...] = ()  # keys the file sets that an overlay may not

    @classmethod
    def from_data(cls, d: Mapping[str, Any]) -> Overlay:
        unknown = sorted(set(d) - OVERLAY_KEYS - set(REFUSED_KEYS))
        if unknown:
            raise ProfileRefused(f"overlay {d.get('team')}: unknown keys {unknown}")
        return cls(team=str(d["team"]), tenant=str(d["tenant"]), incident=str(d["incident"]),
                   bounds=dict(d.get("bounds") or {}), memory=d.get("memory"),
                   deny_write=tuple(d.get("deny_write") or ()),
                   refused=tuple(sorted(k for k in d if k in REFUSED_KEYS)))

    @classmethod
    def load(cls, team: str, root: Path = ROOT) -> Overlay:
        return cls.from_data(yaml.safe_load((root / TEAMS / f"{team}.yml").read_text(encoding="utf-8")))


@dataclass(frozen=True)
class TeamBuild:
    """One team's build: the profile's arm with the overlay applied."""

    team: str
    tenant: str
    incident: str
    profile: Profile
    bounds: Any
    memory: Any  # MemoryLock: the organisation source and the team's own
    policy: Any  # Policy: the profile's authority file plus the overlay's and the org denies

    def lines(self) -> list[str]:
        b = self.bounds.for_tenant(self.tenant)
        return [f"team {self.team}: tenant {self.tenant}, profile {self.profile.hash}, "
                f"{PINNED} {self.profile.pin[PINNED]}, arm {self.profile.build}",
                f"  bounds: model_calls {b.run.model_calls}, dollars {b.run.dollars:.2f}, daily window "
                + (f"${b.daily_dollars:.2f}" if b.daily_dollars is not None else "none"),
                f"  memory: {', '.join(sorted(self.memory.files))} (lock {self.memory.hash})",
                f"  deny_write: {', '.join(self.policy.deny_write)}"]


def apply(p: Profile, o: Overlay, root: Path = ROOT) -> TeamBuild:
    """O on P, or ProfileRefused naming every way O would loosen it."""
    from inquest.authority import Policy
    from inquest.bounds import Bounds
    from inquest.diff import ARMS
    from inquest.memory import LockedMemory, MemoryLock

    if o.team not in p.teams:
        raise ProfileRefused(f"team {o.team} is not one the profile names")
    arm = ARMS[p.build]
    why = [f"sets {k}: {REFUSED_KEYS[k]}" for k in o.refused]
    base = Bounds.load(root / str(arm.bounds))
    mine = base.for_tenant(o.tenant)
    have = {**{k: getattr(mine.run, k) for k in TIGHTEN_DOWN if k != "daily_dollars"},
            "daily_dollars": mine.daily_dollars}
    for k, v in sorted(o.bounds.items()):
        if k not in TIGHTEN_DOWN:
            why.append(f"sets bounds.{k}, which an overlay may not")
        elif have.get(k) is None or float(v) > float(have[k] or 0):
            why.append(f"raises {k} from {have.get(k)} to {v}")
    files: dict[str, Any] = {}
    for path, src in p.org_memory.items():
        files[path] = LockedMemory(path=path, source=src["source"], sha256=src["sha256"],
                                   origin="the organisation's conventions, shared read-only", reviewed={})
    if o.memory:
        team_lock = MemoryLock.load(root / o.memory)
        for path, entry in team_lock.files.items():
            if path.startswith(ORG_PATH):
                why.append(f"puts a team file at the organisation's memory path {path}")
            files[path] = entry
    if why:
        raise ProfileRefused(f"overlay {o.team}: " + "; ".join(why))
    run = {k: type(getattr(mine.run, k))(v) for k, v in o.bounds.items() if k != "daily_dollars"}
    tenant = dict(base.tenants.get(o.tenant) or {})
    tenant["run"] = {**dict(tenant.get("run") or {}), **run}
    if "daily_dollars" in o.bounds:
        tenant["daily_dollars"] = float(o.bounds["daily_dollars"])
    overlay_hash = hashlib.sha256(json.dumps(o.bounds, sort_keys=True).encode()).hexdigest()[:8]
    bounds = replace(base, tenants={**base.tenants, o.tenant: tenant},
                     hash=base.hash + (f"+{o.team}:{overlay_hash}" if o.bounds else ""))
    policy_data = yaml.safe_load((root / str(arm.authority)).read_text(encoding="utf-8"))
    deny = [*policy_data.get("deny_write", []), *(d for d in o.deny_write if d not in policy_data.get(
        "deny_write", [])), *([ORG_PATH] if p.org_memory else [])]
    policy = Policy.from_data({**policy_data, "deny_write": deny})
    return TeamBuild(o.team, o.tenant, o.incident, p, bounds, MemoryLock(files), policy)


def build_for(team: str, p: Profile | None = None, root: Path = ROOT) -> TeamBuild:
    """TEAM's build from the verified profile."""
    return apply(verify(p or load()), Overlay.load(team, root), root)


def team_kwargs(b: TeamBuild) -> dict[str, Any]:
    """What `run_incident` takes for B, beyond the arm's own: the tenant, the bounds,
    the memory (installed against the team's lock) and the compiled policy."""
    from inquest.authority import build_agents, compile_policy, route_prefixes
    from inquest.memory import Installed, install

    def memory(stores: Any, tenant: str) -> Installed:
        return Installed(install(b.memory, ROOT), b.memory)

    def authority(routes: Any, overrides: Mapping[str, Any]) -> Any:
        agents, gp = build_agents(overrides)
        return compile_policy(b.policy, routes=route_prefixes(routes), agents=agents, general_purpose=gp)

    return {"tenant": b.tenant, "bounds": b.bounds, "memory": memory, "authority": authority}


# -- the build's mark, for the ledger --

_BUILT: "weakref.WeakKeyDictionary[Any, str]" = weakref.WeakKeyDictionary()


def mark(agent: Any, profile: Profile) -> None:
    """Record on the built agent which profile built it (inquest.run.run_incident)."""
    try:
        _BUILT[agent] = profile.hash
    except TypeError:
        pass


def built_by(agent: Any) -> str | None:
    try:
        return _BUILT.get(agent)
    except TypeError:
        return None


def profile_registry_value(agent: Any) -> str:
    """own.profile_registry: what deepagents' harness-profile registry holds when this
    build is made, what an installed plugin added to it, and whether a profile built it."""
    from importlib.metadata import entry_points

    from deepagents.profiles.harness import harness_profiles as registry

    registry._ensure_harness_profiles_loaded()
    keys = sorted(registry._HARNESS_PROFILES)
    plugins = sorted(ep.name for ep in entry_points(group="deepagents.harness_profiles"))
    made = built_by(agent)
    return (f"{len(keys)} keys registered ({', '.join(keys)}); entry-point plugins: "
            f"{', '.join(plugins) if plugins else 'none'}; this build: "
            + (f"the shared harness profile {made}, its registration scoped and restored" if made
               else "no profile"))


def dependency_pin_value(agent: Any) -> str:
    """own.dependency_pin: what the installed deepagents requires, and how the project
    holds it."""
    import importlib.metadata

    reqs = sorted(str(r).replace(" ", "") for r in importlib.metadata.requires(PINNED) or []
                  if "extra ==" not in str(r))
    try:
        pinned = f"pinned exactly in pyproject.toml ({PINNED}=={declared()})"
    except (ProfileRefused, OSError, KeyError):
        pinned = "not pinned exactly"
    return f"{PINNED} {installed()} requires {'; '.join(reqs)}; {pinned}, resolved in uv.lock"


def check_lines(root: Path = ROOT) -> tuple[list[str], bool]:
    p = load()
    lines = [f"profile {PROFILE}: {p.hash}, {PINNED} {p.pin.get(PINNED)}, arm {p.build}, "
             f"{len(p.files)} files, {len(p.org_memory)} organisation memory source(s), teams "
             + ", ".join(p.teams)]
    found = problems(p, root)
    lines += [f"  REFUSED {x}" for x in found] or ["  pin, lock and every file match"]
    ok = not found
    for team in p.teams:
        try:
            lines += apply(p, Overlay.load(team, root), root).lines()
        except ProfileRefused as exc:
            ok = False
            lines.append(f"  REFUSED {exc}")
    lines.append(f"verdict: {'PASS' if ok else 'FAIL'}")
    return lines, ok


def show_lines() -> list[str]:
    p = load()
    return [*(HEAD.rstrip("\n").split("\n")), f"hash: {p.hash}",
            *yaml.safe_dump(p.body(), sort_keys=False, width=100).rstrip("\n").split("\n")]


def main(argv: Sequence[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="inquest profile")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("show", "check", "seal"):
        s = sub.add_parser(name)
        s.add_argument("--out", default=None)
        if name == "seal":
            s.add_argument("--build", default=None,
                           help="the arm the sealed profile names (default: the one it names now)")
    args = ap.parse_args(list(argv))
    if args.cmd == "seal":
        try:
            p = seal(load(), build=args.build)
        except ProfileRefused as e:
            print(f"inquest profile seal: {e}", file=sys.stderr)
            return 2
        dump(p, project() / PROFILE)
        lines, ok = [f"sealed {project() / PROFILE}: {p.hash}"], True
    elif args.cmd == "show":
        lines, ok = show_lines(), True
    else:
        lines, ok = check_lines()
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8", newline="\n")
    return 0 if ok else 1


__all__ = ["Overlay", "Profile", "ProfileRef", "ProfileRefused", "TeamBuild", "apply", "build_for", "declared",
           "dependency_pin_value", "load", "mark", "problems", "profile_registry_value", "seal", "team_kwargs",
           "verify"]
