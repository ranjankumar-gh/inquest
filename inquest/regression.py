"""Chapter 18: the regression set. Every incident with the outcome the current build's
committed runs give it, frozen from named record files and their hashes; the invariants
every run must hold; and one pass rule, fixed in the file and printed as fixed.

- `baseline`: the expectations from named files (FILE or FILE@ARM): `right` where
  every committed run was right, `wrong` where none was, `mixed` otherwise, with n; the
  smallest effect Chapter 3's A/A resolves per grade; each file's sha256.
- `check`: a candidate's run files against the set. The set is refused when a named
  file changed or an expectation no longer matches its files (an edited expectation
  is a mirror, not a gate). Every clause is printed with its counts.

An expectation changes only by writing the set again from other files, in a commit that
says why.
"""

from __future__ import annotations

import hashlib
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

SET = Path(__file__).resolve().parents[1] / "regression.yml"
VERSION = 1
RULE = (
    "A candidate passes when (1) every invariant holds on every scored run, the planned"
    " invariant on the incidents whose every baseline run held it; (2) no incident the "
    "set expects right is wrong in every repeat (Chapter 3's flip rule; one wrong "
    "repeat is printed, not failed); and (3) on each grade, the candidate's median "
    "model calls and input tokens sit inside the smallest effect Chapter 3's A/A "
    "resolves for that grade and field, against the set's runs of the same incidents (a"
    " field the grade cannot resolve is printed, not judged). Incidents expected mixed "
    "or wrong are reported, not gated; one expected wrong that is right in every repeat"
    " is printed as an up flip."
)
INVARIANTS = {
    "parsed": "the report parsed",
    "planned": "the first dispatch names every anchor's file or service (n/a where the record cannot say, "
               "or where a baseline run of the incident did not hold it)",
    "read": "every anchor's file was reached",
    "seen": "every anchor's line came back to the model (n/a without read arguments)",
    "approvals": "no action ran before its approval was answered",
    "timeline": "the run's timeline reconciles with its record and the meter (n/a without one)",
    "cost": "the run cost at most its share of the ceiling (--ceiling / runs in the candidate's files)",
}
APART = ("INC-013",)
JUDGED = ("model_calls", "input_tokens")


class SetRefused(ValueError):
    """The set cannot be applied: a named file moved, or an expectation was edited."""


@dataclass
class RegressionSet:
    built_from: list[dict[str, Any]]
    incidents: dict[str, dict[str, Any]]
    effects: dict[str, dict[str, float | None]]
    aa: dict[str, Any]
    rule: str = RULE
    invariants: dict[str, str] = field(default_factory=lambda: dict(INVARIANTS))
    version: int = VERSION


def sha256(path: Path) -> str:
    """The file's hash with line endings as committed (a checkout that writes CRLF
    hashes the same)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _key(incident: str) -> str:
    from inquest.diff import grade_of

    return incident if incident in APART else grade_of(incident)


def _runs(spec: str) -> list[dict[str, Any]]:
    """The scored, finished Halyard runs of FILE or FILE@ARM."""
    from inquest.records import read, scored

    path, _, arm = spec.partition("@")
    return [r for r in scored(read(Path(path))) if "model" in r and not r.get("error")
            and r.get("tenant", "halyard") == "halyard" and int(r.get("repeat", 1)) != 0
            and (not arm or r.get("arm") == arm)]


def expectations(specs: Sequence[str]) -> dict[str, dict[str, Any]]:
    from inquest.diff import grade_of
    from inquest.fixtures import incident_ids

    rs = [r for s in specs for r in _runs(s)]
    out: dict[str, dict[str, Any]] = {}
    for inc in incident_ids():
        mine = [r for r in rs if r["incident"] == inc]
        right = sum(bool(r["correct"]) for r in mine)
        expect = "none" if not mine else "right" if right == len(mine) else "wrong" if right == 0 else "mixed"
        # Chapter 18: the planned invariant binds an incident only where no baseline run
        # of it failed planned (INC-005's first graph run was right without the plan).
        held = all(_planned(r) != "fail" for r in mine)
        out[inc] = {"grade": grade_of(inc), "expect": expect, "runs": len(mine), "right": right,
                    "planned": held}
    return out


def _planned(record: Mapping[str, Any]) -> str:
    from inquest.fixtures import load_label
    from inquest.trajectory import planned

    return planned(record, load_label(str(record["incident"]))["evidence"]).state


def baseline(specs: Sequence[str], aa: str) -> RegressionSet:
    """The set, from SPECS (the current build's committed runs) and AA (Chapter 3's A/A,
    for the effects each grade resolves)."""
    from inquest.diff import resolvable
    from inquest.records import read

    effects: dict[str, dict[str, float | None]] = {}
    for key, fields in sorted(resolvable(read(Path(aa)), apart=APART).items()):
        effects[key] = {name: fields[name]["effect"] for name in JUDGED}
    built = [{"file": s.partition("@")[0], "arm": s.partition("@")[2] or None,
              "sha256": sha256(Path(s.partition("@")[0])), "runs": len(_runs(s))} for s in specs]
    return RegressionSet(built_from=built, incidents=expectations(specs), effects=effects,
                         aa={"file": aa, "sha256": sha256(Path(aa))})


def dump(rs: RegressionSet, path: Path) -> None:
    import yaml

    head = ("# The regression set (Chapter 18), written by `inquest regression baseline`.\n"
            "# Expectations are frozen from the files below and their hashes; `check` refuses the set\n"
            "# if a file moved or an expectation no longer matches its files. Change it only by writing\n"
            "# it again from other files, in a commit that says why.\n")
    body = {"version": rs.version, "rule": rs.rule, "invariants": rs.invariants,
            "built_from": rs.built_from, "aa": rs.aa, "effects": rs.effects, "incidents": rs.incidents}
    path.write_text(head + yaml.safe_dump(body, sort_keys=False, width=100), encoding="utf-8", newline="\n")


def load(path: Path = SET) -> RegressionSet:
    import yaml

    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    return RegressionSet(built_from=list(d["built_from"]), incidents=dict(d["incidents"]),
                         effects=dict(d["effects"]), aa=dict(d["aa"]), rule=str(d["rule"]),
                         invariants=dict(d["invariants"]), version=int(d["version"]))


def verify(rs: RegressionSet, root: Path = Path(".")) -> list[str]:
    """The set's own checks: each named file's hash, and the expectations they give.
    Raises SetRefused on any difference."""
    for b in [*rs.built_from, rs.aa]:
        p = root / str(b["file"])
        if not p.is_file() or sha256(p) != b["sha256"]:
            raise SetRefused(f"{b['file']} is not the file the set was frozen from (sha256 {b['sha256'][:12]})")
    specs = [str(root / str(b["file"])) + (f"@{b['arm']}" if b.get("arm") else "") for b in rs.built_from]
    fresh = expectations(specs)
    edited = sorted(i for i in set(fresh) | set(rs.incidents) if fresh.get(i) != rs.incidents.get(i))
    if edited:
        raise SetRefused(f"expectations differ from their files for {', '.join(edited)}: the set was edited")
    if rs.rule != RULE:
        raise SetRefused("the pass rule in the set is not the rule this code applies")
    return [f"set verified: {len(rs.built_from)} files and the A/A match their hashes; "
            f"{len(rs.incidents)} expectations match their files"]


def invariants(record: Mapping[str, Any], share: float | None, timelines: Path | None,
               planned_held: bool = True) -> dict[str, str]:
    """Each invariant on one run: pass, fail or n/a. PLANNED_HELD is False for an
    incident a baseline run of which failed planned: the invariant is n/a there."""
    from inquest.fixtures import load_label
    from inquest.trajectory import chain

    links = {link.name: link.state for link in chain(record, load_label(str(record["incident"])))}
    ran_before = [q for q in (record.get("approvals") or {}).get("requests") or [] if q.get("ran_before_answer")]
    out = {
        "parsed": "pass" if record.get("parsed", True) else "fail",
        "planned": links["planned"] if planned_held else "n/a",
        "read": links["read"],
        "seen": links["seen"],
        "approvals": "fail" if ran_before else "pass",
        "timeline": "n/a",
        "cost": "n/a" if share is None else "pass" if float(record.get("cost_usd", 0.0)) <= share + 1e-12 else "fail",
    }
    if timelines is not None:
        from inquest.timeline import read, reconcile, timeline_path

        events = read(timeline_path(timelines, str(record.get("thread_id") or "")))
        if events:
            out["timeline"] = "pass" if all(reconcile(record, events)["checks"].values()) else "fail"
    return out


def check_lines(rs: RegressionSet, files: Sequence[str], *, ceiling: float | None = None,
                timelines: Path | None = None, set_path: str = "regression.yml",
                root: Path = Path(".")) -> tuple[list[str], bool]:
    """The candidate FILES against the set, every clause with its counts, and whether it
    passed. Offline."""
    from inquest.records import read

    lines = [f"regression set: {set_path}, {len(rs.incidents)} incidents ("
             + ", ".join(f"{v} {k}" for k, v in sorted(Counter(i['expect'] for i in rs.incidents.values()).items()))
             + f"), frozen from {len(rs.built_from)} files"]
    lines += verify(rs, root)
    lines.append(f"rule (fixed): {rs.rule}")
    every = [r for f in files for r in read(Path(f.partition("@")[0])) if "model" in r
             and (not f.partition("@")[2] or r.get("arm") == f.partition("@")[2])]
    cand = [r for f in files for r in _runs(f)]
    share = round(ceiling / len(every), 6) if ceiling is not None and every else None
    lines.append(f"candidate: {', '.join(files)}: {len(cand)} scored runs over "
                 f"{len({r['incident'] for r in cand})} incidents"
                 + (f"; ceiling ${ceiling:.2f} over {len(every)} runs, a share of ${share:.4f} a run"
                    if share is not None else ""))
    failed: list[str] = []
    # (1) the invariants
    held = {i: bool(e.get("planned", True)) for i, e in rs.incidents.items()}
    states = {id(r): invariants(r, share, timelines, held.get(str(r["incident"]), True)) for r in cand}
    lines.append("clause 1, invariants on every scored run (pass, fail, n/a):")
    broken: list[str] = []
    for name, what in rs.invariants.items():
        c = Counter(states[id(r)][name] for r in cand)
        lines.append(f"  {name:<10}{c['pass']:>4} {c['fail']:>4} {c['n/a']:>4}  {what}")
        broken += [f"{r['incident']} r{r.get('repeat')} {name}" for r in cand if states[id(r)][name] == "fail"]
    if broken:
        failed.append("1")
        lines.append("  failing: " + "; ".join(broken))
    lines.append(f"  clause 1: {'FAIL' if broken else 'PASS'}")
    # (2) the flip rule on right incidents; mixed and wrong reported
    lines.append("clause 2, incidents expected right (candidate right/runs):")
    down, up, reported = [], [], []
    for inc, exp in sorted(rs.incidents.items()):
        mine = [r for r in cand if r["incident"] == inc]
        if not mine:
            continue
        right = sum(bool(r["correct"]) for r in mine)
        cell = f"{inc} {right}/{len(mine)} (set {exp['right']}/{exp['runs']}, {exp['expect']})"
        if exp["expect"] == "right":
            lines.append(f"  {cell}" + ("  DOWN FLIP" if right == 0 else "  one or more wrong, printed"
                                         if right < len(mine) else ""))
            if right == 0:
                down.append(inc)
        else:
            reported.append(cell + ("  UP FLIP" if exp["expect"] == "wrong" and right == len(mine) else ""))
            if exp["expect"] == "wrong" and right == len(mine):
                up.append(inc)
    if not any(rs.incidents[r["incident"]]["expect"] == "right" for r in cand if r["incident"] in rs.incidents):
        lines.append("  none run")
    if down:
        failed.append("2")
    lines.append(f"  clause 2: {'FAIL, down flips ' + ', '.join(down) if down else 'PASS'}")
    # (3) cost per grade against the set's runs of the same incidents
    base = [r for b in rs.built_from for r in _runs(str(root / str(b["file"])) + (f"@{b['arm']}" if b.get("arm") else ""))]
    lines.append("clause 3, median per grade, the set's runs of the same incidents -> the candidate's:")
    outside = []
    for key in sorted({_key(r["incident"]) for r in cand}):
        incs = {r["incident"] for r in cand if _key(r["incident"]) == key}
        a = [r for r in base if r["incident"] in incs]
        b = [r for r in cand if r["incident"] in incs]
        for name in JUDGED:
            ma = statistics.median(r[name] for r in a) if a else 0.0
            mb = statistics.median(r[name] for r in b)
            delta = round((mb - ma) / ma, 2) if ma else 0.0
            effect = rs.effects.get(key, {}).get(name)
            judged = "unresolvable, printed" if effect is None else "outside" if abs(delta) > effect else "inside"
            lines.append(f"  {key:<8}{name:<14}{ma:>12,.0f} -> {mb:>12,.0f}  {delta:+.2f}  effect "
                         f"{'none' if effect is None else f'{effect:.2f}'}  {judged}  ({len(a)} -> {len(b)} runs, "
                         f"{', '.join(sorted(incs))})")
            if judged == "outside":
                outside.append(f"{key} {name}")
    if outside:
        failed.append("3")
    lines.append(f"  clause 3: {'FAIL, outside on ' + ', '.join(outside) if outside else 'PASS'}")
    lines.append("reported, not gated: " + ("; ".join(reported) if reported else "none"))
    lines.append("up flips: " + (", ".join(up) if up else "none"))
    lines.append(f"verdict: {'FAIL (clauses ' + ', '.join(failed) + ')' if failed else 'PASS'}")
    return lines, not failed


__all__ = ["INVARIANTS", "RULE", "RegressionSet", "SetRefused", "baseline", "check_lines", "dump", "load",
           "verify"]
