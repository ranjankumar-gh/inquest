"""The Exit Ramp: the checklist, answered for Inquest from committed files, and the
rule that decides whether the ported graph ships.

- `errand`: the fixed errand in a run file: the runs whose main agent read the four
  top files of the bundle, the calls and spend of the two specialists the port
  removes, and the runs where the main agent had read a file before the specialist
  that owns it was sent for it.
- `probe`: the "deploy correlation" a plain node could compute, scored against the
  labels: the deploy or change nearest before the first metric move.
- `checklist_lines`: each item of `exit_ramp.yml` with Inquest's answer; an item it
  cannot answer (a file not yet written) is printed as such, and the command exits 1.
- `decide`: R0 to R4 on the port drill's file, scorecard 3, the same-day control and
  the ported run. Clause 3 is read in the direction declared before any run.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

ROOT = Path(__file__).resolve().parents[1]
CHECKLIST = ROOT / "exit_ramp.yml"
FOUR = ("incident.yml", "alerts.json", "deploys.json", "changes.json")
ERRAND = ("deploy-historian", "metrics-reader")
FIVE = ("context", "plan", "delegate", "remember", "act")
# Declared before any run: the port is meant to cut calls and tokens.
DIRECTION = "fewer calls and tokens"
RULE = (
    "Ship when the port drill passed as built (R0); the same-day control passes clauses 1 and 2 "
    "of the regression set and no incident right in every scorecard 3 repeat is wrong in every "
    "control repeat (R1); the ported run passes clauses 1 and 2 (R2); no incident right in every "
    "scorecard 3 and every control repeat is wrong in every ported repeat (R3); and on each grade "
    "and field, clause 3 reads inside, or outside on the low side, the direction declared before "
    "any run; a field the grade cannot resolve is printed, not judged (R4). Hold otherwise, with every failing clause printed. No verdict "
    "when the control fails: scorecard 3 no longer describes the graph build, and Inquest keeps it."
)


def _ts(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")


# -- the fixed errand, from the records --


def _main_reads(r: Mapping[str, Any]) -> list[str]:
    return [str((x.get("args") or {}).get("file_path", "")) for c in r.get("trajectory") or []
            if c.get("agent") == "main" for x in c.get("reads") or [] if x.get("tool") == "read_file"]


def _preread(r: Mapping[str, Any], agent: str, kind: str) -> bool | None:
    """Did the main agent read KIND's files before AGENT first ran? None if it never ran."""
    from inquest.cost import evidence_kind

    read = False
    for c in r.get("trajectory") or []:
        if c.get("agent") == agent:
            return read
        if c.get("agent") == "main" and any(evidence_kind(str(x.get("tool")), x.get("args")) == kind
                                            for x in c.get("reads") or []):
            read = True
    return None


def errand(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The fixed errand in RECORDS, priced per call by the meter's rule."""
    from inquest.cost import call_price

    calls: Counter[str] = Counter()
    cost: dict[str, float] = {}
    for r in records:
        for c in r.get("trajectory") or []:
            calls[str(c["agent"])] += 1
            cost[str(c["agent"])] = cost.get(str(c["agent"]), 0.0) + call_price(r, c)
    four = sum(all(any(p.endswith("/" + f) for p in _main_reads(r)) for f in FOUR) for r in records)
    sent = {a: sum(any(c.get("agent") == a for c in r.get("trajectory") or []) for r in records) for a in ERRAND}
    pre = {a: sum(bool(_preread(r, a, k)) for r in records)
           for a, k in zip(ERRAND, ("history", "metric"))}
    return {"runs": len(records), "four": four, "calls": dict(calls), "cost": {k: round(v, 4) for k, v in cost.items()},
            "total_calls": sum(calls.values()), "total_cost": round(sum(cost.values()), 4),
            "errand_calls": sum(calls[a] for a in ERRAND), "errand_cost": round(sum(cost.get(a, 0.0) for a in ERRAND), 4),
            "sent": sent, "preread": pre}


def errand_lines(spec: str, root: Path | None = None) -> list[str]:
    from inquest.regression import _runs

    e = errand(_runs(str(root / spec) if root is not None else spec))
    share = e["errand_calls"] / e["total_calls"] if e["total_calls"] else 0.0
    spend = e["errand_cost"] / e["total_cost"] if e["total_cost"] else 0.0
    lines = [f"{spec}: {e['runs']} scored runs; the main agent read {', '.join(FOUR)} in {e['four']} of {e['runs']}",
             "  model calls by agent: " + ", ".join(f"{k} {v}" for k, v in sorted(e["calls"].items())),
             "  spend by agent: " + ", ".join(f"{k} ${v:.4f}" for k, v in sorted(e["cost"].items())),
             f"  the errand ({', '.join(ERRAND)}): {e['errand_calls']} of {e['total_calls']} calls ({share:.0%}), "
             f"${e['errand_cost']:.4f} of ${e['total_cost']:.4f} ({spend:.0%})"]
    for a in ERRAND:
        if e["sent"][a]:
            lines.append(f"  {a} ran in {e['sent'][a]} runs; the main agent had read its files first in "
                         f"{e['preread'][a]}")
    return lines


# -- "deploy correlation", scored offline --


def nearest(bundle: Mapping[str, str], hours: int = 6) -> tuple[dict[str, Any] | None, str | None]:
    """The deploy or change nearest before the first metric move, within HOURS before the
    incident opened, and when the first move was."""
    from inquest.port import metrics_facts
    from inquest.tools import _opened_at

    opened = _ts(_opened_at(bundle))
    moves = [json.loads(e["text"]).get("moved_at") for e in metrics_facts(bundle)]
    moves = [m for m in moves if m]
    first = min(moves, key=_ts) if moves else None
    rows = [{**d, "kind": "deploy"} for d in json.loads(bundle.get("deploys.json", "[]"))] + \
        [{**c, "kind": "change"} for c in json.loads(bundle.get("changes.json", "[]"))]
    until = _ts(first) if first else opened
    near = [x for x in rows if opened - timedelta(hours=hours) <= _ts(x["at"]) <= until]
    return (max(near, key=lambda x: _ts(x["at"])) if near else None), first


def probe(hours: int = 6) -> list[tuple[str, str, str]]:
    """Per incident: what the nearest row is to the label (its evidence, its red
    herring, a row that is not an anchor, or nothing in the window)."""
    from inquest.fixtures import incident_ids, load_bundle, load_label

    out = []
    for inc in incident_ids():
        row, _ = nearest(load_bundle(inc), hours)
        label = load_label(inc)
        if row is None:
            out.append((inc, "nothing in the window", ""))
            continue
        text = json.dumps(row)
        what = f"{row['kind']} {row.get('service') or row.get('system')} {row.get('version') or row.get('change')}"
        anchors = [a for a in label.get("evidence") or [] if a["file"] in ("deploys.json", "changes.json")]
        herrings = " ".join(label.get("red_herrings") or [])
        if any(a["match"] and a["match"] in text for a in anchors):
            kind = "the label's evidence"
        elif herrings and (str(row.get("version") or "") in herrings and row.get("version")
                           or str(row.get("service") or row.get("system")) in herrings):
            kind = "the label's red herring"
        else:
            kind = "not an anchor"
        out.append((inc, kind, what))
    return out


def probe_lines(hours: int = 6) -> list[str]:
    rows = probe(hours)
    lines = [f"the nearest deploy or change before the first metric move, within {hours} hours before the "
             "incident opened, against the label:"]
    lines += [f"  {inc}: {kind}" + (f" ({what})" if what else "") for inc, kind, what in rows]
    c = Counter(k for _, k, _ in rows)
    lines.append("  " + "; ".join(f"{k} {v}" for k, v in sorted(c.items(), key=lambda kv: -kv[1])))
    return lines


# -- the checklist --


def ledger_counts(path: Path) -> dict[str, Any]:
    rows = yaml.safe_load(path.read_text(encoding="utf-8"))
    verdict = Counter(str(r.get("verdict") or "none") for r in rows)
    by = {d: Counter(str(r.get("verdict") or "none") for r in rows if r["decision"] == d)
          for d in dict.fromkeys(str(r["decision"]) for r in rows)}
    five = Counter(str(r.get("verdict") or "none") for r in rows if r["decision"] in FIVE)
    return {"rows": rows, "verdict": verdict, "by": by, "five": five}


def _counts(c: Counter[str]) -> str:
    return ", ".join(f"{k} {c[k]}" for k in ("override", "tune", "keep", "none") if c[k])


def _answer(item: Mapping[str, Any], root: Path) -> list[str] | None:
    """Inquest's answer to ITEM, or None when a file it reads does not exist yet."""
    from inquest.shape import ShapeAnswers, shape_test

    kind = item["id"]
    for f in item.get("answer_from") or []:
        if not (root / str(f).partition("@")[0]).exists():
            return None
    if kind == "count":
        n = ledger_counts(root / "ledger.yml")
        out = [f"{len(n['rows'])} rows: {_counts(n['verdict'])}",
               f"the five rented decisions: {sum(n['five'].values())} rows, {_counts(n['five'])}"]
        out += [f"  {d}: {_counts(c)}" for d, c in n["by"].items()]
        return out
    if kind == "sort":
        n = ledger_counts(root / "ledger.yml")
        over = [str(r["id"]) for r in n["rows"] if r.get("verdict") == "override"]
        replace = [str(x) for x in item["replace"]]
        stray = [x for x in replace if x not in over]
        if stray:
            return [f"not override rows: {', '.join(stray)}"]
        return [f"{len(over) - len(replace)} of {len(over)} overrides wrap the harness: its mechanism runs under "
                "Inquest's code (a middleware on its lists, a parameter, a scoped registration)",
                f"{len(replace)} replace it: Inquest's code does the job ({', '.join(replace)})"]
    if kind == "errand":
        return [line.strip() for line in errand_lines(str(item["answer_from"][0]), root)]
    if kind == "parts":
        out = []
        for p in item["parts"]:
            a = ShapeAnswers(task=str(p["part"]), steps_known=bool(p["steps_known"]),
                             bounded_step=bool(p["bounded_step"]), reading_grows=bool(p["reading_grows"]), oracle="")
            out.append(f"{p['part']}: {shape_test(a).value}")
        return out
    if kind == "facts":
        return [line.strip() for line in probe_lines(int(item.get("window_hours", 6)))]
    if kind == "variable":
        from dataclasses import asdict

        from inquest.diff import ARMS, _value

        def same(v: Any) -> Any:
            # A build function by what it is and what it closes over; a value by its fingerprint.
            if callable(v) and hasattr(v, "__qualname__"):
                return (v.__qualname__, [same(c.cell_contents) for c in v.__closure__ or ()])
            return _value(v)

        g, p = asdict(ARMS["graph"]), asdict(ARMS["ported"])
        moved = sorted(k for k in g if k not in ("name", "overrides") and same(g[k]) != same(p[k]))
        keys = sorted(k for k in set(g["overrides"]) | set(p["overrides"])
                      if same(g["overrides"].get(k)) != same(p["overrides"].get(k)))
        return [f"graph -> ported: overrides that differ: {', '.join(keys) or 'none'}; other fields that differ: "
                f"{', '.join(moved) or 'none'}", f"the graph arm is still in the code: {'graph' in ARMS}"]
    if kind == "instruments":
        from inquest.authority_drill import as_expected

        lines = (root / str(item["answer_from"][0])).read_text(encoding="utf-8").splitlines()
        heads = [x for x in lines if x.endswith((": PASS", ": FAIL"))]
        return [f"declared before any run: clause 3's direction, {DIRECTION}; the path links read what was gathered",
                f"the port drill: {len(heads)} cases, as built: {as_expected(lines)}"]
    if kind == "measure":
        text = (root / str(item["answer_from"][0])).read_text(encoding="utf-8").splitlines()
        return [x for x in text if x.startswith("decision: ")] or ["the decision file holds no decision"]
    if kind == "remainder":
        n = ledger_counts(root / "ledger.yml")
        rest = [p["part"] for p in next(i for i in load()["items"] if i["id"] == "parts")["parts"]
                if not p["steps_known"]]
        v = n["verdict"]
        return [f"still rented: {v['keep']} keep, {v['tune']} tune and {v['none']} no-verdict rows, and the "
                "overrides that wrap the harness",
                f"the open-ended parts the deep agent keeps: {', '.join(rest)}",
                f"what asks again: {item['revisit']}"]
    return [f"unknown item {kind}"]


def load(path: Path = CHECKLIST) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data


def checklist_lines(path: Path = CHECKLIST, root: Path = ROOT) -> tuple[list[str], bool]:
    data = load(path)
    lines = [f"the exit ramp checklist ({path.name}), answered for Inquest from committed files"]
    ok = True
    for n, item in enumerate(data["items"], 1):
        lines.append(f"{n}. {item['ask']}")
        got = _answer(item, root)
        if got is None:
            ok = False
            lines.append(f"   not answered: {', '.join(map(str, item.get('answer_from') or []))} not written yet")
        else:
            lines += [f"   {x}" for x in got]
    return lines, ok


# -- the decision --


def _clauses(out: Sequence[str]) -> dict[str, bool]:
    return {line.strip()[len("clause "):].split(":")[0]: line.strip().endswith("PASS")
            for line in out if line.strip().startswith("clause ") and line.strip()[7:8].isdigit()
            and ": " in line and not line.strip().startswith(("clause 1,", "clause 2,", "clause 3,"))}


def reading(delta: float, effect: float | None) -> str:
    """Clause 3's reading of one median in the declared direction: inside, low (outside,
    fewer: the declared effect), high (outside, more: it holds the port), unresolvable."""
    if effect is None:
        return "unresolvable"
    return "inside" if abs(delta) <= effect else "low" if delta < 0 else "high"


def clause3(set_path: Path, spec: str, root: Path = Path(".")) -> list[tuple[str, str, float, float | None, str]]:
    """Clause 3's rows for SPEC, read in the declared direction: (grade, field, delta,
    effect, reading), reading one of inside, low (outside, fewer), high (outside, more),
    unresolvable."""
    from inquest.regression import JUDGED, _key, _runs, load

    rs = load(set_path)
    cand = _runs(spec)
    base = [r for b in rs.built_from for r in _runs(str(root / str(b["file"])) + (f"@{b['arm']}" if b.get("arm") else ""))]
    out = []
    for key in sorted({_key(r["incident"]) for r in cand}):
        incs = {r["incident"] for r in cand if _key(r["incident"]) == key}
        a = [r for r in base if r["incident"] in incs]
        b = [r for r in cand if r["incident"] in incs]
        for name in JUDGED:
            ma = statistics.median(r[name] for r in a) if a else 0.0
            mb = statistics.median(r[name] for r in b)
            delta = round((mb - ma) / ma, 2) if ma else 0.0
            effect = rs.effects.get(key, {}).get(name)
            out.append((key, name, delta, effect, reading(delta, effect)))
    return out


def per_grade(specs: Mapping[str, str]) -> list[str]:
    """R5: per grade, correct, median calls, input tokens and cost, per side."""
    from inquest.diff import grade_of
    from inquest.regression import _runs

    lines = ["R5, per grade (INC-013 apart): correct of runs; median model calls, input tokens, cost a run"]
    sides = {k: _runs(v) for k, v in specs.items()}
    for g in ("easy", "medium", "hard", "INC-013"):
        lines.append(f"  {g}:")
        for side, rs in sides.items():
            xs = [r for r in rs if (r["incident"] == "INC-013") == (g == "INC-013")
                  and (g == "INC-013" or grade_of(r["incident"]) == g)]
            if not xs:
                continue
            lines.append(f"    {side:<12}{sum(bool(r['correct']) for r in xs)} of {len(xs)}; "
                         f"{statistics.median(r['model_calls'] for r in xs):g} calls, "
                         f"{statistics.median(r['input_tokens'] for r in xs):,.0f} tokens, "
                         f"${statistics.median(r['cost_usd'] for r in xs):.4f}")
    return lines


def _shape(rs: Sequence[Mapping[str, Any]]) -> str:
    agents = [len({c["agent"] for c in r.get("trajectory") or []}) for r in rs]
    tasks = [sum(len(c.get("tasks") or []) for c in r.get("trajectory") or [] if c.get("agent") == "main")
             for r in rs]
    return f"median agents a run {statistics.median(agents):g}, task calls {statistics.median(tasks):g}"


def decide(drill: Path, scorecard: str, control: str, port: str, *, set_path: Path = ROOT / "regression.yml",
           timelines_control: Path | None = None, timelines_port: Path | None = None,
           ceiling: float | None = None) -> tuple[list[str], str]:
    """The rule on the port drill's file, scorecard 3, the control and the ported run."""
    from inquest.authority_drill import as_expected
    from inquest.records import read
    from inquest.regression import _runs, check_lines, load
    from inquest.upgrade import down_flips

    rs = load(set_path)
    lines = [f"port decision: drill {drill.as_posix()}, scorecard 3 {scorecard}, control {control}, port {port}",
             f"rule (fixed before any run): {RULE}",
             f"clause 3's direction (declared before any run): {DIRECTION}; outside on the low side is the "
             "declared effect and does not hold the port, outside on the high side holds it"]
    fail: list[str] = []
    drilled = drill.is_file() and as_expected(drill.read_text(encoding="utf-8").splitlines())
    lines.append(f"R0, the port drill as built: {'PASS' if drilled else 'FAIL'}")
    if not drilled:
        fail.append("R0")
    every = {s: [r for r in read(Path(s.partition("@")[0])) if "model" in r and r.get("arm") == s.partition("@")[2]]
             for s in (control, port)}
    total = sum(len(v) for v in every.values())
    verdicts: dict[str, dict[str, bool]] = {}
    for side, spec, tl in (("control", control, timelines_control), ("port", port, timelines_port)):
        share = ceiling * len(every[spec]) / total if ceiling and total else None
        out, _ = check_lines(rs, [spec], ceiling=share, timelines=tl, set_path=set_path.name)
        verdicts[side] = _clauses(out)
        lines.append(f"the {side} against the set: {out[-1]}")
        lines += [f"  {line.strip()}" for line in out if line.startswith("candidate: ")
                  or line.strip().startswith(("failing: ", "clause 1: ", "clause 2: ", "clause 3: "))]
    s3, ctl, prt = _runs(scorecard), _runs(control), _runs(port)
    ctl_down = down_flips(s3, ctl)
    r1 = verdicts["control"].get("1", False) and verdicts["control"].get("2", False) and not ctl_down
    lines.append(f"R1, the control: clauses 1 and 2 {'pass' if verdicts['control'].get('1') and verdicts['control'].get('2') else 'do not pass'}; "
                 f"down flips scorecard 3 -> control: {', '.join(ctl_down) or 'none'}: {'PASS' if r1 else 'FAIL'}")
    r2 = verdicts["port"].get("1", False) and verdicts["port"].get("2", False)
    lines.append(f"R2, the port: clauses 1 and 2: {'PASS' if r2 else 'FAIL'}")
    if not r2:
        fail.append("R2")
    down = down_flips([*s3, *ctl], prt)
    lines.append(f"R3, down flips (right in every scorecard 3 and control repeat, wrong in every ported "
                 f"repeat): {', '.join(down) or 'none'}: {'FAIL' if down else 'PASS'}")
    up = down_flips([{**r, "correct": not r["correct"]} for r in [*s3, *ctl]],
                    [{**r, "correct": not r["correct"]} for r in prt])
    lines.append(f"  up flips (wrong in every scorecard 3 and control repeat, right in every ported repeat), "
                 f"printed, not required: {', '.join(up) or 'none'}")
    if down:
        fail.append("R3")
    rows = clause3(set_path, port)
    lines.append("R4, clause 3 in the declared direction (grade, field, delta, effect, reading):")
    lines += [f"  {k:<8}{n:<14}{d:+.2f}  effect {'none' if e is None else f'{e:.2f}'}  {got}"
              for k, n, d, e, got in rows]
    high = [f"{k} {n}" for k, n, _, _, got in rows if got == "high"]
    lines.append(f"  R4: {'FAIL, outside on the high side on ' + ', '.join(high) if high else 'PASS'}")
    if high:
        fail.append("R4")
    lines += per_grade({"scorecard 3": scorecard, "control": control, "port": port})
    lines.append("R5, the errand and the run's shape:")
    for name, spec, xs in (("scorecard 3", scorecard, s3), ("control", control, ctl), ("port", port, prt)):
        lines += [f"  {name}: {x.strip()}" for x in errand_lines(spec)[2:4]] + [f"  {name}: {_shape(xs)}"]
    if not r1:
        lines.append("decision: NO VERDICT: the control fails, so scorecard 3 no longer describes the graph build "
                     "and the port is compared with nothing it can trust; Inquest keeps the graph build")
        return lines, "no verdict"
    if fail:
        lines.append(f"decision: HOLD ({', '.join(fail)}): Inquest keeps the graph build, and this file says why")
        return lines, "hold"
    lines.append("decision: SHIP: the ported graph becomes Inquest's build; the graph arm stays runnable")
    return lines, "ship"


# -- the commands --


def _emit(lines: Sequence[str], out: str | None) -> None:
    import sys

    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text, encoding="utf-8", newline="\n")


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="inquest exit-ramp")
    sub = ap.add_subparsers(dest="cmd")
    d = sub.add_parser("decide", help="the port's decision, offline")
    d.add_argument("--drill", required=True)
    d.add_argument("--scorecard", required=True, help="scorecard 3's run file, FILE@ARM")
    d.add_argument("--control", required=True)
    d.add_argument("--port", required=True)
    d.add_argument("--timelines-control", default=None)
    d.add_argument("--timelines-port", default=None)
    d.add_argument("--ceiling", type=float, default=None)
    d.add_argument("--out", default=None)
    e = sub.add_parser("errand", help="the fixed errand in run files, offline")
    e.add_argument("files", nargs="+", help="FILE@ARM")
    e.add_argument("--out", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "decide":
        lines, verdict = decide(Path(args.drill), args.scorecard, args.control, args.port,
                                timelines_control=Path(args.timelines_control) if args.timelines_control else None,
                                timelines_port=Path(args.timelines_port) if args.timelines_port else None,
                                ceiling=args.ceiling)
        _emit(lines, args.out)
        return 0
    if args.cmd == "errand":
        _emit([x for f in args.files for x in errand_lines(f)] + probe_lines(), args.out)
        return 0
    lines, ok = checklist_lines()
    _emit(lines, args.out)
    return 0 if ok else 1


__all__ = ["CHECKLIST", "DIRECTION", "RULE", "checklist_lines", "clause3", "decide", "errand", "errand_lines",
           "main", "nearest", "probe", "probe_lines", "reading"]
