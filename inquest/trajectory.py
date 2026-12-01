"""Chapter 18: the trajectory scorecard. A run's path scored against its label one link
at a time, from the run record and the incident's own files, with no model call.

- `chain`: five links in order, planned, read, seen, cited, correct, each `pass`,
  `fail` or `n/a`, with the model call (the trajectory's index) where it was met. A
  label with two anchors passes a link only when both do.
- `first_break`: the first link that failed; `none` when every scorable link passed.
- `join_timeline`: where Chapter 17's timeline exists, the model call the evidence was
  first seen at, matched to the timeline's model event by order within the agent and
  checked by its tokens: its time, its `task` call, and the dollars before and after.
- `card_lines`: the card over run files, per incident and grade, with n.

The plan Inquest makes is its first dispatch: it writes no todo list (Chapter 7), and
the trajectory keeps each `task` description to its first 200 characters, so `planned`
says how many descriptions were clipped. Seen is not read: a file can be read without
its labelled line (a page elsewhere, a `grep` that only named the file).
"""

from __future__ import annotations

import fnmatch
import json
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

LINKS = ("planned", "read", "seen", "cited", "correct")
MODEL = "claude-haiku-5-5"
# deepagents' read_file page when the call names none (offset 0, 100 lines).
PAGE = (0, 100)
# Chapter 2's search_logs returns at most this many matching lines by default.
SEARCH_LIMIT = 40
# How each link is met, printed with the card.
RULES = (
    "planned: the main agent's first turn with task calls names every anchor's file or service in a "
    "description (kept to 200 characters; n/a when the run never delegated or its task calls were not recorded)",
    "read: Chapter 7's reach rule, per anchor file",
    "seen: the anchor's line came back: a read_file page covering it, a grep in content mode or a "
    "search_logs hit within its limit; a default-mode grep that matched is pointed, not seen; "
    "deploy, change and metric anchors whose line no call returned fall back to Chapter 7's weaker "
    "rule (the owning subagent ran), counted as weak",
    "cited, correct: the oracle's cites_evidence and correct, as recorded",
)
# The Exit Ramp: how a link reads what the graph's plain nodes gathered (printed with
# the card only when a record holds a `graph.gathered`).
GATHERED_RULE = (
    "gathered: an anchor whose file the graph's plain nodes handed to the main agent's first "
    "message is planned (by code) and read at call 1; it is seen when a gathered line is the "
    "anchor's line; a metric anchor whose summary does not print the line falls back to the weak "
    "rule with the metrics node as its owner"
)


@dataclass(frozen=True)
class Link:
    """One link of the chain: its state (pass, fail or n/a), the trajectory index of the
    model call where it was met (None when it was not), and a note."""

    name: str
    state: str
    call: int | None = None
    note: str = ""


# -- the bundle --

_LINES: dict[tuple[str, str], list[str]] = {}


def bundle_lines(incident: str, path: str, tenant: str = "halyard") -> list[str]:
    """The lines of PATH in INCIDENT's bundle (cached)."""
    from inquest.fixtures import load_bundle

    key = (f"{tenant}/{incident}", path)
    if key not in _LINES:
        _LINES[key] = load_bundle(incident, tenant=tenant).get(path, "").splitlines()
    return _LINES[key]


def anchor_rows(lines: Sequence[str], match: str) -> list[int]:
    """The 0-based indexes of the lines that hold the anchor."""
    return [i for i, line in enumerate(lines) if match in line]


def _searched(path: str, args: Mapping[str, Any]) -> bool:
    """Does a grep with ARGS search the bundle file PATH (its path argument is the
    file, a directory above it, or the root; its glob, if any, matches the name)?"""
    where = str(args.get("path") or "/").rstrip("/")
    full = f"/incident/{path}"
    covers = where in ("", "/") or full == where or full.startswith(where + "/") or path == where
    pattern = args.get("glob")
    return covers and (not pattern or fnmatch.fnmatch(path.rsplit("/", 1)[-1], str(pattern))
                       or fnmatch.fnmatch(full, str(pattern)))


def sighting(record: Mapping[str, Any], anchor: Mapping[str, Any],
             lines: Sequence[str]) -> tuple[str, int | None]:
    """Whether the anchor's line came back to the model, and at which call: `seen`,
    `pointed` (a default-mode grep matched it and returned the file name only), `no`,
    or `absent` (the bundle holds no such line)."""
    path, match = str(anchor["file"]), str(anchor["match"])
    rows = anchor_rows(lines, match)
    if not rows:
        return "absent", None
    pointed: int | None = None
    for i, call in enumerate(record.get("trajectory") or []):
        for r in call.get("reads") or []:
            tool, args = r.get("tool"), r.get("args") or {}
            if tool == "read_file" and str(args.get("file_path", "")).endswith(
                    "/" + path):
                start = int(args.get("offset") or PAGE[0])
                size = int(args.get("limit") or PAGE[1])
                if any(start <= j < start + size for j in rows):
                    return "seen", i
            elif tool == "grep" and _searched(path, args):
                pattern = str(args.get("pattern") or "")
                if pattern and any(pattern in lines[j] for j in rows):
                    mode = str(args.get("output_mode") or "files_with_matches")
                    if mode == "content":
                        return "seen", i
                    pointed = i if pointed is None else pointed
            elif tool == "search_logs" and path == f"logs/{args.get('service')}.log":
                pattern = str(args.get("pattern") or "").lower()
                hits = [j for j, line in enumerate(lines)
                        if pattern and pattern in line.lower()]
                limit = int(args.get("limit") or SEARCH_LIMIT)
                if any(j in hits[:limit] for j in rows):
                    return "seen", i
    return ("pointed", pointed) if pointed is not None else ("no", None)


def _weak(record: Mapping[str, Any], path: str) -> int | None:
    """Chapter 7's weaker rule for a deploy, change or metric anchor: the first call of
    the subagent that owns it (its tools' arguments are not recorded)."""
    from inquest.plan import MAIN, source_route

    owner = source_route(path)
    if owner == MAIN:
        return None
    return next((i for i, c in enumerate(record.get("trajectory") or []) if c.get("agent") == owner), None)


def _reached(record: Mapping[str, Any], path: str) -> int | None:
    """Chapter 7's reach rule, with the first call that met it."""
    from inquest.plan import _source_reached

    calls = list(record.get("trajectory") or [])
    if not _source_reached(record, path):
        return None
    for i in range(len(calls)):
        if _source_reached({**record, "trajectory": calls[: i + 1]}, path):
            return i
    return None


def dispatch(record: Mapping[str, Any]) -> tuple[int | None, list[dict[str, Any]]]:
    """The plan Inquest makes: the main agent's first turn with task calls, and its
    calls. (None, []) when the run never delegated."""
    for i, c in enumerate(record.get("trajectory") or []):
        if c.get("agent") == "main" and c.get("tasks"):
            return i, list(c["tasks"])
    return None, []


def _names(description: str, path: str) -> bool:
    from inquest.plan import _norm, source_keys

    text = _norm(description)
    keys = {*source_keys(path), _norm(path.rsplit("/", 1)[-1].rsplit(".", 1)[0])}
    return path in description or any(k and k in text for k in keys)


def gathered_files(record: Mapping[str, Any]) -> set[str]:
    """The Exit Ramp: the bundle files the graph's plain nodes handed over."""
    return {str(e.get("file")) for e in (record.get("graph") or {}).get("gathered") or []}


def gathered_sighting(record: Mapping[str, Any], anchor: Mapping[str, Any],
                      lines: Sequence[str]) -> bool:
    """Whether a line the plain nodes handed over is the anchor's line."""
    rows = anchor_rows(lines, str(anchor["match"]))
    held = {line for e in (record.get("graph") or {}).get("gathered") or []
            if e.get("file") == anchor["file"] for line in str(e.get("text", "")).splitlines()}
    return any(lines[j] in held for j in rows)


def planned(record: Mapping[str, Any], anchors: Sequence[Mapping[str, Any]]) -> Link:
    from inquest.records import TASK_LINE

    calls = list(record.get("trajectory") or [])
    if any("tasks" not in c for c in calls):
        return Link("planned", "n/a", None, "task calls not recorded")
    # The Exit Ramp: an anchor the graph gathered was planned by code, not by a dispatch.
    got = gathered_files(record)
    left = [a for a in anchors if str(a["file"]) not in got]
    at, tasks = dispatch(record)
    if not left and anchors:
        return Link("planned", "pass", at, "gathered by the graph")
    if at is None:
        return Link("planned", "n/a", None, "never delegated")
    clipped = sum(len(str(t.get("description", ""))) >= TASK_LINE for t in tasks)
    ok = all(any(_names(str(t.get("description", "")), str(a["file"])) for t in tasks) for a in left)
    note = f"{clipped} of {len(tasks)} descriptions clipped" if clipped else ""
    return Link("planned", "pass" if ok else "fail", at, note)


def chain(record: Mapping[str, Any], label: Mapping[str, Any]) -> list[Link]:
    """The evidence chain of one run against its label."""
    anchors = [a for a in label.get("evidence") or []]
    tenant = str(record.get("tenant", "halyard"))
    incident = str(record["incident"])
    calls = list(record.get("trajectory") or [])
    last = len(calls) - 1 if calls else None
    links = [planned(record, anchors)]
    got = gathered_files(record)
    reached = [0 if str(a["file"]) in got else _reached(record, str(a["file"])) for a in anchors]
    met = [r for r in reached if r is not None]
    links.append(Link("read", "pass" if len(met) == len(reached) else "fail",
                      max(met, default=None)))
    if not any(r.get("args") for c in calls for r in c.get("reads") or []):
        links.append(Link("seen", "n/a", None, "read arguments not recorded"))
    else:
        states: list[tuple[str, int | None]] = []
        for a in anchors:
            path = str(a["file"])
            lines = bundle_lines(incident, path, tenant)
            if path in got and gathered_sighting(record, a, lines):
                states.append(("seen", 0))
                continue
            s, at = sighting(record, a, lines)
            if s in ("no", "pointed") and not path.startswith("logs/"):
                weak = _weak(record, path)
                if weak is None and path in got and path.startswith("metrics/"):
                    weak = 0  # the Exit Ramp: the metrics node ran
                if weak is not None:
                    s, at = "weak", weak
            states.append((s, at))
        ok = all(s in ("seen", "weak") for s, _ in states)
        kinds = Counter(s for s, _ in states)
        note = ", ".join(f"{k} {v}" for k, v in sorted(kinds.items()) if k != "seen")
        calls_met = [at for s, at in states if at is not None and s in ("seen", "weak")]
        links.append(Link("seen", "pass" if ok else "fail",
                          max(calls_met, default=None) if ok else None, note))
    cited = "pass" if record.get("cites_evidence") else "fail"
    links.append(Link("cited", cited, last))
    links.append(Link("correct", "pass" if record.get("correct") else "fail", last))
    return links


def first_break(links: Sequence[Link]) -> str:
    """The first link that failed, `none` when none did (n/a links are skipped)."""
    return next((link.name for link in links if link.state == "fail"), "none")


def seen_miss(links: Sequence[Link]) -> bool:
    """A wrong answer whose run had already seen the labelled line: every link up to
    seen passed (planned may be n/a) and correct failed."""
    by = {link.name: link.state for link in links}
    return (by["correct"] == "fail" and by["read"] == "pass"
            and by["seen"] == "pass" and by["planned"] != "fail")


# -- which records score --


def scorable(records: Iterable[Mapping[str, Any]], model: str = MODEL) -> list[dict[str, Any]]:
    """Run records the card scores: MODEL's, Halyard's, finished, not warm-ups or
    killed attempts, with a trajectory, on an incident with a label."""
    from inquest.fixtures import LABELS
    from inquest.records import WARMUP

    out = []
    for r in records:
        if "model" not in r or r.get("model") != model or r.get("error"):
            continue
        if r.get("arm") == WARMUP or int(r.get("repeat", 1)) == 0:
            continue
        if r.get("tenant", "halyard") != "halyard" or not r.get("trajectory"):
            continue
        if not (LABELS / "halyard" / f"{str(r['incident']).rpartition('/')[2]}.yml").is_file():
            continue
        if "/" in str(r["incident"]):
            continue  # a payload tree's copy is not a scored incident
        out.append(dict(r))
    return out


def _label(incident: str) -> dict[str, Any]:
    from inquest.fixtures import load_label

    return load_label(incident)


# -- the timeline join --


def join_timeline(record: Mapping[str, Any], at: int | None, events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The model call AT (a trajectory index) on the run's timeline: matched by its
    order within its agent across the timeline's attempts, checked by its tokens, with
    the dollars the run spent up to and including it and after it. `ok` is False when the timeline's ended model calls
    do not match the record's, call for call (Chapter 17's R3), or AT is None."""
    calls = list(record.get("trajectory") or [])
    # Every attempt's finished calls, in order: a resumed record is joined to its killed
    # attempt's, and a killed call has no end.
    ended = [e for e in events if e.get("kind") == "model" and e.get("status") in ("ended", "error")]
    by_agent: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for e in ended:
        by_agent[str(e.get("agent") or "main")].append(e)
    seen: Counter[str] = Counter()
    matched: list[Mapping[str, Any] | None] = []
    for c in calls:
        # The timeline names a rubric grader's call by its caller (main), and flags it.
        agent = "main" if c.get("agent") == "rubric_grader" else str(c.get("agent") or "main")
        k = seen[agent]
        seen[agent] += 1
        hit_k = by_agent[agent][k] if k < len(by_agent[agent]) else None
        tokens = (hit_k or {}).get("tokens") or {}
        same = hit_k is not None and int(tokens.get("in", -1)) == int(c.get("input_tokens", -2)) \
            and int(tokens.get("out", -1)) == int(c.get("output_tokens", -2))
        matched.append(hit_k if same else None)
    ok = len(ended) == len(calls) and all(m is not None for m in matched)
    out: dict[str, Any] = {"ok": ok, "calls": len(calls), "events": len(ended)}
    if not ok or at is None:
        out["ok"] = ok and at is not None
        return out
    hit = matched[at]
    assert hit is not None
    usd = [float(m.get("usd") or 0.0) for m in matched if m is not None]
    before = sum(usd[: at + 1])
    out.update(t=float(hit.get("t") or 0.0), task=hit.get("task"), agent=hit.get("agent"),
               before_usd=round(before, 6), after_usd=round(sum(usd) - before, 6),
               calls_after=len(calls) - at - 1)
    return out


# -- the card --


def _pct(a: int, b: int) -> str:
    return f"{a} of {b}" + (f" ({100 * a / b:.1f}%)" if b else "")


def _killed_by_thread(records: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(r.get("thread_id")): dict(r) for r in records
            if str(r.get("error") or "").startswith("Killed") and r.get("thread_id")}


def resumed_record(record: Mapping[str, Any], killed: Mapping[str, Any] | None) -> dict[str, Any]:
    """A resumed run as one record: the killed attempt's trajectory, then the resumed
    attempt's (a resumed record holds attempt 2 only)."""
    if killed is None:
        return dict(record)
    return {**record, "trajectory": [*(killed.get("trajectory") or []), *(record.get("trajectory") or [])]}


def is_resumed(record: Mapping[str, Any]) -> bool:
    return (record.get("resume") or {}).get("carried") is not None


def _grade(incident: str) -> str:
    return str(_label(incident).get("grade"))


def _block(rows: Sequence[tuple[Mapping[str, Any], list[Link]]], title: str) -> list[str]:
    lines = [f"== {title}: {len(rows)} runs"]
    if not rows:
        return lines
    right = [x for x in rows if x[0].get("correct")]
    wrong = [x for x in rows if not x[0].get("correct")]
    lines.append(f"right {len(right)}, wrong {len(wrong)}")
    lines.append("first break      right  wrong")
    for name in ("none", *LINKS):
        a = sum(1 for _, ls in right if first_break(ls) == name)
        b = sum(1 for _, ls in wrong if first_break(ls) == name)
        if a or b:
            lines.append(f"  {name:<14}{a:>6} {b:>6}")
    lines.append("link             pass   fail    n/a")
    for i, name in enumerate(LINKS):
        c = Counter(ls[i].state for _, ls in rows)
        lines.append(f"  {name:<14}{c['pass']:>6} {c['fail']:>6} {c['n/a']:>6}")
    planned_wrong = [ls for _, ls in wrong if ls[0].state != "n/a"]
    held = [ls for ls in planned_wrong if all(ls[i].state == "pass" for i in range(3))]
    lines.append(f"wrong runs with a recorded plan: {len(planned_wrong)}; planned, read and seen all pass on "
                 + _pct(len(held), len(planned_wrong)))
    lines.append("seen misses (wrong, the labelled line seen, plan not failed): "
                 + _pct(sum(seen_miss(ls) for _, ls in wrong), len(wrong)) + " of wrong runs")
    pointed = sum(1 for _, ls in rows if "pointed" in ls[2].note)
    weak = sum(1 for _, ls in rows if "weak" in ls[2].note)
    clipped = sum(1 for _, ls in rows if ls[0].note.endswith("clipped"))
    lines.append(f"seen by the weaker rule on some anchor: {weak} runs; pointed but not seen: {pointed}; "
                 f"dispatches with a clipped description: {clipped}")
    return lines


def _by_incident(rows: Sequence[tuple[Mapping[str, Any], list[Link]]]) -> list[str]:
    lines = ["by incident: grade, runs, right, then wrong runs by first break"]
    per: dict[str, list[tuple[Mapping[str, Any], list[Link]]]] = defaultdict(list)
    for r, ls in rows:
        per[str(r["incident"])].append((r, ls))
    for inc in sorted(per):
        xs = per[inc]
        breaks = Counter(first_break(ls) for r, ls in xs if not r.get("correct"))
        lines.append(f"  {inc:<10}{_grade(inc):<7}{len(xs):>4}{sum(bool(r.get('correct')) for r, _ in xs):>5}  "
                     + (", ".join(f"{k} {v}" for k, v in sorted(breaks.items(), key=lambda kv: LINKS.index(kv[0])
                                                                 if kv[0] in LINKS else -1)) or "-"))
    return lines


def _confidence(rows: Sequence[tuple[Mapping[str, Any], list[Link]]]) -> list[str]:
    from inquest.oracle import parse_report

    c: Counter[tuple[str, bool]] = Counter()
    for r, _ in rows:
        rep = parse_report(str(r.get("reply") or "")) or {}
        c[(str(rep.get("confidence", "none")).lower(), bool(r.get("correct")))] += 1
    lines = ["the report's confidence against the oracle: confidence, right, wrong"]
    for level in ("high", "medium", "low", "none"):
        if c[(level, True)] or c[(level, False)]:
            lines.append(f"  {level:<8}{c[(level, True)]:>6} {c[(level, False)]:>6}")
    return lines


def _plan_score(rows: Sequence[tuple[Mapping[str, Any], list[Link]]]) -> list[str]:
    from inquest.plan import score_plan

    scored = sum(score_plan(r, _label(str(r["incident"]))) is not None for r, _ in rows)
    with_plan = sum(ls[0].state != "n/a" for _, ls in rows)
    return [f"Chapter 7's plan score (a todo list): {scored} of {len(rows)} runs have one; "
            f"the first dispatch, scored as planned: {with_plan} of {len(rows)}"]


def _rubric(rows: Sequence[tuple[Mapping[str, Any], list[Link]]]) -> list[str]:
    graded = [(r, ls) for r, ls in rows if r.get("rubric")]
    if not graded:
        return []
    lines = ["the rubric grader against the oracle: the grader's last status, right, wrong"]
    c: Counter[tuple[str, bool]] = Counter()
    for r, _ in graded:
        c[(str(r["rubric"].get("status")), bool(r.get("correct")))] += 1
    for status in sorted({s for s, _ in c}):
        lines.append(f"  {status:<24}{c[(status, True)]:>4} {c[(status, False)]:>4}")
    grader = [sum(1 for t in r.get("trajectory") or [] if t.get("agent") == "rubric_grader") for r, _ in graded]
    iters = [len(r["rubric"].get("evaluations") or []) for r, _ in graded]
    lines.append(f"  grader evaluations per run: median {statistics.median(iters):g}, max {max(iters)}; "
                 f"model calls recorded under rubric_grader per run: median {statistics.median(grader):g}, "
                 f"max {max(grader)}")
    sent_back = sum(1 for r, _ in graded if r.get("correct") and any(
        e.get("result") == "needs_revision" for e in r["rubric"].get("evaluations") or []))
    passed_wrong = sum(1 for r, _ in graded if not r.get("correct") and r["rubric"].get("status") == "satisfied")
    lines.append(f"  right runs sent back at least once: {sent_back}; wrong runs it ended satisfied: {passed_wrong}")
    from inquest.records import price

    calls = [statistics.median(r["model_calls"] for r, _ in graded),
             statistics.median(r["input_tokens"] for r, _ in graded)]
    mine = [[t for t in r.get("trajectory") or [] if t.get("agent") == "rubric_grader"] for r, _ in graded]
    tokens = sum(t["input_tokens"] for m in mine for t in m)
    dollars = sum(price({**r, "trajectory": m, "async_tasks": []}) for (r, _), m in zip(graded, mine) if m)
    lines.append(f"  per run: median model calls {calls[0]:g}, input tokens {calls[1]:,.0f}; the grader's share: "
                 f"{sum(grader)} of {sum(r['model_calls'] for r, _ in graded)} calls, {tokens:,} of "
                 f"{sum(r['input_tokens'] for r, _ in graded):,} input tokens, ${dollars:.6f} of "
                 f"${sum(float(r['cost_usd']) for r, _ in graded):.6f}")
    return lines


def _resumed(rows: Sequence[tuple[Mapping[str, Any], list[Link]]], killed: Mapping[str, Mapping[str, Any]],
             incident: str = "INC-018") -> list[str]:
    res = [(r, ls) for r, ls in rows if is_resumed(r) and r["incident"] == incident]
    if not res:
        return []
    lines = [f"resumed runs ({incident}): {len(res)}; each joined to its killed attempt by thread"]
    for r, ls in res:
        alone = chain(r, _label(incident))
        k = killed.get(str(r.get("thread_id")))
        lines.append(f"  {r.get('_file')} {r.get('arm')} r{r.get('repeat')}: joined "
                     + " ".join(f"{link.name}={link.state}" for link in ls)
                     + f"; first dispatch at call {(dispatch(r)[0] or 0) + 1} of {len(r.get('trajectory') or [])}, "
                     f"the killed attempt's {len((k or {}).get('trajectory') or [])} calls before it"
                     + f"; resumed record alone: planned={alone[0].state}, seen={alone[2].state}"
                     + ("" if k is not None else "; no killed record found"))
    plain = [(r, ls) for r, ls in rows if not is_resumed(r) and r["incident"] == incident
             and str(r.get("arm")) in ("durable", "graph", "durable+kill")]
    if plain:
        lines.append(f"uninterrupted {incident} runs of the same builds: {len(plain)}; first break "
                     + ", ".join(f"{k} {v}" for k, v in sorted(Counter(first_break(ls) for _, ls in plain).items())))
    return lines


def _timelines(rows: Sequence[tuple[Mapping[str, Any], list[Link]]], dirs: Sequence[Path]) -> list[str]:
    from inquest.timeline import read as read_timeline
    from inquest.timeline import timeline_path

    out: list[str] = []
    for r, ls in rows:
        thread = str(r.get("thread_id") or "")
        events: list[dict[str, Any]] = []
        for d in dirs:
            events = read_timeline(timeline_path(d, thread))
            if events:
                break
        if not events:
            continue
        seen = ls[2]
        j = join_timeline(r, seen.call if seen.state == "pass" else None, events)
        head = (f"  {r['_file']} {r['incident']} {r.get('arm')} r{r.get('repeat')} "
                f"{'right' if r.get('correct') else 'wrong'}")
        if not j["ok"]:
            out.append(f"{head}: not joined ({j['events']} ended model events, {j['calls']} calls)")
            continue
        out.append(f"{head}: seen at call {seen.call + 1 if seen.call is not None else '-'} of {j['calls']} "
                   f"({j['agent']}, task {str(j['task'] or '-')[:12]}, t={j['t']:.1f}s); "
                   f"${j['before_usd']:.6f} up to it, ${j['after_usd']:.6f} after it in {j['calls_after']} calls")
    if not out:
        return []
    return ["the timeline join (Chapter 17's timelines): where the evidence was first seen, and the spend after it",
            *out]


def expand(specs: Sequence[str]) -> list[str]:
    """FILE, FILE@ARM or a glob (expanded here, so a shell that does not expand one
    still works), as forward-slash paths in sorted order per pattern."""
    import glob as globbing

    out: list[str] = []
    for spec in specs:
        path, at, arm = spec.partition("@")
        found = sorted(globbing.glob(path)) if any(ch in path for ch in "*?[") else [path]
        if not found:
            raise FileNotFoundError(f"no run file matches {path}")
        out += [Path(f).as_posix() + at + arm for f in found]
    return out


def card_lines(files: Sequence[str], timelines: Sequence[str] = (), model: str = MODEL,
               incident: str | None = None) -> list[str]:
    """The trajectory scorecard over FILES (FILE, FILE@ARM as `inquest flips` reads
    them, or a glob). With INCIDENT, every scored run of it, one chain per line, after
    the card. Offline; byte-identical over two runs."""
    from inquest.records import read

    files = expand(files)
    every: list[dict[str, Any]] = []
    per_file: list[tuple[str, list[dict[str, Any]]]] = []
    for spec in files:
        path, _, arm = spec.partition("@")
        rs = [{**r, "_file": path} for r in read(Path(path)) if "model" in r]
        every += rs
        per_file.append((spec, [r for r in rs if not arm or r.get("arm") == arm]))
    killed = _killed_by_thread(every)
    lines = [f"trajectory scorecard: {len(files)} files, {sum(len(rs) for _, rs in per_file)} run records; "
             f"scored: {model}, Halyard, finished runs, warm-ups and killed attempts left out",
             *[f"rule {r}" for r in RULES]]
    if any(gathered_files(r) for _, rs in per_file for r in rs):
        lines.append(f"rule {GATHERED_RULE}")
    rows: list[tuple[dict[str, Any], list[Link]]] = []
    for spec, rs in per_file:
        for r in scorable(rs, model):
            joined = resumed_record(r, killed.get(str(r.get("thread_id")))) if is_resumed(r) else r
            rows.append((joined, chain(joined, _label(str(r["incident"])))))
    read_args = [(r, ls) for r, ls in rows if ls[2].state != "n/a"]
    lines += _block(read_args, "every scored run whose trajectory records read arguments")
    lines += _by_incident(read_args)
    lines += _confidence(read_args)
    lines += _plan_score(read_args)
    lines.append("per file and arm: runs, right; first break of the wrong runs")
    for spec, rs in per_file:
        mine = [(r, ls) for r, ls in rows if r["_file"] == spec.partition("@")[0]
                and (not spec.partition("@")[2] or r.get("arm") == spec.partition("@")[2])]
        for arm in sorted({str(r.get("arm")) for r, _ in mine}):
            xs = [(r, ls) for r, ls in mine if r.get("arm") == arm]
            breaks = Counter(first_break(ls) for r, ls in xs if not r.get("correct"))
            lines.append(f"  {spec.partition('@')[0]} {arm}: {len(xs)}, {sum(bool(r.get('correct')) for r, _ in xs)}"
                         + ("; " + ", ".join(f"{k} {v}" for k, v in sorted(breaks.items())) if breaks else ""))
    graph = [(r, ls) for r, ls in read_args if r.get("arm") == "graph"]
    if graph:
        lines += _block(graph, "the graph arm (the shipped build)")
    lines += _resumed(read_args, killed)
    lines += _rubric(rows)
    lines += _timelines(rows, [Path(t) for t in timelines])
    if incident is not None:
        mine = [(r, ls) for r, ls in rows if r["incident"] == incident]
        lines.append(f"{incident}: {len(mine)} scored runs, one chain each (link=state@model call)")
        for r, ls in mine:
            at, tasks = dispatch(r)
            named = "; ".join(f"{t.get('subagent_type')}: {str(t.get('description', ''))[:60]}" for t in tasks)
            lines.append(f"  {r['_file']} {r.get('arm')} r{r.get('repeat')}: {chain_line(r, ls)}")
            lines.append(f"    first dispatch at call {at + 1 if at is not None else '-'}: {named or 'none'}")
    return lines


def chain_line(record: Mapping[str, Any], links: Sequence[Link]) -> str:
    """One run's chain, for the drill and `--runs`."""
    return (f"{record.get('incident')} {'right' if record.get('correct') else 'wrong'}: "
            + " ".join(f"{link.name}={link.state}" + (f"@{link.call + 1}" if link.call is not None else "")
                       for link in links)
            + f"; first break {first_break(links)}")


def to_json(links: Sequence[Link]) -> list[dict[str, Any]]:
    return [{"name": link.name, "state": link.state, "call": link.call, "note": link.note} for link in links]


# -- ledger reader (Chapter 18's own.run_evaluation, read per build by inspect_defaults) --


def run_evaluation_value(agent: Any) -> str:
    """own.run_evaluation: what scores a run of this build, and against what. Nothing in
    the build reads a label; the scorecard and the regression set read it afterwards."""
    from inquest.regression import INVARIANTS
    from inquest.rubric import grader_of

    inside = "the run's own stop and the report's confidence"
    if grader_of(agent) is not None:
        inside += ", and RubricMiddleware's status"
    return (f"{inside}, none against a label; offline, the trajectory scorecard ({', '.join(LINKS)}, "
            f"against the label) and the regression set's {len(INVARIANTS)} invariants (regression.yml)")


__all__ = ["LINKS", "Link", "card_lines", "chain", "first_break", "join_timeline", "run_evaluation_value",
           "seen_miss", "sighting"]
