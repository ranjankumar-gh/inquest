"""Chapter 8: what delegation costs, from run records alone (no model).

`census_delegate` reads every committed run file of Chapters 1-7 and prints what
the delegation looked like: whose calls the dollars went to, how warm each
subagent's first call was, the general-purpose subagent, the main agent's calls
to its subagents' own tools, and the double read. `cost_sheet` prices the landed
cost of each subagent per incident: its own calls, the main-agent turn that
dispatched it, the report the main agent carried afterwards (records from this
chapter on), and the main agent's reads of the same evidence after it reported.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from inquest.records import RATES, Rate, _call_cost, plain_rates

MAIN = "main"
GENERAL_PURPOSE = "general-purpose"
CENSUS_MODEL = "claude-haiku-5-5"
# Each kind of evidence, the subagent that owns it, and that subagent's own tools.
OWNER = {
    "log": "log-analyst",
    "history": "deploy-historian",
    "metric": "metrics-reader",
}
OWN_TOOLS = {
    "search_logs": "log",
    "list_deploys": "history",
    "list_changes": "history",
    "query_metrics": "metric",
}
RULE = (
    "rule: a read is of a kind by its tool or path: search_logs or a path under logs/ "
    "is a log, list_deploys, list_changes or deploys.json/changes.json is history, "
    "query_metrics or a path under metrics/ is a metric. A double read is a main-agent "
    "read of a kind after that kind's owner has run in the same run (read arguments "
    "are recorded from Chapter 4 on; before that only the subagent tools count). "
    "A subagent start is a subagent's first call after a main-agent turn that called "
    "task; it is warm when that call read cached tokens."
)


def evidence_kind(tool: str, args: Mapping[str, Any] | None = None) -> str | None:
    """The kind of evidence a tool call reads, by its tool or its path."""
    if tool in OWN_TOOLS:
        return OWN_TOOLS[tool]
    path = str((args or {}).get("file_path") or (args or {}).get("path") or "")
    if "/logs/" in path or path.rstrip("/").endswith("/logs"):
        return "log"
    if "/metrics/" in path or path.rstrip("/").endswith("/metrics"):
        return "metric"
    if path.endswith(("deploys.json", "changes.json")):
        return "history"
    return None


def _rate(record: Mapping[str, Any], rates: Mapping[str, Rate] | None = None) -> Rate:
    return (rates or RATES).get(record["model"], Rate(0.0, 0.0))


def call_price(
    record: Mapping[str, Any], call: Mapping[str, Any], plain: bool = False
) -> float:
    """One trajectory entry priced at the record's model rate (the cost meter's rule)."""
    rate = _rate(record, plain_rates() if plain else None)
    return _call_cost(
        rate,
        call["input_tokens"],
        call["output_tokens"],
        call.get("cache_read", 0),
        call.get("cache_write", 0),
    )


def main_reads(call: Mapping[str, Any]) -> list[tuple[str, str]]:
    """(tool, kind) for every evidence read in one main-agent call: the recorded
    read arguments, plus the subagent tools whose arguments are not recorded."""
    out = []
    for rd in call.get("reads") or []:
        kind = evidence_kind(rd["tool"], rd.get("args") or {})
        if kind:
            out.append((rd["tool"], kind))
    for tool in call.get("tools") or []:
        if tool in OWN_TOOLS and tool != "search_logs":  # search_logs is in reads
            out.append((tool, OWN_TOOLS[tool]))
    return out


@dataclass
class Delegation:
    """One run's delegation, read from its trajectory."""

    starts: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    # (main-call index, owner, kind, tool) for each double read
    double: list[tuple[int, str, str, str]] = field(default_factory=list)
    # (main-call index, subagent type) for each task call
    tasks: list[tuple[int, str]] = field(default_factory=list)
    own_tool_calls: list[str] = field(default_factory=list)


def delegation(record: Mapping[str, Any]) -> Delegation:
    """Subagents run while the main agent waits, so the calls between one main-agent
    call and the next belong to the subagents that call started. Records before
    Chapter 7 keep no task targets; for them a task turn's targets are the
    subagents that ran right after it, each once."""
    calls = list(record.get("trajectory") or [])
    d = Delegation()
    ran: set[str] = set()
    mains = [i for i, c in enumerate(calls) if c["agent"] == MAIN] + [len(calls)]
    for n, i in enumerate(mains[:-1]):
        c = calls[i]
        for tool, kind in main_reads(c):
            if OWNER[kind] in ran:
                d.double.append((i, OWNER[kind], kind, tool))
        d.own_tool_calls += [t for t in c.get("tools") or [] if t in OWN_TOOLS]
        after = calls[i + 1 : mains[n + 1]]
        if "task" in (c.get("tools") or []):
            named = [str(t.get("subagent_type", "")) for t in c.get("tasks") or []]
            if not named:
                named = list(dict.fromkeys(x["agent"] for x in after))
            d.tasks += [(i, s) for s in named]
            for s in dict.fromkeys(named):
                first = next((x for x in after if x["agent"] == s), None)
                if first is not None:
                    d.starts.append((s, first))
        ran |= {x["agent"] for x in after}
    return d


def _pct(part: float, whole: float) -> str:
    return f"{100 * part / whole:.1f}%" if whole else "-"


def _med(values: Sequence[float]) -> str:
    return f"{statistics.median(values):g}" if values else "-"


def _shares(records: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for r in records:
        for c in r.get("trajectory") or []:
            out[c["agent"]] = out.get(c["agent"], 0.0) + call_price(r, c)
    return out


def _census_block(name: str, runs: Sequence[Mapping[str, Any]]) -> list[str]:
    from inquest.agent import SUBAGENTS

    subs = [str(s["name"]) for s in SUBAGENTS]
    lines = [f"== {name}: {len(runs)} runs"]
    shares = _shares(runs)
    total = sum(shares.values())
    lines.append(
        "dollars at cache rates by agent: "
        + ", ".join(
            f"{a} {_pct(v, total)}"
            for a, v in sorted(shares.items(), key=lambda kv: -kv[1])
        )
        + f" (total ${total:.4f})"
    )
    calls = {
        a: [sum(1 for c in r["trajectory"] if c["agent"] == a) for r in runs]
        for a in [MAIN, *subs]
    }
    lines.append(
        "model calls per run, median: "
        + ", ".join(f"{a} {_med(v)}" for a, v in calls.items())
    )
    ds = [delegation(r) for r in runs]
    for s in subs:
        firsts = [c for d in ds for who, c in d.starts if who == s]
        warm = sum(1 for c in firsts if c.get("cache_read", 0) > 0)
        lines.append(
            f"{s} starts: {len(firsts)}; first call warm in {warm} of {len(firsts)}; "
            f"first-call prompt median {_med([c['input_tokens'] for c in firsts])} tokens"
        )
    gp = sum(
        1 for r in runs if any(c["agent"] == GENERAL_PURPOSE for c in r["trajectory"])
    )
    lines.append(f"runs reaching the general-purpose subagent: {gp}")
    own: dict[str, int] = {}
    for d in ds:
        for t in d.own_tool_calls:
            own[t] = own.get(t, 0) + 1
    lines.append(
        f"main-agent calls to a subagent's own tool: {sum(own.values())} in "
        f"{sum(1 for d in ds if d.own_tool_calls)} runs ("
        + ", ".join(f"{t} {n}" for t, n in sorted(own.items(), key=lambda kv: -kv[1]))
        + ")"
    )
    main_tools: dict[str, int] = {}
    for r in runs:
        for c in r["trajectory"]:
            if c["agent"] == MAIN:
                for t in c.get("tools") or []:
                    main_tools[t] = main_tools.get(t, 0) + 1
    lines.append(
        f"main-agent read_file calls {main_tools.get('read_file', 0)}, grep "
        f"{main_tools.get('grep', 0)}, task {main_tools.get('task', 0)}"
    )
    kinds: dict[str, int] = {}
    for d in ds:
        for _, _, kind, _ in d.double:
            kinds[kind] = kinds.get(kind, 0) + 1
    lines.append(
        f"double read: {sum(1 for d in ds if d.double)} of {len(runs)} runs; reads by kind: "
        + ", ".join(f"{k} {kinds.get(k, 0)}" for k in OWNER)
        + f"; runs with a log or metric double read: "
        f"{sum(1 for d in ds if any(k in ('log', 'metric') for _, _, k, _ in d.double))}"
    )
    none = [r for r, d in zip(runs, ds) if not d.tasks]
    some = [r for r, d in zip(runs, ds) if d.tasks]
    if none:
        by_incident: dict[str, int] = {}
        for r in none:
            by_incident[r["incident"]] = by_incident.get(r["incident"], 0) + 1
        top = sorted(by_incident.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        lines.append(
            f"runs with no task call: {len(none)}, correct {sum(r['correct'] for r in none)}, "
            f"median ${_med([r['cost_usd'] for r in none])}; with one: {len(some)}, correct "
            f"{sum(r['correct'] for r in some)}, median ${_med([r['cost_usd'] for r in some])}; "
            f"the no-task runs by incident, top five: "
            + ", ".join(f"{i} {n}" for i, n in top)
        )
    return lines


def _subagent_tools(runs: Sequence[Mapping[str, Any]]) -> list[str]:
    from inquest.agent import SUBAGENTS

    lines = []
    for s in [str(x["name"]) for x in SUBAGENTS]:
        n: dict[str, int] = {}
        for r in runs:
            for c in r["trajectory"]:
                if c["agent"] == s:
                    for t in c.get("tools") or []:
                        n[t] = n.get(t, 0) + 1
        lines.append(
            f"  {s} tool calls: "
            + ", ".join(f"{t} {v}" for t, v in sorted(n.items(), key=lambda kv: -kv[1]))
        )
    return lines


def census_delegate(
    root: Path = Path("."), baseline: str = "runs/ch07/baseline.jsonl"
) -> list[str]:
    """Delegation in every committed run file of Chapters 1-7 (runs/ch0[1-7]/*.jsonl;
    set-aside killed runs are not read), then in BASELINE alone: the build Chapter 8
    inherits."""
    from inquest.records import read, scored

    files = sorted(root.glob("runs/ch0[1-7]/*.jsonl"))
    held = {
        f: [r for r in scored(read(f)) if r.get("model") == CENSUS_MODEL] for f in files
    }
    runs = [r for rs in held.values() for r in rs if r.get("trajectory")]
    traced = sum(1 for rs in held.values() if any(r.get("trajectory") for r in rs))
    lines = [
        (
            f"committed run files read: {len(files)}; {CENSUS_MODEL} runs with a "
            f"trajectory, warm-ups left out: {len(runs)} in {traced} files"
        )
    ]
    lines += _census_block("all of them", runs)
    base = [r for r in scored(read(root / baseline)) if r.get("trajectory")]
    lines += _census_block(baseline, base)
    lines.append(f"subagent tool calls in {baseline}:")
    lines += _subagent_tools(base)
    lines.append(RULE)
    return lines


# ---- the subagent cost sheet --------------------------------------------------


ROOT = Path(__file__).resolve().parents[1]


def chars_per_token(root: Path = ROOT) -> float:
    """Chapter 4's measured characters per provider token, from the context budget
    profile."""
    import yaml

    spec = yaml.safe_load((root / "context_budget.yml").read_text(encoding="utf-8"))
    return float(spec["chars_per_token"])


@dataclass
class Line:
    """One agent's landed cost in one run set, summed over its runs."""

    agent: str
    runs: int = 0
    calls: int = 0
    fresh: int = 0
    cached: int = 0
    written: int = 0
    output: int = 0
    own: float = 0.0
    own_plain: float = 0.0
    preamble: float = 0.0
    preambles: list[int] = field(default_factory=list)
    dispatch: float = 0.0
    carry: float | None = None
    double: float = 0.0
    double_reads: int = 0

    @property
    def landed(self) -> float:
        return self.own + self.dispatch + (self.carry or 0.0) + self.double


def _carry(
    record: Mapping[str, Any], d: Delegation, ratio: float
) -> dict[str, float] | None:
    """The report tokens the main agent carried: each report's characters as tokens,
    re-read at the cache-read rate on every later main-agent call. None for a record
    with no reports field (before this chapter)."""
    if "reports" not in record:
        return None
    reports = record.get("reports")
    rate = _rate(record)
    calls = record.get("trajectory") or []
    main_at = [i for i, c in enumerate(calls) if c["agent"] == MAIN]
    pending = list(d.tasks)
    out: dict[str, float] = {}
    for rep in reports or []:
        s = str(rep.get("subagent_type", ""))
        k = next((n for n, (_, t) in enumerate(pending) if t == s), None)
        if k is None:
            continue
        i, _ = pending.pop(k)
        later = sum(1 for m in main_at if m > i)
        tokens = int(rep.get("chars", 0)) / ratio
        out[s] = out.get(s, 0.0) + tokens * later * rate.input * rate.cache_read_x / 1e6
    return out


def cost_sheet(
    records: Sequence[dict[str, Any]], ratio: float | None = None
) -> dict[str, Line]:
    """The landed cost per agent over RECORDS (warm-ups and failed runs left out).

    A subagent's line: its own calls priced call by call; its preamble (median
    first-call prompt of its starts in the run) re-read at the cache-read rate on
    each of its calls, a part of its own dollars; dispatch, each main-agent call
    that sent it a task, split by the task calls in that turn; carry, from the
    reports field; the double read, each main-agent call that re-read its kind of
    evidence after it was sent, split among the owners re-read in that call (an
    upper bound when the call did other work too). The main agent's line is what
    is left of its own dollars after those three are moved to the subagents."""
    from inquest.records import scored

    ratio = ratio or chars_per_token()
    lines: dict[str, Line] = {}
    for r in scored(list(records)):
        if r.get("error") or not r.get("trajectory"):
            continue
        rate = _rate(r)
        calls = r["trajectory"]
        d = delegation(r)
        seen = {c["agent"] for c in calls}
        for a in seen:
            lines.setdefault(a, Line(a)).runs += 1
        firsts: dict[str, list[int]] = {}
        for s, c in d.starts:
            firsts.setdefault(s, []).append(c["input_tokens"])
        for c in calls:
            ln = lines[c["agent"]]
            ln.calls += 1
            ln.cached += c.get("cache_read", 0)
            ln.written += c.get("cache_write", 0)
            ln.fresh += max(
                c["input_tokens"] - c.get("cache_read", 0) - c.get("cache_write", 0), 0
            )
            ln.output += c["output_tokens"]
            ln.own += call_price(r, c)
            ln.own_plain += call_price(r, c, plain=True)
            if c["agent"] in firsts:
                pre = statistics.median(firsts[c["agent"]])
                ln.preamble += (
                    min(pre, c["input_tokens"]) * rate.input * rate.cache_read_x / 1e6
                )
        for s, ts in firsts.items():
            lines[s].preambles += ts
        moved = 0.0
        for i, c in enumerate(calls):
            named = [s for j, s in d.tasks if j == i]
            for s in named:
                share = call_price(r, c) / len(named)
                lines.setdefault(s, Line(s)).dispatch += share
                moved += share
            owners = sorted({o for j, o, _, _ in d.double if j == i})
            for o in owners:
                share = call_price(r, c) / len(owners)
                lines.setdefault(o, Line(o)).double += share
                moved += share
        for j, o, _, _ in d.double:
            lines.setdefault(o, Line(o)).double_reads += 1
        carry = _carry(r, d, ratio)
        if carry is not None:
            for s, v in carry.items():
                ln = lines.setdefault(s, Line(s))
                ln.carry = (ln.carry or 0.0) + v
                moved += v
        if MAIN in lines:
            lines[MAIN].own -= moved
    return lines


def sheet_lines(
    name: str, records: Sequence[dict[str, Any]], by_grade: bool = True
) -> list[str]:
    """The cost sheet as printed text: every agent over the whole set, then per grade."""
    from inquest.diff import grade_of
    from inquest.records import scored

    ok = [
        r for r in scored(list(records)) if not r.get("error") and r.get("trajectory")
    ]
    out = [f"== {name}: {len(ok)} runs"]
    groups: list[tuple[str, list[dict[str, Any]]]] = [("all", ok)]
    if by_grade:
        for g in ("easy", "medium", "hard"):
            groups.append(
                (
                    g,
                    [
                        r
                        for r in ok
                        if r["incident"] != "INC-013" and grade_of(r["incident"]) == g
                    ],
                )
            )
        groups.append(("INC-013", [r for r in ok if r["incident"] == "INC-013"]))
    for label, rs in groups:
        if not rs:
            continue
        sheet = cost_sheet(rs)
        total = sum(ln.own for ln in sheet.values()) + sum(
            ln.dispatch + (ln.carry or 0.0) + ln.double for ln in sheet.values()
        )
        # Chapter 9: an async arm's subagents ran on the server; their spend is in
        # the record's tasks, not its trajectory.
        server = server_total(rs)
        out.append(
            f"[{label}] {len(rs)} runs, ${total + server:.4f} at cache rates"
            + (f" (${server:.4f} of it on the server)" if server else "")
        )
        for a in sorted(sheet, key=lambda k: (k != MAIN, k)):
            ln = sheet[a]
            pre = (
                f"preamble median {_med(ln.preambles)} tokens, {_pct(ln.preamble, ln.own)} of own"
                if ln.preambles
                else "no starts"
            )
            carry = "not recorded" if ln.carry is None else f"${ln.carry:.4f}"
            if a == MAIN:
                out.append(
                    f"  main: calls {ln.calls}, own ${ln.own:.4f} after the lines moved to subagents"
                )
                continue
            out.append(
                f"  {a}: runs {ln.runs}, calls {ln.calls}, tokens fresh {ln.fresh:,} cached "
                f"{ln.cached:,} written {ln.written:,} output {ln.output:,}; own ${ln.own:.4f} "
                f"(${ln.own_plain:.4f} as plain input), {pre}; dispatch ${ln.dispatch:.4f}; "
                f"carry {carry}; double read ${ln.double:.4f} ({ln.double_reads} reads); "
                f"landed ${ln.landed:.4f}, per run ${ln.landed / max(ln.runs, 1):.5f}"
            )
        out += async_line(rs)
    return out


def server_total(records: Sequence[Mapping[str, Any]]) -> float:
    """Chapter 9: what RECORDS' async tasks spent on the server."""
    from inquest.tail import server_usd

    return round(sum(server_usd(r) for r in records), 6)


def async_line(records: Sequence[Mapping[str, Any]]) -> list[str]:
    from inquest.tail import async_line as lines

    return lines(records)
