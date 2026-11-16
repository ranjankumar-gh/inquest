"""Chapter 9: the tail bill and the async counts, read offline from run records.

The tail bill is what a run spends after its final answer: the model calls its
async subagents make on the server between the answer and their end (or their
reap). No meter in the main agent's process sees it; the record has it because the
measurement harness read every task's calls back from the server, each dated.
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

UNFINISHED = ("pending", "running")


def tail_usd(record: Mapping[str, Any]) -> float:
    return round(float(sum(t.get("after_usd", 0.0) for t in record.get("async_tasks") or [])), 6)


def server_usd(record: Mapping[str, Any]) -> float:
    tasks = record.get("async_tasks") or []
    return round(float(sum(t.get("before_usd", 0.0) + t.get("after_usd", 0.0) for t in tasks)), 6)


def early(record: Mapping[str, Any]) -> bool:
    """The early answer: the run answered while a task it started was unfinished."""
    return any(
        t.get("status_at_answer") in UNFINISHED for t in record.get("async_tasks") or []
    )


def unread(record: Mapping[str, Any]) -> int:
    """Tasks that finished with a result the main agent's model never received."""
    return sum(
        1
        for t in record.get("async_tasks") or []
        if t.get("final_status") == "success" and not t.get("read")
    )


def counts(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """R5's counts over RECORDS (scored, no error)."""
    from inquest.async_server import peak

    tools: Counter[str] = Counter()
    ended: Counter[str] = Counter()
    sup: Counter[str] = Counter()
    tasks = at_answer = pending = 0
    peaks = []
    for r in records:
        tools.update(r.get("tools") or {})
        ts = r.get("async_tasks") or []
        tasks += len(ts)
        at_answer += sum(1 for t in ts if t.get("status_at_answer") in UNFINISHED)
        pending += sum(1 for t in ts if t.get("status_at_answer") == "pending")
        ended.update(t.get("ended_by", "") for t in ts)
        peaks.append(peak(ts))
        s = r.get("supervision") or {}
        for key in ("refused_cap", "refused_budget", "joins"):
            sup[key] += int(s.get(key, 0))
        sup["deadline_cancels"] += len(s.get("deadline_cancels") or [])
        sup["policy_reaps"] += len(s.get("policy_reaps") or [])
    return {
        "runs": len(records),
        "correct": sum(1 for r in records if r.get("correct")),
        "early_answers": sum(1 for r in records if early(r)),
        "tasks": tasks,
        "unfinished_at_answer": at_answer,
        "pending_at_answer": pending,
        "unread_results": sum(unread(r) for r in records),
        "launches": tools.get("start_async_task", 0),
        "checks": tools.get("check_async_task", 0),
        "lists": tools.get("list_async_tasks", 0),
        "updates": tools.get("update_async_task", 0),
        "cancels": tools.get("cancel_async_task", 0),
        "peak_max": max(peaks) if peaks else 0,
        "peak_median": statistics.median(peaks) if peaks else 0,
        "ended_by": dict(ended),
        **dict(sup),
    }


def _med(values: Sequence[float]) -> float:
    return round(statistics.median(values), 4) if values else 0.0


def bill(records: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """The run's cost with the server's calls, the meter's alone, and the tail."""
    from inquest.records import meter_price, price

    full = [price(dict(r)) for r in records]
    meter = [meter_price(dict(r)) for r in records]
    tails = [tail_usd(r) for r in records]
    return {
        "total": round(sum(full), 4),
        "median": _med(full),
        "meter_total": round(sum(meter), 4),
        "meter_median": _med(meter),
        "server_total": round(sum(server_usd(r) for r in records), 4),
        "tail_total": round(sum(tails), 4),
        "tail_median": _med(tails),
        "tail_runs": sum(1 for t in tails if t > 0),
        "tail_max": round(max(tails), 4) if tails else 0.0,
    }


def _groups(records: Sequence[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    from inquest.diff import grade_of

    out: list[tuple[str, list[dict[str, Any]]]] = [("all", list(records))]
    for g in ("easy", "medium", "hard"):
        out.append(
            (g, [r for r in records if r["incident"] != "INC-013" and grade_of(r["incident"]) == g])
        )
    out.append(("INC-013", [r for r in records if r["incident"] == "INC-013"]))
    return [(k, v) for k, v in out if v]


def tail_lines(name: str, records: Sequence[dict[str, Any]]) -> list[str]:
    """One file's tail bill and async counts, overall and per grade."""
    from inquest.records import scored

    ok = [r for r in scored(list(records)) if not r.get("error")]
    out = [f"== {name}: {len(ok)} runs ({len(records) - len(ok)} warm-up or failed left out)"]
    for label, rs in _groups(ok):
        b, c = bill(rs), counts(rs)
        out.append(
            f"[{label}] n={c['runs']} correct {c['correct']}/{c['runs']}; cost ${b['total']:.4f} "
            f"(median ${b['median']:.4f}), meter alone ${b['meter_total']:.4f} "
            f"(median ${b['meter_median']:.4f}), server ${b['server_total']:.4f}"
        )
        if not c["tasks"]:
            out.append("  no async tasks")
            continue
        out.append(
            f"  tail bill ${b['tail_total']:.4f} in {b['tail_runs']} runs (median "
            f"${b['tail_median']:.4f}, largest ${b['tail_max']:.4f}); early answers "
            f"{c['early_answers']}/{c['runs']}; tasks {c['tasks']}, unfinished at the "
            f"answer {c['unfinished_at_answer']} (pending {c['pending_at_answer']}), "
            f"unread results {c['unread_results']}"
        )
        out.append(
            f"  launches {c['launches']}, checks {c['checks']}, lists {c['lists']}, "
            f"updates {c['updates']}, cancels {c['cancels']}; peak in flight (pending or running) max "
            f"{c['peak_max']} (median {c['peak_median']:g})"
        )
        ended = ", ".join(f"{k} {v}" for k, v in sorted(c["ended_by"].items()))
        out.append(
            f"  ended: {ended}; refused by cap {c.get('refused_cap', 0)}, by budget "
            f"{c.get('refused_budget', 0)}; joins {c.get('joins', 0)}; deadline cancels "
            f"{c.get('deadline_cancels', 0)}; policy reaps {c.get('policy_reaps', 0)}"
        )
    return out


def async_line(records: Sequence[Mapping[str, Any]]) -> list[str]:
    """The cost sheet's async lines: per specialist, its tasks' spend before the
    answer and after it (the tail bill)."""
    per: dict[str, dict[str, float]] = {}
    for r in records:
        for t in r.get("async_tasks") or []:
            a = per.setdefault(str(t.get("agent", "")), {"tasks": 0, "calls": 0, "before": 0.0, "after": 0.0})
            a["tasks"] += 1
            a["calls"] += len(t.get("calls") or [])
            a["before"] += float(t.get("before_usd", 0.0))
            a["after"] += float(t.get("after_usd", 0.0))
    return [
        f"  {name} (async): tasks {int(a['tasks'])}, calls {int(a['calls'])}; "
        f"${a['before']:.4f} before the answer, ${a['after']:.4f} after it (the tail "
        f"bill); landed ${a['before'] + a['after']:.4f}"
        for name, a in sorted(per.items())
    ]
