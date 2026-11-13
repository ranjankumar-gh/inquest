"""The A/A diff: the same arm run against itself, to measure the noise floor.

The noise floor is Right-Sized AI's term (Chapter 2): the spread you get from running
one configuration against itself. No later diff counts unless its difference is
larger.
"""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any, Callable

from langchain_core.language_models import BaseChatModel

from inquest import budget
from inquest.records import WARMUP, RunRecord, append, read, scored
from inquest.run import run_incident

DEFAULT_INCIDENTS = ("INC-001", "INC-002", "INC-003")
# The incident a batch's warm-up run uses: easy, and it sends the shared front.
WARMUP_INCIDENT = "INC-001"


def run_aa(
    make_model: Callable[[], BaseChatModel],
    model_name: str,
    out: Path,
    incidents: tuple[str, ...] = DEFAULT_INCIDENTS,
    repeats: int = 3,
    retry_calls: bool = True,
    warmup: str | None = WARMUP_INCIDENT,
    budget_path: Path = budget.BUDGET,
) -> list[dict[str, Any]]:
    """Run arms A and A2, identical, over INCIDENTS x REPEATS, appending each run to
    OUT.

    The batch starts with one unscored run on WARMUP, labelled `warmup`, which writes
    the prompt cache's shared front so neither arm's first scored run pays the write;
    it is charged to the budget like any run, and `scored` drops it. Refuses to start
    when the run budget cannot cover the whole batch, so a diff never stops halfway
    with one arm measured and the other not.
    """
    # Reruns of failed runs come out of the reserve.
    planned = len(incidents) * repeats * 2 + (1 if warmup else 0)
    b = budget.load(budget_path)
    left = budget.remaining(budget_path)
    if model_name == b["capped_model"] and left < planned:
        raise budget.BudgetExceeded(f"the A/A diff needs {planned} runs; {left} remain")
    if warmup:
        first = run_incident(
            make_model,
            model_name,
            warmup,
            arm=WARMUP,
            repeat=0,
            retry_calls=retry_calls,
            budget_path=budget_path,
        )
        append(out, first)
        print(f"{warmup} {WARMUP}: calls={first.model_calls} ${first.cost_usd}")
    for incident in incidents:
        for repeat in range(1, repeats + 1):
            for arm in ("A", "A2"):

                def once() -> RunRecord:
                    return run_incident(
                        make_model,
                        model_name,
                        incident,
                        arm=arm,
                        repeat=repeat,
                        retry_calls=retry_calls,
                        budget_path=budget_path,
                    )

                record = once()
                append(out, record)
                # A failed run is excluded from scores. With the retry on, it is
                # rerun once so the cell keeps its repeat; Chapter 1's first A/A reran
                # nothing.
                if record.error and retry_calls:
                    record = once()
                    append(out, record)
                print(
                    f"{incident} {arm} r{repeat}: correct={record.correct} "
                    f"calls={record.model_calls} in={record.input_tokens} "
                    f"out={record.output_tokens} ${record.cost_usd} {record.seconds}s"
                    + (f" ERROR {record.error}" if record.error else ""),
                    flush=True,
                )
    return read(out)


def summarize(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per incident and arm: correct runs, and the median and range of calls, tokens,
    cost, and time."""
    rows = []
    records = scored(records)
    failed = [r for r in records if r.get("error")]
    records = [r for r in records if not r.get("error")]
    keys = sorted({(r["incident"], r["arm"]) for r in records})
    for incident, arm in keys:
        rs = [r for r in records if r["incident"] == incident and r["arm"] == arm]

        def span(field: str) -> str:
            v = [r[field] for r in rs]
            return f"{statistics.median(v):g} ({min(v):g}-{max(v):g})"

        rows.append(
            {
                "incident": incident,
                "arm": arm,
                "runs": len(rs),
                "correct": sum(r["correct"] for r in rs),
                "calls": span("model_calls"),
                "input_tokens": span("input_tokens"),
                "output_tokens": span("output_tokens"),
                "cost_usd": span("cost_usd"),
                "seconds": span("seconds"),
                "failed_excluded": sum(
                    1 for r in failed if r["incident"] == incident and r["arm"] == arm
                ),
            }
        )
    return rows


def noise_floor(
    records: list[dict[str, Any]], field: str = "model_calls"
) -> dict[str, float]:
    """Per incident, the widest spread of FIELD between two runs of the same
    configuration, as a fraction of the median."""
    out = {}
    # A dead run measures the provider, not the harness; a warm-up is not scored.
    records = [r for r in scored(records) if not r.get("error")]
    for incident in sorted({r["incident"] for r in records}):
        v = [r[field] for r in records if r["incident"] == incident]
        med = statistics.median(v) or 1
        out[incident] = round((max(v) - min(v)) / med, 2)
    return out


def floor_by_grade(
    records: list[dict[str, Any]],
    field: str = "model_calls",
    apart: tuple[str, ...] = ("INC-013",),
) -> dict[str, dict[str, Any]]:
    """The noise floor per grade: each incident's floor, and their median and
    widest. Incidents in APART get a key of their own instead of their grade's."""
    from inquest.diff import grade_of

    by_incident = noise_floor(records, field)
    out: dict[str, dict[str, Any]] = {}
    for incident, floor in by_incident.items():
        key = incident if incident in apart else grade_of(incident)
        out.setdefault(key, {"incidents": {}})["incidents"][incident] = floor
    for grade in out.values():
        values = list(grade["incidents"].values())
        grade["median"] = round(statistics.median(values), 2)
        grade["max"] = max(values)
    return out
