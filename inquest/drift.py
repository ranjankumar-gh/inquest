"""Chapter 3 and Appendix E: how far two batches of the same version drifted, per grade, offline.

`inquest floor` deals one incident's runs into piles. A grade's median pools many runs, so
this reads it directly: the same version of Inquest, run in two batches, and the larger
grade median over the smaller. Differences here are chance (and the day), never a change.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

FIELDS = ("model_calls", "input_tokens")
GRADES = ("easy", "medium", "hard")
APART = "INC-013"
# The same version twice: each chapter's variant, then the next fresh baseline that ran it.
PAIRS = (
    ("runs/ch03/aa.jsonl@A", "runs/ch03/aa.jsonl@A2"),
    ("runs/ch04/diff-context-budget.jsonl@context-budget", "runs/ch05/baseline.jsonl@context-budget"),
    ("runs/ch05/diff-backend-routes.jsonl@backend-routes", "runs/ch06/baseline.jsonl@backend-routes"),
    ("runs/ch06/diff-workspace-provenance.jsonl@workspace-provenance",
     "runs/ch07/baseline.jsonl@workspace-provenance"),
    ("runs/ch07/baseline.jsonl@workspace-provenance", "runs/ch08/baseline.jsonl@workspace-provenance"),
    ("runs/ch09/baseline.jsonl@delegate-verdicts", "runs/ch10/baseline.jsonl@delegate-verdicts"),
    ("runs/ch10/diff-skills.jsonl@skills", "runs/ch11/baseline.jsonl@skills"),
    ("runs/ch11/diff-memory.jsonl@memory", "runs/ch12/baseline.jsonl@memory"),
    ("runs/ch12/diff-authority.jsonl@authority", "runs/ch13/baseline.jsonl@authority"),
    ("runs/ch13/diff-approval.jsonl@approval", "runs/ch14/baseline.jsonl@approval"),
    ("runs/ch19/before.jsonl@graph", "runs/closer/control.jsonl@graph"),
)


def medians(records: Iterable[Mapping[str, Any]], arm: str) -> dict[tuple[str, str], float]:
    """{(grade, field): median} over ARM's finished runs, INC-013 apart."""
    from inquest.diff import grade_of

    values: dict[tuple[str, str], list[float]] = {}
    for r in records:
        if r.get("arm") != arm or r.get("error") or r.get("incident") == APART:
            continue
        for f in FIELDS:
            values.setdefault((grade_of(str(r["incident"])), f), []).append(float(r[f]))
    return {k: statistics.median(v) for k, v in values.items()}


def gap(a: float, b: float) -> float:
    """The larger over the smaller, less one, so the order of the batches doesn't matter."""
    return max(a, b) / min(a, b) - 1


def drift_lines(pairs: Iterable[tuple[str, str]] = PAIRS) -> list[str]:
    from inquest.records import read

    largest: dict[tuple[str, str], list[float]] = {}
    keys = [(g, f) for f in FIELDS for g in GRADES]
    lines = ["the same version in two batches: larger grade median over the smaller, less one",
             "pair | " + " | ".join(f"{g} {f}" for g, f in keys)]
    for first, second in pairs:
        sides = []
        for spec in (first, second):
            path, _, arm = spec.partition("@")
            sides.append(medians(read(Path(path)), arm))
        gaps = {k: gap(sides[0][k], sides[1][k]) for k in keys}
        for k, v in gaps.items():
            largest.setdefault(k, []).append(v)
        lines.append(f"{first} / {second} | " + " | ".join(f"{gaps[k]:.0%}" for k in keys))
    n = len(next(iter(largest.values())))
    lines.append(f"largest of {n} | " + " | ".join(f"{max(largest[k]):.0%}" for k in keys))
    lines.append(f"median of {n} | " + " | ".join(f"{statistics.median(largest[k]):.0%}" for k in keys))
    return lines
