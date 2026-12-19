"""Chapter 18's check on the answer key: stored reports marked again, offline.

A label has two fields per cause, a category and a component, and the oracle asks for
both. `halves` sorts the wrong reports by the field they got right; `loose` marks every
report by either field, to see which comparisons lean on the strict key. Nothing is
written back to a run record.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from typing import Any

Cause = tuple[str, str]
Batch = dict[str, list[tuple[bool, bool]]]  # incident -> (strict, loose) per run
MIN_RUNS = 20  # smaller batches have too few runs for a rate


def _causes(record: Mapping[str, Any]) -> list[Cause]:
    from inquest.oracle import parse_report

    report = parse_report(str(record.get("reply") or "")) or {}
    return [(str(c.get("category", "")).strip(), str(c.get("component", "")).strip())
            for c in report.get("root_causes") or [] if isinstance(c, dict)]


def _matches(found: list[Cause], label: Mapping[str, Any], same: Callable[[Cause, set[str], str], bool]) -> bool:
    """Every labelled cause is matched by a report entry of its own, under SAME."""
    unused, causes = list(found), label["root_causes"]
    for cause in causes:
        accepted = set(cause.get("accepted") or (label["accepted_categories"] if len(causes) == 1
                                                 else [cause["category"]]))
        hit = next((f for f in unused if same(f, accepted, cause["component"])), None)
        if hit is None:
            return False
        unused.remove(hit)
    return True


def mark(record: Mapping[str, Any], label: Mapping[str, Any]) -> tuple[bool, bool, bool]:
    """(strict, component matches, category matches) for one stored run."""
    found = _causes(record)
    return (bool(record["correct"]), _matches(found, label, lambda f, ok, comp: f[1] == comp),
            _matches(found, label, lambda f, ok, comp: f[0] in ok))


def flips(a: Batch, b: Batch, which: int) -> list[str]:
    """Incidents right on every run of one batch and on none of the other; WHICH is 0
    for the strict key and 1 for the loose one."""
    out = []
    for i in sorted(a.keys() & b.keys()):
        x, y = [m[which] for m in a[i]], [m[which] for m in b[i]]
        if min(len(x), len(y)) < 2:
            continue
        if all(x) and not any(y):
            out.append(f"{i} down")
        elif all(y) and not any(x):
            out.append(f"{i} up")
    return out


def key_lines(named: Mapping[str, Iterable[Mapping[str, Any]]],
              pairs: Iterable[tuple[str, str]] = ()) -> list[str]:
    """NAMED is {file: records}; each arm of a file is a batch, `file@arm`. PAIRS are
    the comparisons to read for flips under both keys."""
    from inquest.fixtures import load_label
    from inquest.trajectory import scorable

    batches: dict[str, Batch] = {}
    half = {"component only": 0, "category only": 0, "neither, or a cause missing": 0}
    runs = wrong = 0
    for name, records in named.items():
        for r in scorable(records):
            incident = str(r["incident"])
            strict, component, category = mark(r, load_label(incident))
            runs += 1
            batches.setdefault(f"{name}@{r['arm']}", defaultdict(list))[incident].append(
                (strict, strict or component or category))
            if not strict:
                wrong += 1
                half["component only" if component else "category only" if category
                     else "neither, or a cause missing"] += 1
    lines = [f"{runs} runs, {wrong} wrong under the strict key; what the wrong ones got right:"]
    lines += [f"  {k:<28} {n}" for k, n in half.items()]
    lines.append(f"right under each key, batches of {MIN_RUNS} or more:")
    for name, batch in batches.items():
        marks = [m for ms in batch.values() for m in ms]
        n = len(marks)
        if n >= MIN_RUNS:
            s, loose = sum(m[0] for m in marks), sum(m[1] for m in marks)
            lines.append(f"  {name:<52} {n:>3}  strict {s:>2} ({s / n:.0%})  loose {loose:>2} ({loose / n:.0%})")
    for a, b in pairs:
        missing = [x for x in (a, b) if x not in batches]
        if missing:
            raise ValueError(f"no scored runs for {', '.join(missing)}")
        under = [", ".join(flips(batches[a], batches[b], w)) or "none" for w in (0, 1)]
        lines.append(f"flips {a} -> {b}: strict {under[0]}; loose {under[1]}")
    return lines
