"""The shape test: three questions asked of a task before renting a harness for it.

1. Can you write its steps down before the run? Yes: a StateGraph. A task whose steps
   you can write down also passes The 7 GenAI Architectures' termination test: you can
   state the most model calls it will make.
2. If not, is the open-ended part one bounded step inside a process you can write down?
   Yes: a deep agent as one step in a graph you own.
3. Does what it must read grow with what it finds? That is the work a deep agent's
   files, offload, and subagents exist for. If it does not, the worksheet says so: a
   plain tool loop may be all the open-ended part needs.

The worksheet records the answers, the outcome, the measured rent, the oracle, and when
to ask again. A task with no oracle can still be classified, but its harness defaults
cannot be measured, so the worksheet says that too.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import yaml


class Outcome(str, Enum):
    STATEGRAPH = "stategraph"
    DEEP_AGENT_NODE = "deep agent as one step in a graph"
    DEEP_AGENT = "deep agent"


@dataclass
class ShapeAnswers:
    task: str
    steps_known: bool  # can you write the steps down before the run?
    bounded_step: bool  # is the open-ended part one step in a process you can write?
    reading_grows: bool  # does what it must read grow with what it finds?
    oracle: str  # how an answer is checked; "" if nothing checks it


def shape_test(a: ShapeAnswers) -> Outcome:
    if a.steps_known:
        return Outcome.STATEGRAPH
    if a.bounded_step:
        return Outcome.DEEP_AGENT_NODE
    return Outcome.DEEP_AGENT


def worksheet(
    a: ShapeAnswers,
    path: Path,
    *,
    rent: dict[str, Any] | None = None,
    ledger: str | None = None,
    revisit: str = "",
) -> dict[str, Any]:
    """Write the task's shape test worksheet to PATH and return it."""
    outcome = shape_test(a)
    notes: list[str] = []
    if outcome is not Outcome.STATEGRAPH and not a.reading_grows:
        notes.append("what it reads does not grow: a plain tool loop may be enough")
    if not a.oracle:
        notes.append("no oracle: the harness defaults cannot be measured on this task")
    sheet = {
        "answers": asdict(a),
        "outcome": outcome.value,
        "rent": rent,
        "default_ledger": ledger,
        "notes": notes,
        "revisit": revisit,
    }
    path.write_text(
        yaml.safe_dump(sheet, sort_keys=False, width=72), encoding="utf-8", newline="\n"
    )
    return sheet


# The two tasks Chapter 2 puts through the test, with the answers the chapter gives.
TASKS: dict[str, ShapeAnswers] = {
    "ticket-router": ShapeAnswers(
        task="route Halyard support tickets",
        steps_known=True,
        bounded_step=False,
        reading_grows=False,
        oracle="labels/tickets/halyard.jsonl",
    ),
    "inquest": ShapeAnswers(
        task="investigate an incident bundle",
        steps_known=False,
        bounded_step=True,
        reading_grows=True,
        oracle="labels/halyard/ (root cause per bundle)",
    ),
}
REVISIT = {
    "ticket-router": "when a queue is added",
    "inquest": "when the bundle format changes",
}


def write_worksheets(
    out: Path, records: Path = Path("runs/ch02/rent.jsonl")
) -> dict[str, dict[str, Any]]:
    """Write both tasks' worksheets under OUT; the router's carries its rent."""
    from inquest.records import read
    from inquest.rent import summarize

    out.mkdir(parents=True, exist_ok=True)
    rent = summarize(read(records))["rent"] if records.exists() else None
    return {
        "ticket-router": worksheet(
            TASKS["ticket-router"],
            out / "ticket-router.yml",
            rent=rent,
            revisit=REVISIT["ticket-router"],
        ),
        "inquest": worksheet(
            TASKS["inquest"],
            out / "inquest.yml",
            ledger="ledger.yml",
            revisit=REVISIT["inquest"],
        ),
    }
