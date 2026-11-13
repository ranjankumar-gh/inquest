"""The run budget: the capped model (the book's default, claude-haiku-5-5) gets a
fixed number of live runs.

`runs/budget.yml` holds the cap and the count. Every live run of the capped model calls
`charge` before it starts, and `charge` refuses once the count reaches the cap, so a
loop that would overspend stops before the run, not after the bill. Raising the cap is
an edit to the file, made on purpose. Runs of other models are counted too, for the
record, but not capped.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

BUDGET = Path(__file__).resolve().parents[1] / "runs" / "budget.yml"
DEFAULT = {"capped_model": "claude-haiku-5-5", "cap": 2000, "used": {}}


class BudgetExceeded(RuntimeError):
    """The capped model has used every run in its budget."""


def load(path: Path = BUDGET) -> dict[str, Any]:
    if not path.exists():
        return {**DEFAULT, "used": {}}
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    data.setdefault("used", {})
    return data


def remaining(path: Path = BUDGET) -> int:
    b = load(path)
    return int(b["cap"]) - int(b["used"].get(b["capped_model"], 0))


def charge(model: str, n: int = 1, path: Path = BUDGET) -> int:
    """Count N runs of MODEL. Raises BudgetExceeded, and counts nothing, if it would
    pass the cap. Returns the runs left for the capped model."""
    b = load(path)
    used = int(b["used"].get(model, 0))
    if model == b["capped_model"] and used + n > int(b["cap"]):
        raise BudgetExceeded(
            f"{model}: {used} of {b['cap']} runs used; {n} more would pass the cap "
            f"(raise 'cap' in {path.name} to allow them)"
        )
    b["used"][model] = used + n
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(b, sort_keys=False), encoding="utf-8", newline="\n")
    return int(b["cap"]) - int(b["used"].get(b["capped_model"], 0))
