"""Cache warmth as a measurement condition: the warm-up run, the cold flag, and cost
given at the cache rates and as plain input."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from langchain_core.messages import AIMessage

from inquest.aa import noise_floor, run_aa
from inquest.diff import compare, scorecard
from inquest.records import cold, two_prices

from tests.fakes import final_report, scripted
from tests.test_diff import rec


def report() -> AIMessage:
    return final_report("INC-001", "config_change", "checkout-api", "deploys.json")


def test_the_aa_starts_with_an_unscored_warmup_charged_to_the_budget(
    tmp_path: Path,
) -> None:
    budget = tmp_path / "budget.yml"
    budget.write_text(
        yaml.safe_dump({"capped_model": "scripted", "cap": 10, "used": {}}), "utf-8"
    )
    built = []

    def make() -> Any:
        built.append(1)
        # The warm-up takes three calls; every scored run takes one.
        if len(built) == 1:
            return scripted(
                AIMessage(content="", tool_calls=[
                    {"name": "ls", "args": {"path": "/"}, "id": "t1"}
                ]),
                AIMessage(content="", tool_calls=[
                    {"name": "ls", "args": {"path": "/"}, "id": "t2"}
                ]),
                report(),
            )
        return scripted(report())

    out = tmp_path / "aa.jsonl"
    records = run_aa(
        make, "scripted", out, incidents=("INC-001",), repeats=1, budget_path=budget
    )
    assert [r["arm"] for r in records] == ["warmup", "A", "A2"]
    assert records[0]["model_calls"] == 3 and records[0]["repeat"] == 0
    # Charged like any run, scored like none.
    assert yaml.safe_load(budget.read_text("utf-8"))["used"]["scripted"] == 3
    assert noise_floor(records) == {"INC-001": 0.0}
    assert scorecard(records)["easy"]["summary"]["runs"] == 2


def warm(incident: str, calls: int, read: int, **fp: str) -> dict[str, Any]:
    """A Haiku record whose first call read READ cached tokens."""
    r = rec(incident, calls, **fp)
    r["model"] = "claude-haiku-5-5"
    r["trajectory"] = [
        {"input_tokens": 6_000, "output_tokens": 100, "cache_read": read,
         "cache_write": 0 if read else 5_000}
    ] + [
        {"input_tokens": 8_000, "output_tokens": 100, "cache_read": 5_000,
         "cache_write": 0}
    ] * (calls - 1)
    return r


def test_a_run_is_cold_when_its_first_call_read_no_cache() -> None:
    first, later = warm("INC-001", 3, 0), warm("INC-001", 3, 5_000)
    assert cold(first) and not cold(later)
    assert not cold({"trajectory": []})
    card = scorecard([first, later, later])
    assert card["easy"]["incidents"]["INC-001"]["cold"] == 1
    assert card["easy"]["summary"]["cold"] == 1
    row = compare([first, later], [warm("INC-001", 3, 5_000, arm="x")])["rows"][0]
    assert row["cold"] == [1, 0]
    # Priced as plain input, every cached token costs the input rate.
    assert row["cost_plain_usd"][1] > 0
    both = two_prices([first, later])
    assert both["cache_rates"] < both["plain_input"] and both["saving"]
    assert card["easy"]["summary"]["total"]["plain_input"] > card["easy"]["summary"][
        "total"
    ]["cache_rates"]


def test_a_warmup_is_left_out_of_a_comparison() -> None:
    base = [rec("INC-001", 10), rec("INC-001", 10)]
    first = {**rec("INC-001", 40, arm="x"), "arm": "warmup"}
    result = compare(base, [first, rec("INC-001", 10, arm="x")])
    assert result["rows"][0]["runs"] == [2, 1]
    assert result["rows"][0]["model_calls"] == [10.0, 10.0]


def test_the_diff_table_shows_cold_runs_and_both_prices() -> None:
    from inquest.cli import _diff_table

    first, later = warm("INC-001", 3, 0), warm("INC-001", 3, 5_000)
    table = _diff_table(compare([first, later], [warm("INC-001", 3, 5_000, arm="x")]))
    assert "cold [1, 0]" in table and "plain" in table
    assert "as plain input" in table.splitlines()[-1]
