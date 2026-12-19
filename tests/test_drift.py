"""Chapter 3: the drift between two batches of one version."""

from __future__ import annotations

from inquest.drift import APART, PAIRS, gap, medians


def test_the_gap_does_not_depend_on_the_order() -> None:
    assert gap(100, 120) == gap(120, 100)
    assert round(gap(100, 120), 6) == 0.2


def test_warm_ups_errors_and_the_oversized_incident_are_left_out() -> None:
    run = {"arm": "A", "incident": "INC-001", "model_calls": 10, "input_tokens": 100}
    records = [run, {**run, "model_calls": 12}, {**run, "arm": "warmup", "model_calls": 99},
               {**run, "error": "boom", "model_calls": 99}, {**run, "incident": APART, "model_calls": 99}]
    assert medians(records, "A")[("easy", "model_calls")] == 11


def test_every_pair_is_one_version_twice() -> None:
    for a, b in PAIRS:
        arms = {a.partition("@")[2], b.partition("@")[2]}
        assert len(arms) == 1 or arms == {"A", "A2"}
