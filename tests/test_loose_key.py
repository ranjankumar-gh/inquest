"""Chapter 18: the looser key over stored reports."""

from __future__ import annotations

import json
from typing import Any

from inquest.loose_key import flips, mark

LABEL: dict[str, Any] = {"root_causes": [{"category": "cache_stampede", "component": "inventory-svc"}],
                         "accepted_categories": ["cache_stampede"]}


def _run(*causes: tuple[str, str], correct: bool = False) -> dict[str, Any]:
    return {"correct": correct, "reply": json.dumps(
        {"root_causes": [{"category": c, "component": s} for c, s in causes]})}


def test_each_half_of_the_label_is_marked_apart() -> None:
    assert mark(_run(("cache_stampede", "redis-cache")), LABEL) == (False, False, True)
    assert mark(_run(("bad_deploy", "inventory-svc")), LABEL) == (False, True, False)
    assert mark(_run(("bad_deploy", "redis-cache")), LABEL) == (False, False, False)
    assert mark({"correct": False, "reply": "no report"}, LABEL) == (False, False, False)


def test_one_entry_cannot_match_two_causes() -> None:
    two = {"root_causes": [{"category": "bad_deploy", "component": "a"}, {"category": "bad_deploy", "component": "b"}],
           "accepted_categories": ["bad_deploy"]}
    assert mark(_run(("bad_deploy", "a")), two) == (False, False, False)
    assert mark(_run(("bad_deploy", "a"), ("bad_deploy", "c")), two) == (False, False, True)


def test_a_flip_needs_every_run_on_both_sides() -> None:
    a = {"INC-1": [(True, True)] * 3, "INC-2": [(True, True)] * 3}
    b = {"INC-1": [(False, True)] * 3, "INC-2": [(True, True), (False, False), (False, False)]}
    assert flips(a, b, 0) == ["INC-1 down"]
    assert flips(a, b, 1) == []
    assert flips(b, a, 0) == ["INC-1 up"]
