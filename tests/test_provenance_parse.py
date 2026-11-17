"""Chapter 9: a source whose name holds a colon survives the tag round trip.

The async report routes taint the reader with "async:<subagent> (sources unknown)".
`parse` used to split at the first colon and read the rest as line spans, so the
second write to a file after a deploy-historian check raised
ValueError: invalid literal for int() with base 10: 'deploy'.
"""

from __future__ import annotations

import pytest

from inquest.provenance import parse, render


@pytest.mark.parametrize(
    "sources",
    [
        {"/incident/logs/app.log": {1, 2, 3, 9}},
        {"/incident/incident.yml": set()},
        {"async:deploy-historian (sources unknown)": set()},
        {"async:log-analyst (sources unknown)": {4, 5}},
        {
            "async:metrics-reader (sources unknown)": set(),
            "/incident/logs/edge-waf.log": {138},
        },
    ],
)
def test_parse_inverts_render(sources: dict[str, set[int]]) -> None:
    assert parse(render(sources)) == sources


def test_an_async_source_is_a_path_with_no_lines() -> None:
    assert parse(["async:deploy-historian (sources unknown)"]) == {
        "async:deploy-historian (sources unknown)": set()
    }
