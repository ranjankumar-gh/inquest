"""The reply reader on content blocks: the second model's reply shape, offline."""

import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from inquest.run import run_incident

from tests.fakes import scripted

REPORT = {
    "incident": "INC-001",
    "root_causes": [
        {
            "category": "config_change",
            "component": "checkout-api",
            "summary": "v4.12.0 renamed DB_POOL_MAX, so the pool max read as 0",
        }
    ],
    "evidence": [
        {"file": "/incident/logs/checkout-api.log", "detail": "the pool's max=0"}
    ],
    "confidence": "high",
    "actions_requested": [],
}


def block_reply(indent: int | None) -> AIMessage:
    """A Claude-shaped final reply: a list of content blocks around the report.

    indent=2 pretty-prints it across lines; indent=None keeps it on one line, where
    the apostrophe in the evidence is what breaks a repr of the blocks.
    """
    return AIMessage(
        content=[
            {"type": "text", "text": "Here is the report.\n\n"},
            {"type": "text", "text": json.dumps(REPORT, indent=indent)},
        ]
    )


@pytest.mark.parametrize("indent", [2, None], ids=["multi-line", "one-line"])
def test_a_report_in_content_blocks_keeps_its_evidence(
    tmp_path: Path, indent: int | None
) -> None:
    record = run_incident(
        lambda: scripted(block_reply(indent)),
        "scripted",
        "INC-001",
        sink_root=tmp_path,
        budget_path=None,
    )
    assert record.error is None
    assert (record.parsed, record.correct, record.cites_evidence) == (True, True, True)
