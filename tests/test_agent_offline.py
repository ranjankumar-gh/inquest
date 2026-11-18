"""Inquest end to end on a scripted model: no network, no key, no cost."""

from pathlib import Path

from inquest.agent import build_inquest
from inquest.fixtures import load_bundle
from inquest.ledger import Row, VisibleTools, inspect_defaults, merge
from inquest.run import run_incident
from inquest.tools import Sink

from tests.fakes import final_report, scripted


def test_a_run_is_scored_and_recorded_without_a_network(tmp_path: Path) -> None:
    record = run_incident(
        lambda: scripted(
            final_report("INC-001", "config_change", "checkout-api", "deploys.json")
        ),
        "scripted",
        "INC-001",
        sink_root=tmp_path,
        budget_path=None,
    )
    assert record.error is None
    assert record.correct and record.cites_evidence
    assert record.model_calls == 1 and record.cost_usd == 0.0


def test_a_wrong_answer_is_recorded_as_wrong(tmp_path: Path) -> None:
    record = run_incident(
        lambda: scripted(final_report("INC-001", "dns", "auth-svc", "x")),
        "scripted",
        "INC-001",
        sink_root=tmp_path,
        budget_path=None,
    )
    assert not record.correct and record.parsed


def test_the_ledger_reads_its_values_from_the_code(tmp_path: Path) -> None:
    model = scripted(
        final_report("INC-001", "config_change", "checkout-api", "deploys.json")
    )
    agent = build_inquest(model, load_bundle("INC-001"), Sink(tmp_path))
    rows = {r.id: r for r in inspect_defaults(model, agent)}
    assert (
        rows["context.summarization_trigger"].value
        == "170,000 tokens (no model profile)"
    )
    assert rows["own.recursion_limit"].value == "9,999"
    assert rows["plan.todo_list"].value == "off"
    # Read per build since Chapter 12: no policy on this build.
    assert rows["act.registered_tools"].value == (
        "every registered tool callable by every agent that holds it"
    )


def test_merge_keeps_verdicts_and_updates_values(tmp_path: Path) -> None:
    path = tmp_path / "ledger.yml"
    merge([Row("a", "plan", "d", "1", "w")], path)
    data = path.read_text(encoding="utf-8").replace(
        "verdict: null", "verdict: override"
    )
    path.write_text(data, encoding="utf-8")
    out = merge([Row("a", "plan", "d", "2", "w")], path)
    assert out[0]["value"] == "2" and out[0]["verdict"] == "override"


def test_visible_tools_records_what_the_model_receives(tmp_path: Path) -> None:
    recorder = VisibleTools("main")
    model = scripted(
        final_report("INC-001", "config_change", "checkout-api", "deploys.json")
    )
    run_incident(
        lambda: model,
        "scripted",
        "INC-001",
        middleware=[recorder],
        sink_root=tmp_path,
        budget_path=None,
    )
    assert recorder.calls, "the recorder saw no model call"
    seen = set(recorder.calls[0]["tools"])
    assert {"task", "read_file", "search_logs"} <= seen
    # Registered, but hidden: the default backend cannot execute.
    assert "execute" not in seen


def test_a_verdict_goes_stale_when_its_value_moves(tmp_path: Path) -> None:
    path = tmp_path / "ledger.yml"
    merge([Row("a", "own", "d", "1", "w", verdict="override", evidence="r")], path)
    assert "stale" not in merge([Row("a", "own", "d", "1", "w")], path)[0]
    out = merge([Row("a", "own", "d", "2", "w")], path)
    assert out[0]["verdict"] == "override" and out[0]["stale"] is True
