"""The shape test, the two ticket routers, and the rent summary, offline."""

from pathlib import Path

import yaml
from langchain_core.messages import AIMessage

from inquest.rent import run_ticket, summarize
from inquest.shape import Outcome, ShapeAnswers, shape_test, worksheet
from inquest.tickets import TICKETS, load_labels, load_tickets

from tests.fakes import scripted


def test_three_questions_pick_three_outcomes() -> None:
    def answers(steps: bool, bounded: bool) -> ShapeAnswers:
        return ShapeAnswers(
            "t",
            steps_known=steps,
            bounded_step=bounded,
            reading_grows=True,
            oracle="label",
        )

    assert shape_test(answers(True, False)) is Outcome.STATEGRAPH
    assert shape_test(answers(False, True)) is Outcome.DEEP_AGENT_NODE
    assert shape_test(answers(False, False)) is Outcome.DEEP_AGENT


def test_worksheet_flags_a_missing_oracle_and_reading_that_does_not_grow(
    tmp_path: Path,
) -> None:
    a = ShapeAnswers(
        "triage", steps_known=False, bounded_step=False, reading_grows=False, oracle=""
    )
    sheet = worksheet(a, tmp_path / "shape.yml", revisit="next quarter")
    assert sheet["outcome"] == "deep agent"
    assert len(sheet["notes"]) == 2
    assert (
        yaml.safe_load((tmp_path / "shape.yml").read_text())["revisit"]
        == "next quarter"
    )


def test_tickets_ship_without_their_labels() -> None:
    assert len(load_tickets()) == len(TICKETS) == 10
    assert all(set(t) == {"id", "text"} for t in load_tickets())
    assert load_labels()["T-09"] == ["delivery", "refund"]


def test_the_graph_routes_and_shows_its_model_no_tools() -> None:
    ticket = load_tickets()[0]
    record = run_ticket(
        lambda: scripted(AIMessage(content="Refund.")),
        "scripted",
        ticket,
        load_labels()[ticket["id"]],
        "graph",
        1,
        budget_path=None,
    )
    assert record.correct and record.routed == "refund" and record.routes == 1
    assert record.tools_shown == 0 and record.model_calls == 1


def test_the_graph_sends_an_unreadable_reply_to_a_person() -> None:
    ticket = load_tickets()[0]
    record = run_ticket(
        lambda: scripted(AIMessage(content="not sure")),
        "scripted",
        ticket,
        load_labels()[ticket["id"]],
        "graph",
        1,
        budget_path=None,
    )
    assert record.routed == "human-triage" and not record.correct


def test_the_deep_agent_routes_through_its_tool_and_sees_many_more() -> None:
    ticket = load_tickets()[1]
    call = AIMessage(
        content="",
        tool_calls=[
            {"name": "route_ticket", "args": {"queue": "delivery"}, "id": "c1"}
        ],
    )
    record = run_ticket(
        lambda: scripted(call, AIMessage(content="Routed.")),
        "scripted",
        ticket,
        load_labels()[ticket["id"]],
        "deep_agent",
        1,
        budget_path=None,
    )
    assert record.error is None, record.error
    assert record.correct and record.routes == 1 and record.model_calls == 2
    # The harness adds eight tools to the one passed (execute is hidden); an upgrade that
    # adds or removes one changes the rent, so this pins the count.
    assert record.tools_shown == 9


def test_summarize_reports_the_rent_as_a_multiple() -> None:
    base = {"error": None, "correct": True, "seconds": 1.0, "output_tokens": 1}
    records = [
        {
            **base,
            "design": "graph",
            "model_calls": 1,
            "input_tokens": 100,
            "cost_usd": 0.001,
            "tools_shown": 0,
        },
        {
            **base,
            "design": "deep_agent",
            "model_calls": 2,
            "input_tokens": 900,
            "cost_usd": 0.004,
            "tools_shown": 9,
        },
    ]
    s = summarize(records)
    assert s["rent"]["input_tokens_x"] == 9.0 and s["rent"]["model_calls_x"] == 2.0
    assert s["deep_agent"]["tools_shown"] == 9


def test_inquest_shape_writes_both_worksheets(tmp_path: Path) -> None:
    from inquest.shape import write_worksheets

    sheets = write_worksheets(tmp_path)
    assert sheets["ticket-router"]["outcome"] == "stategraph"
    # The committed rent run (runs/ch02/rent.jsonl, claude-haiku-5-5).
    assert sheets["ticket-router"]["rent"]["cost_usd_x"] == 12.7
    assert sheets["ticket-router"]["rent"]["input_tokens_x"] == 83.7
    assert sheets["inquest"]["outcome"] == "deep agent as one step in a graph"
    assert (tmp_path / "inquest.yml").exists()
