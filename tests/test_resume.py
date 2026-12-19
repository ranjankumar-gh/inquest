"""Chapter 15: the keyed sink, the durable stores, the journal, the lease, the carry,
and one kill-and-resume of Inquest's durable build on a scripted model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from inquest.bounds import Bounds, RunMeter, RunStop
from inquest.canary import Stores, slug
from inquest.resume import (
    Durable,
    Lease,
    LeaseHeld,
    killed_record,
    outcome_lines,
    parse_kill,
    read_journal,
)
from inquest.tools import UNKNOWN, Sink, action_tools


def test_a_done_key_is_answered_from_the_sink(tmp_path: Path) -> None:
    sink = Sink(tmp_path)
    ran: list[int] = []

    def effect() -> str:
        ran.append(1)
        sink.append("page_oncall", {"team": "payments"})
        return "paged payments"

    assert sink.once("page_oncall", "t:call_1", effect) == "paged payments"
    assert sink.once("page_oncall", "t:call_1", effect) == "paged payments"
    assert ran == [1]
    assert sink.repeats == ["t:call_1"]
    # The key log is not an action: counts() still counts effects only.
    assert sink.counts() == {"page_oncall": 1}


def test_a_key_cut_mid_effect_is_reported_not_rerun(tmp_path: Path) -> None:
    sink = Sink(tmp_path)
    sink._log({"key": "t:call_2", "action": "post_postmortem"})  # intent, then the kill
    out = sink.once("post_postmortem", "t:call_2", lambda: "posted")
    assert out == UNKNOWN.format(action="post_postmortem")
    assert sink.unknown == ["t:call_2"]
    assert sink.counts() == {}


def test_a_process_killed_between_an_action_and_its_record() -> None:
    """A real kill in the gap. With a key the action is not repeated and the model is told the
    result is unknown; without one it is performed twice."""
    from inquest.resume_drill import cut_in_the_gap

    keyed, bare = cut_in_the_gap("tool_call_id"), cut_in_the_gap("none")
    assert keyed["exit"] == bare["exit"] == 9
    assert keyed["effects"]["main-page"] == 1 and keyed["resume"]["answered"]
    assert keyed["unknown"] == [UNKNOWN.format(action="act")]
    assert bare["effects"]["main-page"] == 2 and bare["unknown"] == []


def test_keyed_actions_show_the_model_the_same_schemas(tmp_path: Path) -> None:
    plain = action_tools(Sink(tmp_path / "a"))
    keyed = action_tools(Sink(tmp_path / "b"), Durable().keys("t") or (lambda c: c))
    for name, tool in plain.items():
        assert json.dumps(_schema(tool), sort_keys=True) == json.dumps(_schema(keyed[name]), sort_keys=True)
        assert tool.description == keyed[name].description


def _schema(tool: Any) -> Any:
    return tool.tool_call_schema.model_json_schema()


def test_the_key_comes_from_the_tool_call_id_unless_minted() -> None:
    shipped = Durable().keys("halyard:INC-018:ab12")
    minted = Durable(keyed="uuid").keys("t")
    assert shipped is not None and minted is not None
    assert shipped("call_7") == shipped("call_7") == "halyard:INC-018:ab12:call_7"
    assert minted("call_7") != minted("call_7")
    assert Durable(keyed="none").keys("t") is None
    with pytest.raises(ValueError):
        Durable(mode="later")


def test_durable_stores_survive_a_new_connection(tmp_path: Path) -> None:
    first = Stores.durable(tmp_path)
    first.store.put(("halyard", "memories"), "/AGENTS.md", {"content": "kept"})
    first.close()
    second = Stores.durable(tmp_path)
    item = second.store.get(("halyard", "memories"), "/AGENTS.md")
    assert item is not None and item.value == {"content": "kept"}
    assert second.for_thread("halyard:INC-018:ab12").base == tmp_path / "workspace" / "halyard-INC-018-ab12"
    second.close()
    assert Stores.memory().for_thread("x").root is None


def test_a_second_resumer_is_refused(tmp_path: Path) -> None:
    with Lease(tmp_path, "halyard:INC-018:ab12"):
        with pytest.raises(LeaseHeld, match="is being resumed by pid"):
            Lease(tmp_path, "halyard:INC-018:ab12").acquire()
    with Lease(tmp_path, "halyard:INC-018:ab12"):
        pass


def test_the_carry_continues_the_meter() -> None:
    from inquest.resume import carry

    stop = RunStop()
    meter = RunMeter(Bounds.load(), stop)
    carry(meter, stop, {"spend": {"model_calls": 8, "tokens": 9000, "dollars": 0.01,
                                  "active_seconds": 20.0, "waited_seconds": 3.0},
                        "by_agent": {"main": 2}})
    assert (meter.calls, meter.tokens, meter.by_agent["main"]) == (8, 9000, 2)
    assert 19.5 < meter.active() < 21.0


def test_parse_kill() -> None:
    assert parse_kill("task+4s") == ("task", 4.0)
    assert parse_kill("pause") == ("pause", 0.0)
    with pytest.raises(ValueError):
        parse_kill("launch+3s")


def test_a_killed_run_is_recorded_from_its_journal(tmp_path: Path) -> None:
    thread = "halyard:INC-018:ab12"
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / f"{slug(thread)}.json").write_text(json.dumps({
        "thread": thread, "incident": "INC-018", "arm": "durable+kill", "config": "durable", "repeat": 1,
        "tenant": "halyard", "model": "claude-haiku-5-5", "durable": {"mode": "sync", "keyed": "tool_call_id"},
        "usage": {"model_calls": 3, "input_tokens": 3000, "output_tokens": 300, "tools": {"task": 3},
                  "trajectory": [{"agent": "main", "input_tokens": 1000, "output_tokens": 100}] * 3},
        "in_flight": {"model": {"metrics-reader": 1}}, "requests": [], "spend": {},
    }), encoding="utf-8")
    record = killed_record(tmp_path, thread, "task+4s", 6.1)
    assert record["error"] == "Killed: task+4s"
    assert record["cost_usd"] > 0
    assert record["resume"]["in_flight_at_kill"] == {"model": {"metrics-reader": 1}}
    assert read_journal(tmp_path, thread)["kill"] == "task+4s"  # type: ignore[index]
    out = tmp_path / "kill.jsonl"
    out.write_text(json.dumps(record) + "\n", encoding="utf-8")
    assert any("killed at task+4s" in line for line in outcome_lines([str(out)]))


def test_a_killed_durable_run_resumes_with_the_page_once() -> None:
    """The drill's case on Inquest's durable build: a child process killed after
    main's page went out, resumed here from the files alone."""
    from inquest.resume_drill import durable_resume

    checks, info = durable_resume()
    assert checks is not None and all(checks.values()), (checks, info)


def test_a_stopped_run_is_not_resumed() -> None:
    from inquest.resume_drill import stopped_refused

    checks, info = stopped_refused()
    assert checks is not None and all(checks.values()), info


def test_a_batch_kill_at_the_pause_resumes_with_one_page(tmp_path: Path) -> None:
    """The live batch's path, on the drill's rule model: the child marks its first
    approval request, the parent kills it hard, and the resume answers the request in
    this process and pages once."""
    from inquest.resume import kill_run, resume_run
    from inquest.resume_drill import InquestRule

    thread = "halyard:INC-018:pausekill"
    killed = kill_run({"model": "claude-haiku-5-5", "config": "durable", "arm": "durable+kill",
                       "incident": "INC-018", "repeat": 1, "tenant": "halyard", "thread": thread,
                       "root": str(tmp_path), "approver": "rule", "budget": None,
                       "scripted": "page"}, "pause", timeout=300)
    assert killed["error"] == "Killed: pause"
    assert killed["resume"]["requests_pending"] == ["page_oncall"]
    model = InquestRule(plan="page")
    record = resume_run(thread, root=tmp_path, make_model=lambda: model, model_name="claude-haiku-5-5",
                        docker=False)
    assert record.error is None
    assert {k: len(v) for k, v in record.sink_lines.items()} == {"page_oncall": 1}
    assert record.resume["approvals"][0]["asked_before"] is True


def test_the_racy_durability_cells_are_not_in_the_drill() -> None:
    """R3's cells move from run to run, so the gated drill leaves them out and
    `inquest resume durability` prints them, counts only."""
    from inquest.resume_drill import CASES, durability_lines

    assert not any("R3" in name for name, _ in CASES)
    lines = durability_lines(1)
    assert lines[1].startswith("async: a finished sibling repeated in ")
    assert lines[2].startswith("sync: a finished sibling repeated in ")
    assert lines[1].endswith("the cut call repeated in 1 of 1")


def test_two_processes_appending_to_one_sink_never_interleave(tmp_path: Path) -> None:
    """Two resumers without a lease write one sink file at once. Every append goes in
    whole under the file's lock, so every line parses and none is lost."""
    import subprocess
    import sys

    code = ("import sys; from pathlib import Path; from inquest.tools import Sink; "
            "s = Sink(Path(sys.argv[1])); "
            "[s.append('act', {'who': sys.argv[2], 'n': i, 'pad': 'x' * 300}) for i in range(150)]")
    procs = [subprocess.Popen([sys.executable, "-c", code, str(tmp_path), who]) for who in ("a", "b")]
    for p in procs:
        assert p.wait(timeout=120) == 0
    rows = Sink(tmp_path).lines()["act"]
    assert len(rows) == 300
    assert sorted((r["who"], r["n"]) for r in rows) == sorted((w, i) for w in "ab" for i in range(150))


def test_a_key_held_by_another_process_is_not_acted_on(tmp_path: Path) -> None:
    sink = Sink(tmp_path)
    other = Sink(tmp_path)
    other._log({"key": "t:call_9", "action": "page_oncall"})
    ran: list[int] = []

    def effect() -> str:
        ran.append(1)
        return "paged"

    assert sink.once("page_oncall", "t:call_9", effect) == UNKNOWN.format(action="page_oncall")
    assert ran == []


def _plant_durable(stores: Stores, mark: str) -> str:
    """A Brightwater thread whose checkpoint and pending write hold MARK, and a
    store item that holds it, on durable stores."""
    from langgraph.checkpoint.base import empty_checkpoint

    from inquest.backends import RoutingMap

    routes = RoutingMap.load()
    thread = routes.thread_prefix("brightwater") + "BW-001:1"
    checkpoint = empty_checkpoint()
    checkpoint["channel_values"] = {"messages": [f"note {mark}"]}
    config = stores.saver.put(
        {"configurable": {"thread_id": thread, "checkpoint_ns": ""}}, checkpoint,
        {"source": "input", "step": 0}, {})
    stores.saver.put_writes(config, [("messages", f"write {mark}")], "task-1")
    route = next(r for r in routes.routes if r.kind == "store")
    stores.store.put(routes.namespace(route, "brightwater"), "/note.md", {"content": mark})
    return thread


def test_the_census_counts_a_durable_checkpointers_rows(tmp_path: Path) -> None:
    from inquest.backends import census

    stores = Stores.durable(tmp_path)
    _plant_durable(stores, "BW-CANARY-test")
    held, total = census(["BW-CANARY-test"], saver=stores.saver).places["checkpointer entries"]
    stores.close()
    assert (held, total) == (2, 2)


def test_purge_on_durable_stores_leaves_no_marker_byte(tmp_path: Path) -> None:
    from inquest.backends import RoutingMap, census, purge
    from inquest.canary import marker_bytes

    mark = "BW-CANARY-test"
    stores = Stores.durable(tmp_path)
    _plant_durable(stores, mark)
    assert sum(marker_bytes(tmp_path, [mark]).values()) > 0
    purge(RoutingMap.load(), "brightwater", saver=stores.saver, store=stores.store,
          base=stores.base)
    after = census([mark], saver=stores.saver, store=stores.store)
    left = marker_bytes(tmp_path, [mark])
    stores.close()
    assert after.holding() == 0
    assert left and set(left.values()) == {0}


# -- the ledger's rows (Chapter 15's own and context rows, read per build) --

CH15_ROWS = ("own.durability", "own.replay_effects", "own.resume_reconcile")


def _ledger_build(tmp_path: Path, durable: Durable | None = None, stores: Any = None) -> Any:
    from inquest.agent import build_inquest
    from inquest.fixtures import load_bundle
    from inquest.skills_drill import _model

    extra: dict[str, Any] = {}
    if stores is not None:
        extra = {"checkpointer": stores.saver, "store": stores.store}
    if durable is not None:
        from inquest.resume import action_keys

        extra["keys"] = action_keys(durable, "halyard:INC-001:ledger")
    return build_inquest(_model(), load_bundle("INC-001"), Sink(tmp_path / "sink"), **extra)


def _values(agent: Any) -> dict[str, str]:
    from inquest.ledger import inspect_defaults
    from inquest.skills_drill import _model

    return {r.id: r.value for r in inspect_defaults(_model(), agent)}


def test_the_ledger_reads_the_five_rows_per_build(tmp_path: Path) -> None:
    plain = _values(_ledger_build(tmp_path / "plain"))
    assert len(plain) == 53
    assert [plain[i] for i in ("context.checkpointer", "context.store", *CH15_ROWS)] == [
        "none", "none", "none passed", "no key", "none"]
    routed = _values(_ledger_build(tmp_path / "routed", stores=Stores.memory()))
    assert (routed["context.checkpointer"], routed["context.store"]) == ("InMemorySaver", "InMemoryStore")
    assert routed["own.resume_reconcile"] == "none"
    stores = Stores.durable(tmp_path / "stores").for_thread("halyard:INC-001:ledger")
    durable = _values(_ledger_build(tmp_path / "durable", Durable(), stores))
    assert durable["context.checkpointer"] == "SqliteSaver on checkpoints.sqlite"
    assert durable["context.store"] == "SqliteStore on store.sqlite"
    assert durable["own.durability"] == "sync on every invoke, the approval loop's resumes included"
    assert durable["own.replay_effects"].startswith("every action keyed <thread>:<tool call id>")
    assert durable["own.resume_reconcile"].startswith("inquest resume: a stopped run refused")
    # The drill's control key is read as what it is, not as the shipped key.
    minted = _values(_ledger_build(tmp_path / "minted", Durable(keyed="uuid"), stores))
    assert "a UUID minted in the graph" in minted["own.replay_effects"]


def test_the_committed_ledger_has_the_five_rows_decided() -> None:
    import yaml

    from inquest.diff import MODEL_ROWS

    root = Path(__file__).parents[1]
    rows = {r["id"]: r for r in yaml.safe_load((root / "ledger.yml").read_text(encoding="utf-8"))}
    assert len(rows) == 53
    assert sum(i not in MODEL_ROWS for i in rows) == 48
    decided = ("context.checkpointer", "context.store", *CH15_ROWS)
    for row_id, rule in zip(decided, ("R2", "R5", "R3", "R4", "R6")):
        row = rows[row_id]
        assert row["verdict"] == "override" and row_id not in MODEL_ROWS, row_id
        assert rule in row["evidence"], row_id
        assert row["evidence"].endswith("not decided by a live run"), row_id
        assert not row.get("stale"), row_id
    assert "against R3 as fixed" in rows["own.durability"]["evidence"]
    assert [rows[i]["value"] for i in decided] == ["none", "none", "none passed", "no key", "none"]
    ids = list(rows)
    assert ids[ids.index("context.checkpointer") + 1] == "context.store"
    start = ids.index(CH15_ROWS[0])
    assert tuple(ids[start:start + 3]) == CH15_ROWS
