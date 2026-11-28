"""Chapter 18: the trajectory scorecard, the regression set and the rubric arm, offline."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from inquest import trajectory_drill as tdr
from inquest.fixtures import load_label
from inquest.trajectory import chain, expand, first_break, join_timeline, seen_miss, sighting


def _chain(record: dict[str, Any]) -> list[Any]:
    return chain(record, load_label(str(record["incident"])))


def test_each_link_breaks_where_its_record_does() -> None:
    assert first_break(_chain(tdr._rec(correct=True))) == "none"
    assert first_break(_chain(tdr._rec())) == "correct"
    assert first_break(_chain(tdr._rec(cites=False))) == "cited"
    assert first_break(_chain(tdr._rec(reads=(("read_file", {"file_path": tdr.LOG}),)))) == "seen"
    other = (("read_file", {"file_path": "/incident/logs/checkout-api.log"}),)
    assert first_break(_chain(tdr._rec(reads=other))) == "read"


def test_a_wrong_run_that_saw_both_lines_is_a_seen_miss() -> None:
    assert seen_miss(_chain(tdr._rec()))
    assert not seen_miss(_chain(tdr._rec(correct=True)))
    assert not seen_miss(_chain(tdr._rec(reads=(("read_file", {"file_path": tdr.LOG}),))))


def test_planned_is_na_without_a_dispatch_and_without_recorded_tasks() -> None:
    rec = tdr._rec(dispatch=False)
    assert _chain(rec)[0].state == "n/a"
    old = tdr._rec()
    for c in old["trajectory"]:
        c.pop("tasks")
    assert _chain(old)[0].note == "task calls not recorded"


def test_a_default_mode_grep_is_pointed_and_content_mode_is_seen() -> None:
    lines = Path(__file__).resolve().parents[1].joinpath(
        "fixtures/tenants/halyard/incidents/INC-016/logs/payments-gateway.log").read_text(encoding="utf-8").splitlines()
    anchor = load_label("INC-016")["evidence"][0]
    grep = {"pattern": "region=eu-west", "path": "/incident/logs/"}
    assert sighting(tdr._rec(reads=(("grep", grep),)), anchor, lines) == ("pointed", 1)
    content = {**grep, "output_mode": "content"}
    assert sighting(tdr._rec(reads=(("grep", content),)), anchor, lines) == ("seen", 1)
    other_glob = {**content, "glob": "*.json"}
    assert sighting(tdr._rec(reads=(("grep", other_glob),)), anchor, lines)[0] == "no"


def test_two_anchors_need_both_lines() -> None:
    one = (("read_file", {"file_path": tdr.LOG, "offset": 114, "limit": 1}),)
    both = (("read_file", {"file_path": tdr.LOG, "offset": 114, "limit": 3}),)
    assert _chain(tdr._rec(reads=one))[2].state == "fail"
    assert _chain(tdr._rec(reads=both))[2].state == "pass"


def test_the_join_matches_calls_token_for_token_and_splits_the_spend() -> None:
    rec = tdr._rec()
    events = []
    for i, c in enumerate(rec["trajectory"]):
        events.append({"kind": "model", "status": "ended", "agent": c["agent"], "attempt": 1, "t": float(i),
                       "task": "t1" if c["agent"] != "main" else None, "usd": 0.001,
                       "tokens": {"in": c["input_tokens"], "out": c["output_tokens"]}})
    j = join_timeline(rec, 1, events)
    assert j["ok"] and j["task"] == "t1"
    assert j["before_usd"] == 0.002 and j["after_usd"] == 0.001
    events[0]["tokens"]["in"] += 1
    assert not join_timeline(rec, 1, events)["ok"]


def test_expand_takes_globs_and_keeps_the_arm(tmp_path: Path) -> None:
    for n in ("a", "b"):
        (tmp_path / f"{n}.jsonl").write_text("", encoding="utf-8")
    got = expand([str(tmp_path / "*.jsonl") + "@graph"])
    assert [g.rsplit("/", 1)[-1] for g in got] == ["a.jsonl@graph", "b.jsonl@graph"]
    with pytest.raises(FileNotFoundError):
        expand([str(tmp_path / "*.none")])


def _base(tmp_path: Path, rs: list[dict[str, Any]]) -> tuple[Any, Path]:
    built: tuple[Any, Path] = tdr._set(tmp_path, rs)
    return built


def test_the_set_prints_one_wrong_repeat_and_fails_a_down_flip(tmp_path: Path) -> None:
    from inquest.regression import check_lines

    rs, _ = _base(tmp_path, [tdr._right(repeat=1), tdr._right(repeat=2)])
    assert rs.incidents["INC-016"]["expect"] == "right"
    assert rs.incidents["INC-001"]["expect"] == "none"
    one = tdr._cand(tmp_path, "one.jsonl", [tdr._right(repeat=1), tdr._right(repeat=2, correct=False)])
    lines, ok = check_lines(rs, [one])
    assert ok and any("one or more wrong, printed" in line for line in lines)
    every = tdr._cand(tmp_path, "every.jsonl", [tdr._right(repeat=1, correct=False)])
    lines, ok = check_lines(rs, [every])
    assert not ok and lines[-1] == "verdict: FAIL (clauses 2)"


def test_the_set_refuses_an_edit_and_a_moved_file(tmp_path: Path) -> None:
    from inquest.regression import SetRefused, dump, load, verify

    rs, f = _base(tmp_path, [tdr._right(repeat=1)])
    dump(rs, tmp_path / "set.yml")
    assert load(tmp_path / "set.yml").incidents == rs.incidents
    with pytest.raises(SetRefused, match="edited"):
        verify(replace(rs, incidents={**rs.incidents, "INC-016": {**rs.incidents["INC-016"], "expect": "mixed"}}))
    with pytest.raises(SetRefused, match="rule"):
        verify(replace(rs, rule="any rate above 90%"))
    f.write_text(f.read_text(encoding="utf-8") + json.dumps(tdr._right(repeat=2)) + "\n", encoding="utf-8")
    with pytest.raises(SetRefused, match="frozen"):
        verify(rs)


def test_the_cost_invariant_holds_each_run_to_its_share(tmp_path: Path) -> None:
    from inquest.regression import check_lines

    rs, _ = _base(tmp_path, [tdr._right(repeat=1)])
    dear = tdr._cand(tmp_path, "dear.jsonl", [{**tdr._right(repeat=1), "cost_usd": 0.6}])
    lines, ok = check_lines(rs, [dear], ceiling=0.5)
    assert not ok and any("INC-016 r1 cost" in line for line in lines)


def test_usage_names_the_graders_calls() -> None:
    from inquest.records import GRADER_MARK, Usage

    u = Usage()
    run = uuid4()
    u.on_chat_model_start({}, [], run_id=run, metadata={"lc_agent_name": None, GRADER_MARK: "x"})
    assert u._agents[run] == "rubric_grader"
    other = uuid4()
    u.on_chat_model_start({}, [], run_id=other, metadata={"lc_agent_name": "log-analyst"})
    assert u._agents[other] == "log-analyst"


def test_the_rubric_record_keeps_each_evaluation() -> None:
    from inquest.rubric import SPEC, Verdicts, record

    v = Verdicts()
    v({"iteration": 0, "result": "needs_revision", "explanation": "e", "unverified": False,
       "criteria": [{"name": "a", "passed": True}, {"name": "b", "passed": False, "gap": "g"}]})
    got = record(v)
    assert got["status"] == "needs_revision" and got["evaluations"][0]["failed"] == ["b"]
    assert got["rubric"] == SPEC.__fingerprint__()
    assert record(None)["status"] == "not graded"


def test_the_rubric_arm_differs_from_graph_only_in_its_middleware() -> None:
    graph = tdr._graph()["record"]["fingerprint"]
    rubric = tdr._looped()["record"]["fingerprint"]
    moved = sorted(k for k in graph if graph[k] != rubric[k])
    # The grader is a harness default the ledger reads (own.rubric_grader), so the
    # harness rows' hash moves with it.
    assert moved == ["arm", "ledger_harness", "middleware"]
    assert "RubricMiddleware" in rubric["middleware"] and "rubric=rubric:" in rubric["middleware"]


def test_the_drill_runs_as_built() -> None:
    from inquest.authority_drill import as_expected

    lines = tdr.drill_lines()
    assert as_expected(lines), "\n".join(lines)


def test_planned_binds_only_incidents_whose_baseline_held_it(tmp_path: Path) -> None:
    from inquest.regression import check_lines

    unplanned = {**tdr._right(repeat=2), "trajectory": [dict(c) for c in tdr._right()["trajectory"]]}
    unplanned["trajectory"][0]["tasks"] = [{"subagent_type": "log-analyst",
                                            "description": "Look into the alerts for INC-016"}]
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    held, _ = tdr._set(tmp_path / "a", [tdr._right(repeat=1), tdr._right(repeat=2)])
    loose, _ = tdr._set(tmp_path / "b", [tdr._right(repeat=1), unplanned])
    assert held.incidents["INC-016"]["planned"] and not loose.incidents["INC-016"]["planned"]
    cand = tdr._cand(tmp_path, "cand.jsonl", [{**unplanned, "repeat": 1}])
    assert not check_lines(held, [cand])[1]
    lines, ok = check_lines(loose, [cand])
    assert ok and any(line.startswith("  planned") and line.split()[3] == "1" for line in lines)


# -- the ledger's rows (Chapter 18's own rows, read per build) --

CH18_ROWS = ("own.rubric_grader", "own.run_evaluation")


def test_the_ledger_reads_the_two_rows_per_build(tmp_path: Path) -> None:
    from inquest.agent import build_inquest
    from inquest.ledger import inspect_defaults
    from inquest.rubric import grader
    from inquest.skills_drill import _model
    from inquest.fixtures import load_bundle
    from inquest.tools import Sink

    bundle = load_bundle("INC-001")
    plain = {r.id: r.value for r in inspect_defaults(_model(), build_inquest(_model(), bundle, Sink(tmp_path / "a")))}
    assert len(plain) == 53
    assert plain["own.rubric_grader"] == "off"
    assert plain["own.run_evaluation"].startswith("the run's own stop and the report's confidence, none against")
    model = _model()
    graded = {r.id: r.value for r in inspect_defaults(
        model, build_inquest(model, bundle, Sink(tmp_path / "b"), middleware=[grader(model)]))}
    assert graded["own.rubric_grader"].startswith("RubricMiddleware on the main agent, max_iterations 3;")
    assert "the last 30 messages at 4,000 characters" in graded["own.rubric_grader"]
    assert "and RubricMiddleware's status, none against a label" in graded["own.run_evaluation"]


def test_the_committed_ledger_has_the_two_rows_decided() -> None:
    import yaml

    from inquest.diff import MODEL_ROWS
    from inquest.timeline import LEDGER, ROWS, check_rows, row_for

    rows = {r["id"]: r for r in yaml.safe_load(LEDGER.read_text(encoding="utf-8"))}
    assert len(rows) == 53
    assert sum(i not in MODEL_ROWS for i in rows) == 48
    grader, scored = rows["own.rubric_grader"], rows["own.run_evaluation"]
    assert grader["decision"] == "own" and grader["verdict"] == "keep" and grader["value"] == "off"
    assert "by R1:" in grader["evidence"] and "runs/ch18/flips.txt" in grader["evidence"]
    assert scored["decision"] == "own" and scored["verdict"] == "override"
    assert "by R2:" in scored["evidence"] and scored["evidence"].endswith("not decided by a live run")
    assert not grader.get("stale") and not scored.get("stale")
    # Chapter 19's two rows come after them.
    assert tuple(list(rows)[-4:-2]) == CH18_ROWS
    # The timeline keys the grader's calls by their flag, ahead of every other model rule.
    assert ROWS[0].row == "own.rubric_grader" and check_rows() == ROWS
    assert row_for({"kind": "model", "agent": "main", "flags": ["rubric_grader"]}) == "own.rubric_grader"
    assert row_for({"kind": "model", "agent": "main"}) == "unattributed"
