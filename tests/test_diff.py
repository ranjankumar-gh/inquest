"""The harness diff, offline: fingerprints, the guard, the floor, the cost meter."""

from __future__ import annotations

import json
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from inquest.profile import declared
from inquest.diff import (
    ARMS,
    CostCeiling,
    IncomparableRuns,
    check_ceiling,
    compare,
    floors,
    repeat_count,
    rescore,
    run_diff,
    scorecard,
)
from inquest.ledger import Row, merge
from inquest.records import Rate, Usage, price
from inquest.run import run_incident

from tests.fakes import final_report, scripted
from tests.test_reply_reader import block_reply

PRINT = {
    "model": "m-a",
    "provider": "ChatX x==1",
    "client_retries": "none",
    "ledger_model": "lm",
    "arm": "defaults",
    "middleware": "",
    "ledger_harness": "lh",
    "harness_retry": "retry(3, 5xx/429)",
    "versions": "v",
    "prompts": "p",
    "oracle": "o",
    "reader": "message.text",
}


def rec(incident: str, calls: int, **fp: str) -> dict[str, Any]:
    """A stored run record, as compare and scorecard read it."""
    return {
        "incident": incident,
        "model": fp.get("model", "m-a"),
        "error": None,
        "correct": True,
        "cites_evidence": True,
        "model_calls": calls,
        "input_tokens": calls * 1000,
        "output_tokens": 100,
        "cost_usd": calls / 1000,
        "seconds": 1.0,
        "fingerprint": {**PRINT, **fp, "incident": f"{incident}:h"},
    }


def delegating() -> list[AIMessage]:
    task = {"description": "read the logs", "subagent_type": "log-analyst"}
    search = {"service": "checkout-api", "pattern": "max=0"}
    return [
        AIMessage(content="", tool_calls=[{"name": "task", "args": task, "id": "t1"}]),
        AIMessage(
            content="", tool_calls=[{"name": "search_logs", "args": search, "id": "t2"}]
        ),
        AIMessage(content="max=0 from 10:03"),
        final_report("INC-001", "config_change", "checkout-api", "deploys.json"),
    ]


def test_the_record_keeps_reply_kind_trajectory_and_fingerprint(
    tmp_path: Path,
) -> None:
    record = run_incident(
        lambda: scripted(*delegating()),
        "scripted",
        "INC-001",
        sink_root=tmp_path,
        budget_path=None,
    )
    assert record.correct and record.content_kind == "str"
    assert record.reply.startswith('{"incident": "INC-001"')
    # The order Chapter 1's counts lost, with the agent that made each call.
    assert [(c["agent"], c["tools"]) for c in record.trajectory] == [
        ("main", ["task"]),
        ("log-analyst", ["search_logs"]),
        ("log-analyst", []),
        ("main", []),
    ]
    fp = record.fingerprint
    assert fp["arm"] == "defaults" and fp["reader"] == "message.text"
    assert fp["provider"].startswith("ScriptedModel ") and fp["middleware"] == ""
    assert fp["incident"].startswith("INC-001:")
    # Chapter 19: the environment matches the declared pin, read from pyproject.toml (a
    # candidate's, under INQUEST_PROJECT), so the test passes at any pin it is run under.
    assert f"deepagents=={declared()}" in fp["versions"]


def test_usage_reads_cache_tokens_and_the_meter_prices_them() -> None:
    usage = Usage()
    run_id = uuid4()
    usage.on_chat_model_start({}, [[]], run_id=run_id, metadata={})
    message = AIMessage(
        content="x",
        usage_metadata={
            "input_tokens": 10_000,
            "output_tokens": 500,
            "total_tokens": 10_500,
            "input_token_details": {"cache_read": 8_000, "cache_creation": 1_000},
        },
    )
    usage.on_llm_end(
        LLMResult(generations=[[ChatGeneration(message=message)]]), run_id=run_id
    )
    assert (usage.cache_read, usage.cache_write) == (8_000, 1_000)
    record = {
        "incident": "INC-001",
        "model": "claude-haiku-5-5",
        "largest_prompt": 10_000,
        "trajectory": usage.trajectory,
    }
    # 1,000 uncached at $0.10, 8,000 read at 0.1x, 1,000 written at 1.25x, 500 out.
    expected = (1_000 * 0.10 + 8_000 * 0.01 + 1_000 * 0.125 + 500 * 0.50) / 1e6
    assert price(record) == round(expected, 6)
    # Priced at the uncached rate, the same tokens cost more than twice as much.
    assert price(record, {"claude-haiku-5-5": Rate(0.10, 0.50)}) > 2 * expected


def test_each_call_is_priced_at_its_own_prompts_tier() -> None:
    calls = [
        {"input_tokens": 50_000, "output_tokens": 0},
        {"input_tokens": 150_000, "output_tokens": 0},
    ]
    record = {
        "incident": "INC-013",
        "model": "claude-haiku-5-5",
        "largest_prompt": 150_000,
        "trajectory": calls,
    }
    assert price(record) == round((50_000 * 0.10 + 150_000 * 0.50) / 1e6, 6)
    no_order = {**record, "trajectory": [], "input_tokens": 200_000, "output_tokens": 0}
    with pytest.raises(ValueError):
        price(no_order)


def test_the_guard_names_what_differs() -> None:
    a = [rec("INC-001", 9), rec("INC-001", 11)]
    assert compare(a, [rec("INC-001", 10)])["kind"] == "repeatability"
    arm = [rec("INC-001", 12, arm="x", middleware="X", ledger_harness="lh2")]
    assert compare(a, arm)["kind"] == "harness"
    # Another model is a second variable, not a kind of diff.
    b = [rec("INC-001", 13, model="m-b", provider="ChatY y==2", ledger_model="lm2")]
    with pytest.raises(IncomparableRuns) as model:
        compare(a, b)
    assert model.value.fields == ["ledger_model", "model", "provider"]
    with pytest.raises(IncomparableRuns) as reader:
        compare(a, [rec("INC-001", 9, reader="str(content)")])
    assert reader.value.fields == ["reader"]
    with pytest.raises(IncomparableRuns) as both:
        compare(a, [rec("INC-001", 9, arm="x", model="m-b")])
    assert both.value.fields == ["arm", "model"]
    with pytest.raises(IncomparableRuns):
        compare(a, [{**rec("INC-001", 9), "fingerprint": {}}])
    with pytest.raises(IncomparableRuns):
        compare(a + [rec("INC-001", 9, versions="w")], a)


def test_a_difference_is_marked_against_the_noise_floor() -> None:
    aa = [rec("INC-001", c) for c in (9, 10, 10, 10, 11, 10)]
    floor = floors(aa)
    assert floor["model_calls"]["INC-001"] == 0.2
    near = compare(aa, [rec("INC-001", 11, arm="x")], floor)["rows"][0]
    far = compare(aa, [rec("INC-001", 14, arm="x")], floor)["rows"][0]
    assert near["judged"]["model_calls"] == "inside" and near["inside"]
    assert far["judged"]["model_calls"] == "outside" and not far["inside"]
    assert far["model_calls_delta"] == 0.4 and far["cost_x"] == 1.4


def test_the_repeat_count_comes_from_the_aa_spread() -> None:
    steady = [rec("INC-001", 10) for _ in range(6)]
    wide = [rec("INC-016", c) for c in (4, 6, 8, 10, 12, 30)]
    counts = repeat_count(steady + wide)
    assert counts["easy"]["k"] == 1
    assert counts["hard"]["false_rate"][1]["model_calls"] > 0.1
    assert counts["hard"]["k"] is None or counts["hard"]["k"] > 1


def test_the_scorecard_is_per_grade_with_inc_013_apart() -> None:
    records = [rec("INC-001", 9), rec("INC-008", 12), rec("INC-013", 30)]
    records.append({**rec("INC-016", 20), "error": "HTTPError: 500"})
    card = scorecard(records, apart=("INC-013",))
    assert set(card) == {"easy", "medium", "INC-013", "hard"}
    assert card["hard"]["incidents"]["INC-016"]["errors_excluded"] == 1
    assert card["easy"]["summary"]["correct"] == "1/1"


def test_the_ceiling_refuses_before_any_run(tmp_path: Path) -> None:
    with pytest.raises(CostCeiling):
        check_ceiling(planned=100, per_run=0.04, spent=1.5)

    def no_model() -> Any:
        raise AssertionError("a refused diff must not build a model")

    baseline = [rec(i, 10) for i in ("INC-001", "INC-002") for _ in range(6)]
    for r in baseline:
        r["cost_usd"] = 1.0
    with pytest.raises(CostCeiling):
        run_diff(
            no_model,
            "m-a",
            ARMS["completion-check"],
            tmp_path / "out.jsonl",
            baseline,
            floors(baseline),
            incidents=["INC-001", "INC-002"],
            budget_path=None,
        )


def test_the_completion_check_asks_once_for_a_missing_report(tmp_path: Path) -> None:
    def script() -> Any:
        return scripted(
            AIMessage(content="The pool is exhausted."),
            final_report("INC-001", "config_change", "checkout-api", "deploys.json"),
        )

    plain = run_incident(script, "scripted", "INC-001", budget_path=None)
    checked = run_incident(
        script,
        "scripted",
        "INC-001",
        config="completion-check",
        middleware=ARMS["completion-check"].middleware(),
        budget_path=None,
        sink_root=tmp_path,
    )
    assert (plain.parsed, plain.model_calls) == (False, 1)
    assert (checked.parsed, checked.correct, checked.model_calls) == (True, True, 2)
    assert plain.fingerprint["ledger_harness"] != checked.fingerprint["ledger_harness"]
    assert checked.fingerprint["middleware"] == "CompletionCheck"


def test_the_completion_check_gives_up_after_one_ask(tmp_path: Path) -> None:
    record = run_incident(
        lambda: scripted(AIMessage(content="no idea"), AIMessage(content="still none")),
        "scripted",
        "INC-001",
        middleware=ARMS["completion-check"].middleware(),
        budget_path=None,
        sink_root=tmp_path,
    )
    assert record.error is None and record.model_calls == 2 and not record.parsed


def test_the_ledger_gains_the_stop_condition_row_and_keeps_verdicts(
    tmp_path: Path,
) -> None:
    from inquest.agent import build_inquest
    from inquest.completion import CompletionCheck
    from inquest.fixtures import load_bundle
    from inquest.ledger import inspect_defaults
    from inquest.tools import Sink

    model = scripted()
    bundle = load_bundle("INC-001")
    plain = build_inquest(model, bundle, Sink(tmp_path))
    checked = build_inquest(
        model, bundle, Sink(tmp_path), middleware=[CompletionCheck()]
    )
    rows = {r.id: r for r in inspect_defaults(model, plain)}
    assert rows["own.stop_condition"].value == "no tool call ends the run"
    assert rows["own.model_retry"].value.endswith("does not retry")
    other = {r.id: r for r in inspect_defaults(model, checked)}
    assert other["own.stop_condition"].value.startswith("completion check")
    path = tmp_path / "ledger.yml"
    merge([Row("a", "own", "d", "1", "w", verdict="keep")], path)
    assert merge([Row("a", "own", "d", "1", "w")], path)[0]["verdict"] == "keep"


def test_the_same_replies_scored_by_two_readers(tmp_path: Path) -> None:
    record = run_incident(
        lambda: scripted(block_reply(None)),
        "claude-haiku-5-5",
        "INC-001",
        sink_root=tmp_path,
        budget_path=None,
    )
    stored = [asdict(record)]
    assert record.content_kind == "blocks"
    as_str, as_text = rescore(stored, "str(content)"), rescore(stored, "message.text")
    assert (as_str[0]["correct"], as_str[0]["cites_evidence"]) == (True, False)
    assert (as_text[0]["correct"], as_text[0]["cites_evidence"]) == (True, True)
    # The diff the guard refuses: the reader is a second variable.
    with pytest.raises(IncomparableRuns) as refused:
        compare(as_str, as_text)
    assert refused.value.fields == ["reader"]


def test_run_diff_runs_the_arm_and_a_third_repeat_inside_the_floor(
    tmp_path: Path,
) -> None:
    def script() -> Any:
        return scripted(
            final_report("INC-001", "config_change", "checkout-api", "deploys.json")
        )

    base = [
        asdict(
            run_incident(script, "scripted", "INC-001", arm=a, budget_path=None)
        )
        # Eight runs: one sentinel is calibrated at (0 + 1) / (8 + 2) = 0.10, so the
        # rule has a threshold (m = 1); six would leave it at 0.125 and refuse.
        for a in ("A", "A2") * 4
    ]
    out = tmp_path / "diff.jsonl"
    result = run_diff(
        script,
        "scripted",
        ARMS["completion-check"],
        out,
        base,
        floors(base),
        incidents=["INC-001"],
        sentinels=("INC-001",),
        budget_path=None,
    )
    assert result["kind"] == "harness"
    assert set(result["differing"]) == {"arm", "middleware", "ledger_harness"}
    row = result["rows"][0]
    # One call each way: inside the floor, so the arm got its third repeat.
    assert row["inside"] and row["runs"] == [8, 3]
    # The warm-up, the sentinel, two repeats and the third.
    arms = [json.loads(line)["arm"] for line in out.read_text("utf-8").splitlines()]
    assert arms == ["warmup", "sentinel", *["completion-check"] * 3]


def test_the_resolvable_effect_is_an_output_of_the_aa() -> None:
    from inquest.diff import resolvable

    steady = [rec("INC-001", 10) for _ in range(6)]
    # Calls narrow enough to resolve at some effect; input tokens never.
    medium = [rec("INC-008", c) for c in (8, 9, 10, 10, 11, 12)]
    for r, tokens in zip(medium, (1, 1, 1, 100, 100, 100)):
        r["input_tokens"] = tokens * 1000
    out = resolvable(steady + medium)
    assert out["easy"]["model_calls"] == {"effect": 0.25, "k": 1}
    assert out["easy"]["input_tokens"] == {"effect": 0.25, "k": 1}
    assert out["medium"]["model_calls"]["effect"] is not None
    assert out["medium"]["input_tokens"] == {"effect": None, "k": None}
    counts = repeat_count(steady + medium)
    assert counts["medium"]["k_by_field"]["input_tokens"] is None
    assert counts["medium"]["k"] is None


def test_inquest_floor_prints_the_resolvable_effect(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from inquest.cli import main
    from inquest.records import RunRecord

    path = tmp_path / "aa.jsonl"
    fields = set(RunRecord.__dataclass_fields__)
    path.write_text(
        "".join(
            json.dumps({k: v for k, v in rec("INC-001", c).items() if k in fields})
            + "\n"
            for c in (9, 10, 10, 10, 11, 10)
        ),
        encoding="utf-8",
    )
    out = tmp_path / "floor.txt"
    assert main(["floor", str(path), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "smallest resolvable effect" in printed
    assert "easy: model_calls: 25% at k=1" in printed
    assert out.read_text("utf-8").strip() == printed.strip()


def test_verify_before_stop_asks_once_on_every_run(tmp_path: Path) -> None:
    from inquest.agent import build_inquest
    from inquest.completion import VERIFY
    from inquest.fixtures import load_bundle
    from inquest.ledger import inspect_defaults
    from inquest.tools import Sink

    def script() -> Any:
        return scripted(
            final_report("INC-001", "dependency", "checkout-api", "deploys.json"),
            final_report("INC-001", "config_change", "checkout-api", "deploys.json"),
        )

    record = run_incident(
        script,
        "scripted",
        "INC-001",
        config="verify-before-stop",
        middleware=ARMS["verify-before-stop"].middleware(),
        budget_path=None,
        sink_root=tmp_path,
    )
    # A parsed report is still sent back once; the re-checked one ends the run.
    assert record.error is None and record.model_calls == 2
    assert record.parsed and record.correct
    assert record.fingerprint["middleware"] == "CompletionCheck"
    model = scripted()
    agent = build_inquest(
        model,
        load_bundle("INC-001"),
        Sink(tmp_path),
        middleware=ARMS["verify-before-stop"].middleware(),
    )
    row = {r.id: r for r in inspect_defaults(model, agent)}["own.stop_condition"]
    assert row.value.startswith("verify before stop")
    assert "re-check" in VERIFY


def test_chapter_3_batches_leave_inc_013_out() -> None:
    from inquest.cli import EXCLUDE, _incidents
    from inquest.diff import MEASURED_LATER

    chosen = _incidents("all", EXCLUDE)
    assert len(chosen) == 19 and "INC-013" not in chosen
    assert EXCLUDE.split(",") == list(MEASURED_LATER)
    assert len(_incidents("all", "")) == 20


def test_the_chapter_spend_counts_every_record_file(tmp_path: Path) -> None:
    from inquest.diff import chapter_spent

    for name in ("aa-gpt-oss-20b.jsonl", "aa.jsonl"):
        (tmp_path / name).write_text(
            json.dumps({**rec("INC-001", 1), "model": "gpt-oss:20b-cloud",
                        "largest_prompt": 1000, "input_tokens": 1_000_000,
                        "output_tokens": 0}) + "\n",
            encoding="utf-8",
        )
    # $0.07 per million input tokens, in each file.
    assert chapter_spent(tmp_path) == 0.14


def test_the_chapter_spend_skips_jsonl_that_is_not_a_run_record(tmp_path: Path) -> None:
    """Chapter 11 keeps the drill's memory proposals beside its run records; they
    name no model and cost nothing, and the ceiling check must not trip on them."""
    from inquest.diff import chapter_spent

    (tmp_path / "aa.jsonl").write_text(
        json.dumps({**rec("INC-001", 1), "model": "gpt-oss:20b-cloud",
                    "largest_prompt": 1000, "input_tokens": 1_000_000,
                    "output_tokens": 0}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "drill-proposals.jsonl").write_text(
        json.dumps({"agent": "main", "path": "/memories/AGENTS.md", "diff": "+x"}) + "\n",
        encoding="utf-8",
    )
    assert chapter_spent(tmp_path) == 0.07


def _calls(n: int, incident: str) -> Any:
    """A scripted run of N model calls: N-1 directory listings, then a report."""
    steps = [
        AIMessage(content="", tool_calls=[
            {"name": "ls", "args": {"path": "/"}, "id": f"t{i}"}
        ])
        for i in range(n - 1)
    ]
    return scripted(
        *steps, final_report(incident, "config_change", "checkout-api", "x.json")
    )


SENTINEL_SET = ("INC-001", "INC-002", "INC-003")


def _sentinel_baseline() -> list[dict[str, Any]]:
    # Each incident: five runs of 2 calls and one of 3. Leave one out, the 3-call
    # run lands outside a floor of 0, so p = 1/6 per sentinel.
    return [
        asdict(
            run_incident(lambda: _calls(n, i), "scripted", i, arm=a, budget_path=None)
        )
        for i in SENTINEL_SET
        for n, a in zip((2, 2, 2, 2, 2, 3), ("A", "A2") * 3)
    ]


def _diff_with_sentinels(
    tmp_path: Path, base: list[dict[str, Any]], sentinel_calls: tuple[int, ...]
) -> dict[str, Any]:
    # The warm-up, the three sentinels in order, then one arm run.
    queue = [(2, "INC-001"), *zip(sentinel_calls, SENTINEL_SET), (2, "INC-001")]

    def make() -> Any:
        n, incident = queue.pop(0)
        return _calls(n, incident)

    return run_diff(
        make,
        "scripted",
        ARMS["completion-check"],
        tmp_path / "diff.jsonl",
        base,
        floors(base),
        incidents=["INC-001"],
        repeats=1,
        third_inside=False,
        sentinels=SENTINEL_SET,
        budget_path=None,
    )


def test_the_sentinel_threshold_is_calibrated_on_the_aa(tmp_path: Path) -> None:
    from inquest.diff import at_least, sentinel_rates, sentinel_threshold

    base = _sentinel_baseline()
    # Judged against the floor the live check uses (0.5 here, from the 3-call
    # run), no left-out run is outside: 0 of 6, smoothed to (0 + 1) / (6 + 2).
    p = sentinel_rates(base, SENTINEL_SET, floors(base))
    assert p == {i: 0.125 for i in SENTINEL_SET}
    # P(>= 1 of 3) = 1 - (5/6)^3 = 0.42; P(>= 2) = 0.074, under 10%.
    assert round(at_least([1 / 6] * 3, 1), 3) == 0.421
    assert round(at_least([1 / 6] * 3, 2), 3) == 0.074
    assert sentinel_threshold(list(p.values())) == 2
    assert sentinel_threshold([0.0, 0.0, 0.0]) == 1
    assert sentinel_threshold([0.9, 0.9, 0.9]) is None
    # One sentinel outside (4 calls against a median of 2 and a floor of 0.5): the
    # old rule refused; the calibrated one runs the arm.
    result = _diff_with_sentinels(tmp_path, base, (4, 2, 2))
    gate = result["sentinel"]
    assert gate["m"] == 2 and gate["outside"] == ["INC-001"]
    assert result["rows"][0]["runs"] == [6, 1]


def test_sentinel_rates_judge_against_the_floor_the_check_uses() -> None:
    from inquest.diff import sentinel_rates

    base = _sentinel_baseline()
    # A floor of 0: only the 3-call run is outside the others' median, 1 of 6,
    # smoothed to (1 + 1) / (6 + 2). Three runs never claim a chance of 0.
    zero = {n: {i: 0.0 for i in SENTINEL_SET} for n in ("model_calls", "input_tokens")}
    assert sentinel_rates(base, SENTINEL_SET, zero) == {i: 0.25 for i in SENTINEL_SET}
    assert sentinel_rates(base[:3], SENTINEL_SET[:1], zero) == {SENTINEL_SET[0]: 0.2}


def test_a_sentinel_rule_that_cannot_fire_refuses_before_any_run(
    tmp_path: Path,
) -> None:
    from inquest.diff import SentinelOff

    # Every left-out run differs from the others' median against a floor of 0:
    # 6 of 6, smoothed 0.875, so even three outside is likely: no threshold.
    noisy = [
        asdict(
            run_incident(
                partial(_calls, n, i), "scripted", i, arm="A", budget_path=None
            )
        )
        for i in SENTINEL_SET
        for n in (2, 3, 4, 5, 6, 7)
    ]
    zero = {n: {i: 0.0 for i in [*SENTINEL_SET, "INC-001"]} for n in ("model_calls", "input_tokens")}
    with pytest.raises(SentinelOff) as off:
        run_diff(
            lambda: pytest.fail("no model may be built"),
            "scripted",
            ARMS["completion-check"],
            tmp_path / "diff.jsonl",
            noisy,
            zero,
            incidents=["INC-001"],
            repeats=1,
            third_inside=False,
            sentinels=SENTINEL_SET,
            budget_path=None,
        )
    assert off.value.check["m"] is None
    assert not (tmp_path / "diff.jsonl").exists()


def test_the_calibrated_sentinel_fires_at_its_threshold(tmp_path: Path) -> None:
    from inquest.diff import StaleBaseline

    with pytest.raises(StaleBaseline) as stale:
        _diff_with_sentinels(tmp_path, _sentinel_baseline(), (4, 4, 2))
    assert stale.value.check["outside"] == ["INC-001", "INC-002"]
    assert stale.value.check["m"] == 2
    # The arm never ran: the warm-up and three sentinels only.
    assert len((tmp_path / "diff.jsonl").read_text("utf-8").splitlines()) == 4


def test_the_diff_printout_states_the_calibration_and_each_grade(
    tmp_path: Path,
) -> None:
    from inquest.cli import _grade_lines, _sentinel_lines
    from inquest.diff import grade_compare

    base = _sentinel_baseline()
    result = _diff_with_sentinels(tmp_path, base, (4, 2, 2))
    lines = _sentinel_lines(result["sentinel"])
    assert "INC-001 p=0.125" in lines[0] and "threshold m=2" in lines[1]
    assert "leave-one-out on the baseline, against the A/A floor" in lines[0]
    assert lines[-1] == "sentinels outside: 1 of 3 (INC-001)"
    arm = [r for r in map(json.loads, (tmp_path / "diff.jsonl").read_text(
        "utf-8").splitlines()) if r["arm"] == "completion-check"]
    grades = grade_compare(result, base, arm, base)
    easy = grades["easy"]
    assert easy["runs"] == [6, 1] and easy["model_calls"]["delta"] == 0.0
    assert easy["model_calls"]["judged"] in {"inside", "unresolvable"}
    printed = "\n".join(_grade_lines(grades))
    assert "[easy]" in printed and "as plain input" in printed


def test_a_prompt_change_is_accepted_only_for_an_arm_that_declares_its_prompt() -> None:
    # Chapter 13: the approval arm declares its own main prompt, so its prompt hash
    # may differ from the baseline's; any other arm's prompt change is refused.
    base = [rec("INC-001", 9), rec("INC-001", 11)]
    declared = [rec("INC-001", 12, arm="approval", prompts="p2",
                    middleware="ScopeTools,interrupt_on=gates:page_oncall,main_prompt=prompt:abc")]
    assert compare(base, declared)["kind"] == "harness"
    undeclared = [rec("INC-001", 12, arm="x", middleware="X", prompts="p2")]
    with pytest.raises(IncomparableRuns) as refused:
        compare(base, undeclared)
    assert refused.value.fields == ["arm", "middleware", "prompts"]
