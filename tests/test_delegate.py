"""Chapter 8: delegation. Who holds which tool, the general-purpose subagent and its
switch, the delegation drill with its negative controls, the per-spec model= key,
the report recorder, the census and the subagent cost sheet, the two arms, and
--resume. All offline, on scripted models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from inquest.agent import MAIN_PROMPT, build_inquest
from inquest.delegate import (
    CLAIMS,
    DELEGATION_SENTENCE,
    DRILL_BUILDS,
    DRILL_CONTROLS,
    GENERAL_PURPOSE,
    agent_models,
    agent_profiles,
    delegate_drill,
    inline_prompt,
    no_general_purpose,
    overlap,
    profile_key,
    task_agents,
    tools_held,
)
from inquest.diff import ARMS, arm_routes
from inquest.fixtures import load_bundle
from inquest.tools import Sink
from tests.fakes import final_report, scripted

ROOT = Path(__file__).resolve().parents[1]
DELEGATED = {"search_logs", "list_deploys", "list_changes", "query_metrics"}


def _report() -> AIMessage:
    return final_report("INC-001", "config_change", "checkout-api", "deploys.json")


def _built(tmp_path: Path, **kw: Any) -> Any:
    return build_inquest(
        scripted(_report()), load_bundle("INC-001"), Sink(tmp_path), **kw
    )


# ---- who holds what, read from the built graph -----------------------------------


def test_the_main_agent_holds_every_tool_it_delegates_by_default(
    tmp_path: Path,
) -> None:
    agent = _built(tmp_path)
    held = tools_held(agent)
    assert DELEGATED <= set(held["main"])
    assert overlap(agent) == sorted(DELEGATED)
    # The general-purpose subagent inherits the main list, the three actions included.
    assert {"page_oncall", "post_postmortem", "set_incident_status"} <= set(
        held[GENERAL_PURPOSE]
    )


def test_scoping_reaches_main_and_general_purpose_not_the_declared_subagents(
    tmp_path: Path,
) -> None:
    held = tools_held(_built(tmp_path, main_tools="scoped"))
    assert not DELEGATED & set(held["main"])
    assert not DELEGATED & set(held[GENERAL_PURPOSE])
    assert "search_logs" in held["log-analyst"]
    assert {"list_deploys", "list_changes"} <= set(held["deploy-historian"])
    assert "query_metrics" in held["metrics-reader"]
    # It keeps the file tools, task and the actions.
    assert {"read_file", "grep", "task", "page_oncall"} <= set(held["main"])
    with pytest.raises(ValueError):
        _built(tmp_path, main_tools="some")


def test_inline_has_no_task_tool_and_no_delegation_sentence(tmp_path: Path) -> None:
    agent = _built(tmp_path, delegate=False)
    assert task_agents(agent) == []
    assert "task" not in tools_held(agent)["main"]
    assert DELEGATION_SENTENCE in MAIN_PROMPT
    expected = MAIN_PROMPT.replace(DELEGATION_SENTENCE, "").replace(
        " and your subagents", ""
    )
    assert inline_prompt() == expected
    assert "log-analyst" not in inline_prompt()
    assert "and your subagents" not in inline_prompt()
    assert "Use the tools to find the\nroot cause. Keep notes" in inline_prompt()
    # MAIN_PROMPT itself is unchanged.
    assert "Use the tools and your subagents to find the" in MAIN_PROMPT


def test_the_switch_is_registered_for_the_build_only(tmp_path: Path) -> None:
    from deepagents.profiles.harness import harness_profiles as registry

    model = scripted(_report())
    key = profile_key(model)
    assert key not in registry._HARNESS_PROFILES
    agent = _built(tmp_path, general_purpose=False)
    assert task_agents(agent) == ["log-analyst", "deploy-historian", "metrics-reader"]
    assert key not in registry._HARNESS_PROFILES
    assert GENERAL_PURPOSE in task_agents(_built(tmp_path))
    # Left registered, it reaches the next build of that model: the control's harm.
    try:
        with no_general_purpose(model, remove=False):
            pass
        assert GENERAL_PURPOSE not in task_agents(_built(tmp_path))
    finally:
        registry._HARNESS_PROFILES.pop(key, None)
    assert GENERAL_PURPOSE in task_agents(_built(tmp_path))


def test_the_book_model_has_no_built_in_harness_profile() -> None:
    from deepagents.profiles.harness import harness_profiles as registry

    from inquest.cli import DEFAULT_MODEL, _offline_client

    registry._ensure_harness_profiles_loaded()
    key = profile_key(_offline_client(DEFAULT_MODEL))
    assert key == f"anthropic:{DEFAULT_MODEL}"
    assert key not in registry._HARNESS_PROFILES
    assert "anthropic" not in registry._HARNESS_PROFILES


def test_the_ledger_reads_the_four_delegate_rows_per_build(tmp_path: Path) -> None:
    from inquest.diff import MODEL_ROWS
    from inquest.ledger import inspect_defaults

    model = scripted(_report())

    def rows(name: str, **kw: Any) -> dict[str, str]:
        built = _built(tmp_path / name, **kw)
        return {
            r.id: r.value
            for r in inspect_defaults(model, built)
            # Chapter 8's four; Chapter 9's async rows are read in test_async.
            if r.id.startswith("delegate.") and not r.id.startswith("delegate.async_")
        }

    default = rows("default")
    assert set(default) == {
        "delegate.general_purpose_subagent",
        "delegate.subagent_tools",
        "delegate.main_tools",
        "delegate.subagent_model",
    }
    assert not set(default) & MODEL_ROWS
    assert default["delegate.general_purpose_subagent"] == "present, 15 tools"
    assert default["delegate.main_tools"] == (
        "main holds list_changes, list_deploys, query_metrics, search_logs"
    )
    assert default["delegate.subagent_model"] == "main's model on all 4 agents"
    assert "log-analyst: filesystem tools + 1 more" in default["delegate.subagent_tools"]
    scoped = rows("scoped", main_tools="scoped")
    assert scoped["delegate.main_tools"] == "no overlap"
    assert scoped["delegate.general_purpose_subagent"] == "present, 11 tools"
    assert rows("no-gp", general_purpose=False)[
        "delegate.general_purpose_subagent"
    ] == "absent"
    assert rows("inline", delegate=False) == {
        "delegate.general_purpose_subagent": "absent",
        "delegate.subagent_tools": "no subagents",
        "delegate.main_tools": "no overlap",
        "delegate.subagent_model": "no subagents",
    }


def test_the_committed_ledger_has_the_four_delegate_rows_decided() -> None:
    import yaml

    rows = {
        r["id"]: r
        for r in yaml.safe_load((ROOT / "ledger.yml").read_text(encoding="utf-8"))
    }
    assert len(rows) == 27
    verdicts = {
        "delegate.general_purpose_subagent": "override",
        "delegate.subagent_tools": "keep",
        "delegate.main_tools": "override",
        "delegate.subagent_model": "keep",
    }
    for row_id, verdict in verdicts.items():
        assert rows[row_id]["verdict"] == verdict, row_id
        assert "runs/ch08/" in rows[row_id]["evidence"]
        assert not rows[row_id].get("stale")


# ---- the drill ----------------------------------------------------------------


def test_the_drill_fails_the_default_passes_each_override_fails_each_control() -> None:
    results = {name: (checks, passed) for name, checks, passed in delegate_drill()}
    assert set(results) == {*DRILL_BUILDS, *DRILL_CONTROLS}
    assert not results["default (workspace-provenance)"][1]
    for name in ("scoped main", "no general-purpose", "inline"):
        assert results[name][1], (name, results[name][0])
    for name in DRILL_CONTROLS:
        assert not results[name][1], name
    # Each control fails the check it was built to fail.
    assert not results["control: a spec named general-purpose"][0][
        "general-purpose absent from the task list"
    ]
    assert not results["control: the profile left registered"][0][
        "the switch does not outlive its build"
    ]
    assert not results["control: scoping on the subagent list"][0][
        "main holds no subagent tool"
    ]
    assert set(CLAIMS) == set(results)


def test_a_spec_model_gets_its_own_model_and_that_models_profile(
    tmp_path: Path,
) -> None:
    from inquest.cli import DEFAULT_MODEL, _offline_client
    from inquest.delegate import OTHER_MODEL

    agent = build_inquest(
        _offline_client(DEFAULT_MODEL),
        load_bundle("INC-001"),
        Sink(tmp_path),
        subagent_overrides={
            "deploy-historian": {"model": _offline_client(OTHER_MODEL)}
        },
    )
    models = agent_models(agent)
    assert models["deploy-historian"] == OTHER_MODEL
    assert {m for k, m in models.items() if k != "deploy-historian"} == {DEFAULT_MODEL}
    profiles = agent_profiles(agent)
    assert profiles["deploy-historian"].startswith("a harness profile")
    assert profiles["main"] == "no harness profile"


# ---- the arms ---------------------------------------------------------------------


def _run(name: str, tmp_path: Path, script: list[AIMessage]) -> Any:
    from inquest.run import run_incident

    arm = ARMS[name]
    return run_incident(
        lambda: scripted(*script),
        "scripted",
        "INC-001",
        arm=name,
        config=name,
        context=arm.context,
        routes=arm_routes(arm),
        budget_path=None,
        sink_root=tmp_path / name,
        **arm.overrides,
    )


def test_each_arm_differs_from_workspace_provenance_in_arm_fields_only(
    tmp_path: Path,
) -> None:
    from inquest.diff import ARM_FIELDS

    prints = {
        n: _run(n, tmp_path, [_report()]).fingerprint
        for n in ("workspace-provenance", "scoped-main", "inline")
    }
    base = prints["workspace-provenance"]
    for name, flag in (
        ("scoped-main", "main_tools=scoped"),
        ("inline", "delegate=False"),
    ):
        differ = {k for k in base if base[k] != prints[name][k]}
        assert differ <= set(ARM_FIELDS), differ
        assert flag in prints[name]["middleware"]
        # The prompts hash covers the book's declared prompts; the inline arm's
        # prompt change is named by its flag in the middleware field.
        assert prints[name]["prompts"] == base["prompts"]
    # The general-purpose row reads the task tool, which inline does not have.
    assert prints["inline"]["ledger_harness"] != base["ledger_harness"]


def test_the_recorder_keeps_each_report_as_the_main_agent_received_it(
    tmp_path: Path,
) -> None:
    task = {
        "subagent_type": "log-analyst",
        "description": "search the checkout-api log",
    }
    script = [
        AIMessage(content="", tool_calls=[{"name": "task", "args": task, "id": "t1"}]),
        AIMessage(content="checkout-api: 5xx since 10:03"),
        _report(),
    ]
    record = _run("workspace-provenance", tmp_path, script)
    assert record.error is None, record.error
    assert len(record.reports) == 1
    rep = record.reports[0]
    assert rep["subagent_type"] == "log-analyst"
    # Outermost, it sees the provenance envelope around the report.
    assert rep["chars"] > len("checkout-api: 5xx since 10:03") + 40


def test_the_recorder_changes_no_ledger_row(tmp_path: Path) -> None:
    from inquest.ledger import inspect_defaults
    from inquest.records import ReportsRecorder

    model = scripted(_report())
    plain = inspect_defaults(model, _built(tmp_path / "a"))
    recorded = inspect_defaults(
        model, _built(tmp_path / "b", middleware=[ReportsRecorder()])
    )
    assert [(r.id, r.value) for r in plain] == [(r.id, r.value) for r in recorded]


# ---- the census and the cost sheet --------------------------------------------------


def test_the_delegation_census_matches_the_committed_records() -> None:
    from inquest.cost import census_delegate

    text = "\n".join(census_delegate(ROOT))
    assert "warm-ups left out: 786 in 21 files" in text
    assert (
        "log-analyst 51.5%, main 28.4%, metrics-reader 13.2%, deploy-historian 6.9%"
        in text
    )
    assert (
        "log-analyst 43.2%, main 34.1%, metrics-reader 14.4%, deploy-historian 8.3%"
        in text
    )
    assert "log-analyst starts: 54; first call warm in 54 of 54" in text
    assert text.count("runs reaching the general-purpose subagent: 0") == 2
    assert "main-agent calls to a subagent's own tool: 82 in 37 runs" in text
    assert (
        "double read: 40 of 60 runs; reads by kind: log 118, history 1, metric 16"
        in text
    )


def _call(agent: str, tools: list[str], prompt: int, **kw: Any) -> dict[str, Any]:
    return {
        "agent": agent,
        "tools": tools,
        "input_tokens": prompt,
        "output_tokens": 100,
        "cache_read": kw.get("read", 0),
        "cache_write": 0,
        "reads": kw.get("reads", []),
        "tasks": kw.get("tasks", []),
    }


def _record(reports: list[dict[str, Any]] | None) -> dict[str, Any]:
    traj = [
        _call(
            "main",
            ["task", "task"],
            5000,
            tasks=[
                {"subagent_type": "log-analyst", "description": "d"},
                {"subagent_type": "metrics-reader", "description": "d"},
            ],
        ),
        _call("log-analyst", ["search_logs"], 3600, read=3500),
        _call("metrics-reader", ["query_metrics"], 3500, read=3400),
        _call("log-analyst", [], 6000, read=3600),
        _call("metrics-reader", [], 5000, read=3500),
        _call(
            "main",
            ["read_file"],
            8000,
            read=5000,
            reads=[
                {
                    "tool": "read_file",
                    "args": {"file_path": "/incident/logs/checkout-api.log"},
                }
            ],
        ),
        _call("main", [], 9000, read=8000),
    ]
    r: dict[str, Any] = {
        "incident": "INC-001",
        "arm": "x",
        "model": "claude-haiku-5-5",
        "error": None,
        "trajectory": traj,
    }
    if reports is not None:
        r["reports"] = reports
    return r


def test_the_cost_sheet_moves_main_lines_to_the_subagent_and_keeps_the_total() -> None:
    from inquest.cost import cost_sheet, delegation
    from inquest.records import price

    r = _record(
        [
            {"subagent_type": "log-analyst", "chars": 1960},
            {"subagent_type": "metrics-reader", "chars": 980},
        ]
    )
    d = delegation(r)
    assert [s for s, _ in d.starts] == ["log-analyst", "metrics-reader"]
    assert d.double == [(5, "log-analyst", "log", "read_file")]
    sheet = cost_sheet([r], ratio=1.96)
    la, mr = sheet["log-analyst"], sheet["metrics-reader"]
    # The dispatch turn is split by its two task calls; the re-read goes to its owner.
    assert la.dispatch == pytest.approx(mr.dispatch)
    assert la.double > 0 and mr.double == 0 and la.double_reads == 1
    # 1,000 report tokens carried on 2 later main calls at the cache-read rate.
    assert la.carry == pytest.approx(1000 * 2 * 0.10 * 0.1 / 1e6)
    assert la.preambles == [3600]
    total = sum(ln.own for ln in sheet.values()) + sum(
        ln.dispatch + (ln.carry or 0.0) + ln.double for ln in sheet.values()
    )
    assert total == pytest.approx(price(r))


def test_a_record_without_reports_prints_the_carry_as_not_recorded() -> None:
    from inquest.cost import cost_sheet

    assert cost_sheet([_record(None)])["log-analyst"].carry is None


# ---- --resume ----------------------------------------------------------------------


def _calls(n: int) -> Any:
    steps = [
        AIMessage(
            content="",
            tool_calls=[{"name": "ls", "args": {"path": "/"}, "id": f"t{i}"}],
        )
        for i in range(n - 1)
    ]
    return scripted(*steps, _report())


def _baseline() -> list[dict[str, Any]]:
    from dataclasses import asdict

    from inquest.run import run_incident

    return [
        asdict(run_incident(lambda: _calls(2), "scripted", i, arm=a, budget_path=None))
        for i in ("INC-001", "INC-002")
        for a in ("A", "A2") * 4
    ]


def _diff(out: Path, base: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
    from inquest.diff import floors, run_diff

    return run_diff(
        lambda: _calls(2),
        "scripted",
        ARMS["completion-check"],
        out,
        base,
        floors(base),
        incidents=["INC-001", "INC-002"],
        repeats=2,
        third_inside=False,
        sentinels=("INC-001",),
        budget_path=None,
        **kw,
    )


def _keys(path: Path) -> list[tuple[Any, ...]]:
    from inquest.diff import run_key
    from inquest.records import read, scored

    return sorted(run_key(r) for r in scored(read(path)))


def test_a_resumed_diff_ends_with_the_same_runs_as_an_uninterrupted_one(
    tmp_path: Path,
) -> None:
    base = _baseline()
    whole = tmp_path / "whole.jsonl"
    done = _diff(whole, base)
    lines = whole.read_text("utf-8").splitlines()
    assert [json.loads(x)["arm"] for x in lines] == [
        "warmup",
        "sentinel",
        *["completion-check"] * 4,
    ]
    # Killed after the sentinel and one arm run, halfway through writing the next.
    cut = tmp_path / "cut.jsonl"
    cut.write_text(
        "\n".join(lines[:3]) + "\n" + lines[3][: len(lines[3]) // 2], encoding="utf-8"
    )
    resumed = _diff(cut, base, resume=True)
    assert _keys(cut) == _keys(whole)
    assert resumed["resumed"] == {"kept": 2, "repaired": 1}
    arms = [json.loads(x)["arm"] for x in cut.read_text("utf-8").splitlines()]
    # The warm-up runs again; the sentinel and the first arm run do not.
    assert arms.count("warmup") == 2 and arms.count("sentinel") == 1
    assert [r["correct"] for r in resumed["rows"]] == [
        r["correct"] for r in done["rows"]
    ]
    assert [r["runs"] for r in resumed["rows"]] == [r["runs"] for r in done["rows"]]


def test_resume_reruns_a_run_with_one_failed_attempt_and_not_one_with_two(
    tmp_path: Path,
) -> None:
    from inquest.diff import run_arm
    from inquest.records import append, read
    from inquest.run import run_incident

    out = tmp_path / "b.jsonl"
    arm = ARMS["completion-check"]
    for repeat, failures in ((1, 1), (2, 2)):
        for _ in range(failures):
            rec = run_incident(
                lambda: _calls(2),
                "scripted",
                "INC-001",
                arm=arm.name,
                config=arm.name,
                repeat=repeat,
                budget_path=None,
                middleware=arm.middleware(),
            )
            rec.error = "APIStatusError: 529"
            append(out, rec)
    records = run_arm(
        lambda: _calls(2),
        "scripted",
        arm,
        out,
        ["INC-001"],
        [1, 2, 3],
        budget_path=None,
        resume=True,
    )
    by_repeat = {k: [r for r in read(out) if r["repeat"] == k] for k in (1, 2, 3)}
    assert [len(by_repeat[k]) for k in (1, 2, 3)] == [2, 2, 1]
    assert by_repeat[1][-1]["error"] is None
    assert len(records) == 5  # every record of the three runs is returned


def test_batch_resume_keeps_finished_runs_and_reruns_the_warmup(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from inquest import cli

    monkeypatch.setattr(cli, "model_factory", lambda name: lambda: _calls(2))
    out = tmp_path / "b.jsonl"
    argv = [
        "batch",
        "--model",
        "scripted",
        "--arm",
        "defaults",
        "--repeats",
        "2",
        "--incidents",
        "INC-001,INC-002",
        "--out",
        str(out),
        "--chapter-dir",
        str(tmp_path),
        "--per-run",
        "0.001",
        "--warmup",
        "INC-001",
    ]
    from inquest import diff

    real = diff.run_arm
    monkeypatch.setattr(
        diff, "run_arm", lambda *a, **k: real(*a, **{**k, "budget_path": None})
    )
    assert cli.main(argv) == 0
    whole = _keys(out)
    lines = out.read_text("utf-8").splitlines()
    out.write_text("\n".join(lines[:2]) + "\n" + lines[2][:40], encoding="utf-8")
    assert cli.main([*argv, "--resume"]) == 0
    assert _keys(out) == whole
    arms = [json.loads(x)["arm"] for x in out.read_text("utf-8").splitlines()]
    assert arms.count("warmup") == 2 and len(arms) == 2 + 4


def test_the_commands_parse_resume_and_fail_fast_on_missing_input(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from inquest import cli, diff

    missing = str(tmp_path / "nope.jsonl")
    with pytest.raises(SystemExit):
        cli.main(["cost-sheet", missing])
    calls: list[Any] = []
    monkeypatch.setattr(cli, "model_factory", lambda name: lambda: None)

    def fake_diff(*a: Any, **k: Any) -> Any:
        calls.append(k)
        raise diff.StaleBaseline("stop here", {})

    monkeypatch.setattr(diff, "run_diff", fake_diff)
    monkeypatch.setattr(cli, "_sentinel_lines", lambda gate: [])
    for arm in ("scoped-main", "inline"):
        rc = cli.main(
            [
                "diff",
                "--baseline",
                "workspace-provenance",
                "--arm",
                arm,
                "--cache",
                "runs/ch07/baseline.jsonl",
                "--floor-from",
                "runs/ch03/aa.jsonl",
                "runs/ch04/aa.jsonl",
                "--repeats",
                "3",
                "--no-third",
                "--incidents",
                "all",
                "--exclude=NONE",
                "--chapter-dir",
                str(tmp_path),
                "--out",
                str(tmp_path / "d.jsonl"),
                "--resume",
            ]
        )
        assert (
            rc == 1
            and calls[-1]["resume"] is True
            and len(calls[-1]["incidents"]) == 20
        )
    with pytest.raises(SystemExit):
        cli.main(
            [
                "diff",
                "--arm",
                "inline",
                "--seed",
                "brightwater",
                "--resume",
                "--cache",
                "runs/ch07/baseline.jsonl",
                "--chapter-dir",
                str(tmp_path),
            ]
        )


def test_repair_drops_only_a_half_written_last_line(tmp_path: Path) -> None:
    from inquest.records import repair

    p = tmp_path / "x.jsonl"
    p.write_bytes(b'{"a": 1}\r\n{"b": 2}\r\n{"c": ')
    assert repair(p) == 1
    assert p.read_bytes() == b'{"a": 1}\r\n{"b": 2}\r\n'
    assert repair(p) == 0
    p.write_bytes(b'{"a": 1}')
    assert repair(p) == 0 and p.read_bytes() == b'{"a": 1}\n'
    assert repair(tmp_path / "none.jsonl") == 0
