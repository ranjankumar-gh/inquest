"""Chapter 19: the upgrade gate's comparisons, its private-name scan, and the decision rule."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from inquest import upgrade

from inquest.upgrade import (
    RULE,
    _free_file,
    _pin,
    decide,
    down_flips,
    drills_compare,
    ledger_compare,
    moved_packages,
    prints_compare,
    private_names,
    resolve,
    tools_compare,
)

PRINTS = """arm defaults
  arm: defaults
  ledger_harness: aaa
  versions: deepagents==0.7.37 langchain==1.5.0
  provider: ChatAnthropic langchain-anthropic==1.7.10
  requests: 4 sha256:111
arm rubric
  arm: rubric
  versions: deepagents==0.7.37 langchain==1.5.0
  requests: 4 sha256:222
"""


def test_a_ledger_value_that_moved_is_named_and_its_verdict_marked_unproven() -> None:
    rows = [{"id": "a", "value": "x", "verdict": "keep"}, {"id": "b", "value": "y"}]
    same = ledger_compare({"a": "x", "b": "y"}, rows)
    assert same.state == "identical" and same.summary.startswith("2 of 2")
    moved = ledger_compare({"a": "x2", "b": "y"}, rows)
    assert moved.state == "moved" and moved.summary.startswith("1 of 2 values moved")
    assert "a (keep, now stale: unproven until its rule is re-run)" in moved.detail


def test_the_version_fields_may_move_and_nothing_else(tmp_path: Path) -> None:
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text(PRINTS, encoding="utf-8")
    b.write_text(PRINTS.replace("0.7.37", "0.7.42").replace("1.7.10", "1.7.13").replace("ledger_harness: aaa",
                                                                                         "ledger_harness: bbb")
                 .replace("sha256:222", "sha256:999"), encoding="utf-8")
    item = prints_compare(a, b)
    # versions and provider moved, ledger_harness is the ledger item's, the rubric arm is nonced
    assert item.state == "identical" and "provider, versions moved" in item.summary
    b.write_text(PRINTS.replace("sha256:111", "sha256:112"), encoding="utf-8")
    assert prints_compare(a, b).state == "moved"


def _tools(path: Path, h: str) -> None:
    path.write_text(f"arm defaults\n  main: 1 tools sha256:x\n    edit_file sha256:{h}\n", encoding="utf-8")


def test_a_moved_tool_description_is_shown_with_its_lengths(tmp_path: Path) -> None:
    _tools(tmp_path / "a.txt", "h0")
    _tools(tmp_path / "b.txt", "h1")
    for name, h, text in (("ta.json", "h0", "Edit a file. You must read it first; this errors otherwise."),
                          ("tb.json", "h1", "Edit a file. You must read it first.")):
        (tmp_path / name).write_text(json.dumps({h: {"function": {"name": "edit_file", "description": text}}}),
                                     encoding="utf-8")
    item = tools_compare(tmp_path / "a.txt", tmp_path / "b.txt", tmp_path / "ta.json", tmp_path / "tb.json")
    assert item.state == "moved" and "edit_file" in item.summary
    assert "  description 59 -> 36 characters:" in item.detail
    same = tools_compare(tmp_path / "a.txt", tmp_path / "a.txt", tmp_path / "ta.json", tmp_path / "ta.json")
    assert same.state == "identical"


def test_a_drill_that_exits_differently_is_broken_and_one_that_prints_differently_moved(tmp_path: Path) -> None:
    for side, exit_, text in (("a", 0, "x: PASS\n"), ("b", 0, "x: PASS\n"), ("c", 0, "x: PASS!\n"),
                              ("d", 1, "x: FAIL\n")):
        d = tmp_path / side
        d.mkdir()
        (d / "graph.txt").write_text(text, encoding="utf-8")
        (d / "exits.json").write_text(json.dumps({"graph": exit_}), encoding="utf-8")
    assert drills_compare(tmp_path / "a", tmp_path / "b").state == "identical"
    assert drills_compare(tmp_path / "a", tmp_path / "c").state == "moved"
    assert drills_compare(tmp_path / "a", tmp_path / "d").state == "broken"


def test_every_private_name_inquest_reads_resolves_at_the_pin() -> None:
    names = private_names()
    assert ("deepagents.profiles.harness.harness_profiles", "_HARNESS_PROFILES") in names
    assert all(resolve(names).values())
    assert not all(resolve([("deepagents", "_no_such_name")]).values())


def test_moved_packages_reads_two_locks(tmp_path: Path) -> None:
    for name, v in (("a.lock", "1.0"), ("b.lock", "1.1")):
        (tmp_path / name).write_text(f'version = 1\n[[package]]\nname = "x"\nversion = "{v}"\n'
                                     '[[package]]\nname = "y"\nversion = "2.0"\n', encoding="utf-8")
    assert moved_packages(tmp_path / "a.lock", tmp_path / "b.lock") == ["x 1.0 -> 1.1"]


def test_the_plan_changes_one_pin(tmp_path: Path) -> None:
    py = tmp_path / "pyproject.toml"
    py.write_text('dependencies = [\n    "deepagents==0.7.37",\n    "pyyaml>=6.0",\n]\n', encoding="utf-8")
    _pin(py, "deepagents", "0.7.42")
    assert py.read_text(encoding="utf-8") == 'dependencies = [\n    "deepagents==0.7.42",\n    "pyyaml>=6.0",\n]\n'
    _pin(py, "deepagents", None)
    assert '"deepagents>=0.7.42"' in py.read_text(encoding="utf-8")


def test_a_down_flip_is_right_in_every_before_repeat_and_wrong_in_every_after() -> None:
    before = [{"incident": "INC-001", "correct": True}] * 3 + [{"incident": "INC-002", "correct": True}] * 3
    after = [{"incident": "INC-001", "correct": False}] * 3 + [
        {"incident": "INC-002", "correct": True}, *[{"incident": "INC-002", "correct": False}] * 2]
    assert down_flips(before, after) == ["INC-001"]


def test_the_decision_reads_each_item_state_from_the_free_tiers_file(tmp_path: Path) -> None:
    f = tmp_path / "free.txt"
    f.write_text("upgrade gate\n1 ledger: moved: 2 of 53\n  detail: x\n7 straddle: identical: ok\n"
                 "verdict: no item broken; moved: ledger\n", encoding="utf-8")
    got = _free_file(f)
    assert got["states"] == {"ledger": "moved", "straddle": "identical"}
    assert "No verdict when the before run fails the set" in RULE


def test_the_decision_prints_each_sides_failing_runs_and_matches_the_committed_file() -> None:
    lines, outcome = decide(Path("runs/ch19/free-0.7.42.txt"), "runs/ch19/before.jsonl@graph",
                            "runs/ch19/after.jsonl@graph", timelines_before=Path("runs/ch19/timelines-before"),
                            timelines_after=Path("runs/ch19/timelines-after"), ceiling=2.5)
    assert outcome == "no verdict"
    at = {line: n for n, line in enumerate(lines)}
    before = at["clause before passes the set: verdict: FAIL (clauses 1)"]
    after = at["clause after passes the set: verdict: FAIL (clauses 1)"]
    assert lines[before + 1].endswith("ceiling $1.25 over 60 runs, a share of $0.0208 a run")
    assert lines[before + 2] == "  failing: INC-013 r3 cost"
    assert lines[after + 2] == "  failing: INC-014 r2 planned"
    assert lines[-1].startswith("decision: NO VERDICT: the control (the before run) fails the set")
    assert "provider moved" not in lines[-1]
    committed = Path("runs/ch19/decision.txt").read_text(encoding="utf-8").splitlines()
    assert committed == lines


def test_a_child_process_gets_both_key_variables_empty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INQUEST_ANTHROPIC_API_KEY", "sk-ant-inquest")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-other-tool")
    seen: dict[str, Any] = {}

    def fake_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        seen.update(kw)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    upgrade.run(Path("python"), ["-c", "pass"], tmp_path)
    assert seen["env"]["INQUEST_ANTHROPIC_API_KEY"] == ""
    assert seen["env"]["ANTHROPIC_API_KEY"] == ""
