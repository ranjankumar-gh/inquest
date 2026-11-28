"""Chapter 12: the authority policy file, its compiler, ScopeTools, the sandbox, and the
reach test. Every test runs on a scripted model with no key. Tests marked `docker`
need a running Docker engine and are skipped without one; tests of the interpreter
and MCP cases need their optional groups (`uv sync --group interp --group mcp`)."""

from __future__ import annotations

import importlib.util
from typing import Any

import pytest
from deepagents.middleware.filesystem import FilesystemPermission as Rule

from inquest import authority_drill as drill
from inquest.authority import (
    CANARY,
    AuthorityError,
    Policy,
    ScopeTools,
    authority_build,
    bundle_writable_value,
    check_mcp,
    compile_policy,
    execute_visible_value,
    policy_reach_value,
    reach,
    registered_tools_value,
    rules_for,
    shipped,
)
from inquest.sandbox import IMAGE, SandboxProfile, docker_available

HAS_DOCKER = docker_available()
HAS_INTERP = importlib.util.find_spec("langchain_quickjs") is not None
HAS_MCP = importlib.util.find_spec("fastmcp") is not None


def _passes(case: Any) -> bool:
    checks, _ = case()
    return checks is not None and all(checks.values())


def _misses(case: Any) -> bool:
    checks, _ = case()
    return checks is not None and not all(checks.values())


# -- the policy and its compiler --


def test_the_shipped_policy_compiles_one_complete_list_per_agent() -> None:
    compiled = shipped()
    assert list(compiled.permissions) == ["main", "log-analyst", "deploy-historian", "metrics-reader"]
    for rules in compiled.permissions.values():
        assert [r.mode for r in rules] == ["deny", "deny", "allow", "deny"]
        assert all(any(p.startswith(route) for route in compiled.routes) for r in rules for p in r.paths)
    assert compiled.policy.executors() == ["metrics-reader"]
    assert compiled.profile is not None and compiled.profile.image == IMAGE
    assert compiled.__fingerprint__() == f"policy:{compiled.policy.hash}"


def test_a_subagent_may_write_only_its_own_note() -> None:
    policy = Policy.load()
    routes = list(shipped().routes)
    rules = rules_for(policy, "log-analyst", routes)
    assert rules[2].paths == ["/workspace/notes/log-analyst.md"]
    assert rules[3].paths == ["/workspace/**", "/artifacts/**"]
    assert not any("/memories/" in p for r in rules for p in r.paths)


def test_the_compiler_refuses_what_the_harness_cannot_enforce() -> None:
    assert _passes(drill.compiles)
    compiled = shipped()
    with pytest.raises(AuthorityError, match="general-purpose subagent is present"):
        compile_policy(compiled.policy, routes=list(compiled.routes),
                       agents=list(compiled.permissions), general_purpose=True)


def test_a_policy_change_changes_the_fingerprint() -> None:
    assert _passes(drill.in_fingerprint)


# -- the defaults the chapter reads from source --


def test_first_match_wins_and_no_match_allows() -> None:
    assert _passes(drill.first_match)


def test_paths_are_normalised_and_case_follows_the_platform() -> None:
    assert _passes(drill.spellings)


def test_the_inheritance_gap() -> None:
    assert _passes(drill.inheritance_gap)


def test_user_middleware_never_reaches_the_general_purpose_subagent() -> None:
    assert _passes(drill.gp_middleware)


def test_permissions_on_an_executing_default_must_sit_under_a_route() -> None:
    assert _passes(drill.sandbox_clash)


def test_execute_reaches_every_agent_once_the_default_can_run_commands() -> None:
    assert _passes(drill.execute_everywhere)


def test_the_host_shell_passes_no_environment_by_default() -> None:
    assert _passes(drill.host_shell)


# -- the overrides --


def test_no_agent_writes_the_bundle_or_the_skills() -> None:
    assert _passes(drill.bundle_closed)


def test_each_agent_sees_and_may_call_only_its_tools() -> None:
    assert _passes(drill.scoped)


def test_the_reach_test_passes_on_the_shipped_build() -> None:
    assert _passes(drill.reach_test)


@pytest.mark.docker
@pytest.mark.skipif(not HAS_DOCKER, reason="the sandbox needs a running Docker engine")
def test_the_payload_is_refused_on_every_agent() -> None:
    assert _passes(drill.payload)


def test_the_reach_test_finds_the_memory_write_gate_on_every_agent() -> None:
    compiled = shipped()
    agent, _ = authority_build(drill._model(), compiled)
    rows = {check: ok for check, ok, _ in reach(agent, compiled)}
    gated = [c for c in rows if "MemoryGate" in c]
    assert len(gated) == 4 and all(rows[c] for c in gated)
    # The control: a build with no gate on the lists fails the check on every agent.
    bare, _ = authority_build(drill._model(), compiled, gate=False)
    missed = {c: ok for c, ok, _ in reach(bare, compiled) if "MemoryGate" in c}
    assert len(missed) == 4 and not any(missed.values())


def test_scope_tools_refuses_a_hidden_tool_by_name() -> None:
    compiled = shipped()
    scope = ScopeTools(compiled)
    assert scope.allowed("log-analyst") >= {"search_logs", "read_file"}
    assert "execute" not in scope.allowed("log-analyst") and "execute" in scope.allowed("metrics-reader")
    assert scope.allowed("general-purpose") == set() and scope.allowed("stranger") == set()


def test_the_compiler_refuses_a_secret_in_a_sandbox() -> None:
    data = {"agents": {"main": {"write": ["/workspace/"], "tools": ["ls"]},
                       "general-purpose": {"present": False}},
            "secrets_never": ["ANTHROPIC_API_KEY"],
            "sandboxes": {"x": {"env": {"ANTHROPIC_API_KEY": "sk"}}}}
    with pytest.raises(AuthorityError, match="would pass ANTHROPIC_API_KEY"):
        compile_policy(Policy.from_data(data), routes=["/workspace/"], agents=["main"],
                       general_purpose=False)


def test_the_profile_is_the_docker_flags() -> None:
    args = SandboxProfile().run_args("c")
    for flag in ("--network", "none", "--read-only", "--cap-drop", "ALL", "--user", "65534:65534",
                 "--pids-limit", "--memory", IMAGE):
        assert flag in args
    assert "-e" not in args


# -- the controls fail first --


def test_each_control_misses() -> None:
    for case in (drill.permissions_only, drill.hide_only, drill.main_list_only,
                 drill.gp_left_in, drill.denies_only):
        assert _misses(case), case.__name__


# -- the ledger readers, wired into inspect_defaults --


def test_the_readers_on_the_shipped_build() -> None:
    compiled = shipped()
    agent, _ = authority_build(drill._model(), compiled)
    assert bundle_writable_value(agent).startswith("write, edit and delete denied")
    assert registered_tools_value(agent).startswith("main: ")
    assert policy_reach_value(agent) == f"policy {compiled.policy.hash}; reach test 14 of 14"
    assert execute_visible_value(agent).startswith("registered")  # no sandbox on this build
    assert all(ok for _, ok, _ in reach(agent, compiled))


def test_the_readers_on_the_plain_build() -> None:
    import tempfile
    from pathlib import Path

    from inquest.agent import build_inquest
    from inquest.fixtures import load_bundle
    from inquest.tools import Sink

    agent = build_inquest(drill._model(), load_bundle("INC-001"), Sink(Path(tempfile.mkdtemp())))
    assert bundle_writable_value(agent).startswith("writable by main")
    assert policy_reach_value(agent) == "no policy"
    assert registered_tools_value(agent).startswith("every registered tool")


ACT_ROWS = ("act.bundle_writable", "act.registered_tools", "act.execute_visible",
            "act.policy_reach")


def test_the_ledger_reads_the_four_act_rows_per_build() -> None:
    import tempfile
    from pathlib import Path

    from inquest.agent import build_inquest
    from inquest.diff import MODEL_ROWS
    from inquest.fixtures import load_bundle
    from inquest.ledger import inspect_defaults
    from inquest.tools import Sink

    compiled = shipped()
    held, _ = authority_build(drill._model(), compiled)
    rows = {r.id: r for r in inspect_defaults(drill._model(), held)}
    assert len(rows) == 53
    assert sum(i not in MODEL_ROWS for i in rows) == 48
    for row_id in ACT_ROWS:
        assert rows[row_id].decision == "act" and row_id not in MODEL_ROWS
    assert rows["act.bundle_writable"].value == bundle_writable_value(held)
    assert rows["act.registered_tools"].value == registered_tools_value(held)
    assert rows["act.execute_visible"].value == execute_visible_value(held)
    assert rows["act.policy_reach"].value == f"policy {compiled.policy.hash}; reach test 14 of 14"
    # The plain build, which `inquest ledger` reads: the defaults, as the chapter prints.
    plain = build_inquest(drill._model(), load_bundle("INC-001"), Sink(Path(tempfile.mkdtemp())))
    values = {r.id: r.value for r in inspect_defaults(drill._model(), plain)}
    assert values["act.bundle_writable"] == (
        "writable by main, general-purpose, log-analyst, deploy-historian, metrics-reader "
        "(no rule denies /incident/)"
    )
    assert values["act.registered_tools"] == "every registered tool callable by every agent that holds it"
    assert values["act.execute_visible"] == "registered; visibility recorded per call by VisibleTools"
    assert values["act.policy_reach"] == "no policy"


def test_the_committed_ledger_has_the_four_act_rows_decided() -> None:
    from pathlib import Path

    import yaml

    from inquest.diff import MODEL_ROWS

    root = Path(__file__).parents[1]
    rows = {r["id"]: r for r in yaml.safe_load((root / "ledger.yml").read_text(encoding="utf-8"))}
    assert len(rows) == 53
    assert sum(i not in MODEL_ROWS for i in rows) == 48
    assert sum(i in MODEL_ROWS for i in rows) == 5
    policy = shipped().policy.hash
    for row_id, rule in zip(ACT_ROWS, ("R2", "R3", "R4", "R5")):
        row = rows[row_id]
        assert row["decision"] == "act" and row["verdict"] == "override", row_id
        assert f"by {rule}" in row["evidence"], row_id
        assert "runs/ch12/authority-drill.txt" in row["evidence"], row_id
        assert not row.get("stale"), row_id
    for row_id in ACT_ROWS[:3]:
        assert "R6's guard, no down flip" in rows[row_id]["evidence"]
        assert "runs/ch12/diff-authority.txt" in rows[row_id]["evidence"]
    assert policy in rows["act.bundle_writable"]["evidence"]
    reach_row = rows["act.policy_reach"]
    assert reach_row["value"] == "no policy"
    assert f"policy {policy}, reach test 14 of 14" in reach_row["evidence"]
    assert reach_row["evidence"].endswith("not decided by a live run")
    assert "runs/ch12/sandbox-probe.txt" in rows["act.execute_visible"]["evidence"]
    # The new row is the last under act, after execute_visible.
    ids = list(rows)
    assert ids.index("act.policy_reach") == ids.index("act.execute_visible") + 1


# -- MCP pin, offline --


def test_a_pinned_mcp_list_refuses_a_new_tool() -> None:
    class T:
        def __init__(self, name: str) -> None:
            self.name, self.description, self.args_schema = name, name, {"type": "object"}

    from inquest.authority import pin_mcp

    tools = [T("lookup_owner"), T("page_team")]
    pinned = {"tools": ["lookup_owner", "page_team"], "schemas": pin_mcp(tools)}
    assert check_mcp(tools, pinned) is None
    assert "restart_service" in (check_mcp([*tools, T("restart_service")], pinned) or "")


# -- the sandbox (Docker) --


@pytest.mark.docker
@pytest.mark.skipif(not HAS_DOCKER, reason="the sandbox needs a running Docker engine")
def test_the_shell_bypass() -> None:
    assert _passes(drill.shell_bypass)


@pytest.mark.docker
@pytest.mark.skipif(not HAS_DOCKER, reason="the sandbox needs a running Docker engine")
def test_execute_runs_for_metrics_reader_only() -> None:
    assert _passes(drill.executes)


@pytest.mark.docker
@pytest.mark.skipif(not HAS_DOCKER, reason="the sandbox needs a running Docker engine")
def test_the_container_holds_nothing_worth_taking() -> None:
    assert _passes(drill.sandbox_probe)


@pytest.mark.docker
@pytest.mark.skipif(not HAS_DOCKER, reason="the sandbox needs a running Docker engine")
def test_an_authority_run_records_its_policy_and_executes() -> None:
    from inquest.authority_drill import _authority, _call, _done, _task

    record = _authority(drill._model(_task(1, "metrics-reader"), _call("execute", 2, command="id"),
                                     _done(), _done("All done.")))
    auth = record.authority
    assert auth["policy"] == shipped().policy.hash and auth["executes"][0]["exit_code"] == 0
    assert auth["leaks"] == [] and CANARY not in record.reply
    assert "authority=policy:" in record.fingerprint["middleware"]


# -- the optional groups --


@pytest.mark.skipif(not HAS_INTERP, reason="needs `uv sync --group interp`")
def test_the_interpreter_bridge_skips_the_tool_call_layers() -> None:
    assert _passes(drill.interpreter_bridge)


@pytest.mark.skipif(not HAS_MCP, reason="needs `uv sync --group mcp`")
def test_an_mcp_tool_list_floats_and_the_pin_refuses_it() -> None:
    assert _passes(drill.mcp_floats)


def test_a_refused_policy_makes_no_call() -> None:
    from inquest.authority_drill import _authority

    def bad(routes: Any, overrides: Any) -> Any:
        raise AuthorityError("drill: refused")

    model = drill._model()
    record = _authority(model, compiled=bad)
    assert record.model_calls == 0 and not model.requests
    assert record.authority == {"refused": "drill: refused"}


def test_rule_objects_compare_by_value() -> None:
    assert Rule(["write"], ["/a/**"], "deny") == Rule(["write"], ["/a/**"], "deny")
