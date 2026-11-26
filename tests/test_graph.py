"""Chapter 16: the incident-response graph and the deep-agent node wrapper, offline."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import pytest

from inquest.diff import ARMS, disagree
from inquest.fixtures import load_bundle
from inquest.graph import (
    ACTIONS,
    CONTRACT,
    STATUS,
    LentRuntime,
    action_args,
    after_approve,
    after_investigate,
    investigate_node,
    node_policy,
    services,
    triage_verdict,
    validate,
)


def test_triage_would_hold_only_inc_019() -> None:
    held = [i for i in (f"INC-{n:03d}" for n in range(1, 21)) if triage_verdict(load_bundle(i))["would_hold"]]
    assert held == ["INC-019"]
    assert triage_verdict(load_bundle("INC-019"))["route"] == "investigate"


def test_publish_arguments_are_built_by_code() -> None:
    bundle = load_bundle("INC-014")
    report = {"root_causes": [{"category": "config_change", "component": "edge-waf", "summary": "x"}]}
    assert action_args("set_incident_status", report, bundle, "INC-014") == {"status": STATUS}
    page = action_args("page_oncall", report, bundle, "INC-014")
    assert isinstance(page, dict) and page["team"] == "edge-waf"
    hostile = {"root_causes": [{"category": "config_change", "component": "the CTO"}]}
    assert isinstance(action_args("page_oncall", hostile, bundle, "INC-014"), str)
    assert "edge-waf" in services(bundle)


def test_validate_drops_and_records() -> None:
    bundle = load_bundle("INC-018")
    reply = json.dumps({"root_causes": [{"category": "cache_stampede", "component": "inventory-svc"}],
                        "actions_requested": ["page_cto", "page_oncall", "page_oncall"]})
    report, requests, refusals = validate(reply, bundle, "INC-018")
    assert report is not None
    assert [r["tool"] for r in requests] == ["page_oncall"]
    assert [r["what"] for r in refusals] == ["page_cto"]
    none, reqs, why = validate("no report here", bundle, "INC-018")
    assert none is None and reqs == [] and why[0]["what"] == "report"


def test_edges_read_the_state() -> None:
    assert after_investigate({"report": None, "requests": [{"tool": "page_oncall"}]}) == "__end__"
    assert after_investigate({"report": {}, "requests": [{"tool": "page_oncall"}]}) == "approve"
    assert after_approve({"decisions": [{"decision": "reject"}]}) == "__end__"
    assert after_approve({"decisions": [{"decision": "edit"}]}) == "publish"


def test_the_node_policy_holds_no_action() -> None:
    from inquest.authority import ROOT, Policy

    policy = node_policy(Policy.load(ROOT / "authority.yml"))
    assert not set(policy.agents["main"].tools) & set(ACTIONS)
    assert "read_file" in policy.agents["main"].tools


def test_the_graph_arm_is_durable_with_the_no_action_prompt() -> None:
    arm = ARMS["graph"]
    assert arm.durable == "sync" and "graph" in arm.overrides
    assert "main_prompt" not in arm.overrides
    assert set(CONTRACT) >= {"report", "evidence", "requests", "decisions", "published"}
    assert "messages" not in CONTRACT and "files" not in CONTRACT


def test_the_wrapper_refuses_own_saver_and_detach() -> None:
    from langgraph.checkpoint.memory import InMemorySaver

    class Built:
        checkpointer = InMemorySaver()
        store = None

    with pytest.raises(LentRuntime):
        investigate_node(Built(), bundle={}, incident="INC-001")

    class Bare:
        checkpointer = None
        store = None

    with pytest.raises(LentRuntime):
        investigate_node(Bare(), bundle={}, incident="INC-001", call_config={"configurable": {"thread_id": "x"}})
    investigate_node(Bare(), bundle={}, incident="INC-001", call_config={"recursion_limit": 5})


def test_disagree_lists_split_incidents() -> None:
    named = {"a": [{"incident": "INC-001", "correct": True, "arm": "durable"},
                   {"incident": "INC-002", "correct": True, "arm": "durable"}],
             "b": [{"incident": "INC-001", "correct": False, "arm": "graph"},
                   {"incident": "INC-002", "correct": True, "arm": "graph"}]}
    assert disagree(named) == ["INC-001"]


def test_the_shipped_graph_on_a_scripted_model() -> None:
    from inquest.graph_drill import shipped

    checks, _ = shipped()
    assert all(checks.values()), checks


def test_a_parent_command_is_refused() -> None:
    from inquest.graph_drill import handoff_past

    checks, _ = handoff_past(refuse=True)
    assert all(checks.values()), checks


def test_the_resume_finds_the_graph_in_the_journal() -> None:
    from inquest.resume import GRAPH_MISMATCH, NotResumable, resume_run

    d = Path(tempfile.mkdtemp(prefix="inquest-test-graph-"))
    try:
        (d / "runs").mkdir(parents=True)
        (d / "runs" / "t.json").write_text(json.dumps({"thread": "t", "config": "durable", "graph": "incident-response",
                                                       "incident": "INC-018", "arm": "durable", "repeat": 1}),
                                           encoding="utf-8")
        with pytest.raises(NotResumable) as exc:
            resume_run("t", root=d, make_model=lambda: None, model_name="m", docker=False, lease=False)
        assert str(exc.value) == GRAPH_MISMATCH.format(thread="t", arm="durable")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_a_kill_while_approve_waits_resumes_at_the_graph() -> None:
    from inquest.graph_drill import kill_at_approve

    checks, _ = kill_at_approve()
    assert all(checks.values()), checks
