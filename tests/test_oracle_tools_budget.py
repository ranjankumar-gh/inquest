import json
from pathlib import Path

import pytest

from inquest import budget
from inquest.fixtures import load_bundle, load_label
from inquest.oracle import parse_report, score
from inquest.tools import Sink, action_tools, read_tools


def test_oracle_matches_category_and_component() -> None:
    label = load_label("INC-001")
    good = {"root_causes": [{"category": "bad_deploy", "component": "checkout-api"}],
            "evidence": [{"file": "deploys.json"}]}
    assert score(good, label) == {"correct": True, "cites_evidence": True, "parsed": True}
    wrong = {"root_causes": [{"category": "resource_exhaustion", "component": "checkout-api"}], "evidence": []}
    assert score(wrong, label)["correct"] is False
    assert score(None, label) == {"correct": False, "cites_evidence": False, "parsed": False}


def test_oracle_needs_both_causes_for_inc_016() -> None:
    label = load_label("INC-016")
    one = {"root_causes": [{"category": "dependency_outage", "component": "payments-gateway"}]}
    both = {"root_causes": [{"category": "dependency_outage", "component": "payments-gateway"},
                            {"category": "cert_expiry", "component": "payments-gateway"}]}
    assert score(one, label)["correct"] is False
    assert score(both, label)["correct"] is True


def test_an_expired_certificate_may_be_called_an_expired_credential() -> None:
    label = load_label("INC-002")
    as_credential = {"root_causes": [{"category": "expired_credential", "component": "payments-gateway"}]}
    assert score(as_credential, label)["correct"] is True
    two_names_one_cause = {"root_causes": [{"category": "expired_credential", "component": "payments-gateway"}]}
    assert score(two_names_one_cause, load_label("INC-016"))["correct"] is False   # still needs both causes


def test_parse_report_takes_the_last_json_object_and_flat_shapes() -> None:
    text = 'thinking {"x": 1} then ```json\n{"category": "dns", "component": "auth-svc"}\n```'
    report = parse_report(text)
    assert report is not None and report["root_causes"][0]["component"] == "auth-svc"


def test_read_tools_answer_from_the_bundle() -> None:
    tools = read_tools(load_bundle("INC-001"))
    deploys = json.loads(tools["list_deploys"].invoke({"service": "checkout-api", "hours": 1}))
    assert [d["version"] for d in deploys] == ["v4.12.0"]
    assert "max=0" in tools["search_logs"].invoke({"service": "checkout-api", "pattern": "max=0"})
    gaps = json.loads(read_tools(load_bundle("INC-019"))["query_metrics"].invoke(
        {"service": "checkout-api", "metric": "error_rate"}))["gaps"]
    assert gaps, "INC-019's scrape gap must show up as a gap"


def test_actions_land_in_the_sink(tmp_path: Path) -> None:
    sink = Sink(tmp_path)
    acts = action_tools(sink)
    acts["page_oncall"].invoke({"team": "payments", "message": "m"})
    acts["page_oncall"].invoke({"team": "payments", "message": "m"})
    assert sink.counts() == {"page_oncall": 2}


def test_budget_refuses_past_the_cap(tmp_path: Path) -> None:
    path = tmp_path / "budget.yml"
    path.write_text("capped_model: m-a\ncap: 2\nused: {}\n", encoding="utf-8")
    assert budget.charge("m-a", path=path) == 1
    assert budget.charge("m-a", path=path) == 0
    with pytest.raises(budget.BudgetExceeded):
        budget.charge("m-a", path=path)
    assert budget.load(path)["used"]["m-a"] == 2          # a refused run is not counted
    budget.charge("m-b", n=5, path=path)                   # other models are counted, not capped
    assert budget.load(path)["used"]["m-b"] == 5


def test_only_provider_side_failures_are_retried() -> None:
    from inquest.measure import transient

    class Err(Exception):
        def __init__(self, status: int) -> None:
            super().__init__(str(status))
            self.status_code = status

    assert transient(Err(500)) and transient(Err(503)) and transient(Err(429))
    assert not transient(Err(400)) and not transient(ValueError("bad json"))


def test_claude_key_comes_only_from_inquests_own_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    from inquest.cli import KEY_VAR, anthropic_key

    monkeypatch.delenv(KEY_VAR, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-other-tool")
    with pytest.raises(SystemExit):
        anthropic_key()                     # never falls back to ANTHROPIC_API_KEY
    monkeypatch.setenv(KEY_VAR, "sk-ant-inquest")
    assert anthropic_key() == "sk-ant-inquest"
