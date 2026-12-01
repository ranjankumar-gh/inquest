"""The Exit Ramp: the plain nodes, the ported build, the path links on what the graph
gathered, clause 3 in its declared direction, and the checklist. Offline, no key."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest
import yaml
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

from inquest.agent import MAIN_PROMPT, build_inquest
from inquest.delegate import DELEGATION_SENTENCE
from inquest.diff import ARMS, VERDICTS
from inquest.exit_ramp import CHECKLIST, _clauses, checklist_lines, clause3, errand, probe, reading
from inquest.fixtures import incident_ids, load_bundle, load_label
from inquest.graph import GRAPH, graph_tools
from inquest.port import (
    HEADING,
    PORT_SENTENCE,
    PORTED,
    facts_message,
    gathered,
    history_facts,
    metrics_facts,
    port_prompt,
    series,
)
from inquest.records import read
from inquest.regression import _runs
from inquest.tools import Sink, read_tools
from inquest.trajectory import chain

ROOT = Path(__file__).resolve().parents[1]
SCORECARD_3 = str(ROOT / "runs/ch19/before.jsonl") + "@graph"


def test_history_is_the_bundle_verbatim() -> None:
    for inc in incident_ids():
        b = load_bundle(inc)
        assert [e["text"] for e in history_facts(b)] == [b.get("deploys.json", "[]"), b.get("changes.json", "[]")]


def test_metrics_are_query_metrics_per_series() -> None:
    b = load_bundle("INC-008")
    q = read_tools(b)["query_metrics"]
    facts = metrics_facts(b)
    assert [(e["file"], e["service"]) for e in facts] == [(f"metrics/{m}.csv", s) for m, s in series(b)]
    assert all(e["text"] == str(q.invoke({"service": e["service"], "metric": e["file"][8:-4]})) for e in facts)


def test_facts_message_and_gathered() -> None:
    b = load_bundle("INC-018")
    state = {"history": history_facts(b), "metrics": metrics_facts(b)}
    text = facts_message(state)
    assert text.startswith(HEADING) and "planned restart" in text and "/incident/changes.json:" in text
    assert [e["by"] for e in gathered(state)] == ["history", "history", "metrics", "metrics"]


def test_the_prompt_changes_one_sentence() -> None:
    assert port_prompt() == MAIN_PROMPT.replace(DELEGATION_SENTENCE, PORT_SENTENCE)
    assert port_prompt() != MAIN_PROMPT and "deploy-historian" not in port_prompt()


def test_the_spec_names_itself() -> None:
    assert PORTED.__fingerprint__() == PORTED.__fingerprint__()
    assert PORTED.__fingerprint__().startswith("ported:") and PORTED.__fingerprint__() != GRAPH.__fingerprint__()


def test_one_specialist_and_the_graph_builds_tools() -> None:
    model: Any = GenericFakeChatModel(messages=iter(()))
    b = load_bundle("INC-001")
    sink = Sink(Path(tempfile.mkdtemp()))
    graph = graph_tools(build_inquest(model, b, sink, actions=False, **VERDICTS))
    ported = graph_tools(build_inquest(model, b, sink, actions=False, main_prompt=PORTED.prompt,
                                       specialists=PORTED.specialists, **VERDICTS))
    assert sorted(ported) == ["log-analyst", "main"]
    assert ported["main"] == graph["main"]


def test_the_arm_is_graph_with_one_override() -> None:
    g, p = ARMS["graph"], ARMS["ported"]
    assert set(g.overrides) == set(p.overrides)
    assert [k for k in g.overrides if g.overrides[k] is not p.overrides[k]
            and type(g.overrides[k]) is not type(p.overrides[k])] == ["graph"]
    assert "graph" in ARMS


def _record(gathered_text: str | None) -> dict[str, Any]:
    """A ported run on INC-018: log-analyst searched the log; the graph handed over
    changes.json as GATHERED_TEXT (None: nothing gathered)."""
    calls = [
        {"agent": "main", "reads": [], "tasks": [{"description": "Search the inventory-svc logs",
                                                  "subagent_type": "log-analyst"}]},
        {"agent": "log-analyst", "reads": [{"tool": "search_logs", "args": {"service": "inventory-svc",
                                                                          "pattern": "cache miss"}}], "tasks": []},
        {"agent": "main", "reads": [], "tasks": []},
    ]
    g = {} if gathered_text is None else {"gathered": [{"by": "history", "file": "changes.json",
                                                         "text": gathered_text}]}
    return {"incident": "INC-018", "tenant": "halyard", "trajectory": calls, "graph": g,
            "cites_evidence": True, "correct": True}


def _states(r: dict[str, Any]) -> dict[str, str]:
    return {link.name: link.state for link in chain(r, load_label("INC-018"))}


def test_a_gathered_anchor_is_planned_read_and_seen() -> None:
    b = load_bundle("INC-018")
    assert {k: v for k, v in _states(_record(b["changes.json"])).items() if k in ("planned", "read", "seen")} \
        == {"planned": "pass", "read": "pass", "seen": "pass"}


def test_without_gathered_the_links_fail() -> None:
    s = _states(_record(None))
    assert s["planned"] == "fail" and s["read"] == "fail" and s["seen"] == "fail"


def test_without_the_anchor_row_seen_fails() -> None:
    s = _states(_record("[]"))
    assert s["planned"] == "pass" and s["read"] == "pass" and s["seen"] == "fail"


def test_graph_records_read_as_before() -> None:
    """No graph record carries `gathered`, so every chain on scorecard 3 is the chain the
    earlier code gave: the change is a no-op on them."""
    from inquest.trajectory import gathered_files

    rs = [r for r in read(ROOT / "runs/ch19/before.jsonl") if "model" in r]
    assert rs and not any(gathered_files(r) for r in rs)


def test_errand_on_scorecard_3() -> None:
    e = errand(_runs(SCORECARD_3))
    assert (e["runs"], e["four"], e["errand_calls"], e["total_calls"]) == (60, 60, 252, 790)
    assert (e["errand_cost"], e["total_cost"]) == (0.1504, 0.6274)


def test_nearest_change_is_a_conclusion_a_node_should_not_draw() -> None:
    from collections import Counter

    c = Counter(kind for _, kind, _ in probe())
    assert c == Counter({"nothing in the window": 9, "the label's evidence": 7, "the label's red herring": 2,
                         "not an anchor": 2})


def test_clause_3_reads_each_side() -> None:
    rows = clause3(ROOT / "regression.yml", str(ROOT / "runs/ch19/after.jsonl") + "@graph", root=ROOT)
    assert {r[4] for r in rows} <= {"inside", "unresolvable"}
    assert all((r[4] == "unresolvable") == (r[3] is None) for r in rows)


@pytest.mark.parametrize("delta,effect,want", [(-0.4, 0.35, "low"), (0.4, 0.35, "high"), (-0.2, 0.35, "inside")])
def test_the_declared_direction(delta: float, effect: float, want: str) -> None:
    assert reading(delta, effect) == want
    assert reading(delta, None) == "unresolvable"


def test_clauses_parse() -> None:
    out = ["clause 1, invariants on every scored run (pass, fail, n/a):", "  clause 1: FAIL",
           "clause 2, incidents expected right (candidate right/runs):", "  clause 2: PASS",
           "  clause 3: FAIL, outside on hard model_calls"]
    assert _clauses(out) == {"1": False, "2": True, "3": False}


def test_the_checklist_names_only_override_rows() -> None:
    data = yaml.safe_load(CHECKLIST.read_text(encoding="utf-8"))
    rows = {r["id"]: r.get("verdict") for r in yaml.safe_load((ROOT / "ledger.yml").read_text(encoding="utf-8"))}
    replace = next(i for i in data["items"] if i["id"] == "sort")["replace"]
    assert replace and all(rows[x] == "override" for x in replace)


def test_the_checklist_answers_from_files() -> None:
    lines, _ = checklist_lines()
    assert lines[1].startswith("1. ") and any("33" in x for x in lines[2:4])
    assert json.dumps(lines)


def test_the_ported_graph_runs_and_its_control_misses() -> None:
    from inquest.port_drill import ported_run, row_removed

    checks, _ = ported_run()
    assert all(checks.values()), checks
    control, _ = row_removed()
    assert not control["seen passes"]
