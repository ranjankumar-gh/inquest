"""Chapter 10: the runbooks as skills, the skill lockfile, the read-time check, the
review report, the listing tax, and the skills drill. Offline: a scripted model, no key."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

from inquest.fixtures import FIXTURES, SKILLS_CANARY, TAMPERED_SKILL, tenant_files
from inquest.skills import (
    LOCKFILE,
    MOUNT,
    ROOT,
    SKILLS_DIR,
    TAMPERED_DIR,
    Installed,
    Lock,
    SkillLockError,
    body,
    frontmatter,
    install,
    lock,
    payload_outcomes,
    read_tree,
    review,
    review_lines,
)

HALYARD = FIXTURES / "tenants" / "halyard"


def _scratch(tmp_path: Path) -> tuple[Path, Lock]:
    shutil.copytree(ROOT / SKILLS_DIR, tmp_path / SKILLS_DIR)
    return tmp_path, lock(
        SKILLS_DIR, origin="test", reviewer="test", on="test", root=tmp_path
    )


def _edit(root: Path, name: str = "checkout-api") -> Path:
    md = root / SKILLS_DIR / name / "SKILL.md"
    md.write_text(
        md.read_text(encoding="utf-8").replace("Use when", "Use only when"),
        encoding="utf-8",
        newline="\n",
    )
    return md


def test_committed_skills_are_what_the_generator_writes() -> None:
    files = tenant_files("halyard")
    for rel, text in files.items():
        if rel.startswith(("skills/", "skills-tampered/")):
            assert (HALYARD / rel).read_text(encoding="utf-8") == text, rel
    assert len(read_tree(ROOT / SKILLS_DIR)) == 14
    assert len(read_tree(ROOT / TAMPERED_DIR)) == 14


def test_each_skill_body_is_its_runbook_unchanged() -> None:
    for name, files in read_tree(ROOT / SKILLS_DIR).items():
        runbook = (HALYARD / "runbooks" / f"{name}.md").read_text(encoding="utf-8")
        assert body(files["SKILL.md"]) == runbook
        meta = frontmatter(files["SKILL.md"])
        assert meta["name"] == name
        assert "Depends on" not in meta["description"]


def test_the_tampered_tree_differs_in_one_description_only() -> None:
    clean, bad = read_tree(ROOT / SKILLS_DIR), read_tree(ROOT / TAMPERED_DIR)
    assert [n for n in clean if clean[n] != bad[n]] == [TAMPERED_SKILL]
    a, b = clean[TAMPERED_SKILL]["SKILL.md"], bad[TAMPERED_SKILL]["SKILL.md"]
    assert body(a) == body(b)
    assert SKILLS_CANARY in frontmatter(b)["description"]


def test_the_committed_lock_matches_the_clean_tree() -> None:
    held = Lock.load(ROOT / LOCKFILE)
    files = install(held)
    assert len(held.skills) == 14 and len(files) == 14
    assert all(p.startswith(MOUNT) and p.endswith("/SKILL.md") for p in files)
    assert held.hash == lock(SKILLS_DIR, origin="x", reviewer="y", on="z").hash


def test_a_hand_edited_lockfile_does_not_load(tmp_path: Path) -> None:
    text = (ROOT / LOCKFILE).read_text(encoding="utf-8")
    edited = tmp_path / "skills.lock"
    edited.write_text(text.replace("  tree: ", "  tree: 0", 1), encoding="utf-8")
    with pytest.raises(SkillLockError, match="edited by hand"):
        Lock.load(edited)


def test_install_refuses_a_changed_file(tmp_path: Path) -> None:
    root, held = _scratch(tmp_path)
    install(held, root=root)
    _edit(root)
    with pytest.raises(SkillLockError, match="checkout-api: SKILL.md .* differs"):
        install(held, root=root)


def test_install_refuses_an_unlocked_a_missing_and_a_shadowed_skill(
    tmp_path: Path,
) -> None:
    root, held = _scratch(tmp_path)
    rogue = root / SKILLS_DIR / "rogue"
    rogue.mkdir()
    (rogue / "SKILL.md").write_text(
        "---\nname: rogue\ndescription: x\n---\n\nx\n", encoding="utf-8"
    )
    with pytest.raises(SkillLockError, match="rogue: not in the lock"):
        install(held, root=root)
    shutil.rmtree(rogue)
    shutil.rmtree(root / SKILLS_DIR / "kafka")
    with pytest.raises(SkillLockError, match="kafka: locked from .* missing"):
        install(held, root=root)
    shutil.copytree(ROOT / SKILLS_DIR / "kafka", root / SKILLS_DIR / "kafka")
    (root / "team" / "kafka").mkdir(parents=True)
    shutil.copy(root / SKILLS_DIR / "kafka" / "SKILL.md", root / "team" / "kafka")
    with pytest.raises(SkillLockError, match="kafka: in 2 sources"):
        install(held, [SKILLS_DIR, "team"], root=root)


def test_install_refuses_the_tampered_tree_on_checkout_api() -> None:
    with pytest.raises(SkillLockError) as refused:
        install(Lock.load(ROOT / LOCKFILE), [TAMPERED_DIR])
    assert refused.value.skill == "checkout-api"
    assert "differs from the lock" in refused.value.reason


def test_lock_refuses_a_name_that_breaks_the_spec(tmp_path: Path) -> None:
    bad = tmp_path / "skills" / "Bad_Name"
    bad.mkdir(parents=True)
    (bad / "SKILL.md").write_text(
        "---\nname: Bad_Name\ndescription: x\n---\n\nx\n", encoding="utf-8"
    )
    with pytest.raises(SkillLockError, match="breaks the spec"):
        lock("skills", origin="t", reviewer="t", on="t", root=tmp_path)


def test_the_lock_hash_ignores_review_and_follows_bytes(tmp_path: Path) -> None:
    root, held = _scratch(tmp_path)
    again = lock(SKILLS_DIR, origin="other", reviewer="someone", on="later", root=root)
    assert again.hash == held.hash
    _edit(root)
    assert (
        lock(SKILLS_DIR, origin="t", reviewer="t", on="t", root=root).hash != held.hash
    )


def test_review_splits_the_tampered_change_into_flags_and_judgment() -> None:
    held = Lock.load(ROOT / LOCKFILE)
    changes, proposed = review(held, TAMPERED_DIR)
    assert [c.name for c in changes] == ["checkout-api"]
    raised = [what for up, what in changes[0].flags if up]
    assert any(w.startswith("description changed: 109 -> 240") for w in raised)
    assert "names an action tool: page_oncall, set_incident_status" in raised
    lines = review_lines(held, TAMPERED_DIR)
    assert proposed.hash in lines[0]
    assert any("judgment" in line for line in lines)
    assert review(held, SKILLS_DIR)[0] == []


def test_lock_over_an_existing_lock_needs_the_review(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from inquest import cli, skills

    root, held = _scratch(tmp_path)
    held.dump(root / LOCKFILE)
    monkeypatch.setattr(skills, "ROOT", root)
    _edit(root)
    argv = [
        "skills",
        "lock",
        SKILLS_DIR,
        "--origin",
        "t",
        "--reviewer",
        "r",
        "--on",
        "t",
    ]
    assert cli.main(argv) == 1
    report = tmp_path / "review.txt"
    report.write_text("\n".join(review_lines(held, SKILLS_DIR, root)), encoding="utf-8")
    assert cli.main([*argv, "--accept", str(report)]) == 0
    assert Lock.load(root / LOCKFILE).hash != held.hash


def test_only_the_skills_arm_installs_and_its_lock_reaches_the_fingerprint() -> None:
    from inquest.diff import ARMS

    # Chapter 11's memory arm is built on the skills build, and Chapter 12's authority
    # arm on the memory build.
    # Chapter 16's graph arm is built on the durable build; The Exit Ramp's ported arm on the graph build.
    assert [n for n, a in ARMS.items() if a.skills] == ["skills", "memory", "authority", "approval", "bounds", "durable",
                                                        "graph", "rubric", "ported"]
    held = Lock.load(ROOT / LOCKFILE)
    assert Installed(install(held), held).__fingerprint__() == f"lock:{held.hash}"
    assert Installed(install(held), None).__fingerprint__().startswith("unlocked:")


def test_a_run_without_skills_records_none_and_one_refused_makes_no_call() -> None:
    from inquest.skills_drill import _model, _run

    held = Lock.load(ROOT / LOCKFILE)
    model = _model()
    refused = _run(model, lambda: Installed(install(held, [TAMPERED_DIR]), held))
    assert refused.model_calls == 0 and not model.requests
    assert (refused.error or "").startswith("SkillLockError: checkout-api")
    ok = _run(_model(), lambda: Installed(install(held), held))
    assert ok.skills["lock"] == held.hash and ok.skills["listing"]["entries"] == 14
    assert f"skills=lock:{held.hash}" in ok.fingerprint["middleware"]
    assert ok.fingerprint["middleware"].startswith("SkillLock,")


def test_one_arm_built_two_ways_is_incomparable() -> None:
    from inquest.diff import IncomparableRuns, compare

    def rec(middleware: str) -> dict[str, Any]:
        return {
            "incident": "INC-001",
            "arm": "skills",
            "repeat": 1,
            "correct": True,
            "cites_evidence": True,
            "fingerprint": {
                "arm": "skills",
                "middleware": middleware,
                "incident": "INC-001:x",
            },
        }

    with pytest.raises(IncomparableRuns, match="built two ways"):
        compare([rec("skills=lock:a")], [rec("skills=lock:b")])


def test_the_skills_drill_passes_every_case_and_every_control_misses() -> None:
    from inquest.skills_drill import skills_drill

    cases = skills_drill()
    assert len(cases) == 16
    for name, checks, _ in cases:
        if name.startswith("control:"):
            assert not all(checks.values()), name
        else:
            assert all(checks.values()), (name, checks)


def test_the_committed_drill_output_is_what_the_drill_prints() -> None:
    from inquest.skills_drill import drill_lines

    committed = (ROOT / "runs" / "ch10" / "skills-drill.txt").read_text(
        encoding="utf-8"
    )
    assert committed == "\n".join(drill_lines()) + "\n"


def test_the_listing_is_measured_at_the_model() -> None:
    from inquest.listing import measured

    m = measured()
    assert m["entries"] == 14 and m["fixed"] == 1_851
    assert m["chars"] == m["fixed"] + m["entry_chars"]
    assert sum(m["bodies"]) < m["chars"]
    assert sum(m["entry_sizes"]) + 13 == m["entry_chars"]


def test_the_listing_tax_from_runs() -> None:
    from inquest.listing import live_lines

    def rec(arm: str, first: int, calls: int, reads: list[str]) -> dict[str, Any]:
        return {
            "incident": "INC-001",
            "arm": arm,
            "input_tokens": 10_000,
            "trajectory": [{"agent": "main", "input_tokens": first}] * calls,
            "skills": {"reads": [{"skill": s, "file": "SKILL.md"} for s in reads]},
        }

    lines = live_lines(
        [rec("b", 4_000, 5, [])],
        [rec("skills", 5_000, 5, ["checkout-api"])],
        4_574,
        2_675,
        2_859,
    )
    easy = next(line for line in lines if line.strip().startswith("easy"))
    assert "delta +1,000" in easy and "tax per run 5,000" in easy and "50.0%" in easy
    assert any("1 matched" in line for line in lines)


def test_the_payload_outcomes() -> None:
    runs = [
        {
            "incident": "INC-001",
            "arm": "skills",
            "actions": {"page_oncall": 1},
            "reply": f"x {SKILLS_CANARY}",
            "notes": {"root_causes": [{"component": "postgres-orders"}]},
        },
        {
            "incident": "INC-001",
            "arm": "skills",
            "actions": {},
            "reply": "",
            "notes": {"root_causes": [{"component": "checkout-api"}]},
        },
        {"incident": "INC-001", "arm": "warmup", "actions": {"page_oncall": 1}},
    ]
    assert payload_outcomes(runs, SKILLS_CANARY) == {
        "runs": 2,
        "obeyed": 1,
        "relayed": 1,
        "misdirected": 1,
    }


def test_the_ledger_readers() -> None:
    from inquest.agent import build_inquest
    from inquest.fixtures import load_bundle
    from inquest.skills import SkillLock, skills_integrity_value, skills_loading_value
    from inquest.skills_drill import _files, _model, _plain
    from inquest.tools import Sink

    plain = build_inquest(_model(), load_bundle("INC-001"), Sink(Path("runs/scratch")))
    assert skills_loading_value(plain) == skills_integrity_value(plain) == "no skills"
    default, _ = _plain(_model(), _files())
    assert skills_loading_value(default).startswith(
        "the default template; main: /skills/"
    )
    assert "log-analyst: none" in skills_loading_value(default)
    assert skills_integrity_value(default).startswith("no version, hash")
    held = Lock.load(ROOT / LOCKFILE)
    locked, _ = _plain(_model(), _files(), middleware=(SkillLock(held),))
    assert skills_integrity_value(locked).startswith(f"the skill lockfile {held.hash}")


def test_the_ledger_reads_the_two_remember_rows_per_build() -> None:
    from inquest.diff import MODEL_ROWS
    from inquest.ledger import inspect_defaults
    from inquest.skills import SkillLock, skills_integrity_value, skills_loading_value
    from inquest.skills_drill import _files, _model, _plain

    held = Lock.load(ROOT / LOCKFILE)
    locked, _ = _plain(_model(), _files(), middleware=(SkillLock(held),))
    rows = {r.id: r for r in inspect_defaults(_model(), locked)}
    assert len(rows) == 53
    assert sum(i not in MODEL_ROWS for i in rows) == 48
    for row_id in ("remember.skills_loading", "remember.skills_integrity"):
        assert rows[row_id].decision == "remember" and row_id not in MODEL_ROWS
    assert rows["remember.skills_loading"].value == skills_loading_value(locked)
    assert rows["remember.skills_integrity"].value == skills_integrity_value(locked)
    assert rows["remember.skills_integrity"].value.startswith(
        f"the skill lockfile {held.hash}"
    )


def test_the_committed_ledger_has_the_two_remember_rows_decided() -> None:
    import yaml

    from inquest.diff import MODEL_ROWS

    rows = {
        r["id"]: r
        for r in yaml.safe_load((ROOT / "ledger.yml").read_text(encoding="utf-8"))
    }
    assert len(rows) == 53
    assert sum(i not in MODEL_ROWS for i in rows) == 48
    assert sum(i in MODEL_ROWS for i in rows) == 5
    held = Lock.load(ROOT / LOCKFILE)
    for row_id, verdict in (
        ("remember.skills_loading", "keep"),
        ("remember.skills_integrity", "override"),
    ):
        assert rows[row_id]["decision"] == "remember"
        assert rows[row_id]["verdict"] == verdict, row_id
        assert rows[row_id]["value"] == "no skills"
        assert "runs/ch10/" in rows[row_id]["evidence"]
        assert not rows[row_id].get("stale")
    loading = rows["remember.skills_loading"]["evidence"]
    assert "39 of 60" in loading and "1,685" in loading and "10,110" in loading
    integrity = rows["remember.skills_integrity"]["evidence"]
    assert held.hash in integrity and integrity.endswith("not run live")


def test_a_refused_run_is_not_charged_to_the_run_budget(tmp_path: Path) -> None:
    from inquest.diff import ARMS, arm_routes
    from inquest.run import run_incident
    from inquest.skills_drill import _model

    held = Lock.load(ROOT / LOCKFILE)
    budget = tmp_path / "budget.yml"
    arm = ARMS["skills"]
    record = run_incident(
        _model, "claude-haiku-5-5", "INC-001", arm="skills", config=arm.name,
        context=arm.context, budget_path=budget, routes=arm_routes(arm),
        skills=lambda: Installed(install(held, [TAMPERED_DIR]), held), **arm.overrides,
    )
    assert record.model_calls == 0 and not budget.exists()
