"""Chapter 19: the shared harness profile, its overlays, and its two ledger readers."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from inquest.diff import ARMS
from inquest.profile import (
    ORG_PATH,
    Overlay,
    ProfileRefused,
    apply,
    build_for,
    declared,
    load,
    problems,
    seal,
)
from inquest.profile_drill import LOOSEN


def test_the_committed_profile_is_the_build_it_names() -> None:
    p = load()
    assert problems(p) == []
    assert p.build == "ported" and p.pin["deepagents"] == declared()
    assert ARMS["graph"].overrides["profile"].__fingerprint__() == f"profile:{p.hash}"


def test_the_pin_is_read_from_the_project_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from inquest.profile import project

    root = Path(__file__).resolve().parents[1]
    # The project the pin is read from now: the checkout, or a candidate's (INQUEST_PROJECT).
    text = (project() / "pyproject.toml").read_text(encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(text.replace(f"deepagents=={declared()}", "deepagents==9.9.9"),
                                             encoding="utf-8")
    shutil.copyfile(project() / "uv.lock", tmp_path / "uv.lock")
    monkeypatch.setenv("INQUEST_PROJECT", str(tmp_path))
    assert declared() == "9.9.9"
    bumped = seal(load(root / "profile.yml"))
    assert bumped.pin["deepagents"] == "9.9.9" and bumped.hash != load(root / "profile.yml").hash
    assert any("the environment has" in x for x in problems(bumped))


@pytest.mark.parametrize("name", sorted(LOOSEN))
def test_an_overlay_that_loosens_is_refused(name: str) -> None:
    import yaml

    root = Path(__file__).resolve().parents[1]
    base = yaml.safe_load((root / "teams" / "brightwater.yml").read_text(encoding="utf-8"))
    with pytest.raises(ProfileRefused):
        apply(load(), Overlay.from_data({**base, **LOOSEN[name]}))


def test_both_teams_share_the_profile_and_the_organisations_memory_read_only() -> None:
    halyard, brightwater = build_for("halyard"), build_for("brightwater")
    assert halyard.profile.hash == brightwater.profile.hash
    for b in (halyard, brightwater):
        assert ORG_PATH in b.policy.deny_write
        assert "/memories/org/AGENTS.md" in b.memory.files
    assert "/memories/AGENTS.md" in halyard.memory.files and "/memories/AGENTS.md" not in brightwater.memory.files
    assert brightwater.bounds.for_tenant("brightwater").daily_dollars == 10.0
    assert "/workspace/" in brightwater.policy.deny_write and "/workspace/" not in halyard.policy.deny_write


def test_a_tightening_overlay_applies_and_an_unknown_key_is_refused() -> None:
    o = Overlay.from_data({"team": "brightwater", "tenant": "brightwater", "incident": "BW-001",
                           "bounds": {"daily_dollars": 5.0}})
    assert apply(load(), o).bounds.for_tenant("brightwater").daily_dollars == 5.0
    with pytest.raises(ProfileRefused, match="unknown keys"):
        Overlay.from_data({"team": "brightwater", "tenant": "brightwater", "incident": "BW-001", "routes": []})


def test_the_two_ledger_readers_name_the_pin_and_the_registry() -> None:
    import tempfile

    from inquest.agent import build_inquest
    from inquest.fixtures import load_bundle
    from inquest.profile import dependency_pin_value, profile_registry_value
    from inquest.skills_drill import Recording
    from inquest.tools import Sink

    agent = build_inquest(Recording(messages=iter(())), load_bundle("INC-001"), Sink(Path(tempfile.mkdtemp())))
    pin = dependency_pin_value(agent)
    assert pin.startswith(f"deepagents {declared()} requires ") and "pinned exactly" in pin
    assert profile_registry_value(agent).endswith("this build: no profile")


def test_seal_without_build_keeps_the_build_the_profile_names() -> None:
    p = load()
    assert seal(p).build == p.build


def test_seal_with_build_names_that_arm() -> None:
    other = "graph" if load().build != "graph" else "ported"
    sealed = seal(load(), build=other)
    assert sealed.build == other and problems(sealed) == []
    assert sealed.hash != seal(load()).hash


def test_seal_refuses_a_build_that_is_not_an_arm(capsys: pytest.CaptureFixture[str]) -> None:
    from inquest.profile import PROFILE, main, project

    with pytest.raises(ProfileRefused, match="no arm by that name"):
        seal(load(), build="no-such-arm")
    before = (project() / PROFILE).read_bytes()
    assert main(["seal", "--build", "no-such-arm"]) == 2
    assert "no arm by that name" in capsys.readouterr().err
    assert (project() / PROFILE).read_bytes() == before
