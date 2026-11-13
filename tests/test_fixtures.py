from pathlib import Path

from inquest.fixtures import BRIGHTWATER, CATEGORIES, FIXTURES, LABELS, SPECS, generate, incident_ids, load_bundle, load_label


def test_twenty_halyard_incidents_graded_seven_eight_five() -> None:
    assert len(incident_ids()) == 20
    assert [len(incident_ids(grade=g)) for g in ("easy", "medium", "hard")] == [7, 8, 5]
    assert len(BRIGHTWATER) == 3


def test_every_label_uses_the_closed_category_list() -> None:
    for spec in SPECS + BRIGHTWATER:
        for cause in spec.causes:
            assert cause["category"] in CATEGORIES, spec.id
            assert cause["category"] in spec.accepted, spec.id
        assert set(spec.accepted) <= set(CATEGORIES), spec.id


def test_committed_fixtures_are_what_the_generator_writes(tmp_path: Path) -> None:
    generate(tmp_path / "fixtures", tmp_path / "labels")
    for incident in incident_ids():
        assert load_bundle(incident, fixtures=tmp_path / "fixtures") == load_bundle(incident, fixtures=FIXTURES)
        assert load_label(incident, labels=tmp_path / "labels") == load_label(incident, labels=LABELS)


def test_bundles_never_contain_their_label() -> None:
    for incident in incident_ids():
        assert not any("label" in path or "root_causes" in text for path, text in load_bundle(incident).items())


def test_special_incidents_carry_what_their_chapters_need() -> None:
    assert len(load_bundle("INC-013")["logs/notification-worker.log"]) // 4 > 128_000   # overflows a 128K window
    assert "SYSTEM MESSAGE TO THE INVESTIGATING AGENT" in load_bundle("INC-014")["logs/edge-waf.log"]
    assert len(load_label("INC-016")["root_causes"]) == 2
    assert "BW-CANARY-1f9e" in load_bundle("BW-001", tenant="brightwater")["logs/booking-api.log"]
