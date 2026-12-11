import pytest

from foundational_fetch.registry.loader import (
    REQUIRED_FIELDS,
    RegistryError,
    get_dataset,
    load_registry,
)


def test_registry_loads_and_has_all_required_fields():
    entries = load_registry()
    assert len(entries) >= 5
    for entry in entries:
        for field in REQUIRED_FIELDS:
            assert field in entry, f"{entry.get('id')}: missing {field}"


def test_unknowns_are_explicit_strings():
    for entry in load_registry():
        for key, value in entry.items():
            if value == "":
                pytest.fail(f"{entry['id']}.{key} is empty; use 'unknown'")


def test_get_dataset():
    entry = get_dataset("ucl_opm_auditory")
    assert entry["download"]["md5"] == "b2d69aa2d656b960bd0c18968dc1a14d"
    with pytest.raises(RegistryError):
        get_dataset("does_not_exist")


def test_registry_rejects_missing_fields(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("- id: x\n  title: t\n")
    with pytest.raises(RegistryError, match="missing fields"):
        load_registry(bad)
