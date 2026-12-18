"""JSONL ``prosody_features`` contract gate (Issue #1086).

``docs/spec/inference-input-contract.toml`` ``[prosody_features.jsonl]``
names two shared fixtures and the runtime tests that load them. This gate
keeps the fixtures self-consistent and fails when a listed consumer stops
naming the fixture, so a runtime cannot drop the parity check silently.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACT = REPO_ROOT / "docs/spec/inference-input-contract.toml"


def _section() -> dict:
    with CONTRACT.open("rb") as f:
        return tomllib.load(f)["prosody_features"]["jsonl"]


def _cases() -> dict:
    return json.loads((REPO_ROOT / _section()["jsonl_cases"]).read_text("utf-8"))


def _decode_element(element: object) -> list[int]:
    """Reference decoder for one element, written from the contract text."""
    if element is None:
        return [0, 0, 0]
    if isinstance(element, dict):
        return [element[k] for k in ("a1", "a2", "a3")]
    assert isinstance(element, list)
    assert len(element) == 3
    return list(element)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def test_error_codes_are_declared() -> None:
    with CONTRACT.open("rb") as f:
        codes = set(tomllib.load(f)["prosody_features"]["error_codes"]["codes"])
    for case in _cases()["invalid"]:
        assert case["error_code"] in codes, case["name"]


def test_valid_cases_decode_to_expected() -> None:
    cases = _cases()
    for case in cases["valid"]:
        entry = json.loads(case["line"])
        assert entry["phoneme_ids"] == cases["phoneme_ids"], case["name"]
        field = entry.get("prosody_features")
        if case["expected"] is None:
            assert field is None, case["name"]
            continue
        rows = [_decode_element(e) for e in field]
        assert rows == case["expected"], case["name"]
        assert len(rows) == len(entry["phoneme_ids"]), case["name"]
        assert all(_is_int(v) for row in rows for v in row), case["name"]


def test_invalid_cases_break_one_rule() -> None:
    """Each invalid line fails the reference decoder (sanity of the fixture)."""
    for case in _cases()["invalid"]:
        entry = json.loads(case["line"])
        field = entry["prosody_features"]
        if case["error_code"] == "not-a-list":
            assert not isinstance(field, list), case["name"]
            continue
        if case["error_code"] == "wrong-shape-time-dim":
            assert len(field) != len(entry["phoneme_ids"]), case["name"]
            continue
        with pytest.raises((AssertionError, KeyError)):
            rows = [_decode_element(e) for e in field]
            assert all(_is_int(v) for row in rows for v in row)


def test_cli_fixture_lines_are_the_first_valid_cases() -> None:
    """Every CLI line decodes to the same rows, so CLIs must write equal audio."""
    lines = [
        line
        for line in (REPO_ROOT / _section()["cli_jsonl"])
        .read_text("utf-8")
        .splitlines()
        if line.strip()
    ]
    valid = _cases()["valid"]
    by_line = {case["line"]: case for case in valid}
    assert len(lines) == 3
    expected = {json.dumps(by_line[line]["expected"]) for line in lines}
    assert len(expected) == 1
    assert next(iter(expected)) != json.dumps(None)
    forms = set()
    for line in lines:
        for element in json.loads(line)["prosody_features"]:
            forms.add(type(element).__name__)
    assert forms == {"dict", "list", "NoneType"}


def test_consumers_name_a_fixture() -> None:
    section = _section()
    consumers = section["consumers"]
    assert consumers, "consumers must list the runtime tests that load the fixtures"
    fixture_names = (
        Path(section["jsonl_cases"]).name,
        Path(section["cli_jsonl"]).name,
    )
    for rel in consumers:
        path = REPO_ROOT / rel
        assert path.is_file(), rel
        text = path.read_text("utf-8")
        assert any(name in text for name in fixture_names), rel
