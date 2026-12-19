"""Language segmentation fixture: generator and sync gate (Issue #1095)."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = REPO_ROOT / "tests/fixtures/g2p/language_segmentation_cases.json"


def _load(name: str):
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def gate():
    return _load("check_language_segmentation_consistency")


@pytest.fixture(scope="module")
def generator():
    return _load("regenerate_language_segmentation_fixture")


def test_fixture_is_generated_from_python_g2p(generator) -> None:
    assert generator.main(["--check"]) == 0


def test_copies_match_the_fixture(gate) -> None:
    assert gate.main([]) == 0


def test_fixture_covers_the_issue_cases() -> None:
    cases = json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]
    langs = [{e["language"] for e in c["expected"]} for c in cases]
    for pair in ({"ja", "en"}, {"zh", "en"}, {"ko", "en"}):
        assert any(pair <= s for s in langs), pair
    assert any(s == {"zh"} for s in langs), "a kanji-only zh case"
    for default in ("es", "fr", "pt"):
        assert any(c["default_latin"] == default for c in cases), default


def _write(tmp_path: Path, data: dict) -> Path:
    p = tmp_path / "cases.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return p


@pytest.fixture
def data() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_schema_accepts_the_fixture(gate, data, tmp_path) -> None:
    gate.validate_language_segmentation_schema(_write(tmp_path, data))


def test_schema_rejects_a_duplicate_case_id(gate, data, tmp_path) -> None:
    bad = copy.deepcopy(data)
    bad["cases"].append(copy.deepcopy(bad["cases"][0]))
    with pytest.raises(ValueError, match="duplicated"):
        gate.validate_language_segmentation_schema(_write(tmp_path, bad))


def test_schema_rejects_an_unknown_divergence(gate, data, tmp_path) -> None:
    bad = copy.deepcopy(data)
    bad["known_divergences"] = {"go": {"no_such_case": "reason"}}
    with pytest.raises(ValueError, match="unknown case"):
        gate.validate_language_segmentation_schema(_write(tmp_path, bad))


def test_schema_rejects_a_divergence_without_reason(gate, data, tmp_path) -> None:
    bad = copy.deepcopy(data)
    bad["known_divergences"] = {"go": {bad["cases"][0]["id"]: ""}}
    with pytest.raises(ValueError, match="needs a reason"):
        gate.validate_language_segmentation_schema(_write(tmp_path, bad))


def test_schema_rejects_a_malformed_segment(gate, data, tmp_path) -> None:
    bad = copy.deepcopy(data)
    bad["cases"][0]["expected"] = [["ja", "x"]]
    with pytest.raises(ValueError, match="expected"):
        gate.validate_language_segmentation_schema(_write(tmp_path, bad))
