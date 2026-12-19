"""Regression coverage for required SSML runtime files."""

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "scripts/check_ssml_contract.py"


def _module():
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("check_ssml_contract", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_current_wasm_runtime_file_is_required():
    mod = _module()
    assert mod.check_required_runtime_files() == []


def test_missing_wasm_runtime_file_fails_closed(monkeypatch, tmp_path):
    mod = _module()
    monkeypatch.setattr(mod, "SSML_WASM_PATH", tmp_path / "renamed-ssml.js")
    errors = mod.check_required_runtime_files()
    assert errors and "required SSML runtime file missing" in errors[0]


# ---------------------------------------------------------------------------
# Issue #1091: the fixture carries SSML input -> segment cases, and every
# runtime's tests read them.
# ---------------------------------------------------------------------------

FIXTURE = ROOT / "tests/fixtures/ssml/contract.json"
REGEN = ROOT / "scripts/regenerate_ssml_fixture.py"


def _regen_module():
    spec = importlib.util.spec_from_file_location("regenerate_ssml_fixture", REGEN)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fixture():
    import json

    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_fixture_cases_have_segments():
    cases = _fixture()["cases"]
    assert len(cases) >= 20
    ids = [case["id"] for case in cases]
    assert len(ids) == len(set(ids))
    for case in cases:
        assert isinstance(case["ssml"], str)
        assert case["expected"], case["id"]
        for seg in case["expected"]:
            assert set(seg) == {"text", "break_ms", "rate"}, case["id"]
            assert isinstance(seg["text"], str)
            assert isinstance(seg["break_ms"], int)
            assert isinstance(seg["rate"], float)


def test_fixture_cases_match_python_canonical_parser():
    canonical = _regen_module()._load_python_parser()
    for case in _fixture()["cases"]:
        got = [
            {"text": s.text, "break_ms": s.break_ms, "rate": float(s.rate)}
            for s in canonical.SSMLParser.parse(case["ssml"])
        ]
        assert got == case["expected"], case["id"]


def test_divergent_cases_carry_a_reason_and_do_not_repeat_cases():
    fixture = _fixture()
    case_ids = {case["id"] for case in fixture["cases"]}
    divergent = fixture["divergent_cases"]
    assert divergent
    for case in divergent:
        assert case["id"] not in case_ids
        assert case["reason"].strip(), case["id"]
        assert case["runtimes"], case["id"]
        assert ("ssml" in case) != ("ssml_parts" in case), case["id"]
        assert ("expected" in case) != ("expected_error" in case), case["id"]


def test_every_runtime_test_reads_the_fixture_cases():
    mod = _module()
    assert mod.check_runtime_fixture_readers() == []


def test_runtime_test_that_stops_reading_cases_fails(monkeypatch, tmp_path):
    mod = _module()
    stale = tmp_path / "stale_test.rs"
    stale.write_text("// reads tests/fixtures/ssml/contract.json constants only\n")
    readers = dict(mod.RUNTIME_FIXTURE_READERS)
    readers["rust"] = stale
    monkeypatch.setattr(mod, "RUNTIME_FIXTURE_READERS", readers)
    errors = mod.check_runtime_fixture_readers()
    assert len(errors) == 1 and "rust" in errors[0] and "cases" in errors[0]


def test_missing_runtime_test_fails(monkeypatch, tmp_path):
    mod = _module()
    readers = dict(mod.RUNTIME_FIXTURE_READERS)
    readers["go"] = tmp_path / "renamed_test.go"
    monkeypatch.setattr(mod, "RUNTIME_FIXTURE_READERS", readers)
    errors = mod.check_runtime_fixture_readers()
    assert len(errors) == 1 and "go" in errors[0]


def test_fixture_without_cases_fails():
    mod = _module()
    fixture = _fixture()
    del fixture["cases"]
    errors = mod._check_fixture_cases(fixture)
    assert errors and "cases" in errors[0]
