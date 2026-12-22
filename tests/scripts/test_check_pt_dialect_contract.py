"""Regression coverage for the exact Portuguese runtime mirror set."""

import importlib.util
import sys
import tomllib
from pathlib import Path


ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "scripts/check_pt_dialect_contract.py"


def _module():
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("check_pt_dialect_contract", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_current_contract_has_exact_nine_runtime_keys():
    mod = _module()
    contract = tomllib.loads(
        (ROOT / "docs/spec/pt-dialect-contract.toml").read_text(encoding="utf-8")
    )
    assert set(contract["runtimes"]) == mod.EXPECTED_RUNTIME_KEYS


def test_missing_runtime_key_is_a_gate_error():
    mod = _module()
    runtimes = dict.fromkeys(mod.EXPECTED_RUNTIME_KEYS, "placeholder")
    runtimes.pop("cpp_source")
    errors = mod.check_runtime_keys(runtimes)
    assert errors and "cpp_source" in errors[0]


def test_current_contract_lists_a_parity_test_per_runtime():
    mod = _module()
    contract = tomllib.loads(
        (ROOT / "docs/spec/pt-dialect-contract.toml").read_text(encoding="utf-8")
    )
    assert set(contract["parity_tests"]) == mod.EXPECTED_PARITY_TEST_KEYS
    assert mod.check_parity_tests(contract["parity_tests"]) == []


def test_missing_parity_test_key_is_a_gate_error():
    mod = _module()
    contract = tomllib.loads(
        (ROOT / "docs/spec/pt-dialect-contract.toml").read_text(encoding="utf-8")
    )
    tests = dict(contract["parity_tests"])
    tests.pop("go")
    errors = mod.check_parity_tests(tests)
    assert errors and "go" in errors[0]


def test_parity_test_that_does_not_read_the_fixture_is_a_gate_error():
    mod = _module()
    contract = tomllib.loads(
        (ROOT / "docs/spec/pt-dialect-contract.toml").read_text(encoding="utf-8")
    )
    tests = dict(contract["parity_tests"])
    # A real file that does not open the parity fixture.
    tests["go"] = "src/go/phonemize/portuguese.go"
    errors = mod.check_parity_tests(tests)
    assert len(errors) == 1
    assert "src/go/phonemize/portuguese.go" in errors[0]
    assert "pt_dialect_parity.json" in errors[0]


def test_parity_test_that_does_not_exist_is_a_gate_error():
    mod = _module()
    contract = tomllib.loads(
        (ROOT / "docs/spec/pt-dialect-contract.toml").read_text(encoding="utf-8")
    )
    tests = dict(contract["parity_tests"])
    tests["cpp"] = "src/cpp/tests/no_such_test.cpp"
    errors = mod.check_parity_tests(tests)
    assert len(errors) == 1 and "no_such_test.cpp" in errors[0]


def _contract():
    return tomllib.loads(
        (ROOT / "docs/spec/pt-dialect-contract.toml").read_text(encoding="utf-8")
    )


def test_current_contract_lists_an_entry_point_test_per_entry():
    mod = _module()
    contract = _contract()
    assert set(contract["entry_point_tests"]) == mod.EXPECTED_ENTRY_POINT_TEST_KEYS
    assert (
        mod.check_entry_point_tests(
            contract["entry_point_tests"], contract["language_codes"]
        )
        == []
    )


def test_missing_entry_point_test_key_is_a_gate_error():
    mod = _module()
    contract = _contract()
    tests = dict(contract["entry_point_tests"])
    del tests["cpp_c_api"]
    errors = mod.check_entry_point_tests(tests, contract["language_codes"])
    assert errors and "cpp_c_api" in errors[0]


def test_entry_point_test_that_misses_a_code_is_a_gate_error():
    """Issue #1399: a test that reads only ``pt`` / ``pt-PT`` does not pin the aliases."""
    mod = _module()
    contract = _contract()
    tests = dict(contract["entry_point_tests"])
    # Opens the fixture but names neither pt-BR nor pt-br.
    tests["go"] = "src/go/phonemize/pt_dialect_parity_test.go"
    errors = mod.check_entry_point_tests(tests, contract["language_codes"])
    assert len(errors) == 1
    assert "pt-BR" in errors[0] and "pt-br" in errors[0]


def test_entry_point_test_that_does_not_read_the_fixture_is_a_gate_error():
    mod = _module()
    contract = _contract()
    tests = dict(contract["entry_point_tests"])
    tests["npm"] = "src/wasm/openjtalk-web/src/language-code.js"
    errors = mod.check_entry_point_tests(tests, contract["language_codes"])
    assert any("does not open pt_dialect_parity.json" in e for e in errors)
