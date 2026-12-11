"""Tests for the design-only ORT provider contract metadata."""

from __future__ import annotations

import importlib.util
import sys

import pytest


ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_ort_provider_contract.py"


@pytest.fixture(scope="module")
def gate():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("check_ort_provider_contract", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _contract(gate):
    import tomllib

    return tomllib.loads(
        (gate.CONTRACT_PATH).read_text(encoding="utf-8")
    )


def test_current_contract_is_explicitly_design_only(gate):
    assert gate.validate_design_only_status(_contract(gate)) == []


def test_missing_design_only_marker_fails(gate):
    contract = _contract(gate)
    contract["implementation_status"].pop("verification_mode")
    errors = gate.validate_design_only_status(contract)
    assert any("verification_mode" in error for error in errors)


def test_observed_runtime_set_must_match_meta(gate):
    contract = _contract(gate)
    contract["implementation_status"]["observed"] = contract["implementation_status"]["observed"][:-1]
    errors = gate.validate_design_only_status(contract)
    assert any("runtimes must equal" in error for error in errors)


def test_malformed_metadata_fails_closed_without_throwing(gate):
    contract = _contract(gate)
    contract["meta"] = ["not", "a", "table"]
    errors = gate.validate_design_only_status(contract)
    assert any("meta" in error for error in errors)


def test_nested_apply_to_and_row_types_fail_closed(gate):
    contract = _contract(gate)
    contract["meta"]["applies_to"] = [["python"]]
    contract["implementation_status"]["observed"][0]["status"] = ["observed"]
    contract["implementation_status"]["observed"][0]["sources"] = ["../outside.py"]
    errors = gate.validate_design_only_status(contract)
    assert any("applies_to" in error for error in errors)
    assert any("invalid status" in error for error in errors)
    assert any("escapes repo" in error for error in errors)


def test_target_matrix_must_resolve_to_selection_table(gate):
    contract = _contract(gate)
    contract["selection"] = "not a table"
    errors = gate.validate_design_only_status(contract)
    assert any("target_matrix" in error for error in errors)
