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
