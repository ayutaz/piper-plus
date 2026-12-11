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
