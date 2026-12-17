"""Regression tests for structured CLI argument fixtures."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/check_cli_flag_parity.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_cli_flag_parity", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_phoneme_silence_fixture_consumers_are_real_sources():
    gate = _load()
    contract = gate._load_contract()
    entry = next(flag for flag in contract["flags"] if flag["flag"] == "phoneme-silence")
    runtimes = {
        runtime["key"]: (runtime["label"], ROOT / runtime["path"])
        for runtime in contract["runtimes"]
    }

    assert gate._fixture_failures(entry, runtimes) == []


def test_missing_fixture_consumer_fails_closed():
    gate = _load()
    contract = gate._load_contract()
    entry = copy.deepcopy(next(flag for flag in contract["flags"] if flag["flag"] == "phoneme-silence"))
    runtimes = {
        runtime["key"]: (runtime["label"], ROOT / runtime["path"])
        for runtime in contract["runtimes"]
    }
    entry["fixture_test_paths"] = ["tests/scripts/missing_cli_test.py"]

    failures = gate._fixture_failures(entry, runtimes)
    assert any("fixture consumer test missing" in failure for failure in failures)


def test_stale_help_syntax_fails_closed(tmp_path):
    gate = _load()
    help_file = tmp_path / "csharp.txt"
    help_file.write_text("--phoneme-silence <phoneme> <seconds>\n", encoding="utf-8")
    entry = {
        "help_files": {"csharp": str(help_file)},
        "help_tokens": {"csharp": ["--phoneme-silence", "<phoneme>:<seconds>"]},
    }

    failures = gate._help_failures(entry)
    assert any("<phoneme>:<seconds>" in failure for failure in failures)


def _sentence_silence_entry(gate):
    contract = gate._load_contract()
    return copy.deepcopy(
        next(flag for flag in contract["flags"] if flag["flag"] == "sentence-silence")
    )


_COMMON = ["python_runtime", "rust", "go", "csharp", "cpp"]


def test_sentence_silence_defaults_match_contract():
    """Issue #1074: every runtime's default equals the contract default."""
    gate = _load()
    entry = _sentence_silence_entry(gate)

    assert entry["default"] == 0.2
    assert gate._default_failures(entry, _COMMON) == []


def test_default_mismatch_fails_closed(tmp_path):
    gate = _load()
    source = tmp_path / "const.py"
    source.write_text("DEFAULT_SENTENCE_SILENCE = 0.0\n", encoding="utf-8")
    entry = {
        "flag": "sentence-silence",
        "default": 0.2,
        "default_pins": [
            {
                "runtime": "python_runtime",
                "path": str(source),
                "pattern": r"^DEFAULT_SENTENCE_SILENCE\s*=\s*([0-9.]+)",
            }
        ],
    }

    failures = gate._default_failures(entry, ["python_runtime"])
    assert any("default is 0.0" in failure for failure in failures)


def test_default_pin_without_match_fails_closed(tmp_path):
    gate = _load()
    source = tmp_path / "const.py"
    source.write_text("SOMETHING_ELSE = 0.2\n", encoding="utf-8")
    entry = {
        "flag": "sentence-silence",
        "default": 0.2,
        "default_pins": [
            {
                "runtime": "python_runtime",
                "path": str(source),
                "pattern": r"^DEFAULT_SENTENCE_SILENCE\s*=\s*([0-9.]+)",
            }
        ],
    }

    failures = gate._default_failures(entry, ["python_runtime"])
    assert any("default pin not found" in failure for failure in failures)


def test_runtime_without_default_pin_fails_closed():
    gate = _load()
    entry = _sentence_silence_entry(gate)
    entry["default_pins"] = [pin for pin in entry["default_pins"] if pin["runtime"] != "go"]

    failures = gate._default_failures(entry, _COMMON)
    assert any("no default pin for runtime 'go'" in failure for failure in failures)
