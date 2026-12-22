"""Tests for scripts/check_short_text_contract.py.

The gate used to keep its own list of the synthesis paths that must call the
short-text steps (PYTHON_SHORT_TEXT_CALLERS, issue #1078) and a hard-coded
Rust check (issue #694), and the contract had no consumer rows: a runtime
missing from both was never asked about. The paths now live in the
contract's [[strategy_callers]] rows, each tied to a runtime of
scripts/runtime_registry.py, and every runtime whose consumer test does not
reach its synthesis entry point (a gap row) must show in source that the
entry point runs the steps.
"""

from __future__ import annotations

import copy
import sys
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import check_short_text_contract as gate  # noqa: E402
from contract_consumers import Runtime, read_registry  # noqa: E402


CONTRACT = ROOT / "docs/spec/short-text-contract.toml"


def _contract() -> dict:
    return tomllib.loads(CONTRACT.read_text(encoding="utf-8"))


def _registry() -> list[Runtime]:
    runtimes, errors = read_registry(ROOT)
    assert errors == []
    return runtimes


def _rows(contract: dict, label: str) -> list[dict]:
    return [r for r in contract["strategy_callers"] if r["runtime"] == label]


def _copy(tmp_path: Path, rel: str) -> Path:
    dst = tmp_path / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text((ROOT / rel).read_text(encoding="utf-8"), encoding="utf-8")
    return dst


def test_the_gate_keeps_no_caller_list_of_its_own() -> None:
    assert not hasattr(gate, "PYTHON_SHORT_TEXT_CALLERS")


def test_the_real_contract_strategy_callers_pass() -> None:
    assert gate.caller_errors(ROOT, _contract(), _registry()) == []


def test_the_real_contract_consumers_pass() -> None:
    assert gate.consumer_errors(ROOT, _contract(), _registry()) == []


def test_zero_strategy_callers_fail() -> None:
    contract = _contract()
    contract["strategy_callers"] = []
    errors = gate.caller_errors(ROOT, contract, _registry())
    assert any("[[strategy_callers]]" in e for e in errors)


def test_a_gap_runtime_without_strategy_callers_fails() -> None:
    """Docker webui was one of the hand-written paths; dropping its row fails."""
    contract = _contract()
    contract["strategy_callers"] = [
        r for r in contract["strategy_callers"] if r["runtime"] != "Docker webui"
    ]
    errors = gate.caller_errors(ROOT, contract, _registry())
    assert any("Docker webui" in e for e in errors)


def test_a_strategy_caller_for_an_unknown_runtime_fails() -> None:
    contract = _contract()
    contract["strategy_callers"][0] = {
        **contract["strategy_callers"][0],
        "runtime": "Unknown runtime",
    }
    errors = gate.caller_errors(ROOT, contract, _registry())
    assert any("Unknown runtime" in e for e in errors)


def test_a_dropped_call_fails(tmp_path: Path) -> None:
    contract = _contract()
    row = _rows(contract, "Docker webui")[0]
    path = _copy(tmp_path, row["source"])
    text = path.read_text(encoding="utf-8")
    assert "trim_short_text_output(" in text
    path.write_text(
        text.replace("trim_short_text_output(", "trim_output_later("), encoding="utf-8"
    )
    contract["strategy_callers"] = [row]
    errors = gate.caller_errors(tmp_path, contract, _registry(), require_rows=False)
    assert any("trim_short_text_output" in e for e in errors)


def test_a_call_left_only_in_a_comment_fails(tmp_path: Path) -> None:
    contract = _contract()
    row = _rows(contract, "C# Core")[0]
    path = _copy(tmp_path, row["source"])
    text = path.read_text(encoding="utf-8")
    call = "ShortTextProcessor.AdjustScales("
    assert call in text
    path.write_text(text.replace(call, "// " + call + "\n NoScales("), encoding="utf-8")
    contract["strategy_callers"] = [row]
    errors = gate.caller_errors(tmp_path, contract, _registry(), require_rows=False)
    assert any("AdjustScales" in e for e in errors)


def test_a_definition_is_not_a_call(tmp_path: Path) -> None:
    """Rust engine.rs defines trim_silence and calls it; the def alone fails."""
    contract = _contract()
    row = next(
        r for r in _rows(contract, "Rust core") if r["source"].endswith("engine.rs")
    )
    path = _copy(tmp_path, row["source"])
    text = path.read_text(encoding="utf-8")
    assert "trim_silence(&audio_i16_raw)" in text
    path.write_text(
        text.replace("trim_silence(&audio_i16_raw)", "audio_i16_raw.to_vec()"),
        encoding="utf-8",
    )
    contract["strategy_callers"] = [row]
    errors = gate.caller_errors(tmp_path, contract, _registry(), require_rows=False)
    assert any("trim_silence" in e for e in errors)


def test_a_forbidden_call_fails(tmp_path: Path) -> None:
    """Issue #694: the Rust synthesis path must pad audio, not SSML text."""
    contract = _contract()
    row = next(
        r for r in _rows(contract, "Rust core") if r["source"].endswith("voice.rs")
    )
    assert "wrap_short_text_ssml" in row["forbidden_calls"]
    path = _copy(tmp_path, row["source"])
    # Before the #[cfg(test)] module, which the gate does not read.
    path.write_text(
        "fn f(t: &str) { let _ = wrap_short_text_ssml(t); }\n"
        + path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    contract["strategy_callers"] = [row]
    errors = gate.caller_errors(tmp_path, contract, _registry(), require_rows=False)
    assert any("wrap_short_text_ssml" in e for e in errors)


def test_a_registry_runtime_missing_from_the_contract_fails() -> None:
    runtimes = [*_registry(), Runtime("New runtime", "src/new/")]
    errors = gate.consumer_errors(ROOT, _contract(), runtimes)
    assert any("New runtime" in e for e in errors)


def test_a_missing_consumer_row_fails() -> None:
    contract = _contract()
    contract["consumers"] = [
        r for r in contract["consumers"] if r["runtime"] != "Go runtime"
    ]
    errors = gate.consumer_errors(ROOT, contract, _registry())
    assert any("Go runtime" in e for e in errors)


def test_zero_consumer_rows_fail() -> None:
    contract = _contract()
    contract["consumers"] = []
    errors = gate.consumer_errors(ROOT, contract, _registry())
    assert any("[[consumers]]" in e for e in errors)


def test_a_covered_test_that_does_not_call_the_entry_point_fails() -> None:
    """test_short_text_mitigation.py reads the fixture but calls is_short_text
    only; claiming it covers PiperVoice.synthesize fails."""
    contract = copy.deepcopy(_contract())
    for row in contract["consumers"]:
        if row["runtime"] == "Python runtime":
            row["status"] = "covered"
            row["entry_points"] = ["synthesize"]
            row.pop("issue", None)
    errors = gate.consumer_errors(ROOT, contract, _registry())
    assert any("synthesize()" in e for e in errors)
