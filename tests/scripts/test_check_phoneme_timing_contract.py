"""Regression tests for segmented timing-policy evidence."""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/check_phoneme_timing_contract.py"


def _load():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("check_phoneme_timing_contract", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _contract(gate):
    with gate.CONTRACT.open("rb") as handle:
        return gate.tomllib.load(handle)


def test_segmented_runtime_evidence_matches_current_sources():
    gate = _load()
    contract = _contract(gate)
    assert gate._segmented_runtime_failures(contract) == []


def test_single_inference_cannot_reclassify_segmented_rust():
    gate = _load()
    contract = copy.deepcopy(_contract(gate))
    contract["concatenation"]["exemptions"]["single_inference"] = ["rust"]

    failures = gate._segmented_runtime_failures(contract)
    assert any("both segmented and single_inference" in failure for failure in failures)


def test_segmented_source_marker_is_required():
    gate = _load()
    contract = copy.deepcopy(_contract(gate))
    contract["concatenation"]["segmented_runtime_evidence"]["go"]["markers"].append(
        "missing-marker"
    )

    failures = gate._segmented_runtime_failures(contract)
    assert any("go marker missing" in failure for failure in failures)


def test_required_segmented_evidence_cannot_be_removed():
    gate = _load()
    contract = copy.deepcopy(_contract(gate))
    del contract["concatenation"]["segmented_runtime_evidence"]["rust"]
    contract["concatenation"]["exemptions"]["intentionally_timing_less"] = [
        item
        for item in contract["concatenation"]["exemptions"]["intentionally_timing_less"]
        if not item.startswith("go ")
    ]

    failures = gate._segmented_runtime_failures(contract)
    assert any("rust segmented evidence is missing" in failure for failure in failures)
    assert any("go timing-less policy entry is missing" in failure for failure in failures)


# --- ms conversion (`* 1000`) must be real code (Issue #1055) ----------------
#
# The gate used to accept any `1000` anywhere in the file, so dropping the
# multiplier from the formula still passed on the SRT formatter's `% 1000`,
# a test constant, or the comment that quotes the formula.

import pytest  # noqa: E402


# runtime -> (formula as written today, the same line without `* 1000`)
FORMULA_EDITS = {
    "python": (
        "frame_time_ms = (hop_length / sample_rate) * 1000.0",
        "frame_time_ms = (hop_length / sample_rate)",
    ),
    "rust": (
        "let frame_time_ms = frame_time_s * 1000.0;",
        "let frame_time_ms = frame_time_s;",
    ),
    "go": (
        "msPerFrame := float64(hopLength) / float64(sampleRate) * 1000.0",
        "msPerFrame := float64(hopLength) / float64(sampleRate)",
    ),
    "cpp": (
        "(static_cast<double>(hopSize) / static_cast<double>(sampleRate)) *\n                  1000.0",
        "(static_cast<double>(hopSize) / static_cast<double>(sampleRate))",
    ),
    "csharp": (
        "double frameLengthMs = (double)hopSize / sampleRate * 1000.0;",
        "double frameLengthMs = (double)hopSize / sampleRate;",
    ),
    "wasm_js": (
        "const frameTimeMs = (hopLength / sampleRate) * 1000;",
        "const frameTimeMs = hopLength / sampleRate;",
    ),
}


def _copy_impl(gate, tmp_path, monkeypatch, runtime):
    """Copy one runtime's implementation into tmp_path and point the gate there."""
    rel = _contract(gate)["implementations"][runtime]["file"]
    src = gate._resolve_file(rel)
    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    dst = gate._resolve_file(rel)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    return dst


def test_formula_edits_cover_every_runtime():
    gate = _load()
    assert set(FORMULA_EDITS) == set(_contract(gate)["implementations"])


@pytest.mark.parametrize("runtime", sorted(FORMULA_EDITS))
def test_current_implementation_passes(runtime, tmp_path, monkeypatch):
    gate = _load()
    path = _copy_impl(gate, tmp_path, monkeypatch, runtime)
    assert gate._runtime_ok(runtime, path) == []


@pytest.mark.parametrize("runtime", sorted(FORMULA_EDITS))
def test_dropping_ms_multiplier_fails(runtime, tmp_path, monkeypatch):
    gate = _load()
    path = _copy_impl(gate, tmp_path, monkeypatch, runtime)
    before, after = FORMULA_EDITS[runtime]
    text = path.read_text(encoding="utf-8")
    assert text.count(before) == 1, (
        f"{runtime}: formula line moved; update FORMULA_EDITS"
    )
    path.write_text(text.replace(before, after), encoding="utf-8")

    failures = gate._runtime_ok(runtime, path)
    assert any("1000" in failure for failure in failures), failures


def test_formula_only_in_comment_and_string_fails(tmp_path, monkeypatch):
    gate = _load()
    path = _copy_impl(gate, tmp_path, monkeypatch, "go")
    before, after = FORMULA_EDITS["go"]
    text = path.read_text(encoding="utf-8").replace(
        before,
        after
        + "\n\t// msPerFrame := float64(hopLength) / float64(sampleRate) * 1000.0"
        + '\n\t_ = "float64(hopLength) / float64(sampleRate) * 1000.0"',
    )
    path.write_text(text, encoding="utf-8")

    assert any("1000" in failure for failure in gate._runtime_ok("go", path))


def test_formula_only_in_rust_test_module_fails(tmp_path, monkeypatch):
    gate = _load()
    path = _copy_impl(gate, tmp_path, monkeypatch, "rust")
    before, after = FORMULA_EDITS["rust"]
    text = path.read_text(encoding="utf-8").replace(before, after)
    text += (
        "\n#[cfg(test)]\nmod extra_tests {\n"
        "    fn f(hop_length: u32, sample_rate: u32) -> f64 {\n"
        "        hop_length as f64 / sample_rate as f64 * 1000.0\n    }\n}\n"
    )
    path.write_text(text, encoding="utf-8")

    assert any("1000" in failure for failure in gate._runtime_ok("rust", path))


def test_modulo_or_division_by_1000_is_not_the_conversion(tmp_path, monkeypatch):
    gate = _load()
    path = _copy_impl(gate, tmp_path, monkeypatch, "python")
    before, _after = FORMULA_EDITS["python"]
    text = path.read_text(encoding="utf-8").replace(
        before, "frame_time_ms = (hop_length / sample_rate) % 1000 / 1000"
    )
    path.write_text(text, encoding="utf-8")

    assert any("1000" in failure for failure in gate._runtime_ok("python", path))


# --- runtimes come from the registry and the contract, not from the gate -----
#
# The gate used to name the segmented runtimes itself
# (REQUIRED_SEGMENTED_RUNTIMES); [implementations.<rt>] had no tie to
# scripts/runtime_registry.py, and no runtime had a consumer row.

sys.path.insert(0, str(ROOT / "scripts"))
from contract_consumers import (  # noqa: E402
    Runtime,
    check_known_differences,
    read_registry,
)


CONTRACT_REL = "docs/spec/phoneme-timing-contract.toml"


def _registry():
    runtimes, errors = read_registry(ROOT)
    assert errors == []
    return runtimes


def test_the_gate_keeps_no_runtime_list_of_its_own():
    gate = _load()
    assert not hasattr(gate, "REQUIRED_SEGMENTED_RUNTIMES")


def test_segmented_runtimes_come_from_the_implementations_table():
    """A runtime flagged phoneme_silence_timing = "reject" needs evidence."""
    gate = _load()
    contract = copy.deepcopy(_contract(gate))
    contract["implementations"]["cpp"]["phoneme_silence_timing"] = "reject"

    failures = gate._segmented_runtime_failures(contract)
    assert any("cpp segmented evidence is missing" in failure for failure in failures)


def test_evidence_for_an_unflagged_runtime_fails():
    gate = _load()
    contract = copy.deepcopy(_contract(gate))
    del contract["implementations"]["go"]["phoneme_silence_timing"]

    failures = gate._segmented_runtime_failures(contract)
    assert any("go" in failure and "phoneme_silence_timing" in failure for failure in failures)


def test_zero_segmented_runtimes_fail():
    gate = _load()
    contract = copy.deepcopy(_contract(gate))
    for table in contract["implementations"].values():
        table.pop("phoneme_silence_timing", None)
    contract["concatenation"]["segmented_runtime_evidence"] = {}

    assert gate._segmented_runtime_failures(contract) != []


def test_the_real_contract_accounts_for_every_registry_runtime():
    gate = _load()
    assert gate.runtime_errors(ROOT, _contract(gate), _registry()) == []


def test_a_registry_runtime_missing_from_the_contract_fails():
    gate = _load()
    runtimes = [*_registry(), Runtime("New runtime", "src/new/")]
    errors = gate.runtime_errors(ROOT, _contract(gate), runtimes)
    assert any("New runtime" in error for error in errors)


def test_a_missing_consumer_row_fails():
    gate = _load()
    contract = copy.deepcopy(_contract(gate))
    contract["consumers"] = [
        row for row in contract["consumers"] if row["runtime"] != "Go runtime"
    ]
    errors = gate.runtime_errors(ROOT, contract, _registry())
    assert any("Go runtime" in error for error in errors)


def test_zero_consumer_rows_fail():
    gate = _load()
    contract = copy.deepcopy(_contract(gate))
    contract["consumers"] = []
    errors = gate.runtime_errors(ROOT, contract, _registry())
    assert any("[[consumers]]" in error for error in errors)


def test_a_covered_test_that_does_not_call_the_entry_point_fails():
    gate = _load()
    contract = copy.deepcopy(_contract(gate))
    for row in contract["consumers"]:
        if row["runtime"] == "Python runtime":
            row["entry_points"] = [*row["entry_points"], "synthesize_with_timing"]
    errors = gate.runtime_errors(ROOT, contract, _registry())
    assert any("synthesize_with_timing" in error for error in errors)


def test_an_implementation_without_runtime_labels_fails():
    gate = _load()
    contract = copy.deepcopy(_contract(gate))
    del contract["runtime_labels"]["go"]
    errors = gate.runtime_errors(ROOT, contract, _registry())
    assert any("'go'" in error for error in errors)


def test_a_covered_runtime_dropped_from_implementations_fails():
    """Dropping Go from [implementations] and [runtime_labels] still fails:
    its consumer test proves it implements the timing output."""
    gate = _load()
    contract = copy.deepcopy(_contract(gate))
    del contract["implementations"]["go"]
    del contract["runtime_labels"]["go"]
    contract["meta"]["applies_to"].remove("go")
    errors = gate.runtime_errors(ROOT, contract, _registry())
    assert any("Go runtime" in error and "covered" in error for error in errors)


def test_every_exemption_has_a_reason():
    """[concatenation.exemptions] used to carry no reason at all (#1093)."""
    gate = _load()
    errors = check_known_differences(CONTRACT_REL, _contract(gate))
    assert [e for e in errors if "exemptions" in e] == []


def test_an_exemption_without_a_reason_fails():
    gate = _load()
    contract = copy.deepcopy(_contract(gate))
    del contract["concatenation"]["exemptions"]["reasons"]["single_unit_direct"]
    errors = check_known_differences(CONTRACT_REL, contract)
    assert any("single_unit_direct" in e for e in errors)
