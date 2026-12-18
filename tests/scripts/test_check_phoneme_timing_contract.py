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
        "float frameLengthMs = (float)hopSize / sampleRate * 1000f;",
        "float frameLengthMs = (float)hopSize / sampleRate;",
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
