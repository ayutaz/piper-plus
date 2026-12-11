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
