"""Focused tests for the checkpoint EMA compatibility gate."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


torch = pytest.importorskip("torch", reason="torch required for checkpoint contracts")

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "scripts/check_checkpoint_compat.py"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src/python"))


def _module():
    spec = importlib.util.spec_from_file_location("check_checkpoint_compat", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.unit
def test_renamed_shadow_keys_fail_closed_with_zero_matches():
    gate = _module()
    decoder = {"layer.weight": torch.zeros(2, 2)}

    errors = gate._check_ema_shadow_shapes(
        {"renamed.weight": torch.zeros(2, 2)},
        decoder,
        decoder,
        "fixture",
    )

    assert any("unknown" in error for error in errors)
    assert any("zero matching" in error for error in errors)


@pytest.mark.unit
def test_weight_norm_remap_and_prefilm_shape_migration_pass():
    gate = _module()
    decoder = {
        "layer.parametrizations.weight.original0": torch.zeros(2, 1),
        "layer.parametrizations.weight.original1": torch.zeros(2, 1),
        "cond.weight": torch.zeros(4, 2, 1),
        "cond.bias": torch.zeros(4),
        "cond_layers.0.weight": torch.zeros(1, 1),
    }
    shadow = {
        "layer.weight_g": torch.zeros(2, 1),
        "layer.weight_v": torch.zeros(2, 1),
        "cond.weight": torch.zeros(2, 2, 1),
        "cond.bias": torch.zeros(2),
    }

    errors = gate._check_ema_shadow_shapes(shadow, decoder, decoder, "fixture")

    assert errors == []


@pytest.mark.unit
def test_remapped_shape_mismatch_is_reported():
    gate = _module()
    decoder = {"layer.parametrizations.weight.original0": torch.zeros(2, 1)}

    errors = gate._check_ema_shadow_shapes(
        {"layer.weight_g": torch.zeros(3, 1)},
        decoder,
        decoder,
        "fixture",
    )

    assert "has shape (3, 1)" in errors[0]
    assert any("zero matching" in error for error in errors)
