"""Regression coverage for Python inference default synchronization."""

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/check_inference_input_contract.py"


def _module():
    spec = importlib.util.spec_from_file_location(
        "check_inference_input_contract", SCRIPT
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_config_and_inference_config_defaults_match_contract():
    mod = _module()
    for key, expected in {
        "noise_scale": "0.4",
        "length_scale": "1.0",
        "noise_w": "0.5",
    }.items():
        assert mod.grep_mapping_default(mod.PYTHON_CONFIG, key) == expected
        assert mod.grep_dataclass_default(mod.INFERENCE_CONFIG, key) == expected


def test_dataclass_default_drift_is_visible(tmp_path):
    mod = _module()
    path = tmp_path / "inference_config.py"
    path.write_text(
        "class InferenceConfig:\n    noise_scale: float = 0.9\n",
        encoding="utf-8",
    )
    assert mod.grep_dataclass_default(path, "noise_scale") == "0.9"
