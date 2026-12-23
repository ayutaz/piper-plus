"""Regression coverage for scripts/check_inference_input_contract.py.

The gate fixes how every runtime interprets config.json (Issues #1071 /
#1082): the shared fixture follows the toml's rule, each runtime has a
consumer test, the fallback sites hold 0.4 / 1.0 / 0.5 and no entry point
gives a scale a default of its own.
"""

import copy
import importlib.util
import json
import tomllib
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/check_inference_input_contract.py"
CONTRACT = ROOT / "docs/spec/inference-input-contract.toml"
FIXTURE = "tests/fixtures/config/config_interpretation_cases.json"


def _module():
    spec = importlib.util.spec_from_file_location(
        "check_inference_input_contract", SCRIPT
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _spec() -> dict:
    with CONTRACT.open("rb") as f:
        return tomllib.load(f)


def _copy_fixture(tmp_path: Path, mutate) -> None:
    data = json.loads((ROOT / FIXTURE).read_text(encoding="utf-8"))
    mutate(data)
    target = tmp_path / FIXTURE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data), encoding="utf-8")


def _phoneme_type_case(data: dict, name: str) -> dict:
    """The phoneme_type case called ``name`` (cases are found by name, not index)."""
    return next(c for c in data["phoneme_type"]["cases"] if c["name"] == name)


def test_repository_passes():
    assert _module().main([]) == 0


def test_fixture_cases_follow_the_rule():
    assert _module().check_fixture(_spec()) == []


@pytest.mark.parametrize(
    "mutate",
    [
        # zs-v1 config but the expected value ignores it (the #1071 bug).
        lambda d: d["scales"]["cases"][0]["expected"].update(noise_scale=0.4),
        # An explicit value equal to the fallback loses to the config.
        lambda d: d["scales"]["cases"][9]["expected"].update(noise_scale=0.667),
        lambda d: d["scales"]["fallback"].update(noise_w=0.8),
        # espeak accepted, or an absent phoneme_type rejected (#1082).
        lambda d: _phoneme_type_case(d, "espeak").update(
            expected_kind="multilingual", expected_error=None
        ),
        # An openjtalk config with two languages read as multilingual.
        lambda d: _phoneme_type_case(d, "openjtalk_multi_language").update(
            expected_kind="multilingual"
        ),
        lambda d: d["phoneme_type"]["cases"][0].update(
            expected_error="unsupported-phoneme-type"
        ),
        # A dynamic width with no config falls back to 192 (#1082).
        lambda d: d["speaker_embedding_dim"]["cases"][8].update(
            expected=192, expected_error=None
        ),
    ],
)
def test_fixture_drift_is_reported(tmp_path, monkeypatch, mutate):
    mod = _module()
    _copy_fixture(tmp_path, mutate)
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    assert mod.check_fixture(_spec())


def test_consumer_without_fixture_path_is_reported(tmp_path, monkeypatch):
    mod = _module()
    (tmp_path / "a_test.py").write_text("# does not load it\n", encoding="utf-8")
    section = {
        "fixture": FIXTURE,
        "consumers": [{"runtime": "python-runtime", "path": "a_test.py"}],
    }
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    errors = mod.check_consumers("[x]", section, ["python-runtime", "go"])
    assert any("does not load" in e for e in errors)
    assert any("'go'" in e for e in errors)


def test_entry_point_default_is_reported(tmp_path, monkeypatch):
    mod = _module()
    (tmp_path / "cli.py").write_text(
        'parser.add_argument("--noise-scale", type=float, default=0.4)\n',
        encoding="utf-8",
    )
    spec = copy.deepcopy(_spec())
    spec["scales"]["resolution"]["no_default_sites"] = [
        {
            "runtime": "python-runtime",
            "path": "cli.py",
            "entry": "--noise-scale",
            "forbid": [r'"--noise-scale"[^)]*default\s*=\s*[0-9.]+'],
        }
    ]
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    errors = mod.check_no_default_sites(spec)
    assert len(errors) == 1 and "cli.py:1" in errors[0]


def test_fallback_drift_is_reported(tmp_path, monkeypatch):
    mod = _module()
    (tmp_path / "c.py").write_text(
        "NOISE = 0.667\nLENGTH = 1.0\nNOISE_W = 0.5\n", encoding="utf-8"
    )
    spec = copy.deepcopy(_spec())
    spec["scales"]["resolution"]["fallback_sites"] = [
        {
            "runtime": "python-runtime",
            "path": "c.py",
            "noise_scale": r"^NOISE = ([0-9.]+)",
            "length_scale": r"^LENGTH = ([0-9.]+)",
            "noise_w": r"^NOISE_W = ([0-9.]+)",
        }
    ]
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    errors = mod.check_fallback_sites(spec)
    assert len(errors) == 1 and "noise_scale fallback 0.667" in errors[0]
