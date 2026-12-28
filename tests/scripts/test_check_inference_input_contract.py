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


# ---------------------------------------------------------------------------
# The graph tensors of docs/spec/onnx-io-signature.toml and how runtimes feed
# them (Issue #1442): every input of a runtime model kind has a feed rule and
# appears in the shared tests/fixtures/onnx_io_kinds/cases.json, and that
# fixture was rebuilt after the spec changed a dtype, rank or fixed axis.
# ---------------------------------------------------------------------------

SIGNATURE = ROOT / "docs/spec/onnx-io-signature.toml"
KINDS_FIXTURE = ROOT / "tests/fixtures/onnx_io_kinds/cases.json"


def _signature() -> dict:
    with SIGNATURE.open("rb") as f:
        return tomllib.load(f)


def _cases() -> dict:
    return json.loads(KINDS_FIXTURE.read_text(encoding="utf-8"))


def _with_new_input(signature: dict, name: str, *, rule: bool = False) -> dict:
    """A copy whose zero-shot-multilingual-prosody kind declares ``name``."""
    signature = copy.deepcopy(signature)
    signature["tensors"][name] = {"dtype": "int64", "shape": ["batch"], "role": "new"}
    kind = next(
        v
        for v in signature["variants"]
        if v["name"] == "zero-shot-multilingual-prosody"
    )
    kind["inputs"].append(name)
    if rule:
        signature["runtime_feed"][name] = "declared -> 0"
    return signature


def _case(cases: dict, name: str) -> dict:
    return next(c for c in cases["cases"] if c["name"] == name)


def test_signature_feed_repository_passes():
    mod = _module()
    assert mod.check_signature_feed(_signature(), _spec()) == []
    assert mod.check_feed_fixture(_signature(), _cases()) == []


def test_new_input_without_rule_or_fixture_case_is_reported():
    mod = _module()
    signature = _with_new_input(_signature(), "pitch")
    rule_errors = mod.check_signature_feed(signature, _spec())
    fixture_errors = mod.check_feed_fixture(signature, _cases())
    assert any("pitch" in e and "no feed rule" in e for e in rule_errors)
    assert any("pitch" in e and "no case" in e for e in fixture_errors)


def test_new_input_with_a_rule_still_needs_a_fixture_case():
    mod = _module()
    signature = _with_new_input(_signature(), "pitch", rule=True)
    assert mod.check_signature_feed(signature, _spec()) == []
    errors = mod.check_feed_fixture(signature, _cases())
    assert any("pitch" in e and "no case" in e for e in errors)


def test_new_input_in_the_fixture_still_needs_a_rule():
    mod = _module()
    signature = _with_new_input(_signature(), "pitch")
    cases = _cases()
    case = _case(cases, "zero-shot-multilingual-prosody")
    case["inputs"]["pitch"] = {"dtype": "int64", "shape": ["batch_size"]}
    assert mod.check_feed_fixture(signature, cases) == []
    errors = mod.check_signature_feed(signature, _spec())
    assert len(errors) == 1 and "pitch" in errors[0] and "no feed rule" in errors[0]


def test_tensor_no_kind_uses_is_reported():
    mod = _module()
    signature = copy.deepcopy(_signature())
    signature["tensors"]["pitch"] = {"dtype": "int64", "shape": ["batch"]}
    errors = mod.check_signature_feed(signature, _spec())
    assert any("pitch" in e and "no model kind" in e for e in errors)


@pytest.mark.parametrize(
    ("tensor", "field", "value", "message"),
    [
        # int64 -> int32 in the spec, fixture not rebuilt
        ("input_lengths", "dtype", "int32", "dtype int64, spec int32"),
        ("prosody_features", "shape", ["batch", "phonemes"], "rank 3, spec rank 2"),
        ("speaker_embedding", "shape", ["batch", 256], "axis 1 is 192, spec 256"),
        ("scales", "shape", ["n"], "axis 0 is fixed at 3, spec dynamic"),
        ("output", "dtype", "float16", "dtype float32, spec float16"),
    ],
)
def test_spec_change_without_fixture_rebuild_is_reported(tensor, field, value, message):
    mod = _module()
    signature = copy.deepcopy(_signature())
    signature["tensors"][tensor][field] = value
    errors = mod.check_feed_fixture(signature, _cases())
    assert errors and any(message in e for e in errors), errors
    assert all("build_fixtures.py" in e for e in errors)


def test_override_change_without_fixture_rebuild_is_reported():
    mod = _module()
    signature = copy.deepcopy(_signature())
    kind = next(
        v
        for v in signature["variants"]
        if v["name"] == "v1.12-voice-cloning-multilingual-prosody"
    )
    kind["overrides"]["speaker_embedding"]["shape"] = ["batch", 192]
    errors = mod.check_feed_fixture(signature, _cases())
    assert any(
        "v1.12-voice-cloning-multilingual-prosody" in e and "axis 1 is 256" in e
        for e in errors
    )


def test_fixture_case_of_unknown_kind_is_reported():
    mod = _module()
    cases = _cases()
    _case(cases, "multilingual-prosody")["kind"] = "multilingual-prosody-v2"
    errors = mod.check_feed_fixture(_signature(), cases)
    assert any("multilingual-prosody-v2" in e for e in errors)


def test_fixture_case_with_another_input_set_is_reported():
    mod = _module()
    cases = _cases()
    del _case(cases, "multilingual-prosody")["inputs"]["lid"]
    errors = mod.check_feed_fixture(_signature(), cases)
    assert any("multilingual-prosody" in e and "missing input" in e for e in errors)


def test_output_dtype_rule_differs_from_the_tensor():
    mod = _module()
    signature = copy.deepcopy(_signature())
    signature["runtime_feed"]["durations_dtype"] = "int64"
    errors = mod.check_signature_feed(signature, _spec())
    assert any("durations" in e and "int64" in e for e in errors)


def test_output_without_dtype_rule_is_reported():
    mod = _module()
    signature = copy.deepcopy(_signature())
    signature["tensors"]["f0"] = {"dtype": "float32", "shape": ["batch", "time"]}
    kind = next(v for v in signature["variants"] if v["name"] == "zero-shot")
    kind["outputs"].append("f0")
    errors = mod.check_signature_feed(signature, _spec())
    assert any("f0" in e and "f0_dtype" in e for e in errors)


def test_kind_of_another_abi_is_not_a_runtime_kind():
    # The streaming encoder / decoder (export_onnx_streaming.py) is not fed by
    # the six runtimes; a kind that says so is outside these checks.
    mod = _module()
    signature = copy.deepcopy(_signature())
    signature["tensors"]["z"] = {"dtype": "float32", "shape": ["batch", 192, "t"]}
    signature["variants"].append(
        {
            "name": "streaming-decoder",
            "abi": "streaming-decoder",
            "inputs": ["z"],
            "outputs": ["output"],
        }
    )
    assert mod.check_signature_feed(signature, _spec()) == []
    assert mod.check_feed_fixture(signature, _cases()) == []


def test_streaming_kind_with_optional_tensors_is_not_a_runtime_kind():
    # The streaming kinds of onnx-io-signature.toml: abi =
    # "streaming-encoder" / "streaming-decoder", tensors only they use (z /
    # y_mask / g, g only in optional_inputs / optional_outputs) and the
    # "fixed:<label>" shape notation.
    mod = _module()
    signature = copy.deepcopy(_signature())
    # Start from the TTS kinds only, whether or not the spec has these yet.
    signature["variants"] = [
        v for v in signature["variants"] if v.get("abi", "tts") == "tts"
    ]
    for name in ("z", "y_mask", "g"):
        signature["tensors"].pop(name, None)
    signature["tensors"].update(
        {
            "z": {"dtype": "float32", "shape": ["batch", "fixed:inter_channels", "t"]},
            "y_mask": {"dtype": "float32", "shape": ["batch", 1, "t"]},
            "g": {"dtype": "float32", "shape": ["batch", "fixed:gin_channels", 1]},
        }
    )
    signature["variants"] += [
        {
            "name": "streaming-encoder",
            "abi": "streaming-encoder",
            "inputs": ["input", "input_lengths", "scales"],
            "optional_inputs": ["speaker_embedding", "lid", "prosody_features"],
            "outputs": ["z", "y_mask"],
            "optional_outputs": ["g"],
        },
        {
            "name": "streaming-decoder",
            "abi": "streaming-decoder",
            "inputs": ["z", "y_mask"],
            "optional_inputs": ["g"],
            "outputs": ["output"],
        },
    ]
    assert mod.check_signature_feed(signature, _spec()) == []
    assert mod.check_feed_fixture(signature, _cases()) == []
    del signature["variants"][-2:]
    errors = mod.check_signature_feed(signature, _spec())
    assert {e.split("]")[0] for e in errors} == {
        "onnx-io-signature.toml [tensors.g",
        "onnx-io-signature.toml [tensors.y_mask",
        "onnx-io-signature.toml [tensors.z",
    }


def test_main_fails_on_signature_drift(tmp_path, monkeypatch, capsys):
    mod = _module()
    text = SIGNATURE.read_text(encoding="utf-8")
    old = '[tensors.input_lengths]\ndtype = "int64"'
    assert old in text
    drifted = tmp_path / "onnx-io-signature.toml"
    drifted.write_text(
        text.replace(old, '[tensors.input_lengths]\ndtype = "int32"'),
        encoding="utf-8",
    )
    monkeypatch.setattr(mod, "SIGNATURE", drifted)
    assert mod.main([]) == 1
    assert "input_lengths" in capsys.readouterr().err
