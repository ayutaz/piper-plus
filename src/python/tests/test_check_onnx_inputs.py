"""Tests for scripts/check_onnx_inputs.py.

Pins the gate's behaviour after PR #320 / Issue #426 — namely:
- speaker_embedding / speaker_embedding_mask are now ordinary optional
    inputs (no longer rejected as "voice-cloning leak")
- truly unknown input names still fail
- --strict / --expected still enforces an exact match
- --allow-voice-cloning is a deprecated no-op
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "check_onnx_inputs.py"

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

# Module-level so every test here is selected by a CI `-m` expression
# (conftest.py rejects tests with no unit / integration / benchmark marker).
pytestmark = pytest.mark.unit


def _load_check_module():
    """Load scripts/check_onnx_inputs.py as a module."""
    spec = importlib.util.spec_from_file_location("check_onnx_inputs", _SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load {_SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_onnx_inputs"] = module
    spec.loader.exec_module(module)
    return module


check_mod = _load_check_module()


def _make_dummy_onnx(tmp_path: Path, input_names: list[str]) -> Path:
    """Build a tiny ONNX file whose graph declares the given inputs.

    The graph is structurally invalid for actual inference, but
    onnxruntime.InferenceSession only needs the input metadata to enumerate
    them — which is all check_onnx_inputs.py inspects.
    """
    inputs = [
        onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1])
        for name in input_names
    ]
    output = onnx.helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [1])
    # An Identity node on the first input keeps the graph load-able even
    # when the remaining inputs are unused.
    node = onnx.helper.make_node(
        "Identity", inputs=[input_names[0]], outputs=["output"]
    )
    graph = onnx.helper.make_graph([node], "dummy", inputs, [output])
    # opset 15 matches docs/spec/onnx-export-contract.toml
    model = onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_opsetid("", 15)]
    )
    model.ir_version = 8
    path = tmp_path / "dummy.onnx"
    onnx.save(model, str(path))
    return path


class TestKnownOptionalInputs:
    """The post-PR #320 input set is what mainline runtimes feed."""

    def test_speaker_embedding_in_known_set(self):
        """speaker_embedding / mask must be KNOWN_OPTIONAL (not VC-leak)."""
        assert "speaker_embedding" in check_mod.KNOWN_OPTIONAL_INPUTS
        assert "speaker_embedding_mask" in check_mod.KNOWN_OPTIONAL_INPUTS

    def test_base_inputs_in_known_set(self):
        assert {"input", "input_lengths", "scales"} <= check_mod.KNOWN_OPTIONAL_INPUTS

    def test_optional_inputs_in_known_set(self):
        assert {"sid", "lid", "prosody_features"} <= check_mod.KNOWN_OPTIONAL_INPUTS


class TestCheck:
    """End-to-end behaviour of the check() function."""

    def test_base_only_accepts(self, tmp_path: Path):
        path = _make_dummy_onnx(tmp_path, ["input", "input_lengths", "scales"])
        ok, msg = check_mod.check(path, allow_voice_cloning=False, strict_expected=None)
        assert ok, msg
        assert "OK" in msg

    def test_speaker_embedding_no_longer_leak(self, tmp_path: Path):
        """Post-PR #320: declaring speaker_embedding/mask is normal."""
        path = _make_dummy_onnx(
            tmp_path,
            [
                "input",
                "input_lengths",
                "scales",
                "sid",
                "lid",
                "prosody_features",
                "speaker_embedding",
                "speaker_embedding_mask",
            ],
        )
        ok, msg = check_mod.check(path, allow_voice_cloning=False, strict_expected=None)
        assert ok, f"PR #320 era model should be accepted, got: {msg}"

    def test_unknown_input_rejected(self, tmp_path: Path):
        path = _make_dummy_onnx(
            tmp_path, ["input", "input_lengths", "scales", "foobar"]
        )
        ok, msg = check_mod.check(path, allow_voice_cloning=False, strict_expected=None)
        assert not ok
        assert "foobar" in msg
        assert "Unknown" in msg or "unknown" in msg

    def test_strict_match_accepts(self, tmp_path: Path):
        expected_inputs = ["input", "input_lengths", "scales", "lid"]
        path = _make_dummy_onnx(tmp_path, expected_inputs)
        ok, msg = check_mod.check(
            path, allow_voice_cloning=False, strict_expected=set(expected_inputs)
        )
        assert ok, msg

    def test_strict_extra_rejected(self, tmp_path: Path):
        expected = {"input", "input_lengths", "scales"}
        path = _make_dummy_onnx(tmp_path, ["input", "input_lengths", "scales", "sid"])
        ok, msg = check_mod.check(
            path, allow_voice_cloning=False, strict_expected=expected
        )
        assert not ok
        assert "sid" in msg

    def test_strict_missing_rejected(self, tmp_path: Path):
        expected = {"input", "input_lengths", "scales", "sid"}
        path = _make_dummy_onnx(tmp_path, ["input", "input_lengths", "scales"])
        ok, msg = check_mod.check(
            path, allow_voice_cloning=False, strict_expected=expected
        )
        assert not ok
        assert "sid" in msg

    def test_allow_voice_cloning_is_noop(self, tmp_path: Path):
        """Deprecated flag must not change the verdict either way."""
        path = _make_dummy_onnx(
            tmp_path,
            [
                "input",
                "input_lengths",
                "scales",
                "speaker_embedding",
                "speaker_embedding_mask",
            ],
        )
        ok_with = check_mod.check(path, allow_voice_cloning=True, strict_expected=None)
        ok_without = check_mod.check(
            path, allow_voice_cloning=False, strict_expected=None
        )
        assert ok_with == ok_without
        assert ok_with[0] is True


class TestGetInputNames:
    def test_preserves_graph_order(self, tmp_path: Path):
        names = ["input", "input_lengths", "scales", "sid", "prosody_features"]
        path = _make_dummy_onnx(tmp_path, names)
        assert check_mod.get_input_names(path) == names


# ============================================================================
# Issue #1442 — dtype / rank / dynamic axes / opset (--signature, --variant)
# ============================================================================
#
# The graphs below are built from docs/spec/onnx-io-signature.toml read with
# tomllib here, not through the checker, so a checker that drifts from the
# spec cannot also bend the fixtures.

import tomllib  # noqa: E402

import numpy as np  # noqa: E402


_SPEC_PATH = _REPO_ROOT / "docs" / "spec" / "onnx-io-signature.toml"
_SPEC = tomllib.loads(_SPEC_PATH.read_text(encoding="utf-8"))
_VARIANTS = {v["name"]: v for v in _SPEC["variants"]}
_DTYPES = {
    "int64": onnx.TensorProto.INT64,
    "int32": onnx.TensorProto.INT32,
    "float32": onnx.TensorProto.FLOAT,
    "float16": onnx.TensorProto.FLOAT16,
}


def _spec_tensor(variant: dict, name: str) -> dict:
    tensor = dict(_SPEC["tensors"][name])
    tensor.update(variant.get("overrides", {}).get(name, {}))
    return tensor


def _value_info(name: str, dtype: str, shape: list):
    return onnx.helper.make_tensor_value_info(name, _DTYPES[dtype], shape)


def _make_signature_onnx(
    tmp_path: Path,
    variant_name: str,
    *,
    change: dict | None = None,
    extra_inputs: list[tuple[str, str, list]] = (),
    opset: int | None = None,
    reverse_outputs: bool = False,
    initializer_inputs: bool = False,
) -> Path:
    """Write a toy graph whose inputs / outputs follow one spec kind.

    ``change`` maps a tensor name to the dtype / shape to use instead.
    """
    variant = _VARIANTS[variant_name]
    change = change or {}

    def info(name: str):
        tensor = _spec_tensor(variant, name)
        tensor.update(change.get(name, {}))
        return _value_info(name, tensor["dtype"], tensor["shape"])

    inputs = [info(n) for n in variant["inputs"]]
    inputs += [_value_info(n, d, s) for n, d, s in extra_inputs]
    outputs = [info(n) for n in variant["outputs"]]
    if reverse_outputs:
        outputs.reverse()
    # Only the declared signature matters. A constant of the declared dtype
    # names each output so onnxruntime can still load the graph (the default
    # name-only mode creates a session).
    nodes = []
    for out in outputs:
        tensor_type = out.type.tensor_type
        dims = [
            d.dim_value if d.HasField("dim_value") else 1 for d in tensor_type.shape.dim
        ]
        value = onnx.helper.make_tensor(
            out.name + "_value",
            tensor_type.elem_type,
            dims,
            [0] * max(1, int(np.prod(dims))),
        )
        nodes.append(onnx.helper.make_node("Constant", [], [out.name], value=value))
    initializers = []
    if initializer_inputs:
        # Old exporters (IR < 4) also list every weight as a graph input.
        weight = onnx.helper.make_tensor(
            "emb_g.weight", onnx.TensorProto.FLOAT, [2], [0, 0]
        )
        initializers.append(weight)
        inputs.append(_value_info("emb_g.weight", "float32", [2]))
    graph = onnx.helper.make_graph(
        nodes, "toy", inputs, outputs, initializer=initializers
    )
    model = onnx.helper.make_model(
        graph,
        opset_imports=[onnx.helper.make_opsetid("", opset or _SPEC["graph"]["opset"])],
    )
    model.ir_version = 8
    path = tmp_path / f"{variant_name}.onnx"
    onnx.save(model, str(path))
    return path


class TestSignatureAcceptsSpecKinds:
    @pytest.mark.parametrize("variant_name", sorted(_VARIANTS))
    def test_auto_detect_accepts_and_names_the_kind(self, tmp_path, variant_name):
        path = _make_signature_onnx(tmp_path, variant_name)
        ok, msg = check_mod.check_signature(path)
        assert ok, msg
        assert variant_name in msg

    @pytest.mark.parametrize("variant_name", sorted(_VARIANTS))
    def test_explicit_variant_accepts(self, tmp_path, variant_name):
        path = _make_signature_onnx(tmp_path, variant_name)
        ok, msg = check_mod.check_signature(path, variant=variant_name)
        assert ok, msg

    def test_weights_listed_as_inputs_are_not_inputs(self, tmp_path):
        path = _make_signature_onnx(tmp_path, "single-speaker", initializer_inputs=True)
        ok, msg = check_mod.check_signature(path)
        assert ok, msg

    def test_known_inputs_match_the_spec(self):
        """KNOWN_OPTIONAL_INPUTS is every input tensor the spec defines."""
        spec_inputs = {n for v in _SPEC["variants"] for n in v["inputs"]}
        assert spec_inputs == check_mod.KNOWN_OPTIONAL_INPUTS


class TestSignatureRejects:
    """Each change a runtime cannot absorb must fail (Issue #1442)."""

    def _fails(self, path: Path, *needles: str, variant: str | None = None):
        ok, msg = check_mod.check_signature(path, variant=variant)
        assert not ok, f"expected a failure, got: {msg}"
        for needle in needles:
            assert needle in msg, f"{needle!r} not in: {msg}"
        return msg

    def test_new_required_input(self, tmp_path):
        path = _make_signature_onnx(
            tmp_path,
            "multilingual-prosody",
            extra_inputs=[("emotion_id", "int64", ["batch"])],
        )
        self._fails(path, "emotion_id")

    def test_new_required_input_with_explicit_kind(self, tmp_path):
        path = _make_signature_onnx(
            tmp_path,
            "zero-shot-prosody",
            extra_inputs=[("emotion_id", "int64", ["batch"])],
        )
        self._fails(path, "emotion_id", variant="zero-shot-prosody")

    def test_known_input_added_to_a_kind(self, tmp_path):
        """sid on a current single-speaker export is no kind at all."""
        path = _make_signature_onnx(
            tmp_path,
            "single-speaker-prosody",
            extra_inputs=[("sid", "int64", ["batch"])],
        )
        self._fails(path, "sid")

    @pytest.mark.parametrize(
        ("variant_name", "tensor"),
        [
            ("single-speaker", "input"),
            ("single-speaker", "input_lengths"),
            ("multilingual", "lid"),
            ("single-speaker-prosody", "prosody_features"),
            ("fixture-426-sid-mask", "sid"),
            ("fixture-426-sid-mask", "speaker_embedding_mask"),
        ],
    )
    def test_int64_to_int32(self, tmp_path, variant_name, tensor):
        path = _make_signature_onnx(
            tmp_path, variant_name, change={tensor: {"dtype": "int32"}}
        )
        self._fails(path, tensor, "int32")

    @pytest.mark.parametrize("tensor", ["scales", "speaker_embedding"])
    def test_float32_to_float16_input(self, tmp_path, tensor):
        path = _make_signature_onnx(
            tmp_path, "zero-shot", change={tensor: {"dtype": "float16"}}
        )
        self._fails(path, tensor, "float16")

    @pytest.mark.parametrize("tensor", ["output", "durations"])
    def test_float16_output(self, tmp_path, tensor):
        """An FP16 export without keep_io_types would change the outputs."""
        path = _make_signature_onnx(
            tmp_path, "single-speaker", change={tensor: {"dtype": "float16"}}
        )
        self._fails(path, tensor, "float16")

    def test_int64_durations(self, tmp_path):
        path = _make_signature_onnx(
            tmp_path, "single-speaker", change={"durations": {"dtype": "int64"}}
        )
        self._fails(path, "durations", "int64")

    def test_prosody_rank_change(self, tmp_path):
        path = _make_signature_onnx(
            tmp_path,
            "single-speaker-prosody",
            change={"prosody_features": {"shape": ["batch", "phonemes"]}},
        )
        self._fails(path, "prosody_features", "rank")

    def test_output_rank_change(self, tmp_path):
        path = _make_signature_onnx(
            tmp_path, "single-speaker", change={"output": {"shape": ["batch", "time"]}}
        )
        self._fails(path, "output", "rank")

    def test_legacy_rank4_output_is_not_a_current_kind(self, tmp_path):
        """The rank-4 audio of HiFi-GAN exports passes only as the legacy kind."""
        path = _make_signature_onnx(tmp_path, "legacy-hifigan-multilingual-prosody")
        self._fails(path, "output", variant="multilingual-prosody")

    def test_dynamic_axis_made_fixed(self, tmp_path):
        path = _make_signature_onnx(
            tmp_path, "single-speaker", change={"input": {"shape": ["batch", 50]}}
        )
        self._fails(path, "input", "dynamic")

    def test_dynamic_output_axis_made_fixed(self, tmp_path):
        path = _make_signature_onnx(
            tmp_path,
            "single-speaker",
            change={"output": {"shape": ["batch", 1, 12800]}},
        )
        self._fails(path, "output", "dynamic")

    def test_fixed_axis_made_dynamic(self, tmp_path):
        path = _make_signature_onnx(
            tmp_path, "single-speaker", change={"scales": {"shape": ["n"]}}
        )
        self._fails(path, "scales", "fixed")

    def test_speaker_embedding_width_change(self, tmp_path):
        path = _make_signature_onnx(
            tmp_path,
            "zero-shot-prosody",
            change={"speaker_embedding": {"shape": ["batch", 256]}},
        )
        self._fails(path, "speaker_embedding", "256")

    @pytest.mark.parametrize("opset", [14, 17])
    def test_opset_change(self, tmp_path, opset):
        path = _make_signature_onnx(tmp_path, "single-speaker", opset=opset)
        self._fails(path, "opset", str(opset))

    def test_output_order_swapped(self, tmp_path):
        """C++ reads durations at output index 1; the order is ABI."""
        path = _make_signature_onnx(tmp_path, "single-speaker", reverse_outputs=True)
        self._fails(path, "output order")

    def test_input_without_shape(self, tmp_path):
        path = _make_signature_onnx(
            tmp_path, "single-speaker", change={"input": {"shape": None}}
        )
        self._fails(path, "input", "no shape")

    def test_explicit_kind_mismatch(self, tmp_path):
        path = _make_signature_onnx(tmp_path, "zero-shot-prosody")
        self._fails(path, "lid", variant="multilingual-prosody")

    def test_unknown_kind_name(self, tmp_path):
        path = _make_signature_onnx(tmp_path, "single-speaker")
        with pytest.raises(ValueError, match="no-such-kind"):
            check_mod.check_signature(path, variant="no-such-kind")


class TestSignatureCli:
    def _main(self, monkeypatch, *argv: str) -> int:
        monkeypatch.setattr(sys, "argv", ["check_onnx_inputs.py", *argv])
        return check_mod.main()

    def test_signature_flag_passes_a_spec_kind(self, tmp_path, monkeypatch, capsys):
        path = _make_signature_onnx(tmp_path, "zero-shot-multilingual-prosody")
        assert self._main(monkeypatch, "--signature", str(path)) == 0
        assert "zero-shot-multilingual-prosody" in capsys.readouterr().out

    def test_signature_flag_fails_a_changed_dtype(self, tmp_path, monkeypatch):
        path = _make_signature_onnx(
            tmp_path, "single-speaker", change={"input": {"dtype": "int32"}}
        )
        assert self._main(monkeypatch, "--signature", str(path)) == 1

    def test_default_mode_still_checks_names_only(self, tmp_path, monkeypatch):
        """Without --signature the existing name gate is unchanged."""
        path = _make_signature_onnx(
            tmp_path, "single-speaker", change={"input": {"dtype": "int32"}}
        )
        assert self._main(monkeypatch, str(path)) == 0

    def test_variant_flag(self, tmp_path, monkeypatch):
        path = _make_signature_onnx(tmp_path, "zero-shot-prosody")
        assert self._main(monkeypatch, "--variant", "zero-shot-prosody", str(path)) == 0
        assert self._main(monkeypatch, "--variant", "multilingual", str(path)) == 1

    def test_strict_and_variant_together(self, tmp_path, monkeypatch):
        path = _make_signature_onnx(tmp_path, "fixture-426-sid-mask")
        expected = ",".join(_VARIANTS["fixture-426-sid-mask"]["inputs"])
        assert (
            self._main(
                monkeypatch,
                "--strict",
                "--expected",
                expected,
                "--variant",
                "fixture-426-sid-mask",
                str(path),
            )
            == 0
        )
