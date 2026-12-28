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
    "int8": onnx.TensorProto.INT8,
    "uint8": onnx.TensorProto.UINT8,
    "float32": onnx.TensorProto.FLOAT,
    "float16": onnx.TensorProto.FLOAT16,
    "bfloat16": onnx.TensorProto.BFLOAT16,
}
# Size given to a "fixed:<label>" axis (fixed, size depends on the model).
_FIXED_SIZE = 8


def _spec_tensor(variant: dict, name: str) -> dict:
    tensor = dict(_SPEC["tensors"][name])
    tensor.update(variant.get("overrides", {}).get(name, {}))
    return tensor


def _concrete_shape(shape):
    if shape is None:
        return None
    return [
        _FIXED_SIZE if isinstance(a, str) and a.startswith("fixed:") else a
        for a in shape
    ]


def _value_info(name: str, dtype: str, shape: list):
    return onnx.helper.make_tensor_value_info(
        name, _DTYPES[dtype], _concrete_shape(shape)
    )


def _zeros(name: str, elem_type: int, dims: list[int]):
    return onnx.helper.make_tensor(
        name, elem_type, dims, [0] * max(1, int(np.prod(dims)))
    )


def _make_signature_onnx(
    tmp_path: Path,
    variant_name: str,
    *,
    change: dict | None = None,
    extra_inputs: list[tuple[str, str, list]] = (),
    opset: int | None = None,
    reverse_outputs: bool = False,
    initializer_inputs: bool = False,
    optional: tuple[str, ...] = (),
    extra_ops: list[tuple[str, str]] = (),
    subgraph_ops: list[tuple[str, str]] = (),
    extra_opset_imports: list[tuple[str, int]] = (),
    ir_version: int = 8,
    default_inputs: tuple[str, ...] = (),
    weight_dtype: str | None = None,
    name: str | None = None,
) -> Path:
    """Write a toy graph whose inputs / outputs follow one spec kind.

    ``change`` maps a tensor name to the dtype / shape to use instead.
    ``optional`` names optional inputs / outputs of the kind to declare too.
    ``extra_ops`` / ``subgraph_ops`` add ``(domain, op_type)`` nodes to the
    main graph / to the then-branch of an If node. ``default_inputs`` gives
    those graph inputs an initializer of the same name (a default value).
    ``weight_dtype`` adds one weight initializer of that dtype.
    """
    variant = _VARIANTS[variant_name]
    change = change or {}

    def info(tensor_name: str):
        tensor = _spec_tensor(variant, tensor_name)
        tensor.update(change.get(tensor_name, {}))
        return _value_info(tensor_name, tensor["dtype"], tensor["shape"])

    input_names = list(variant["inputs"]) + [
        n for n in variant.get("optional_inputs", []) if n in optional
    ]
    output_names = list(variant["outputs"]) + [
        n for n in variant.get("optional_outputs", []) if n in optional
    ]
    inputs = [info(n) for n in input_names]
    inputs += [_value_info(n, d, s) for n, d, s in extra_inputs]
    outputs = [info(n) for n in output_names]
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
        value = _zeros(out.name + "_value", tensor_type.elem_type, dims)
        nodes.append(onnx.helper.make_node("Constant", [], [out.name], value=value))
    for index, (domain, op_type) in enumerate(extra_ops):
        nodes.append(
            onnx.helper.make_node(op_type, [], [f"extra_{index}"], domain=domain)
        )
    if subgraph_ops:
        branch_nodes = [
            onnx.helper.make_node(op_type, [], [f"branch_{index}"], domain=domain)
            for index, (domain, op_type) in enumerate(subgraph_ops)
        ]
        branch_out = onnx.helper.make_tensor_value_info(
            "branch_0", onnx.TensorProto.FLOAT, [1]
        )
        branch = onnx.helper.make_graph(branch_nodes, "branch", [], [branch_out])
        nodes.append(onnx.helper.make_node("Constant", [], ["cond"], value_int=1))
        nodes.append(
            onnx.helper.make_node(
                "If",
                ["cond"],
                ["if_out"],
                then_branch=branch,
                else_branch=branch,
            )
        )
    initializers = []
    if initializer_inputs:
        # Old exporters (IR < 4) also list every weight as a graph input.
        weight = onnx.helper.make_tensor(
            "emb_g.weight", onnx.TensorProto.FLOAT, [2], [0, 0]
        )
        initializers.append(weight)
        inputs.append(_value_info("emb_g.weight", "float32", [2]))
    for default in default_inputs:
        value_info = next(i for i in inputs if i.name == default)
        tensor_type = value_info.type.tensor_type
        dims = [
            d.dim_value if d.HasField("dim_value") else 1 for d in tensor_type.shape.dim
        ]
        initializers.append(_zeros(default, tensor_type.elem_type, dims))
    if weight_dtype is not None:
        initializers.append(_zeros("weight", _DTYPES[weight_dtype], [2]))
    graph = onnx.helper.make_graph(
        nodes, "toy", inputs, outputs, initializer=initializers
    )
    opset_imports = [onnx.helper.make_opsetid("", opset or _SPEC["graph"]["opset"])]
    opset_imports += [onnx.helper.make_opsetid(d, v) for d, v in extra_opset_imports]
    model = onnx.helper.make_model(graph, opset_imports=opset_imports)
    model.ir_version = ir_version
    path = tmp_path / f"{name or variant_name}.onnx"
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
        """IR < 4 required every initializer to be a graph input too."""
        path = _make_signature_onnx(
            tmp_path, "single-speaker", initializer_inputs=True, ir_version=3
        )
        ok, msg = check_mod.check_signature(path)
        assert ok, msg

    def test_known_inputs_match_the_spec(self):
        """KNOWN_OPTIONAL_INPUTS is every input tensor of the TTS kinds (the
        streaming encoder / decoder are not loaded by the runtimes)."""
        spec_inputs = {
            n
            for v in _SPEC["variants"]
            if v.get("abi", "tts") == "tts"
            for n in v["inputs"]
        }
        assert spec_inputs == check_mod.KNOWN_OPTIONAL_INPUTS

    @pytest.mark.parametrize("ir_version", [4, 7, 8])
    def test_ir_version_up_to_the_maximum(self, tmp_path, ir_version):
        assert ir_version <= _SPEC["graph"]["ir_version_max"]
        path = _make_signature_onnx(tmp_path, "single-speaker", ir_version=ir_version)
        ok, msg = check_mod.check_signature(path)
        assert ok, msg

    def test_legacy_operator_is_accepted(self, tmp_path):
        """NonZero / GatherND are in older exports (test/models, upstream)."""
        legacy = _SPEC["graph"]["legacy_ops"]
        path = _make_signature_onnx(
            tmp_path, "single-speaker", extra_ops=[("", op) for op in legacy]
        )
        ok, msg = check_mod.check_signature(path)
        assert ok, msg

    def test_ai_onnx_domain_name_is_the_default_domain(self, tmp_path):
        path = _make_signature_onnx(
            tmp_path, "single-speaker", extra_ops=[("ai.onnx", "Relu")]
        )
        ok, msg = check_mod.check_signature(path)
        assert ok, msg

    def test_fp16_weights_with_fp32_io(self, tmp_path):
        """The export default: half-precision weights, float32 I/O."""
        path = _make_signature_onnx(tmp_path, "zero-shot", weight_dtype="float16")
        ok, msg = check_mod.check_signature(path)
        assert ok, msg

    def test_declared_default_input_is_accepted(self, tmp_path):
        """A kind may list a default-valued input; none does today."""
        spec = _spec_with(
            "multilingual", default_inputs=["lid"], name="multilingual-lid-default"
        )
        path = _make_signature_onnx(tmp_path, "multilingual", default_inputs=("lid",))
        ok, msg = check_mod.check_signature(
            path, variant="multilingual-lid-default", spec=spec
        )
        assert ok, msg


class TestStreamingKinds:
    """export_onnx_streaming.py writes encoder.onnx and decoder.onnx; only
    piper_train.infer_onnx_streaming loads them (Issue #1442)."""

    ENCODER_CONDITIONING = ("speaker_embedding", "lid", "prosody_features")

    @pytest.mark.parametrize(
        "optional",
        [
            (),
            ("prosody_features",),
            ("lid", "g"),
            ("speaker_embedding", "g"),
            ("speaker_embedding", "lid", "prosody_features", "g"),
        ],
        ids=lambda o: "+".join(o) or "plain",
    )
    def test_encoder_with_its_conditioning(self, tmp_path, optional):
        path = _make_signature_onnx(tmp_path, "streaming-encoder", optional=optional)
        ok, msg = check_mod.check_signature(path)
        assert ok, msg
        assert "'streaming-encoder'" in msg
        ok, msg = check_mod.check_signature(path, variant="streaming-encoder")
        assert ok, msg

    @pytest.mark.parametrize("optional", [(), ("g",)])
    def test_decoder_with_and_without_g(self, tmp_path, optional):
        path = _make_signature_onnx(tmp_path, "streaming-decoder", optional=optional)
        ok, msg = check_mod.check_signature(path)
        assert ok, msg
        assert "'streaming-decoder'" in msg

    def test_streaming_kinds_are_not_tts_kinds(self):
        for name in ("streaming-encoder", "streaming-decoder"):
            assert _VARIANTS[name]["abi"] == name


def _spec_with(base: str, **fields) -> dict:
    """The spec with one more kind: a copy of ``base`` with ``fields``."""
    import copy

    spec = copy.deepcopy(_SPEC)
    spec["variants"].append({**copy.deepcopy(_VARIANTS[base]), **fields})
    return spec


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


class TestGraphRejects:
    """Kind-independent graph checks: operators, domains, IR version,
    default-valued inputs and precision (Issue #1442)."""

    def _fails(self, path: Path, *needles: str, variant: str | None = None, spec=None):
        ok, msg = check_mod.check_signature(path, variant=variant, spec=spec)
        assert not ok, f"expected a failure, got: {msg}"
        for needle in needles:
            assert needle in msg, f"{needle!r} not in: {msg}"
        return msg

    @pytest.mark.parametrize("op", ["STFT", "DFT", "LSTM", "Loop"])
    def test_operator_not_in_the_allowlist(self, tmp_path, op):
        path = _make_signature_onnx(
            tmp_path, "multilingual-prosody", extra_ops=[("", op)]
        )
        self._fails(path, "operator", op)
        self._fails(path, op, variant="multilingual-prosody")

    def test_operator_inside_a_subgraph(self, tmp_path):
        """Nodes in If / Loop bodies run too."""
        path = _make_signature_onnx(
            tmp_path, "single-speaker", subgraph_ops=[("", "STFT")]
        )
        self._fails(path, "operator", "STFT")

    @pytest.mark.parametrize(
        ("domain", "op"),
        [
            ("com.microsoft", "FusedConv"),
            ("com.microsoft", "MatMulNBits"),
            ("ai.onnx.ml", "LinearRegressor"),
            ("org.pytorch.aten", "ATen"),
        ],
    )
    def test_node_in_another_domain(self, tmp_path, domain, op):
        path = _make_signature_onnx(
            tmp_path,
            "zero-shot-multilingual-prosody",
            extra_ops=[(domain, op)],
            extra_opset_imports=[(domain, 1)],
        )
        self._fails(path, "domain", domain)

    def test_opset_import_of_another_domain(self, tmp_path):
        """An imported domain is a dependency even without a node in it."""
        path = _make_signature_onnx(
            tmp_path, "single-speaker", extra_opset_imports=[("com.microsoft", 1)]
        )
        self._fails(path, "domain", "com.microsoft")

    @pytest.mark.parametrize("ir_version", [9, 10])
    def test_ir_version_above_the_maximum(self, tmp_path, ir_version):
        path = _make_signature_onnx(tmp_path, "single-speaker", ir_version=ir_version)
        self._fails(path, "IR version", str(ir_version))

    def test_default_value_added_to_a_declared_input(self, tmp_path):
        """lid with an initializer is optional: runtimes that list the
        session inputs no longer see it, and the model silently uses 0."""
        path = _make_signature_onnx(tmp_path, "multilingual", default_inputs=("lid",))
        self._fails(path, "default", "lid")
        self._fails(path, "default", "lid", variant="multilingual")

    def test_new_input_with_a_default_value(self, tmp_path):
        """A new input with an initializer was dropped by the reader before."""
        path = _make_signature_onnx(
            tmp_path,
            "multilingual-prosody",
            extra_inputs=[("emotion_id", "int64", [1])],
            default_inputs=("emotion_id",),
        )
        self._fails(path, "emotion_id")

    def test_default_value_removed(self, tmp_path):
        """A default-valued input that loses its default becomes required."""
        spec = _spec_with(
            "multilingual", default_inputs=["lid"], name="multilingual-lid-default"
        )
        path = _make_signature_onnx(tmp_path, "multilingual")
        self._fails(
            path, "default", "lid", variant="multilingual-lid-default", spec=spec
        )

    @pytest.mark.parametrize(
        ("change", "tensor"),
        [
            ({"output": {"dtype": "float16"}}, "output"),
            ({"durations": {"dtype": "float16"}}, "durations"),
            ({"scales": {"dtype": "float16"}}, "scales"),
            ({"speaker_embedding": {"dtype": "bfloat16"}}, "speaker_embedding"),
        ],
    )
    def test_half_precision_io_fails_as_precision(self, tmp_path, change, tensor):
        """FP16 I/O is outside [precision]; the reason says so, whichever kind."""
        path = _make_signature_onnx(tmp_path, "zero-shot", change=change)
        self._fails(path, "precision", tensor)
        self._fails(path, "precision", tensor, variant="zero-shot")

    def test_half_precision_io_fails_as_precision_for_streaming(self, tmp_path):
        path = _make_signature_onnx(
            tmp_path, "streaming-encoder", change={"z": {"dtype": "float16"}}
        )
        self._fails(path, "precision", "z")

    @pytest.mark.parametrize("dtype", ["int8", "uint8", "bfloat16"])
    def test_quantized_or_bf16_weights(self, tmp_path, dtype):
        path = _make_signature_onnx(tmp_path, "single-speaker", weight_dtype=dtype)
        self._fails(path, "precision", dtype)

    @pytest.mark.parametrize(
        "op", ["QuantizeLinear", "DequantizeLinear", "QLinearConv", "MatMulInteger"]
    )
    def test_quantization_operator(self, tmp_path, op):
        """No exporter or runtime handles quantised models ([precision])."""
        path = _make_signature_onnx(tmp_path, "single-speaker", extra_ops=[("", op)])
        self._fails(path, "precision", op)


class TestStreamingRejects:
    def _fails(self, path: Path, *needles: str, variant: str | None = None):
        ok, msg = check_mod.check_signature(path, variant=variant)
        assert not ok, f"expected a failure, got: {msg}"
        for needle in needles:
            assert needle in msg, f"{needle!r} not in: {msg}"
        return msg

    def test_encoder_outputs_swapped(self, tmp_path):
        path = _make_signature_onnx(tmp_path, "streaming-encoder", reverse_outputs=True)
        self._fails(path, "output order", variant="streaming-encoder")

    def test_decoder_checked_as_encoder(self, tmp_path):
        path = _make_signature_onnx(tmp_path, "streaming-decoder", optional=("g",))
        self._fails(path, "z", variant="streaming-encoder")

    def test_encoder_checked_as_decoder(self, tmp_path):
        path = _make_signature_onnx(tmp_path, "streaming-encoder")
        self._fails(path, "input", variant="streaming-decoder")

    def test_encoder_is_not_a_tts_kind(self, tmp_path):
        path = _make_signature_onnx(tmp_path, "streaming-encoder")
        self._fails(path, "output", variant="single-speaker")

    def test_conditioned_encoder_without_g(self, tmp_path):
        """lid / speaker_embedding feed g; the decoder needs it."""
        path = _make_signature_onnx(tmp_path, "streaming-encoder", optional=("lid",))
        self._fails(path, "g")
        self._fails(path, "g", variant="streaming-encoder")

    def test_g_without_conditioning(self, tmp_path):
        path = _make_signature_onnx(
            tmp_path, "streaming-encoder", optional=("prosody_features", "g")
        )
        self._fails(path, "g", variant="streaming-encoder")

    def test_new_encoder_input(self, tmp_path):
        path = _make_signature_onnx(
            tmp_path,
            "streaming-encoder",
            extra_inputs=[("emotion_id", "int64", ["batch"])],
        )
        self._fails(path, "emotion_id")

    def test_z_channels_made_dynamic(self, tmp_path):
        path = _make_signature_onnx(
            tmp_path,
            "streaming-decoder",
            change={"z": {"shape": ["batch", "channels", "time"]}},
        )
        self._fails(path, "z", "fixed")

    def test_z_time_made_fixed(self, tmp_path):
        path = _make_signature_onnx(
            tmp_path,
            "streaming-decoder",
            change={"z": {"shape": ["batch", "fixed:c", 100]}},
        )
        self._fails(path, "z", "dynamic")

    def test_y_mask_int64(self, tmp_path):
        path = _make_signature_onnx(
            tmp_path, "streaming-decoder", change={"y_mask": {"dtype": "int64"}}
        )
        self._fails(path, "y_mask", "int64")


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

    @pytest.mark.parametrize(
        ("kind", "optional"),
        [("streaming-encoder", ("lid", "g")), ("streaming-decoder", ("g",))],
    )
    def test_streaming_kind_from_the_cli(self, tmp_path, monkeypatch, kind, optional):
        """The TTS name gate does not apply to the streaming graphs."""
        path = _make_signature_onnx(tmp_path, kind, optional=optional)
        assert self._main(monkeypatch, "--variant", kind, str(path)) == 0
        assert self._main(monkeypatch, "--signature", str(path)) == 0
        # The name-only default mode is the TTS gate: the decoder's z / g are
        # not TTS inputs (the encoder's inputs all are TTS input names).
        if kind == "streaming-decoder":
            assert self._main(monkeypatch, str(path)) == 1

    def test_operator_failure_from_the_cli(self, tmp_path, monkeypatch, capsys):
        path = _make_signature_onnx(
            tmp_path, "single-speaker", extra_ops=[("", "STFT")]
        )
        # The graph is checked before onnxruntime is asked to load it, so the
        # reason is a FAIL line (exit 1), not a load error (exit 2).
        assert self._main(monkeypatch, "--signature", str(path)) == 1
        assert "STFT" in capsys.readouterr().out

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
