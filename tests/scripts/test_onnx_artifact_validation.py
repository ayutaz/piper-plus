"""Validate real ONNX bytes with ORT; text-token scans cannot satisfy this."""

import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from google.protobuf.message import DecodeError
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/python"))
from piper_train.onnx_validation import (  # noqa: E402
    SIGNATURE_SPEC,
    check_fp16_parity,
    export_kind,
    validate_export,
)


def make_graph(path, *, nan=False):
    node = helper.make_node("Identity", ["x"], ["output"])
    inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])]
    if nan:
        node = helper.make_node(
            "Constant",
            [],
            ["output"],
            value=helper.make_tensor("bad", TensorProto.FLOAT, [1], [float("nan")]),
        )
    model = helper.make_model(
        helper.make_graph(
            [node],
            "probe",
            inputs,
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1])],
        ),
        opset_imports=[helper.make_opsetid("", 15)],
        ir_version=8,
    )
    onnx.save(model, path)


def test_executes_actual_export(tmp_path):
    path = tmp_path / "model.onnx"
    make_graph(path)
    outputs = validate_export(path, {"x": np.array([2], dtype=np.float32)})
    np.testing.assert_array_equal(outputs[0], [2])


def test_nonfinite_export_fails(tmp_path):
    path = tmp_path / "nan.onnx"
    make_graph(path, nan=True)
    with pytest.raises(ValueError, match="nonfinite"):
        validate_export(path, {"x": np.array([2], dtype=np.float32)})


def test_corrupted_export_fails(tmp_path):
    path = tmp_path / "corrupt.onnx"
    path.write_bytes(b"not ONNX")
    with pytest.raises(DecodeError):
        validate_export(path, {})


def test_fp16_parity_reports_bad_values():
    reference = [np.array([1.0], dtype=np.float32)]
    assert check_fp16_parity(reference, [np.array([1.001], dtype=np.float16)])
    assert not check_fp16_parity(reference, [np.array([2.0], dtype=np.float16)])


def test_export_source_comments_are_not_executable_validation(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_onnx_export_contract

    path = tmp_path / "fake.py"
    path.write_text(
        "OPSET_VERSION = 15\n# onnx.checker.check_model\n# onnx.shape_inference.infer_shapes\n"
    )
    assert check_onnx_export_contract.check_opset(path, 15, "probe")


def test_main_export_uses_the_contract_opset_constant(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_onnx_export_contract

    assert (
        check_onnx_export_contract.check_main_export_uses_constant(
            ROOT / "src/python/piper_train/export_onnx.py", "main TTS"
        )
        == []
    )
    path = tmp_path / "bad_export.py"
    path.write_text(
        "import torch\n"
        "OPSET_VERSION = 15\n"
        "torch.onnx.export(model, args, f='out.onnx', opset_version=17)\n"
    )
    assert check_onnx_export_contract.check_main_export_uses_constant(path, "probe")


@pytest.mark.parametrize(
    "source", ["export_onnx.py", "speaker_encoder/export_encoder.py"]
)
def test_both_export_paths_validate_fp32_and_converted_artifacts(source):
    import ast

    tree = ast.parse(
        (ROOT / "src/python/piper_train" / source).read_text(encoding="utf-8")
    )
    calls = [
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert calls.count("validate_export") >= 2
    assert "check_fp16_parity" in calls


# ---------------------------------------------------------------------------
# Signature (Issue #1442): validate_export(..., signature=...) compares the
# artifact with docs/spec/onnx-io-signature.toml, so an export that no runtime
# can feed (a new required input, an int32 input, FP16 graph I/O) fails here.
# ---------------------------------------------------------------------------

SINGLE_SPEAKER_FEEDS = {
    "input": np.array([[1, 4, 5, 2]], dtype=np.int64),
    "input_lengths": np.array([4], dtype=np.int64),
    "scales": np.array([0.0, 1.0, 0.0], dtype=np.float32),
}


def make_tts_graph(
    path,
    *,
    input_dtype=TensorProto.INT64,
    output_dtype=TensorProto.FLOAT,
    extra_input=None,
    opset=15,
):
    """A tiny graph with the single-speaker kind's inputs and outputs.

    output = Unsqueeze(Cast(input)) as [batch, 1, time], durations =
    Cast(input) as [batch, phonemes]: only ops a VITS export also has. The
    arguments break one part of the signature at a time.
    """
    nodes = [
        helper.make_node("Cast", ["input"], ["as_float"], to=TensorProto.FLOAT),
        helper.make_node(
            "Constant",
            [],
            ["axes"],
            value=helper.make_tensor("axes_value", TensorProto.INT64, [1], [1]),
        ),
        helper.make_node("Unsqueeze", ["as_float", "axes"], ["audio"]),
        helper.make_node("Cast", ["audio"], ["output"], to=output_dtype),
        helper.make_node("Cast", ["input"], ["durations"], to=TensorProto.FLOAT),
    ]
    inputs = [
        helper.make_tensor_value_info("input", input_dtype, ["batch", "phonemes"]),
        helper.make_tensor_value_info("input_lengths", TensorProto.INT64, ["batch"]),
        helper.make_tensor_value_info("scales", TensorProto.FLOAT, [3]),
    ]
    if extra_input is not None:
        inputs.append(
            helper.make_tensor_value_info(extra_input, TensorProto.INT64, ["batch"])
        )
    outputs = [
        helper.make_tensor_value_info("output", output_dtype, ["batch", 1, "time"]),
        helper.make_tensor_value_info(
            "durations", TensorProto.FLOAT, ["batch", "phonemes"]
        ),
    ]
    model = helper.make_model(
        helper.make_graph(nodes, "tts_probe", inputs, outputs),
        opset_imports=[helper.make_opsetid("", opset)],
        ir_version=8,
    )
    onnx.save(model, path)


def _feeds(input_dtype=np.int64, extra_input=None):
    feeds = dict(SINGLE_SPEAKER_FEEDS)
    feeds["input"] = feeds["input"].astype(input_dtype)
    if extra_input is not None:
        feeds[extra_input] = np.array([0], dtype=np.int64)
    return feeds


def test_signature_spec_is_in_the_repository():
    # In the repository the check never skips for a missing spec.
    assert SIGNATURE_SPEC.is_file()


def test_signature_passes_for_its_own_kind(tmp_path):
    path = tmp_path / "ok.onnx"
    make_tts_graph(path)
    validate_export(path, _feeds(), signature=True)
    validate_export(path, _feeds(), signature="single-speaker")


def test_signature_is_not_checked_by_default(tmp_path):
    # The speaker encoder is not a kind of onnx-io-signature.toml.
    path = tmp_path / "extra.onnx"
    make_tts_graph(path, extra_input="foo")
    validate_export(path, _feeds(extra_input="foo"))


def test_new_required_input_fails_the_signature(tmp_path):
    path = tmp_path / "extra.onnx"
    make_tts_graph(path, extra_input="foo")
    with pytest.raises(ValueError, match="no model kind"):
        validate_export(path, _feeds(extra_input="foo"), signature=True)
    with pytest.raises(ValueError, match=r"unexpected input\(s\): \['foo'\]"):
        validate_export(path, _feeds(extra_input="foo"), signature="single-speaker")


def test_int32_input_fails_the_signature(tmp_path):
    path = tmp_path / "int32.onnx"
    make_tts_graph(path, input_dtype=TensorProto.INT32)
    with pytest.raises(ValueError, match="input input: dtype int32, expected int64"):
        validate_export(path, _feeds(np.int32), signature=True)


def test_fp16_graph_io_fails_the_signature(tmp_path):
    # tools/convert_fp16.py keeps graph I/O float32 (keep_io_types=True); an
    # artifact converted with keep_io_types=False has a float16 audio output.
    path = tmp_path / "fp16_io.onnx"
    make_tts_graph(path, output_dtype=TensorProto.FLOAT16)
    with pytest.raises(
        ValueError, match="output output: dtype float16, expected float32"
    ):
        validate_export(path, _feeds(), signature=True)


def test_wrong_kind_fails_the_signature(tmp_path):
    # An export meant to be zero-shot that lost speaker_embedding still
    # matches a kind by its names; the export names the kind it meant.
    path = tmp_path / "ok.onnx"
    make_tts_graph(path)
    with pytest.raises(ValueError, match="missing input"):
        validate_export(path, _feeds(), signature="zero-shot")


def test_opset_drift_fails_the_signature(tmp_path):
    path = tmp_path / "opset17.onnx"
    make_tts_graph(path, opset=17)
    with pytest.raises(ValueError, match="opset 17, expected 15"):
        validate_export(path, _feeds(), signature=True)


def test_missing_spec_skips_with_a_warning(tmp_path, caplog):
    # A non-editable install (docker) has no docs/spec; the export still
    # works there and says that the signature was not checked.
    path = tmp_path / "extra.onnx"
    make_tts_graph(path, extra_input="foo")
    with caplog.at_level("WARNING"):
        validate_export(
            path,
            _feeds(extra_input="foo"),
            signature=True,
            spec_path=tmp_path / "absent.toml",
        )
    assert "signature not checked" in caplog.text


@pytest.mark.parametrize(
    ("flags", "kind"),
    [
        ({}, "single-speaker"),
        ({"prosody": True}, "single-speaker-prosody"),
        ({"multilingual": True}, "multilingual"),
        ({"multilingual": True, "prosody": True}, "multilingual-prosody"),
        ({"zero_shot": True}, "zero-shot"),
        ({"zero_shot": True, "prosody": True}, "zero-shot-prosody"),
        ({"zero_shot": True, "multilingual": True}, "zero-shot-multilingual"),
        (
            {"zero_shot": True, "multilingual": True, "prosody": True},
            "zero-shot-multilingual-prosody",
        ),
    ],
)
def test_export_kind_names_a_spec_kind(flags, kind):
    import tomllib

    names = {
        v["name"]
        for v in tomllib.loads(SIGNATURE_SPEC.read_text(encoding="utf-8"))["variants"]
    }
    assert export_kind(**flags) == kind
    assert kind in names


def test_main_export_checks_the_signature_of_both_artifacts():
    """export_onnx.py passes the kind it exported to both validate_export calls."""
    import ast

    tree = ast.parse(
        (ROOT / "src/python/piper_train/export_onnx.py").read_text(encoding="utf-8")
    )
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "validate_export"
    ]
    # A name bound to export_kind(...) counts as the call itself.
    kind_names = {
        target.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "export_kind"
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert len(calls) >= 2
    for call in calls:
        keywords = {k.arg: k.value for k in call.keywords}
        assert "signature" in keywords, ast.unparse(call)
        value = keywords["signature"]
        assert (
            isinstance(value, ast.Call) and ast.unparse(value.func) == "export_kind"
        ) or (isinstance(value, ast.Name) and value.id in kind_names), ast.unparse(call)


def test_streaming_export_checks_the_signature_of_both_graphs():
    """export_onnx_streaming.py checks encoder.onnx as the streaming-encoder
    kind and decoder.onnx as the streaming-decoder kind on every
    validate_export call (before and after --simplify)."""
    import ast

    tree = ast.parse(
        (ROOT / "src/python/piper_train/export_onnx_streaming.py").read_text(
            encoding="utf-8"
        )
    )
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "validate_export"
    ]
    expected = {"encoder_path": "streaming-encoder", "decoder_path": "streaming-decoder"}
    seen = set()
    assert len(calls) >= 3
    for call in calls:
        path = ast.unparse(call.args[0])
        keywords = {k.arg: k.value for k in call.keywords}
        assert "signature" in keywords, ast.unparse(call)
        value = keywords["signature"]
        assert isinstance(value, ast.Constant), ast.unparse(call)
        assert value.value == expected[path], ast.unparse(call)
        seen.add(path)
    assert seen == set(expected)
