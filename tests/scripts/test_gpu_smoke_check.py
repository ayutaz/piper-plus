"""Checks behind scripts/gpu_smoke_check.sh (Issue #987).

The script runs by hand on a CUDA machine; CI has no GPU. What can run
without one is tested here: reading node placements out of an ONNX Runtime
profile, the rule that fails a run whose compute-heavy nodes landed on the
CPU, distribution-name normalization, the expected step counts of a resumed
run, and a real (CPU) profile of a tiny model.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "gpu_smoke_check", ROOT / "scripts" / "gpu_smoke_check.py"
)
assert _SPEC and _SPEC.loader
gsc = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = gsc
_SPEC.loader.exec_module(gsc)


def _event(op: str, provider: str, cat: str = "Node") -> dict:
    return {
        "cat": cat,
        "name": f"{op}_node_kernel_time",
        "args": {"op_name": op, "provider": provider},
    }


def test_node_placements_count_kernel_events_per_provider_and_op():
    events = [
        _event("Conv", "CUDAExecutionProvider"),
        _event("Conv", "CUDAExecutionProvider"),
        _event("Shape", "CPUExecutionProvider"),
        # Session events and node events without a provider are not nodes.
        {"cat": "Session", "name": "model_run", "args": {}},
        {"cat": "Node", "name": "x_fence_before", "args": {"op_name": "Conv"}},
    ]
    assert gsc.node_placements(events) == {
        ("CUDAExecutionProvider", "Conv"): 2,
        ("CPUExecutionProvider", "Shape"): 1,
    }


def test_compute_heavy_nodes_on_cpu_are_reported():
    placements = {
        ("CUDAExecutionProvider", "Conv"): 10,
        # ORT puts shape arithmetic on the CPU on purpose.
        ("CPUExecutionProvider", "Shape"): 4,
        ("CPUExecutionProvider", "Gather"): 2,
        ("CPUExecutionProvider", "ConvTranspose"): 1,
        ("CPUExecutionProvider", "MatMul"): 3,
    }
    assert gsc.cpu_heavy_ops(placements) == {"ConvTranspose": 1, "MatMul": 3}


def test_no_cpu_heavy_ops_when_everything_heavy_is_on_cuda():
    placements = {
        ("CUDAExecutionProvider", "Conv"): 10,
        ("CUDAExecutionProvider", "MatMul"): 3,
        ("CPUExecutionProvider", "Shape"): 4,
    }
    assert gsc.cpu_heavy_ops(placements) == {}


@pytest.mark.parametrize(
    "name,expected",
    [
        ("onnxruntime_gpu", "onnxruntime-gpu"),
        ("ONNXRuntime-GPU", "onnxruntime-gpu"),
        ("onnxruntime.gpu", "onnxruntime-gpu"),
        ("onnxruntime", "onnxruntime"),
    ],
)
def test_distribution_names_are_normalized(name: str, expected: str):
    assert gsc.normalize_dist(name) == expected


@pytest.mark.parametrize(
    "batches,d_update_interval,expected",
    [
        # Every batch steps the discriminator; the generator every
        # d_update_interval-th batch. Lightning counts both in global_step.
        (4, 1, (8, 8)),
        (4, 2, (4, 8)),
    ],
)
def test_expected_global_step_delta(batches, d_update_interval, expected):
    assert gsc.expected_step_delta(batches, d_update_interval) == expected


def test_profile_of_a_tiny_model_on_cpu(tmp_path: Path):
    """End to end on the CPU provider: build, run with profiling, read back."""
    model = tmp_path / "tiny.onnx"
    gsc.write_tiny_model(model)
    providers, placements = gsc.profile_model(
        model, ["CPUExecutionProvider"], gsc.tiny_feed(), tmp_path
    )
    assert providers[0] == "CPUExecutionProvider"
    assert placements.get(("CPUExecutionProvider", "MatMul")) == 1
    # On the CPU provider every node is on the CPU; the rule is for CUDA runs.
    assert gsc.cpu_heavy_ops(placements) == {"MatMul": 1}
    assert json.loads(gsc.placement_report(placements))["CPUExecutionProvider"] == {
        "MatMul": 1
    }


def test_feed_follows_the_model_inputs():
    class _Input:
        def __init__(self, name, type_, shape):
            self.name, self.type, self.shape = name, type_, shape

    inputs = [
        _Input("input", "tensor(int64)", ["batch_size", "phonemes"]),
        _Input("input_lengths", "tensor(int64)", ["batch_size"]),
        _Input("scales", "tensor(float)", [3]),
        _Input("lid", "tensor(int64)", ["batch_size"]),
        _Input("speaker_embedding", "tensor(float)", ["batch_size", 192]),
        _Input("prosody_features", "tensor(int64)", ["batch_size", "phonemes", 3]),
    ]
    feed = gsc.synthesis_feed(inputs, num_symbols=60, length=12)
    assert feed["input"].shape == (1, 12) and feed["input"].max() < 60
    assert feed["input_lengths"].tolist() == [12]
    assert feed["scales"].dtype.name == "float32" and feed["scales"].shape == (3,)
    assert feed["lid"].tolist() == [0]
    assert feed["speaker_embedding"].shape == (1, 192)
    assert feed["prosody_features"].shape == (1, 12, 3)
    with pytest.raises(ValueError, match="unknown input"):
        gsc.synthesis_feed([_Input("mystery", "tensor(float)", [1])], 60, 12)


def test_feed_of_the_legacy_256_wide_embedding_with_its_mask():
    """The legacy tsukuyomi ONNX (v1.12 voice cloning) declares a 256-wide
    speaker_embedding and speaker_embedding_mask; a symbolic width takes
    config.json's speaker_embedding_dim (onnx-io-signature.toml)."""

    class _Input:
        def __init__(self, name, type_, shape):
            self.name, self.type, self.shape = name, type_, shape

    base = [
        _Input("input", "tensor(int64)", ["batch_size", "phonemes"]),
        _Input("input_lengths", "tensor(int64)", ["batch_size"]),
        _Input("scales", "tensor(float)", [3]),
        _Input("sid", "tensor(int64)", ["batch_size"]),
        _Input("speaker_embedding_mask", "tensor(int64)", ["batch_size", 1]),
    ]
    legacy = [*base, _Input("speaker_embedding", "tensor(float)", ["batch_size", 256])]
    feed = gsc.synthesis_feed(legacy, num_symbols=60, length=12)
    assert set(feed) == {i.name for i in legacy}
    assert feed["speaker_embedding"].shape == (1, 256)
    assert feed["speaker_embedding_mask"].dtype.name == "int64"
    assert feed["speaker_embedding_mask"].tolist() == [[1]]
    assert feed["sid"].tolist() == [0]

    symbolic = [*base, _Input("speaker_embedding", "tensor(float)", ["b", "dim"])]
    feed = gsc.synthesis_feed(
        symbolic, num_symbols=60, length=12, speaker_embedding_dim=192
    )
    assert feed["speaker_embedding"].shape == (1, 192)
    with pytest.raises(ValueError, match="dim-unknown"):
        gsc.synthesis_feed(symbolic, num_symbols=60, length=12)
