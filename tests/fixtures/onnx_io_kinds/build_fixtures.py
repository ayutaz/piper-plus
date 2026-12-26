#!/usr/bin/env python3
"""Build one tiny ONNX model per model kind of docs/spec/onnx-io-signature.toml.

The runtimes must feed exactly the inputs a graph declares, with the declared
dtype and width, and read the audio output by name after checking its dtype
(docs/spec/onnx-io-signature.toml [runtime_feed]). These models let every
runtime's tests run its real synthesize entry point on each kind.

How each model is made (the expected signatures come from the training-side
exporter, never from a runtime):

* ``zero-shot-multilingual-prosody`` and ``multilingual-prosody`` are written
  by ``piper_train.export_onnx`` (the current exporter, FP16 on as by
  default) from a tiny random checkpoint, as
  ``src/python/tests/test_onnx_io_signature.py`` does.
* The kinds the current exporter no longer writes are made by rewriting the
  ``zero-shot`` export graph the way the older exporters declared it:
  - ``v1.12-voice-cloning-multilingual-prosody``: ``speaker_embedding`` is
    256 wide (the first 192 values reach the model) and
    ``speaker_embedding_mask`` multiplies it (mask 0 = no embedding);
  - ``fixture-426-sid-mask``: ``sid`` picks a row of a speaker table that
    is used when the mask is 0;
  - ``legacy-upstream-multispeaker``: ``sid`` of fixed size 1 replaces the
    embedding, the audio is ``[batch, 1, 1, time]`` and there is no
    ``durations`` output.
* ``fp16-output`` is not a kind: the ``zero-shot-multilingual-prosody``
  graph with its audio output cast to float16. A runtime must refuse it
  with an error instead of reading the bytes as float32.

Every written model is checked with ``scripts/check_onnx_inputs.py
--variant <kind>`` and run once with onnxruntime. ``cases.json`` lists the
models, the inputs each declares and the phoneme IDs to synthesize.

Run (writes next to this file):
    uv run --no-sync python tests/fixtures/onnx_io_kinds/build_fixtures.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))

NUM_SYMBOLS = 40
LANGUAGE_ID_MAP = {"ja": 0, "en": 1}
# BOS, a few phonemes, EOS (ids of the config below).
PHONEME_IDS = [1, 4, 5, 6, 7, 8, 9, 10, 2]

_TINY = {
    "num_symbols": NUM_SYMBOLS,
    "dataset": None,
    "upsample_rates": (4, 4),
    "upsample_initial_channel": 16,
    "upsample_kernel_sizes": (8, 8),
    "hidden_channels": 16,
    "inter_channels": 16,
    "filter_channels": 32,
    "n_layers": 1,
    "gin_channels": 16,
    "use_wavlm_discriminator": False,
}


def _load_checker():
    path = REPO_ROOT / "scripts" / "check_onnx_inputs.py"
    spec = importlib.util.spec_from_file_location("check_onnx_inputs", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_onnx_inputs"] = module
    spec.loader.exec_module(module)
    return module


def export(config: dict, output: Path) -> Path:
    """export_onnx.main() on a tiny random checkpoint (FP16, stochastic)."""
    import pytorch_lightning as pl
    import torch

    from piper_train import export_onnx
    from piper_train.vits.lightning import VitsModel

    torch.manual_seed(0)
    model = VitsModel(**_TINY, **config)
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp) / "model.ckpt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "hyper_parameters": dict(model.hparams),
                "pytorch-lightning_version": pl.__version__,
            },
            checkpoint,
        )
        argv = sys.argv
        sys.argv = ["export_onnx", str(checkpoint), str(output)]
        try:
            export_onnx.main()
        finally:
            sys.argv = argv
    return output


# --------------------------------------------------------------------------
# Graph rewrites for the kinds the current exporter no longer writes
# --------------------------------------------------------------------------


def _input(graph, name):
    for value in graph.input:
        if value.name == name:
            return value
    raise KeyError(name)


def _rename_input_uses(graph, old: str, new: str) -> None:
    for node in graph.node:
        for i, name in enumerate(node.input):
            if name == old:
                node.input[i] = new


def _int64_input(name: str, shape: list):
    from onnx import TensorProto, helper

    return helper.make_tensor_value_info(name, TensorProto.INT64, shape)


def _float_input(name: str, shape: list):
    from onnx import TensorProto, helper

    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


def _replace_embedding_input(model, nodes, new_inputs, initializers):
    """Drop the 192-wide speaker_embedding input; feed ``emb192`` instead."""
    graph = model.graph
    old = _input(graph, "speaker_embedding")
    graph.input.remove(old)
    _rename_input_uses(graph, "speaker_embedding", "emb192")
    for node in reversed(nodes):
        graph.node.insert(0, node)
    graph.input.extend(new_inputs)
    graph.initializer.extend(initializers)


def _order_inputs(model, order: list[str]) -> None:
    graph = model.graph
    by_name = {value.name: value for value in graph.input}
    values = [by_name[name] for name in order]
    del graph.input[:]
    graph.input.extend(values)


def _speaker_table(rows: int):
    from onnx import numpy_helper

    rng = np.random.default_rng(0)
    table = rng.standard_normal((rows, 192)).astype(np.float32) * 0.1
    return numpy_helper.from_array(table, name="legacy_speaker_table")


def make_v112_voice_cloning(source: Path, output: Path) -> Path:
    """256-wide speaker_embedding + mask (v1.12 / v1.13 exporter)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(source))
    starts = numpy_helper.from_array(np.array([0], dtype=np.int64), "v112_starts")
    ends = numpy_helper.from_array(np.array([192], dtype=np.int64), "v112_ends")
    axes = numpy_helper.from_array(np.array([1], dtype=np.int64), "v112_axes")
    nodes = [
        helper.make_node(
            "Slice",
            ["speaker_embedding", "v112_starts", "v112_ends", "v112_axes"],
            ["emb192_raw"],
        ),
        helper.make_node(
            "Cast", ["speaker_embedding_mask"], ["mask_f"], to=TensorProto.FLOAT
        ),
        helper.make_node("Mul", ["emb192_raw", "mask_f"], ["emb192"]),
    ]
    _replace_embedding_input(
        model,
        nodes,
        [
            _float_input("speaker_embedding", ["batch_size", 256]),
            _int64_input("speaker_embedding_mask", ["batch_size", 1]),
        ],
        [starts, ends, axes],
    )
    _order_inputs(
        model,
        [
            "input",
            "input_lengths",
            "scales",
            "lid",
            "prosody_features",
            "speaker_embedding",
            "speaker_embedding_mask",
        ],
    )
    onnx.save(model, str(output))
    return output


def make_sid_mask(source: Path, output: Path) -> Path:
    """sid + 192-wide speaker_embedding + mask (Issue #426 fixture kind)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(source))
    one = numpy_helper.from_array(np.array(1.0, dtype=np.float32), "sidmask_one")
    nodes = [
        helper.make_node(
            "Gather", ["legacy_speaker_table", "sid"], ["sid_emb"], axis=0
        ),
        helper.make_node(
            "Cast", ["speaker_embedding_mask"], ["mask_f"], to=TensorProto.FLOAT
        ),
        helper.make_node("Sub", ["sidmask_one", "mask_f"], ["inv_mask"]),
        helper.make_node("Mul", ["speaker_embedding", "mask_f"], ["emb_part"]),
        helper.make_node("Mul", ["sid_emb", "inv_mask"], ["sid_part"]),
        helper.make_node("Add", ["emb_part", "sid_part"], ["emb192"]),
    ]
    graph = model.graph
    _rename_input_uses(graph, "speaker_embedding", "emb192")
    for node in reversed(nodes):
        graph.node.insert(0, node)
    graph.input.extend(
        [
            _int64_input("sid", ["batch_size"]),
            _int64_input("speaker_embedding_mask", ["batch_size", 1]),
        ]
    )
    graph.initializer.extend([_speaker_table(2), one])
    _order_inputs(
        model,
        [
            "input",
            "input_lengths",
            "scales",
            "sid",
            "speaker_embedding",
            "speaker_embedding_mask",
        ],
    )
    onnx.save(model, str(output))
    return output


def make_upstream_multispeaker(source: Path, output: Path) -> Path:
    """sid of size 1, audio [batch, 1, 1, time], no durations (upstream piper)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(source))
    graph = model.graph
    nodes = [
        helper.make_node("Gather", ["legacy_speaker_table", "sid"], ["emb192"], axis=0),
    ]
    _replace_embedding_input(
        model, nodes, [_int64_input("sid", [1])], [_speaker_table(2)]
    )
    _order_inputs(model, ["input", "input_lengths", "scales", "sid"])

    # Audio [batch, 1, time] -> [batch, 1, 1, time]; drop durations.
    for node in graph.node:
        for i, name in enumerate(node.output):
            if name == "output":
                node.output[i] = "output_3d"
        for i, name in enumerate(node.input):
            if name == "output":
                node.input[i] = "output_3d"
    axis = numpy_helper.from_array(np.array([1], dtype=np.int64), "upstream_axis")
    graph.initializer.append(axis)
    graph.node.append(
        helper.make_node("Unsqueeze", ["output_3d", "upstream_axis"], ["output"])
    )
    outputs = [v for v in graph.output if v.name not in {"output", "durations"}]
    del graph.output[:]
    graph.output.extend(
        [
            helper.make_tensor_value_info(
                "output", TensorProto.FLOAT, ["batch_size", "legacy_axis1", 1, "time"]
            ),
            *outputs,
        ]
    )
    onnx.save(model, str(output))
    return output


def make_fp16_output(source: Path, output: Path) -> Path:
    """The source graph with its audio output cast to float16."""
    import onnx
    from onnx import TensorProto, helper

    model = onnx.load(str(source))
    graph = model.graph
    for node in graph.node:
        for i, name in enumerate(node.output):
            if name == "output":
                node.output[i] = "output_f32"
    graph.node.append(
        helper.make_node("Cast", ["output_f32"], ["output"], to=TensorProto.FLOAT16)
    )
    for value in graph.output:
        if value.name == "output":
            value.type.tensor_type.elem_type = TensorProto.FLOAT16
    onnx.save(model, str(output))
    return output


# --------------------------------------------------------------------------
# Config, checks, cases.json
# --------------------------------------------------------------------------


def write_config(path: Path, *, num_speakers: int) -> None:
    """Piper config with single-codepoint phoneme keys (C++ requires them).

    Every config is multilingual with the same language_id_map, also for the
    kinds whose graph has no ``lid``: every runtime reads the config as is,
    and the graph alone decides whether ``lid`` is fed ([runtime_feed]).
    """
    phoneme_id_map = {"_": [0], "^": [1], "$": [2], " ": [3]}
    for i in range(4, NUM_SYMBOLS):
        offset = i - 4
        phoneme_id_map[
            chr(0x61 + offset) if offset < 26 else chr(0x41 + offset - 26)
        ] = [i]
    cfg = {
        "audio": {"sample_rate": 22050, "hop_size": 256},
        "espeak": {"voice": "en-us"},
        "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
        "phoneme_type": "multilingual",
        "phoneme_map": {},
        "phoneme_id_map": phoneme_id_map,
        "num_symbols": NUM_SYMBOLS,
        "num_speakers": num_speakers,
        "speaker_id_map": (
            {f"speaker_{i}": i for i in range(num_speakers)} if num_speakers > 1 else {}
        ),
    }
    cfg["num_languages"] = len(LANGUAGE_ID_MAP)
    cfg["language_id_map"] = dict(LANGUAGE_ID_MAP)
    cfg["language"] = {"code": "ja-en"}
    path.write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _signature(path: Path) -> tuple[dict, list[str]]:
    import onnx

    checker = sys.modules["check_onnx_inputs"]
    sig = checker.read_signature(path)
    model = onnx.load(str(path))
    return sig, [v.name for v in model.graph.output]


def _run_once(path: Path, case: dict) -> list:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    n = len(PHONEME_IDS)
    feed = {
        "input": np.array([PHONEME_IDS], dtype=np.int64),
        "input_lengths": np.array([n], dtype=np.int64),
        "scales": np.array([0.667, 1.0, 0.8], dtype=np.float32),
    }
    names = {i.name for i in session.get_inputs()}
    if "sid" in names:
        feed["sid"] = np.array([0], dtype=np.int64)
    if "lid" in names:
        feed["lid"] = np.array([1], dtype=np.int64)
    if "prosody_features" in names:
        feed["prosody_features"] = np.zeros((1, n, 3), dtype=np.int64)
    if "speaker_embedding" in names:
        dim = case["speaker_embedding_dim"]
        feed["speaker_embedding"] = np.zeros((1, dim), dtype=np.float32)
    if "speaker_embedding_mask" in names:
        feed["speaker_embedding_mask"] = np.zeros((1, 1), dtype=np.int64)
    return session.run(None, feed)


def main() -> int:
    checker = _load_checker()
    spec = checker.load_signature_spec()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        zs_ml = export(
            {"num_speakers": 2, "num_languages": 2, "prosody_dim": 16},
            HERE / "zero-shot-multilingual-prosody.onnx",
        )
        ml = export(
            {"num_speakers": 1, "num_languages": 2, "prosody_dim": 16},
            HERE / "multilingual-prosody.onnx",
        )
        zs = export(
            {"num_speakers": 2, "num_languages": 1, "prosody_dim": 0},
            tmp_dir / "zero-shot.onnx",
        )
        v112 = make_v112_voice_cloning(
            zs_ml, HERE / "v1.12-voice-cloning-multilingual-prosody.onnx"
        )
        sid_mask = make_sid_mask(zs, HERE / "fixture-426-sid-mask.onnx")
        upstream = make_upstream_multispeaker(
            zs, HERE / "legacy-upstream-multispeaker.onnx"
        )
        fp16 = make_fp16_output(zs_ml, HERE / "fp16-output.onnx")

    # (case name, spec kind or None, model, num_speakers, graph has lid, expect)
    plan = [
        (
            "zero-shot-multilingual-prosody",
            "zero-shot-multilingual-prosody",
            zs_ml,
            2,
            True,
            "audio",
        ),
        ("multilingual-prosody", "multilingual-prosody", ml, 1, True, "audio"),
        (
            "v1.12-voice-cloning-multilingual-prosody",
            "v1.12-voice-cloning-multilingual-prosody",
            v112,
            1,
            True,
            "audio",
        ),
        ("fixture-426-sid-mask", "fixture-426-sid-mask", sid_mask, 2, False, "audio"),
        (
            "legacy-upstream-multispeaker",
            "legacy-upstream-multispeaker",
            upstream,
            2,
            False,
            "audio",
        ),
        ("fp16-output", None, fp16, 2, True, "error"),
    ]
    variants = {v["name"]: v for v in spec["variants"]}
    cases = []
    for name, kind, path, num_speakers, multilingual, expect in plan:
        config = path.with_suffix(".onnx.json")
        write_config(config, num_speakers=num_speakers)
        if kind is not None:
            ok, msg = checker.check_signature(path, variant=kind)
            assert ok, msg
        sig, output_order = _signature(path)
        inputs = sig["inputs"]
        emb = inputs.get("speaker_embedding")
        case = {
            "name": name,
            "kind": kind,
            "model": path.relative_to(REPO_ROOT).as_posix(),
            "config": config.relative_to(REPO_ROOT).as_posix(),
            "inputs": {
                key: {"dtype": dtype, "shape": shape}
                for key, (dtype, shape) in inputs.items()
            },
            "outputs": {
                key: {"dtype": dtype, "shape": shape}
                for key, (dtype, shape) in sig["outputs"].items()
            },
            "output_order": output_order,
            "speaker_embedding_dim": emb[1][1] if emb else None,
            "language_id": LANGUAGE_ID_MAP["en"] if multilingual else None,
            # The language of the text; fed as lid only when the graph has lid.
            "language": "en",
            "expect": expect,
        }
        if expect == "error":
            case["error"] = "output-dtype"
            case["reason"] = (
                "audio output declared float16; a runtime must raise instead of "
                "reading it as float32"
            )
        outputs = _run_once(path, case)
        assert outputs[0].size > 0, name
        if kind is not None:
            assert set(case["inputs"]) == set(variants[kind]["inputs"]), name
        cases.append(case)
        print(f"{name}: {path.stat().st_size / 1024:.0f} KiB, inputs={sorted(inputs)}")

    payload = {
        "schema_version": 1,
        "generated_by": "tests/fixtures/onnx_io_kinds/build_fixtures.py",
        "spec": "docs/spec/onnx-io-signature.toml",
        "rule": (
            "feed exactly the inputs the graph declares, with the declared dtype "
            "and width (speaker_embedding width from the graph, mask only when "
            "declared, lid whenever declared, sid whenever declared); read the "
            "audio output by name and check that it is float32"
        ),
        "phoneme_ids": PHONEME_IDS,
        "extra_cases_in_repo": {
            "zero-shot-prosody": "test/models/zero-shot-test.onnx",
            "legacy-hifigan-multilingual-prosody": "test/models/multilingual-test-medium.onnx",
        },
        "cases": cases,
    }
    (HERE / "cases.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
