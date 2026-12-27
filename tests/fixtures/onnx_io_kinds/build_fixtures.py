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


def make_reversed_outputs(source: Path, output: Path) -> Path:
    """The source graph with its outputs declared as ``durations, output``.

    A runtime that reads the audio as output 0 gets the durations instead.
    """
    import onnx

    model = onnx.load(str(source))
    graph = model.graph
    by_name = {value.name: value for value in graph.output}
    values = [by_name["durations"], by_name["output"]]
    del graph.output[:]
    graph.output.extend(values)
    onnx.save(model, str(output))
    return output


def make_symbolic_embedding_width(source: Path, output: Path) -> Path:
    """The source graph with a symbolic ``speaker_embedding`` width.

    The model still needs 192 values (spk_proj), so a zero fallback of any
    other width fails inside the graph.
    """
    import onnx

    model = onnx.load(str(source))
    dim = _input(model.graph, "speaker_embedding").type.tensor_type.shape.dim[1]
    dim.ClearField("dim_value")
    dim.dim_param = "embedding_dim"
    onnx.save(model, str(output))
    return output


def _retype_output(model, name: str, to: int) -> None:
    """Cast the graph output ``name`` to the ONNX element type ``to``."""
    from onnx import helper

    graph = model.graph
    for node in graph.node:
        for i, value in enumerate(node.output):
            if value == name:
                node.output[i] = f"{name}_before_cast"
    graph.node.append(helper.make_node("Cast", [f"{name}_before_cast"], [name], to=to))
    for value in graph.output:
        if value.name == name:
            value.type.tensor_type.elem_type = to


def make_int64_durations(source: Path, output: Path) -> Path:
    """The source graph with its ``durations`` output cast to int64."""
    import onnx
    from onnx import TensorProto

    model = onnx.load(str(source))
    _retype_output(model, "durations", TensorProto.INT64)
    onnx.save(model, str(output))
    return output


def make_missing_output(source: Path, output: Path) -> Path:
    """The source graph with its audio output named ``audio``, not ``output``."""
    import onnx

    model = onnx.load(str(source))
    graph = model.graph
    for node in graph.node:
        for i, value in enumerate(node.output):
            if value == "output":
                node.output[i] = "audio"
        for i, value in enumerate(node.input):
            if value == "output":
                node.input[i] = "audio"
    for value in graph.output:
        if value.name == "output":
            value.name = "audio"
    onnx.save(model, str(output))
    return output


# --------------------------------------------------------------------------
# Config, checks, cases.json
# --------------------------------------------------------------------------


def write_config(
    path: Path,
    *,
    num_speakers: int,
    language_map: bool = True,
    speaker_embedding_dim: int | None = None,
) -> None:
    """Piper config with single-codepoint phoneme keys (C++ requires them).

    By default every config is multilingual with the same language_id_map,
    also for the kinds whose graph has no ``lid``: every runtime reads the
    config as is, and the graph alone decides whether ``lid`` is fed
    ([runtime_feed]). ``language_map=False`` leaves out ``num_languages``,
    ``language_id_map`` and ``language``: a graph that declares ``lid`` must
    still load and get lid 0. ``speaker_embedding_dim`` writes the optional
    top-level key that gives the width of a dynamic ``speaker_embedding``
    axis (inference-input-contract.toml [speaker_embedding.resolution]).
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
    if language_map:
        cfg["num_languages"] = len(LANGUAGE_ID_MAP)
        cfg["language_id_map"] = dict(LANGUAGE_ID_MAP)
        cfg["language"] = {"code": "ja-en"}
    if speaker_embedding_dim is not None:
        cfg["speaker_embedding_dim"] = speaker_embedding_dim
    path.write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _signature(path: Path) -> tuple[dict, list[str]]:
    import onnx

    checker = sys.modules["check_onnx_inputs"]
    sig = checker.read_signature(path)
    model = onnx.load(str(path))
    return sig, [v.name for v in model.graph.output]


def _session(path: Path):
    import onnxruntime as ort

    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _base_feed() -> dict:
    n = len(PHONEME_IDS)
    return {
        "input": np.array([PHONEME_IDS], dtype=np.int64),
        "input_lengths": np.array([n], dtype=np.int64),
        "scales": np.array([0.667, 1.0, 0.8], dtype=np.float32),
    }


def _describe(array: np.ndarray) -> dict:
    """A fed tensor as JSON: dtype, shape and its values (``fill`` if all equal)."""
    flat = array.reshape(-1)
    out = {"dtype": str(array.dtype), "shape": list(array.shape)}
    if flat.size and np.all(flat == flat[0]):
        value = flat[0].item()
        out["fill"] = value
    else:
        out["values"] = [v.item() for v in flat]
    return out


def caller_embedding(width: int) -> np.ndarray:
    """The embedding the runtimes' tests pass: L2-normalised, all equal."""
    return np.full((width,), 1.0 / np.sqrt(width), dtype=np.float32)


def expected_feeds(
    path: Path, language_id: int | None, config_dim: int | None = None
) -> dict:
    """The conditioning inputs a runtime must feed, per scenario.

    Computed by the training-side reference ``piper_train.ort_utils
    .build_conditioning_feed`` on the model's graph ([runtime_feed]); never
    copied from a runtime. Only the inputs the graph declares appear.
    """
    from piper_train import ort_utils

    session = _session(path)
    names = ort_utils.declared_input_names(session)
    width = ort_utils.resolve_speaker_embedding_dim(
        ort_utils.graph_speaker_embedding_dim(session), config_dim
    )
    scenarios: dict[str, dict] = {
        "default": ort_utils.build_conditioning_feed(
            session, language_id=language_id, speaker_embedding_dim=width
        ),
    }
    if width is not None:
        scenarios["with_embedding"] = ort_utils.build_conditioning_feed(
            session,
            language_id=language_id,
            speaker_embedding=caller_embedding(width),
            speaker_embedding_dim=width,
        )
    if "sid" in names:
        scenarios["with_speaker_id_1"] = ort_utils.build_conditioning_feed(
            session, speaker_id=1, language_id=language_id, speaker_embedding_dim=width
        )
    return {
        scenario: {name: _describe(value) for name, value in sorted(feed.items())}
        for scenario, feed in scenarios.items()
    }


# A caller that passes a speaker id and an embedding together
# (docs/spec/cli-flag-contract.toml [speaker_resolution] speaker_with_embedding
# = "both-fed"; the CLIs' --speaker with --speaker-embedding, an API call with
# both). Kept out of expected_feed: the runtimes' tests iterate those
# scenarios and map each name to their own arguments.
COMBINED_SCENARIO = "with_embedding_and_speaker_id_1"


def combined_feeds(
    path: Path, language_id: int | None, config_dim: int | None = None
) -> dict | None:
    """expected_feed_combined: speaker id 1 and the caller embedding together.

    None when the graph has no speaker_embedding. Computed by
    ``build_conditioning_feed`` as ``expected_feeds`` is; a graph without sid
    gets the with_embedding feed.
    """
    from piper_train import ort_utils

    session = _session(path)
    width = ort_utils.resolve_speaker_embedding_dim(
        ort_utils.graph_speaker_embedding_dim(session), config_dim
    )
    if width is None:
        return None
    feed = ort_utils.build_conditioning_feed(
        session,
        speaker_id=1,
        language_id=language_id,
        speaker_embedding=caller_embedding(width),
        speaker_embedding_dim=width,
    )
    return {
        COMBINED_SCENARIO: {
            name: _describe(value) for name, value in sorted(feed.items())
        }
    }


def _run_once(path: Path, case: dict) -> dict:
    """Run the model with the ``default`` expected feed; outputs by name."""
    session = _session(path)
    feed = _base_feed()
    names = {i.name for i in session.get_inputs()}
    if "prosody_features" in names:
        feed["prosody_features"] = np.zeros((1, len(PHONEME_IDS), 3), dtype=np.int64)
    for name, desc in case["expected_feed"]["default"].items():
        shape = desc["shape"]
        if "fill" in desc:
            feed[name] = np.full(shape, desc["fill"], dtype=desc["dtype"])
        else:
            feed[name] = np.array(desc["values"], dtype=desc["dtype"]).reshape(shape)
    output_names = [o.name for o in session.get_outputs()]
    return dict(zip(output_names, session.run(None, feed), strict=True))


# (case name, spec kind or None, base kind for kind None, num_speakers,
#  config has language_id_map, expect, extra case fields)
def _plan(models: dict) -> list:
    zs_ml = "zero-shot-multilingual-prosody"
    return [
        (zs_ml, zs_ml, None, 2, True, "audio", {}),
        ("multilingual-prosody", "multilingual-prosody", None, 1, True, "audio", {}),
        (
            "v1.12-voice-cloning-multilingual-prosody",
            "v1.12-voice-cloning-multilingual-prosody",
            None,
            1,
            True,
            "audio",
            {},
        ),
        ("fixture-426-sid-mask", "fixture-426-sid-mask", None, 2, True, "audio", {}),
        (
            "legacy-upstream-multispeaker",
            "legacy-upstream-multispeaker",
            None,
            2,
            True,
            "audio",
            {},
        ),
        (
            "fp16-output",
            None,
            zs_ml,
            2,
            True,
            "error",
            {
                "deviation": {"output": "dtype float16"},
                "error": "output-dtype",
                "reason": (
                    "audio output declared float16; a runtime must raise instead "
                    "of reading it as float32"
                ),
            },
        ),
        (
            "reversed-output-order",
            None,
            zs_ml,
            2,
            True,
            "audio",
            {
                "deviation": {"output_order": "durations, output"},
                "reason": (
                    "outputs declared as durations, output: a runtime that reads "
                    "the audio by index gets the durations"
                ),
            },
        ),
        (
            "sid-single-speaker-config",
            "fixture-426-sid-mask",
            None,
            1,
            True,
            "audio",
            {
                "reason": (
                    "config num_speakers 1 but the graph declares sid: sid is "
                    "still fed (0, or the caller's id)"
                ),
            },
        ),
        (
            "lid-without-language-map",
            "multilingual-prosody",
            None,
            1,
            False,
            "audio",
            {
                "reason": (
                    "config has no language_id_map / num_languages but the graph "
                    "declares lid: the model loads and lid 0 is fed"
                ),
            },
        ),
        (
            "symbolic-embedding-width",
            None,
            zs_ml,
            2,
            True,
            "audio",
            {
                "deviation": {"speaker_embedding": "width symbolic (embedding_dim)"},
                "config_speaker_embedding_dim": 192,
                "reason": (
                    "speaker_embedding width is symbolic: config.json's "
                    "speaker_embedding_dim (192) gives the width of the zero "
                    "fallback and of a caller embedding (the graph needs 192)"
                ),
            },
        ),
        (
            "symbolic-embedding-width-no-config-dim",
            None,
            zs_ml,
            2,
            True,
            "load-error",
            {
                "deviation": {"speaker_embedding": "width symbolic (embedding_dim)"},
                "error": "speaker-embedding-dim-unknown",
                "reason": (
                    "speaker_embedding width is symbolic and config.json has no "
                    "speaker_embedding_dim: loading the voice fails with "
                    "dim-unknown (no runtime assumes 192)"
                ),
            },
        ),
        (
            "int64-durations",
            None,
            zs_ml,
            2,
            True,
            "audio",
            {
                "deviation": {"durations": "dtype int64"},
                "durations": "absent",
                "warning": "durations-dtype",
                "reason": (
                    "durations declared int64: the audio is returned, the "
                    "durations are treated as absent (no timing) with a warning"
                ),
            },
        ),
        (
            "missing-output",
            None,
            zs_ml,
            2,
            True,
            "error",
            {
                "deviation": {"output": "named audio"},
                "error": "output-missing",
                "reason": (
                    "no output named 'output': a runtime must raise instead of "
                    "reading another output as the audio"
                ),
            },
        ),
    ]


ERRORS = {
    "output-dtype": "piper-plus: output: wrong-dtype",
    "output-missing": "piper-plus: output: missing",
    "speaker-embedding-wrong-dim": "piper-plus: speaker_embedding: wrong-dim",
    "speaker-embedding-dim-unknown": "piper-plus: speaker_embedding: dim-unknown",
}
WARNINGS = {"durations-dtype": "piper-plus: durations: wrong-dtype"}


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
        models = {
            "zero-shot-multilingual-prosody": zs_ml,
            "multilingual-prosody": ml,
            "v1.12-voice-cloning-multilingual-prosody": make_v112_voice_cloning(
                zs_ml, HERE / "v1.12-voice-cloning-multilingual-prosody.onnx"
            ),
            "fixture-426-sid-mask": make_sid_mask(
                zs, HERE / "fixture-426-sid-mask.onnx"
            ),
            "legacy-upstream-multispeaker": make_upstream_multispeaker(
                zs, HERE / "legacy-upstream-multispeaker.onnx"
            ),
            "fp16-output": make_fp16_output(zs_ml, HERE / "fp16-output.onnx"),
            "reversed-output-order": make_reversed_outputs(
                zs_ml, HERE / "reversed-output-order.onnx"
            ),
            # Same graph as fixture-426-sid-mask (same bytes); its own file so
            # that every runtime finds the config next to it.
            "sid-single-speaker-config": make_sid_mask(
                zs, HERE / "sid-single-speaker-config.onnx"
            ),
            "symbolic-embedding-width": make_symbolic_embedding_width(
                zs_ml, HERE / "symbolic-embedding-width.onnx"
            ),
            # Same graph as symbolic-embedding-width; its own file so that its
            # config (without speaker_embedding_dim) sits next to it.
            "symbolic-embedding-width-no-config-dim": make_symbolic_embedding_width(
                zs_ml, HERE / "symbolic-embedding-width-no-config-dim.onnx"
            ),
            "int64-durations": make_int64_durations(
                zs_ml, HERE / "int64-durations.onnx"
            ),
            "missing-output": make_missing_output(zs_ml, HERE / "missing-output.onnx"),
        }
        # Same graph as multilingual-prosody (same bytes).
        lid_copy = HERE / "lid-without-language-map.onnx"
        lid_copy.write_bytes(ml.read_bytes())
        models["lid-without-language-map"] = lid_copy

    variants = {v["name"]: v for v in spec["variants"]}
    cases = []
    for name, kind, base_kind, num_speakers, language_map, expect, extra in _plan(
        models
    ):
        path = models[name]
        assert path.stat().st_size <= 2048 * 1024, f"{name} is over 2048 KiB"
        config = path.with_suffix(".onnx.json")
        config_dim = extra.get("config_speaker_embedding_dim")
        write_config(
            config,
            num_speakers=num_speakers,
            language_map=language_map,
            speaker_embedding_dim=config_dim,
        )
        if kind is not None:
            ok, msg = checker.check_signature(path, variant=kind)
            assert ok, msg
        else:
            # Exactly one deviation from base_kind.
            ok, msg = checker.check_signature(path, variant=base_kind)
            assert not ok, f"{name} unexpectedly matches {base_kind}"
        sig, output_order = _signature(path)
        inputs = sig["inputs"]
        emb = inputs.get("speaker_embedding")
        has_lid = "lid" in inputs
        language = "en" if language_map else None
        language_id = (
            (LANGUAGE_ID_MAP["en"] if language_map else 0) if has_lid else None
        )
        case = {
            "name": name,
            "kind": kind,
            "base_kind": base_kind,
            "model": path.relative_to(REPO_ROOT).as_posix(),
            "config": config.relative_to(REPO_ROOT).as_posix(),
            "config_num_speakers": num_speakers,
            "config_has_language_id_map": language_map,
            "inputs": {
                key: {"dtype": dtype, "shape": shape}
                for key, (dtype, shape) in inputs.items()
            },
            "outputs": {
                key: {"dtype": dtype, "shape": shape}
                for key, (dtype, shape) in sig["outputs"].items()
            },
            "output_order": output_order,
            # The declared width (a symbolic name for symbolic-embedding-width).
            "speaker_embedding_dim": emb[1][1] if emb else None,
            # The width a runtime feeds and checks a caller embedding against:
            # the graph's static width, else config.json's
            # speaker_embedding_dim; None when it cannot be resolved
            # (load-error) or there is no speaker_embedding input.
            "speaker_embedding_width": (
                emb[1][1]
                if emb and isinstance(emb[1][1], int)
                else (config_dim if emb else None)
            ),
            # The lid fed for the text language (``language``); None = no lid.
            "language_id": language_id,
            # The language of the text; None = pass no language.
            "language": language,
            "expect": expect,
            **extra,
        }
        if expect == "load-error":
            # The training-side reference refuses the model when it loads.
            from piper_train import ort_utils

            prefix = ERRORS[extra["error"]]
            try:
                ort_utils.resolve_session_speaker_embedding_dim(
                    _session(path), json.loads(config.read_text(encoding="utf-8"))
                )
            except ValueError as exc:
                assert str(exc).startswith(prefix), exc
            else:
                raise AssertionError(f"{name}: {prefix} was not raised")
            cases.append(case)
            print(f"{name}: {path.stat().st_size / 1024:.0f} KiB, load-error")
            continue
        if emb:
            # A caller embedding of this width is refused with ERRORS[...].
            case["wrong_dim_width"] = case["speaker_embedding_width"] + 1
        case["expected_feed"] = expected_feeds(path, language_id, config_dim)
        combined = combined_feeds(path, language_id, config_dim)
        if combined is not None:
            case["expected_feed_combined"] = combined
        outputs = _run_once(path, case)
        audio_name = "audio" if name == "missing-output" else "output"
        assert outputs[audio_name].size > 0, name
        if kind is not None:
            assert set(case["inputs"]) == set(variants[kind]["inputs"]), name
        cases.append(case)
        print(f"{name}: {path.stat().st_size / 1024:.0f} KiB, inputs={sorted(inputs)}")

    payload = {
        "schema_version": 2,
        "generated_by": "tests/fixtures/onnx_io_kinds/build_fixtures.py",
        "spec": "docs/spec/onnx-io-signature.toml",
        "rule": (
            "feed exactly the inputs the graph declares, with the declared dtype "
            "and width (speaker_embedding width from the graph, else config.json "
            "speaker_embedding_dim, else the load fails with dim-unknown; mask "
            "only when declared; lid and sid whenever declared, "
            "whatever the config says); read the outputs by name: the audio must "
            "be float32, a non-float32 durations output is treated as absent "
            "with a warning"
        ),
        "phoneme_ids": PHONEME_IDS,
        # expected_feed.with_embedding uses this embedding: every value is
        # 1/sqrt(width) (L2 norm 1).
        "caller_embedding": "1/sqrt(width) in every element",
        "errors": ERRORS,
        "warnings": WARNINGS,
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
