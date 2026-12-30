#!/usr/bin/env python3
"""Trace a checkpoint's generator into a TorchScript file (``.ts``).

The checkpoint is read as ``piper_train.export_onnx`` reads it
(``load_model_for_export``), and the traced model takes the inputs of the
ONNX graph of the same checkpoint, in its order:

``input`` (int64 ``[1, phonemes]``), ``input_lengths`` (int64 ``[1]``),
``scales`` (float32 ``[3]``: noise, length, noise width), then
``speaker_embedding`` (float32 ``[1, 192]``) for a multi-speaker (zero-shot)
model, ``lid`` (int64 ``[1]``) for a multilingual model and
``prosody_features`` (int64 ``[1, phonemes, 3]``) for a prosody model. It
returns ``(output, durations)``: audio ``[1, 1, samples]`` and the predicted
durations ``[1, phonemes]``.

The input names, the sample rate and the PQMF bank record are stored in the
archive as ``piper_train.json`` (``torch.jit.load(..., _extra_files=...)``),
which ``piper_train.infer_torchscript`` reads to build the inputs.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

from .export_onnx import apply_checkpoint_ema, load_model_for_export


_LOGGER = logging.getLogger("piper_train.export_torchscript")

#: Name of the JSON entry in the TorchScript archive.
METADATA_FILE = "piper_train.json"
FORMAT = "piper_train.torchscript"
FORMAT_VERSION = 1
OUTPUT_NAMES = ("output", "durations")

# The width of spk_proj's input (CAM++ embeddings), as in SynthesizerTrn.
SPEAKER_EMBEDDING_DIM = 192

_DUMMY_LENGTH = 50


def torchscript_input_names(model_g) -> list[str]:
    """The traced inputs of ``model_g``, by the rules of ``export_onnx``.

    ``export_onnx`` (auto export mode, ``export_generator_graph``) adds
    ``speaker_embedding`` for a multi-speaker model with ``spk_proj``, ``lid``
    for more than one language and ``prosody_features`` for
    ``prosody_dim > 0``. Raises ``ValueError`` for a model whose inputs the
    trace cannot represent.
    """
    names = ["input", "input_lengths", "scales"]
    if model_g.n_speakers > 1:
        if not hasattr(model_g, "spk_proj"):
            # SynthesizerTrn.infer requires a speaker embedding for a
            # multi-speaker model, and only spk_proj turns it into the
            # conditioning; tracing without it would write a model whose
            # speaker input does nothing.
            raise ValueError(
                f"model has {model_g.n_speakers} speakers but no spk_proj: its "
                "speaker conditioning cannot be traced (the speaker id is not "
                "an input of the generator since emb_g was removed)"
            )
        names.append("speaker_embedding")
    if getattr(model_g, "n_languages", 1) > 1:
        names.append("lid")
    if getattr(model_g, "prosody_dim", 0) > 0:
        names.append("prosody_features")
    return names


def _speaker_embedding_dim(model_g) -> int:
    return int(getattr(model_g.spk_proj[0], "in_features", SPEAKER_EMBEDDING_DIM))


def sample_inputs(
    model_g,
    names: list[str],
    *,
    length: int = _DUMMY_LENGTH,
    scales=(0.4, 1.0, 0.5),
    seed: int = 1234,
) -> tuple[torch.Tensor, ...]:
    """One value per input name, shaped and typed as the traced model takes it."""
    gen = torch.Generator().manual_seed(seed)
    n_languages = getattr(model_g, "n_languages", 1)
    values = {}
    for name in names:
        if name == "input":
            values[name] = torch.randint(
                low=0, high=model_g.n_vocab, size=(1, length), generator=gen
            )
        elif name == "input_lengths":
            values[name] = torch.LongTensor([length])
        elif name == "scales":
            values[name] = torch.FloatTensor(list(scales))
        elif name == "speaker_embedding":
            values[name] = torch.randn(
                1, _speaker_embedding_dim(model_g), generator=gen
            )
        elif name == "lid":
            values[name] = torch.LongTensor([n_languages - 1])
        elif name == "prosody_features":
            values[name] = torch.randint(-3, 4, (1, length, 3), generator=gen)
        else:  # pragma: no cover - torchscript_input_names makes no others
            raise ValueError(f"no sample value for input {name!r}")
    return tuple(values[name] for name in names)


def build_traced_forward(model_g, names: list[str]):
    """``forward(*inputs) -> (audio, durations)`` over ``SynthesizerTrn.infer``."""
    names = list(names)

    def forward(*inputs):
        feeds = dict(zip(names, inputs, strict=True))
        scales = feeds["scales"]
        out = model_g.infer(
            feeds["input"],
            feeds["input_lengths"],
            lid=feeds.get("lid"),
            noise_scale=scales[0],
            length_scale=scales[1],
            noise_scale_w=scales[2],
            prosody_features=feeds.get("prosody_features"),
            speaker_embeddings=feeds.get("speaker_embedding"),
        )
        return out[0], out[4]

    return forward


def check_trace(model_g, traced, names: list[str]) -> None:
    """Stop unless ``traced`` gives ``infer``'s audio on inputs it was not traced on.

    Another length and another length scale, no noise (noise is drawn inside
    both, so it cannot be compared).
    """
    eager = build_traced_forward(model_g, names)
    for length, length_scale in ((_DUMMY_LENGTH, 1.0), (17, 1.7)):
        inputs = sample_inputs(
            model_g,
            names,
            length=length,
            scales=(0.0, length_scale, 0.0),
            seed=length,
        )
        with torch.no_grad():
            expected = eager(*inputs)
            actual = traced(*inputs)
        for what, want, got in zip(OUTPUT_NAMES, expected, actual, strict=True):
            # equal_nan: this checks the trace, not the weights; an untrained
            # or diverged decoder can put NaN in both.
            if want.shape != got.shape or not torch.allclose(
                want, got, rtol=1e-4, atol=1e-5, equal_nan=True
            ):
                raise SystemExit(
                    "piper_train.export_torchscript: the traced model does not "
                    f"reproduce SynthesizerTrn.infer ({what} differs for "
                    f"{length} phonemes, length scale {length_scale}); not "
                    "writing it"
                )


def main():
    """Main entry point"""
    torch.manual_seed(1234)

    parser = argparse.ArgumentParser(prog="piper_train.export_torchscript")
    parser.add_argument("checkpoint", help="Path to model checkpoint (.ckpt)")
    parser.add_argument("output", help="Path to output TorchScript model (.ts)")
    parser.add_argument(
        "--no-ema",
        action="store_true",
        help="Keep the checkpoint's raw generator weights. By default the "
        "checkpoint's EMA weights (decoder and spk_proj) are applied when it "
        "has them, as piper_train.export_onnx does.",
    )

    parser.add_argument(
        "--debug", action="store_true", help="Print DEBUG messages to the console"
    )
    args = parser.parse_args()

    if args.debug:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)

    _LOGGER.debug(args)

    # -------------------------------------------------------------------------

    args.checkpoint = Path(args.checkpoint)
    args.output = Path(args.output)

    # As export_onnx: strict=False with every compatibility fixup, a stop when
    # a generator weight has no value, the PQMF bank of --pqmf-bank canonical,
    # on the CPU (#987).
    model, ckpt = load_model_for_export(args.checkpoint)
    model_g = model.model_g
    pqmf_record = model.pqmf_bank_record()

    try:
        names = torchscript_input_names(model_g)
    except ValueError as exc:
        raise SystemExit(f"piper_train.export_torchscript: {exc}") from None

    # Inference only
    model_g.eval()

    # The checkpoint's EMA weights, as export_onnx applies them. Before
    # remove_weight_norm(): the shadow params use weight_g / weight_v keys.
    if args.no_ema:
        _LOGGER.info("--no-ema: keeping the checkpoint's raw generator weights")
    else:
        apply_checkpoint_ema(model_g, ckpt)
    del ckpt

    with torch.no_grad():
        model_g.dec.remove_weight_norm()

    # The forward of model_g itself (not a wrapper module), so the traced
    # state_dict keeps the generator's key names.
    model_g.forward = build_traced_forward(model_g, names)
    with torch.no_grad():
        traced = torch.jit.trace(
            model_g, sample_inputs(model_g, names), check_trace=False
        )
    check_trace(model_g, traced, names)

    metadata = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "inputs": names,
        "outputs": list(OUTPUT_NAMES),
        "sample_rate": int(model.hparams.sample_rate),
        "pqmf_bank": pqmf_record,
    }
    if "speaker_embedding" in names:
        metadata["speaker_embedding_dim"] = _speaker_embedding_dim(model_g)
    if "lid" in names:
        metadata["num_languages"] = int(model_g.n_languages)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(
        traced,
        str(args.output),
        _extra_files={METADATA_FILE: json.dumps(metadata, sort_keys=True)},
    )

    _LOGGER.info("Saved TorchScript model to %s (inputs: %s)", args.output, names)


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    main()
