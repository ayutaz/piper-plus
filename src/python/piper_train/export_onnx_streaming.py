#!/usr/bin/env python3

import argparse
import logging
import os
from pathlib import Path

import torch
from torch import nn

from .export_onnx import (
    apply_checkpoint_ema,
    check_onnx_graph,
    load_model_for_export,
    set_export_mode,
    should_unify_emb_lang,
    simplify_onnx_model,
    unify_emb_lang_weights,
    write_pqmf_bank_metadata,
)
from .onnx_validation import validate_export
from .vits import commons


_LOGGER = logging.getLogger("piper_train.export_onnx")
OPSET_VERSION = 15


class VitsEncoder(nn.Module):
    """Phoneme IDs -> expanded prior sample ``z`` (+ ``y_mask``, ``g``).

    Mirrors the encoder half of ``SynthesizerTrn.infer`` (and so of the
    regular ``export_onnx`` graph): the global conditioning carries the
    speaker projection and the language embedding, and the duration predictor
    sees the encoder output concatenated with the projected prosody features
    when the model has ``prosody_dim > 0``.

    ``stochastic=False`` (``--no-stochastic``) uses the prior mean
    (``z_p = m_p``) instead of sampling with ``noise_scale``.
    """

    def __init__(self, gen, stochastic: bool = True):
        super().__init__()
        self.gen = gen
        self.stochastic = stochastic

    def forward(
        self,
        x,
        x_lengths,
        scales,
        speaker_embedding=None,
        lid=None,
        prosody_features=None,
    ):
        noise_scale = scales[0]
        length_scale = scales[1]
        noise_scale_w = scales[2]

        gen = self.gen
        # speaker_embedding goes through spk_proj; lid adds emb_lang.
        g = gen._get_global_conditioning(lid=lid, speaker_embeddings=speaker_embedding)

        x, m_p, logs_p, x_mask = gen.enc_p(x, x_lengths, g=g)

        # The DP was built for hidden_channels + prosody_dim input channels.
        # Zero prosody is used when the model has prosody but none is given.
        x_dp = gen._prepare_prosody_input(x, x_mask, prosody_features, lid=lid)
        if gen.use_sdp:
            logw = gen.dp(x_dp, x_mask, g=g, reverse=True, noise_scale=noise_scale_w)
        else:
            logw = gen.dp(x_dp, x_mask, g=g)
        w = torch.exp(logw) * x_mask * length_scale
        w_ceil = torch.ceil(w)
        y_lengths = torch.clamp_min(torch.sum(w_ceil, [1, 2]), 1).long()
        y_mask = torch.unsqueeze(
            commons.sequence_mask(y_lengths, y_lengths.max()), 1
        ).type_as(x_mask)
        attn_mask = torch.unsqueeze(x_mask, 2) * torch.unsqueeze(y_mask, -1)
        attn = commons.generate_path(w_ceil, attn_mask)

        m_p = torch.matmul(attn.squeeze(1), m_p.transpose(1, 2)).transpose(
            1, 2
        )  # [b, t', t], [b, t, d] -> [b, d, t']
        logs_p = torch.matmul(attn.squeeze(1), logs_p.transpose(1, 2)).transpose(
            1, 2
        )  # [b, t', t], [b, t, d] -> [b, d, t']

        if self.stochastic:
            z_p = m_p + torch.randn_like(m_p) * torch.exp(logs_p) * noise_scale
        else:
            z_p = m_p
        return z_p, y_mask, g


class VitsDecoder(nn.Module):
    def __init__(self, gen):
        super().__init__()
        self.gen = gen

    def forward(self, z, y_mask, g=None):
        z = self.gen.flow(z, y_mask, g=g, reverse=True)
        output = self.gen.dec((z * y_mask), g=g)
        return output


def main() -> None:
    """Main entry point"""
    torch.manual_seed(1234)

    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", help="Path to model checkpoint (.ckpt)")
    parser.add_argument("output_dir", help="Path to output directory")

    parser.add_argument(
        "--debug", action="store_true", help="Print DEBUG messages to the console"
    )
    parser.add_argument(
        "--simplify",
        action="store_true",
        help="Apply ONNX model simplification after export",
    )
    parser.add_argument(
        "--stochastic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable stochastic sampling (z_p = m_p + noise * noise_scale, and "
        "noise_scale_w in the duration predictor), as export_onnx. "
        "Use --no-stochastic for deterministic output (debugging).",
    )
    # Same flags and defaults as export_onnx, so both exports give a
    # single-speaker multilingual model the same voice in every language.
    parser.add_argument(
        "--unify-emb-lang",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Unify emb_lang embeddings for single-speaker multilingual models. "
        "Default: auto (enabled when num_speakers <= 1 and num_languages > 1). "
        "Use --no-unify-emb-lang to disable.",
    )
    parser.add_argument(
        "--unify-emb-lang-source",
        type=int,
        default=0,
        help="Source language index for emb_lang unification (default: 0).",
    )
    args = parser.parse_args()

    if args.debug:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)

    _LOGGER.debug(args)

    # -------------------------------------------------------------------------

    args.checkpoint = Path(args.checkpoint)
    args.output_dir = Path(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Same loading as export_onnx: strict=False with every compatibility
    # fixup, stopping when a generator weight is missing from the checkpoint.
    model, ckpt = load_model_for_export(args.checkpoint)
    model_g = model.model_g
    pqmf_record = model.pqmf_bank_record()

    # Same switch as export_onnx: the decoder returns the fullband audio only,
    # not the training-time (fullband, subbands) tuple. Noise in the encoder
    # graph stays controlled by scales (noise_scale, noise_scale_w).
    set_export_mode(model_g, True)
    # --no-stochastic: the stochastic duration predictor starts from zeros
    # (it reads its own onnx_export_mode), as in export_onnx.
    if not args.stochastic and hasattr(model_g, "dp"):
        model_g.dp.onnx_export_mode = True
    model_g.eval()

    num_speakers = model_g.n_speakers
    num_languages = getattr(model_g, "n_languages", 1)
    if (
        should_unify_emb_lang(args.unify_emb_lang, num_speakers, num_languages)
        and num_languages > 1
    ):
        try:
            unify_emb_lang_weights(model_g, source=args.unify_emb_lang_source)
        except ValueError as e:
            parser.error(str(e))

    # EMA weights, as export_onnx applies them (before remove_weight_norm()).
    apply_checkpoint_ema(model_g, ckpt)
    del ckpt

    with torch.no_grad():
        model_g.dec.remove_weight_norm()

    _LOGGER.info("Exporting encoder...")
    decoder_input, encoder_feeds = export_encoder(args, model_g)
    _LOGGER.info("Exporting decoder...")
    export_decoder(args, model_g, decoder_input)
    _LOGGER.info("Exported model to  %s", str(args.output_dir))

    encoder_path = args.output_dir / "encoder.onnx"
    decoder_path = args.output_dir / "decoder.onnx"

    # Validation, as export_onnx: onnx.checker + shape inference on both
    # graphs, then (after any simplification) a checked ORT run of each.
    check_onnx_graph(encoder_path)
    check_onnx_graph(decoder_path)

    # Sample decoder inputs: the encoder's outputs for the sample encoder
    # inputs (zero noise scales, so simplification checks are deterministic).
    # Each graph must also be its docs/spec/onnx-io-signature.toml kind
    # (inputs, outputs, operators, IR version, precision; Issue #1442).
    encoder_outputs = validate_export(
        encoder_path, encoder_feeds, signature="streaming-encoder"
    )
    decoder_feeds = dict(zip(["z", "y_mask", "g"], encoder_outputs, strict=False))

    if args.simplify:
        # export_onnx skips simplification for prosody models (numerical
        # accuracy); do the same for the encoder, which holds the prosody path.
        if getattr(model_g, "prosody_dim", 0) > 0:
            _LOGGER.info(
                "Prosody features enabled (prosody_dim=%d) - skipping encoder "
                "simplification to preserve numerical accuracy",
                model_g.prosody_dim,
            )
        else:
            _LOGGER.info("Simplifying encoder...")
            _simplify_or_exit(encoder_path, encoder_feeds)

        _LOGGER.info("Simplifying decoder...")
        _simplify_or_exit(decoder_path, decoder_feeds)

    validate_export(encoder_path, encoder_feeds, signature="streaming-encoder")
    validate_export(decoder_path, decoder_feeds, signature="streaming-decoder")
    # The decoder holds the PQMF synthesis filter (issue #1444).
    write_pqmf_bank_metadata(decoder_path, pqmf_record)


def _simplify_or_exit(onnx_path, feeds) -> None:
    """A requested --simplify that fails stops the CLI (non-zero status)."""
    if not simplify_onnx_model(onnx_path, input_data=feeds):
        raise SystemExit(
            f"piper_train.export_onnx_streaming: --simplify failed for {onnx_path}"
        )


def _has_global_conditioning(model_g) -> bool:
    """True when the encoder computes ``g`` (speaker and/or language)."""
    return model_g.n_speakers > 1 or getattr(model_g, "n_languages", 1) > 1


def export_encoder(args, model_g):
    """Export encoder.onnx: ``(decoder dummy input, sample encoder feeds)``."""
    model = VitsEncoder(model_g, stochastic=getattr(args, "stochastic", True))
    model.eval()

    num_symbols = model_g.n_vocab
    num_speakers = model_g.n_speakers
    num_languages = getattr(model_g, "n_languages", 1)
    has_prosody = getattr(model_g, "prosody_dim", 0) > 0

    dummy_input_length = 50
    sequences = torch.randint(
        low=0, high=num_symbols, size=(1, dummy_input_length), dtype=torch.long
    )
    sequence_lengths = torch.LongTensor([sequences.size(1)])

    # noise, length, noise_w
    scales = torch.FloatTensor([0.4, 1.0, 0.5])

    # Optional inputs follow export_onnx: speaker embedding for multi-speaker
    # models, lid for multilingual models, prosody_features (int64
    # [batch, phonemes, 3], A1/A2/A3) for prosody models. None placeholders
    # keep the later inputs bound to the right forward() parameter;
    # torch.onnx.export drops None entries from the graph inputs.
    dummy_input_list: list = [sequences, sequence_lengths, scales]
    input_names = ["input", "input_lengths", "scales"]
    dynamic_axes = {
        "input": {0: "batch_size", 1: "phonemes"},
        "input_lengths": {0: "batch_size"},
        "z": {0: "batch_size", 2: "time"},
        "y_mask": {0: "batch_size", 2: "time"},
    }

    if num_speakers > 1:
        dummy_input_list.append(torch.zeros(1, 192, dtype=torch.float32))
        input_names.append("speaker_embedding")
        dynamic_axes["speaker_embedding"] = {0: "batch_size"}
    else:
        dummy_input_list.append(None)

    if num_languages > 1:
        dummy_input_list.append(torch.LongTensor([0]))
        input_names.append("lid")
        dynamic_axes["lid"] = {0: "batch_size"}
    else:
        dummy_input_list.append(None)

    if has_prosody:
        # int64 so that .float() in models.py becomes an explicit Cast node,
        # as in export_onnx.
        dummy_input_list.append(torch.zeros(1, dummy_input_length, 3, dtype=torch.long))
        input_names.append("prosody_features")
        dynamic_axes["prosody_features"] = {0: "batch_size", 1: "phonemes"}
        _LOGGER.info(
            "Exporting encoder with prosody features support (prosody_dim=%d)",
            model_g.prosody_dim,
        )

    # Trailing None placeholders are not needed.
    while dummy_input_list[-1] is None:
        dummy_input_list.pop()
    dummy_input = tuple(dummy_input_list)

    output_names = ["z", "y_mask"]
    if _has_global_conditioning(model_g):
        output_names.append("g")
        dynamic_axes["g"] = {0: "batch_size"}

    onnx_path = os.fspath(args.output_dir.joinpath("encoder.onnx"))

    # Export with the TorchScript exporter, as export_onnx does. The dynamo
    # exporter (the default since torch 2.9) fails on this graph: the frame
    # count comes from the predicted durations (y_lengths.max()), a
    # data-dependent shape torch.export cannot guard on.
    torch.onnx.export(
        model=model,
        args=dummy_input,
        f=onnx_path,
        verbose=False,
        opset_version=OPSET_VERSION,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )
    _LOGGER.info("Exported encoder to %s", onnx_path)

    # Sample inputs for validation / simplification: the dummy input with zero
    # noise scales, so outputs can be compared run to run.
    feeds = dict(
        zip(
            input_names,
            [value.numpy() for value in dummy_input if value is not None],
            strict=True,
        )
    )
    feeds["scales"] = feeds["scales"].copy()
    feeds["scales"][[0, 2]] = 0

    with torch.no_grad():
        return model(*dummy_input), feeds


def export_decoder(args, model_g, decoder_input):
    model = VitsDecoder(model_g)
    model.eval()

    z, y_mask, g = decoder_input
    input_names = ["z", "y_mask"]
    dynamic_axes = {
        "z": {0: "batch_size", 2: "time"},
        "y_mask": {0: "batch_size", 2: "time"},
        "output": {0: "batch_size", 2: "time"},
    }
    if _has_global_conditioning(model_g):
        input_names.append("g")
        dynamic_axes["g"] = {0: "batch_size"}
        decoder_args = (z, y_mask, g)
    else:
        decoder_args = (z, y_mask)

    onnx_path = os.fspath(args.output_dir.joinpath("decoder.onnx"))

    # Export
    torch.onnx.export(
        model=model,
        args=decoder_args,
        f=onnx_path,
        verbose=False,
        opset_version=OPSET_VERSION,
        input_names=input_names,
        output_names=["output"],
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )

    _LOGGER.info("Exported decoder to %s", onnx_path)


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    main()
