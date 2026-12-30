#!/usr/bin/env python3
"""Synthesize JSONL lines with a TorchScript file of ``export_torchscript``.

The inputs are the ones the file records (``piper_train.json`` in the
archive: ``input``, ``input_lengths``, ``scales`` and, when the model has
them, ``speaker_embedding``, ``lid``, ``prosody_features``). They are read
from each line by the rules of ``piper_train.infer_onnx`` /
``piper_train.infer_generator``.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import torch

from .infer_onnx import (
    _check_embedding_dim,
    _resolve_speaker_embedding,
    parse_jsonl_id,
    parse_jsonl_prosody_features,
    parse_jsonl_speaker_embedding,
)
from .vits.utils import audio_float_to_int16
from .vits.wavfile import write as write_wav


_LOGGER = logging.getLogger("piper_train.infer_torchscript")

METADATA_FILE = "piper_train.json"
FORMAT = "piper_train.torchscript"
FORMAT_VERSION = 1
SPEAKER_EMBEDDING_DIM = 192

# noise, length, noise width: SynthesizerTrn.infer's defaults.
DEFAULT_SCALES = (0.4, 1.0, 0.5)

_REWRITE = (
    "Write it again from the training checkpoint with "
    "`python -m piper_train.export_torchscript CHECKPOINT.ckpt OUTPUT.ts`."
)


def load_torchscript(path) -> tuple[torch.jit.ScriptModule, dict]:
    """``(module, metadata)``; ``SystemExit`` for a file without input names.

    A file of the exporter before the input names were recorded traced six
    inputs bound to the wrong parameters of ``infer`` (the noise scale went
    to the language id, the length scale to the noise scale), so it is not
    guessed at.
    """
    extra = {METADATA_FILE: ""}
    module = torch.jit.load(str(path), map_location="cpu", _extra_files=extra)
    raw = extra[METADATA_FILE]
    try:
        metadata = json.loads(raw) if raw else None
    except ValueError:
        metadata = None
    if not isinstance(metadata, dict) or metadata.get("format") != FORMAT:
        sys.exit(
            f"piper_train.infer_torchscript: {path} records no input names "
            f"(no {METADATA_FILE} of {FORMAT}); it was written by an older "
            "piper_train.export_torchscript whose traced inputs did not match "
            f"the model. {_REWRITE}"
        )
    if metadata.get("format_version") != FORMAT_VERSION:
        sys.exit(
            f"piper_train.infer_torchscript: {path} has format_version "
            f"{metadata.get('format_version')!r}; this version reads "
            f"{FORMAT_VERSION}. {_REWRITE}"
        )
    return module, metadata


def main():
    """Main entry point"""
    logging.basicConfig(level=logging.DEBUG)
    parser = argparse.ArgumentParser(prog="piper_train.infer_torchscript")
    parser.add_argument(
        "--model",
        required=True,
        help="Path to a TorchScript file written by piper_train.export_torchscript",
    )
    parser.add_argument("--output-dir", required=True, help="Path to write WAV files")
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=None,
        help="Sample rate of the WAV files (default: the checkpoint's "
        "sample_rate recorded in the file)",
    )
    parser.add_argument(
        "--speaker-id",
        type=int,
        default=None,
        help="Multi-speaker models: look up the pre-computed speaker embedding "
        "speaker_{id}.npy in --dataset-dir, then next to --model, as "
        "piper_train.infer_onnx does.",
    )
    parser.add_argument(
        "--speaker-embedding",
        default=None,
        help="Multi-speaker models: path to a pre-computed speaker embedding "
        ".npy file (float32, 192 values).",
    )
    parser.add_argument(
        "--speaker-audio",
        default=None,
        help="Multi-speaker models: reference WAV; the speaker embedding is "
        "extracted with the CAM++ ONNX encoder (--speaker-encoder).",
    )
    parser.add_argument(
        "--speaker-encoder",
        default=None,
        help="Path to the CAM++ ONNX speaker encoder for --speaker-audio "
        "(default: campplus.onnx near --model).",
    )
    parser.add_argument(
        "--dataset-dir",
        default=None,
        help="Directory to search for speaker_{id}.npy with --speaker-id.",
    )
    args = parser.parse_args()

    if args.sample_rate is not None and args.sample_rate < 1:
        parser.error(f"--sample-rate must be at least 1, got {args.sample_rate}")

    args.output_dir = Path(args.output_dir)

    model, metadata = load_torchscript(args.model)
    names = list(metadata["inputs"])
    sample_rate = args.sample_rate or int(metadata["sample_rate"])

    # Inference only
    model.eval()

    # Resolved as infer_onnx / infer_generator do: --speaker-embedding, then
    # --speaker-audio, then speaker_{id}.npy for --speaker-id; without one,
    # zeros with a warning. The line's speaker_embedding wins.
    spk_emb_dim = None
    resolved_spk_emb = None
    if "speaker_embedding" in names:
        spk_emb_dim = int(metadata.get("speaker_embedding_dim", SPEAKER_EMBEDDING_DIM))
        resolved_spk_emb = _resolve_speaker_embedding(
            speaker_audio=args.speaker_audio,
            speaker_encoder=args.speaker_encoder,
            speaker_embedding_path=args.speaker_embedding,
            speaker_id=args.speaker_id,
            model_path=Path(args.model),
            dataset_dir=Path(args.dataset_dir) if args.dataset_dir else None,
            embedding_dim=spk_emb_dim,
        )
        if resolved_spk_emb is None:
            _LOGGER.warning(
                "Multi-speaker model but no speaker embedding provided. "
                "Using zero embedding (output quality will be poor). "
                "Use --speaker-embedding, --speaker-audio or --speaker-id, or "
                "a speaker_embedding in the JSONL line."
            )
    elif (
        args.speaker_audio is not None
        or args.speaker_embedding is not None
        or args.speaker_id is not None
    ):
        _LOGGER.warning(
            "Model has no speaker conditioning (single speaker); "
            "--speaker-id/--speaker-embedding/--speaker-audio will be ignored."
        )
    n_languages = int(metadata.get("num_languages", 1))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for i, line in enumerate(sys.stdin):
        line = line.strip()
        if not line:
            continue

        utt = json.loads(line)
        utt_id = str(i)
        phoneme_ids = utt["phoneme_ids"]
        feeds = {
            "input": torch.LongTensor(phoneme_ids).unsqueeze(0),
            "input_lengths": torch.LongTensor([len(phoneme_ids)]),
            "scales": torch.FloatTensor(DEFAULT_SCALES),
        }

        # docs/spec/onnx-io-signature.toml [runtime_feed.jsonl_ids] and
        # docs/spec/inference-input-contract.toml [prosody_features.jsonl],
        # as infer_generator reads them.
        try:
            prosody_rows = parse_jsonl_prosody_features(utt)
            language_id = parse_jsonl_id(utt, "language_id")
            emb = (
                parse_jsonl_speaker_embedding(utt) if spk_emb_dim is not None else None
            )
        except ValueError as exc:
            sys.exit(f"{exc} (line {i + 1})")

        if "lid" in names:
            if language_id is None:
                language_id = 0
            if language_id >= n_languages:
                sys.exit(
                    f"piper-plus: language_id: out-of-range (got {language_id}; "
                    f"this model's languages are [0, {n_languages})) (line {i + 1})"
                )
            feeds["lid"] = torch.LongTensor([language_id])
        if "prosody_features" in names:
            feeds["prosody_features"] = (
                torch.LongTensor(prosody_rows).unsqueeze(0)
                if prosody_rows is not None
                else torch.zeros(1, len(phoneme_ids), 3, dtype=torch.long)
            )
        if spk_emb_dim is not None:
            if emb is not None:
                _check_embedding_dim(emb, spk_emb_dim, f"line {i + 1}")
            else:
                emb = resolved_spk_emb
            feeds["speaker_embedding"] = (
                torch.from_numpy(emb).float().unsqueeze(0)
                if emb is not None
                else torch.zeros(1, spk_emb_dim)
            )

        start_time = time.perf_counter()
        with torch.no_grad():
            audio = model(*(feeds[name] for name in names))[0].detach().numpy()
        audio = audio_float_to_int16(audio)
        end_time = time.perf_counter()

        audio_duration_sec = audio.shape[-1] / sample_rate
        infer_sec = end_time - start_time
        real_time_factor = (
            infer_sec / audio_duration_sec if audio_duration_sec > 0 else 0.0
        )

        _LOGGER.debug(
            "Real-time factor for %s: %0.2f (infer=%0.2f sec, audio=%0.2f sec)",
            i + 1,
            real_time_factor,
            infer_sec,
            audio_duration_sec,
        )

        output_path = args.output_dir / f"{utt_id}.wav"
        write_wav(str(output_path), sample_rate, audio)


if __name__ == "__main__":
    main()
