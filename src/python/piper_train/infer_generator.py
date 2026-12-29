#!/usr/bin/env python3
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import torch

from .generator_file import GeneratorFileError, load_generator, load_generator_file
from .infer_onnx import (
    _check_embedding_dim,
    _resolve_speaker_embedding,
    parse_jsonl_id,
    parse_jsonl_prosody_features,
    parse_jsonl_speaker_embedding,
)
from .vits.utils import audio_float_to_int16
from .vits.wavfile import write as write_wav


_LOGGER = logging.getLogger("piper_train.infer_generator")

__all__ = ["GeneratorFileError", "load_generator", "main"]

# The width of spk_proj's input (CAM++ embeddings), as in SynthesizerTrn.
SPEAKER_EMBEDDING_DIM = 192

# The sample rate of a generator file written before it recorded one.
FALLBACK_SAMPLE_RATE = 22050


def _speaker_embedding_dim(model) -> int | None:
    """The speaker embedding width of ``model``, or None without ``spk_proj``."""
    spk_proj = getattr(model, "spk_proj", None)
    if spk_proj is None:
        return None
    return int(getattr(spk_proj[0], "in_features", SPEAKER_EMBEDDING_DIM))


def main():
    """Main entry point"""
    logging.basicConfig(level=logging.DEBUG)
    parser = argparse.ArgumentParser(prog="piper_train.infer_generator")
    parser.add_argument(
        "--model",
        required=True,
        help="Path to a generator file written by piper_train.export_generator",
    )
    parser.add_argument("--output-dir", required=True, help="Path to write WAV files")
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=None,
        help="Sample rate of the WAV files (default: the checkpoint's "
        f"sample_rate recorded in the generator file; {FALLBACK_SAMPLE_RATE} "
        "for a file without one)",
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
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # weights_only=True; a file of the old format (the whole pickled module,
    # before #1512) is refused with the command that writes it again.
    try:
        model, file_sample_rate = load_generator_file(args.model)
    except GeneratorFileError as exc:
        sys.exit(f"piper_train.infer_generator: {exc}")

    sample_rate = args.sample_rate
    if sample_rate is None:
        sample_rate = file_sample_rate
    if sample_rate is None:
        sample_rate = FALLBACK_SAMPLE_RATE
        _LOGGER.warning(
            "%s records no sample rate (written before it did); writing WAV "
            "files at %d Hz. Pass --sample-rate, or write the file again with "
            "python -m piper_train.export_generator.",
            args.model,
            sample_rate,
        )

    # A multi-speaker generator conditions on a speaker embedding (spk_proj);
    # the speaker id is not an input of the model. Resolved as infer_onnx
    # does: --speaker-embedding, then --speaker-audio, then speaker_{id}.npy
    # for --speaker-id; without one, zeros with a warning.
    spk_emb_dim = _speaker_embedding_dim(model)
    n_languages = int(getattr(model, "n_languages", 1))
    resolved_spk_emb = None
    if spk_emb_dim is not None:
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

    for i, line in enumerate(sys.stdin):
        line = line.strip()
        if not line:
            continue

        utt = json.loads(line)
        utt_id = str(i)
        phoneme_ids = utt["phoneme_ids"]

        text = torch.LongTensor(phoneme_ids).unsqueeze(0)
        text_lengths = torch.LongTensor([len(phoneme_ids)])

        # language_id and prosody_features of the line, read by the same
        # rules as infer_onnx (docs/spec/onnx-io-signature.toml
        # [runtime_feed.jsonl_ids], docs/spec/inference-input-contract.toml
        # [prosody_features.jsonl]). A multilingual generator always gets a
        # language id: absent / null is 0, as the ONNX feed gets.
        try:
            prosody_rows = parse_jsonl_prosody_features(utt)
            language_id = parse_jsonl_id(utt, "language_id")
        except ValueError as exc:
            sys.exit(f"{exc} (line {i + 1})")
        lid = None
        if n_languages > 1:
            if language_id is None:
                language_id = 0
            if language_id >= n_languages:
                sys.exit(
                    f"piper-plus: language_id: out-of-range (got {language_id}; "
                    f"this model's languages are [0, {n_languages})) (line {i + 1})"
                )
            lid = torch.LongTensor([language_id])
        prosody_features = (
            torch.LongTensor(prosody_rows).unsqueeze(0)
            if prosody_rows is not None
            else None
        )

        speaker_embeddings = None
        if spk_emb_dim is not None:
            # The line's embedding wins; null / absent takes the CLI's.
            try:
                emb = parse_jsonl_speaker_embedding(utt)
            except ValueError as exc:
                sys.exit(f"{exc} (line {i + 1})")
            if emb is not None:
                _check_embedding_dim(emb, spk_emb_dim, f"line {i + 1}")
            else:
                emb = resolved_spk_emb
            speaker_embeddings = (
                torch.from_numpy(emb).float().unsqueeze(0)
                if emb is not None
                else torch.zeros(1, spk_emb_dim)
            )

        start_time = time.perf_counter()
        with torch.no_grad():
            audio = (
                model.infer(
                    text,
                    text_lengths,
                    lid=lid,
                    prosody_features=prosody_features,
                    speaker_embeddings=speaker_embeddings,
                )[0]
                .detach()
                .numpy()
            )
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
