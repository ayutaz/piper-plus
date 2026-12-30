#!/usr/bin/env python3
import argparse
import json
import logging
import statistics
import sys
import time

import torch


_NOISE_SCALE = 0.667
_LENGTH_SCALE = 1.0
_NOISE_W = 0.8

# The input names piper_train.export_torchscript records in the archive.
_METADATA_FILE = "piper_train.json"
_FORMAT = "piper_train.torchscript"

_LOGGER = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m", "--model", required=True, help="Path to Torchscript file (.ts)"
    )
    parser.add_argument("-c", "--config", help="Path to model config file (.json)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG)

    if not args.config:
        args.config = f"{args.model}.json"

    with open(args.config, encoding="utf-8") as config_file:
        config = json.load(config_file)

    sample_rate = config["audio"]["sample_rate"]
    utterances = [json.loads(line) for line in sys.stdin]

    start_time = time.monotonic_ns()
    extra = {_METADATA_FILE: ""}
    model = torch.jit.load(args.model, _extra_files=extra)
    end_time = time.monotonic_ns()
    metadata = json.loads(extra[_METADATA_FILE] or "null")
    if not isinstance(metadata, dict) or metadata.get("format") != _FORMAT:
        sys.exit(
            f"{args.model} records no input names ({_METADATA_FILE}); write it "
            "again with `python -m piper_train.export_torchscript`"
        )
    input_names = metadata["inputs"]

    model.eval()

    load_sec = (end_time - start_time) / 1e9
    synthesize_rtf = []
    for utterance in utterances:
        synthesize_rtf.append(
            synthesize(
                model,
                input_names,
                utterance,
                sample_rate,
            )
        )

    json.dump(
        {
            "load_sec": load_sec,
            "rtf_mean": statistics.mean(synthesize_rtf),
            "rtf_stdev": statistics.stdev(synthesize_rtf),
            "synthesize_rtf": synthesize_rtf,
        },
        sys.stdout,
    )


def model_inputs(input_names, utterance) -> list:
    """The inputs the file records, from the utterance (defaults: zeros / 0)."""
    phoneme_ids = utterance["phoneme_ids"]
    values = {
        "input": torch.LongTensor(phoneme_ids).unsqueeze(0),
        "input_lengths": torch.LongTensor([len(phoneme_ids)]),
        "scales": torch.FloatTensor([_NOISE_SCALE, _LENGTH_SCALE, _NOISE_W]),
        "lid": torch.LongTensor([utterance.get("language_id") or 0]),
    }
    embedding = utterance.get("speaker_embedding")
    values["speaker_embedding"] = (
        torch.FloatTensor([embedding]) if embedding is not None else torch.zeros(1, 192)
    )
    values["prosody_features"] = torch.zeros(1, len(phoneme_ids), 3, dtype=torch.long)
    return [values[name] for name in input_names]


def synthesize(model, input_names, utterance, sample_rate) -> float:
    inputs = model_inputs(input_names, utterance)

    start_time = time.monotonic_ns()
    audio = model(*inputs)[0].detach().numpy().squeeze()
    end_time = time.monotonic_ns()

    audio_sec = len(audio) / sample_rate
    infer_sec = (end_time - start_time) / 1e9
    rtf = infer_sec / audio_sec

    _LOGGER.debug(
        "Real-time factor: %s (infer=%s sec, audio=%s sec)",
        rtf,
        infer_sec,
        audio_sec,
    )

    return rtf


if __name__ == "__main__":
    main()
