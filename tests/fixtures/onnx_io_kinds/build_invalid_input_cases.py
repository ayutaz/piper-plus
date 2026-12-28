#!/usr/bin/env python3
"""Build tests/fixtures/onnx_io_kinds/invalid_input_cases.json.

Inputs that every runtime must refuse before inference with one stderr line
``piper-plus: <field>: <code> (...)`` and exit 1, and the neighbouring inputs
that must still synthesize (docs/spec/onnx-io-signature.toml
``[runtime_feed.invalid_input]``, ``[runtime_feed.jsonl_speaker_embedding]``,
``[runtime_feed.jsonl_ids]``, ``[runtime_feed.cli]``, ``[runtime_feed.http]``;
docs/spec/inference-input-contract.toml ``[speaker_id]``,
``[speaker_embedding.error_codes]``, ``[phoneme_ids.error_codes]``,
``[language_id.error_codes]``, ``[config_file]``,
``[config_file.wrong_dtype]``;
docs/spec/cli-flag-contract.toml ``[speaker_resolution]``).

The expected outcome of every CLI case comes from the canonical
training-side Python: ``python -m piper_train.infer_onnx`` (its ``main``) is
run once per case in a child process, and the exit status, the one
``piper-plus: `` stderr line, whether the session ran and the conditioning
inputs it was fed are recorded. Nothing is copied from a runtime. The API
and HTTP cases reuse the code of the CLI case named in ``derived_from``
(the same value through the canonical's JSONL / flag entry); the HTTP status
follows ``[runtime_feed.http]`` (400 for an input, 500 for the model).

Each case also states the code the contract asks for (``want``). The
generator refuses to write a file in which the canonical disagrees with it,
so a canonical that has not been tightened yet cannot slip into the fixture.
``--provisional`` writes the contract's value for those cases instead and
lists them in ``pending_canonical`` (for drafting only; the committed file
has none).

    uv run --no-sync python tests/fixtures/onnx_io_kinds/build_invalid_input_cases.py
    uv run --no-sync python tests/fixtures/onnx_io_kinds/build_invalid_input_cases.py --check
    uv run --no-sync python tests/fixtures/onnx_io_kinds/build_invalid_input_cases.py --report
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = HERE / "invalid_input_cases.json"
SRC_PYTHON = REPO / "src" / "python"

# The phoneme ids of cases.json (BOS, a few phonemes, EOS) and the text of
# the --text cases (every fixture config reads it as English).
PHONEME_IDS = [1, 4, 5, 6, 7, 8, 9, 10, 2]
TEXT = {"text": "a bad cab", "language": "en"}
WIDTH = 192  # the speaker_embedding width of the zero-shot / sid-mask fixtures
CALLER = 1.0 / math.sqrt(WIDTH)  # cases.json caller_embedding
ALTERNATE = -1.0 / math.sqrt(WIDTH)

# Fixture models (略号 of the B-2 plan).
Z = "zero-shot-multilingual-prosody"  # speaker_embedding 192 + lid, map ja/en
M = "fixture-426-sid-mask"  # sid + speaker_embedding 192 + mask, num_speakers 2
L = "legacy-upstream-multispeaker"  # sid only, num_speakers 2
ML = "multilingual-prosody"  # lid, map ja/en
S1 = "sid-single-speaker-config"  # sid declared, config num_speakers 1
MISSING = "missing-output"
FP16 = "fp16-output"

# --model for model_file "not-onnx": bytes onnxruntime cannot load.
NOT_ONNX = b"this file is not an ONNX model\n"

# Flags of the canonical CLI with a python_train-only case.
CANONICAL_ONLY_FLAGS = ("sample_rate", "noise_scale", "length_scale", "noise_scale_w")

CONDITIONING = ("sid", "lid", "speaker_embedding", "speaker_embedding_mask")

# Runtime keys of applies_to.
CLI_JSONL = [
    "python_train",
    "python_runtime",
    "rust",
    "go",
    "csharp",
    "cpp",
    "wasm_npm",
]
# CLIs with --text and a speaker id flag (the docker CLI: inference.py
# --speaker-id; the WASM Node CLI reads JSONL only).
CLI_TEXT = ["python_train", "python_runtime", "rust", "go", "csharp", "cpp", "docker"]
# CLIs with a speaker id flag and JSONL input.
CLI_SPEAKER_FLAG_JSONL = [r for r in CLI_JSONL if r != "wasm_npm"]
# CLIs with --speaker-embedding (cli-flag-contract.toml voice_cloning, plus
# the Python runtime CLI).
CLI_EMBEDDING_FLAG = ["python_train", "python_runtime", "rust", "go", "csharp", "cpp"]
# CLIs that build an embedding from --reference-audio with
# --speaker-encoder-model (cli-flag-contract.toml voice_cloning without C++,
# whose --reference-audio is a known not-implemented difference).
CLI_VOICE_CLONING = ["python_train", "rust", "go", "csharp"]
API = ["python_runtime", "piper_python", "rust", "go", "csharp", "c_api", "wasm_npm"]
API_SPEAKER_ID = [r for r in API if r != "wasm_npm"]  # the npm API has no speaker id
API_DYNAMIC = ["python_runtime", "piper_python", "wasm_npm"]
HTTP = ["python_runtime_http", "go_serve", "docker_http"]

RUNTIMES = {
    "cli": sorted(set(CLI_JSONL) | set(CLI_TEXT)),
    "api": API,
    "http": HTTP,
}

# The flag each CLI spells the abstract flag with (cases name the abstract
# one). The runtimes' own tests map it; listed here so a test does not guess.
FLAG_NAMES = {
    "speaker": {
        "python_train": "--speaker-id",
        "python_runtime": "--speaker",
        "rust": "--speaker",
        "go": "--speaker",
        "csharp": "--speaker",
        "cpp": "--speaker",
        "docker": "--speaker-id",
    },
    "speaker_embedding": dict.fromkeys(CLI_EMBEDDING_FLAG, "--speaker-embedding"),
    "language": dict.fromkeys(CLI_TEXT, "--language"),
    # cli-flag-contract.toml voice_cloning (C++ rejects --reference-audio).
    "speaker_audio": dict.fromkeys(CLI_VOICE_CLONING, "--reference-audio"),
    "speaker_encoder": dict.fromkeys(CLI_VOICE_CLONING, "--speaker-encoder-model"),
    **{
        flag: {"python_train": f"--{flag.replace('_', '-')}"}
        for flag in CANONICAL_ONLY_FLAGS
    },
}


def _line(**fields) -> str:
    """One JSONL line: phoneme_ids first, then the case's fields."""
    return json.dumps({"phoneme_ids": PHONEME_IDS, **fields}, separators=(",", ":"))


def _raw_line(fragment: str) -> str:
    """A JSONL line with text json.dumps cannot write (1e400)."""
    return (
        '{"phoneme_ids":'
        + json.dumps(PHONEME_IDS, separators=(",", ":"))
        + ","
        + fragment
        + "}"
    )


def _err(field: str, code: str, jsonl_line: int | None = None) -> dict:
    want = {"exit": 1, "field": field, "code": code}
    if field == "jsonl":
        want["jsonl_line"] = 1 if jsonl_line is None else jsonl_line
    return want


OK = {"exit": 0}

# --- B-7: config.json values of the wrong JSON type
# (docs/spec/inference-input-contract.toml [config_file.wrong_dtype]).
# Every CLI that reads config.json (the docker CLI with entry text).
CONFIG_CLIS = CLI_JSONL + ["docker"]
CONFIG_INT_MAX = 2**31 - 1
_DOCKER_TEXT = "the docker CLI reads --text only: run it with entry text"


def _config_err(code: str, keypath: str, got: str, expected: str) -> dict:
    """``piper-plus: config: <code> (<keypath> is <got>, expected <expected>)``,
    then `` [<config path>]``."""
    want = _err("config", code)
    want["keypath"] = keypath
    want["detail"] = f"({keypath} is {got}, expected {expected})"
    return want


def _wrong(keypath: str, got: str, expected: str) -> dict:
    return _config_err("wrong-dtype", keypath, got, expected)


def _range(keypath: str, value: int, minimum: int | None) -> dict:
    expected = (
        f"at most {CONFIG_INT_MAX}"
        if minimum is None
        else f"{minimum} to {CONFIG_INT_MAX}"
    )
    return _config_err("out-of-range", keypath, str(value), expected)


# A keypath of config_set: fixed keys joined by "." and map keys as JSON
# strings in [...] (the wrong-dtype line's syntax), array indexes as [N].
_KEYPATH_PART = re.compile(
    r'\.?([A-Za-z_][A-Za-z0-9_]*)|\[("(?:[^"\\]|\\.)*")\]|\[(\d+)\]'
)


def parse_keypath(keypath: str) -> list[str | int]:
    parts: list[str | int] = []
    pos = 0
    while pos < len(keypath):
        m = _KEYPATH_PART.match(keypath, pos)
        if m is None or (pos == 0) != (m.group(0)[:1] not in ".["):
            raise ValueError(f"not a keypath: {keypath!r}")
        if m.group(1) is not None:
            parts.append(m.group(1))
        elif m.group(2) is not None:
            parts.append(json.loads(m.group(2)))
        else:
            parts.append(int(m.group(3)))
        pos = m.end()
    return parts


def apply_config_set(model: str, config_set: list[list[str]]) -> str:
    """The model's config.json with each ``[keypath, raw JSON text]`` of
    config_set put in place (a new key is added). The raw text is written as
    it is (``2.0`` stays ``2.0``), never through json.dumps."""
    data = json.loads((HERE / f"{model}.onnx.json").read_text(encoding="utf-8"))
    raws: dict[str, str] = {}
    for n, (keypath, raw) in enumerate(config_set):
        json.loads(raw)  # the value itself is JSON
        parts = parse_keypath(keypath)
        target = data
        for part in parts[:-1]:
            target = target[part]
        sentinel = f"\x00config_set_{n}\x00"
        target[parts[-1]] = sentinel
        raws[json.dumps(sentinel)] = raw
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    for sentinel, raw in raws.items():
        assert text.count(sentinel) == 1, sentinel
        text = text.replace(sentinel, raw)
    return text + "\n"


def _dtype_case(
    case_id: str,
    keypath: str,
    raw: str,
    want: dict,
    *,
    entry: str = "jsonl",
    note: str | None = None,
) -> dict:
    case = {
        "id": f"config-{case_id}",
        "rule": "D-B7",
        "model": L,
        "entry": entry,
        "config_set": [[keypath, raw]],
        "applies_to": CONFIG_CLIS if entry == "jsonl" else CLI_TEXT,
        "want": want,
    }
    case["config_text"] = apply_config_set(L, case["config_set"])
    if entry == "jsonl":
        case["jsonl_text"] = _line()
    notes = [n for n in (note, _DOCKER_TEXT if entry == "jsonl" else None) if n]
    if notes:
        case["note"] = "; ".join(notes)
    return case


_PID = 'phoneme_id_map["^"]'  # BOS: every --text input and the JSONL line use it
_LID = 'language_id_map["ja"]'
CONFIG_DTYPE_CASES: list[dict] = [
    # Integer keys (D3: 2.0 is not an integer; D4: a bool is not a number).
    _dtype_case(
        "num-speakers-string",
        "num_speakers",
        '"2"',
        _wrong("num_speakers", "string", "integer"),
        note="the canonical skipped the speaker id bound before B-7",
    ),
    _dtype_case(
        "num-speakers-fraction-zero",
        "num_speakers",
        "2.0",
        _wrong("num_speakers", "number", "integer"),
        note="a number written with a fraction is not an integer (D3)",
    ),
    _dtype_case(
        "num-speakers-bool",
        "num_speakers",
        "true",
        _wrong("num_speakers", "boolean", "integer"),
    ),
    _dtype_case(
        "num-speakers-array",
        "num_speakers",
        "[]",
        _wrong("num_speakers", "array", "integer"),
    ),
    _dtype_case(
        "num-languages-string",
        "num_languages",
        '"2"',
        _wrong("num_languages", "string", "integer"),
    ),
    _dtype_case(
        "num-symbols-fraction-zero",
        "num_symbols",
        "40.0",
        _wrong("num_symbols", "number", "integer"),
        note="D14: only an absent or null num_symbols falls back to max(phoneme_id_map) + 1",
    ),
    # The id maps (D5: a null map value is wrong-dtype).
    _dtype_case("lid-map-value-string", _LID, '"0"', _wrong(_LID, "string", "integer")),
    _dtype_case(
        "lid-map-value-bool",
        _LID,
        "true",
        _wrong(_LID, "boolean", "integer"),
        note="the canonical fed lid 1 for ja before B-7",
    ),
    _dtype_case(
        "lid-map-value-fraction-zero",
        'language_id_map["en"]',
        "1.0",
        _wrong('language_id_map["en"]', "number", "integer"),
    ),
    _dtype_case(
        "lid-map-value-null",
        _LID,
        "null",
        _wrong(_LID, "null", "integer"),
        note="Go read a null map value as 0 before B-7",
    ),
    _dtype_case(
        "lid-map-array",
        "language_id_map",
        '["ja","en"]',
        _wrong("language_id_map", "array", "object"),
    ),
    _dtype_case(
        "lid-map-string",
        "language_id_map",
        '"x"',
        _wrong("language_id_map", "string", "object"),
    ),
    _dtype_case(
        "sid-map-value-string",
        'speaker_id_map["speaker_0"]',
        '"0"',
        _wrong('speaker_id_map["speaker_0"]', "string", "integer"),
    ),
    # phoneme_id_map: an object of arrays of integers (D17: config, not phoneme_ids).
    _dtype_case("pid-map-value-integer", _PID, "1", _wrong(_PID, "integer", "array")),
    _dtype_case(
        "pid-map-element-string",
        f"{_PID}[0]",
        '"1"',
        _wrong(f"{_PID}[0]", "string", "integer"),
    ),
    _dtype_case(
        "pid-map-element-fraction-zero",
        f"{_PID}[0]",
        "1.0",
        _wrong(f"{_PID}[0]", "number", "integer"),
    ),
    _dtype_case(
        "pid-map-element-null",
        'phoneme_id_map["$"][0]',
        "null",
        _wrong('phoneme_id_map["$"][0]', "null", "integer"),
    ),
    _dtype_case(
        "pid-map-array",
        "phoneme_id_map",
        "[]",
        _wrong("phoneme_id_map", "array", "object"),
    ),
    _dtype_case(
        "pid-map-value-integer-text",
        _PID,
        "1",
        _wrong(_PID, "integer", "array"),
        entry="text",
    ),
    _dtype_case(
        "pid-map-element-string-text",
        f"{_PID}[0]",
        '"1"',
        _wrong(f"{_PID}[0]", "string", "integer"),
        entry="text",
        note="D17: the canonical said phoneme_ids: wrong-dtype here before B-7",
    ),
    _dtype_case(
        "pid-map-null-text",
        "phoneme_id_map",
        "null",
        _err("config", "missing-field"),
        entry="text",
        note="D5 / D10: a null phoneme_id_map is the absent key: --text needs it",
    ),
    # phoneme_map: an object of arrays of strings (C++ reads it).
    _dtype_case(
        "phoneme-map-value-string",
        'phoneme_map["a"]',
        '"b"',
        _wrong('phoneme_map["a"]', "string", "array"),
    ),
    # inference: an object of numbers (an integer is a number).
    _dtype_case(
        "inference-string", "inference", '"x"', _wrong("inference", "string", "object")
    ),
    _dtype_case(
        "inference-array",
        "inference",
        "[]",
        _wrong("inference", "array", "object"),
        note="serde read an empty array as the inference struct (Rust) before B-7",
    ),
    _dtype_case(
        "noise-scale-string",
        "inference.noise_scale",
        '"0.667"',
        _wrong("inference.noise_scale", "string", "number"),
    ),
    _dtype_case(
        "noise-scale-bool",
        "inference.noise_scale",
        "true",
        _wrong("inference.noise_scale", "boolean", "number"),
    ),
    _dtype_case(
        "length-scale-string",
        "inference.length_scale",
        '"1"',
        _wrong("inference.length_scale", "string", "number"),
    ),
    _dtype_case(
        "noise-w-array",
        "inference.noise_w",
        "[]",
        _wrong("inference.noise_w", "array", "number"),
    ),
    _dtype_case(
        "noise-scale-w-string",
        "inference.noise_scale_w",
        '"0.8"',
        _wrong("inference.noise_scale_w", "string", "number"),
        note="noise_scale_w is the legacy name of noise_w",
    ),
    # audio: an object; sample_rate and hop_size integers.
    _dtype_case("audio-string", "audio", '"x"', _wrong("audio", "string", "object")),
    _dtype_case(
        "audio-array",
        "audio",
        "[16000,256]",
        _wrong("audio", "array", "object"),
        note="serde read the array as the audio struct (sample rate 16000) in Rust before B-7",
    ),
    _dtype_case(
        "sample-rate-string",
        "audio.sample_rate",
        '"22050"',
        _wrong("audio.sample_rate", "string", "integer"),
        note="the canonical does not read sample_rate (it writes --sample-rate) but checks it (D1)",
    ),
    _dtype_case(
        "sample-rate-fraction",
        "audio.sample_rate",
        "22050.5",
        _wrong("audio.sample_rate", "number", "integer"),
    ),
    _dtype_case(
        "sample-rate-fraction-zero",
        "audio.sample_rate",
        "22050.0",
        _wrong("audio.sample_rate", "number", "integer"),
    ),
    _dtype_case(
        "sample-rate-bool",
        "audio.sample_rate",
        "true",
        _wrong("audio.sample_rate", "boolean", "integer"),
        note="npm wrote a 1 Hz WAV before B-7",
    ),
    _dtype_case(
        "hop-size-string",
        "audio.hop_size",
        '"256"',
        _wrong("audio.hop_size", "string", "integer"),
    ),
    _dtype_case(
        "hop-size-fraction-zero",
        "audio.hop_size",
        "256.0",
        _wrong("audio.hop_size", "number", "integer"),
        note="the canonical's resolve_hop_size took 256.0 before B-7 (D3)",
    ),
    # D6: integers outside their range.
    _dtype_case(
        "sample-rate-zero",
        "audio.sample_rate",
        "0",
        _range("audio.sample_rate", 0, 1),
        note="Rust and npm wrote a 0 Hz WAV before B-7",
    ),
    _dtype_case(
        "sample-rate-negative",
        "audio.sample_rate",
        "-1",
        _range("audio.sample_rate", -1, 1),
    ),
    _dtype_case(
        "lid-map-value-negative",
        _LID,
        "-1",
        _range(_LID, -1, 0),
        note="Gather counts a negative id from the end",
    ),
    _dtype_case(
        "num-speakers-negative", "num_speakers", "-1", _range("num_speakers", -1, 0)
    ),
    _dtype_case(
        "num-symbols-past-int32",
        "num_symbols",
        str(CONFIG_INT_MAX + 1),
        _range("num_symbols", CONFIG_INT_MAX + 1, 0),
        note="every checked integer is at most 2^31 - 1 (C# reads Int32)",
    ),
    # Neighbours that still synthesize.
    _dtype_case(
        "num-speakers-null",
        "num_speakers",
        "null",
        OK,
        note="D5: null is the absent key (no speaker id bound)",
    ),
    _dtype_case(
        "num-symbols-null",
        "num_symbols",
        "null",
        OK,
        note="D14: null is the absent key: the bound is max(phoneme_id_map) + 1",
    ),
    _dtype_case(
        "noise-scale-null",
        "inference.noise_scale",
        "null",
        OK,
        note="D5: null is the absent key (the default scale)",
    ),
    _dtype_case(
        "audio-null",
        "audio",
        "null",
        OK,
        note="D5: null is the absent key (sample rate 22050, hop 256)",
    ),
    _dtype_case(
        "length-scale-integer",
        "inference.length_scale",
        "1",
        OK,
        note='an integer is a number (training writes "length_scale": 1)',
    ),
    _dtype_case(
        "hop-size-zero",
        "audio.hop_size",
        "0",
        OK,
        note="0 and below fall back to 256 (short-text-contract.toml [trim] default_hop_size)",
    ),
    _dtype_case(
        "ignored-piper-version",
        "piper_version",
        "2",
        OK,
        note="D2: a key no runtime synthesizes with is not looked at (Go refused it before B-7)",
    ),
    _dtype_case(
        "ignored-espeak",
        "espeak",
        '"x"',
        OK,
        note="D2 (Go and C# refused it before B-7)",
    ),
    _dtype_case(
        "ignored-prosody-id-map",
        "prosody_id_map",
        '{"0":"0"}',
        OK,
        note="D2 (Go and C# refused it before B-7)",
    ),
    _dtype_case("ignored-dataset", "dataset", "1", OK, note="D2"),
    _dtype_case("ignored-language-code", "language.code", "1", OK, note="D2"),
    _dtype_case("ignored-audio-quality", "audio.quality", "1", OK, note="D2"),
    _dtype_case(
        "key-case-differs",
        "Num_Speakers",
        '"x"',
        OK,
        note="D16: keys match exactly; Go's encoding/json matched Num_Speakers to num_speakers before B-7",
    ),
]

# Every CLI case. rule = the decision of the B-2 plan (D1..D12) it pins.
# entry: "jsonl" (the line on stdin) or "text" (--text TEXT --language en).
# flags: abstract CLI flags (FLAG_NAMES); speaker_embedding_file names the
# embedding file the test writes: "caller" (1/sqrt(192) in every element) or
# "alternate" (-1/sqrt(192)), 192 float32 values, as .npy.
CASES: list[dict] = [
    # --- D1: the JSONL speaker_embedding type, before the width.
    {
        "id": "emb-empty-zero-shot",
        "rule": "D1",
        "model": Z,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_embedding=[]),
        "applies_to": CLI_JSONL,
        "want": _err("speaker_embedding", "wrong-dim"),
    },
    {
        "id": "emb-empty-sid-mask",
        "rule": "D1",
        "model": M,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_embedding=[]),
        "applies_to": CLI_JSONL,
        "want": _err("speaker_embedding", "wrong-dim"),
    },
    {
        "id": "emb-string",
        "rule": "D1",
        "model": Z,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_embedding="abc"),
        "applies_to": CLI_JSONL,
        "want": _err("speaker_embedding", "wrong-dtype"),
    },
    {
        "id": "emb-number",
        "rule": "D1",
        "model": Z,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_embedding=123),
        "applies_to": CLI_JSONL,
        "want": _err("speaker_embedding", "wrong-dtype"),
    },
    {
        "id": "emb-object",
        "rule": "D1",
        "model": Z,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_embedding={}),
        "applies_to": CLI_JSONL,
        "want": _err("speaker_embedding", "wrong-dtype"),
    },
    {
        "id": "emb-string-elements",
        "rule": "D1",
        "model": Z,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_embedding=["0.5"] * WIDTH),
        "applies_to": CLI_JSONL,
        "want": _err("speaker_embedding", "wrong-dtype"),
    },
    {
        "id": "emb-bool-elements",
        "rule": "D1",
        "model": Z,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_embedding=[True] * WIDTH),
        "applies_to": CLI_JSONL,
        "want": _err("speaker_embedding", "wrong-dtype"),
    },
    {
        "id": "emb-null-elements",
        "rule": "D1",
        "model": Z,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_embedding=[None] * WIDTH),
        "applies_to": CLI_JSONL,
        "want": _err("speaker_embedding", "wrong-dtype"),
    },
    {
        "id": "emb-nested",
        "rule": "D1",
        "model": Z,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_embedding=[[CALLER] * WIDTH]),
        "applies_to": CLI_JSONL,
        "want": _err("speaker_embedding", "wrong-dtype"),
    },
    {
        "id": "emb-non-finite",
        "rule": "D1",
        "model": Z,
        "entry": "jsonl",
        "jsonl_text": _raw_line(
            '"speaker_embedding":[1e400'
            + ("," + json.dumps(CALLER)) * (WIDTH - 1)
            + "]"
        ),
        "applies_to": CLI_JSONL,
        "note": "1e400 is beyond float64: a parser that reads it as infinity and one that refuses the number both end in wrong-dtype",
        "want": _err("speaker_embedding", "wrong-dtype"),
    },
    # --- D2: the type is checked on every model, the width only where declared.
    {
        "id": "emb-type-on-undeclared",
        "rule": "D2",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_embedding="abc"),
        "applies_to": CLI_JSONL,
        "want": _err("speaker_embedding", "wrong-dtype"),
    },
    {
        "id": "emb-ok-on-undeclared",
        "rule": "D2",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_embedding=[CALLER] * WIDTH),
        "applies_to": CLI_JSONL,
        "note": "a well-typed embedding on a graph without speaker_embedding is not fed (a warning is the runtime's own)",
        "want": OK,
    },
    # --- D3: the JSONL line wins over the CLI flag; only null / absent takes the flag.
    {
        "id": "emb-empty-with-flag-zero-shot",
        "rule": "D3",
        "model": Z,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_embedding=[]),
        "flags": {"speaker_embedding_file": "caller"},
        "applies_to": CLI_EMBEDDING_FLAG,
        "want": _err("speaker_embedding", "wrong-dim"),
    },
    {
        "id": "emb-empty-with-flag-sid-mask",
        "rule": "D3",
        "model": M,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_embedding=[]),
        "flags": {"speaker_embedding_file": "caller"},
        "applies_to": CLI_EMBEDDING_FLAG,
        "want": _err("speaker_embedding", "wrong-dim"),
    },
    {
        "id": "emb-null-with-flag",
        "rule": "D3",
        "model": M,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_embedding=None),
        "flags": {"speaker_embedding_file": "caller"},
        "applies_to": CLI_EMBEDDING_FLAG,
        "want": OK,
    },
    {
        "id": "emb-line-over-flag",
        "rule": "D3",
        "model": M,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_embedding=[ALTERNATE] * WIDTH),
        "flags": {"speaker_embedding_file": "caller"},
        "applies_to": CLI_EMBEDDING_FLAG,
        "want": OK,
    },
    {
        "id": "sid-line-over-flag",
        "rule": "D3",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_id=1),
        "flags": {"speaker": 0},
        "applies_to": CLI_SPEAKER_FLAG_JSONL,
        "want": OK,
    },
    # --- D4: --speaker with --speaker-embedding feeds both.
    {
        "id": "sid-flag-with-embedding",
        "rule": "D4",
        "model": M,
        "entry": "jsonl",
        "jsonl_text": _line(),
        "flags": {"speaker": 1, "speaker_embedding_file": "caller"},
        "applies_to": CLI_EMBEDDING_FLAG,
        "want": OK,
    },
    {
        "id": "sid-flag-with-embedding-text",
        "rule": "D4",
        "model": M,
        "entry": "text",
        "flags": {"speaker": 1, "speaker_embedding_file": "caller"},
        "applies_to": CLI_EMBEDDING_FLAG,
        "want": OK,
    },
    # --- D5: speaker_id range on every entry, before inference.
    {
        "id": "sid-line-absent",
        "rule": "D5",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": _line(),
        "applies_to": CLI_JSONL,
        "want": OK,
    },
    {
        "id": "sid-line-negative",
        "rule": "D5",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_id=-1),
        "applies_to": CLI_JSONL,
        "want": _err("speaker_id", "out-of-range"),
    },
    {
        "id": "sid-line-at-num-speakers-legacy",
        "rule": "D5",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_id=2),
        "applies_to": CLI_JSONL,
        "want": _err("speaker_id", "out-of-range"),
    },
    {
        "id": "sid-line-at-num-speakers-sid-mask",
        "rule": "D5",
        "model": M,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_id=2),
        "applies_to": CLI_JSONL,
        "want": _err("speaker_id", "out-of-range"),
    },
    {
        "id": "sid-line-at-num-speakers-zero-shot",
        "rule": "D5",
        "model": Z,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_id=2),
        "applies_to": CLI_JSONL,
        "note": "the graph has no sid; config num_speakers 2 still bounds the id",
        "want": _err("speaker_id", "out-of-range"),
    },
    {
        "id": "sid-line-single-speaker",
        "rule": "D5",
        "model": S1,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_id=1),
        "applies_to": CLI_JSONL,
        "note": "config num_speakers 1: no upper bound (the graph's speaker table has 2 rows)",
        "want": OK,
    },
    {
        "id": "sid-line-string",
        "rule": "jsonl_ids",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_id="1"),
        "applies_to": CLI_JSONL,
        "want": _err("speaker_id", "wrong-dtype"),
    },
    {
        "id": "sid-line-bool",
        "rule": "jsonl_ids",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_id=True),
        "applies_to": CLI_JSONL,
        "want": _err("speaker_id", "wrong-dtype"),
    },
    {
        "id": "sid-line-float",
        "rule": "jsonl_ids",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_id=1.7),
        "applies_to": CLI_JSONL,
        "want": _err("speaker_id", "wrong-dtype"),
    },
    {
        "id": "sid-flag-negative",
        "rule": "D5",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": _line(),
        "flags": {"speaker": -1},
        "applies_to": CLI_SPEAKER_FLAG_JSONL,
        "note": "Rust: clap reads `--speaker=-1` only (B-2 does not change the argument syntax)",
        "want": _err("speaker_id", "out-of-range"),
    },
    {
        "id": "sid-flag-negative-text",
        "rule": "D5",
        "model": L,
        "entry": "text",
        "flags": {"speaker": -1},
        "applies_to": CLI_TEXT,
        "note": "Rust: clap reads `--speaker=-1` only",
        "want": _err("speaker_id", "out-of-range"),
    },
    {
        "id": "sid-flag-at-num-speakers",
        "rule": "D5",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": _line(),
        "flags": {"speaker": 2},
        "applies_to": CLI_SPEAKER_FLAG_JSONL,
        "want": _err("speaker_id", "out-of-range"),
    },
    {
        "id": "sid-flag-at-num-speakers-text",
        "rule": "D5",
        "model": L,
        "entry": "text",
        "flags": {"speaker": 2},
        "applies_to": CLI_TEXT,
        "want": _err("speaker_id", "out-of-range"),
    },
    {
        "id": "sid-flag-single-speaker",
        "rule": "D5",
        "model": S1,
        "entry": "jsonl",
        "jsonl_text": _line(),
        "flags": {"speaker": 1},
        "applies_to": CLI_SPEAKER_FLAG_JSONL,
        "want": OK,
    },
    # --- D7: integers beyond int64.
    {
        "id": "sid-line-2p31",
        "rule": "D7",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_id=2**31),
        "applies_to": CLI_JSONL,
        "want": _err("speaker_id", "out-of-range"),
    },
    {
        "id": "sid-line-2p63",
        "rule": "D7",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_id=2**63),
        "applies_to": CLI_JSONL,
        "want": _err("speaker_id", "out-of-range"),
    },
    {
        "id": "sid-line-2p64",
        "rule": "D7",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": _line(speaker_id=2**64),
        "applies_to": CLI_JSONL,
        "expect_any": {
            "runtimes": ["rust", "cpp"],
            "codes": ["out-of-range", "wrong-dtype"],
        },
        "note": "serde_json and nlohmann hold an integer >= 2^64 as a float",
        "want": _err("speaker_id", "out-of-range"),
    },
    # --- D9: language_id wording.
    {
        "id": "lid-line-out-of-map",
        "rule": "D9",
        "model": ML,
        "entry": "jsonl",
        "jsonl_text": _line(language_id=4),
        "applies_to": CLI_JSONL,
        "want": _err("language_id", "out-of-range"),
    },
    {
        "id": "lang-flag-unknown",
        "rule": "D9",
        "model": ML,
        "entry": "text",
        "language": "de",
        "applies_to": CLI_TEXT,
        "want": _err("language_id", "unknown-language-code"),
    },
    {
        "id": "lang-line-unknown",
        "rule": "D9",
        "model": ML,
        "entry": "jsonl",
        "jsonl_text": _line(language="de"),
        # Every CLI reads a JSONL line's `language` like --language since
        # B-3 (cli-flag-contract.toml [language_resolution]
        # jsonl_language_code).
        "applies_to": [
            "python_train",
            "python_runtime",
            "rust",
            "go",
            "csharp",
            "cpp",
            "wasm_npm",
        ],
        "want": _err("language_id", "unknown-language-code"),
    },
    # --- D11: config.json that is not JSON.
    {
        "id": "config-invalid-json",
        "rule": "D11",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": _line(),
        "config_text": '{"audio": {"sample_rate": 22050',
        # Every CLI since B-7 (D12): Rust, Go and C# used their own words.
        "applies_to": CONFIG_CLIS,
        "note": "the docker CLI reads --text only: run it with entry text",
        "want": _err("config", "invalid-json"),
    },
    *(
        {
            "id": case_id,
            "rule": "D-B7",
            "model": L,
            "entry": "jsonl",
            "jsonl_text": _line(),
            "config_text": text,
            "applies_to": CONFIG_CLIS,
            "note": note,
            "want": _err("config", "invalid-json"),
        }
        for case_id, text, note in (
            (
                "config-top-level-array",
                "[]\n",
                "B-7 D11: serde read an empty array as the config struct (Rust); the docker CLI reads --text only",
            ),
            (
                "config-top-level-null",
                "null\n",
                "B-7 D11: Go read null as an empty config (missing-field); the docker CLI reads --text only",
            ),
        )
    ),
    {
        "id": "config-unreadable",
        "rule": "D11",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": _line(),
        "config": "directory",
        "applies_to": CLI_JSONL + ["docker"],
        "note": "--config names a directory; the docker CLI reads --text only: run it with entry text",
        "want": _err("config", "unreadable"),
    },
    {
        "id": "config-missing-with-language",
        "rule": "D11",
        "model": ML,
        "entry": "jsonl",
        "jsonl_text": _line(language="en"),
        "config": "absent",
        "applies_to": CLI_SPEAKER_FLAG_JSONL,
        "not_applies": {
            "wasm_npm": "--config is a required flag: an argument error, exit 2 ([runtime_feed.cli] argument_syntax_errors)",
        },
        "note": "the canonical needs config.json here for the language code; the other CLIs need it for every input",
        "want": _err("config", "missing"),
    },
    {
        "id": "config-missing-explicit",
        "rule": "D11",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": _line(),
        "config": "nonexistent",
        "applies_to": CLI_JSONL + ["docker"],
        "note": "--config names a path with no file; the docker CLI reads --text only: run it with entry text",
        "want": _err("config", "missing"),
    },
    {
        "id": "config-absent-jsonl",
        "rule": "D11",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": _line(),
        "config": "absent",
        "applies_to": ["python_train"],
        "not_applies": dict.fromkeys(
            ("python_runtime", "rust", "go", "csharp", "cpp"),
            "reads config.json before the first line, so it needs one for every input: config: missing (case config-missing-with-language)",
        )
        | {
            "wasm_npm": "--config is a required flag: an argument error, exit 2 ([runtime_feed.cli] argument_syntax_errors)",
        },
        "note": "the canonical CLI's own behaviour: JSONL without a language code needs no config.json",
        "want": OK,
    },
    {
        "id": "config-missing-text",
        "rule": "D11",
        "model": L,
        "entry": "text",
        "config": "absent",
        "applies_to": CLI_TEXT,
        "want": _err("config", "missing"),
    },
    {
        "id": "config-missing-field",
        "rule": "D11",
        "model": L,
        "entry": "text",
        "config_drop": ["phoneme_id_map"],
        "applies_to": CLI_TEXT,
        "note": "--text needs phoneme_id_map",
        "want": _err("config", "missing-field"),
    },
    *CONFIG_DTYPE_CASES,
    # --- The model file and the voice cloning files.
    {
        "id": "model-invalid-onnx",
        "rule": "model",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": _line(),
        "model_file": "not-onnx",
        "applies_to": CLI_JSONL + ["docker"],
        "note": "--model is a text file (NOT_ONNX bytes), --config the model's config; the docker CLI reads --text only",
        "want": _err("model", "invalid-onnx"),
    },
    {
        "id": "model-missing",
        "rule": "model",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": _line(),
        "model_file": "nonexistent",
        "applies_to": CLI_JSONL + ["docker"],
        "note": "--model names a path with no file, --config the model's config; the docker CLI reads --text only",
        "want": _err("model", "missing"),
    },
    {
        "id": "speaker-audio-missing",
        "rule": "voice_cloning",
        "model": Z,
        "entry": "jsonl",
        "jsonl_text": _line(),
        "flags": {"speaker_audio": "missing", "speaker_encoder": "exists"},
        "applies_to": CLI_VOICE_CLONING,
        "not_applies": {
            "cpp": "--reference-audio is not implemented (cli-flag-contract.toml known difference)",
            "python_runtime": "no --reference-audio / --speaker-encoder-model (cli-flag-contract.toml voice_cloning)",
            "wasm_npm": "no --reference-audio / --speaker-encoder-model (cli-flag-contract.toml voice_cloning)",
        },
        "note": "the audio is checked before the encoder: the encoder file exists here",
        "want": _err("speaker_audio", "missing"),
    },
    {
        "id": "speaker-encoder-missing",
        "rule": "voice_cloning",
        "model": Z,
        "entry": "jsonl",
        "jsonl_text": _line(),
        "flags": {"speaker_audio": "file", "speaker_encoder": "missing"},
        "applies_to": CLI_VOICE_CLONING,
        "not_applies": {
            "cpp": "--reference-audio is not implemented (cli-flag-contract.toml known difference)",
            "python_runtime": "no --reference-audio / --speaker-encoder-model (cli-flag-contract.toml voice_cloning)",
            "wasm_npm": "no --reference-audio / --speaker-encoder-model (cli-flag-contract.toml voice_cloning)",
        },
        "note": "the audio file is a 0.5 s 16 kHz mono silent WAV",
        "want": _err("speaker_encoder", "missing"),
    },
    # --- The canonical CLI's flags: --sample-rate (only it has the flag,
    # cli-flag-contract.toml [canonical_flag_ranges]) and non-finite scales
    # (inference-input-contract.toml [scales]; the other runtimes' scale
    # checks are pinned by scales.range_cases).
    {
        "id": "sample-rate-zero",
        "rule": "canonical_flags",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": _line(),
        "flags": {"sample_rate": "0"},
        "applies_to": ["python_train"],
        "not_applies": dict.fromkeys(
            ("python_runtime", "rust", "go", "csharp", "cpp", "wasm_npm"),
            "a flag only the canonical CLI has",
        ),
        "want": _err("sample-rate", "out-of-range"),
    },
    *(
        {
            "id": case_id,
            "rule": "canonical_flags",
            "model": L,
            "entry": "jsonl",
            "jsonl_text": _line(),
            "flags": {flag: value},
            "applies_to": ["python_train"],
            "not_applies": dict.fromkeys(
                ("python_runtime", "rust", "go", "csharp", "cpp", "wasm_npm"),
                "scale ranges are pinned for this runtime by [scales] range_cases "
                "(tests/fixtures/phoneme_input/scale_range_cases.json)",
            ),
            "want": _err("scales", code),
        }
        for case_id, flag, value, code in (
            ("noise-scale-nan", "noise_scale", "nan", "noise-scale-out-of-range"),
            ("length-scale-inf", "length_scale", "inf", "length-scale-out-of-range"),
            (
                "noise-scale-w-minus-inf",
                "noise_scale_w",
                "-inf",
                "noise-w-out-of-range",
            ),
        )
    ),
    # --- D12: phoneme_ids element types.
    {
        "id": "pid-string-element",
        "rule": "D12",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": json.dumps({"phoneme_ids": [1, "a", 2]}, separators=(",", ":")),
        "applies_to": CLI_JSONL,
        "want": _err("phoneme_ids", "wrong-dtype"),
    },
    {
        "id": "pid-float-element",
        "rule": "D12",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": json.dumps({"phoneme_ids": [1, 4.5, 2]}, separators=(",", ":")),
        "applies_to": CLI_JSONL,
        "want": _err("phoneme_ids", "wrong-dtype"),
    },
    {
        "id": "pid-null-element",
        "rule": "D12",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": json.dumps({"phoneme_ids": [1, None, 2]}, separators=(",", ":")),
        "applies_to": CLI_JSONL,
        "want": _err("phoneme_ids", "wrong-dtype"),
    },
    {
        "id": "pid-not-array",
        "rule": "D12",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": json.dumps({"phoneme_ids": "abc"}, separators=(",", ":")),
        "applies_to": CLI_JSONL,
        "want": _err("phoneme_ids", "wrong-dtype"),
    },
    {
        "id": "pid-missing",
        "rule": "D12",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": json.dumps({"speaker_id": 0}, separators=(",", ":")),
        "applies_to": CLI_JSONL,
        "want": _err("phoneme_ids", "missing"),
    },
    {
        "id": "pid-null",
        "rule": "D12",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": json.dumps({"phoneme_ids": None}, separators=(",", ":")),
        "applies_to": CLI_JSONL,
        "note": "null is the missing key; a null element stays wrong-dtype (pid-null-element)",
        "want": _err("phoneme_ids", "missing"),
    },
    {
        "id": "pid-2p63",
        "rule": "D7",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": json.dumps({"phoneme_ids": [1, 2**63, 2]}, separators=(",", ":")),
        "applies_to": CLI_JSONL,
        "want": _err("phoneme_ids", "out-of-range"),
    },
    {
        "id": "pid-2p64",
        "rule": "D7",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": json.dumps({"phoneme_ids": [1, 2**64, 2]}, separators=(",", ":")),
        "applies_to": CLI_JSONL,
        "expect_any": {
            "runtimes": ["rust", "cpp"],
            "codes": ["out-of-range", "wrong-dtype"],
        },
        "note": "serde_json and nlohmann hold an integer >= 2^64 as a float",
        "want": _err("phoneme_ids", "out-of-range"),
    },
    {
        "id": "pid-minus-2p63-1",
        "rule": "D7",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": json.dumps(
            {"phoneme_ids": [1, -(2**63) - 1, 2]}, separators=(",", ":")
        ),
        "applies_to": CLI_JSONL,
        "expect_any": {
            "runtimes": ["rust", "cpp"],
            "codes": ["out-of-range", "wrong-dtype"],
        },
        "note": "serde_json and nlohmann hold an integer below -2^63 as a float",
        "want": _err("phoneme_ids", "out-of-range"),
    },
    # --- The JSONL line itself ([jsonl]).
    {
        "id": "jsonl-invalid-json",
        "rule": "jsonl",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": "{bad",
        "applies_to": CLI_JSONL,
        "want": _err("jsonl", "invalid-json"),
    },
    {
        "id": "jsonl-invalid-json-after-blank-lines",
        "rule": "jsonl",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": "\n\n{bad",
        "applies_to": CLI_JSONL,
        "note": "N is the physical stdin line: the two blank lines count",
        "want": _err("jsonl", "invalid-json", 3),
    },
    {
        "id": "jsonl-invalid-utf8",
        "rule": "jsonl",
        "model": L,
        "entry": "jsonl",
        "stdin_hex": b'{"phoneme_ids":[1,4,2],"x":"\xff"}\n'.hex(),
        "applies_to": CLI_JSONL,
        "note": "stdin_hex is the whole stdin (a 0xff byte in a string)",
        "want": _err("jsonl", "invalid-utf8"),
    },
    {
        "id": "jsonl-not-object",
        "rule": "jsonl",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": "[1,2]",
        "applies_to": CLI_JSONL,
        "want": _err("jsonl", "wrong-dtype"),
    },
    {
        "id": "jsonl-null",
        "rule": "jsonl",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": "null",
        "applies_to": CLI_JSONL,
        "want": _err("jsonl", "wrong-dtype"),
    },
    # --- phoneme_ids: empty, and the symbol range ([phoneme_ids.jsonl]
    # upper_bound: config num_symbols, else max(phoneme_id_map) + 1).
    {
        "id": "pid-empty",
        "rule": "D12",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": json.dumps({"phoneme_ids": []}, separators=(",", ":")),
        "applies_to": CLI_JSONL,
        "want": _err("phoneme_ids", "empty"),
    },
    {
        "id": "pid-negative",
        "rule": "D12",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": json.dumps({"phoneme_ids": [1, -1, 2]}, separators=(",", ":")),
        "applies_to": CLI_JSONL,
        "want": _err("phoneme_ids", "out-of-range"),
    },
    {
        "id": "pid-at-num-symbols",
        "rule": "D12",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": json.dumps({"phoneme_ids": [1, 40, 2]}, separators=(",", ":")),
        "applies_to": CLI_JSONL,
        "note": "config num_symbols 40",
        "want": _err("phoneme_ids", "out-of-range"),
    },
    {
        "id": "pid-below-num-symbols",
        "rule": "D12",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": json.dumps({"phoneme_ids": [1, 39, 2]}, separators=(",", ":")),
        "applies_to": CLI_JSONL,
        "want": OK,
    },
    {
        "id": "pid-beyond-map-no-num-symbols",
        "rule": "D12",
        "model": L,
        "entry": "jsonl",
        "jsonl_text": json.dumps({"phoneme_ids": [1, 40, 2]}, separators=(",", ":")),
        "config_drop": ["num_symbols"],
        "applies_to": CLI_JSONL,
        "note": "no num_symbols: the bound is the largest phoneme_id_map id (39) + 1",
        "want": _err("phoneme_ids", "out-of-range"),
    },
    # --- prosody_features values are int64.
    {
        "id": "prosody-2p63",
        "rule": "D7",
        "model": ML,
        "entry": "jsonl",
        "jsonl_text": json.dumps(
            {
                "phoneme_ids": PHONEME_IDS,
                "prosody_features": [{"a1": 2**63, "a2": 0, "a3": 0}]
                + [None] * (len(PHONEME_IDS) - 1),
            },
            separators=(",", ":"),
        ),
        "applies_to": CLI_JSONL,
        "want": _err("prosody_features", "out-of-range"),
    },
    # --- [runtime_feed]: the model's output errors stay one line (D15: no
    # other stderr line with --quiet).
    {
        "id": "output-missing",
        "rule": "D15",
        "model": MISSING,
        "entry": "jsonl",
        "jsonl_text": _line(),
        "flags": {"speaker_embedding_file": "caller"},
        "applies_to": CLI_EMBEDDING_FLAG,
        "quiet_stderr_lines": 1,
        "note": "the session runs, then the output is refused; the embedding flag keeps the no-embedding warning out",
        "want": _err("output", "missing"),
    },
    {
        "id": "output-dtype",
        "rule": "D15",
        "model": FP16,
        "entry": "jsonl",
        "jsonl_text": _line(),
        "flags": {"speaker_embedding_file": "caller"},
        "applies_to": CLI_EMBEDDING_FLAG,
        "quiet_stderr_lines": 1,
        "note": "the session runs, then the output is refused",
        "want": _err("output", "wrong-dtype"),
    },
]

_CASE_BY_ID = {case["id"]: case for case in CASES}

# Public API cases: the value is passed to the runtime's synthesis call
# (speaker_id / speaker_embedding argument). "caller" is the caller
# embedding of the model's width; {"fill": "caller", "first": "+inf"} is that
# embedding with its first element +infinity. expect copies the canonical
# outcome of derived_from.
API_CASES: list[dict] = [
    {
        "id": "api-sid-negative",
        "model": L,
        "call": {"speaker_id": -1},
        "applies_to": [r for r in API_SPEAKER_ID if r != "c_api"],
        "derived_from": "sid-line-negative",
    },
    {
        "id": "api-sid-at-num-speakers",
        "model": L,
        "call": {"speaker_id": 2},
        "applies_to": API_SPEAKER_ID,
        "derived_from": "sid-line-at-num-speakers-legacy",
    },
    {
        "id": "api-sid-at-num-speakers-zero-shot",
        "model": Z,
        "call": {"speaker_id": 2},
        "applies_to": API_SPEAKER_ID,
        "derived_from": "sid-line-at-num-speakers-zero-shot",
    },
    {
        "id": "api-sid-single-speaker",
        "model": S1,
        "call": {"speaker_id": 1},
        "applies_to": API_SPEAKER_ID,
        "derived_from": "sid-line-single-speaker",
    },
    {
        "id": "api-sid-and-embedding",
        "model": M,
        "call": {"speaker_id": 1, "speaker_embedding": "caller"},
        "applies_to": API_SPEAKER_ID,
        "derived_from": "sid-flag-with-embedding",
    },
    {
        "id": "api-emb-empty",
        "model": Z,
        "call": {"speaker_embedding": []},
        "applies_to": [r for r in API if r != "c_api"],
        "not_applies": {
            "c_api": "dim 0 means no embedding in the ABI (known difference, D6)"
        },
        "derived_from": "emb-empty-zero-shot",
    },
    {
        "id": "api-emb-string-elements",
        "model": Z,
        "call": {"speaker_embedding": ["0.5"] * WIDTH},
        "applies_to": API_DYNAMIC,
        "derived_from": "emb-string-elements",
    },
    {
        "id": "api-emb-non-finite",
        "model": Z,
        "call": {"speaker_embedding": {"fill": "caller", "first": "+inf"}},
        # C# PiperSession refuses a non-finite embedding too, on every graph.
        "applies_to": [*API_DYNAMIC, "csharp"],
        "derived_from": "emb-non-finite",
    },
    # C API: -1 is "not given", <= -2 is out-of-range (D6).
    {
        "id": "c-api-sid-minus-1",
        "model": L,
        "call": {"speaker_id": -1},
        "applies_to": ["c_api"],
        "derived_from": "sid-line-absent",
    },
    {
        "id": "c-api-sid-minus-2",
        "model": L,
        "call": {"speaker_id": -2},
        "applies_to": ["c_api"],
        "derived_from": "sid-line-negative",
    },
    # B-7: the voice is loaded with config_text as its config.json (a file
    # beside the model, or the text where the API takes one) and, when it
    # loads, synthesizes the fixture's phoneme ids with no other argument.
    # No x.0 case: the npm API may read the config with response.json(),
    # which cannot tell 2.0 from 2 ([config_file.wrong_dtype]
    # known_differences).
    *(
        {
            "id": f"api-{derived}",
            "model": L,
            "config_text": _CASE_BY_ID[derived]["config_text"],
            "call": {},
            "applies_to": API,
            "derived_from": derived,
        }
        for derived in (
            "config-num-speakers-string",
            "config-lid-map-value-bool",
            "config-noise-scale-string",
            "config-pid-map-element-null",
            "config-audio-array",
            "config-sample-rate-zero",
            "config-ignored-piper-version",
            "config-audio-null",
        )
    ),
]

# HTTP cases: param is the request parameter (each server's own transport:
# JSON body field, query string); status from [runtime_feed.http].
HTTP_CASES: list[dict] = [
    {
        "id": "http-sid-string",
        "model": L,
        "param": "speaker_id",
        "value": "1",
        "applies_to": ["python_runtime_http", "docker_http"],
        "derived_from": "sid-line-string",
    },
    {
        "id": "http-sid-bool",
        "model": L,
        "param": "speaker_id",
        "value": True,
        "applies_to": ["python_runtime_http", "docker_http"],
        "derived_from": "sid-line-bool",
    },
    {
        "id": "http-sid-float",
        "model": L,
        "param": "speaker_id",
        "value": 1.7,
        "applies_to": ["python_runtime_http", "docker_http"],
        "derived_from": "sid-line-float",
    },
    {
        "id": "http-sid-query-not-a-number",
        "model": L,
        "param": "speaker",
        "value": "abc",
        "applies_to": ["go_serve"],
        "derived_from": "sid-line-string",
    },
    {
        "id": "http-sid-negative",
        "model": L,
        "param": "speaker_id",
        "value": -1,
        "applies_to": HTTP,
        "derived_from": "sid-line-negative",
    },
    {
        "id": "http-sid-at-num-speakers",
        "model": L,
        "param": "speaker_id",
        "value": 2,
        "applies_to": HTTP,
        "derived_from": "sid-line-at-num-speakers-legacy",
    },
    {
        "id": "http-language-unknown",
        "model": ML,
        "param": "language",
        "value": "de",
        "applies_to": HTTP,
        "derived_from": "lang-flag-unknown",
    },
    {
        "id": "http-language-id-out-of-map",
        "model": ML,
        "param": "language_id",
        "value": 4,
        "applies_to": ["python_runtime_http"],
        "derived_from": "lid-line-out-of-map",
    },
    {
        "id": "http-emb-string",
        "model": Z,
        "param": "speaker_embedding",
        "value": "abc",
        "applies_to": ["python_runtime_http"],
        "derived_from": "emb-string",
    },
    {
        "id": "http-output-missing",
        "model": MISSING,
        "param": None,
        "value": None,
        "applies_to": HTTP,
        "derived_from": "output-missing",
    },
    {
        "id": "http-output-dtype",
        "model": FP16,
        "param": None,
        "value": None,
        "applies_to": HTTP,
        "derived_from": "output-dtype",
    },
]

HTTP_STATUS = {"input": 400, "model": 500}
MODEL_FIELDS = {"output"}

# Runs python -m piper_train.infer_onnx's main() with the session runs
# observed: each run_and_read_outputs call appends its conditioning inputs
# to $PIPER_PLUS_FEED_LOG. Nothing else is changed.
_WRAPPER = r"""
import json, os, sys
import numpy as np
from piper_train import infer_onnx

_real = infer_onnx.run_and_read_outputs
_names = ("sid", "lid", "speaker_embedding", "speaker_embedding_mask")

def _observed(session, inputs, *args, **kwargs):
    feed = {}
    for name in _names:
        if name in inputs:
            a = np.asarray(inputs[name])
            feed[name] = {"dtype": str(a.dtype), "shape": list(a.shape),
                          "values": a.reshape(-1).tolist()}
    with open(os.environ["PIPER_PLUS_FEED_LOG"], "a", encoding="utf-8") as f:
        f.write(json.dumps(feed) + "\n")
    return _real(session, inputs, *args, **kwargs)

infer_onnx.run_and_read_outputs = _observed
sys.argv = ["piper_train.infer_onnx", *sys.argv[1:]]
infer_onnx.main()
"""

_LINE = re.compile(r"^piper-plus: ([a-z][a-z_-]*): ([a-z0-9-]+)")
_JSONL_LINE = re.compile(r"\[JSONL line (\d+)\]$")


def _describe(spec: dict) -> dict:
    """A recorded tensor as cases.json describes it (fill if all equal)."""
    values = spec["values"]
    out = {"dtype": spec["dtype"], "shape": spec["shape"]}
    if values and all(v == values[0] for v in values):
        out["fill"] = values[0]
    else:
        out["values"] = values
    return out


def _write_embedding(path: Path, which: str) -> None:
    import numpy as np

    value = CALLER if which == "caller" else ALTERNATE
    np.save(path, np.full((WIDTH,), value, dtype=np.float32))


def _write_wav(path: Path) -> None:
    """A reference recording that exists: 0.5 s of 16 kHz mono silence."""
    import wave

    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 8000)


def run_canonical(case: dict) -> dict:
    """Run the canonical CLI on one case; the observed outcome."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        out_dir = tmp_dir / "out"
        feed_log = tmp_dir / "feeds.jsonl"
        model = HERE / f"{case['model']}.onnx"
        config: Path | None = HERE / f"{case['model']}.onnx.json"
        if "config_text" in case:
            config = tmp_dir / "config.json"
            config.write_text(case["config_text"], encoding="utf-8")
        if "config_drop" in case:
            data = json.loads(config.read_text(encoding="utf-8"))
            for key in case["config_drop"]:
                data.pop(key)
            config = tmp_dir / "config.json"
            config.write_text(json.dumps(data), encoding="utf-8")
        if case.get("model_file") == "not-onnx":
            model = tmp_dir / "model.onnx"
            model.write_bytes(NOT_ONNX)
        elif case.get("model_file") == "nonexistent":
            model = tmp_dir / "none" / "model.onnx"
        kind = case.get("config")
        if kind == "directory":
            config = tmp_dir / "config.json"
            config.mkdir()
        elif kind == "nonexistent":
            config = tmp_dir / "none" / "config.json"
        elif kind == "absent":
            # The model alone in a directory: no <model>.json, no config.json,
            # and no --config.
            model_dir = tmp_dir / "model"
            model_dir.mkdir()
            copied = model_dir / model.name
            copied.write_bytes(model.read_bytes())
            model, config = copied, None
        cmd = [sys.executable, "-c", _WRAPPER, "--model", str(model)]
        if config is not None:
            cmd += ["--config", str(config)]
        cmd += ["--output-dir", str(out_dir)]
        flags = case.get("flags", {})
        if "speaker" in flags:
            cmd += [f"--speaker-id={flags['speaker']}"]
        if "speaker_embedding_file" in flags:
            emb = tmp_dir / "embedding.npy"
            _write_embedding(emb, flags["speaker_embedding_file"])
            cmd += ["--speaker-embedding", str(emb)]
        if "speaker_audio" in flags:
            audio = tmp_dir / "reference.wav"
            if flags["speaker_audio"] == "file":
                _write_wav(audio)
            cmd += ["--reference-audio", str(audio)]
        if "speaker_encoder" in flags:
            # "exists": a file that is there (never loaded: the audio is
            # checked first); "missing": no file.
            encoder = (
                model
                if flags["speaker_encoder"] == "exists"
                else tmp_dir / "campplus.onnx"
            )
            cmd += ["--speaker-encoder-model", str(encoder)]
        for flag in CANONICAL_ONLY_FLAGS:
            if flag in flags:
                cmd += [f"--{flag.replace('_', '-')}={flags[flag]}"]
        stdin: bytes | None = None
        if case["entry"] == "text":
            cmd += [
                "--text",
                TEXT["text"],
                "--language",
                case.get("language", TEXT["language"]),
            ]
        elif "stdin_hex" in case:
            stdin = bytes.fromhex(case["stdin_hex"])
        else:
            stdin = (case["jsonl_text"] + "\n").encode("utf-8")
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                p for p in (str(SRC_PYTHON), os.environ.get("PYTHONPATH", "")) if p
            ),
            "PIPER_PLUS_DISABLE_CACHE": "1",
            "PIPER_PLUS_FEED_LOG": str(feed_log),
        }
        proc = subprocess.run(
            cmd,
            input=stdin,
            capture_output=True,
            env=env,
            cwd=tmp,
            timeout=300,
            check=False,
        )
        feeds = (
            [json.loads(x) for x in feed_log.read_text(encoding="utf-8").splitlines()]
            if feed_log.is_file()
            else []
        )
        wavs = sorted(p.name for p in out_dir.glob("*.wav")) if out_dir.is_dir() else []
    stderr = proc.stderr.decode("utf-8", errors="replace")
    lines = [x for x in stderr.splitlines() if x.startswith("piper-plus: ")]
    observed: dict = {
        "exit": proc.returncode,
        "inference_runs": len(feeds),
        "output_written": bool(wavs),
    }
    if proc.returncode != 0:
        observed["error_lines"] = lines
        observed["traceback"] = "Traceback (most recent call last)" in stderr
        m = _LINE.match(lines[-1]) if lines else None
        if m:
            observed["field"], observed["code"] = m.group(1), m.group(2)
            n = _JSONL_LINE.search(lines[-1])
            if n:
                observed["jsonl_line"] = int(n.group(1))
        else:
            tail = stderr.strip().splitlines()
            observed["last_line"] = tail[-1] if tail else ""
    elif feeds:
        observed["feed"] = {k: _describe(v) for k, v in sorted(feeds[0].items())}
    return observed


def _agrees(case: dict, observed: dict) -> bool:
    want = case["want"]
    if observed["exit"] != want["exit"]:
        return False
    if want["exit"] == 0:
        return observed["inference_runs"] >= 1 and observed["output_written"]
    if observed.get("traceback") or len(observed.get("error_lines", [])) != 1:
        return False
    if (observed.get("field"), observed.get("code")) != (want["field"], want["code"]):
        return False
    if "detail" in want and not observed["error_lines"][-1].startswith(
        f"piper-plus: config: {want['code']} {want['detail']} ["
    ):
        return False
    if observed["output_written"]:
        return False
    if "jsonl_line" in want and observed.get("jsonl_line") != want["jsonl_line"]:
        return False
    runs_before = case["want"]["field"] not in MODEL_FIELDS
    return observed["inference_runs"] == 0 if runs_before else True


def _expect(case: dict, observed: dict | None) -> dict:
    """The fixture's expect from the canonical (or the contract when pending)."""
    want = case["want"]
    if want["exit"] == 0:
        expect = {"exit": 0, "inference": True, "output_written": True}
        if observed is not None and "feed" in observed:
            expect["feed"] = observed["feed"]
        return expect
    field, code = want["field"], want["code"]
    if observed is not None and "code" in observed:
        field, code = observed["field"], observed["code"]
    expect = {
        "exit": 1,
        "field": field,
        "code": code,
        "line_prefix": f"piper-plus: {field}: {code}",
        "stderr_error_lines": 1,
        "inference": field in MODEL_FIELDS,
        "output_written": False,
    }
    if "detail" in want:
        # B-7 [config_file.wrong_dtype]: the keypath, the JSON type and the
        # expected type are part of the line; " [<config path>]" follows.
        expect["keypath"] = want["keypath"]
        expect["line_prefix"] += " " + want["detail"]
    if "expect_any" in case:
        expect["expect_any"] = {
            "runtimes": case["expect_any"]["runtimes"],
            "line_prefixes": [
                f"piper-plus: {field}: {c}" for c in case["expect_any"]["codes"]
            ],
        }
    if "quiet_stderr_lines" in case:
        expect["quiet_stderr_lines"] = case["quiet_stderr_lines"]
    if field == "jsonl":
        # [jsonl]: the line number is part of the contract for the line's
        # own errors (the physical stdin line, blank lines counted).
        expect["jsonl_line"] = (
            observed["jsonl_line"]
            if observed is not None and "jsonl_line" in observed
            else want["jsonl_line"]
        )
    return expect


def _derived_expect(base: dict, kind: str) -> dict:
    if base["exit"] == 0:
        out = {"exit": 0}
        if "feed" in base:
            out["feed"] = base["feed"]
        return out
    out = {
        "field": base["field"],
        "code": base["code"],
        "line_prefix": base["line_prefix"],
    }
    if "keypath" in base:
        out["keypath"] = base["keypath"]
    if kind == "http":
        out["status"] = HTTP_STATUS[
            "model" if base["field"] in MODEL_FIELDS else "input"
        ]
        out["body_error"] = "the one line"
    return out


def build(observed: dict[str, dict], provisional: bool) -> tuple[dict, list[str]]:
    pending: list[str] = []
    cases = []
    for case in CASES:
        obs = observed.get(case["id"])
        agrees = obs is not None and _agrees(case, obs)
        if not agrees:
            pending.append(case["id"])
        entry = {
            "id": case["id"],
            "rule": case["rule"],
            "model": case["model"],
            "entry": case["entry"],
        }
        if case["entry"] == "jsonl" and "jsonl_text" in case:
            entry["jsonl_text"] = case["jsonl_text"]
        else:
            entry["text"] = TEXT["text"]
            entry["language"] = case.get("language", TEXT["language"])
        if "stdin_hex" in case:
            entry["stdin_hex"] = case["stdin_hex"]
        for key in (
            "flags",
            "config_set",
            "config_text",
            "config",
            "config_drop",
            "model_file",
        ):
            if key in case:
                entry[key] = case[key]
        entry["applies_to"] = case["applies_to"]
        if "not_applies" in case:
            entry["not_applies"] = case["not_applies"]
        if "note" in case:
            entry["note"] = case["note"]
        entry["expect"] = _expect(case, obs if agrees else None)
        cases.append(entry)
    by_id = {c["id"]: c["expect"] for c in cases}
    api = []
    for case in API_CASES:
        api.append(
            {
                **{k: v for k, v in case.items() if k != "derived_from"},
                "derived_from": case["derived_from"],
                "expect": _derived_expect(by_id[case["derived_from"]], "api"),
            }
        )
    http = []
    for case in HTTP_CASES:
        http.append(
            {
                **{k: v for k, v in case.items() if k != "derived_from"},
                "derived_from": case["derived_from"],
                "expect": _derived_expect(by_id[case["derived_from"]], "http"),
            }
        )
    payload = {
        "schema_version": 1,
        "description": (
            "Invalid inputs that every runtime refuses before inference, and the "
            "neighbouring inputs that still synthesize. A CLI case runs "
            "<model>.onnx with <model>.onnx.json (or config_text written to a "
            "file and passed as --config; config_set: the [keypath, raw JSON "
            "text] pairs config_text was made from, the model's config with "
            'each value put in place; config "directory": --config names '
            'a directory; config "absent": the model alone in a directory, '
            'no config.json beside it and no --config; config "nonexistent": --config '
            "names a path with no file; config_drop: keys removed from the "
            'config; model_file "not-onnx" / "nonexistent": --model is a text '
            "file / a path with no file) on the JSONL line jsonl_text (or the "
            "bytes of stdin_hex as the whole stdin) "
            "(entry jsonl) or on --text text --language language (entry text), "
            "with the abstract flags of `flags` spelled as flag_names gives "
            "them. expect for an error: exit 1, exactly stderr_error_lines line "
            "on stderr that starts with line_prefix (expect_any lists other "
            "accepted prefixes for the runtimes it names; a config "
            "wrong-dtype / out-of-range prefix holds the keypath, the JSON "
            "type and the expected type, and the line goes on with "
            "' [<config path>]'), no inference "
            "(inference false; true only for the model's output errors, which "
            "are found after the session runs), no audio written (an existing "
            "file is left as it was). quiet_stderr_lines: with --quiet the "
            "error line is the whole stderr. expect for a success: exit 0, the "
            "conditioning inputs fed as `feed` (cases.json form). api_cases and "
            "http_cases take expect from the CLI case derived_from."
        ),
        "spec": [
            "docs/spec/onnx-io-signature.toml [runtime_feed.invalid_input]",
            "docs/spec/inference-input-contract.toml",
            "docs/spec/cli-flag-contract.toml [speaker_resolution]",
        ],
        "generator": "tests/fixtures/onnx_io_kinds/build_invalid_input_cases.py",
        "source": "python -m piper_train.infer_onnx (main), one child process per case",
        "phoneme_ids": PHONEME_IDS,
        "embedding_files": {
            "width": WIDTH,
            "format": "npy float32",
            "caller": "1/sqrt(192) in every element (cases.json caller_embedding)",
            "alternate": "-1/sqrt(192) in every element",
        },
        "flag_names": FLAG_NAMES,
        "runtimes": RUNTIMES,
        "http_status": {
            "input_error": HTTP_STATUS["input"],
            "model_error": HTTP_STATUS["model"],
        },
        "cases": cases,
        "api_cases": api,
        "http_cases": http,
    }
    if provisional and pending:
        payload["pending_canonical"] = pending
    return payload, pending


def observe_all(jobs: int) -> dict[str, dict]:
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(run_canonical, CASES))
    return {case["id"]: obs for case, obs in zip(CASES, results, strict=True)}


def _report(observed: dict[str, dict]) -> None:
    for case in CASES:
        obs = observed[case["id"]]
        mark = "ok  " if _agrees(case, obs) else "DIFF"
        want = case["want"]
        want_s = "exit 0" if want["exit"] == 0 else f"{want['field']}: {want['code']}"
        if obs["exit"] == 0:
            got = f"exit 0 runs={obs['inference_runs']} wav={obs['output_written']}"
        elif "code" in obs:
            got = f"exit {obs['exit']} {obs['field']}: {obs['code']} lines={len(obs['error_lines'])} runs={obs['inference_runs']}"
        else:
            tb = " TB" if obs.get("traceback") else ""
            got = f"exit {obs['exit']}{tb} {obs.get('last_line', '')[:110]}"
        print(f"{mark} {case['id']:36} want {want_s:38} got {got}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the file differs")
    parser.add_argument(
        "--report",
        action="store_true",
        help="print canonical vs contract, write nothing",
    )
    parser.add_argument(
        "--provisional",
        action="store_true",
        help="write the contract's value where the canonical disagrees (drafting only)",
    )
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    observed = observe_all(args.jobs)
    if args.report:
        _report(observed)
        return 0
    payload, pending = build(observed, args.provisional)
    if pending and not args.provisional:
        _report(observed)
        print(
            f"\nthe canonical disagrees with the contract on {len(pending)} case(s): "
            + ", ".join(pending),
            file=sys.stderr,
        )
        return 1
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if args.check:
        current = OUT.read_text(encoding="utf-8") if OUT.is_file() else ""
        if current != text:
            print(f"{OUT.relative_to(REPO)} is stale; rerun {Path(__file__).name}")
            return 1
        print(f"{OUT.relative_to(REPO)}: OK")
        return 0
    OUT.write_text(text, encoding="utf-8")
    print(
        f"wrote {OUT.relative_to(REPO)}"
        + (f" ({len(pending)} pending)" if pending else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
