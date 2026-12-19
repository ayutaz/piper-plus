"""C++ CLI end-to-end check for JSONL ``prosody_features`` (Issue #1086).

``docs/spec/inference-input-contract.toml`` ``[prosody_features.jsonl]``:
the three lines of ``tests/fixtures/audio-corpus/parity/prosody_phoneme_ids.jsonl``
(object form, array form, object/array/null mixed) carry the same rows, so
with noise 0 the C++ CLI must write byte-identical audio for each of them,
and audio different from the same ``phoneme_ids`` without prosody
(``test/models/multilingual-test-medium.onnx`` declares the input). An
invalid line must stop the CLI with the contract's error code.

The parser itself is covered case by case in
``src/cpp/tests/test_jsonl_prosody_contract.cpp`` (``jsonl_prosody_cases.json``).

Skipped when the CLI has not been built (``cmake --build build --target piper``),
unless ``PIPER_PLUS_REQUIRE_CPP_CLI=1`` (the C++ CI job sets it, with
``PIPER_PLUS_CPP_CLI`` naming the binary): then a missing binary fails.
"""

from __future__ import annotations

import json
import os
import subprocess
import wave
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
# The CMake target is `piper`; its OUTPUT_NAME is `piper-plus`.
BIN_CANDIDATES = [
    REPO_ROOT / "build" / "piper-plus",
    REPO_ROOT / "build" / "piper",
]
_EXPLICIT_BIN = os.environ.get("PIPER_PLUS_CPP_CLI")
if _EXPLICIT_BIN:
    BIN = Path(_EXPLICIT_BIN)
    if not BIN.is_absolute():
        BIN = REPO_ROOT / BIN
else:
    BIN = next((p for p in BIN_CANDIDATES if p.is_file()), BIN_CANDIDATES[0])
MODEL = REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx"
CONFIG = REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx.json"
FIXTURE = (
    REPO_ROOT
    / "tests"
    / "fixtures"
    / "audio-corpus"
    / "parity"
    / "prosody_phoneme_ids.jsonl"
)

if os.environ.get("PIPER_PLUS_REQUIRE_CPP_CLI") == "1" and (
    not BIN.is_file() or not MODEL.exists()
):
    raise FileNotFoundError(
        f"PIPER_PLUS_REQUIRE_CPP_CLI=1 but {BIN} or {MODEL} is missing"
    )

pytestmark = pytest.mark.skipif(
    not BIN.is_file() or not MODEL.exists(),
    reason="build/piper-plus or the test model not found — "
    "run `cmake --build build --target piper` first",
)

# Deterministic synthesis: noise off, unit length scale.
DETERMINISTIC = [
    "--noise_scale",
    "0",
    "--noise_w",
    "0",
    "--length_scale",
    "1",
]


def _run(lines: list[dict], tmp_path: Path) -> subprocess.CompletedProcess:
    stdin = "".join(json.dumps(entry) + "\n" for entry in lines)
    return subprocess.run(  # noqa: S603 — BIN / MODEL are trusted local paths
        [
            str(BIN),
            "--model",
            str(MODEL),
            "--config",
            str(CONFIG),
            "--json-input",
            "--output_file",
            str(tmp_path / "unused.wav"),
            *DETERMINISTIC,
        ],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def _frames(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wf:
        return wf.readframes(wf.getnframes())


def test_object_array_and_mixed_lines_give_identical_audio(tmp_path):
    entries = [
        json.loads(line)
        for line in FIXTURE.read_text("utf-8").splitlines()
        if line.strip()
    ]
    assert len(entries) == 3
    outputs = []
    for i, entry in enumerate(entries):
        out = tmp_path / f"prosody_{i}.wav"
        entry["output_file"] = str(out)
        outputs.append(out)

    plain_out = tmp_path / "no_prosody.wav"
    plain = {
        "phoneme_ids": entries[0]["phoneme_ids"],
        "language_id": entries[0]["language_id"],
        "output_file": str(plain_out),
    }

    proc = _run([*entries, plain], tmp_path)
    assert proc.returncode == 0, proc.stderr

    audio = [_frames(p) for p in outputs]
    assert audio[0], "empty audio"
    assert audio[0] == audio[1], "object form and array form differ"
    assert audio[0] == audio[2], "object form and the null-mixed line differ"
    assert audio[0] != _frames(plain_out), (
        "prosody_features had no effect (dropped before inference?)"
    )


@pytest.mark.parametrize(
    ("prosody", "code"),
    [
        ([[0, 0, 0]] * 11, "wrong-shape-time-dim"),
        ([[0, 0]] * 12, "wrong-shape-feature-dim"),
        (["0,0,0"] * 12, "invalid-element"),
        ({"a1": 0, "a2": 0, "a3": 0}, "not-a-list"),
    ],
)
def test_invalid_prosody_stops_with_error_code(tmp_path, prosody, code):
    entries = [json.loads(FIXTURE.read_text("utf-8").splitlines()[0])]
    out = tmp_path / "bad.wav"
    entries[0]["prosody_features"] = prosody
    entries[0]["output_file"] = str(out)
    proc = _run(entries, tmp_path)
    assert proc.returncode != 0
    assert f"piper-plus: prosody_features: {code}" in proc.stderr, proc.stderr
    assert not out.exists()
