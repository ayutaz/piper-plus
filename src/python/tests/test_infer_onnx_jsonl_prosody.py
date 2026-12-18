"""JSONL ``prosody_features`` in ``piper_train.infer_onnx`` (Issue #1086).

Spec: ``docs/spec/inference-input-contract.toml`` ``[prosody_features.jsonl]``.
Each element may be an object ``{"a1","a2","a3"}``, an array ``[a1, a2, a3]``
or ``null``; errors carry the contract code. The parser cases come from the
shared fixture ``tests/fixtures/phoneme_input/jsonl_prosody_cases.json`` and
the end-to-end run feeds
``tests/fixtures/audio-corpus/parity/prosody_phoneme_ids.jsonl``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path

import pytest

from piper_train.infer_onnx import parse_jsonl_prosody_features


REPO_ROOT = Path(__file__).resolve().parents[3]
PROSODY_CASES = (
    REPO_ROOT / "tests" / "fixtures" / "phoneme_input" / ("jsonl_prosody_cases.json")
)
PROSODY_JSONL = (
    REPO_ROOT
    / "tests"
    / "fixtures"
    / "audio-corpus"
    / "parity"
    / ("prosody_phoneme_ids.jsonl")
)
MODEL = REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx"
CONFIG = REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx.json"


def _cases() -> dict:
    return json.loads(PROSODY_CASES.read_text(encoding="utf-8"))


def _names(kind: str) -> list[str]:
    return [case["name"] for case in _cases()[kind]]


def _case(kind: str, name: str) -> dict:
    return next(c for c in _cases()[kind] if c["name"] == name)


@pytest.mark.unit
class TestParseJsonlProsodyFeatures:
    @pytest.mark.parametrize("name", _names("valid"))
    def test_valid_case(self, name):
        case = _case("valid", name)
        rows = parse_jsonl_prosody_features(json.loads(case["line"]))
        assert rows == case["expected"]

    @pytest.mark.parametrize("name", _names("invalid"))
    def test_invalid_case(self, name):
        case = _case("invalid", name)
        with pytest.raises(ValueError) as excinfo:
            parse_jsonl_prosody_features(json.loads(case["line"]))
        message = str(excinfo.value)
        assert case["error_code"] in message
        assert message.startswith("piper-plus: prosody_features: ")

    def test_text_mode_dicts_with_none(self):
        """The --text path builds dicts with None for special tokens."""
        utt = {
            "phoneme_ids": [1, 10, 2],
            "prosody_features": [None, {"a1": -2, "a2": 1, "a3": 5}, None],
        }
        assert parse_jsonl_prosody_features(utt) == [
            [0, 0, 0],
            [-2, 1, 5],
            [0, 0, 0],
        ]

    def test_bool_is_not_an_integer(self):
        utt = {"phoneme_ids": [1, 2], "prosody_features": [[0, 0, 0], [0, False, 0]]}
        with pytest.raises(ValueError, match="invalid-element"):
            parse_jsonl_prosody_features(utt)


def _run_infer(out_dir: Path, stdin_text: str) -> subprocess.CompletedProcess:
    return subprocess.run(  # noqa: S603 — sys.executable / args are trusted
        [
            sys.executable,
            "-m",
            "piper_train.infer_onnx",
            "--model",
            str(MODEL),
            "--config",
            str(CONFIG),
            "--output-dir",
            str(out_dir),
            "--noise-scale",
            "0",
            "--noise-scale-w",
            "0",
            "--length-scale",
            "1",
        ],
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env={"CUDA_VISIBLE_DEVICES": "", **__import__("os").environ},
    )


@pytest.mark.integration
@pytest.mark.requires_model
@pytest.mark.skipif(not MODEL.exists(), reason=f"test model not at {MODEL}")
def test_jsonl_prosody_audio_end_to_end(tmp_path):
    """Three forms decode to the same rows -> identical audio, != no prosody."""
    lines = PROSODY_JSONL.read_text(encoding="utf-8").splitlines()
    plain = json.loads(lines[0])
    del plain["prosody_features"]
    out_dir = tmp_path / "out"
    proc = _run_infer(out_dir, "\n".join([*lines, json.dumps(plain)]) + "\n")
    assert proc.returncode == 0, proc.stderr

    def frames(index: int) -> bytes:
        with wave.open(str(out_dir / f"{index}.wav"), "rb") as wf:
            return wf.readframes(wf.getnframes())

    audio = [frames(i) for i in range(4)]
    assert audio[0], "prosody audio must not be empty"
    assert audio[0] == audio[1] == audio[2]
    assert audio[0] != audio[3]


@pytest.mark.integration
@pytest.mark.requires_model
@pytest.mark.skipif(not MODEL.exists(), reason=f"test model not at {MODEL}")
def test_jsonl_prosody_error_has_code(tmp_path):
    line = _case("invalid", "array_too_short")["line"]
    proc = _run_infer(tmp_path / "out", line + "\n")
    assert proc.returncode != 0
    assert "wrong-shape-feature-dim" in proc.stderr
