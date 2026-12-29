"""``piper_train.preprocess`` with relative ``--input-dir`` / ``--output-dir`` /
``--cache-dir``.

Training (``PiperDataset.load_utterance``) resolves a relative path in
``dataset.jsonl`` against the directory of ``dataset.jsonl``. preprocess used
to write the cache paths relative to its working directory instead (for
``--output-dir out``: ``out/cache/22050/<id>.pt``), so training looked for
``out/out/cache/...`` and dropped every utterance. preprocess now writes
absolute paths.

preprocess runs in a subprocess whose working directory is the temporary
directory, so the relative arguments are really relative; the dataset is then
read from the test process, whose working directory is elsewhere.
"""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import wave
from pathlib import Path

import pytest


pytest.importorskip("pyopenjtalk", reason="pyopenjtalk required for preprocess")
pytest.importorskip("torch", reason="torch required to import preprocess")

from piper_train.vits.dataset import PiperDataset  # noqa: E402


RUN_TIMEOUT_SECONDS = int(os.environ.get("PREPROCESS_TEST_TIMEOUT", "120"))

TEXTS = [
    "Hello world, this is a test.",
    "Where are you going?",
]


def _write_sine_wav(path: Path, seconds: float = 0.6, rate: int = 22050) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = b"".join(
        struct.pack("<h", int(8000 * math.sin(2 * math.pi * 220 * n / rate)))
        for n in range(int(seconds * rate))
    )
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(frames)


def _write_dataset(in_dir: Path) -> None:
    in_dir.mkdir(parents=True, exist_ok=True)
    (in_dir / "metadata.csv").write_text(
        "".join(f"utt{i:02d}|{t}\n" for i, t in enumerate(TEXTS)), encoding="utf-8"
    )
    for i in range(len(TEXTS)):
        _write_sine_wav(in_dir / "wavs" / f"utt{i:02d}.wav")


def _run_preprocess(cwd: Path, *extra: str) -> None:
    cmd = [
        sys.executable,
        "-m",
        "piper_train.preprocess",
        "--input-dir",
        "in",
        "--output-dir",
        "out",
        "--language",
        "en",
        "--sample-rate",
        "22050",
        "--dataset-format",
        "ljspeech",
        "--max-workers",
        "1",
        "--single-speaker",
        *extra,
    ]
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=RUN_TIMEOUT_SECONDS,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]


def _rows(dataset_path: Path) -> list[dict]:
    return [json.loads(line) for line in dataset_path.read_text("utf-8").splitlines()]


def _assert_training_finds_caches(dataset_path: Path) -> list:
    """Every row loads in training and its cache files exist."""
    assert Path.cwd().resolve() != dataset_path.parent.parent.resolve()
    utts = list(PiperDataset.load_dataset(dataset_path))
    assert len(utts) == len(TEXTS)
    for utt in utts:
        assert PiperDataset._validate_cache_files(utt), (
            utt.audio_norm_path,
            utt.audio_spec_path,
        )
    return utts


@pytest.mark.integration
def test_relative_output_dir_paths_resolve_in_training(tmp_path):
    _write_dataset(tmp_path / "in")
    _run_preprocess(tmp_path)

    dataset_path = tmp_path / "out" / "dataset.jsonl"
    _assert_training_finds_caches(dataset_path)
    for row in _rows(dataset_path):
        for key in ("audio_path", "audio_norm_path", "audio_spec_path"):
            assert Path(row[key]).is_absolute(), (key, row[key])
            assert Path(row[key]).is_file(), (key, row[key])


@pytest.mark.integration
def test_relative_cache_dir_paths_resolve_in_training(tmp_path):
    _write_dataset(tmp_path / "in")
    _run_preprocess(tmp_path, "--cache-dir", "shared-cache")

    dataset_path = tmp_path / "out" / "dataset.jsonl"
    _assert_training_finds_caches(dataset_path)
    for row in _rows(dataset_path):
        norm_path = Path(row["audio_norm_path"])
        assert norm_path.is_absolute(), row["audio_norm_path"]
        assert norm_path.parent.resolve() == (tmp_path / "shared-cache").resolve()


@pytest.mark.integration
def test_relative_output_dir_f0_path_resolves_in_training(tmp_path):
    pytest.importorskip("pyworld", reason="pyworld required for --extract-f0")
    _write_dataset(tmp_path / "in")
    _run_preprocess(tmp_path, "--extract-f0")

    dataset_path = tmp_path / "out" / "dataset.jsonl"
    for utt in _assert_training_finds_caches(dataset_path):
        assert utt.f0_path is not None
        assert utt.f0_path.is_file(), utt.f0_path
    for row in _rows(dataset_path):
        assert Path(row["f0_path"]).is_absolute(), row["f0_path"]
