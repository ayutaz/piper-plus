"""``piper_train.tools.cache_audio`` with a relative ``--cache-dir`` and
relative ``audio_path`` values.

Training (``PiperDataset.load_utterance``) resolves a relative path in
``dataset.jsonl`` against the directory of ``dataset.jsonl``. cache_audio used
to write ``audio_norm_path`` / ``audio_spec_path`` relative to its working
directory when ``--cache-dir`` was relative, so training could not find the
cache unless ``dataset.jsonl`` happened to sit in that working directory.
cache_audio now writes absolute paths.

It also used to read a relative ``audio_path`` against its working directory
only. It now reads it against the directory of ``dataset.jsonl`` first (the
rule training uses) and falls back to the working directory, which older
preprocess runs (``--skip-audio`` with a relative ``--input-dir``) wrote.

The tests run ``main`` (Stage 2 of the training guide) and
``batch_spectrograms.run`` (Stage 3) from a temporary working directory, then
read the dataset with ``PiperDataset`` from another working directory.
"""

from __future__ import annotations

import json
import math
import struct
import sys
import wave
from pathlib import Path

import pytest


pytest.importorskip("torch")
pytest.importorskip("soundfile")
pytest.importorskip("soxr")

from piper_train.tools import batch_spectrograms, cache_audio  # noqa: E402
from piper_train.vits.dataset import PiperDataset  # noqa: E402


pytestmark = [pytest.mark.unit, pytest.mark.training]

STEMS = ["utt00", "utt01"]


def _write_sine_wav(path: Path, seconds: float = 1.0, rate: int = 22050) -> None:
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


def _write_jsonl(path: Path, audio_paths: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for i, audio_path in enumerate(audio_paths):
            entry = {
                "audio_path": audio_path,
                "phoneme_ids": [1, 2, 3, 2],
                "speaker_id": 0,
                "text": f"utterance {i}",
            }
            f.write(json.dumps(entry) + "\n")


def _run_cache_audio(monkeypatch, dataset: str, cache_dir: str) -> None:
    argv = [
        "piper_train.tools.cache_audio",
        "--dataset",
        dataset,
        "--cache-dir",
        cache_dir,
        "--sample-rate",
        "22050",
        "--workers",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    cache_audio.main()


def _read_entries(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _assert_training_reads_cache(
    monkeypatch, tmp_path: Path, dataset_jsonl: Path, cache_dir: Path
) -> None:
    """The written cache paths are absolute, inside cache_dir, and readable
    by training from a working directory that is neither cwd nor the dataset."""
    entries = _read_entries(dataset_jsonl)
    assert len(entries) == len(STEMS)
    for entry in entries:
        for key in ("audio_norm_path", "audio_spec_path"):
            assert key in entry, entry
            path = Path(entry[key])
            assert path.is_absolute(), (key, entry[key])
            assert path.parent == cache_dir, (key, entry[key])
        assert Path(entry["audio_norm_path"]).is_file()

    # Stage 3 writes <id>.spec.pt next to each <id>.pt.
    batch_spectrograms.run(str(cache_dir), batch_size=8, device="cpu", io_workers=1)

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    utts = list(PiperDataset.load_dataset(dataset_jsonl.absolute()))
    assert len(utts) == len(STEMS)
    for utt in utts:
        assert PiperDataset._validate_cache_files(utt), (
            utt.audio_norm_path,
            utt.audio_spec_path,
        )


def test_relative_cache_dir_writes_absolute_paths(monkeypatch, tmp_path):
    """--cache-dir relative to cwd; dataset.jsonl in another directory."""
    for stem in STEMS:
        _write_sine_wav(tmp_path / "wavs" / f"{stem}.wav")
    dataset_jsonl = tmp_path / "data" / "dataset.jsonl"
    _write_jsonl(
        dataset_jsonl, [str(tmp_path / "wavs" / f"{stem}.wav") for stem in STEMS]
    )

    monkeypatch.chdir(tmp_path)
    _run_cache_audio(monkeypatch, "data/dataset.jsonl", "cache/22050")

    _assert_training_reads_cache(
        monkeypatch, tmp_path, dataset_jsonl, tmp_path / "cache" / "22050"
    )


def test_dataset_relative_audio_path(monkeypatch, tmp_path):
    """audio_path relative to dataset.jsonl (the rule training uses) is read
    even when cwd is elsewhere."""
    for stem in STEMS:
        _write_sine_wav(tmp_path / "data" / "wavs" / f"{stem}.wav")
    dataset_jsonl = tmp_path / "data" / "dataset.jsonl"
    _write_jsonl(dataset_jsonl, [f"wavs/{stem}.wav" for stem in STEMS])
    original_audio_paths = [e["audio_path"] for e in _read_entries(dataset_jsonl)]

    workdir = tmp_path / "work"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    _run_cache_audio(monkeypatch, "../data/dataset.jsonl", "cache/22050")

    # audio_path itself is left as written.
    assert [
        e["audio_path"] for e in _read_entries(dataset_jsonl)
    ] == original_audio_paths
    _assert_training_reads_cache(
        monkeypatch, tmp_path, dataset_jsonl, workdir / "cache" / "22050"
    )


def test_cwd_relative_audio_path_still_read(monkeypatch, tmp_path):
    """audio_path relative to cwd (written by older preprocess runs) is still
    read, and the cache id is the one the old code computed."""
    for stem in STEMS:
        _write_sine_wav(tmp_path / "wavs" / f"{stem}.wav")
    dataset_jsonl = tmp_path / "data" / "dataset.jsonl"
    _write_jsonl(dataset_jsonl, [f"wavs/{stem}.wav" for stem in STEMS])

    monkeypatch.chdir(tmp_path)
    _run_cache_audio(monkeypatch, str(dataset_jsonl), "cache/22050")

    cache_dir = tmp_path / "cache" / "22050"
    from hashlib import sha256  # noqa: PLC0415

    for entry in _read_entries(dataset_jsonl):
        expected_id = sha256(
            str((tmp_path / entry["audio_path"]).absolute()).encode()
        ).hexdigest()
        assert Path(entry["audio_norm_path"]) == cache_dir / f"{expected_id}.pt"
        assert Path(entry["audio_spec_path"]) == cache_dir / f"{expected_id}.spec.pt"
    _assert_training_reads_cache(monkeypatch, tmp_path, dataset_jsonl, cache_dir)
