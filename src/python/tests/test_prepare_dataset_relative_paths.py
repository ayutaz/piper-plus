"""Relative paths in ``prepare_multilingual_dataset`` / ``prepare_bilingual_dataset``.

Training (``PiperDataset.load_utterance``) resolves a relative path in
``dataset.jsonl`` against the directory of ``dataset.jsonl``. Both tools used
to break that rule in two ways:

* a relative ``--output-dir`` produced cache paths relative to the working
  directory (``out/cache/22050/<id>.pt``), so training looked for
  ``out/out/cache/...``;
* entries copied from an existing dataset kept its relative paths, which were
  checked against the working directory and written unchanged into a dataset
  in another directory.

The tools now write absolute paths. A relative path in the source dataset is
resolved against the source ``dataset.jsonl`` first (the training rule) and
against the working directory second (older preprocess output).

Every test runs ``main`` (the CLI entry) or the loader it calls with the
working directory set to a temporary directory, then reads the written
dataset from another directory with ``PiperDataset.load_dataset``.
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

from piper_train.tools import (  # noqa: E402  # noqa: E402
    prepare_bilingual_dataset as bilingual,
    prepare_multilingual_dataset as multilingual,
)
from piper_train.vits.dataset import PiperDataset  # noqa: E402


pytestmark = pytest.mark.unit

CACHE_KEYS = ("audio_norm_path", "audio_spec_path")
OPTIONAL_KEYS = ("f0_path", "speaker_embedding_path")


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


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")


def _write_source_dataset(
    dataset_dir: Path, prefix: str, *, language_id: int = 0, count: int = 2
) -> None:
    """Write ``dataset_dir/dataset.jsonl`` whose paths start with ``prefix``.

    ``prefix`` is the path from the directory the paths are relative to (the
    dataset directory or the working directory) to ``dataset_dir``. The files
    the paths name exist.
    """
    dataset_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for i in range(count):
        rel = {
            "audio_norm_path": f"cache/22050/u{i}.pt",
            "audio_spec_path": f"cache/22050/u{i}.spec.pt",
            "f0_path": f"f0/u{i}.f0.pt",
            "speaker_embedding_path": f"spk/u{i}.npy",
            "audio_path": f"wavs/u{i}.wav",
        }
        for value in rel.values():
            _touch(dataset_dir / value)
        lines.append(
            json.dumps(
                {
                    "text": f"t{i}",
                    "speaker": "spk_a",
                    "speaker_id": 0,
                    "language_id": language_id,
                    "phoneme_ids": [1, 0, 8, 0, 2],
                    "prosody_features": [None] * 5,
                    **{k: f"{prefix}{v}" for k, v in rel.items()},
                }
            )
        )
    (dataset_dir / "dataset.jsonl").write_text("\n".join(lines) + "\n", "utf-8")


def _load_written(dataset_path: Path) -> list:
    utts = list(PiperDataset.load_dataset(dataset_path))
    assert utts, f"no utterance loaded from {dataset_path}"
    return utts


def _assert_trainable(dataset_path: Path, *, optional: bool = False) -> None:
    """Every utterance's files are found the way training finds them, and the
    source wav (``audio_path``) is written as an absolute path that exists."""
    utts = _load_written(dataset_path)
    for utt in utts:
        assert PiperDataset._validate_cache_files(utt), utt
        if optional:
            assert utt.f0_path is not None and utt.f0_path.is_file(), utt
            assert utt.speaker_embedding_path is not None, utt
            assert utt.speaker_embedding_path.is_file(), utt
    for line in dataset_path.read_text("utf-8").splitlines():
        entry = json.loads(line)
        keys = CACHE_KEYS + (OPTIONAL_KEYS if optional else ())
        for key in keys:
            if entry.get(key):
                assert Path(entry[key]).is_absolute(), (key, entry[key])
        audio_path = Path(entry["audio_path"])
        assert audio_path.is_absolute() and audio_path.is_file(), entry


def _run_main(module, monkeypatch, argv: list[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["prog", *argv])
    module.main()


class _FakeEnPhonemizer:
    def __init__(self, *_args, **_kwargs):
        pass

    def phonemize_with_prosody(self, _text):
        return ["a"], [None]


def _write_en_source(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One English LJSpeech-style utterance.

    prepare_bilingual_dataset stops when an EN source loads no utterance, so the
    JA-path tests give it one real utterance (its audio is cached for real; only
    the phonemizer is faked).
    """
    _write_sine_wav(root / "wavs" / "100_a.wav")
    (root / "metadata.csv").write_text("100_a|Hi.|Hi.\n", "utf-8")
    monkeypatch.setattr(bilingual, "MultilingualPhonemizer", _FakeEnPhonemizer)


# ---------------------------------------------------------------------------
# prepare_multilingual_dataset
# ---------------------------------------------------------------------------


def _write_cml_tts(base: Path) -> None:
    base.mkdir(parents=True, exist_ok=True)
    rows = ["wav_filename|a|transcript|b|c|d|e|client_id"]
    for i, text in enumerate(["hola mundo", "buenos dias"]):
        _write_sine_wav(base / "wavs" / f"es{i}.wav")
        rows.append(f"wavs/es{i}.wav|0|{text}|x|0|1|2|spk{i}")
    (base / "train.csv").write_text("\n".join(rows) + "\n", "utf-8")


@pytest.mark.parametrize(
    "prefix",
    [
        pytest.param("", id="dataset-relative"),
        pytest.param("src/", id="cwd-relative-legacy"),
    ],
)
def test_multilingual_main_copies_ja_en_paths_resolvable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    _write_source_dataset(tmp_path / "src", prefix)
    monkeypatch.chdir(tmp_path)

    _run_main(
        multilingual,
        monkeypatch,
        ["--ja-en-dataset", "src/dataset.jsonl", "--output-dir", "out"],
    )

    _assert_trainable(tmp_path / "out" / "dataset.jsonl", optional=True)


def test_multilingual_main_relative_output_dir_writes_absolute_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("soxr")
    _write_source_dataset(tmp_path / "src", "")
    _write_cml_tts(tmp_path / "es")
    monkeypatch.chdir(tmp_path)

    _run_main(
        multilingual,
        monkeypatch,
        [
            "--ja-en-dataset",
            "src/dataset.jsonl",
            "--es-cml-tts",
            "es",
            "--output-dir",
            "out",
            "--workers",
            "1",
        ],
    )

    dataset_path = tmp_path / "out" / "dataset.jsonl"
    utts = _load_written(dataset_path)
    assert sum(1 for u in utts if u.language_id == 3) == 2
    _assert_trainable(dataset_path)


def test_multilingual_loader_skips_entry_missing_everywhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_source_dataset(tmp_path / "src", "")
    (tmp_path / "src" / "cache" / "22050" / "u1.spec.pt").unlink()
    monkeypatch.chdir(tmp_path)

    utts, _, _ = multilingual.load_ja_en_dataset(Path("src/dataset.jsonl"))

    assert [u["text"] for u in utts] == ["t0"]


def test_multilingual_loader_keeps_entry_with_missing_f0_dataset_relative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing F0 cache does not drop the utterance (F0 is opt-in); its path
    is written where training would have looked for it, made absolute."""
    _write_source_dataset(tmp_path / "src", "", count=1)
    (tmp_path / "src" / "f0" / "u0.f0.pt").unlink()
    monkeypatch.chdir(tmp_path)

    utts, _, _ = multilingual.load_ja_en_dataset(Path("src/dataset.jsonl"))

    assert len(utts) == 1
    assert utts[0]["f0_path"] == str(tmp_path / "src" / "f0" / "u0.f0.pt")


# ---------------------------------------------------------------------------
# prepare_bilingual_dataset
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prefix",
    [
        pytest.param("", id="dataset-relative"),
        pytest.param("src/", id="cwd-relative-legacy"),
    ],
)
def test_bilingual_main_copies_bilingual_ja_paths_resolvable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    _write_source_dataset(tmp_path / "src", prefix)
    _write_en_source(tmp_path / "libritts", monkeypatch)
    monkeypatch.chdir(tmp_path)

    _run_main(
        bilingual,
        monkeypatch,
        [
            "--ja-dataset",
            "src/dataset.jsonl",
            "--ja-already-bilingual",
            "--en-libritts",
            "libritts",
            "--output-dir",
            "out",
        ],
    )

    dataset_path = tmp_path / "out" / "dataset.jsonl"
    _assert_trainable(dataset_path)
    ja_entries = [
        json.loads(line)
        for line in dataset_path.read_text("utf-8").splitlines()
        if json.loads(line).get("f0_path")  # the EN utterance has no F0
    ]
    assert len(ja_entries) == 2  # both source utterances
    for entry in ja_entries:
        f0_path = entry["f0_path"]
        assert Path(f0_path).is_absolute() and Path(f0_path).is_file(), f0_path


@pytest.mark.parametrize(
    "prefix",
    [
        pytest.param("", id="dataset-relative"),
        pytest.param("src/", id="cwd-relative-legacy"),
    ],
)
def test_bilingual_main_finds_relative_ja_wav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    """The JA path without ``--ja-already-bilingual`` reads the source wavs.
    A relative ``audio_path`` is looked up next to the source dataset.jsonl
    first and in the working directory second, like the copied caches."""
    ja_map = bilingual.get_japanese_id_map()
    ids = [ja_map["^"][0], ja_map["a"][0], ja_map["i"][0], ja_map["$"][0]]
    _write_sine_wav(tmp_path / "src" / "wavs" / "ja0.wav")
    (tmp_path / "src" / "dataset.jsonl").write_text(
        json.dumps(
            {
                "text": "あい",
                "audio_path": f"{prefix}wavs/ja0.wav",
                "speaker": "ja_a",
                "phoneme_ids": ids,
                "prosody_features": [None] * len(ids),
            }
        )
        + "\n",
        "utf-8",
    )
    _write_en_source(tmp_path / "libritts", monkeypatch)
    monkeypatch.chdir(tmp_path)

    _run_main(
        bilingual,
        monkeypatch,
        [
            "--ja-dataset",
            "src/dataset.jsonl",
            "--en-libritts",
            "libritts",
            "--output-dir",
            "out",
        ],
    )

    dataset_path = tmp_path / "out" / "dataset.jsonl"
    assert len(_load_written(dataset_path)) == 2  # 1 JA + 1 EN
    _assert_trainable(dataset_path)


def test_bilingual_main_relative_output_dir_writes_absolute_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ja_map = bilingual.get_japanese_id_map()
    ids = [ja_map["^"][0], ja_map["a"][0], ja_map["i"][0], ja_map["$"][0]]
    wav = tmp_path / "wavs" / "ja0.wav"
    _write_sine_wav(wav)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "dataset.jsonl").write_text(
        json.dumps(
            {
                "text": "あい",
                "audio_path": str(wav),
                "speaker": "ja_a",
                "phoneme_ids": ids,
                "prosody_features": [None] * len(ids),
            }
        )
        + "\n",
        "utf-8",
    )
    _write_en_source(tmp_path / "libritts", monkeypatch)
    monkeypatch.chdir(tmp_path)

    _run_main(
        bilingual,
        monkeypatch,
        [
            "--ja-dataset",
            "src/dataset.jsonl",
            "--en-libritts",
            "libritts",
            "--output-dir",
            "out",
        ],
    )

    dataset_path = tmp_path / "out" / "dataset.jsonl"
    assert len(_load_written(dataset_path)) == 2  # 1 JA + 1 EN
    _assert_trainable(dataset_path)
