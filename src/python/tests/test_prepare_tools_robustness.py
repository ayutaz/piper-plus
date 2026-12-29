"""Dataset preparation tools: empty sources, ignored flags and in-place writes.

Each test goes through the tool's ``main`` (the CLI entry point):

- prepare_bilingual_dataset: ``--en-input-dir`` that yields no utterance.
- prepare_multilingual_dataset: no JA+EN utterance and no new language.
- extract_speaker_embedding: ``--per-utterance`` with ``--output-dir``, and
  ``--workers`` in the per-speaker mode.
- cache_audio: a crash while rewriting dataset.jsonl keeps the original.
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from unittest import mock

import pytest


pytest.importorskip("torch")
pytest.importorskip("torchaudio")
pytest.importorskip("soundfile")

import numpy as np  # noqa: E402
import torch  # noqa: E402


pytestmark = [pytest.mark.unit, pytest.mark.training]


def _write_lines(path: Path, entries: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# prepare_bilingual_dataset / prepare_multilingual_dataset: empty sources
# ---------------------------------------------------------------------------


class TestPrepareBilingualEmptyEnglish:
    # header: metadata.csv はヘッダーだけ (旧コードは process_en_dataset の中で
    # IndexError)。missing: metadata.csv が無い (旧コードは main の max() で
    # ValueError)。
    @pytest.mark.parametrize("flag", ["--en-input-dir", "--en-libritts"])
    @pytest.mark.parametrize("metadata", ["header", "missing"])
    def test_empty_en_source_is_a_clear_error(
        self, monkeypatch, tmp_path, capsys, flag, metadata
    ):
        from piper_train.tools import prepare_bilingual_dataset as pbd  # noqa: PLC0415

        ja = tmp_path / "ja.jsonl"
        ja.write_text("", encoding="utf-8")
        en = tmp_path / "en"
        (en / "wavs").mkdir(parents=True)
        if metadata == "header":
            (en / "metadata.csv").write_text("file|text\n", encoding="utf-8")
        out = tmp_path / "out"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prepare_bilingual_dataset",
                "--ja-dataset",
                str(ja),
                flag,
                str(en),
                "--output-dir",
                str(out),
            ],
        )

        with pytest.raises(SystemExit) as excinfo:
            pbd.main()

        assert excinfo.value.code == 2
        err = capsys.readouterr().err
        assert flag in err
        assert str(en) in err
        assert "no EN utterances" in err
        assert not (out / "dataset.jsonl").exists()


class TestPrepareMultilingualEmpty:
    def test_no_utterance_at_all_is_a_clear_error(self, monkeypatch, tmp_path, capsys):
        from piper_train.tools import (  # noqa: PLC0415
            prepare_multilingual_dataset as pmd,
        )

        ja_en = tmp_path / "ja_en.jsonl"
        ja_en.write_text("", encoding="utf-8")
        out = tmp_path / "out"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prepare_multilingual_dataset",
                "--ja-en-dataset",
                str(ja_en),
                "--output-dir",
                str(out),
                "--workers",
                "1",
            ],
        )

        with pytest.raises(SystemExit) as excinfo:
            pmd.main()

        assert excinfo.value.code == 2
        err = capsys.readouterr().err
        assert str(ja_en) in err
        assert "no utterance" in err
        assert "no new language was given" in err
        assert not (out / "dataset.jsonl").exists()
        assert not (out / "config.json").exists()


# ---------------------------------------------------------------------------
# extract_speaker_embedding
# ---------------------------------------------------------------------------


def _write_tiny_encoder(path: Path) -> Path:
    """CAM++ の代わりの小さな ONNX: fbank [1, T, 80] を時間方向に平均して [1, 80]。"""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper  # noqa: PLC0415

    node = helper.make_node(
        "ReduceMean", ["feats"], ["embedding"], axes=[1], keepdims=0
    )
    graph = helper.make_graph(
        [node],
        "tiny_encoder",
        [helper.make_tensor_value_info("feats", TensorProto.FLOAT, [1, None, 80])],
        [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [1, 80])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


def _build_speaker_dataset(root: Path, *, speakers: int, per_speaker: int) -> Path:
    ds = root / "ds"
    cache = ds / "cache"
    cache.mkdir(parents=True)
    gen = torch.Generator().manual_seed(0)
    entries = []
    for spk in range(speakers):
        for i in range(per_speaker):
            pt = cache / f"s{spk}_{i}.pt"
            torch.save(torch.randn(22050, generator=gen) * 0.1, pt)
            entries.append({"audio_norm_path": str(pt), "speaker_id": spk})
    _write_lines(ds / "dataset.jsonl", entries)
    return ds


def _run_extract(monkeypatch, *argv: str) -> None:
    from piper_train import extract_speaker_embedding as ese  # noqa: PLC0415

    monkeypatch.setattr(sys, "argv", ["piper_train.extract_speaker_embedding", *argv])
    ese.main()


class TestPerUtteranceOutputDir:
    def test_per_utterance_with_output_dir_is_rejected(
        self, monkeypatch, tmp_path, capsys
    ):
        from piper_train import extract_speaker_embedding as ese  # noqa: PLC0415

        ds = _build_speaker_dataset(tmp_path, speakers=1, per_speaker=1)
        encoder = _write_tiny_encoder(tmp_path / "enc.onnx")
        original = (ds / "dataset.jsonl").read_bytes()
        spy = mock.MagicMock()
        monkeypatch.setattr(ese, "extract_per_utterance", spy)

        with pytest.raises(SystemExit) as excinfo:
            _run_extract(
                monkeypatch,
                "--encoder",
                str(encoder),
                "--dataset-dir",
                str(ds),
                "--per-utterance",
                "--output-dir",
                str(tmp_path / "elsewhere"),
            )

        assert excinfo.value.code == 2
        assert "--output-dir" in capsys.readouterr().err
        spy.assert_not_called()
        assert (ds / "dataset.jsonl").read_bytes() == original

    def test_api_rejects_output_dir(self, tmp_path):
        from piper_train import extract_speaker_embedding as ese  # noqa: PLC0415

        ds = _build_speaker_dataset(tmp_path, speakers=1, per_speaker=1)
        with pytest.raises(ValueError, match="output_dir"):
            ese.extract_per_utterance(
                mock.MagicMock(), dataset_dir=ds, output_dir=tmp_path / "elsewhere"
            )


class TestPerSpeakerWorkers:
    def _run(self, monkeypatch, ds: Path, encoder: Path, out: Path, workers: int):
        _run_extract(
            monkeypatch,
            "--encoder",
            str(encoder),
            "--dataset-dir",
            str(ds),
            "--output-dir",
            str(out),
            "--min-duration",
            "0.5",
            "--workers",
            str(workers),
        )

    def test_workers_load_audio_concurrently(self, monkeypatch, tmp_path):
        """--workers 2 なら 2 つの .pt を同時に読む (順に読むと barrier が切れる)。"""
        ds = _build_speaker_dataset(tmp_path, speakers=1, per_speaker=2)
        encoder = _write_tiny_encoder(tmp_path / "enc.onnx")
        out = tmp_path / "emb"

        barrier = threading.Barrier(2, timeout=5)
        real_load = torch.load

        def load_in_pairs(path, *args, **kwargs):
            if str(path).endswith(".pt"):
                barrier.wait()
            return real_load(path, *args, **kwargs)

        monkeypatch.setattr(torch, "load", load_in_pairs)

        self._run(monkeypatch, ds, encoder, out, workers=2)

        assert (out / "speaker_0.npy").is_file()

    def test_parallel_result_matches_sequential(self, monkeypatch, tmp_path):
        ds = _build_speaker_dataset(tmp_path, speakers=2, per_speaker=3)
        encoder = _write_tiny_encoder(tmp_path / "enc.onnx")

        self._run(monkeypatch, ds, encoder, tmp_path / "seq", workers=1)
        self._run(monkeypatch, ds, encoder, tmp_path / "par", workers=3)

        names = sorted(p.name for p in (tmp_path / "seq").glob("*.npy"))
        assert names == ["speaker_0.npy", "speaker_1.npy"]
        assert names == sorted(p.name for p in (tmp_path / "par").glob("*.npy"))
        for name in names:
            seq = np.load(tmp_path / "seq" / name)
            par = np.load(tmp_path / "par" / name)
            assert np.array_equal(seq, par), name

    def test_workers_below_one_is_rejected(self, monkeypatch, tmp_path):
        ds = _build_speaker_dataset(tmp_path, speakers=1, per_speaker=1)
        encoder = _write_tiny_encoder(tmp_path / "enc.onnx")
        with pytest.raises(SystemExit) as excinfo:
            self._run(monkeypatch, ds, encoder, tmp_path / "emb", workers=0)
        assert excinfo.value.code == 2


# ---------------------------------------------------------------------------
# cache_audio: rewriting dataset.jsonl
# ---------------------------------------------------------------------------


class TestCacheAudioRewrite:
    def _setup(self, monkeypatch, tmp_path: Path) -> tuple[Path, Path]:
        dataset = tmp_path / "dataset.jsonl"
        # 存在しない音声: worker はすぐに失敗を返し、行はそのまま書き戻される。
        _write_lines(
            dataset,
            [
                {"audio_path": str(tmp_path / f"missing{i}.wav"), "text": f"t{i}"}
                for i in range(3)
            ],
        )
        cache = tmp_path / "cache"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "cache_audio",
                "--dataset",
                str(dataset),
                "--cache-dir",
                str(cache),
                "--workers",
                "1",
            ],
        )
        return dataset, cache

    def test_crash_while_writing_keeps_original(self, monkeypatch, tmp_path):
        from piper_train.tools import cache_audio  # noqa: PLC0415

        dataset, _cache = self._setup(monkeypatch, tmp_path)
        original = dataset.read_bytes()
        before = {p.name for p in tmp_path.iterdir()}

        real_dumps = json.dumps
        calls = {"n": 0}

        def flaky_dumps(obj, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] >= 2:
                msg = "disk full"
                raise OSError(msg)
            return real_dumps(obj, *args, **kwargs)

        monkeypatch.setattr(cache_audio.json, "dumps", flaky_dumps)

        with pytest.raises(OSError, match="disk full"):
            cache_audio.main()

        assert dataset.read_bytes() == original
        # 一時ファイルを残さない
        assert {p.name for p in tmp_path.iterdir()} - before <= {"cache"}

    def test_rewrite_keeps_every_line(self, monkeypatch, tmp_path):
        from piper_train.tools import cache_audio  # noqa: PLC0415

        dataset, _cache = self._setup(monkeypatch, tmp_path)
        original = dataset.read_text(encoding="utf-8")
        dataset.chmod(0o640)

        cache_audio.main()

        assert dataset.read_text(encoding="utf-8") == original
        assert dataset.stat().st_mode & 0o777 == 0o640
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            "cache",
            "dataset.jsonl",
        ]
