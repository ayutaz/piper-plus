"""extract_speaker_embedding --shard の割り当てを本番の入口 (main) から確かめる。

shard の割り当ては dataset.jsonl の全体の一覧で決まり、出力が既にある発話や
ほかの shard の進み具合 (起動の時刻) に左右されない。以前は済んだ発話を除いた
「残り」を分けていたので、shard を少しずつ違う時刻に起動すると、どの shard にも
入らない発話が出ていた。
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
from pathlib import Path

import pytest


pytest.importorskip("torchaudio")
pytest.importorskip("soundfile")

from piper_train import extract_speaker_embedding as ese  # noqa: E402


pytestmark = [pytest.mark.unit, pytest.mark.training]


def _write_tiny_encoder(path: Path) -> Path:
    """CAM++ の代わり: fbank [1, T, 80] を時間方向に平均して [1, 80] を返す ONNX。"""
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


def _build_dataset(root: Path, n: int) -> Path:
    import torch  # noqa: PLC0415

    ds = root / "ds"
    cache = ds / "cache" / "22050"
    cache.mkdir(parents=True)
    gen = torch.Generator().manual_seed(0)
    with open(ds / "dataset.jsonl", "w", encoding="utf-8") as f:
        for i in range(n):
            torch.save(torch.randn(8000, generator=gen) * 0.1, cache / f"utt{i}.pt")
            json.dump(
                {"audio_norm_path": f"cache/22050/utt{i}.pt", "speaker_id": i % 3},
                f,
            )
            f.write("\n")
    return ds


def _done_stems(ds: Path) -> set[str]:
    emb_dir = ds / "speaker_embeddings"
    if not emb_dir.is_dir():
        return set()
    return {p.stem for p in emb_dir.glob("*.npy")}


def _run_shard(
    monkeypatch, encoder: Path, ds: Path, shard: int, num_shards: int
) -> set[str]:
    """main を shard 1 本分だけ回し、この実行で新しくできた .npy の stem を返す。"""
    before = _done_stems(ds)
    argv = [
        "piper_train.extract_speaker_embedding",
        "--encoder",
        str(encoder),
        "--dataset-dir",
        str(ds),
        "--per-utterance",
        "--batch-size",
        "2",
        "--num-workers",
        "0",
        "--shard",
        str(shard),
        "--num-shards",
        str(num_shards),
        "--no-update-jsonl",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    ese.main()
    return _done_stems(ds) - before


@pytest.fixture
def encoder(tmp_path: Path) -> Path:
    return _write_tiny_encoder(tmp_path / "tiny_encoder.onnx")


def test_staggered_shards_cover_every_utterance(monkeypatch, tmp_path, encoder):
    """shard を 1 本ずつ順に起動しても、全発話が抽出される (漏れが無い)。"""
    n, num_shards = 10, 3
    ds = _build_dataset(tmp_path, n)

    per_shard = [
        _run_shard(monkeypatch, encoder, ds, shard, num_shards)
        for shard in range(num_shards)
    ]

    assert _done_stems(ds) == {f"utt{i}" for i in range(n)}
    # どの発話も 1 つの shard だけが抽出した
    assert sum(len(s) for s in per_shard) == n


def test_assignment_does_not_depend_on_other_shards_progress(
    monkeypatch, tmp_path, encoder
):
    """shard 1 が抽出する発話は、shard 0 が先に済んでいてもいなくても同じ。"""
    n, num_shards = 10, 3
    fresh = _build_dataset(tmp_path / "fresh", n)
    alone = _run_shard(monkeypatch, encoder, fresh, 1, num_shards)

    after_shard0 = _build_dataset(tmp_path / "after_shard0", n)
    _run_shard(monkeypatch, encoder, after_shard0, 0, num_shards)
    later = _run_shard(monkeypatch, encoder, after_shard0, 1, num_shards)

    # 全体の一覧 (dataset.jsonl の順) の index % num_shards == shard
    assert alone == {f"utt{i}" for i in range(n) if i % num_shards == 1}
    assert later == alone


def test_shards_partition_the_whole_dataset_with_partial_progress(
    monkeypatch, tmp_path, encoder
):
    """一部が済んだ同じ状態から各 shard を回すと、割り当ての和が全体で重ならない。"""
    n, num_shards = 11, 4
    base = _build_dataset(tmp_path / "base", n)
    emb_dir = base / "speaker_embeddings"
    emb_dir.mkdir()
    # shard 0 が途中まで進んだ状態 (index 0 と 4 が済み)
    for i in (0, 4):
        (emb_dir / f"utt{i}.npy").touch()
    done_before = _done_stems(base)

    covered: list[set[str]] = []
    for shard in range(num_shards):
        ds = tmp_path / f"shard{shard}" / "ds"
        shutil.copytree(base, ds)
        covered.append(_run_shard(monkeypatch, encoder, ds, shard, num_shards))

    union = set().union(*covered)
    assert union | done_before == {f"utt{i}" for i in range(n)}
    assert sum(len(s) for s in covered) == len(union)
    assert union.isdisjoint(done_before)


def test_logs_shard_counts(monkeypatch, tmp_path, encoder, caplog):
    """終わりに自分の shard の件数・抽出・既存で飛ばした・失敗の件数と、全体で済んだ件数を出す。"""
    n, num_shards = 6, 2
    ds = _build_dataset(tmp_path, n)
    emb_dir = ds / "speaker_embeddings"
    emb_dir.mkdir()
    # shard 1 の index 1 と、shard 0 の index 0 が済み
    (emb_dir / "utt1.npy").touch()
    (emb_dir / "utt0.npy").touch()

    with caplog.at_level(logging.INFO, logger=ese.__name__):
        extracted = _run_shard(monkeypatch, encoder, ds, 1, num_shards)

    assert extracted == {"utt3", "utt5"}
    text = caplog.text
    assert "Shard 1/2: 3 assigned, 2 extracted, 1 skipped (existing), 0 failed" in text
    assert "all 3 assigned utterances have an embedding" in text
    assert "Dataset: 4 of 6 utterances have an embedding" in text


def test_shard_summary_counts(tmp_path, encoder):
    """extract_per_utterance の戻り値も自分の shard の件数で数える。"""
    import onnxruntime  # noqa: PLC0415

    n, num_shards = 7, 3
    ds = _build_dataset(tmp_path, n)
    emb_dir = ds / "speaker_embeddings"
    emb_dir.mkdir()
    (emb_dir / "utt2.npy").touch()  # shard 2
    (emb_dir / "utt1.npy").touch()  # shard 1 (ほかの shard)

    session = onnxruntime.InferenceSession(
        str(encoder), providers=["CPUExecutionProvider"]
    )
    summary = ese.extract_per_utterance(
        session,
        dataset_dir=ds,
        num_workers=0,
        batch_size=2,
        shard=2,
        num_shards=num_shards,
        update_jsonl=False,
    )

    assert summary.total == n
    assert summary.assigned == 2  # index 2, 5
    assert summary.extracted == 1
    assert summary.skipped == 1
    assert summary.failed == 0


@pytest.mark.parametrize(
    ("shard", "num_shards"),
    [("4", "4"), ("-1", "4"), ("0", "0")],
)
def test_cli_rejects_out_of_range_shard(
    monkeypatch, tmp_path, encoder, capsys, shard, num_shards
):
    ds = _build_dataset(tmp_path, 2)
    argv = [
        "piper_train.extract_speaker_embedding",
        "--encoder",
        str(encoder),
        "--dataset-dir",
        str(ds),
        "--per-utterance",
        "--shard",
        shard,
        "--num-shards",
        num_shards,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        ese.main()
    assert exc.value.code == 2
    assert "--shard" in capsys.readouterr().err
