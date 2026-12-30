"""Extract speaker embeddings using CAM++ ONNX model.

Usage:
    # Single WAV file
    uv run python -m piper_train.extract_speaker_embedding \
        --encoder models/campplus.onnx --audio ref.wav --output speaker.npy

    # Directory of WAV files (average embedding)
    uv run python -m piper_train.extract_speaker_embedding \
        --encoder models/campplus.onnx --audio-dir wavs/ --output speaker.npy

    # Per-utterance (recommended for zero-shot training)
    uv run python -m piper_train.extract_speaker_embedding \
        --encoder models/campplus.onnx \
        --dataset-dir "${DATASET_DIR}" \
        --per-utterance --batch-size 64 --num-workers 12

    # Per-speaker (for inference reference)
    uv run python -m piper_train.extract_speaker_embedding \
        --encoder models/campplus.onnx \
        --dataset-dir "${DATASET_DIR}" \
        --output-dir /path/to/embeddings
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime
import soundfile as sf
import torch
import torchaudio

from .campplus_frontend import CAMPPLUS_SAMPLE_RATE, KAISER_BEST


_LOGGER = logging.getLogger(__name__)

_RESAMPLER_CACHE: dict[tuple[int, int], torchaudio.transforms.Resample] = {}


def _get_resampler(source_sr: int, target_sr: int) -> torchaudio.transforms.Resample:
    """キャッシュ済みResamplerを取得する。毎回フィルタ再計算を避ける。

    フィルタはランタイムと同じ kaiser_best (``campplus_frontend.KAISER_BEST``)。
    """
    key = (source_sr, target_sr)
    if key not in _RESAMPLER_CACHE:
        # dtype=float32: build the kernel in float32 as torchaudio.functional
        # .resample does for a float32 waveform (preprocess_audio, SCL, the
        # golden generator); the default builds it in float64 and moves the
        # fbank by up to ~4e-3.
        _RESAMPLER_CACHE[key] = torchaudio.transforms.Resample(
            source_sr, target_sr, **KAISER_BEST, dtype=torch.float32
        )
    return _RESAMPLER_CACHE[key]


def preprocess_audio(
    wav_path: str | Path, target_sr: int = CAMPPLUS_SAMPLE_RATE
) -> np.ndarray:
    """WAVファイルを読み込み、Fbank特徴量に変換する。

    ステレオは平均し、ランタイム (Rust / Go / C# / WASM) と同じ kaiser_best で
    ``target_sr`` にリサンプルする (Issue #1522)。無音の切り詰めはしない。

    Args:
        wav_path: Path to WAV file.
        target_sr: Target sample rate.

    Returns:
        fbank: np.ndarray, shape [T, 80], float32
    """
    audio_data, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if audio_data.ndim > 1:
        audio_data = audio_data.mean(axis=1)

    waveform = torch.from_numpy(np.ascontiguousarray(audio_data)).unsqueeze(0)

    # Resample to target_sr
    if sr != target_sr:
        waveform = torchaudio.functional.resample(
            waveform, sr, target_sr, **KAISER_BEST
        )

    # Compute 80-dim Fbank
    fbank = torchaudio.compliance.kaldi.fbank(
        waveform,
        num_mel_bins=80,
        frame_length=25.0,
        frame_shift=10.0,
        sample_frequency=target_sr,
    )

    # Mean subtraction (CMVN)
    fbank = fbank - fbank.mean(dim=0, keepdim=True)

    return fbank.numpy()


def _load_audio_from_pt(
    pt_path: str | Path, source_sr: int, target_sr: int = CAMPPLUS_SAMPLE_RATE
) -> np.ndarray:
    """PTファイルから音声を読み込み、Fbank特徴量に変換する。

    Args:
        pt_path: Path to .pt audio tensor file.
        source_sr: Sample rate of the stored audio tensor.
        target_sr: Target sample rate for Fbank extraction.

    Returns:
        fbank: np.ndarray, shape [T, 80], float32
    """
    audio_tensor = torch.load(pt_path, weights_only=True, map_location="cpu", mmap=True)
    if audio_tensor.dim() == 1:
        audio_tensor = audio_tensor.unsqueeze(0)

    # Resample (kaiser_best, like the runtimes)
    if source_sr != target_sr:
        audio_tensor = _get_resampler(source_sr, target_sr)(audio_tensor)

    # Compute 80-dim Fbank
    fbank = torchaudio.compliance.kaldi.fbank(
        audio_tensor,
        num_mel_bins=80,
        frame_length=25.0,
        frame_shift=10.0,
        sample_frequency=target_sr,
    )

    # Mean subtraction (CMVN)
    fbank = fbank - fbank.mean(dim=0, keepdim=True)

    return fbank.numpy()


def extract_embedding(
    session: onnxruntime.InferenceSession, fbank: np.ndarray
) -> np.ndarray:
    """Fbank特徴量からspeaker embeddingを抽出する。

    Args:
        session: ONNX Runtime session.
        fbank: shape [T, 80], float32.

    Returns:
        embedding: shape [192], float32, L2正規化済み
    """
    fbank_input = np.expand_dims(fbank, axis=0).astype(np.float32)
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: fbank_input})
    embedding = np.squeeze(outputs[0])
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm
    return embedding


def extract_from_files(
    session: onnxruntime.InferenceSession, wav_paths: list[str | Path]
) -> np.ndarray:
    """複数WAVファイルからembeddingを抽出し、平均化する。

    Args:
        session: ONNX Runtime session.
        wav_paths: List of WAV file paths.

    Returns:
        embedding: shape [192], float32, L2正規化済み
    """
    embeddings = []
    for wav_path in wav_paths:
        fbank = preprocess_audio(wav_path)
        emb = extract_embedding(session, fbank)
        embeddings.append(emb)
    avg_embedding = np.mean(embeddings, axis=0)
    norm = np.linalg.norm(avg_embedding)
    if norm > 0:
        avg_embedding = avg_embedding / norm
    return avg_embedding


def _map_in_threads(fn, items: list, workers: int) -> list:
    """items に fn をかけた結果を items の順で返す。workers 本のスレッドで並列に呼ぶ。"""
    if workers <= 1 or len(items) <= 1:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
        return list(pool.map(fn, items))


def extract_from_dataset(
    session: onnxruntime.InferenceSession,
    dataset_dir: str | Path,
    output_dir: str | Path,
    max_utterances: int = 10,
    min_duration: float = 3.0,
    source_sr: int = 22050,
    workers: int = 4,
) -> None:
    """dataset.jsonl から話者ごとにembeddingを一括抽出する（平均化モード）。

    workers 本のスレッドで .pt を読み (長さの確認と fbank の計算)、ONNX 推論は
    読んだ順に 1 本で行う。結果は workers によらず同じ。

    相対の audio_norm_path は、学習 (PiperDataset.load_utterance) や
    extract_per_utterance と同じく dataset.jsonl のディレクトリから解決する。
    """
    if workers < 1:
        msg = f"workers must be >= 1, got {workers}"
        raise ValueError(msg)
    dataset_dir = Path(dataset_dir)
    jsonl_path = dataset_dir / "dataset.jsonl"
    if not jsonl_path.exists():
        msg = "dataset.jsonl not found in " + str(dataset_dir)
        raise FileNotFoundError(msg)

    # Parse dataset
    speaker_utterances: dict[int, list[Path]] = {}
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            utt = json.loads(line)
            speaker_id = utt.get("speaker_id", 0)
            audio_path = utt.get("audio_norm_path")
            if audio_path:
                pt_path = Path(audio_path)
                if not pt_path.is_absolute():
                    pt_path = dataset_dir / pt_path
                speaker_utterances.setdefault(speaker_id, []).append(pt_path)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def _duration(pt_path: str) -> float | None:
        try:
            audio_tensor = torch.load(pt_path, weights_only=True, map_location="cpu")
        except Exception:
            _LOGGER.warning("Failed to load, skipping: %s", pt_path)
            return None
        return audio_tensor.shape[-1] / source_sr

    def _fbank(pt_path: str) -> np.ndarray:
        return _load_audio_from_pt(pt_path, source_sr=source_sr)

    for speaker_id, audio_paths in sorted(speaker_utterances.items()):
        # Filter by duration
        durations = _map_in_threads(_duration, audio_paths, workers)
        valid_paths = [
            pt_path
            for pt_path, duration in zip(audio_paths, durations, strict=True)
            if duration is not None and duration >= min_duration
        ]

        if not valid_paths:
            _LOGGER.warning(
                "Speaker %d: no valid utterances (>= %.1fs), skipping",
                speaker_id,
                min_duration,
            )
            continue

        selected = valid_paths[:max_utterances]
        _LOGGER.info(
            "Speaker %d: %d utterances (selected %d of %d valid, %d total)",
            speaker_id,
            len(audio_paths),
            len(selected),
            len(valid_paths),
            len(audio_paths),
        )

        # Extract embeddings
        embeddings = []
        for fbank in _map_in_threads(_fbank, selected, workers):
            emb = extract_embedding(session, fbank)
            embeddings.append(emb)

        avg_embedding = np.mean(embeddings, axis=0)
        norm = np.linalg.norm(avg_embedding)
        if norm > 0:
            avg_embedding = avg_embedding / norm

        output_path = output_dir / f"speaker_{speaker_id}.npy"
        np.save(str(output_path), avg_embedding)
        _LOGGER.info(
            "Saved: %s (norm=%.4f)", output_path, np.linalg.norm(avg_embedding)
        )


class _FbankDataset(torch.utils.data.Dataset):
    """DataLoader用Dataset: PTファイルからFbank特徴量を並列抽出する。

    各ワーカープロセスで独立にCPU前処理（torch.load → resample → fbank）を実行し、
    メインプロセスでONNX推論に個別に渡す（ゼロパディング回避）。
    """

    def __init__(
        self,
        items: list[tuple[int, Path, str]],
        source_sr: int,
        target_sr: int = CAMPPLUS_SAMPLE_RATE,
    ):
        self.items = items
        self.source_sr = source_sr
        self.target_sr = target_sr
        # float32 kernel, as in _get_resampler
        self.resampler = torchaudio.transforms.Resample(
            source_sr, target_sr, **KAISER_BEST, dtype=torch.float32
        )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[int, torch.Tensor, str, bool]:
        entry_idx, pt_path, stem = self.items[idx]
        try:
            audio_tensor = torch.load(
                pt_path, weights_only=True, map_location="cpu", mmap=True
            )
            if audio_tensor.dim() == 1:
                audio_tensor = audio_tensor.unsqueeze(0)
            audio_tensor = self.resampler(audio_tensor)

            fbank = torchaudio.compliance.kaldi.fbank(
                audio_tensor,
                num_mel_bins=80,
                frame_length=25.0,
                frame_shift=10.0,
                sample_frequency=self.target_sr,
            )
            fbank = fbank - fbank.mean(dim=0, keepdim=True)
            return (entry_idx, fbank, stem, True)
        except Exception as e:
            _LOGGER.warning("Worker failed to load %s: %s", pt_path, e)
            return (entry_idx, torch.zeros(1, 80), stem, False)


def _collate_fbanks(
    batch: list[tuple[int, torch.Tensor, str, bool]],
) -> tuple[list[int], list[np.ndarray], list[str], list[bool]]:
    """Fbank特徴量をリストのまま返す（ゼロパディングなし）。

    以前はゼロパディングしてバッチテンソルを作成していたが、
    CAM++が零埋めフレームを実データとして処理するため、
    speaker embeddingが破損する問題があった。
    各発話を個別にONNX推論することで正確なembeddingを保証する。
    """
    indices, fbanks, stems, valids = zip(*batch, strict=False)
    fbank_list = [f.numpy().astype(np.float32) for f in fbanks]
    return (list(indices), fbank_list, list(stems), list(valids))


def _filter_for_shard(items: list, shard: int, num_shards: int) -> list:
    """Filter a list by modulo index for parallel multi-shard processing.

    Returns ``items[i]`` for which ``i % num_shards == shard``. The filtered
    sub-lists across ``shard in range(num_shards)`` form a disjoint partition
    whose union equals ``items``.

    When ``num_shards <= 1`` returns the original list unchanged.
    """
    if num_shards <= 1:
        return list(items)
    if not 0 <= shard < num_shards:
        msg = f"shard must be in [0, {num_shards}), got {shard}"
        raise ValueError(msg)
    return [item for i, item in enumerate(items) if i % num_shards == shard]


class SpeakerEmbeddingExtractionError(RuntimeError):
    """per-utterance 抽出で、埋め込みを持つ発話が 1 件も無いときに送出する。"""


@dataclass
class PerUtteranceSummary:
    """extract_per_utterance の結果。

    extracted / skipped / failed は、この実行の shard に割り当てた発話だけを数える
    (shard を使わないときは全発話)。

    Attributes:
        total: dataset.jsonl の発話数。
        assigned: この実行の shard に割り当てた発話数 (shard を使わないときは total)。
        extracted: この実行で新しく抽出した発話数。
        skipped: 既存の .npy を使った発話数。
        failed_paths: 抽出に失敗した発話の audio_norm_path (無い発話は空文字)。
        with_embedding: 実行後に .npy がある発話数 (shard によらず dataset 全体)。
        shard: この実行の shard の番号。
        num_shards: shard の数 (1 は shard を使わない)。
    """

    total: int
    assigned: int = 0
    extracted: int = 0
    skipped: int = 0
    failed_paths: list[str] = field(default_factory=list)
    with_embedding: int = 0
    shard: int = 0
    num_shards: int = 1

    @property
    def failed(self) -> int:
        return len(self.failed_paths)

    @property
    def label(self) -> str:
        if self.num_shards > 1:
            return f"Shard {self.shard}/{self.num_shards}"
        return "This run"


_MAX_FAILED_PATHS_LOGGED = 10


def _report_failures(summary: PerUtteranceSummary) -> None:
    """失敗した発話の件数と先頭の数件を警告する。全件失敗なら例外を送出する。"""
    if not summary.failed_paths:
        return
    if summary.extracted + summary.skipped == 0:
        where = (
            f" of shard {summary.shard}/{summary.num_shards}"
            if summary.num_shards > 1
            else ""
        )
        msg = (
            f"Speaker embedding extraction failed for all {summary.failed} "
            f"utterance(s){where}; dataset.jsonl was not updated"
        )
        raise SpeakerEmbeddingExtractionError(msg)
    _LOGGER.warning(
        "Speaker embedding extraction failed for %d of %d utterances; "
        "they get no speaker_embedding_path",
        summary.failed,
        summary.assigned,
    )
    for path in summary.failed_paths[:_MAX_FAILED_PATHS_LOGGED]:
        _LOGGER.warning("  failed: %s", path or "(no audio_norm_path)")
    if summary.failed > _MAX_FAILED_PATHS_LOGGED:
        _LOGGER.warning("  ... and %d more", summary.failed - _MAX_FAILED_PATHS_LOGGED)


def _log_summary(summary: PerUtteranceSummary) -> None:
    """この実行の shard の件数と、dataset 全体で埋め込みがある件数を出す。"""
    missing = summary.assigned - summary.extracted - summary.skipped
    if missing == 0:
        status = f"all {summary.assigned} assigned utterances have an embedding"
    else:
        status = f"{missing} assigned utterance(s) have no embedding"
    _LOGGER.info(
        "%s: %d assigned, %d extracted, %d skipped (existing), %d failed -- %s",
        summary.label,
        summary.assigned,
        summary.extracted,
        summary.skipped,
        summary.failed,
        status,
    )
    _LOGGER.info(
        "Dataset: %d of %d utterances have an embedding",
        summary.with_embedding,
        summary.total,
    )


def _write_updated_jsonl(dataset_dir: Path, entries: list[dict]) -> None:
    """dataset.jsonlをバックアップして更新する。

    一時ファイルに書いてから os.replace で置き換えるため、書き込みの途中で
    落ちても元の dataset.jsonl は壊れない。
    """
    output_jsonl = dataset_dir / "dataset.jsonl"
    backup_path = dataset_dir / "dataset.jsonl.bak"
    shutil.copy2(output_jsonl, backup_path)
    _LOGGER.info("Backed up original to: %s", backup_path)

    fd, tmp_name = tempfile.mkstemp(
        dir=dataset_dir, prefix=".dataset.jsonl.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for entry in entries:
                json.dump(entry, f, ensure_ascii=True)
                f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        shutil.copymode(output_jsonl, tmp_path)
        os.replace(tmp_path, output_jsonl)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    _LOGGER.info(
        "Updated dataset.jsonl with speaker_embedding_path (%d entries)", len(entries)
    )


def extract_per_utterance(
    session: onnxruntime.InferenceSession,
    dataset_dir: str | Path,
    output_dir: str | Path | None = None,
    source_sr: int = 22050,
    batch_size: int = 64,
    num_workers: int = 12,
    shard: int = 0,
    num_shards: int = 1,
    update_jsonl: bool = True,
) -> PerUtteranceSummary:
    """dataset.jsonl の各発話ごとにembeddingを抽出し、dataset.jsonlを更新する。

    speaker_embedding_path は .npy がある発話 (既存または今回抽出した発話) にだけ
    書く。抽出に失敗した発話からは、前回の実行で書かれたパスも取り除く。
    一部が失敗したときは件数を警告して続行し、全件が失敗したときは
    dataset.jsonl を書かずに SpeakerEmbeddingExtractionError を送出する。

    各発話を個別にONNX推論する（ゼロパディングによるembedding破損を回避）。
    DataLoaderの並列CPU前処理（fbank抽出）はbatch_size単位で維持するため、
    CPU前処理のスループットは変わらない。

    最適化:
    1. DataLoader (num_workers) でCPU前処理を並列化 (GIL回避)
    2. 個別ONNX推論でゼロパディングによるembedding破損を回避
    3. 既存embedding事前キャッシュでファイルI/O削減
    4. Resamplerキャッシュでフィルタ再計算を回避

    Args:
        session: ONNX Runtime session.
        dataset_dir: Dataset directory containing dataset.jsonl.
        output_dir: 受け付けない (None 以外は ValueError)。埋め込みは常に
            dataset_dir/speaker_embeddings に置き、dataset.jsonl には
            dataset 基準の相対パスを書く (学習の loader・既存 .npy の再利用・
            shard の最後の実行が、この場所を前提にしている)。
        source_sr: Sample rate of .pt audio files in the dataset.
        batch_size: Batch size for DataLoader CPU preprocessing.
        num_workers: Number of DataLoader workers for CPU preprocessing.

    Returns:
        抽出・既存・失敗の件数。

    Raises:
        SpeakerEmbeddingExtractionError: 埋め込みを持つ発話が 1 件も無いとき。
        ValueError: output_dir を渡したとき。
    """
    if output_dir is not None:
        msg = (
            "output_dir is not supported for per-utterance extraction; "
            "embeddings are always written to <dataset_dir>/speaker_embeddings"
        )
        raise ValueError(msg)
    dataset_dir = Path(dataset_dir)
    jsonl_path = dataset_dir / "dataset.jsonl"
    if not jsonl_path.exists():
        msg = "dataset.jsonl not found in " + str(dataset_dir)
        raise FileNotFoundError(msg)

    emb_dir = dataset_dir / "speaker_embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)

    # Load all entries
    entries: list[dict] = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            p = line.strip()
            if p:
                entries.append(json.loads(p))

    _LOGGER.info("Total utterances: %d", len(entries))

    # Pre-cache existing embeddings
    existing_stems = {p.stem for p in emb_dir.glob("*.npy")}
    _LOGGER.info("Already extracted: %d embeddings (pre-cached)", len(existing_stems))

    # shard の割り当ては、済んだかどうかに関係なく dataset.jsonl の全体の一覧
    # (index % num_shards == shard) で決める。済んだ発話を除いた残りを分けると、
    # 起動の時刻が違う shard どうしで割り当てがずれ、どの shard にも入らない
    # 発話が出る。済んだ発話は、割り当てた後で飛ばす。
    assigned = set(_filter_for_shard(list(range(len(entries))), shard, num_shards))

    summary = PerUtteranceSummary(
        total=len(entries),
        assigned=len(assigned),
        shard=shard,
        num_shards=max(num_shards, 1),
    )

    # speaker_embedding_path は .npy がある発話にだけ書く。ここで一度外し、
    # 既存の .npy がある発話と今回抽出できた発話にだけ付け直す。
    def _set_embedding_path(entry_idx: int, stem: str) -> None:
        entries[entry_idx]["speaker_embedding_path"] = (
            "speaker_embeddings/" + stem + ".npy"
        )

    # Build items to extract. ほかの shard の発話は数えず、既存の .npy があれば
    # パスだけ付ける (この実行で dataset.jsonl を書くときのため)。
    items_to_extract: list[tuple[int, Path, str]] = []
    for i, utt in enumerate(entries):
        utt.pop("speaker_embedding_path", None)
        in_shard = i in assigned
        audio_norm_path = utt.get("audio_norm_path")
        if not audio_norm_path:
            if in_shard:
                summary.failed_paths.append("")
            continue
        pt_path = Path(audio_norm_path)
        stem = pt_path.stem

        if stem in existing_stems:
            _set_embedding_path(i, stem)
            if in_shard:
                summary.skipped += 1
            continue

        if not in_shard:
            continue

        if not pt_path.is_absolute():
            pt_path = dataset_dir / pt_path

        if not pt_path.exists():
            _LOGGER.warning("File not found, skipping: %s", pt_path)
            summary.failed_paths.append(str(audio_norm_path))
            continue

        items_to_extract.append((i, pt_path, stem))

    _LOGGER.info(
        "%s: %d of %d utterances assigned; to extract: %d, "
        "skipped (existing): %d, failed: %d",
        summary.label,
        summary.assigned,
        summary.total,
        len(items_to_extract),
        summary.skipped,
        summary.failed,
    )

    def _count_with_embedding() -> int:
        return sum(1 for e in entries if "speaker_embedding_path" in e)

    if not items_to_extract:
        _LOGGER.info("All embeddings already extracted (or shard empty)")
        summary.with_embedding = _count_with_embedding()
        _log_summary(summary)
        _report_failures(summary)
        if update_jsonl:
            _write_updated_jsonl(dataset_dir, entries)
        return summary

    # Create dataset and dataloader
    dataset = _FbankDataset(items_to_extract, source_sr=source_sr)
    loader_kwargs: dict = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "collate_fn": _collate_fbanks,
        "pin_memory": False,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 4
        loader_kwargs["persistent_workers"] = False

    loader = torch.utils.data.DataLoader(dataset, **loader_kwargs)

    input_name = session.get_inputs()[0].name
    total_batches = len(loader)

    _LOGGER.info(
        "Starting batch extraction: %d batches (batch_size=%d, workers=%d)",
        total_batches,
        batch_size,
        num_workers,
    )

    for batch_idx, (indices, fbank_list, stems, valids) in enumerate(loader):
        for entry_idx, fbank, stem, valid in zip(
            indices, fbank_list, stems, valids, strict=False
        ):
            if not valid:
                summary.failed_paths.append(
                    str(entries[entry_idx].get("audio_norm_path", ""))
                )
                continue

            fbank_input = np.expand_dims(fbank, axis=0)
            embedding = session.run(None, {input_name: fbank_input})[0]
            embedding = np.squeeze(embedding)
            norm = np.linalg.norm(embedding)
            if norm > 1e-8:
                embedding = embedding / norm
            npy_path = emb_dir / (stem + ".npy")
            np.save(str(npy_path), embedding)
            _set_embedding_path(entry_idx, stem)
            summary.extracted += 1

        if (batch_idx + 1) % 50 == 0:
            _LOGGER.info(
                "Batch %d/%d (success=%d, fail=%d)",
                batch_idx + 1,
                total_batches,
                summary.extracted,
                summary.failed,
            )

    summary.with_embedding = _count_with_embedding()
    _log_summary(summary)

    _report_failures(summary)

    if update_jsonl:
        _write_updated_jsonl(dataset_dir, entries)
    else:
        _LOGGER.info("Skipping dataset.jsonl update (--no-update-jsonl)")
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(
        prog="piper_train.extract_speaker_embedding",
        description="Extract speaker embeddings using CAM++ ONNX model",
    )
    parser.add_argument("--encoder", required=True, help="Path to CAM++ ONNX model")
    parser.add_argument("--audio", help="Single WAV file to process")
    parser.add_argument(
        "--audio-dir", help="Directory of WAV files (average embedding)"
    )
    parser.add_argument("--dataset-dir", help="Dataset directory with dataset.jsonl")
    parser.add_argument(
        "--output", help="Output .npy file path (for --audio / --audio-dir)"
    )
    parser.add_argument(
        "--output-dir",
        help="Output directory for per-speaker speaker_<id>.npy (--dataset-dir "
        "without --per-utterance). Not accepted with --per-utterance, which always "
        "writes to <dataset-dir>/speaker_embeddings",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of threads that load .pt audio in the per-speaker "
        "--dataset-dir mode (default: 4). --per-utterance uses --num-workers",
    )
    parser.add_argument(
        "--max-utterances",
        type=int,
        default=10,
        help="Max utterances per speaker in dataset mode",
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=3.0,
        help="Min duration in seconds for dataset mode",
    )
    parser.add_argument(
        "--source-sample-rate",
        type=int,
        default=22050,
        help="Source sample rate for .pt files in dataset mode",
    )
    parser.add_argument(
        "--per-utterance",
        action="store_true",
        help="Extract per-utterance embeddings (recommended for zero-shot TTS training). Updates dataset.jsonl in-place with speaker_embedding_path for utterances whose embedding exists; failed utterances get no path, and the run exits with status 1 if every utterance fails.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for per-utterance ONNX inference (default: 64)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=12,
        help="Number of DataLoader workers for CPU preprocessing (default: 12)",
    )
    parser.add_argument(
        "--shard",
        type=int,
        default=0,
        help="Shard index (0-based) for parallel processing across multiple GPUs. "
        "Utterances are assigned by their line in dataset.jsonl (line %% "
        "num-shards == shard), whether or not their embedding already exists, so "
        "shards started at different times still cover every utterance",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Total number of shards (1 = no sharding)",
    )
    parser.add_argument(
        "--no-update-jsonl",
        action="store_true",
        help="Skip in-place dataset.jsonl update. Use for sharded runs; run a final pass without this flag to update jsonl",
    )

    args = parser.parse_args()

    # Validate arguments
    modes = sum(
        [
            args.audio is not None,
            args.audio_dir is not None,
            args.dataset_dir is not None,
        ]
    )
    if modes == 0:
        parser.error("One of --audio, --audio-dir, or --dataset-dir is required")
    if modes > 1:
        parser.error(
            "Only one of --audio, --audio-dir, or --dataset-dir can be specified"
        )

    if (args.audio or args.audio_dir) and not args.output:
        parser.error("--output is required with --audio or --audio-dir")

    if args.dataset_dir and not args.per_utterance and not args.output_dir:
        parser.error(
            "--output-dir is required with --dataset-dir (unless --per-utterance)"
        )
    if args.per_utterance and args.output_dir:
        parser.error(
            "--output-dir cannot be used with --per-utterance: per-utterance "
            "embeddings are always written to <dataset-dir>/speaker_embeddings "
            "(dataset.jsonl stores paths relative to the dataset)"
        )
    if args.workers < 1:
        parser.error(f"--workers must be >= 1, got {args.workers}")
    if args.num_shards < 1:
        parser.error(f"--num-shards must be >= 1, got {args.num_shards}")
    if not 0 <= args.shard < args.num_shards:
        parser.error(
            f"--shard must be in [0, {args.num_shards}) for --num-shards "
            f"{args.num_shards}, got {args.shard}"
        )

    # Create ONNX session
    sess_options = onnxruntime.SessionOptions()
    sess_options.graph_optimization_level = (
        onnxruntime.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    )
    sess_options.enable_mem_reuse = True
    sess_options.enable_mem_pattern = True

    cuda_provider_options = {
        "arena_extend_strategy": "kSameAsRequested",
        "do_copy_in_default_stream": False,
    }

    if "CUDAExecutionProvider" in onnxruntime.get_available_providers():
        providers = [
            ("CUDAExecutionProvider", cuda_provider_options),
            "CPUExecutionProvider",
        ]
        _LOGGER.info("Using GPU (CUDAExecutionProvider)")
    else:
        providers = ["CPUExecutionProvider"]
        _LOGGER.info("Using CPU (CUDAExecutionProvider not available)")

    session = onnxruntime.InferenceSession(
        args.encoder, sess_options, providers=providers
    )
    _LOGGER.info("Loaded speaker encoder: %s", args.encoder)

    if args.audio:
        fbank = preprocess_audio(args.audio)
        embedding = extract_embedding(session, fbank)
        np.save(args.output, embedding)
        _LOGGER.info(
            "Saved: %s (shape=%s, norm=%.4f)",
            args.output,
            embedding.shape,
            np.linalg.norm(embedding),
        )
    elif args.audio_dir:
        audio_dir = Path(args.audio_dir)
        wav_files = sorted(
            list(audio_dir.glob("*.wav")) + list(audio_dir.glob("*.WAV"))
        )
        if not wav_files:
            _LOGGER.error("No WAV files found in %s", audio_dir)
            return
        _LOGGER.info("Found %d WAV files in %s", len(wav_files), audio_dir)
        embedding = extract_from_files(session, wav_files)
        np.save(args.output, embedding)
        _LOGGER.info(
            "Saved: %s (shape=%s, norm=%.4f)",
            args.output,
            embedding.shape,
            np.linalg.norm(embedding),
        )
    elif args.dataset_dir:
        dataset_dir = Path(args.dataset_dir)
        if args.per_utterance:
            try:
                extract_per_utterance(
                    session,
                    dataset_dir=dataset_dir,
                    output_dir=args.output_dir,
                    source_sr=args.source_sample_rate,
                    batch_size=args.batch_size,
                    num_workers=args.num_workers,
                    shard=args.shard,
                    num_shards=args.num_shards,
                    update_jsonl=not args.no_update_jsonl,
                )
            except SpeakerEmbeddingExtractionError as e:
                _LOGGER.error("%s", e)  # noqa: TRY400
                sys.exit(1)
        else:
            extract_from_dataset(
                session,
                dataset_dir=dataset_dir,
                output_dir=args.output_dir,
                max_utterances=args.max_utterances,
                min_duration=args.min_duration,
                source_sr=args.source_sample_rate,
                workers=args.workers,
            )


if __name__ == "__main__":
    main()
