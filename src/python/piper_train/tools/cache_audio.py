"""Normalise audio files from dataset.jsonl in parallel (.pt only, no spectrogram).

Spectrograms are computed later on GPU in batched mode.

Usage
-----
uv run python -m piper_train.tools.cache_audio \
  --dataset "${DATASET_DIR}/dataset.jsonl" \
  --cache-dir "${DATASET_DIR}/cache/22050" \
  --sample-rate 22050 --workers 30
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import multiprocessing as mp
import os
import shutil
import tempfile
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from typing import TextIO

import soundfile as sf
import soxr
import torch
from tqdm import tqdm

from piper_train import worker_threads
from piper_train.norm_audio import _atomic_torch_save, energy_vad_numpy


logger = logging.getLogger(__name__)

_worker_cache_dir: Path
_worker_sample_rate: int
_worker_vad_threshold: float


def _worker_init(cache_dir: str, sample_rate: int, vad_threshold: float) -> None:
    """Called once per worker process to set module-level state."""
    global _worker_cache_dir, _worker_sample_rate, _worker_vad_threshold  # noqa: PLW0603
    _worker_cache_dir = Path(cache_dir)
    _worker_sample_rate = sample_rate
    _worker_vad_threshold = vad_threshold


def _process_one(audio_path: str) -> tuple[str, str | None, str | None]:
    """Process a single audio file and return (audio_path, norm_path, error).

    Returns
    -------
    (audio_path, norm_path_str, None) on success
    (audio_path, None, error_message) on failure
    """
    abs_path = str(Path(audio_path).absolute())
    cache_id = sha256(abs_path.encode()).hexdigest()
    norm_path = _worker_cache_dir / f"{cache_id}.pt"

    if norm_path.exists():
        return (audio_path, str(norm_path), None)

    try:
        audio_data, src_sr = sf.read(audio_path, dtype="float32", always_2d=False)
        if audio_data.ndim > 1:
            audio_data = audio_data.mean(axis=1)

        # Resample to 16kHz for VAD
        if src_sr != 16000:
            audio_16k = soxr.resample(audio_data, src_sr, 16000, quality="MQ")
        else:
            audio_16k = audio_data

        # Energy VAD
        offset_sec, duration_sec = energy_vad_numpy(
            audio_16k, threshold=_worker_vad_threshold
        )

        # Trim
        offset_samples = int(offset_sec * src_sr)
        if duration_sec is not None:
            end_samples = min(
                offset_samples + int(duration_sec * src_sr), len(audio_data)
            )
        else:
            end_samples = len(audio_data)
        trimmed = audio_data[offset_samples:end_samples]

        # Resample to target sample rate
        if src_sr != _worker_sample_rate:
            audio_rs = soxr.resample(trimmed, src_sr, _worker_sample_rate, quality="HQ")
        else:
            audio_rs = trimmed

        # Save as tensor
        audio_tensor = torch.from_numpy(audio_rs).unsqueeze(0)
        _atomic_torch_save(audio_tensor, norm_path)

        return (audio_path, str(norm_path), None)
    except Exception as exc:
        return (audio_path, None, f"{type(exc).__name__}: {exc}")


@contextlib.contextmanager
def _replace_text_file(path: Path) -> Iterator[TextIO]:
    """Write *path* through a temp file in the same directory, then os.replace.

    A crash while writing leaves the original file as it was (and no temp file).
    """
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        shutil.copymode(path, tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _resolve_audio_path(audio_path: str, dataset_dir: Path) -> str:
    """Return the absolute path cache_audio reads for a dataset.jsonl audio_path.

    A relative audio_path is read against the directory of dataset.jsonl, the
    rule training uses for the paths in dataset.jsonl. When no file is there,
    it falls back to the working directory: older preprocess runs
    (``--skip-audio`` with a relative ``--input-dir``) wrote audio_path
    relative to their working directory. ``absolute()`` (not ``resolve()``)
    keeps the cache id that the old code computed for those paths.
    """
    path = Path(audio_path)
    if not path.is_absolute():
        dataset_relative = dataset_dir / path
        if dataset_relative.exists():
            return str(dataset_relative.absolute())
    return str(path.absolute())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cache normalised audio (.pt) in parallel. Spectrograms are NOT computed (left for GPU batch)."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to dataset.jsonl",
    )
    parser.add_argument(
        "--cache-dir",
        required=True,
        help="Directory to store .pt files",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=22050,
        help="Target sample rate (default: 22050)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=mp.cpu_count(),
        help="Number of parallel workers (default: cpu_count)",
    )
    parser.add_argument(
        "--vad-threshold",
        type=float,
        default=0.02,
        help="Energy VAD threshold (default: 0.02)",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    # dataset.jsonl gets absolute cache paths: training reads a relative path
    # against the directory of dataset.jsonl, not this working directory.
    cache_dir = Path(args.cache_dir).absolute()
    cache_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    logger.info("Loading dataset from %s", dataset_path)

    with open(dataset_path, encoding="utf-8") as f:
        lines = [line.strip() for line in f]

    items = [json.loads(line) for line in lines if line]
    dataset_dir = dataset_path.absolute().parent
    resolved_paths = {
        item["audio_path"]: _resolve_audio_path(item["audio_path"], dataset_dir)
        for item in items
        if item.get("audio_path")
    }
    audio_paths = list(resolved_paths.values())

    logger.info("Found %d utterances", len(audio_paths))
    logger.info(
        "Caching normalised audio with %d workers (sample_rate=%d) ...",
        args.workers,
        args.sample_rate,
    )

    norm_map: dict[str, str] = {}
    fail_count = 0

    with (
        worker_threads.worker_thread_env(args.workers),
        mp.Pool(
            processes=args.workers,
            # One thread per numerical library in each worker (worker_threads).
            initializer=worker_threads.pool_initializer(
                args.workers,
                _worker_init,
                (str(cache_dir), args.sample_rate, args.vad_threshold),
            ),
        ) as pool,
    ):
        for audio_path, norm_path, err in tqdm(
            pool.imap_unordered(_process_one, audio_paths, chunksize=64),
            total=len(audio_paths),
            desc="Caching audio",
        ):
            if err is not None:
                logger.warning("SKIP %s: %s", audio_path, err)
                fail_count += 1
            else:
                norm_map[audio_path] = norm_path

    logger.info("Done: %d succeeded, %d failed", len(norm_map), fail_count)

    # Update dataset.jsonl with audio_norm_path and audio_spec_path
    logger.info("Updating %s ...", dataset_path)
    updated_count = 0
    with _replace_text_file(dataset_path) as f:
        for item in items:
            ap = item.get("audio_path")
            norm_path = norm_map.get(resolved_paths[ap]) if ap else None
            if norm_path is not None:
                item["audio_norm_path"] = norm_path
                # batch_spectrograms writes <id>.spec.pt next to <id>.pt
                item["audio_spec_path"] = str(Path(norm_path).with_suffix(".spec.pt"))
                updated_count += 1
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    logger.info(
        "Updated %d / %d entries in %s", updated_count, len(items), dataset_path
    )


if __name__ == "__main__":
    main()
