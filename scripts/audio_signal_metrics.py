#!/usr/bin/env python3
"""Signal-level speech metrics for the audio evaluator (#1441).

Called from ``scripts/audio_quality_metrics.py compute``. Requires only numpy
(already a dependency of the runtime and the training package); no new
packages. Every metric that cannot be measured is returned as ``None`` with a
reason code in ``na_reasons``: a value that is missing is never reported as 0.

Metrics:

* pauses and utterance span (10 ms frame energy, -40 dBFS threshold);
* F0 and voicing (normalized autocorrelation, 40 ms frames, 10 ms hop);
* with a reference recording: F0 RMSE in cents, voiced/unvoiced (VUV) error
  rate and the high-band log-spectral distance, after aligning the two
  signals in time. The alignment method is returned with the result
  (``dtw`` on log-magnitude spectra, or ``linear`` when DTW would be too
  large) so a report says how the frames were paired;
* speaker similarity: cosine similarity of two speaker embeddings that the
  caller supplies (this module does not run a speaker encoder).
"""

from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Any

import numpy as np


PAUSE_FRAME_MS = 10.0
SILENCE_THRESHOLD_DB = -40.0
MIN_PAUSE_MS = 150.0

F0_MIN_HZ = 60.0
F0_MAX_HZ = 500.0
F0_FRAME_MS = 40.0
F0_HOP_MS = 10.0
VOICING_THRESHOLD = 0.6
OCTAVE_PICK_RATIO = 0.9

HIGH_BAND_HZ = 4000.0
MAGNITUDE_FLOOR = 1e-5  # -100 dBFS
MAX_DTW_CELLS = 2_250_000  # 1500 x 1500 frames (15 s x 15 s at a 10 ms hop)

PAUSE_METRIC_KEYS = (
    "speech_span_sec",
    "leading_silence_sec",
    "trailing_silence_sec",
    "pause_count",
    "pause_total_sec",
    "pause_max_sec",
)
F0_METRIC_KEYS = ("f0_mean_hz", "f0_std_hz", "f0_median_hz", "voiced_ratio")
REFERENCE_METRIC_KEYS = ("f0_rmse_cents", "vuv_error_rate", "high_band_lsd_db")
SIGNAL_METRIC_KEYS = (
    *PAUSE_METRIC_KEYS,
    *F0_METRIC_KEYS,
    *REFERENCE_METRIC_KEYS,
    "speaker_similarity",
)


def signal_config() -> dict[str, Any]:
    """Return the fixed analysis settings, recorded in the metrics provenance."""
    return {
        "pause": {
            "frame_ms": PAUSE_FRAME_MS,
            "threshold_db": SILENCE_THRESHOLD_DB,
            "min_pause_ms": MIN_PAUSE_MS,
        },
        "f0": {
            "method": "normalized_autocorrelation",
            "fmin_hz": F0_MIN_HZ,
            "fmax_hz": F0_MAX_HZ,
            "frame_ms": F0_FRAME_MS,
            "hop_ms": F0_HOP_MS,
            "voicing_threshold": VOICING_THRESHOLD,
            "energy_threshold_db": SILENCE_THRESHOLD_DB,
        },
        "alignment": {
            "method": "dtw",
            "feature": "log_magnitude_spectrum",
            "distance": "euclidean",
            "step_pattern": "symmetric (diagonal, insertion, deletion; unit weights)",
            "frame_ms": F0_FRAME_MS,
            "hop_ms": F0_HOP_MS,
            "max_dtw_cells": MAX_DTW_CELLS,
            "fallback": "linear",
        },
        "high_band": {
            "cutoff_hz": HIGH_BAND_HZ,
            "magnitude_floor_db": 20 * math.log10(MAGNITUDE_FLOOR),
            "frames": "reference frames above the silence threshold",
        },
    }


def read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    """Read a mono 16-bit PCM WAV as float64 in [-1, 1)."""
    with wave.open(str(path), "rb") as wav_file:
        if wav_file.getnchannels() != 1 or wav_file.getsampwidth() != 2:
            raise ValueError("expected mono 16-bit WAV")
        rate = wav_file.getframerate()
        frames = wav_file.readframes(wav_file.getnframes())
    return np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0, rate


def _db(value: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return 20.0 * np.log10(value)


# ---------------------------------------------------------------------------
# Pauses
# ---------------------------------------------------------------------------


def pause_stats(
    signal: np.ndarray,
    sample_rate: int,
    *,
    frame_ms: float = PAUSE_FRAME_MS,
    threshold_db: float = SILENCE_THRESHOLD_DB,
    min_pause_ms: float = MIN_PAUSE_MS,
) -> dict[str, Any]:
    """Leading / trailing silence, the speech span and the internal pauses."""
    frame = max(1, round(sample_rate * frame_ms / 1000.0))
    count = len(signal) // frame
    result: dict[str, Any] = dict.fromkeys(PAUSE_METRIC_KEYS)
    result["na_reasons"] = {}
    if count == 0:
        for key in PAUSE_METRIC_KEYS:
            result["na_reasons"][key] = "audio_too_short"
        return result
    frames = np.asarray(signal[: count * frame]).reshape(count, frame)
    speech = _db(np.sqrt(np.mean(frames**2, axis=1))) >= threshold_db
    indices = np.flatnonzero(speech)
    if indices.size == 0:
        for key in PAUSE_METRIC_KEYS:
            result["na_reasons"][key] = "no_speech_frames"
        return result
    frame_sec = frame / sample_rate
    first, last = int(indices[0]), int(indices[-1])
    pauses = []
    run = 0
    for is_speech in speech[first : last + 1]:
        if is_speech:
            if run:
                pauses.append(run)
            run = 0
        else:
            run += 1
    min_frames = min_pause_ms / 1000.0 / frame_sec
    pauses = [length * frame_sec for length in pauses if length >= min_frames - 1e-9]
    result.update(
        {
            "speech_span_sec": (last - first + 1) * frame_sec,
            "leading_silence_sec": first * frame_sec,
            "trailing_silence_sec": (count - 1 - last) * frame_sec,
            "pause_count": len(pauses),
            "pause_total_sec": float(sum(pauses)),
            "pause_max_sec": float(max(pauses)) if pauses else 0.0,
        }
    )
    return result


# ---------------------------------------------------------------------------
# F0 / voicing
# ---------------------------------------------------------------------------


def _frames(signal: np.ndarray, sample_rate: int) -> tuple[np.ndarray, int, int]:
    length = max(1, round(sample_rate * F0_FRAME_MS / 1000.0))
    hop = max(1, round(sample_rate * F0_HOP_MS / 1000.0))
    signal = np.asarray(signal, dtype=np.float64)
    if signal.size < length:
        signal = np.pad(signal, (0, length - signal.size))
    count = 1 + (signal.size - length) // hop
    index = np.arange(length)[None, :] + hop * np.arange(count)[:, None]
    return signal[index], length, hop


def f0_track(
    signal: np.ndarray,
    sample_rate: int,
    *,
    fmin: float = F0_MIN_HZ,
    fmax: float = F0_MAX_HZ,
    voicing_threshold: float = VOICING_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-frame F0 (Hz, 0 when unvoiced) and the voiced flags."""
    frames, length, _ = _frames(signal, sample_rate)
    frames = frames - frames.mean(axis=1, keepdims=True)
    min_lag = max(1, math.floor(sample_rate / fmax))
    max_lag = min(length - 2, math.ceil(sample_rate / fmin))
    spectrum = np.fft.rfft(frames, n=2 * length, axis=1)
    autocorr = np.fft.irfft(np.abs(spectrum) ** 2, n=2 * length, axis=1)
    lags = np.arange(max_lag + 2)
    energy = np.cumsum(frames**2, axis=1)
    total = energy[:, -1:]
    # Energy of x[lag:N] (tail) and of x[0:N-lag] (head) for each lag, for the
    # normalized cross-correlation of the frame with itself shifted by lag.
    tail = np.concatenate([total, total - energy[:, :-1]], axis=1)[:, : max_lag + 2]
    head = energy[:, ::-1][:, : max_lag + 2]
    head = np.concatenate([total, head[:, 1:]], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        nccf = autocorr[:, lags] / np.sqrt(head * tail)
    nccf = np.nan_to_num(nccf, nan=0.0, posinf=0.0, neginf=0.0)
    rms_db = _db(np.sqrt(np.mean(frames**2, axis=1)))
    f0 = np.zeros(len(frames))
    voiced = np.zeros(len(frames), dtype=bool)
    for index, row in enumerate(nccf):
        if rms_db[index] < SILENCE_THRESHOLD_DB:
            continue
        window = row[min_lag : max_lag + 1]
        best = float(window.max())
        if best < voicing_threshold:
            continue
        # The smallest lag whose peak is close to the best one avoids picking
        # a multiple of the period (an octave too low).
        candidates = np.flatnonzero(window >= OCTAVE_PICK_RATIO * best)
        lag = int(candidates[0]) + min_lag
        while lag + 1 <= max_lag and row[lag + 1] > row[lag]:
            lag += 1
        left, centre, right = row[lag - 1], row[lag], row[lag + 1]
        denominator = left - 2 * centre + right
        offset = 0.5 * (left - right) / denominator if denominator else 0.0
        f0[index] = sample_rate / (lag + float(np.clip(offset, -0.5, 0.5)))
        voiced[index] = True
    return f0, voiced


def f0_summary(f0: np.ndarray, voiced: np.ndarray) -> dict[str, Any]:
    result: dict[str, Any] = dict.fromkeys(F0_METRIC_KEYS)
    result["na_reasons"] = {}
    if voiced.size == 0:
        for key in F0_METRIC_KEYS:
            result["na_reasons"][key] = "audio_too_short"
        return result
    result["voiced_ratio"] = float(voiced.mean())
    values = f0[voiced]
    if values.size == 0:
        for key in ("f0_mean_hz", "f0_std_hz", "f0_median_hz"):
            result["na_reasons"][key] = "no_voiced_frames"
        return result
    result.update(
        {
            "f0_mean_hz": float(values.mean()),
            "f0_std_hz": float(values.std()),
            "f0_median_hz": float(np.median(values)),
        }
    )
    return result


# ---------------------------------------------------------------------------
# Reference-based metrics
# ---------------------------------------------------------------------------


def _log_spectrum(signal: np.ndarray, sample_rate: int) -> tuple[np.ndarray, int]:
    frames, length, _ = _frames(signal, sample_rate)
    n_fft = 1 << (length - 1).bit_length()
    magnitude = np.abs(np.fft.rfft(frames * np.hanning(length), n=n_fft, axis=1))
    return 20.0 * np.log10(np.maximum(magnitude / (length / 2), MAGNITUDE_FLOOR)), n_fft


def _dtw_path(cost: np.ndarray) -> list[tuple[int, int]]:
    rows, cols = cost.shape
    total = np.full((rows + 1, cols + 1), np.inf)
    total[0, 0] = 0.0
    for i in range(1, rows + 1):
        previous = total[i - 1]
        current = total[i]
        row_cost = cost[i - 1]
        for j in range(1, cols + 1):
            current[j] = row_cost[j - 1] + min(
                previous[j - 1], previous[j], current[j - 1]
            )
    path = []
    i, j = rows, cols
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        steps = (
            (total[i - 1, j - 1], i - 1, j - 1),
            (total[i - 1, j], i - 1, j),
            (total[i, j - 1], i, j - 1),
        )
        _, i, j = min(steps, key=lambda step: step[0])
    path.reverse()
    return path


def _linear_path(rows: int, cols: int) -> list[tuple[int, int]]:
    steps = max(rows, cols)
    if steps == 1:
        return [(0, 0)]
    return [
        (round(k * (rows - 1) / (steps - 1)), round(k * (cols - 1) / (steps - 1)))
        for k in range(steps)
    ]


def reference_metrics(
    reference: np.ndarray,
    reference_rate: int,
    hypothesis: np.ndarray,
    hypothesis_rate: int,
    *,
    high_band_hz: float = HIGH_BAND_HZ,
    max_dtw_cells: int = MAX_DTW_CELLS,
) -> dict[str, Any]:
    """F0 RMSE (cents), VUV error and high-band LSD after time alignment."""
    result: dict[str, Any] = dict.fromkeys(REFERENCE_METRIC_KEYS)
    result["na_reasons"] = {}
    result["alignment"] = None
    if reference_rate != hypothesis_rate:
        for key in REFERENCE_METRIC_KEYS:
            result["na_reasons"][key] = "sample_rate_mismatch"
        return result
    sample_rate = reference_rate
    ref_spec, n_fft = _log_spectrum(reference, sample_rate)
    hyp_spec, _ = _log_spectrum(hypothesis, sample_rate)
    rows, cols = len(ref_spec), len(hyp_spec)
    alignment: dict[str, Any] = {
        "method": "dtw",
        "feature": "log_magnitude_spectrum",
        "distance": "euclidean",
        "frame_ms": F0_FRAME_MS,
        "hop_ms": F0_HOP_MS,
        "n_fft": n_fft,
        "high_band_hz": high_band_hz,
        "frames_reference": rows,
        "frames_hypothesis": cols,
    }
    if rows * cols > max_dtw_cells:
        alignment["method"] = "linear"
        alignment["dtw_skipped_reason"] = "too_many_cells"
        path = _linear_path(rows, cols)
    else:
        diff = ref_spec[:, None, :] - hyp_spec[None, :, :]
        path = _dtw_path(np.sqrt(np.sum(diff * diff, axis=2)))
    alignment["path_length"] = len(path)
    result["alignment"] = alignment
    ref_index = np.array([i for i, _ in path])
    hyp_index = np.array([j for _, j in path])

    ref_f0, ref_voiced = f0_track(reference, sample_rate)
    hyp_f0, hyp_voiced = f0_track(hypothesis, sample_rate)
    ref_v = ref_voiced[ref_index]
    hyp_v = hyp_voiced[hyp_index]
    result["vuv_error_rate"] = float(np.mean(ref_v != hyp_v))
    both = ref_v & hyp_v
    if both.any():
        cents = 1200.0 * np.log2(hyp_f0[hyp_index][both] / ref_f0[ref_index][both])
        result["f0_rmse_cents"] = float(np.sqrt(np.mean(cents**2)))
    else:
        result["na_reasons"]["f0_rmse_cents"] = "no_jointly_voiced_frames"

    frames, _, _ = _frames(reference, sample_rate)
    ref_speech = _db(np.sqrt(np.mean(frames**2, axis=1))) >= SILENCE_THRESHOLD_DB
    bins = np.fft.rfftfreq(n_fft, 1.0 / sample_rate) >= high_band_hz
    selected = ref_speech[ref_index]
    if not bins.any():
        result["na_reasons"]["high_band_lsd_db"] = "no_bins_above_cutoff"
    elif not selected.any():
        result["na_reasons"]["high_band_lsd_db"] = "no_speech_frames"
    else:
        delta = (
            ref_spec[ref_index[selected]][:, bins]
            - hyp_spec[hyp_index[selected]][:, bins]
        )
        result["high_band_lsd_db"] = float(np.mean(np.sqrt(np.mean(delta**2, axis=1))))
    return result


# ---------------------------------------------------------------------------
# Speaker similarity
# ---------------------------------------------------------------------------


def cosine_similarity(left: Any, right: Any) -> tuple[float | None, str | None]:
    """Return ``(similarity, None)`` or ``(None, reason)``."""
    if not isinstance(left, (list, tuple)) or not isinstance(right, (list, tuple)):
        return None, "non_numeric_embedding"
    if not left or not right:
        return None, "empty_embedding"
    for value in (*left, *right):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None, "non_numeric_embedding"
    if len(left) != len(right):
        return None, "embedding_dimension_mismatch"
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return None, "non_finite_embedding"
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    if norm == 0.0:
        return None, "zero_norm_embedding"
    return float(np.dot(a, b) / norm), None


# ---------------------------------------------------------------------------
# File-level entry point
# ---------------------------------------------------------------------------


def compute_signal_metrics(
    wav_path: Path,
    *,
    reference_path: Path | None = None,
    speaker_embedding: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure one synthesized WAV; ``metrics`` always has every key."""
    signal, sample_rate = read_wav_mono(Path(wav_path))
    metrics: dict[str, Any] = dict.fromkeys(SIGNAL_METRIC_KEYS)
    na_reasons: dict[str, str] = {}

    pauses = pause_stats(signal, sample_rate)
    f0, voiced = f0_track(signal, sample_rate)
    summary = f0_summary(f0, voiced)
    for part in (pauses, summary):
        na_reasons.update(part.pop("na_reasons"))
        metrics.update(part)

    alignment = None
    if reference_path is None:
        for key in REFERENCE_METRIC_KEYS:
            na_reasons[key] = "no_reference_audio"
    else:
        try:
            reference, reference_rate = read_wav_mono(Path(reference_path))
        except (OSError, EOFError, ValueError, wave.Error):
            for key in REFERENCE_METRIC_KEYS:
                na_reasons[key] = "reference_audio_unreadable"
        else:
            referenced = reference_metrics(
                reference, reference_rate, signal, sample_rate
            )
            alignment = referenced.pop("alignment")
            na_reasons.update(referenced.pop("na_reasons"))
            metrics.update(referenced)

    if speaker_embedding is None:
        na_reasons["speaker_similarity"] = "no_speaker_embedding"
    elif not isinstance(speaker_embedding, dict) or not {
        "reference",
        "synthesized",
    } <= set(speaker_embedding):
        na_reasons["speaker_similarity"] = "speaker_embedding_incomplete"
    else:
        value, reason = cosine_similarity(
            speaker_embedding["reference"], speaker_embedding["synthesized"]
        )
        metrics["speaker_similarity"] = value
        if reason is not None:
            na_reasons["speaker_similarity"] = reason

    return {"metrics": metrics, "na_reasons": na_reasons, "alignment": alignment}
