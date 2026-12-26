#!/usr/bin/env python3
"""Compute automatic metrics for benchmark audio samples.

Reads WAV files from the samples directory and computes:
- Audio duration (seconds)
- File size (bytes)
- Sample rate verification (22050 Hz expected)
- RTF from generation_results.json (if available)
- UTMOS automatic quality score (optional, requires --utmos)

A missing RTF or a failed UTMOS score is written as ``null`` for that sample
and left out of the aggregate mean / std / min / max; the aggregate reports
how many values were used (``<metric>_n``) and how many were missing
(``<metric>_missing``).

Usage:
    uv run python tools/benchmark/compute_metrics.py \
        --samples-dir /tmp/mos_samples/ \
        --output metrics.json

    # With UTMOS automatic quality score
    uv run python tools/benchmark/compute_metrics.py \
        --samples-dir /tmp/mos_samples/ \
        --output metrics.json \
        --utmos
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np


_LOGGER = logging.getLogger("benchmark.compute_metrics")

EXPECTED_SAMPLE_RATE = 22050


def _is_valid_utmos_score(score: float | None) -> bool:
    """Return whether a score can contribute to UTMOS aggregates."""
    if score is None:
        return False
    return bool(np.isfinite(score) and score >= 0.0)


def _valid_rtf(value: object) -> float | None:
    """Return a measured RTF, or None for an absent / sentinel / invalid value.

    Older tools wrote ``-1.0`` (failure) or ``0.0`` (zero-length audio) in
    place of a missing RTF; neither is a measurement, as in
    ``scripts/check_benchmark_json.py``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        return None
    return value


def _load_rtf_lookup(path: Path) -> dict[str, float | None]:
    """Read generation_results.json into ``model/language/text_id -> RTF``."""
    with open(path, encoding="utf-8") as f:
        gen_data = json.load(f)
    lookup: dict[str, float | None] = {}
    for r in gen_data.get("results", []):
        key = f"{r['model']}/{r['language']}/{r['text_id']}"
        lookup[key] = _valid_rtf(r.get("rtf"))
    return lookup


# Metrics that may be missing for a sample. Their aggregates also report the
# number of values used and the number missing.
_OPTIONAL_METRICS = ("rtf", "utmos")
_AGGREGATED_METRICS = (
    "duration_sec",
    "file_size_bytes",
    "rms_db",
    "peak_db",
    "silence_ratio",
    *_OPTIONAL_METRICS,
)


def _aggregate_metrics(per_sample_metrics: list[dict]) -> list[dict]:
    """Aggregate per-sample rows by (model, language), skipping None values.

    An optional metric that is absent from every row of a group (RTF without
    generation_results.json, UTMOS without --utmos) is not reported. Otherwise
    ``<metric>_n`` / ``<metric>_missing`` count the used and missing values,
    and mean / std / min / max use only the measured values.
    """
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for m in per_sample_metrics:
        groups[(m["model"], m["language"])].append(m)

    aggregate_metrics: list[dict] = []
    for (model, lang), rows in sorted(groups.items()):
        agg: dict = {"model": model, "language": lang, "n_samples": len(rows)}
        for metric_name in _AGGREGATED_METRICS:
            if metric_name in _OPTIONAL_METRICS and not any(
                metric_name in row for row in rows
            ):
                continue
            values = [
                float(row[metric_name])
                for row in rows
                if row.get(metric_name) is not None
            ]
            if metric_name in _OPTIONAL_METRICS:
                agg[f"{metric_name}_n"] = len(values)
                agg[f"{metric_name}_missing"] = len(rows) - len(values)
            elif len(values) < len(rows):
                # e.g. rms_db of a zero-length clip
                agg[f"{metric_name}_missing"] = len(rows) - len(values)
            if values:
                agg[f"{metric_name}_mean"] = round(float(np.mean(values)), 4)
                agg[f"{metric_name}_std"] = round(float(np.std(values)), 4)
                agg[f"{metric_name}_min"] = round(min(values), 4)
                agg[f"{metric_name}_max"] = round(max(values), 4)
        aggregate_metrics.append(agg)
    return aggregate_metrics


# ---------------------------------------------------------------------------
# Audio analysis utilities
# ---------------------------------------------------------------------------


def _read_wav_info(wav_path: Path) -> dict:
    """Read WAV file and return metadata + raw audio data."""
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        frame_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw_data = wf.readframes(n_frames)

    duration_sec = n_frames / frame_rate if frame_rate > 0 else 0.0
    file_size = wav_path.stat().st_size

    # Convert to float32 for analysis
    if sample_width == 2:
        audio = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        audio = (
            np.frombuffer(raw_data, dtype=np.int32).astype(np.float32) / 2147483648.0
        )
    else:
        audio = np.frombuffer(raw_data, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0

    # Handle multi-channel: take first channel
    if n_channels > 1:
        audio = audio[::n_channels]

    return {
        "duration_sec": round(duration_sec, 4),
        "file_size_bytes": file_size,
        "sample_rate": frame_rate,
        "n_channels": n_channels,
        "sample_width": sample_width,
        "n_frames": n_frames,
        "audio_float32": audio,
        "sample_rate_ok": frame_rate == EXPECTED_SAMPLE_RATE,
    }


def _compute_rms_db(audio: np.ndarray) -> float | None:
    """Compute RMS level in dB (None for an empty clip)."""
    if len(audio) == 0:
        return None
    rms = np.sqrt(np.mean(audio**2))
    if rms < 1e-10:
        return -100.0
    return round(float(20.0 * np.log10(rms)), 2)


def _compute_peak_db(audio: np.ndarray) -> float | None:
    """Compute peak level in dB (None for an empty clip)."""
    if len(audio) == 0:
        return None
    peak = np.max(np.abs(audio))
    if peak < 1e-10:
        return -100.0
    return round(float(20.0 * np.log10(peak)), 2)


def _compute_silence_ratio(
    audio: np.ndarray, threshold_db: float = -40.0
) -> float | None:
    """Compute the ratio of silent frames (below threshold) to total frames.

    Uses 10ms frame analysis. An empty clip has no ratio (None).
    """
    if len(audio) == 0:
        return None

    frame_size = int(EXPECTED_SAMPLE_RATE * 0.01)  # 10ms frames
    n_frames = len(audio) // frame_size
    if n_frames == 0:
        return None

    threshold_linear = 10.0 ** (threshold_db / 20.0)
    silent_frames = 0
    for i in range(n_frames):
        frame = audio[i * frame_size : (i + 1) * frame_size]
        rms = np.sqrt(np.mean(frame**2))
        if rms < threshold_linear:
            silent_frames += 1

    return round(silent_frames / n_frames, 4)


# ---------------------------------------------------------------------------
# UTMOS (optional)
# ---------------------------------------------------------------------------


def _compute_utmos_scores(
    wav_paths: list[Path],
) -> dict[str, float | None]:
    """Compute UTMOS scores for a list of WAV files.

    Requires torch and the UTMOS model (downloaded on first use).
    Returns {str(wav_path): utmos_score}; a file whose scoring failed maps to
    None.
    """
    try:
        import torch  # noqa: PLC0415
    except ImportError:
        _LOGGER.error(
            "UTMOS requires torch, soundfile and soxr. "
            "Install with: pip install torch soundfile soxr"
        )
        return {}

    _LOGGER.info("Loading UTMOS model...")
    try:
        predictor = torch.hub.load(
            "tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True
        )
    except Exception as e:
        _LOGGER.error("Failed to load UTMOS model: %s", e)
        return {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor = predictor.to(device)
    predictor.eval()

    results: dict[str, float | None] = {}
    for i, wav_path in enumerate(wav_paths):
        try:
            audio, sample_rate = _load_utmos_audio(wav_path)
            # Take first channel before converting to a batched tensor.
            waveform = torch.from_numpy(audio).unsqueeze(0).to(device)
            with torch.no_grad():
                score = predictor(waveform, sr=sample_rate)
            score_value = float(score.item())
            if not _is_valid_utmos_score(score_value):
                raise ValueError(f"UTMOS returned an invalid score: {score_value!r}")
            results[str(wav_path)] = round(score_value, 4)
            if (i + 1) % 10 == 0:
                _LOGGER.info("UTMOS progress: %d / %d", i + 1, len(wav_paths))
        except Exception as e:
            _LOGGER.warning("UTMOS failed for %s: %s", wav_path, e)
            results[str(wav_path)] = None

    _LOGGER.info(
        "UTMOS computation complete: %d successful / %d files",
        sum(_is_valid_utmos_score(score) for score in results.values()),
        len(wav_paths),
    )
    return results


def _load_utmos_audio(wav_path: Path) -> tuple[np.ndarray, int]:
    """Read one WAV for UTMOS without torchaudio's torchcodec dependency.

    UTMOS expects a mono 16 kHz waveform.  ``soundfile`` handles the WAV
    container directly; the first channel is selected before optional
    resampling so this preserves the old ``torchaudio.load()[0:1]`` behavior.
    """
    import soundfile as sf  # noqa: PLC0415

    audio, sample_rate = sf.read(str(wav_path), dtype="float32", always_2d=True)
    first_channel = np.asarray(audio[:, 0], dtype=np.float32)
    if sample_rate != 16000:
        import soxr  # noqa: PLC0415

        first_channel = np.asarray(
            soxr.resample(first_channel, sample_rate, 16000), dtype=np.float32
        )
    return first_channel, 16000


# ---------------------------------------------------------------------------
# Directory scanning
# ---------------------------------------------------------------------------


def _scan_samples_dir(samples_dir: Path) -> list[dict]:
    """Scan samples directory for WAV files.

    Expected structure: {samples_dir}/{model_name}/{lang}/{text_id}.wav
    """
    samples = []
    if not samples_dir.exists():
        _LOGGER.error("Samples directory does not exist: %s", samples_dir)
        return samples

    for model_dir in sorted(samples_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        model_name = model_dir.name
        for lang_dir in sorted(model_dir.iterdir()):
            if not lang_dir.is_dir():
                continue
            lang = lang_dir.name
            for wav_file in sorted(lang_dir.glob("*.wav")):
                text_id = wav_file.stem
                samples.append(
                    {
                        "model": model_name,
                        "language": lang,
                        "text_id": text_id,
                        "wav_path": wav_file,
                    }
                )

    return samples


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute automatic metrics for benchmark audio samples.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
    uv run python tools/benchmark/compute_metrics.py \\
        --samples-dir /tmp/mos_samples/ \\
        --output metrics.json

    # With UTMOS automatic quality score
    uv run python tools/benchmark/compute_metrics.py \\
        --samples-dir /tmp/mos_samples/ \\
        --output metrics.json \\
        --utmos
""",
    )
    parser.add_argument(
        "--samples-dir",
        type=Path,
        required=True,
        help="Directory containing generated WAV samples",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("metrics.json"),
        help="Output path for metrics JSON (default: metrics.json)",
    )
    parser.add_argument(
        "--utmos",
        action="store_true",
        help="Compute UTMOS automatic quality scores (requires torch, soundfile, soxr)",
    )
    parser.add_argument(
        "--generation-results",
        type=Path,
        default=None,
        help="Path to generation_results.json for RTF data (default: auto-detect in samples-dir)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # Scan for samples
    samples = _scan_samples_dir(args.samples_dir)
    if not samples:
        _LOGGER.error("No WAV files found in %s", args.samples_dir)
        sys.exit(1)

    _LOGGER.info("Found %d WAV samples", len(samples))

    # Load generation results for RTF data
    gen_results_path = args.generation_results
    if gen_results_path is None:
        gen_results_path = args.samples_dir / "generation_results.json"
    rtf_lookup: dict[str, float | None] | None = None
    if gen_results_path.exists():
        rtf_lookup = _load_rtf_lookup(gen_results_path)
        _LOGGER.info(
            "Loaded RTF data for %d samples (%d without a measured RTF)",
            len(rtf_lookup),
            sum(value is None for value in rtf_lookup.values()),
        )

    # Compute UTMOS if requested
    utmos_scores: dict[str, float | None] = {}
    if args.utmos:
        wav_paths = [s["wav_path"] for s in samples]
        utmos_scores = _compute_utmos_scores(wav_paths)
        failed_utmos = len(wav_paths) - sum(
            _is_valid_utmos_score(score) for score in utmos_scores.values()
        )
        _LOGGER.info("UTMOS failures: %d / %d files", failed_utmos, len(wav_paths))
        if failed_utmos == len(wav_paths):
            _LOGGER.error(
                "UTMOS failed for every WAV; refusing to write a metrics report"
            )
            sys.exit(1)

    # Compute metrics for each sample
    per_sample_metrics: list[dict] = []
    sample_rate_issues: list[str] = []

    for sample in samples:
        wav_path = sample["wav_path"]
        wav_info = _read_wav_info(wav_path)
        audio = wav_info.pop("audio_float32")

        # Audio analysis
        rms_db = _compute_rms_db(audio)
        peak_db = _compute_peak_db(audio)
        silence_ratio = _compute_silence_ratio(audio)

        # Sample rate check
        if not wav_info["sample_rate_ok"]:
            sample_rate_issues.append(
                f"{wav_path}: expected {EXPECTED_SAMPLE_RATE}Hz, got {wav_info['sample_rate']}Hz"
            )

        # RTF from generation results (None: not measured for this sample)
        rtf_key = f"{sample['model']}/{sample['language']}/{sample['text_id']}"
        rtf = None if rtf_lookup is None else rtf_lookup.get(rtf_key)

        # UTMOS (None: scoring failed or no score for this file)
        utmos = utmos_scores.get(str(wav_path))
        if not _is_valid_utmos_score(utmos):
            utmos = None

        metric = {
            "model": sample["model"],
            "language": sample["language"],
            "text_id": sample["text_id"],
            "wav_path": str(wav_path),
            "duration_sec": wav_info["duration_sec"],
            "file_size_bytes": wav_info["file_size_bytes"],
            "sample_rate": wav_info["sample_rate"],
            "sample_rate_ok": wav_info["sample_rate_ok"],
            "rms_db": rms_db,
            "peak_db": peak_db,
            "silence_ratio": silence_ratio,
        }
        if rtf_lookup is not None:
            metric["rtf"] = rtf
        if args.utmos:
            metric["utmos"] = utmos

        per_sample_metrics.append(metric)

    # Compute aggregate metrics by model x language
    aggregate_metrics = _aggregate_metrics(per_sample_metrics)

    # Build output report
    report = {
        "samples_dir": str(args.samples_dir),
        "total_samples": len(per_sample_metrics),
        "expected_sample_rate": EXPECTED_SAMPLE_RATE,
        "sample_rate_issues": sample_rate_issues,
        "utmos_enabled": args.utmos,
        "aggregate_metrics": aggregate_metrics,
        "per_sample_metrics": per_sample_metrics,
    }

    # Write output
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    _LOGGER.info("Metrics written to %s", args.output)

    # Print summary
    print("\n=== Metrics Summary ===")
    header = f"{'Model':<30} {'Lang':<6} {'N':<5} {'Dur(s)':<10} {'Size(KB)':<10}"
    show_rtf = any("rtf_n" in a for a in aggregate_metrics)
    show_utmos = any("utmos_n" in a for a in aggregate_metrics)
    if show_rtf:
        header += f" {'RTF':<10} {'RTF miss':<9}"
    if show_utmos:
        header += f" {'UTMOS':<10} {'UTMOS miss':<10}"
    print(header)
    print("-" * len(header))

    for agg in aggregate_metrics:
        line = (
            f"{agg['model']:<30} "
            f"{agg['language']:<6} "
            f"{agg['n_samples']:<5} "
            f"{agg.get('duration_sec_mean', 0):<10.2f} "
            f"{agg.get('file_size_bytes_mean', 0) / 1024:<10.1f}"
        )
        if show_rtf:
            rtf_text = f"{agg['rtf_mean']:.4f}" if "rtf_mean" in agg else "n/a"
            line += f" {rtf_text:<10} {agg.get('rtf_missing', 0):<9}"
        if show_utmos:
            utmos_text = f"{agg['utmos_mean']:.2f}" if "utmos_mean" in agg else "n/a"
            line += f" {utmos_text:<10} {agg.get('utmos_missing', 0):<10}"
        print(line)

    # Warnings
    if sample_rate_issues:
        print(
            f"\nWARNING: {len(sample_rate_issues)} files have unexpected sample rates:"
        )
        for issue in sample_rate_issues[:5]:
            print(f"  {issue}")
        if len(sample_rate_issues) > 5:
            print(f"  ... and {len(sample_rate_issues) - 5} more")


if __name__ == "__main__":
    main()
