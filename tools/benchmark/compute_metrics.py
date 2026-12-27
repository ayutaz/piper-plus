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

With ``generation_results.json`` the aggregate also reports the RTF p50 / p95
across samples and the latency p50 / p95 across every measured run, and the
report carries the generator's ``measurement_conditions`` and per-model size /
peak RSS. ``--compare-baseline`` compares two reports per model x language
(see :func:`compare_metrics`).

Usage:
    uv run python tools/benchmark/compute_metrics.py \
        --samples-dir /tmp/mos_samples/ \
        --output metrics.json

    # With UTMOS automatic quality score
    uv run python tools/benchmark/compute_metrics.py \
        --samples-dir /tmp/mos_samples/ \
        --output metrics.json \
        --utmos

    # Per-language comparison of two reports
    uv run python tools/benchmark/compute_metrics.py \
        --compare-baseline baseline-metrics.json \
        --compare-candidate metrics.json \
        --compare-output comparison.json \
        --compare-markdown comparison.md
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


def _valid_latencies(value: object) -> list[float] | None:
    """Return the measured latencies of a sample, or None when absent."""
    if not isinstance(value, list):
        return None
    latencies = [
        float(v)
        for v in value
        if not isinstance(v, bool)
        and isinstance(v, (int, float))
        and math.isfinite(v)
        and v > 0.0
    ]
    return latencies or None


def _load_generation_results(path: Path) -> tuple[dict[str, dict], dict]:
    """Read generation_results.json.

    Returns ``model/language/text_id -> {"rtf", "latency_sec", "text"}`` and
    the run-level ``measurement_conditions`` / ``models`` blocks (only those
    present in the file).
    """
    with open(path, encoding="utf-8") as f:
        gen_data = json.load(f)
    lookup: dict[str, dict] = {}
    for r in gen_data.get("results", []):
        key = f"{r['model']}/{r['language']}/{r['text_id']}"
        lookup[key] = {
            "rtf": _valid_rtf(r.get("rtf")),
            "latency_sec": _valid_latencies(r.get("latency_sec")),
            "text": r.get("text"),
        }
    meta = {
        key: gen_data[key]
        for key in ("measurement_conditions", "models")
        if key in gen_data
    }
    return lookup, meta


def _percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolation percentile (numpy's default); None when empty."""
    ordered = sorted(values)
    if not ordered:
        return None
    rank = (len(ordered) - 1) * q / 100.0
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)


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
            if metric_name == "rtf":
                # Percentiles across samples; None (not 0) when nothing measured.
                for q in (50, 95):
                    value = _percentile(values, q)
                    agg[f"rtf_p{q}"] = None if value is None else round(value, 4)
        if any("latency_sec" in row for row in rows):
            # Every measured run of every sample in the group.
            latencies = [
                float(v) for row in rows for v in (row.get("latency_sec") or [])
            ]
            agg["latency_sec_n"] = len(latencies)
            agg["latency_sec_missing"] = sum(
                1 for row in rows if not row.get("latency_sec")
            )
            for q in (50, 95):
                value = _percentile(latencies, q)
                agg[f"latency_sec_p{q}"] = None if value is None else round(value, 6)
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
# Per-language comparison
# ---------------------------------------------------------------------------

# metric -> (direction, threshold, kind). direction: "increase" (a rise is a
# regression), "drop" (a fall is), or "either". kind: "absolute" compares the
# delta, "relative" compares delta / baseline.
_COMPARE_RULES: dict[str, tuple[str, str]] = {
    "rtf_p50": ("increase", "relative"),
    "rtf_p95": ("increase", "relative"),
    "latency_sec_p50": ("increase", "relative"),
    "latency_sec_p95": ("increase", "relative"),
    "utmos_mean": ("drop", "absolute"),
    "silence_ratio_mean": ("increase", "absolute"),
    "rms_db_mean": ("either", "absolute"),
    "duration_sec_mean": ("either", "relative"),
}
DEFAULT_COMPARE_THRESHOLDS: dict[str, float] = {
    "rtf_p50": 0.10,
    "rtf_p95": 0.10,
    "latency_sec_p50": 0.10,
    "latency_sec_p95": 0.10,
    "utmos_mean": 0.10,
    "silence_ratio_mean": 0.05,
    "rms_db_mean": 3.0,
    "duration_sec_mean": 0.15,
}
# Measurement conditions that must match for timings to be comparable.
_CONDITION_KEYS = (
    "warmup",
    "repeats",
    "intra_op_threads",
    "inter_op_threads",
    "onnxruntime_version",
)
# Per-sample values whose loss is counted as missing.
_SAMPLE_VALUE_KEYS = (
    "rtf",
    "utmos",
    "rms_db",
    "peak_db",
    "silence_ratio",
    "duration_sec",
)


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _compare_value(
    metric: str, base: float | None, cand: float | None, threshold: float
) -> dict:
    direction, kind = _COMPARE_RULES[metric]
    entry = {
        "baseline": base,
        "candidate": cand,
        "delta": None,
        "relative_delta": None,
        "threshold": threshold,
        "threshold_kind": kind,
        "direction": direction,
        "regressed": False,
        "missing": False,
    }
    if base is None:
        return entry  # nothing to regress from (a new metric)
    if cand is None:
        entry["missing"] = True
        entry["regressed"] = True
        return entry
    delta = cand - base
    relative = delta / abs(base) if base != 0 else None
    entry["delta"] = round(delta, 6)
    entry["relative_delta"] = None if relative is None else round(relative, 6)
    change = delta if kind == "absolute" else relative
    if change is None:
        return entry
    if direction == "increase":
        entry["regressed"] = change >= threshold
    elif direction == "drop":
        entry["regressed"] = -change >= threshold
    else:
        entry["regressed"] = abs(change) >= threshold
    return entry


def _rows_for(report: dict, key: str, model: str | None) -> list[dict]:
    return [
        row
        for row in report.get(key, [])
        if isinstance(row, dict) and (model is None or row.get("model") == model)
    ]


def compare_metrics(
    baseline: dict,
    candidate: dict,
    thresholds: dict | None = None,
    *,
    baseline_model: str | None = None,
    candidate_model: str | None = None,
) -> dict:
    """Compare two compute_metrics.py reports per model x language.

    A language is ``regressed`` when one of its aggregate metrics crosses its
    threshold, even if the mean over all languages did not move. A value,
    sample or language the baseline has and the candidate lacks is counted as
    ``missing`` and as a regression (never as 0). ``input_mismatch`` lists
    differing measurement conditions, sample sets (a sample only the
    candidate has) and texts; timings from such runs are not comparable.

    ``baseline_model`` / ``candidate_model`` compare two models (for example
    two entries of one run); the groups are then keyed by the candidate model.
    """
    limits = {**DEFAULT_COMPARE_THRESHOLDS, **(thresholds or {})}
    unknown = sorted(set(limits) - set(_COMPARE_RULES))
    if unknown:
        raise ValueError(f"unknown comparison metric(s): {', '.join(unknown)}")

    def model_key(model: str) -> str:
        return candidate_model if candidate_model is not None else model

    base_aggs = {
        (model_key(a["model"]), a["language"]): a
        for a in _rows_for(baseline, "aggregate_metrics", baseline_model)
    }
    cand_aggs = {
        (a["model"], a["language"]): a
        for a in _rows_for(candidate, "aggregate_metrics", candidate_model)
    }
    base_samples = {
        (model_key(r["model"]), r["language"], str(r["text_id"])): r
        for r in _rows_for(baseline, "per_sample_metrics", baseline_model)
    }
    cand_samples = {
        (r["model"], r["language"], str(r["text_id"])): r
        for r in _rows_for(candidate, "per_sample_metrics", candidate_model)
    }

    input_mismatch: list[dict] = []
    base_cond = baseline.get("measurement_conditions")
    cand_cond = candidate.get("measurement_conditions")
    if isinstance(base_cond, dict) and isinstance(cand_cond, dict):
        for key in _CONDITION_KEYS:
            if base_cond.get(key) != cand_cond.get(key):
                input_mismatch.append(
                    {
                        "field": f"measurement_conditions.{key}",
                        "baseline": base_cond.get(key),
                        "candidate": cand_cond.get(key),
                    }
                )
    elif (base_cond is None) != (cand_cond is None):
        input_mismatch.append(
            {
                "field": "measurement_conditions",
                "baseline": "present" if base_cond is not None else None,
                "candidate": "present" if cand_cond is not None else None,
            }
        )
    extra: dict[tuple[str, str], list[str]] = defaultdict(list)
    for key in sorted(set(cand_samples) - set(base_samples)):
        extra[(key[0], key[1])].append(key[2])
    for (model, lang), text_ids in sorted(extra.items()):
        input_mismatch.append(
            {
                "field": f"sample_set:{model}/{lang}",
                "baseline": None,
                "candidate": text_ids,
            }
        )
    for key in sorted(set(cand_samples) & set(base_samples)):
        base_text = base_samples[key].get("text")
        cand_text = cand_samples[key].get("text")
        if base_text is not None and cand_text is not None and base_text != cand_text:
            input_mismatch.append(
                {
                    "field": "text:" + "/".join(key),
                    "baseline": base_text,
                    "candidate": cand_text,
                }
            )

    missing_samples = sorted(
        "/".join(key) for key in set(base_samples) - set(cand_samples)
    )
    missing_count = len(missing_samples)
    missing_languages: list[str] = []
    groups: list[dict] = []
    for model, lang in sorted(set(base_aggs) | set(cand_aggs)):
        base_agg = base_aggs.get((model, lang), {})
        cand_agg = cand_aggs.get((model, lang))
        metrics = {
            metric: _compare_value(
                metric,
                _finite(base_agg.get(metric)),
                None if cand_agg is None else _finite(cand_agg.get(metric)),
                limits[metric],
            )
            for metric in _COMPARE_RULES
        }
        metrics = {
            metric: entry
            for metric, entry in metrics.items()
            if entry["baseline"] is not None or entry["candidate"] is not None
        }
        group_missing_samples = [
            sample
            for sample in missing_samples
            if sample.startswith(f"{model}/{lang}/")
        ]
        missing_values = 0
        for key, base_row in base_samples.items():
            if key[:2] != (model, lang) or key not in cand_samples:
                continue
            for value_key in _SAMPLE_VALUE_KEYS:
                if (
                    _finite(base_row.get(value_key)) is not None
                    and _finite(cand_samples[key].get(value_key)) is None
                ):
                    missing_values += 1
        missing_count += missing_values
        missing_count += sum(entry["missing"] for entry in metrics.values())
        if cand_agg is None and base_agg:
            status = "missing"
            missing_languages.append(lang)
        elif (
            any(entry["regressed"] for entry in metrics.values())
            or group_missing_samples
            or missing_values
        ):
            status = "regressed"
        else:
            status = "ok"
        groups.append(
            {
                "model": model,
                "language": lang,
                "status": status,
                "metrics": metrics,
                "missing_samples": group_missing_samples,
                "missing_values": missing_values,
            }
        )

    regressed = [
        {
            "model": group["model"],
            "language": group["language"],
            "status": group["status"],
            "metrics": sorted(
                metric
                for metric, entry in group["metrics"].items()
                if entry["regressed"]
            ),
        }
        for group in groups
        if group["status"] != "ok"
    ]
    return {
        "schema_version": 1,
        "kind": "benchmark_language_comparison",
        "baseline_model": baseline_model,
        "candidate_model": candidate_model,
        "thresholds": limits,
        "rules": {
            metric: {"direction": direction, "kind": kind}
            for metric, (direction, kind) in _COMPARE_RULES.items()
        },
        "measurement_conditions": {"baseline": base_cond, "candidate": cand_cond},
        "input_mismatch": input_mismatch,
        "missing": {
            "count": missing_count,
            "languages": sorted(set(missing_languages)),
            "samples": missing_samples,
        },
        "regressed": regressed,
        "regressed_languages": sorted({item["language"] for item in regressed}),
        "groups": groups,
    }


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.4f}"


def render_comparison_markdown(result: dict) -> str:
    """Render a model x language x metric comparison table."""
    lines = [
        "## Benchmark comparison by language",
        "",
        f"Regressed languages: **{', '.join(result['regressed_languages']) or 'none'}**, "
        f"missing values: **{result['missing']['count']}**, "
        f"input mismatches: **{len(result['input_mismatch'])}**.",
        "",
    ]
    if result["input_mismatch"]:
        lines.append("Input mismatch (timings are not comparable):")
        lines.append("")
        for item in result["input_mismatch"]:
            lines.append(
                f"- `{item['field']}`: baseline `{item['baseline']}`, "
                f"candidate `{item['candidate']}`"
            )
        lines.append("")
    if result["missing"]["samples"]:
        lines.append(
            "Baseline samples absent from the candidate: "
            + ", ".join(f"`{s}`" for s in result["missing"]["samples"])
        )
        lines.append("")
    lines.append("| Model | Language | Metric | Baseline | Candidate | Δ | Status |")
    lines.append("|-------|----------|--------|----------|-----------|---|--------|")
    for group in result["groups"]:
        for metric, entry in group["metrics"].items():
            if entry["missing"]:
                status = "missing"
            elif entry["regressed"]:
                status = "regressed"
            else:
                status = "ok"
            delta = entry["delta"]
            delta_text = "—" if delta is None else f"{delta:+.4f}"
            lines.append(
                f"| {group['model']} | {group['language']} | {metric} | "
                f"{_fmt(entry['baseline'])} | {_fmt(entry['candidate'])} | "
                f"{delta_text} | {status} |"
            )
    return "\n".join(lines) + "\n"


def _run_comparison(
    args: argparse.Namespace,
    candidate_report: dict,
    thresholds: dict[str, float],
    raw_argv: list[str],
) -> None:
    with open(args.compare_baseline, encoding="utf-8") as f:
        baseline_report = json.load(f)
    result = compare_metrics(
        baseline_report,
        candidate_report,
        thresholds,
        baseline_model=args.baseline_model,
        candidate_model=args.candidate_model,
    )
    result["argv"] = raw_argv
    output = args.compare_output
    if output is None:
        output = args.output.parent / "comparison.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
    markdown = render_comparison_markdown(result)
    if args.compare_markdown is not None:
        args.compare_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.compare_markdown.write_text(markdown, encoding="utf-8")
    print()
    print(markdown)
    _LOGGER.info("Comparison written to %s", output)
    if result["input_mismatch"] and not args.allow_input_mismatch:
        _LOGGER.error(
            "Input mismatch between baseline and candidate (%d); "
            "use --allow-input-mismatch to report only",
            len(result["input_mismatch"]),
        )
        sys.exit(2)
    if args.fail_on_regression and (
        result["regressed_languages"] or result["missing"]["count"]
    ):
        sys.exit(1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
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
        default=None,
        help="Directory containing generated WAV samples (required unless "
        "--compare-candidate is given)",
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
        "--compare-baseline",
        type=Path,
        default=None,
        help="Baseline metrics.json to compare per model x language",
    )
    parser.add_argument(
        "--compare-candidate",
        type=Path,
        default=None,
        help="Candidate metrics.json (default: the report computed by this run)",
    )
    parser.add_argument(
        "--compare-output",
        type=Path,
        default=None,
        help="Comparison JSON output (default: comparison.json next to --output)",
    )
    parser.add_argument(
        "--compare-markdown",
        type=Path,
        default=None,
        help="Comparison table (Markdown) output",
    )
    parser.add_argument(
        "--baseline-model",
        default=None,
        help="Compare only this baseline model (with --candidate-model)",
    )
    parser.add_argument(
        "--candidate-model",
        default=None,
        help="Compare only this candidate model (with --baseline-model)",
    )
    parser.add_argument(
        "--threshold",
        action="append",
        default=[],
        metavar="METRIC=VALUE",
        help="Override a comparison threshold (repeatable), e.g. rtf_p50=0.2",
    )
    parser.add_argument(
        "--allow-input-mismatch",
        action="store_true",
        help="Report input mismatches without a non-zero exit (exit 2)",
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit 1 when a language regressed or a value is missing",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args(argv)
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    if args.compare_candidate is not None and args.compare_baseline is None:
        parser.error("--compare-candidate requires --compare-baseline")
    if args.samples_dir is None and args.compare_candidate is None:
        parser.error("--samples-dir is required unless --compare-candidate is given")
    thresholds: dict[str, float] = {}
    for item in args.threshold:
        name, sep, value = item.partition("=")
        if not sep or name not in DEFAULT_COMPARE_THRESHOLDS:
            parser.error(
                f"--threshold expects METRIC=VALUE with a known metric: {item}"
            )
        thresholds[name] = float(value)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.compare_candidate is not None:
        with open(args.compare_candidate, encoding="utf-8") as f:
            candidate_report = json.load(f)
        _run_comparison(args, candidate_report, thresholds, raw_argv)
        return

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
    gen_lookup: dict[str, dict] = {}
    gen_meta: dict = {}
    if gen_results_path.exists():
        gen_lookup, gen_meta = _load_generation_results(gen_results_path)
        rtf_lookup = {key: value["rtf"] for key, value in gen_lookup.items()}
        _LOGGER.info(
            "Loaded RTF data for %d samples (%d without a measured RTF)",
            len(rtf_lookup),
            sum(value is None for value in rtf_lookup.values()),
        )
    has_latency = any(
        "latency_sec" in record and record["latency_sec"] is not None
        for record in gen_lookup.values()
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
            record = gen_lookup.get(rtf_key, {})
            if record.get("text") is not None:
                metric["text"] = record["text"]
            if has_latency:
                metric["latency_sec"] = record.get("latency_sec")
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
        **gen_meta,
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

    if args.compare_baseline is not None:
        _run_comparison(args, report, thresholds, raw_argv)


if __name__ == "__main__":
    main()
