#!/usr/bin/env python3
"""Benchmark script for piper-plus ONNX TTS inference performance.

Measures RTF (Real-Time Factor), model size, peak memory, cold/warm latency,
language count, and parameter count for one or more ONNX models.

With no ``--text`` argument, the benchmark uses a fixed 22-ID phoneme input
for a comparable ONNX-only measurement. With ``--text``, it uses the normal
Python streaming synthesis path and reports model load, cold first audio,
warm first-audio P50/P95, full synthesis P50/P95, audio duration, and peak
memory. Text comparisons over multiple models run each model in a child
process so peak memory is measured per model.

Usage:
    # Single model (JSON output to stdout)
    uv run python scripts/benchmark.py --model model.onnx --config config.json

    # Markdown output
    uv run python scripts/benchmark.py --model model.onnx --config config.json --format markdown

    # Compare multiple models
    uv run python scripts/benchmark.py \\
        --models m1.onnx m2.onnx \\
        --configs c1.json c2.json \\
        --labels "piper-plus" "piper-original" \\
        --format markdown

    # Custom text / language
    uv run python scripts/benchmark.py --model model.onnx --config config.json \\
        --language en --text "Hello, world!"
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path


try:
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None  # type: ignore[assignment]

import numpy as np
import onnxruntime as ort


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SAMPLE_RATE = 22050

TEST_SENTENCES = {
    "ja": "\u3053\u3093\u306b\u3061\u306f\u3001\u4eca\u65e5\u306f\u826f\u3044\u5929\u6c17\u3067\u3059\u306d\u3002",
    "en": "Hello, how are you doing today?",
    "zh": "\u4f60\u597d\uff0c\u4eca\u5929\u5929\u6c14\u5f88\u597d\u3002",
    "es": "Hola, \u00bfc\u00f3mo est\u00e1s hoy?",
    "fr": "Bonjour, comment allez-vous?",
    "pt": "Ol\u00e1, como voc\u00ea est\u00e1 hoje?",
}

# Dummy phoneme IDs: BOS(1) + 20 dummy phonemes(8) + EOS(2)
DUMMY_PHONEME_IDS = [1] + [8] * 20 + [2]

# Default inference scales: [noise_scale, length_scale, noise_w]
DEFAULT_SCALES = [0.667, 1.0, 0.8]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_model_size_mb(model_path: str) -> float:
    """Return ONNX file size in MB."""
    return os.path.getsize(model_path) / (1024 * 1024)


def _count_parameters_millions(model_path: str) -> float | None:
    """Count total parameters (millions) by summing ONNX initializer elements.

    Returns None if the ``onnx`` package is not installed.
    """
    try:
        import onnx  # noqa: PLC0415
    except ImportError:
        return None

    model = onnx.load(model_path, load_external_data=False)
    total = 0
    for init in model.graph.initializer:
        count = 1
        for d in init.dims:
            count *= d
        total += count
    return total / 1e6


def _load_config(config_path: str) -> dict:
    """Load and return the model config.json."""
    with open(config_path, encoding="utf-8") as f:
        return json.load(f)


def _get_language_count(config: dict) -> int:
    """Return number of languages from config."""
    lid_map = config.get("language_id_map")
    if lid_map:
        return len(lid_map)
    # Infer from language field
    lang = config.get("language", "")
    if "-" in lang:
        return len(lang.split("-"))
    return 1 if lang else 0


def _get_peak_memory_mb() -> float:
    """Return peak RSS in MB for the current process.

    Uses ``resource`` on Unix. On macOS ``ru_maxrss`` is in bytes; on Linux
    it is in KB.  Falls back to ``psutil`` on Windows / when resource is
    unavailable.
    """
    try:
        if resource is None:
            raise RuntimeError("resource module unavailable")
        usage = resource.getrusage(resource.RUSAGE_SELF)
        max_rss = usage.ru_maxrss
        if sys.platform == "darwin":
            return max_rss / (1024 * 1024)  # bytes -> MB
        else:
            return max_rss / 1024  # KB -> MB
    except Exception:
        pass

    # Fallback: psutil
    try:
        import psutil  # noqa: PLC0415

        memory_info = psutil.Process().memory_info()
        peak_wset = getattr(memory_info, "peak_wset", None)
        return (peak_wset or memory_info.rss) / (1024 * 1024)
    except ImportError:
        return -1.0


def _get_system_info() -> dict:
    """Collect system information."""
    info: dict[str, str] = {
        "os": f"{platform.system()} {platform.release()}",
        "cpu": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
    }
    return info


_SPEAKER_EMBEDDING_ERROR_PREFIX = "piper-plus: speaker_embedding: "


def _resolve_speaker_embedding_dim(
    session: ort.InferenceSession, config: dict | None
) -> int | None:
    """Width of the ``speaker_embedding`` input, checked when the model loads.

    The rule of ``piper_train.ort_utils.resolve_session_speaker_embedding_dim``
    (docs/spec/inference-input-contract.toml [speaker_embedding.resolution],
    PR #1418), kept here so the ONNX-only benchmark needs no piper_train:
    ``None`` without the input (the config key is then ignored); the graph's
    static width, which config.json ``speaker_embedding_dim`` must equal when
    given; for a dynamic axis the config value. ``ValueError`` with
    ``dim-unknown`` / ``config-dim-mismatch`` / ``invalid-config-dim``.
    """
    graph_dim: int | str | None = None
    for inp in session.get_inputs():
        if inp.name != "speaker_embedding":
            continue
        try:
            axis = inp.shape[1]
        except (TypeError, IndexError, KeyError):
            axis = None
        static = isinstance(axis, int) and not isinstance(axis, bool) and axis > 0
        graph_dim = axis if static else "dynamic"
        break
    if graph_dim is None:
        return None
    config_dim = (
        config.get("speaker_embedding_dim") if isinstance(config, dict) else None
    )
    if config_dim is not None and (
        not isinstance(config_dim, int)
        or isinstance(config_dim, bool)
        or config_dim <= 0
    ):
        raise ValueError(
            f"{_SPEAKER_EMBEDDING_ERROR_PREFIX}invalid-config-dim "
            f"(config.json speaker_embedding_dim={config_dim!r} must be a positive integer)"
        )
    if isinstance(graph_dim, int):
        if config_dim is not None and config_dim != graph_dim:
            raise ValueError(
                f"{_SPEAKER_EMBEDDING_ERROR_PREFIX}config-dim-mismatch "
                f"(model input is {graph_dim}, config.json speaker_embedding_dim "
                f"is {config_dim})"
            )
        return graph_dim
    if config_dim is None:
        raise ValueError(
            f"{_SPEAKER_EMBEDDING_ERROR_PREFIX}dim-unknown "
            "(the model's speaker_embedding axis is dynamic and config.json "
            "has no speaker_embedding_dim)"
        )
    return config_dim


def _build_inputs(
    session: ort.InferenceSession,
    phoneme_ids: list[int],
    speaker_id: int = 0,
    language_id: int = 0,
    speaker_embedding_dim: int | None = None,
) -> dict[str, np.ndarray]:
    """Build the feed dict for an ONNX inference session.

    ``speaker_embedding_dim`` is the width resolved when the model loaded
    (:func:`_resolve_speaker_embedding_dim`); without it the graph's static
    width is used and a dynamic axis raises ``dim-unknown``.
    """
    input_names = {inp.name for inp in session.get_inputs()}

    ids = np.array([phoneme_ids], dtype=np.int64)
    lengths = np.array([len(phoneme_ids)], dtype=np.int64)
    scales = np.array(DEFAULT_SCALES, dtype=np.float32)

    feeds: dict[str, np.ndarray] = {
        "input": ids,
        "input_lengths": lengths,
        "scales": scales,
    }

    if "sid" in input_names:
        feeds["sid"] = np.array([speaker_id], dtype=np.int64)

    if "lid" in input_names:
        feeds["lid"] = np.array([language_id], dtype=np.int64)

    if "prosody_features" in input_names:
        # ONNX export stores prosody_features as int64 (A1/A2/A3 raw values).
        seq_len = len(phoneme_ids)
        feeds["prosody_features"] = np.zeros((1, seq_len, 3), dtype=np.int64)

    # Optional voice-cloning inputs (docs/spec/onnx-io-signature.toml
    # [runtime_feed]): a zero embedding of the width resolved at load, and
    # mask 0 only when the graph declares it.
    if "speaker_embedding" in input_names:
        emb_dim = (
            speaker_embedding_dim
            if speaker_embedding_dim is not None
            else _resolve_speaker_embedding_dim(session, None)
        )
        feeds["speaker_embedding"] = np.zeros((1, emb_dim), dtype=np.float32)
    if "speaker_embedding_mask" in input_names:
        feeds["speaker_embedding_mask"] = np.zeros((1, 1), dtype=np.int64)

    return feeds


def _run_inference(
    session: ort.InferenceSession,
    feeds: dict[str, np.ndarray],
) -> np.ndarray:
    """Run inference and return audio samples.

    The audio is read by its output name ("output") and must be float32
    (docs/spec/onnx-io-signature.toml [runtime_feed]); any other dtype raises
    ``ValueError`` starting with ``piper-plus: output: wrong-dtype``.
    """
    output_names = [out.name for out in session.get_outputs()]
    if "output" not in output_names:
        raise ValueError(
            f"piper-plus: output: missing: the model has no 'output' ({output_names})"
        )
    results = session.run(output_names, feeds)
    audio = np.asarray(results[output_names.index("output")])
    if audio.dtype != np.float32:
        raise ValueError(
            f"piper-plus: output: wrong-dtype: 'output' is {audio.dtype}, "
            "expected float32"
        )
    # Output shape is typically [1, 1, num_samples]
    return audio.squeeze()


def _load_text_voice(model_path: str, config_path: str, threads: int | None = None):
    """Load the normal Python inference voice lazily for text benchmarks."""
    # Keep the ONNX-only benchmark path independent from Python G2P imports.
    from piper_plus import PiperVoice  # noqa: PLC0415

    previous_threads = os.environ.get("PIPER_PLUS_INTRA_THREADS")
    if threads is not None:
        os.environ["PIPER_PLUS_INTRA_THREADS"] = str(threads)
    try:
        return PiperVoice.load(model_path, config_path=config_path)
    finally:
        if threads is not None:
            if previous_threads is None:
                os.environ.pop("PIPER_PLUS_INTRA_THREADS", None)
            else:
                os.environ["PIPER_PLUS_INTRA_THREADS"] = previous_threads


def _synthesize_text_once(
    voice,
    text: str,
    *,
    language_id: int = 0,
    speaker_id: int = 0,
) -> dict[str, float | int]:
    """Synthesize one text input and measure first audio and full completion."""
    started = time.perf_counter()
    chunks = iter(
        voice.synthesize_stream_raw(
            text,
            language_id=language_id,
            speaker_id=speaker_id,
        )
    )
    try:
        first_chunk = next(chunks)
    except StopIteration as exc:
        raise ValueError("text synthesis produced no audio") from exc

    first_audio_ms = (time.perf_counter() - started) * 1000.0
    audio_bytes = len(first_chunk)
    for chunk in chunks:
        audio_bytes += len(chunk)
    latency_ms = (time.perf_counter() - started) * 1000.0
    if audio_bytes % 2 == 1 or audio_bytes == 0:
        raise ValueError("text synthesis produced unaligned PCM audio")

    return {
        "first_audio_ms": first_audio_ms,
        "latency_ms": latency_ms,
        "audio_samples": audio_bytes // 2,
        "sample_rate": int(voice.config.sample_rate),
    }


def _benchmark_text_model(
    model_path: str,
    config_path: str,
    text: str,
    *,
    n_warmup: int,
    n_runs: int,
    language_id: int,
    speaker_id: int,
    threads: int | None,
) -> dict[str, float | int]:
    """Benchmark the normal text-to-audio streaming path."""
    if n_runs < 1:
        raise ValueError("n_runs must be at least 1 for text benchmarks")
    cold_start = time.perf_counter()
    voice = _load_text_voice(model_path, config_path, threads=threads)
    model_load_ms = (time.perf_counter() - cold_start) * 1000.0

    first = _synthesize_text_once(
        voice,
        text,
        language_id=language_id,
        speaker_id=speaker_id,
    )
    cold_start_ms = (time.perf_counter() - cold_start) * 1000.0

    for _ in range(n_warmup):
        _synthesize_text_once(
            voice,
            text,
            language_id=language_id,
            speaker_id=speaker_id,
        )

    measurements = [
        _synthesize_text_once(
            voice,
            text,
            language_id=language_id,
            speaker_id=speaker_id,
        )
        for _ in range(n_runs)
    ]

    latencies = [float(row["latency_ms"]) for row in measurements]
    first_audio_latencies = [float(row["first_audio_ms"]) for row in measurements]
    durations = [
        int(row["audio_samples"]) / int(row["sample_rate"]) for row in measurements
    ]
    latencies_sorted = sorted(latencies)
    p50 = statistics.median(latencies)
    p95_idx = min(
        math.ceil(len(latencies_sorted) * 0.95) - 1, len(latencies_sorted) - 1
    )
    p95 = latencies_sorted[p95_idx]
    first_audio_sorted = sorted(first_audio_latencies)
    first_audio_p50 = statistics.median(first_audio_latencies)
    first_audio_p95_idx = min(
        math.ceil(len(first_audio_sorted) * 0.95) - 1, len(first_audio_sorted) - 1
    )
    duration_s = statistics.median(durations)
    rtf = (
        statistics.mean(latencies) / 1000.0 / duration_s if duration_s else float("inf")
    )

    return {
        "input_mode": "text",
        "model_load_ms": model_load_ms,
        "cold_start_ms": cold_start_ms,
        "cold_first_audio_ms": model_load_ms + float(first["first_audio_ms"]),
        "first_audio_ms": float(first["first_audio_ms"]),
        "first_audio_p50_ms": first_audio_p50,
        "first_audio_p95_ms": first_audio_sorted[first_audio_p95_idx],
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
        "rtf": rtf,
        "audio_duration_s": duration_s,
        "sample_rate": int(first["sample_rate"]),
    }


# ---------------------------------------------------------------------------
# Core benchmark
# ---------------------------------------------------------------------------


def benchmark_model(
    model_path: str,
    config_path: str,
    *,
    language: str = "ja",
    text: str | None = None,
    n_warmup: int = 2,
    n_runs: int = 10,
    speaker_id: int = 0,
    threads: int | None = None,
) -> dict:
    """Benchmark a single ONNX model and return a metrics dict."""

    model_path = str(Path(model_path).resolve())
    config_path = str(Path(config_path).resolve())

    if not os.path.isfile(model_path):
        print(f"Error: model not found: {model_path}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isfile(config_path):
        print(f"Error: config not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    config = _load_config(config_path)

    # Resolve language_id
    lid_map = config.get("language_id_map")
    language_id = 0
    if lid_map and language in lid_map:
        language_id = lid_map[language]

    # Model size & parameters
    model_size_mb = _get_model_size_mb(model_path)
    params_m = _count_parameters_millions(model_path)

    # Language count
    lang_count = _get_language_count(config)

    if text is not None:
        text_metrics = _benchmark_text_model(
            model_path,
            config_path,
            text,
            n_warmup=n_warmup,
            n_runs=n_runs,
            language_id=language_id,
            speaker_id=speaker_id,
            threads=threads,
        )
        result: dict = {
            "model": os.path.basename(model_path),
            "model_size_mb": round(model_size_mb, 1),
            "languages": lang_count,
            "test_language": language,
            "test_text": text,
            "memory_scope": "current_process",
            "n_warmup": n_warmup,
            "n_runs": n_runs,
            "system": _get_system_info(),
        }
        result.update(
            {
                key: (
                    round(value, 6)
                    if key == "audio_duration_s" and isinstance(value, float)
                    else round(value, 4)
                    if isinstance(value, float)
                    else value
                )
                for key, value in text_metrics.items()
            }
        )
        result["peak_memory_mb"] = round(_get_peak_memory_mb(), 1)
        if params_m is not None:
            result["parameters_m"] = round(params_m, 1)
        return result

    # Phoneme IDs — use dummy array (avoids heavy G2P dependencies)
    phoneme_ids = DUMMY_PHONEME_IDS

    # ---- Cold start: session creation + first inference ----
    cold_start = time.perf_counter()
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_opts.inter_op_num_threads = 1
    sess_opts.intra_op_num_threads = (
        threads if threads is not None else min(os.cpu_count() or 4, 4)
    )
    sess_opts.enable_cpu_mem_arena = True
    sess_opts.enable_mem_pattern = True

    session = ort.InferenceSession(
        model_path, sess_opts, providers=["CPUExecutionProvider"]
    )
    # The speaker_embedding width is fixed at load; a model whose width
    # cannot be resolved (dim-unknown, ...) is one line on stderr, exit 1.
    try:
        speaker_embedding_dim = _resolve_speaker_embedding_dim(session, config)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    feeds = _build_inputs(
        session,
        phoneme_ids,
        speaker_id=speaker_id,
        language_id=language_id,
        speaker_embedding_dim=speaker_embedding_dim,
    )
    _run_inference(session, feeds)
    cold_start_ms = (time.perf_counter() - cold_start) * 1000.0

    # ---- Warmup ----
    for _ in range(n_warmup):
        _run_inference(session, feeds)

    # ---- Timed runs ----
    latencies: list[float] = []
    audio_samples_count = 0

    for _ in range(n_runs):
        t0 = time.perf_counter()
        audio = _run_inference(session, feeds)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)
        audio_samples_count = len(audio)

    audio_duration_s = audio_samples_count / SAMPLE_RATE
    avg_inference_s = statistics.mean(latencies) / 1000.0
    rtf = avg_inference_s / audio_duration_s if audio_duration_s > 0 else float("inf")

    latencies_sorted = sorted(latencies)
    p50 = latencies_sorted[len(latencies_sorted) // 2]
    p95_idx = min(int(len(latencies_sorted) * 0.95), len(latencies_sorted) - 1)
    p95 = latencies_sorted[p95_idx]

    peak_mem_mb = _get_peak_memory_mb()

    result: dict = {
        "model": os.path.basename(model_path),
        "input_mode": "phoneme_ids",
        "model_size_mb": round(model_size_mb, 1),
        "languages": lang_count,
        "rtf": round(rtf, 4),
        "cold_start_ms": round(cold_start_ms, 1),
        "latency_p50_ms": round(p50, 1),
        "latency_p95_ms": round(p95, 1),
        "peak_memory_mb": round(peak_mem_mb, 1),
        "sample_rate": SAMPLE_RATE,
        "audio_duration_s": round(audio_duration_s, 3),
        "test_language": language,
        "test_text": text or TEST_SENTENCES.get(language, ""),
        "phoneme_ids_length": len(phoneme_ids),
        "n_warmup": n_warmup,
        "n_runs": n_runs,
        "system": _get_system_info(),
    }

    if params_m is not None:
        result["parameters_m"] = round(params_m, 1)

    return result


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

_METRIC_LABELS = [
    ("model", "Model"),
    ("model_size_mb", "Model Size"),
    ("parameters_m", "Parameters"),
    ("languages", "Languages"),
    ("rtf", "RTF"),
    ("cold_start_ms", "Cold Start"),
    ("model_load_ms", "Model Load"),
    ("cold_first_audio_ms", "Cold First Audio"),
    ("first_audio_ms", "First Audio"),
    ("first_audio_p50_ms", "Warm First Audio P50"),
    ("first_audio_p95_ms", "Warm First Audio P95"),
    ("latency_p50_ms", "Latency P50"),
    ("latency_p95_ms", "Latency P95"),
    ("peak_memory_mb", "Peak Memory"),
    ("audio_duration_s", "Audio Duration"),
    ("sample_rate", "Sample Rate"),
]

_METRIC_UNITS = {
    "model_size_mb": "MB",
    "parameters_m": "M",
    "cold_start_ms": "ms",
    "model_load_ms": "ms",
    "cold_first_audio_ms": "ms",
    "first_audio_ms": "ms",
    "first_audio_p50_ms": "ms",
    "first_audio_p95_ms": "ms",
    "latency_p50_ms": "ms",
    "latency_p95_ms": "ms",
    "peak_memory_mb": "MB",
    "audio_duration_s": "s",
    "sample_rate": "Hz",
}


def _format_value(key: str, value) -> str:
    """Format a single metric value with its unit."""
    if value is None:
        return "N/A"
    unit = _METRIC_UNITS.get(key, "")
    if isinstance(value, float):
        formatted = f"{value:,.1f}" if abs(value) >= 10 else f"{value}"
    else:
        formatted = str(value)
    if unit:
        return f"{formatted} {unit}"
    return formatted


def format_json(results: list[dict]) -> str:
    """Format results as JSON."""
    if len(results) == 1:
        return json.dumps(results[0], indent=2, ensure_ascii=False)
    return json.dumps(results, indent=2, ensure_ascii=False)


def format_markdown_single(result: dict) -> str:
    """Format a single result as a Markdown table."""
    lines = ["| Metric | Value |", "|--------|-------|"]
    for key, label in _METRIC_LABELS:
        if key in result:
            lines.append(f"| {label} | {_format_value(key, result[key])} |")
    return "\n".join(lines)


def format_markdown_comparison(results: list[dict], labels: list[str]) -> str:
    """Format multiple results as a Markdown comparison table."""
    header = "| Metric | " + " | ".join(labels) + " |"
    sep = "|--------" + "|-------" * len(labels) + "|"
    lines = [header, sep]
    for key, label in _METRIC_LABELS:
        values = []
        for r in results:
            values.append(_format_value(key, r.get(key)))
        lines.append(f"| {label} | " + " | ".join(values) + " |")
    return "\n".join(lines)


def format_markdown(results: list[dict], labels: list[str] | None = None) -> str:
    """Format results as Markdown."""
    if len(results) == 1:
        return format_markdown_single(results[0])
    effective_labels = labels or [
        r.get("model", f"Model {i + 1}") for i, r in enumerate(results)
    ]
    return format_markdown_comparison(results, effective_labels)


def format_csv(results: list[dict]) -> str:
    """Format results as CSV."""
    keys = [k for k, _ in _METRIC_LABELS if any(k in r for r in results)]
    lines = [",".join(keys)]
    for r in results:
        row = []
        for k in keys:
            v = r.get(k)
            row.append(str(v) if v is not None else "")
        lines.append(",".join(row))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Benchmark piper-plus ONNX TTS inference performance.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Single model
    parser.add_argument("--model", type=str, help="Path to a single ONNX model")
    parser.add_argument("--config", type=str, help="Path to config.json for --model")

    # Multi-model comparison
    parser.add_argument(
        "--models", nargs="+", type=str, help="Paths to ONNX models (comparison mode)"
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        type=str,
        help="Paths to config.json files (comparison mode)",
    )
    parser.add_argument(
        "--labels", nargs="+", type=str, help="Labels for each model in comparison mode"
    )

    # Benchmark parameters
    parser.add_argument(
        "--n-warmup", type=int, default=2, help="Warmup iterations (default: 2)"
    )
    parser.add_argument(
        "--n-runs", type=int, default=10, help="Measurement iterations (default: 10)"
    )
    parser.add_argument(
        "--language", type=str, default="ja", help="Test language (default: ja)"
    )
    parser.add_argument(
        "--text", type=str, help="Custom test text (overrides default for language)"
    )
    parser.add_argument(
        "--speaker-id", type=int, default=0, help="Speaker ID (default: 0)"
    )
    parser.add_argument(
        "--threads", type=int, default=None, help="ORT intra_op threads (default: auto)"
    )

    # Output
    parser.add_argument(
        "--format",
        type=str,
        choices=["json", "markdown", "csv"],
        default="json",
        help="Output format (default: json)",
    )
    parser.add_argument("--output", type=str, help="Output file path (default: stdout)")

    args = parser.parse_args(argv)

    # Validate: must specify either --model or --models
    if args.model and args.models:
        parser.error("Use either --model or --models, not both.")
    if not args.model and not args.models:
        parser.error("Specify --model (single) or --models (comparison).")

    if args.model and not args.config:
        parser.error("--config is required when using --model.")
    if args.models:
        if not args.configs:
            parser.error("--configs is required when using --models.")
        if len(args.models) != len(args.configs):
            parser.error("--models and --configs must have the same number of entries.")
        if args.labels and len(args.labels) != len(args.models):
            parser.error("--labels must have the same number of entries as --models.")

    return args


def _run_text_benchmark_isolated(
    model_path: str,
    config_path: str,
    args: argparse.Namespace,
) -> dict:
    """Run one text benchmark in a fresh process for an accurate RSS value."""
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--model",
        model_path,
        "--config",
        config_path,
        "--language",
        args.language,
        "--text",
        args.text,
        "--n-warmup",
        str(args.n_warmup),
        "--n-runs",
        str(args.n_runs),
        "--speaker-id",
        str(args.speaker_id),
        "--format",
        "json",
    ]
    if args.threads is not None:
        command.extend(["--threads", str(args.threads)])

    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"text benchmark failed for {model_path}: {completed.stderr.strip()}"
        )
    result = json.loads(completed.stdout)
    result["memory_scope"] = "isolated_process"
    return result


def main(argv: list[str] | None = None) -> None:
    """Entry point."""
    args = parse_args(argv)

    # Collect model/config pairs
    if args.model:
        pairs = [(args.model, args.config)]
        _labels = [os.path.basename(args.model)]
    else:
        pairs = list(zip(args.models, args.configs, strict=False))
        _labels = args.labels or [os.path.basename(m) for m in args.models]

    results: list[dict] = []
    for model_path, config_path in pairs:
        print(f"Benchmarking: {model_path} ...", file=sys.stderr)
        if args.text is not None and len(pairs) > 1:
            result = _run_text_benchmark_isolated(model_path, config_path, args)
        else:
            try:
                result = benchmark_model(
                    model_path,
                    config_path,
                    language=args.language,
                    text=args.text,
                    n_warmup=args.n_warmup,
                    n_runs=args.n_runs,
                    speaker_id=args.speaker_id,
                    threads=args.threads,
                )
            except ValueError as e:
                # A model / input error the contract names ("piper-plus:
                # output: missing", "piper-plus: output: wrong-dtype", ...)
                # is one stderr line and exit 1, not a stack trace.
                if str(e).startswith("piper-plus: "):
                    raise SystemExit(str(e)) from None
                raise
        results.append(result)

    # Format output
    if args.format == "json":
        output = format_json(results)
    elif args.format == "markdown":
        output = format_markdown(results, labels=args.labels)
    elif args.format == "csv":
        output = format_csv(results)
    else:
        output = format_json(results)

    # Write output
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output + "\n", encoding="utf-8")
        print(f"Results written to {args.output}", file=sys.stderr)
    else:
        print(output)


if __name__ == "__main__":
    main()
