#!/usr/bin/env python3
"""Audio MOS proxy — PESQ-WB / STOI / UTMOS22 / Whisper WER (M2.1).

`piper-plus` の合成音声が PR ごとに user-visible regression を起こしていないかを
決定的な合成、WAV技術指標、whisper.cpp の CER/WER で informational tier に計測する
CLI。 ``audio-mos-proxy.yml`` workflow から呼ばれ、baseline JSONとの diff を sticky
comment 用 markdown に出力する。PESQ-WB / STOI / UTMOS22 は旧baseline schemaの
比較キーとして読み書きできる。

サブコマンド (フェーズ単位で分割):

* ``synthesize``  — manifest の text を順次 piper-plus で合成し、 WAV を吐く。
* ``compute``     — 合成 WAV の技術指標と、任意のローカル whisper.cpp による
                    CER/WERを計算し、metrics.json + Bencher Adapter互換JSONを出力する。
* ``diff``        — metrics.json と baseline JSON を比較し、 threshold 超過
                    sample を markdown に出力する。
* ``synthesize-stubs`` — テスト時に WAV を合成せず、全指標が null (未測定) の
                         metrics.json を書く dry-run。 0.0 は「誤りなし」と
                         読めるので使わない。

ASRはローカルのwhisper.cpp CLIと重みを使う。実行できない場合は状態を
``missing_asr`` / ``asr_failed`` として記録し、``--allow-missing-deps`` 指定時だけ
informationalな未測定結果として終了する。

設計の根拠: ``docs/proposals/ci-expansion-2026-05.md`` Top 10 #1 (M2.1 / PR #511 実装完了)。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "tests/fixtures/audio-corpus/manifest.json"
DEFAULT_BASELINE = REPO_ROOT / "tests/fixtures/audio-mos-baseline.json"

METRIC_KEYS = ("pesq_wb", "stoi", "utmos22", "wer")
QUALITY_METRIC_KEYS = (
    "cer",
    "duration_sec",
    "sample_rate",
    "rms_db",
    "peak_db",
    "silence_ratio",
    "pcm_saturation_fraction",
)
DEFAULT_LANGUAGES = ("ja", "en")
# Languages scored by character error rate instead of word error rate.
# ja / zh are written without spaces, so a whitespace split makes the whole
# sentence one token and the rate can only be 0 or 1. ko is written with
# spaces between eojeol, but recognizers place those spaces inconsistently
# and particles attach to the word, so syllable-level CER (spaces removed) is
# the usual Korean ASR metric. Every other language in the project
# (en / es / fr / pt / sv) is space-delimited and keeps WER.
CHARACTER_ERROR_LANGUAGES = frozenset({"ja", "zh", "ko"})
EXPECTED_SAMPLE_RATE = 22050

# Manifest schema (#1441). v2 declares, per language, the required categories
# and, per sample, the training-data overlap, the reviewed reading (phonemes)
# and the reference recording. v1 manifests still load: their samples get the
# "unknown" values below, but a v1 manifest cannot pass the coverage check.
MANIFEST_SCHEMA_VERSIONS = (1, 2)
TRAINING_OVERLAP_VALUES = ("none", "present", "unchecked")
V2_SAMPLE_KEYS = ("training_overlap", "expected_phonemes", "reference_audio")

# Synthesis modes. Only plain inference runs here; posterior reconstruction
# from a recording and MAS-aligned prior synthesis need a training checkpoint
# and a recording, and return a reasoned N/A instead of a number.
SYNTHESIS_MODES = ("inference", "posterior_reconstruction", "mas_aligned_prior")

# Mirrors audio_signal_metrics.SIGNAL_METRIC_KEYS (a test pins the two) so a
# run without numpy still writes every key, as null with a reason.
SIGNAL_METRIC_KEYS = (
    "speech_span_sec",
    "leading_silence_sec",
    "trailing_silence_sec",
    "pause_count",
    "pause_total_sec",
    "pause_max_sec",
    "f0_mean_hz",
    "f0_std_hz",
    "f0_median_hz",
    "voiced_ratio",
    "f0_rmse_cents",
    "vuv_error_rate",
    "high_band_lsd_db",
    "speaker_similarity",
)
ROW_SIGNAL_KEYS = (*SIGNAL_METRIC_KEYS, "per")
# A null value with one of these reasons is "not applicable" (the input the
# metric needs does not exist by design); any other null is "missing" (the
# measurement failed). Neither is ever counted as 0.
NOT_APPLICABLE_REASONS = frozenset(
    {
        "no_reference_audio",
        "no_expected_phonemes",
        "no_speaker_embedding",
        "synthesis_mode_not_applicable",
    }
)


@dataclass
class MetricsRow:
    id: str
    language: str
    category: str
    pesq_wb: float | None = None
    stoi: float | None = None
    utmos22: float | None = None
    wer: float | None = None
    quality: dict[str, Any] | None = None
    asr: dict[str, Any] | None = None
    signal: dict[str, Any] | None = None
    mode_status: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        result = {
            "id": self.id,
            "language": self.language,
            "category": self.category,
            "metrics": {k: getattr(self, k) for k in METRIC_KEYS},
        }
        if self.quality is not None:
            result["quality"] = self.quality
        if self.asr is not None:
            result["asr"] = self.asr
        if self.signal is not None:
            result["signal"] = self.signal
        if self.mode_status is not None:
            result["mode_status"] = self.mode_status
        return result


@dataclass
class DiffEntry:
    id: str
    metric: str
    baseline: float | None
    current: float | None
    delta: float | None
    threshold: float
    direction: str  # "drop" | "increase"
    regression: bool
    # The baseline measured this value but the current run did not (failed
    # measurement or a sample that is gone). Counted as a regression.
    missing: bool = False

    def render(self) -> str:
        b = "—" if self.baseline is None else f"{self.baseline:.3f}"
        c = "—" if self.current is None else f"{self.current:.3f}"
        if self.delta is None:
            d = "—"
        else:
            sign = "+" if self.delta > 0 else ""
            d = f"{sign}{self.delta:.3f}"
        flag = " ⚠️" if self.regression else ""
        if self.missing:
            return f"| `{self.id}` | {self.metric} | {b} | {c} | missing{flag} |"
        threshold = (
            ""
            if self.metric in QUALITY_METRIC_KEYS and self.metric != "cer"
            else f" (≥{self.threshold})"
        )
        return f"| `{self.id}` | {self.metric} | {b} | {c} | {d}{threshold}{flag} |"


@dataclass
class DiffReport:
    rows: list[DiffEntry] = field(default_factory=list)
    regressions: int = 0
    samples_checked: int = 0
    missing_baseline: bool = False
    schema_version: int = 1
    # Number of (sample, metric) values the baseline has and the current run
    # lacks, and the baseline sample IDs absent from the current run.
    missing: int = 0
    missing_samples: list[str] = field(default_factory=list)


def _manifest_schema_version(data: dict) -> int:
    version = data.get("schema_version", 1)
    if isinstance(version, bool) or version not in MANIFEST_SCHEMA_VERSIONS:
        raise ValueError(
            f"unsupported manifest schema_version {version!r}; "
            f"supported: {', '.join(map(str, MANIFEST_SCHEMA_VERSIONS))}"
        )
    return int(version)


def _normalize_manifest_sample(sample: dict) -> dict:
    """Give a v1 sample the explicit "unknown" v2 annotations."""
    normalized = dict(sample)
    normalized.setdefault("training_overlap", "unchecked")
    normalized.setdefault("expected_phonemes", None)
    normalized.setdefault("reference_audio", None)
    return normalized


def load_manifest(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    _manifest_schema_version(data)
    return [
        _normalize_manifest_sample(sample)
        for sample in data.get("samples", [])
        if isinstance(sample, dict)
    ]


def _valid_phonemes(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return bool(value.split())
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(item, str) and item for item in value)
    )


def validate_manifest(data: dict, *, require_coverage: bool = False) -> list[str]:
    """Return the problems of a manifest document (an empty list when valid).

    ``require_coverage`` also requires every declared language to have at
    least one sample of every required category; only schema v2 declares
    them, so a v1 manifest fails that check.
    """
    try:
        version = _manifest_schema_version(data)
    except ValueError as exc:
        return [str(exc)]
    samples = data.get("samples")
    if not isinstance(samples, list):
        return ["manifest samples must be a list"]
    problems: list[str] = []
    if version == 1:
        if require_coverage:
            problems.append(
                "schema_version 1 manifest declares no required categories; "
                "migrate it to schema_version 2"
            )
        return problems
    languages = data.get("languages")
    required = data.get("required_categories")
    optional = data.get("optional_categories", [])
    if not isinstance(languages, list) or not languages:
        problems.append("schema v2 manifest must list its languages")
        languages = []
    if not isinstance(required, list) or not required:
        problems.append("schema v2 manifest must list its required_categories")
        required = []
    if not isinstance(optional, list):
        problems.append("optional_categories must be a list")
        optional = []
    declared = set(required) | set(optional)
    for sample in samples:
        if not isinstance(sample, dict):
            problems.append("manifest sample must be an object")
            continue
        sample_id = str(sample.get("id", "<no id>"))
        for key in V2_SAMPLE_KEYS:
            if key not in sample:
                problems.append(
                    f"{sample_id}: {key} is not declared (schema v2 states it "
                    "explicitly; use null or unchecked when unknown)"
                )
        if (
            "training_overlap" in sample
            and sample["training_overlap"] not in TRAINING_OVERLAP_VALUES
        ):
            problems.append(
                f"{sample_id}: training_overlap {sample['training_overlap']!r} "
                f"is not one of {', '.join(TRAINING_OVERLAP_VALUES)}"
            )
        if sample.get("category") not in declared:
            problems.append(
                f"{sample_id}: category {sample.get('category')!r} is not declared"
            )
        if sample.get("language") not in languages:
            problems.append(
                f"{sample_id}: language {sample.get('language')!r} is not declared"
            )
        if not _valid_phonemes(sample.get("expected_phonemes")):
            problems.append(
                f"{sample_id}: expected_phonemes must be null, a non-blank "
                "string or a list of phoneme strings"
            )
        reference = sample.get("reference_audio")
        if reference is not None and not (
            isinstance(reference, dict)
            and isinstance(reference.get("path"), str)
            and reference["path"]
        ):
            problems.append(
                f"{sample_id}: reference_audio must be null or an object with a path"
            )
    if require_coverage:
        covered = {
            (sample.get("language"), sample.get("category"))
            for sample in samples
            if isinstance(sample, dict)
        }
        for language in languages:
            for category in required:
                if (language, category) not in covered:
                    problems.append(
                        f"missing coverage: {language} has no {category} sample"
                    )
    return problems


def load_baseline(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


_SYNTHESIS_PROVENANCE_KEYS: tuple[tuple[str, ...], ...] = (
    ("model", "sha256"),
    ("config", "sha256"),
    ("manifest_sha256",),
    ("deterministic_inference",),
)


def _nested_get(mapping: Any, path: tuple[str, ...]) -> Any:
    for key in path:
        if not isinstance(mapping, dict):
            return None
        mapping = mapping.get(key)
    return mapping


def _synthesis_mode(synthesis: dict) -> str:
    """synthesis.json before #1441 had no mode; it was always plain inference."""
    return str(synthesis.get("mode") or "inference")


def synthesis_mode_status(
    mode: str, sample: dict, *, checkpoint: Path | str | None
) -> dict[str, Any]:
    """Return whether ``mode`` can run for ``sample``, with the reason if not.

    Posterior reconstruction and MAS-aligned prior synthesis need a training
    checkpoint and a recording of the text; even with both, this evaluator
    does not implement them yet (``not_implemented``), so they never yield a
    number that could be mistaken for a measurement.
    """
    if mode not in SYNTHESIS_MODES:
        raise ValueError(
            f"unknown synthesis mode {mode!r}; supported: {', '.join(SYNTHESIS_MODES)}"
        )
    if mode == "inference":
        return {"mode": mode, "status": "supported", "reason": None}
    if checkpoint is None:
        reason = "requires_training_checkpoint"
    elif not sample.get("reference_audio"):
        reason = "requires_reference_recording"
    else:
        reason = "not_implemented"
    return {"mode": mode, "status": "n/a", "reason": reason}


def _phoneme_tokens(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value.split()
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return None


def phoneme_error_rate(reference: Any, hypothesis: Any) -> float | None:
    """Levenshtein distance over phoneme tokens divided by the reference length."""
    reference_tokens = _phoneme_tokens(reference)
    hypothesis_tokens = _phoneme_tokens(hypothesis)
    if not reference_tokens or hypothesis_tokens is None:
        return None
    counts = _edit_counts(reference_tokens, hypothesis_tokens)
    return counts["edit_distance"] / len(reference_tokens)


def _sample_error_units(sample: dict) -> frozenset[str]:
    """Return which error rates (``cer`` / ``wer``) a metrics sample carries."""
    asr = sample.get("asr") or {}
    metrics = sample.get("metrics") or {}
    units = set()
    if asr.get("cer") is not None:
        units.add("cer")
    if asr.get("wer") is not None or metrics.get("wer") is not None:
        units.add("wer")
    return frozenset(units)


def validate_comparison_provenance(current: dict, baseline: dict) -> None:
    """Reject silently incomparable corpus, synthesis, or recognizer settings."""
    current_prov = current.get("provenance", {})
    baseline_prov = baseline.get("provenance", {})
    for key in ("manifest_sha256", "languages"):
        current_value = current_prov.get(key)
        baseline_value = baseline_prov.get(key)
        if (
            current_value is not None
            and baseline_value is not None
            and current_value != baseline_value
        ):
            raise ValueError(f"comparison provenance mismatch: {key}")
    current_whisper = current_prov.get("whisper_cpp", {})
    baseline_whisper = baseline_prov.get("whisper_cpp", {})
    for key in ("model_sha256", "revision", "language_mode"):
        current_value = current_whisper.get(key)
        baseline_value = baseline_whisper.get(key)
        if (
            current_value is not None
            and baseline_value is not None
            and current_value != baseline_value
        ):
            raise ValueError(f"comparison ASR provenance mismatch: whisper_cpp.{key}")
    # The WAVs must come from the same model, config, corpus and inference
    # settings. When both runs recorded a synthesis block, a value present on
    # only one side is a mismatch too: the origin of the other WAVs is unknown.
    # Runs without synthesis.json (legacy baselines, stubs) are not checked.
    current_synthesis = current_prov.get("synthesis")
    baseline_synthesis = baseline_prov.get("synthesis")
    if isinstance(current_synthesis, dict) and isinstance(baseline_synthesis, dict):
        for path in _SYNTHESIS_PROVENANCE_KEYS:
            if _nested_get(current_synthesis, path) != _nested_get(
                baseline_synthesis, path
            ):
                raise ValueError(
                    "comparison synthesis provenance mismatch: synthesis."
                    + ".".join(path)
                )
        if _synthesis_mode(current_synthesis) != _synthesis_mode(baseline_synthesis):
            raise ValueError("comparison synthesis provenance mismatch: synthesis.mode")
    # An evaluator that changed a sample from WER to CER (zh before #1441)
    # produces numbers that cannot be subtracted.
    baseline_units = {
        str(sample.get("id")): _sample_error_units(sample)
        for sample in baseline.get("samples", [])
        if isinstance(sample, dict)
    }
    for sample in current.get("samples", []):
        if not isinstance(sample, dict):
            continue
        current_units = _sample_error_units(sample)
        baseline_units_for_sample = baseline_units.get(
            str(sample.get("id")), frozenset()
        )
        if (
            current_units
            and baseline_units_for_sample
            and current_units.isdisjoint(baseline_units_for_sample)
        ):
            raise ValueError(
                f"comparison error-rate unit mismatch for {sample.get('id')}: "
                f"baseline {'/'.join(sorted(baseline_units_for_sample))}, "
                f"current {'/'.join(sorted(current_units))}; recompute "
                "the baseline with the same evaluator"
            )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_languages(samples: list[dict], languages: list[str]) -> list[dict]:
    """Select manifest rows while preserving manifest order."""
    sample_ids = [str(row.get("id", "")) for row in samples]
    if any(
        not sample_id or "/" in sample_id or "\\" in sample_id
        for sample_id in sample_ids
    ):
        raise ValueError("manifest sample IDs must be non-empty path-safe strings")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("manifest sample IDs must be unique")
    if any(not expected_spoken_text(row).strip() for row in samples):
        raise ValueError(
            "manifest samples must contain non-empty text or expected_text"
        )
    empty_after_normalization = [
        str(row.get("id"))
        for row in samples
        if not _tokenize_asr(expected_spoken_text(row), str(row.get("language", "")))
    ]
    if empty_after_normalization:
        raise ValueError(
            "manifest expected text is empty after normalization: "
            + ", ".join(empty_after_normalization)
        )
    allowed = set(languages)
    unknown = sorted(allowed - {row.get("language") for row in samples})
    if unknown:
        raise ValueError(f"languages not present in manifest: {', '.join(unknown)}")
    selected = [row for row in samples if row.get("language") in allowed]
    if not selected:
        raise ValueError("language selection produced no manifest samples")
    return selected


def _base_language(language: str) -> str:
    """Return the primary subtag: ``zh-CN`` / ``ja_JP`` -> ``zh`` / ``ja``."""
    return re.split(r"[-_]", str(language).strip().lower(), maxsplit=1)[0]


def error_rate_unit(language: str) -> str:
    """Return ``"cer"`` or ``"wer"``: the error rate reported for a language."""
    return "cer" if _base_language(language) in CHARACTER_ERROR_LANGUAGES else "wer"


def normalize_expected_text(text: str, language: str) -> str:
    """Normalize expected spoken text without an ASR or language model."""
    text = re.sub(r"<break\b[^>]*/?>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"</?speak\b[^>]*>", " ", text, flags=re.IGNORECASE)
    text = unicodedata.normalize("NFKC", text).casefold()
    if error_rate_unit(language) == "cer":
        return "".join(
            ch
            for ch in text
            if not ch.isspace() and not unicodedata.category(ch).startswith("P")
        )
    text = "".join(
        " " if unicodedata.category(ch).startswith("P") else ch for ch in text
    )
    return " ".join(text.split())


def expected_spoken_text(sample: dict) -> str:
    """Return the explicit spoken transcript or the SSML-stripped source text."""
    return str(sample.get("expected_text", sample.get("text", "")))


def _edit_counts(reference: list[str], hypothesis: list[str]) -> dict[str, int]:
    """Return Levenshtein insertion, deletion, substitution and total counts."""
    rows = [[0] * (len(hypothesis) + 1) for _ in range(len(reference) + 1)]
    operations = [["equal"] * (len(hypothesis) + 1) for _ in range(len(reference) + 1)]
    for i in range(1, len(reference) + 1):
        rows[i][0] = i
        operations[i][0] = "delete"
    for j in range(1, len(hypothesis) + 1):
        rows[0][j] = j
        operations[0][j] = "insert"
    for i, ref_token in enumerate(reference, start=1):
        for j, hyp_token in enumerate(hypothesis, start=1):
            if ref_token == hyp_token:
                rows[i][j] = rows[i - 1][j - 1]
                operations[i][j] = "equal"
                continue
            candidates = [
                (rows[i - 1][j] + 1, "delete"),
                (rows[i][j - 1] + 1, "insert"),
                (rows[i - 1][j - 1] + 1, "substitute"),
            ]
            rows[i][j], operations[i][j] = min(candidates, key=lambda item: item[0])
    counts = {"insertions": 0, "deletions": 0, "substitutions": 0}
    i, j = len(reference), len(hypothesis)
    while i or j:
        operation = operations[i][j]
        if operation == "insert":
            counts["insertions"] += 1
            j -= 1
        elif operation == "delete":
            counts["deletions"] += 1
            i -= 1
        elif operation == "substitute":
            counts["substitutions"] += 1
            i -= 1
            j -= 1
        else:
            i -= 1
            j -= 1
    counts["edit_distance"] = sum(counts.values())
    return counts


def _tokenize_asr(text: str, language: str) -> list[str]:
    normalized = normalize_expected_text(text, language)
    return (
        list(normalized) if error_rate_unit(language) == "cer" else normalized.split()
    )


def _wav_stats(path: Path, expected_sample_rate: int) -> dict[str, Any]:
    """Read technical WAV metrics and distinguish invalid, silent, and valid audio."""
    if not path.exists():
        return {"status": "missing_audio", "path": str(path)}
    try:
        with wave.open(str(path), "rb") as wav:
            sample_rate = wav.getframerate()
            channels = wav.getnchannels()
            width = wav.getsampwidth()
            frame_count = wav.getnframes()
            frames = wav.readframes(frame_count)
    except (OSError, EOFError, wave.Error) as exc:
        return {"status": "audio_error", "error": str(exc), "path": str(path)}
    if channels != 1 or width != 2:
        return {
            "status": "audio_error",
            "error": f"expected mono 16-bit WAV, got channels={channels}, width={width}",
            "sample_rate": sample_rate,
        }
    if len(frames) != frame_count * channels * width:
        return {
            "status": "audio_error",
            "error": "WAV payload is shorter than its declared frame count",
            "sample_rate": sample_rate,
        }
    import array

    samples = array.array("h")
    samples.frombytes(frames)
    if sys.byteorder != "little":
        samples.byteswap()
    values = [sample / 32768.0 for sample in samples]
    if not values:
        return {
            "status": "empty_audio",
            "error": "WAV contains no frames",
            "sample_rate": sample_rate,
        }
    peak = max(abs(value) for value in values)
    rms = math.sqrt(sum(value * value for value in values) / len(values))
    frame_length = max(1, int(sample_rate * 0.01))
    silent_frames = 0
    total_frames = 0
    for offset in range(0, len(values), frame_length):
        frame = values[offset : offset + frame_length]
        frame_rms = math.sqrt(sum(value * value for value in frame) / len(frame))
        silent_frames += int(frame_rms < 10 ** (-40 / 20))
        total_frames += 1
    return {
        "status": "silent" if peak == 0 else "valid",
        "duration_sec": len(values) / sample_rate,
        "sample_rate": sample_rate,
        "sample_rate_ok": sample_rate == expected_sample_rate,
        "rms_db": None if rms == 0 else 20 * math.log10(rms),
        "peak_db": None if peak == 0 else 20 * math.log10(peak),
        "silence_ratio": silent_frames / total_frames,
        "pcm_saturation_fraction": sum(abs(sample) >= 32767 for sample in samples)
        / len(samples),
    }


def _whisper_transcript(payload: dict) -> str:
    if not isinstance(payload, dict):
        raise ValueError("whisper JSON root must be an object")
    segments = payload.get("transcription")
    if isinstance(segments, list):
        texts = []
        for segment in segments:
            if not isinstance(segment, dict) or not isinstance(
                segment.get("text"), str
            ):
                raise ValueError(
                    "whisper transcription segments must contain string text"
                )
            texts.append(segment["text"])
        return "".join(texts).strip()
    if isinstance(payload.get("text"), str):
        return payload["text"].strip()
    raise ValueError("whisper JSON has no transcription list or text field")


def run_whisper_cpp(
    wav_path: Path,
    *,
    language: str,
    whisper_cli: Path,
    whisper_model: Path,
) -> dict[str, Any]:
    """Run whisper.cpp without passing the expected transcript to the recognizer."""
    if not whisper_cli.exists() or not whisper_model.exists():
        return {
            "status": "missing_asr",
            "error": "whisper CLI or model is missing",
            "transcript_raw": "",
        }
    try:
        whisper_cli = whisper_cli.resolve(strict=True)
        whisper_model = whisper_model.resolve(strict=True)
        with tempfile.TemporaryDirectory(prefix="piper-whisper-") as temp_dir:
            output_prefix = Path(temp_dir) / "result"
            command = [
                str(whisper_cli),
                "-m",
                str(whisper_model),
                "-f",
                str(wav_path),
                "-l",
                _base_language(language),
                "-oj",
                "-of",
                str(output_prefix),
                "-nt",
                "--no-gpu",
                "--no-fallback",
            ]
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            if completed.returncode != 0:
                return {
                    "status": "asr_failed",
                    "error": completed.stderr.strip()
                    or f"whisper exit {completed.returncode}",
                    "transcript_raw": "",
                }
            json_path = Path(f"{output_prefix}.json")
            if json_path.exists():
                payload = json.loads(json_path.read_text(encoding="utf-8"))
            else:
                payload = json.loads(completed.stdout)
            transcript = _whisper_transcript(payload)
            return {
                "status": "no_speech" if not transcript else "recognized",
                "transcript_raw": transcript,
            }
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        return {"status": "asr_failed", "error": str(exc), "transcript_raw": ""}


def _asr_metrics(
    sample: dict, wav_stats: dict[str, Any], asr: dict[str, Any]
) -> dict[str, Any]:
    expected_raw = expected_spoken_text(sample)
    language = str(sample["language"])
    expected_normalized = normalize_expected_text(expected_raw, language)
    transcript_raw = str(asr.get("transcript_raw", ""))
    transcript_normalized = normalize_expected_text(transcript_raw, language)
    reference_tokens = _tokenize_asr(expected_raw, language)
    hypothesis_tokens = _tokenize_asr(transcript_raw, language)
    result = {
        **asr,
        "expected_text_raw": expected_raw,
        "expected_text_normalized": expected_normalized,
        "transcript_normalized": transcript_normalized,
        "language": language,
        "annotation": sample.get("expected_text_note"),
        "audio_status": wav_stats.get("status"),
    }
    unit = error_rate_unit(language)
    if asr.get("status") in {"recognized", "no_speech"} and reference_tokens:
        counts = _edit_counts(reference_tokens, hypothesis_tokens)
        rate = counts["edit_distance"] / len(reference_tokens)
        result.update(
            {
                **counts,
                "cer": rate if unit == "cer" else None,
                "wer": rate if unit == "wer" else None,
            }
        )
    else:
        result.update(
            {
                "insertions": None,
                "deletions": None,
                "substitutions": None,
                "edit_distance": None,
                "cer": None,
                "wer": None,
            }
        )
    return result


def _git_revision() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        )
    except OSError:
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def _parse_languages(raw: str | None) -> list[str]:
    languages = [
        part.strip() for part in (raw or ",".join(DEFAULT_LANGUAGES)).split(",")
    ]
    languages = [language for language in languages if language]
    if not languages:
        raise ValueError("at least one language is required")
    return languages


def _resolve_reference_audio(
    sample: dict, manifest: Path, reference_dir: Path | None
) -> dict[str, Any] | None:
    """Locate the recording of a sample: --reference-dir first, then the manifest."""
    if reference_dir is not None:
        candidate = reference_dir / f"{sample['id']}.wav"
        if candidate.exists():
            return {"source": "reference_dir", "path": str(candidate)}
    reference = sample.get("reference_audio")
    if isinstance(reference, dict) and reference.get("path"):
        return {
            "source": "manifest",
            "path": str((manifest.parent / str(reference["path"])).resolve()),
            "sha256": reference.get("sha256"),
        }
    return None


def _write_unsupported_mode(args: argparse.Namespace, samples: list[dict]) -> int:
    """Record a reasoned N/A per sample for a mode this evaluator cannot run."""
    records = []
    for sample in samples:
        has_reference = (
            _resolve_reference_audio(sample, args.manifest, args.reference_dir)
            is not None
        )
        status = synthesis_mode_status(
            args.mode,
            {**sample, "reference_audio": True if has_reference else None},
            checkpoint=args.checkpoint,
        )
        records.append(
            {
                "id": sample["id"],
                "language": str(sample["language"]),
                "category": sample.get("category", ""),
                "status": status["status"],
                "reason": status["reason"],
            }
        )
    metadata = {
        "schema_version": 2,
        "mode": args.mode,
        "manifest": str(args.manifest),
        "manifest_sha256": sha256_file(args.manifest),
        "model": {
            "path": str(args.model),
            "sha256": sha256_file(args.model) if args.model.exists() else None,
        },
        "config": {
            "path": str(args.config),
            "sha256": sha256_file(args.config) if args.config.exists() else None,
        },
        "checkpoint": None
        if args.checkpoint is None
        else {
            "path": str(args.checkpoint),
            "sha256": sha256_file(args.checkpoint)
            if args.checkpoint.exists()
            else None,
        },
        "evaluator_revision": _git_revision(),
        "runtime_revision": args.runtime_revision,
        "languages": _parse_languages(args.languages),
        "deterministic_inference": {
            "noise_scale": 0.0,
            "noise_w": 0.0,
            "length_scale": 1.0,
        },
        "samples": records,
    }
    (args.output_dir / "synthesis.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    reasons = sorted({record["reason"] for record in records})
    print(
        f"Synthesis mode {args.mode} is not available ({', '.join(reasons)}); "
        f"recorded N/A for {len(records)} samples in {args.output_dir}"
    )
    return 0


def _frontend_phonemes(voice: Any, text: str, language_id: int) -> list[str] | None:
    """Phonemes the runtime front end produced for the text, for PER."""
    if "<speak" in text.lower() or not hasattr(voice, "phonemize"):
        return None
    try:
        sentences = voice.phonemize(text, language_id=language_id)
    except Exception:  # noqa: BLE001 - an older runtime must not stop synthesis
        return None
    if not isinstance(sentences, list):
        return None
    tokens = []
    for sentence in sentences:
        if isinstance(sentence, (list, tuple)):
            tokens.extend(str(token) for token in sentence)
        else:
            tokens.append(str(sentence))
    return tokens


def cmd_synthesize(args: argparse.Namespace) -> int:
    samples = select_languages(
        load_manifest(args.manifest), _parse_languages(args.languages)
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode != "inference":
        return _write_unsupported_mode(args, samples)
    from piper_plus import PiperVoice  # noqa: PLC0415

    voice = PiperVoice.load(args.model, config_path=args.config)
    language_ids = voice.config.language_id_map or {}
    selected_languages = _parse_languages(args.languages)
    if language_ids and any(
        language not in language_ids for language in selected_languages
    ):
        missing = [
            language for language in selected_languages if language not in language_ids
        ]
        raise ValueError(f"model config has no language IDs for: {', '.join(missing)}")
    records = []
    started = time.perf_counter()
    for sample in samples:
        language = str(sample["language"])
        output_path = args.output_dir / f"{sample['id']}.wav"
        language_id = language_ids.get(language, 0)
        with wave.open(str(output_path), "wb") as wav_file:
            voice.synthesize(
                str(sample["text"]),
                wav_file,
                speaker_id=sample.get("speaker_id"),
                length_scale=1.0,
                noise_scale=0.0,
                noise_w=0.0,
                language_id=language_id,
            )
        stats = _wav_stats(output_path, voice.config.sample_rate)
        records.append(
            {
                "id": sample["id"],
                "language": language,
                "category": sample.get("category", ""),
                "status": "supported",
                "path": output_path.name,
                "duration_sec": stats.get("duration_sec"),
                "sample_rate": stats.get("sample_rate"),
                "phonemes": _frontend_phonemes(voice, str(sample["text"]), language_id),
            }
        )
    metadata = {
        "schema_version": 2,
        "mode": "inference",
        "manifest": str(args.manifest),
        "manifest_sha256": sha256_file(args.manifest),
        "model": {"path": str(args.model), "sha256": sha256_file(args.model)},
        "config": {"path": str(args.config), "sha256": sha256_file(args.config)},
        "evaluator_revision": _git_revision(),
        "runtime_revision": args.runtime_revision,
        "languages": selected_languages,
        "deterministic_inference": {
            "noise_scale": 0.0,
            "noise_w": 0.0,
            "length_scale": 1.0,
        },
        "elapsed_sec": time.perf_counter() - started,
        "samples": records,
    }
    (args.output_dir / "synthesis.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Synthesized {len(records)} samples to {args.output_dir}")
    return 0


_SCRIPTS_DIR = Path(__file__).resolve().parent
_signal_module_cache: Any = None


def _load_signal_module() -> Any:
    """Import audio_signal_metrics.py (numpy) from this directory."""
    global _signal_module_cache  # noqa: PLW0603 - import once per process
    if _signal_module_cache is None:
        import importlib.util  # noqa: PLC0415

        path = _SCRIPTS_DIR / "audio_signal_metrics.py"
        spec = importlib.util.spec_from_file_location("audio_signal_metrics", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _signal_module_cache = module
    return _signal_module_cache


def _try_load_signal_module() -> tuple[Any, str | None]:
    try:
        return _load_signal_module(), None
    except ImportError:
        return None, "numpy_unavailable"


def _load_speaker_embeddings(path: Path | None) -> dict[str, Any]:
    """Read ``{"embeddings": {sample_id: {"reference": [...], "synthesized": [...]}}}``."""
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    embeddings = payload.get("embeddings", payload) if isinstance(payload, dict) else {}
    if not isinstance(embeddings, dict):
        raise ValueError("speaker embeddings JSON must map sample IDs to embeddings")
    return {str(key): value for key, value in embeddings.items()}


def _empty_signal(reason: str) -> dict[str, Any]:
    return {
        "metrics": dict.fromkeys(ROW_SIGNAL_KEYS),
        "na_reasons": dict.fromkeys(ROW_SIGNAL_KEYS, reason),
        "alignment": None,
        "per_source": None,
        "reference_audio": None,
    }


def _signal_block(
    sample: dict,
    record: dict,
    wav_path: Path,
    wav_stats: dict[str, Any],
    *,
    signal_module: Any,
    signal_unavailable: str | None,
    reference: dict[str, Any] | None,
    speaker_embedding: Any,
) -> dict[str, Any]:
    """Signal metrics and PER of one sample; every null carries a reason."""
    status = wav_stats.get("status")
    if status not in {"valid", "silent"}:
        block = _empty_signal(str(status))
    elif signal_module is None:
        block = _empty_signal(str(signal_unavailable))
    else:
        measured = signal_module.compute_signal_metrics(
            wav_path,
            reference_path=None if reference is None else Path(reference["path"]),
            speaker_embedding=speaker_embedding,
        )
        block = _empty_signal("not_computed")
        block["metrics"].update(measured["metrics"])
        block["na_reasons"] = dict(measured["na_reasons"])
        block["alignment"] = measured["alignment"]
    block["reference_audio"] = reference
    # PER compares the reviewed reading with the phonemes the runtime front
    # end produced (recorded by synthesize); it needs no audio and no numpy.
    expected = sample.get("expected_phonemes")
    hypothesis = record.get("phonemes")
    block["metrics"]["per"] = None
    block["na_reasons"].pop("per", None)
    if expected is None:
        block["na_reasons"]["per"] = "no_expected_phonemes"
    elif hypothesis is None:
        block["na_reasons"]["per"] = "no_hypothesis_phonemes"
    else:
        block["metrics"]["per"] = phoneme_error_rate(expected, hypothesis)
        block["per_source"] = "synthesis_frontend_phonemes"
        if block["metrics"]["per"] is None:
            block["na_reasons"]["per"] = "empty_expected_phonemes"
    return block


def _not_applicable_row(sample: dict, mode: str, record: dict) -> MetricsRow:
    status = {
        "mode": mode,
        "status": "n/a",
        "reason": record.get("reason") or "synthesis_mode_not_applicable",
    }
    return MetricsRow(
        id=str(sample["id"]),
        language=str(sample["language"]),
        category=str(sample.get("category", "")),
        quality={"status": "not_applicable", "reason": status["reason"]},
        asr={
            "status": "not_applicable",
            "reason": status["reason"],
            "cer": None,
            "wer": None,
        },
        signal=_empty_signal("synthesis_mode_not_applicable"),
        mode_status=status,
    )


def cmd_compute(args: argparse.Namespace) -> int:
    samples = select_languages(
        load_manifest(args.manifest), _parse_languages(args.languages)
    )
    whisper_cli = args.whisper_cli
    whisper_model = args.whisper_model
    rows = []
    synthesis_metadata = {}
    metadata_path = args.synthesized / "synthesis.json"
    if metadata_path.exists():
        synthesis_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata_samples = {
        str(record["id"]): record
        for record in synthesis_metadata.get("samples", [])
        if isinstance(record, dict) and "id" in record
    }
    signal_module, signal_unavailable = _try_load_signal_module()
    speaker_embeddings = _load_speaker_embeddings(args.speaker_embeddings)
    mode = _synthesis_mode(synthesis_metadata) if synthesis_metadata else "inference"
    for sample in samples:
        record = metadata_samples.get(str(sample["id"]), {})
        if mode != "inference":
            rows.append(_not_applicable_row(sample, mode, record))
            continue
        wav_path = args.synthesized / f"{sample['id']}.wav"
        expected_rate = metadata_samples.get(str(sample["id"]), {}).get("sample_rate")
        if expected_rate is None:
            expected_rate = args.sample_rate
        wav_stats = _wav_stats(wav_path, int(expected_rate))
        if wav_stats.get("status") == "missing_audio":
            asr = {"status": "missing_audio", "transcript_raw": ""}
        elif wav_stats.get("status") in {"audio_error", "empty_audio"}:
            asr = {
                "status": "audio_error",
                "transcript_raw": "",
                "error": wav_stats.get("error"),
            }
        elif wav_stats.get("status") == "silent":
            asr = {"status": "no_speech", "transcript_raw": ""}
        elif whisper_cli is not None and whisper_model is not None:
            asr = run_whisper_cpp(
                wav_path,
                language=str(sample["language"]),
                whisper_cli=whisper_cli,
                whisper_model=whisper_model,
            )
        else:
            asr = {"status": "missing_asr", "transcript_raw": ""}
        asr_metrics = _asr_metrics(sample, wav_stats, asr)
        signal = _signal_block(
            sample,
            record,
            wav_path,
            wav_stats,
            signal_module=signal_module,
            signal_unavailable=signal_unavailable,
            reference=_resolve_reference_audio(
                sample, args.manifest, args.reference_dir
            ),
            speaker_embedding=speaker_embeddings.get(str(sample["id"])),
        )
        rows.append(
            MetricsRow(
                id=str(sample["id"]),
                language=str(sample["language"]),
                category=str(sample.get("category", "")),
                wer=asr_metrics.get("wer"),
                quality=wav_stats,
                asr=asr_metrics,
                signal=signal,
            )
        )
    provenance = {
        "manifest": str(args.manifest),
        "manifest_sha256": sha256_file(args.manifest),
        "evaluator_revision": _git_revision(),
        "runtime_revision": args.runtime_revision,
        "sample_rate_expected": args.sample_rate,
        "languages": _parse_languages(args.languages),
        "signal_config": None
        if signal_module is None
        else signal_module.signal_config(),
        "speaker_embeddings": None
        if args.speaker_embeddings is None
        else {
            "path": str(args.speaker_embeddings),
            "sha256": sha256_file(args.speaker_embeddings),
        },
        "reference_dir": None
        if args.reference_dir is None
        else str(args.reference_dir),
    }
    if synthesis_metadata:
        provenance["synthesis"] = synthesis_metadata
    if whisper_cli is not None and whisper_model is not None:
        provenance["whisper_cpp"] = {
            "cli": str(whisper_cli),
            "cli_sha256": sha256_file(whisper_cli) if whisper_cli.exists() else None,
            "model": str(whisper_model),
            "model_sha256": sha256_file(whisper_model)
            if whisper_model.exists()
            else None,
            "revision": args.whisper_revision,
            "language_mode": "per-sample explicit language",
        }
    payload = {
        "schema_version": 2,
        "provenance": provenance,
        "samples": [row.to_dict() for row in rows],
    }
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if args.bencher_json:
        args.bencher_json.write_text(
            json.dumps(to_bencher_json(rows), indent=2) + "\n", encoding="utf-8"
        )
    audio_failures = {
        row.quality.get("status")
        for row in rows
        if row.quality is not None
        and row.quality.get("status") in {"missing_audio", "audio_error", "empty_audio"}
    }
    failures = {
        row.asr.get("status")
        for row in rows
        if row.asr is not None
        and row.asr.get("status") in {"missing_asr", "asr_failed"}
    }
    if audio_failures or (failures and not args.allow_missing_deps):
        print(
            "Audio evaluation incomplete"
            + (f" ({', '.join(sorted(audio_failures))})" if audio_failures else "")
            + (f"; ASR ({', '.join(sorted(failures))})" if failures else "")
            + ("; use --allow-missing-deps for ASR-only gaps." if failures else ""),
            file=sys.stderr,
        )
        return 1
    print(f"Computed {len(rows)} samples to {args.output}")
    return 0


def baseline_lookup(baseline: dict) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for entry in baseline.get("samples", []):
        out[entry["id"]] = {
            "metrics": entry.get("metrics", {}),
            "quality": entry.get("quality", {}),
            "asr": entry.get("asr", {}),
        }
    return out


def is_regression(metric: str, delta: float, thresholds: dict[str, float]) -> bool:
    if math.isnan(delta):
        return False
    if metric == "wer":
        return delta >= thresholds.get("wer_max_increase", 0.05)
    threshold_map = {
        "pesq_wb": "pesq_wb_min_drop",
        "stoi": "stoi_min_drop",
        "utmos22": "utmos22_min_drop",
        "cer": "cer_max_increase",
    }
    key = threshold_map.get(metric)
    if key is None:
        return False
    if metric == "cer":
        return delta >= thresholds.get(key, 0.05)
    return -delta >= thresholds.get(key, 0.0)


def threshold_for(metric: str, thresholds: dict[str, float]) -> float:
    threshold_keys = {
        "pesq_wb": "pesq_wb_min_drop",
        "stoi": "stoi_min_drop",
        "utmos22": "utmos22_min_drop",
        "wer": "wer_max_increase",
        "cer": "cer_max_increase",
    }
    key = threshold_keys.get(metric)
    if key is None:
        return 0.0
    return thresholds.get(key, 0.05 if metric in {"wer", "cer"} else 0.0)


_DIFF_METRICS = frozenset(METRIC_KEYS) | frozenset(QUALITY_METRIC_KEYS)


def _measurement(value: Any) -> float | None:
    """Return a finite number, or None (missing) for null / NaN / inf / bool."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _baseline_values(ref: dict[str, Any]) -> dict[str, Any]:
    return {
        **(ref.get("metrics") or {}),
        **(ref.get("quality") or {}),
        "cer": (ref.get("asr") or {}).get("cer"),
    }


def compute_diff(
    metrics: list[MetricsRow],
    baseline: dict,
    *,
    schema_version: int = 1,
) -> DiffReport:
    """Build a DiffReport for every (sample, metric) pair.

    A baseline value of ``None`` (no entry yet) is reported but never marked
    as a regression — that is the informational-tier bootstrap path. Once
    the baseline JSON is populated the same code path enforces the
    thresholds without changes.

    A value the baseline has and the current run lacks is ``missing`` and a
    regression: a failed measurement is not a pass. Baseline samples absent
    from the current run are reported the same way, one row per baseline
    value (or one ``sample`` row when the baseline had none).
    """
    thresholds = baseline.get("thresholds", {})
    lookup = baseline_lookup(baseline)
    report = DiffReport()
    report.schema_version = schema_version
    # A stub baseline (synthesize-stubs) measured nothing: bootstrap path.
    has_any_baseline = bool(lookup) and not baseline.get("stub")
    report.missing_baseline = not has_any_baseline
    for row in metrics:
        report.samples_checked += 1
        ref = lookup.get(row.id, {})
        # Every metric is compared even when the current row has no quality
        # block (a stub or an older evaluator), so a value the baseline has is
        # never skipped. Rows where both sides are None are dropped below.
        metric_values = {metric: getattr(row, metric) for metric in METRIC_KEYS}
        metric_values["cer"] = (row.asr or {}).get("cer")
        metric_values.update(
            {
                metric: (row.quality or {}).get(metric)
                for metric in QUALITY_METRIC_KEYS
                if metric != "cer"
            }
        )
        baseline_values = _baseline_values(ref)
        for metric, raw_current in metric_values.items():
            current = _measurement(raw_current)
            base = _measurement(baseline_values.get(metric))
            if current is None and base is not None:
                report.missing += 1
                report.regressions += 1
                report.rows.append(
                    DiffEntry(
                        id=row.id,
                        metric=metric,
                        baseline=base,
                        current=None,
                        delta=None,
                        threshold=threshold_for(metric, thresholds),
                        direction="increase" if metric in {"wer", "cer"} else "drop",
                        regression=True,
                        missing=True,
                    )
                )
                continue
            if current is None or base is None:
                report.rows.append(
                    DiffEntry(
                        id=row.id,
                        metric=metric,
                        baseline=base,
                        current=current,
                        delta=None,
                        threshold=threshold_for(metric, thresholds),
                        direction="increase" if metric in {"wer", "cer"} else "drop",
                        regression=False,
                    )
                )
                continue
            delta = current - base
            regression = is_regression(metric, delta, thresholds)
            if regression:
                report.regressions += 1
            report.rows.append(
                DiffEntry(
                    id=row.id,
                    metric=metric,
                    baseline=base,
                    current=current,
                    delta=delta,
                    threshold=threshold_for(metric, thresholds),
                    direction="increase" if metric in {"wer", "cer"} else "drop",
                    regression=regression,
                )
            )
    current_ids = {row.id for row in metrics}
    for sample_id, ref in lookup.items():
        if sample_id in current_ids or not has_any_baseline:
            continue
        report.missing_samples.append(sample_id)
        baseline_values = _baseline_values(ref)
        present = [
            (metric, _measurement(value))
            for metric, value in baseline_values.items()
            if metric in _DIFF_METRICS and _measurement(value) is not None
        ] or [("sample", None)]
        for metric, value in present:
            report.missing += 1
            report.regressions += 1
            report.rows.append(
                DiffEntry(
                    id=sample_id,
                    metric=metric,
                    baseline=value,
                    current=None,
                    delta=None,
                    threshold=threshold_for(metric, thresholds),
                    direction="increase" if metric in {"wer", "cer"} else "drop",
                    regression=True,
                    missing=True,
                )
            )
    return report


def _markdown_text(value: Any) -> str:
    return str(value).replace("`", "\\`").replace("\r", " ").replace("\n", " ")


def render_markdown(report: DiffReport, metrics: list[MetricsRow] | None = None) -> str:
    lines = [
        "## Audio MOS Proxy (informational tier)",
        "",
        f"Samples checked: **{report.samples_checked}**, "
        f"regressions: **{report.regressions}**, "
        f"missing: **{report.missing}**.",
        "",
    ]
    if report.missing_samples:
        lines.append(
            "Baseline samples absent from this run: "
            + ", ".join(f"`{_markdown_text(sid)}`" for sid in report.missing_samples)
        )
        lines.append("")
    if report.missing_baseline:
        lines.append(
            "_No baseline yet — this PR is recording the very first measurement._"
        )
        lines.append("")
    lines.append("| Sample | Metric | Baseline | Current | Δ (threshold) |")
    lines.append("|--------|--------|----------|---------|---------------|")
    for row in report.rows:
        if (
            report.schema_version >= 2
            and not row.missing
            and row.baseline is None
            and row.current is None
        ):
            continue
        lines.append(row.render())
    if metrics:
        details = []
        regression_ids = {row.id for row in report.rows if row.regression}
        for metric_row in metrics:
            asr = metric_row.asr or {}
            if (
                metric_row.id not in regression_ids
                and asr.get("status") == "recognized"
            ):
                continue
            if not asr:
                continue
            details.append(
                f"- `{metric_row.id}` status={asr.get('status', 'unknown')}, "
                f"Expected: `{_markdown_text(asr.get('expected_text_raw', ''))}`, "
                f"Recognized: `{_markdown_text(asr.get('transcript_raw', ''))}`, "
                f"edit_distance={asr.get('edit_distance')}, "
                f"insertions={asr.get('insertions')}, "
                f"deletions={asr.get('deletions')}, "
                f"substitutions={asr.get('substitutions')}"
            )
        if details:
            lines.extend(["", "### Recognizer details", "", *details])
    return "\n".join(lines).rstrip() + "\n"


def to_bencher_json(metrics: list[MetricsRow]) -> dict[str, Any]:
    """Bencher Adapter "custom" JSON format — one benchmark per (sample, metric)."""
    benchmarks: dict[str, dict[str, dict[str, float]]] = {}
    for row in metrics:
        values = {metric: getattr(row, metric) for metric in METRIC_KEYS}
        if row.quality is not None:
            values.update(
                {
                    metric: row.quality.get(metric)
                    for metric in QUALITY_METRIC_KEYS
                    if metric != "cer"
                }
            )
            values["cer"] = (row.asr or {}).get("cer")
        for metric, value in values.items():
            measured = _measurement(value)
            if measured is None:
                continue
            key = f"{row.id}.{metric}"
            benchmarks[key] = {"latency": {"value": measured}}
    return benchmarks


# ---------------- per-language report ------------------------------------

QUALITY_REPORT_KEYS = (
    "duration_sec",
    "rms_db",
    "peak_db",
    "silence_ratio",
    "pcm_saturation_fraction",
)
# (direction, threshold). "increase" / "decrease": absolute change of the
# language mean in the bad direction; "relative": |delta| / baseline in either
# direction. Metrics without an entry are reported but never flagged.
LANGUAGE_REPORT_THRESHOLDS: dict[str, tuple[str, float]] = {
    "cer": ("increase", 0.05),
    "wer": ("increase", 0.05),
    "per": ("increase", 0.05),
    "f0_rmse_cents": ("increase", 50.0),
    "vuv_error_rate": ("increase", 0.05),
    "high_band_lsd_db": ("increase", 1.0),
    "speaker_similarity": ("decrease", 0.05),
    "silence_ratio": ("increase", 0.05),
    "pcm_saturation_fraction": ("increase", 0.001),
    "pause_total_sec": ("increase", 0.25),
    "duration_sec": ("relative", 0.15),
}


def _report_metric_names() -> list[str]:
    return ["cer", "wer", *QUALITY_REPORT_KEYS, *ROW_SIGNAL_KEYS]


def _classify_value(sample: dict, metric: str) -> tuple[str, Any]:
    """Return ("value", v), ("missing", reason), ("n/a", reason) or ("skip", None)."""
    mode_status = sample.get("mode_status") or {}
    if mode_status.get("status") == "n/a":
        return "n/a", mode_status.get("reason") or "synthesis_mode_not_applicable"
    if metric in {"cer", "wer"}:
        if error_rate_unit(str(sample.get("language", ""))) != metric:
            return "skip", None
        asr = sample.get("asr") or {}
        value = asr.get(metric)
        if metric == "wer" and value is None:
            value = (sample.get("metrics") or {}).get("wer")
        measured = _measurement(value)
        if measured is None:
            return "missing", str(asr.get("status") or "not_measured")
        return "value", measured
    if metric in QUALITY_REPORT_KEYS:
        quality = sample.get("quality") or {}
        measured = _measurement(quality.get(metric))
        if measured is None:
            return "missing", str(quality.get("status") or "not_measured")
        return "value", measured
    signal = sample.get("signal")
    if not isinstance(signal, dict):
        return "missing", "not_computed"
    measured = _measurement((signal.get("metrics") or {}).get(metric))
    if measured is not None:
        return "value", measured
    reason = str((signal.get("na_reasons") or {}).get(metric) or "not_computed")
    return ("n/a" if reason in NOT_APPLICABLE_REASONS else "missing"), reason


def _metric_stats(values: list[float], missing: int, not_applicable: int) -> dict:
    return {
        "n": len(values),
        "missing": missing,
        "not_applicable": not_applicable,
        "mean": sum(values) / len(values) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def _classified(document: dict) -> dict[str, dict[str, dict[str, tuple[str, Any]]]]:
    """language -> metric -> sample id -> classification."""
    out: dict[str, dict[str, dict[str, tuple[str, Any]]]] = {}
    for sample in document.get("samples", []):
        if not isinstance(sample, dict):
            continue
        language = str(sample.get("language", ""))
        per_language = out.setdefault(language, {})
        for metric in _report_metric_names():
            kind, value = _classify_value(sample, metric)
            if kind == "skip":
                continue
            per_language.setdefault(metric, {})[str(sample.get("id"))] = (kind, value)
    return out


def _language_summary(document: dict) -> dict[str, dict[str, Any]]:
    classified = _classified(document)
    summary: dict[str, dict[str, Any]] = {}
    for language in sorted(classified):
        samples = [
            sample
            for sample in document.get("samples", [])
            if isinstance(sample, dict) and str(sample.get("language")) == language
        ]
        metrics: dict[str, Any] = {}
        reasons: dict[str, dict[str, int]] = {}
        for metric in _report_metric_names():
            entries = classified[language].get(metric)
            if not entries:
                continue
            values = [v for kind, v in entries.values() if kind == "value"]
            missing = [v for kind, v in entries.values() if kind == "missing"]
            not_applicable = sum(kind == "n/a" for kind, _ in entries.values())
            metrics[metric] = _metric_stats(values, len(missing), not_applicable)
            for reason in missing:
                bucket = reasons.setdefault(metric, {})
                bucket[reason] = bucket.get(reason, 0) + 1
        summary[language] = {
            "samples": len(samples),
            "not_applicable_samples": sum(
                (sample.get("mode_status") or {}).get("status") == "n/a"
                for sample in samples
            ),
            "metrics": metrics,
            "missing_reasons": reasons,
        }
    return summary


def collect_input_mismatches(current: dict, baseline: dict) -> list[dict[str, Any]]:
    """List every way the two runs were not given the same input."""
    mismatches: list[dict[str, Any]] = []

    def check(field_name: str, base: Any, cur: Any) -> None:
        if base is not None and cur is not None and base != cur:
            mismatches.append({"field": field_name, "baseline": base, "candidate": cur})

    current_prov = current.get("provenance") or {}
    baseline_prov = baseline.get("provenance") or {}
    check(
        "manifest_sha256",
        baseline_prov.get("manifest_sha256"),
        current_prov.get("manifest_sha256"),
    )
    check(
        "signal_config",
        baseline_prov.get("signal_config"),
        current_prov.get("signal_config"),
    )
    for key in ("model_sha256", "revision", "language_mode"):
        check(
            f"whisper_cpp.{key}",
            (baseline_prov.get("whisper_cpp") or {}).get(key),
            (current_prov.get("whisper_cpp") or {}).get(key),
        )
    current_synthesis = current_prov.get("synthesis")
    baseline_synthesis = baseline_prov.get("synthesis")
    if isinstance(current_synthesis, dict) and isinstance(baseline_synthesis, dict):
        for path in _SYNTHESIS_PROVENANCE_KEYS:
            base = _nested_get(baseline_synthesis, path)
            cur = _nested_get(current_synthesis, path)
            if base != cur:
                mismatches.append(
                    {
                        "field": "synthesis." + ".".join(path),
                        "baseline": base,
                        "candidate": cur,
                    }
                )
        check(
            "synthesis.mode",
            _synthesis_mode(baseline_synthesis),
            _synthesis_mode(current_synthesis),
        )
    baseline_samples = {
        str(sample.get("id")): sample
        for sample in baseline.get("samples", [])
        if isinstance(sample, dict)
    }
    extra = []
    for sample in current.get("samples", []):
        if not isinstance(sample, dict):
            continue
        sample_id = str(sample.get("id"))
        reference = baseline_samples.get(sample_id)
        if reference is None:
            extra.append(sample_id)
            continue
        check(
            f"sample_language:{sample_id}",
            reference.get("language"),
            sample.get("language"),
        )
        base_units = _sample_error_units(reference)
        cur_units = _sample_error_units(sample)
        if base_units and cur_units and base_units.isdisjoint(cur_units):
            mismatches.append(
                {
                    "field": f"error_unit:{sample_id}",
                    "baseline": sorted(base_units),
                    "candidate": sorted(cur_units),
                }
            )
    if extra:
        mismatches.append({"field": "sample_set", "baseline": None, "candidate": extra})
    return mismatches


def _compare_metric(
    metric: str,
    base_entries: dict[str, tuple[str, Any]],
    cur_entries: dict[str, tuple[str, Any]],
    thresholds: dict[str, tuple[str, float]],
) -> dict[str, Any]:
    base_values = [v for kind, v in base_entries.values() if kind == "value"]
    cur_values = [v for kind, v in cur_entries.values() if kind == "value"]
    base_mean = sum(base_values) / len(base_values) if base_values else None
    cur_mean = sum(cur_values) / len(cur_values) if cur_values else None
    # A value the baseline measured and the candidate did not (failed, N/A
    # or the sample is gone) is missing, and missing is a regression.
    lost = sum(
        1
        for sample_id, (kind, _) in base_entries.items()
        if kind == "value"
        and cur_entries.get(sample_id, ("absent", None))[0] != "value"
    )
    direction, threshold = thresholds.get(metric, (None, None))
    delta = None if base_mean is None or cur_mean is None else cur_mean - base_mean
    exceeded = False
    if delta is not None and direction is not None:
        if direction == "increase":
            exceeded = delta >= threshold
        elif direction == "decrease":
            exceeded = -delta >= threshold
        elif direction == "relative" and base_mean:
            exceeded = abs(delta) / abs(base_mean) >= threshold
    return {
        "baseline": base_mean,
        "candidate": cur_mean,
        "delta": delta,
        "direction": direction,
        "threshold": threshold,
        "n_baseline": len(base_values),
        "n_candidate": len(cur_values),
        "missing_baseline": sum(kind == "missing" for kind, _ in base_entries.values()),
        "missing_candidate": sum(kind == "missing" for kind, _ in cur_entries.values()),
        "missing_increase": lost,
        "regressed": bool(exceeded or lost),
    }


def build_language_report(
    current: dict,
    baseline: dict | None = None,
    *,
    thresholds: dict[str, tuple[str, float]] | None = None,
) -> dict[str, Any]:
    """Per-language aggregates, and with a baseline the per-language comparison."""
    thresholds = {**LANGUAGE_REPORT_THRESHOLDS, **(thresholds or {})}
    report: dict[str, Any] = {
        "kind": "audio_language_report",
        "schema_version": 1,
        "languages": _language_summary(current),
        "input_mismatch": [],
        "comparison": None,
    }
    if baseline is None:
        return report
    report["input_mismatch"] = collect_input_mismatches(current, baseline)
    base_classified = _classified(baseline)
    cur_classified = _classified(current)
    current_ids = {
        str(sample.get("id"))
        for sample in current.get("samples", [])
        if isinstance(sample, dict)
    }
    missing_samples = sorted(
        str(sample.get("id"))
        for sample in baseline.get("samples", [])
        if isinstance(sample, dict) and str(sample.get("id")) not in current_ids
    )
    languages: dict[str, dict[str, Any]] = {}
    regressed = set()
    for language in sorted(set(base_classified) | set(cur_classified)):
        base_metrics = base_classified.get(language, {})
        cur_metrics = cur_classified.get(language, {})
        per_metric = {}
        for metric in _report_metric_names():
            if metric not in base_metrics and metric not in cur_metrics:
                continue
            entry = _compare_metric(
                metric,
                base_metrics.get(metric, {}),
                cur_metrics.get(metric, {}),
                thresholds,
            )
            per_metric[metric] = entry
            if entry["regressed"]:
                regressed.add(language)
        languages[language] = per_metric
    missing_languages = sorted(set(base_classified) - set(cur_classified))
    regressed |= set(missing_languages)
    report["comparison"] = {
        "thresholds": {
            metric: {"direction": direction, "threshold": threshold}
            for metric, (direction, threshold) in sorted(thresholds.items())
        },
        "languages": languages,
        "missing_languages": missing_languages,
        "missing_samples": missing_samples,
        "regressed_languages": sorted(regressed),
    }
    return report


def _format_number(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def render_language_report_markdown(report: dict[str, Any]) -> str:
    lines = ["## Per-language audio evaluation", ""]
    mismatches = report.get("input_mismatch") or []
    comparison = report.get("comparison")
    if mismatches:
        lines.append(
            "**Input mismatch** (the runs did not get the same input): "
            + ", ".join(f"`{_markdown_text(m['field'])}`" for m in mismatches)
        )
        lines.append("")
    if comparison is None:
        lines.append("| Language | Metric | n | missing | N/A | mean | min | max |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for language, entry in report["languages"].items():
            for metric, stats in entry["metrics"].items():
                lines.append(
                    f"| {language} | {metric} | {stats['n']} | {stats['missing']} | "
                    f"{stats['not_applicable']} | {_format_number(stats['mean'])} | "
                    f"{_format_number(stats['min'])} | {_format_number(stats['max'])} |"
                )
        return "\n".join(lines) + "\n"
    lines.append(
        "Regressed languages: "
        + (", ".join(comparison["regressed_languages"]) or "none")
        + ". Missing languages: "
        + (", ".join(comparison["missing_languages"]) or "none")
        + ". Missing samples: "
        + (", ".join(f"`{s}`" for s in comparison["missing_samples"]) or "none")
        + "."
    )
    lines.append("")
    lines.append(
        "| Language | Metric | Baseline | Candidate | Δ | n (base/cand) "
        "| missing (base/cand) | Status |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for language, metrics in comparison["languages"].items():
        for metric, entry in metrics.items():
            if (
                entry["n_baseline"] == 0
                and entry["n_candidate"] == 0
                and entry["missing_baseline"] == 0
                and entry["missing_candidate"] == 0
            ):
                continue
            if entry["missing_increase"]:
                status = f"regressed (missing {entry['missing_increase']})"
            elif entry["regressed"]:
                status = "regressed"
            else:
                status = "ok"
            lines.append(
                f"| {language} | {metric} | {_format_number(entry['baseline'])} | "
                f"{_format_number(entry['candidate'])} | "
                f"{_format_number(entry['delta'])} | "
                f"{entry['n_baseline']}/{entry['n_candidate']} | "
                f"{entry['missing_baseline']}/{entry['missing_candidate']} | {status} |"
            )
    return "\n".join(lines) + "\n"


def _parse_thresholds(raw: list[str] | None) -> dict[str, tuple[str, float]]:
    out: dict[str, tuple[str, float]] = {}
    for item in raw or []:
        metric, _, value = item.partition("=")
        if metric not in LANGUAGE_REPORT_THRESHOLDS or not value:
            raise ValueError(
                f"--threshold expects METRIC=VALUE for a known metric: {item}"
            )
        out[metric] = (LANGUAGE_REPORT_THRESHOLDS[metric][0], float(value))
    return out


def _language_report_argv(args: argparse.Namespace) -> list[str]:
    argv = ["language-report", "--metrics", str(args.metrics)]
    if args.baseline is not None:
        argv += ["--baseline", str(args.baseline)]
    argv += ["--output-json", str(args.output_json)]
    if args.output_md is not None:
        argv += ["--output-md", str(args.output_md)]
    for item in args.threshold or []:
        argv += ["--threshold", item]
    if args.fail_on_regression:
        argv.append("--fail-on-regression")
    if args.allow_input_mismatch:
        argv.append("--allow-input-mismatch")
    return argv


def cmd_language_report(args: argparse.Namespace) -> int:
    current = json.loads(args.metrics.read_text(encoding="utf-8"))
    baseline = (
        None
        if args.baseline is None
        else json.loads(args.baseline.read_text(encoding="utf-8"))
    )
    report = build_language_report(
        current, baseline, thresholds=_parse_thresholds(args.threshold)
    )
    report["argv"] = _language_report_argv(args)
    report["inputs"] = {
        "metrics": {"path": str(args.metrics), "sha256": sha256_file(args.metrics)},
        "baseline": None
        if args.baseline is None
        else {"path": str(args.baseline), "sha256": sha256_file(args.baseline)},
    }
    args.output_json.write_text(
        json.dumps(
            report, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True
        )
        + "\n",
        encoding="utf-8",
    )
    markdown = render_language_report_markdown(report)
    if args.output_md is not None:
        args.output_md.write_text(markdown, encoding="utf-8")
    print(markdown)
    if report["input_mismatch"] and not args.allow_input_mismatch:
        print(
            "Input mismatch: "
            + ", ".join(m["field"] for m in report["input_mismatch"])
            + " (use --allow-input-mismatch to report anyway)",
            file=sys.stderr,
        )
        return 2
    comparison = report["comparison"] or {}
    if args.fail_on_regression and comparison.get("regressed_languages"):
        return 1
    return 0


def cmd_check_manifest(args: argparse.Namespace) -> int:
    data = json.loads(args.manifest.read_text(encoding="utf-8"))
    problems = validate_manifest(data, require_coverage=True)
    if not problems:
        try:
            samples = load_manifest(args.manifest)
            select_languages(
                samples, sorted({str(sample.get("language")) for sample in samples})
            )
        except ValueError as exc:
            problems.append(str(exc))
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        return 1
    print(f"{args.manifest}: schema v{data.get('schema_version')} coverage complete")
    return 0


# ---------------- subcommands -------------------------------------------


def cmd_synthesize_stubs(args: argparse.Namespace) -> int:
    """Write a metrics.json whose metrics are all null (unmeasured) so the
    workflow can run end-to-end before any audio dependency or model is wired
    up. 0.0 would read as a perfect WER and pass a comparison."""
    samples = load_manifest(args.manifest)
    rows = [
        MetricsRow(
            id=s["id"],
            language=s["language"],
            category=s.get("category", ""),
        )
        for s in samples
    ]
    args.output.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "stub": True,
                "samples": [r.to_dict() for r in rows],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    if args.bencher_json:
        args.bencher_json.write_text(json.dumps(to_bencher_json(rows), indent=2))
    print(
        f"Wrote {len(rows)} stub rows to {args.output} "
        f"(audio deps not invoked; informational bootstrap)."
    )
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    raw = json.loads(args.metrics.read_text(encoding="utf-8"))
    rows = [
        MetricsRow(
            id=s["id"],
            language=s.get("language", ""),
            category=s.get("category", ""),
            **{k: s.get("metrics", {}).get(k) for k in METRIC_KEYS},
            quality=s.get("quality"),
            asr=s.get("asr"),
        )
        for s in raw.get("samples", [])
    ]
    baseline = load_baseline(args.baseline)
    validate_comparison_provenance(raw, baseline)
    report = compute_diff(
        rows, baseline, schema_version=int(raw.get("schema_version", 1))
    )
    md = render_markdown(report, rows)
    args.output.write_text(md, encoding="utf-8")
    print(md)
    if args.fail_on_regression and report.regressions > 0:
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__.splitlines()[0] if __doc__ else None
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synthesize")
    s.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    s.add_argument("--output-dir", type=Path, required=True)
    s.add_argument("--model", type=Path, required=True)
    s.add_argument("--config", type=Path, required=True)
    s.add_argument("--languages", default=",".join(DEFAULT_LANGUAGES))
    s.add_argument("--runtime-revision", default=None)
    s.add_argument("--mode", choices=SYNTHESIS_MODES, default="inference")
    s.add_argument("--checkpoint", type=Path, default=None)
    s.add_argument("--reference-dir", type=Path, default=None)
    s.set_defaults(func=cmd_synthesize)

    ss = sub.add_parser("synthesize-stubs")
    ss.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ss.add_argument("--output", type=Path, required=True)
    ss.add_argument("--bencher-json", type=Path, default=None)
    ss.set_defaults(func=cmd_synthesize_stubs)

    c = sub.add_parser("compute")
    c.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    c.add_argument("--synthesized", type=Path, required=True)
    c.add_argument("--output", type=Path, required=True)
    c.add_argument("--languages", default=",".join(DEFAULT_LANGUAGES))
    c.add_argument("--sample-rate", type=int, default=EXPECTED_SAMPLE_RATE)
    c.add_argument("--whisper-cli", type=Path, default=None)
    c.add_argument("--whisper-model", type=Path, default=None)
    c.add_argument("--whisper-revision", default=None)
    c.add_argument("--runtime-revision", default=None)
    c.add_argument("--bencher-json", type=Path, default=None)
    c.add_argument("--allow-missing-deps", action="store_true")
    c.add_argument(
        "--reference-dir",
        type=Path,
        default=None,
        help="Directory of reference recordings named <sample id>.wav",
    )
    c.add_argument(
        "--speaker-embeddings",
        type=Path,
        default=None,
        help='JSON {"embeddings": {id: {"reference": [...], "synthesized": [...]}}}',
    )
    c.set_defaults(func=cmd_compute)

    d = sub.add_parser("diff")
    d.add_argument("--metrics", type=Path, required=True)
    d.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    d.add_argument("--output", type=Path, required=True)
    d.add_argument("--fail-on-regression", action="store_true")
    d.set_defaults(func=cmd_diff)

    lr = sub.add_parser(
        "language-report",
        help="Per-language JSON and comparison table of compute outputs",
    )
    lr.add_argument("--metrics", type=Path, required=True)
    lr.add_argument("--baseline", type=Path, default=None)
    lr.add_argument("--output-json", type=Path, required=True)
    lr.add_argument("--output-md", type=Path, default=None)
    lr.add_argument("--threshold", action="append", default=None)
    lr.add_argument("--fail-on-regression", action="store_true")
    lr.add_argument("--allow-input-mismatch", action="store_true")
    lr.set_defaults(func=cmd_language_report)

    cm = sub.add_parser(
        "check-manifest", help="Validate the manifest schema and category coverage"
    )
    cm.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    cm.set_defaults(func=cmd_check_manifest)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
