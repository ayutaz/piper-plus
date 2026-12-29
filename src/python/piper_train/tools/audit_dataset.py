"""Read-only audit of a TTS training dataset (issue #1450).

Measures every utterance of one or more manifests and writes, per utterance,
a decision candidate (``keep`` / ``review`` / ``reject``), the reasons, the
measurements, the measurements that could not be taken (``missing``), the
checks this tool does not run (``not_run``) and the tool revision. A summary
gives retention per language / speaker / corpus / split and the split overlap
of audio, text and speakers.

The tool never writes to its inputs: manifests and audio are only read, and it
refuses an output path that is one of its inputs. Applying the decisions (for
example dropping rows from ``dataset.jsonl``) is a separate, explicit step.

Inputs
------
``--dataset-dir DIR``
    ``DIR/dataset.jsonl`` (``piper_train.preprocess`` /
    ``prepare_multilingual_dataset`` output) or, when absent,
    ``DIR/metadata.csv`` (LJSpeech ``id|text`` or ``id|speaker|text``, audio
    in ``wav/`` or ``wavs/``). Its rows get the split ``--dataset-split``.
``--manifest SPLIT=PATH`` (repeatable)
    A ``.jsonl`` manifest or an LJSpeech ``.csv`` for the named split, for
    example ``--manifest train=train.jsonl --manifest eval=eval.jsonl``.

Row fields (JSONL): ``audio_path`` (or ``wav_path``; relative paths are read
from the manifest's directory), ``text``, ``id`` / ``utt_id`` (default: the
``audio_path`` string), ``speaker`` (default: ``speaker_id``), ``language``
(default: ``language_id`` through ``language_id_map`` of ``config.json`` next
to the manifest, then ``--default-language``), ``corpus`` (default
``--default-corpus``).

Measurements and default thresholds
-----------------------------------
Thresholds are CLI arguments; their values and ``THRESHOLDS_VERSION`` are
written into every record (``tool.thresholds_sha256``) and the summary. A
reason whose threshold comes from earlier measurements on this project's data
marks a ``reject`` candidate; a reason whose threshold is provisional marks a
``review`` candidate only, so an unproven threshold does not exclude data.

Effective band (``reject``: ``band_hi_ratio_low`` / ``band_fmax999_low``)
    ``hi_ratio``: energy in 5.5-9 kHz divided by the total energy of the
    long-term power spectrum (Hann, 2048-point FFT, hop 512, at the file's own
    sample rate, DC removed). ``fmax99`` / ``fmax999``: the lowest frequency
    below which 99 % / 99.9 % of that energy lies. Defaults ``hi_ratio >=
    0.0005`` and ``fmax999 >= 6000 Hz`` are the v9 data gate ("案 Z") of the
    zero-shot research branch (``docs/design/zero-shot-noise-root-cause-pqmf.md``
    §5.6 and ``zero-shot-decoder-p1-train-spec-2026-10-29.json`` on
    ``feat/zero-shot-speaker-identity``), which removed band-limited corpora
    such as Zeroth-Korean (fmax99 median 3.0 kHz). The research measurement
    script was never committed; the definitions above are rebuilt from those
    documents. The native sample rate follows the recorded ja ``fmax999``
    median of 12.3 kHz, above the 11.025 kHz Nyquist of 22.05 kHz audio.
Silence (``reject``: ``silent``)
    30 ms frames below RMS 0.02 (-34 dBFS) are silent, the threshold of
    ``piper_train.norm_audio.energy_vad_numpy`` used by preprocessing. A file
    with no non-silent frame is ``silent``. Leading / trailing silence is
    measured; ``--max-edge-silence`` (off by default, preprocessing trims
    edges) turns it into ``review``.
Clipping (``review``: ``clipping``, provisional)
    Fraction of samples in runs of >= 3 consecutive samples at ``|x| >=
    0.999`` (a single full-scale peak of a normalised file is not clipping);
    ``review`` above 0.1 %.
Background noise (``review``: ``low_snr``, provisional)
    Frame-energy percentile SNR: 95th minus 10th percentile of 30 ms frame
    power in dB; ``review`` below 15 dB. The 10th percentile is the noise
    floor estimate (``noise_floor_dbfs``); a file trimmed to speech with no
    pause underestimates the SNR.
F0 (``review``: ``f0_unvoiced`` / ``f0_octave_jumps``, provisional)
    pyworld DIO + StoneMask through ``piper_train.f0_extraction`` (80-880 Hz,
    hop 256). ``f0_unvoiced``: fewer than 1 % voiced frames in a non-silent
    file; ``f0_octave_jumps``: more than 5 % of adjacent voiced frame pairs
    change by a factor >= 1.8 (octave errors). Without pyworld, or with
    ``--no-f0``, F0 is recorded in ``missing`` and never decides anything.
Duplicates
    Audio: SHA-256 of the decoded samples (sample rate, channels, float32
    PCM). The same audio twice in one split: later ids (sorted) are
    ``duplicate_audio`` (``reject``). The same audio in two splits: every
    member is ``audio_shared_across_splits`` (``review``; which copy to drop
    depends on the purpose of the split). Text (NFKC, case-folded,
    punctuation / symbols / spaces removed) and speakers shared across splits
    are reported per record and in the summary and change no decision:
    whether they are leakage depends on the evaluation (seen- vs
    unseen-speaker, text-dependent metrics).
Missing data
    ``audio_missing`` / ``audio_unreadable`` / ``too_short`` (fewer samples
    than one 2048-point frame) are ``reject`` candidates: such a row cannot be
    trained on. The measurements that could not be taken are ``null`` in
    ``metrics`` with the reason in ``missing``.

Not run
-------
ASR, phoneme recognition and forced alignment (reading mismatches) are not
run by this version; every record says so in ``not_run`` and they never
decide anything. A later version can fill them per language with a
confidence, without excluding a row only because a recogniser does not
support its language or fails on it.

Usage::

    python -m piper_train.tools.audit_dataset \\
        --dataset-dir /path/to/training_dir \\
        --output audit/audit.jsonl --jobs 8

Writes ``audit.jsonl`` (one JSON object per row, input order) and
``audit.summary.json`` (``--summary`` to choose). Exit status 0 after writing
the audit (whatever the decisions), 2 on an input error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np


_LOGGER = logging.getLogger("piper_train.tools.audit_dataset")

TOOL_NAME = "piper_train.tools.audit_dataset"
# Bump when a measurement definition or a default threshold changes, so
# records made with different rules are not compared as if they were equal.
THRESHOLDS_VERSION = "1"

# pyworld settings for F0 (piper_train.f0_extraction.extract_f0_pyworld
# defaults and the model hop length).
F0_MIN_HZ = 80.0
F0_MAX_HZ = 880.0
F0_HOP = 256
OCTAVE_JUMP_RATIO = 1.8

REJECT_REASONS = frozenset(
    {
        "audio_missing",
        "audio_unreadable",
        "too_short",
        "silent",
        "band_hi_ratio_low",
        "band_fmax999_low",
        "duplicate_audio",
    }
)
REVIEW_REASONS = frozenset(
    {
        "clipping",
        "low_snr",
        "long_leading_silence",
        "long_trailing_silence",
        "f0_unvoiced",
        "f0_octave_jumps",
        "audio_shared_across_splits",
    }
)

NOT_RUN = {
    "asr": "not_implemented",
    "phoneme_recognition": "not_implemented",
    "forced_alignment": "not_implemented",
}

_EXAMPLES = 20
_ROUND = 6

F0Extractor = Callable[[np.ndarray, int], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class Thresholds:
    hi_ratio_min: float = 0.0005
    fmax999_min_hz: float = 6000.0
    hi_band_low_hz: float = 5500.0
    hi_band_high_hz: float = 9000.0
    band_n_fft: int = 2048
    band_hop: int = 512
    frame_sec: float = 0.03
    silence_dbfs: float = round(20.0 * math.log10(0.02), 2)  # -33.98
    clip_level: float = 0.999
    clip_min_run: int = 3
    max_clip_fraction: float = 0.001
    min_snr_db: float = 15.0
    max_edge_silence_sec: float | None = None
    min_f0_voiced_fraction: float = 0.01
    max_f0_octave_jump_fraction: float = 0.05
    f0_min_hz: float = F0_MIN_HZ
    f0_max_hz: float = F0_MAX_HZ

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def sha256(self) -> str:
        blob = json.dumps(self.as_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------


def _frames(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    n = 1 + (len(x) - n_fft) // hop
    view = np.lib.stride_tricks.sliding_window_view(x, n_fft)
    return view[: (n - 1) * hop + 1 : hop]


def band_metrics(
    audio: np.ndarray,
    sample_rate: int,
    hi_band: tuple[float, float] = (5500.0, 9000.0),
    n_fft: int = 2048,
    hop: int = 512,
) -> dict[str, float] | None:
    """``hi_ratio`` / ``fmax99_hz`` / ``fmax999_hz`` of a mono signal.

    Returns None when the signal has no energy. The caller checks that the
    signal holds at least ``n_fft`` samples.
    """
    x = np.asarray(audio, dtype=np.float64)
    x = x - x.mean()
    frames = _frames(x, n_fft, hop) * np.hanning(n_fft)
    power = (np.abs(np.fft.rfft(frames, axis=1)) ** 2).mean(axis=0)
    total = float(power.sum())
    if not math.isfinite(total) or total <= 0.0:
        return None
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    hi = (freqs >= hi_band[0]) & (freqs < hi_band[1])
    cumulative = np.cumsum(power) / total

    def _fmax(q: float) -> float:
        idx = int(np.searchsorted(cumulative, q, side="left"))
        return float(freqs[min(idx, len(freqs) - 1)])

    return {
        "hi_ratio": float(power[hi].sum()) / total,
        "fmax99_hz": _fmax(0.99),
        "fmax999_hz": _fmax(0.999),
    }


def clip_fraction(audio: np.ndarray, level: float = 0.999, min_run: int = 3) -> float:
    """Fraction of samples in runs of >= ``min_run`` samples at ``|x| >= level``.

    ``audio`` is 1-D or ``(samples, channels)``; the worst channel counts.
    """
    x = np.asarray(audio)
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[0] == 0:
        return 0.0
    worst = 0
    for ch in range(x.shape[1]):
        hot = np.abs(x[:, ch]) >= level
        if not hot.any():
            continue
        edges = np.diff(np.concatenate(([0], hot.astype(np.int8), [0])))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        lengths = ends - starts
        worst = max(worst, int(lengths[lengths >= min_run].sum()))
    return worst / x.shape[0]


def frame_metrics(
    audio: np.ndarray, sample_rate: int, frame_sec: float, silence_dbfs: float
) -> dict[str, float] | None:
    """Silence and percentile-SNR measurements over non-overlapping frames."""
    frame_len = max(1, round(frame_sec * sample_rate))
    n = len(audio) // frame_len
    if n < 2:
        return None
    frames = np.asarray(audio[: n * frame_len], dtype=np.float64).reshape(n, frame_len)
    power = np.mean(frames**2, axis=1)
    db = 10.0 * np.log10(power + 1e-12)
    active = db >= silence_dbfs
    frame_dur = frame_len / sample_rate
    if active.any():
        idx = np.flatnonzero(active)
        leading = float(idx[0] * frame_dur)
        trailing = float((n - 1 - idx[-1]) * frame_dur)
    else:
        leading = trailing = float(n * frame_dur)
    noise = float(np.percentile(db, 10))
    speech = float(np.percentile(db, 95))
    return {
        "active_fraction": float(active.mean()),
        "leading_silence_sec": leading,
        "trailing_silence_sec": trailing,
        "noise_floor_dbfs": noise,
        "snr_db": speech - noise,
    }


def f0_metrics(f0: np.ndarray, voiced: np.ndarray) -> dict[str, float | None]:
    f0 = np.asarray(f0, dtype=np.float64)
    is_voiced = np.asarray(voiced) > 0
    if len(f0) == 0:
        return {
            "f0_voiced_fraction": 0.0,
            "f0_median_hz": None,
            "f0_p5_hz": None,
            "f0_p95_hz": None,
            "f0_octave_jump_fraction": None,
        }
    vf0 = f0[is_voiced]
    pairs = is_voiced[:-1] & is_voiced[1:]
    if pairs.any():
        ratio = f0[1:][pairs] / f0[:-1][pairs]
        jumps = (ratio >= OCTAVE_JUMP_RATIO) | (ratio <= 1.0 / OCTAVE_JUMP_RATIO)
        jump_fraction: float | None = float(jumps.mean())
    else:
        jump_fraction = None
    return {
        "f0_voiced_fraction": float(is_voiced.mean()),
        "f0_median_hz": float(np.median(vf0)) if len(vf0) else None,
        "f0_p5_hz": float(np.percentile(vf0, 5)) if len(vf0) else None,
        "f0_p95_hz": float(np.percentile(vf0, 95)) if len(vf0) else None,
        "f0_octave_jump_fraction": jump_fraction,
    }


def normalize_text(text: str) -> str:
    """NFKC, case-folded, without punctuation, symbols, separators, controls."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in folded if unicodedata.category(ch)[0] not in "PSZC")


def audio_sha256(samples: np.ndarray, sample_rate: int) -> str:
    data = np.ascontiguousarray(samples, dtype="<f4")
    h = hashlib.sha256(f"{sample_rate}:{data.shape[1]}:".encode("ascii"))
    h.update(data.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# F0 extractor
# ---------------------------------------------------------------------------


def _pyworld_extract(audio: np.ndarray, sample_rate: int):
    from piper_train import f0_extraction  # noqa: PLC0415 — imports torch

    return f0_extraction.extract_f0_pyworld(
        audio, sample_rate, hop_length=F0_HOP, f0_min=F0_MIN_HZ, f0_max=F0_MAX_HZ
    )


def _load_f0_extractor() -> tuple[F0Extractor | None, str | None]:
    """Return ``(extractor, None)`` or ``(None, reason it is unavailable)``."""
    try:
        from piper_train import f0_extraction  # noqa: PLC0415 — imports torch
    except Exception as exc:  # noqa: BLE001 — any import failure means "missing"
        return None, f"f0_extraction_unavailable: {type(exc).__name__}: {exc}"
    if not f0_extraction.HAS_PYWORLD:
        return None, f"pyworld_unavailable: {f0_extraction.PYWORLD_IMPORT_ERROR}"
    return _pyworld_extract, None


# ---------------------------------------------------------------------------
# Manifest reading
# ---------------------------------------------------------------------------


@dataclass
class Item:
    id: str
    split: str
    language: str
    speaker: str
    corpus: str
    text: str
    audio_path: str  # as written in the manifest
    resolved_path: str | None  # None when no file was found


def _language_map(manifest: Path) -> dict[int, str]:
    config = manifest.parent / "config.json"
    if not config.is_file():
        return {}
    try:
        data = json.loads(config.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    mapping = data.get("language_id_map") if isinstance(data, dict) else None
    if not isinstance(mapping, dict):
        return {}
    return {int(v): str(k) for k, v in mapping.items() if isinstance(v, int)}


def _resolve(raw: str, base: Path, extra_dirs: Sequence[Path] = ()) -> str | None:
    candidates = [Path(raw)] if Path(raw).is_absolute() else [base / raw]
    for directory in extra_dirs:
        candidates.append(directory / raw)
    for c in list(candidates):
        if c.suffix.lower() != ".wav":
            candidates.append(c.with_name(c.name + ".wav"))
    for c in candidates:
        if c.is_file():
            return str(c)
    return None


def _jsonl_items(
    manifest: Path, split: str, default_language: str, default_corpus: str
) -> tuple[list[Item], int]:
    lang_map = _language_map(manifest)
    items: list[Item] = []
    invalid = 0
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                invalid += 1
                continue
            if not isinstance(row, dict):
                invalid += 1
                continue
            raw = str(row.get("audio_path") or row.get("wav_path") or "")
            utt_id = str(row.get("id") or row.get("utt_id") or raw)
            language = row.get("language")
            if not isinstance(language, str) or not language:
                lid = row.get("language_id")
                if isinstance(lid, int) and lid in lang_map:
                    language = lang_map[lid]
                elif len(lang_map) == 1:
                    language = next(iter(lang_map.values()))
                else:
                    language = default_language
            speaker = row.get("speaker")
            if speaker is None or speaker == "":
                speaker = row.get("speaker_id")
            items.append(
                Item(
                    id=utt_id,
                    split=split,
                    language=str(language),
                    speaker="unknown" if speaker is None else str(speaker),
                    corpus=str(row.get("corpus") or default_corpus),
                    text=str(row.get("text") or ""),
                    audio_path=raw,
                    resolved_path=_resolve(raw, manifest.parent) if raw else None,
                )
            )
    return items, invalid


def _ljspeech_items(
    manifest: Path, split: str, default_language: str, default_corpus: str
) -> tuple[list[Item], int]:
    import csv  # noqa: PLC0415

    wav_dirs = [manifest.parent / "wav", manifest.parent / "wavs"]
    items: list[Item] = []
    invalid = 0
    with open(manifest, encoding="utf-8", newline="") as f:
        # Split on "|" only: a " in the text is literal, not a csv quote.
        for row in csv.reader(f, delimiter="|", quoting=csv.QUOTE_NONE):
            if len(row) < 2:
                invalid += 1
                continue
            filename, text = row[0], row[-1]
            speaker = row[1] if len(row) > 2 else "unknown"
            items.append(
                Item(
                    id=filename,
                    split=split,
                    language=default_language,
                    speaker=speaker,
                    corpus=default_corpus,
                    text=text,
                    audio_path=filename,
                    resolved_path=_resolve(filename, manifest.parent, wav_dirs),
                )
            )
    return items, invalid


def read_items(
    manifest: Path, split: str, default_language: str, default_corpus: str
) -> tuple[list[Item], int]:
    if manifest.suffix.lower() == ".csv":
        return _ljspeech_items(manifest, split, default_language, default_corpus)
    return _jsonl_items(manifest, split, default_language, default_corpus)


# ---------------------------------------------------------------------------
# Per-utterance audit
# ---------------------------------------------------------------------------


def _round(value: Any) -> Any:
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return round(value, _ROUND)
    return value


_METRIC_KEYS = (
    "duration_sec",
    "sample_rate",
    "channels",
    "peak",
    "clip_fraction",
    "active_fraction",
    "leading_silence_sec",
    "trailing_silence_sec",
    "noise_floor_dbfs",
    "snr_db",
    "hi_ratio",
    "fmax99_hz",
    "fmax999_hz",
    "f0_voiced_fraction",
    "f0_median_hz",
    "f0_p5_hz",
    "f0_p95_hz",
    "f0_octave_jump_fraction",
    "audio_sha256",
)


def measure(
    item: Item, thresholds: Thresholds, f0_extractor: F0Extractor | None
) -> dict[str, Any]:
    """Measurements, missing measurements and per-file reasons of one row."""
    metrics: dict[str, Any] = dict.fromkeys(_METRIC_KEYS)
    missing: dict[str, str] = {}
    reasons: list[str] = []
    t = thresholds

    def _skip_all(reason: str) -> None:
        for group in ("silence", "snr", "band", "f0"):
            missing.setdefault(group, reason)

    if item.resolved_path is None:
        missing["audio"] = "audio_missing"
        _skip_all("audio_missing")
        return {"metrics": metrics, "missing": missing, "reasons": ["audio_missing"]}

    import soundfile as sf  # noqa: PLC0415

    try:
        samples, sample_rate = sf.read(
            item.resolved_path, dtype="float32", always_2d=True
        )
    except Exception as exc:  # noqa: BLE001 — any decode failure is "unreadable"
        missing["audio"] = f"audio_unreadable: {type(exc).__name__}"
        _skip_all("audio_unreadable")
        return {
            "metrics": metrics,
            "missing": missing,
            "reasons": ["audio_unreadable"],
        }

    sample_rate = int(sample_rate)
    mono = samples.mean(axis=1) if samples.shape[1] > 1 else samples[:, 0]
    metrics["sample_rate"] = sample_rate
    metrics["channels"] = int(samples.shape[1])
    metrics["duration_sec"] = len(mono) / sample_rate if sample_rate else 0.0
    metrics["peak"] = float(np.max(np.abs(samples))) if samples.size else 0.0
    metrics["clip_fraction"] = clip_fraction(samples, t.clip_level, t.clip_min_run)
    metrics["audio_sha256"] = audio_sha256(samples, sample_rate)

    if len(mono) < t.band_n_fft:
        _skip_all("too_short")
        return {"metrics": metrics, "missing": missing, "reasons": ["too_short"]}

    if metrics["clip_fraction"] > t.max_clip_fraction:
        reasons.append("clipping")

    frames = frame_metrics(mono, sample_rate, t.frame_sec, t.silence_dbfs)
    if frames is None:
        missing["silence"] = missing["snr"] = "too_short"
    else:
        metrics.update(frames)
        if frames["active_fraction"] == 0.0:
            # Nothing to judge: band, noise and F0 of silence mean nothing.
            for group in ("snr", "band", "f0"):
                missing[group] = "silent"
            for key in ("noise_floor_dbfs", "snr_db"):
                metrics[key] = None
            return {"metrics": metrics, "missing": missing, "reasons": ["silent"]}
        if frames["snr_db"] < t.min_snr_db:
            reasons.append("low_snr")
        if t.max_edge_silence_sec is not None:
            if frames["leading_silence_sec"] > t.max_edge_silence_sec:
                reasons.append("long_leading_silence")
            if frames["trailing_silence_sec"] > t.max_edge_silence_sec:
                reasons.append("long_trailing_silence")

    band = band_metrics(
        mono,
        sample_rate,
        (t.hi_band_low_hz, t.hi_band_high_hz),
        t.band_n_fft,
        t.band_hop,
    )
    if band is None:
        missing["band"] = "no_energy"
    else:
        metrics.update(band)
        if band["hi_ratio"] < t.hi_ratio_min:
            reasons.append("band_hi_ratio_low")
        if band["fmax999_hz"] < t.fmax999_min_hz:
            reasons.append("band_fmax999_low")

    if f0_extractor is None:
        missing["f0"] = "disabled"
    else:
        try:
            f0, voiced = f0_extractor(mono.astype(np.float64), sample_rate)
        except Exception as exc:  # noqa: BLE001 — recorded, never fatal
            missing["f0"] = f"error: {type(exc).__name__}"
        else:
            f0m = f0_metrics(f0, voiced)
            metrics.update(f0m)
            if f0m["f0_voiced_fraction"] < t.min_f0_voiced_fraction:
                reasons.append("f0_unvoiced")
            jumps = f0m["f0_octave_jump_fraction"]
            if jumps is not None and jumps > t.max_f0_octave_jump_fraction:
                reasons.append("f0_octave_jumps")

    return {"metrics": metrics, "missing": missing, "reasons": reasons}


def _measure_job(
    item: Item, thresholds: Thresholds, f0_extractor: F0Extractor | None
) -> dict[str, Any]:
    return measure(item, thresholds, f0_extractor)


# ---------------------------------------------------------------------------
# Cross-utterance checks, decisions, summary
# ---------------------------------------------------------------------------


def decide(reasons: Iterable[str]) -> str:
    reasons = set(reasons)
    if reasons & REJECT_REASONS:
        return "reject"
    if reasons & REVIEW_REASONS:
        return "review"
    return "keep"


def _apply_duplicates(
    items: list[Item], results: list[dict[str, Any]]
) -> dict[str, Any]:
    """Add per-record duplicate fields and reasons; return the summary part."""
    by_hash: dict[str, list[int]] = defaultdict(list)
    by_text: dict[str, list[int]] = defaultdict(list)
    speaker_splits: dict[str, set[str]] = defaultdict(set)
    for i, (item, res) in enumerate(zip(items, results, strict=True)):
        digest = res["metrics"]["audio_sha256"]
        if digest is not None:
            by_hash[digest].append(i)
        norm = normalize_text(item.text)
        if norm:
            by_text[norm].append(i)
        if item.speaker != "unknown":
            speaker_splits[item.speaker].add(item.split)

    for res in results:
        res["duplicates"] = {
            "audio_group_size": None,
            "audio_other_splits": [],
            "text_other_splits": [],
            "speaker_other_splits": [],
        }

    within_examples: list[list[str]] = []
    within_groups = within_utts = 0
    across_examples: list[dict[str, Any]] = []
    across_groups = 0
    for digest in sorted(by_hash):
        members = by_hash[digest]
        splits = sorted({items[i].split for i in members})
        for i in members:
            dup = results[i]["duplicates"]
            dup["audio_group_size"] = len(members)
            dup["audio_other_splits"] = [s for s in splits if s != items[i].split]
        per_split: dict[str, list[int]] = defaultdict(list)
        for i in members:
            per_split[items[i].split].append(i)
        for split in sorted(per_split):
            group = sorted(per_split[split], key=lambda i: (items[i].id, i))
            if len(group) > 1:
                within_groups += 1
                within_utts += len(group) - 1
                for i in group[1:]:
                    results[i]["reasons"].append("duplicate_audio")
                if len(within_examples) < _EXAMPLES:
                    within_examples.append([f"{split}:{items[i].id}" for i in group])
        if len(splits) > 1:
            across_groups += 1
            for i in members:
                results[i]["reasons"].append("audio_shared_across_splits")
            if len(across_examples) < _EXAMPLES:
                across_examples.append(
                    {
                        "splits": splits,
                        "ids": sorted(
                            f"{items[i].split}:{items[i].id}" for i in members
                        ),
                    }
                )

    text_examples: list[dict[str, Any]] = []
    text_count = 0
    for norm in sorted(by_text):
        members = by_text[norm]
        splits = sorted({items[i].split for i in members})
        if len(splits) < 2:
            continue
        text_count += 1
        for i in members:
            results[i]["duplicates"]["text_other_splits"] = [
                s for s in splits if s != items[i].split
            ]
        if len(text_examples) < _EXAMPLES:
            text_examples.append(
                {
                    "text": norm,
                    "splits": splits,
                    "ids": sorted(f"{items[i].split}:{items[i].id}" for i in members),
                }
            )

    shared_speakers = sorted(s for s, sp in speaker_splits.items() if len(sp) > 1)
    for item, res in zip(items, results, strict=True):
        splits = speaker_splits.get(item.speaker, set())
        res["duplicates"]["speaker_other_splits"] = sorted(splits - {item.split})

    return {
        "audio_within_split": {
            "purpose": (
                "Training redundancy: the same decoded audio more than once in "
                "one split. Later copies (sorted by id) are reject candidates."
            ),
            "groups": within_groups,
            "utterances": within_utts,
            "examples": within_examples,
        },
        "audio_across_splits": {
            "purpose": (
                "Leakage: the same audio in two splits. Every copy is a review "
                "candidate; which one to drop depends on the split's purpose."
            ),
            "groups": across_groups,
            "examples": across_examples,
        },
        "text_across_splits": {
            "purpose": (
                "Text-dependent evaluation: the same normalised sentence in two "
                "splits. Reported only; corpora that share prompts across "
                "speakers have it by design."
            ),
            "texts": text_count,
            "examples": text_examples,
        },
        "speaker_across_splits": {
            "purpose": (
                "Unseen-speaker (zero-shot) evaluation needs disjoint speakers; "
                "seen-speaker evaluation expects them shared. Reported only."
            ),
            "count": len(shared_speakers),
            "speakers": shared_speakers,
        },
    }


def _group_stats(records: list[dict[str, Any]], key: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[str(r[key])].append(r)
    return {name: _stats(groups[name]) for name in sorted(groups)}


def _stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    counts = Counter(r["decision"] for r in records)
    reasons = Counter(reason for r in records for reason in r["reasons"])
    return {
        "utterances": n,
        "keep": counts["keep"],
        "review": counts["review"],
        "reject": counts["reject"],
        "retention_rate": _round(counts["keep"] / n) if n else None,
        "retention_rate_with_review": (
            _round((counts["keep"] + counts["review"]) / n) if n else None
        ),
        "reasons": dict(sorted(reasons.items())),
    }


def _reason_examples(records: list[dict[str, Any]]) -> dict[str, list[str]]:
    examples: dict[str, list[str]] = defaultdict(list)
    for r in records:
        for reason in r["reasons"]:
            if len(examples[reason]) < _EXAMPLES:
                examples[reason].append(f"{r['split']}:{r['id']}")
    return dict(sorted(examples.items()))


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    commit = out.stdout.strip()
    return commit if out.returncode == 0 and commit else "unknown"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    d = Thresholds()
    p = argparse.ArgumentParser(
        prog="python -m piper_train.tools.audit_dataset",
        description="Read-only audit of TTS training audio (issue #1450).",
    )
    p.add_argument("--dataset-dir", type=Path, help="dataset.jsonl or metadata.csv")
    p.add_argument("--dataset-split", default="train", help="split of --dataset-dir")
    p.add_argument(
        "--manifest",
        action="append",
        default=[],
        metavar="SPLIT=PATH",
        help="extra manifest (.jsonl or LJSpeech .csv) for a split; repeatable",
    )
    p.add_argument("--output", type=Path, required=True, help="per-row JSONL")
    p.add_argument(
        "--summary", type=Path, help="summary JSON (default: <output>.summary.json)"
    )
    p.add_argument("--default-language", default="unknown")
    p.add_argument("--default-corpus", default="unknown")
    p.add_argument("--jobs", type=int, default=1, help="worker processes")
    p.add_argument("--no-f0", action="store_true", help="skip F0 (pyworld)")
    p.add_argument("--hi-ratio-min", type=float, default=d.hi_ratio_min)
    p.add_argument("--fmax999-min", type=float, default=d.fmax999_min_hz)
    p.add_argument("--hi-band-low", type=float, default=d.hi_band_low_hz)
    p.add_argument("--hi-band-high", type=float, default=d.hi_band_high_hz)
    p.add_argument("--silence-dbfs", type=float, default=d.silence_dbfs)
    p.add_argument("--clip-level", type=float, default=d.clip_level)
    p.add_argument("--max-clip-fraction", type=float, default=d.max_clip_fraction)
    p.add_argument("--min-snr-db", type=float, default=d.min_snr_db)
    p.add_argument("--max-edge-silence", type=float, default=d.max_edge_silence_sec)
    p.add_argument(
        "--min-f0-voiced-fraction", type=float, default=d.min_f0_voiced_fraction
    )
    p.add_argument(
        "--max-f0-octave-jump-fraction",
        type=float,
        default=d.max_f0_octave_jump_fraction,
    )
    return p


def _thresholds(args: argparse.Namespace) -> Thresholds:
    return Thresholds(
        hi_ratio_min=args.hi_ratio_min,
        fmax999_min_hz=args.fmax999_min,
        hi_band_low_hz=args.hi_band_low,
        hi_band_high_hz=args.hi_band_high,
        silence_dbfs=args.silence_dbfs,
        clip_level=args.clip_level,
        max_clip_fraction=args.max_clip_fraction,
        min_snr_db=args.min_snr_db,
        max_edge_silence_sec=args.max_edge_silence,
        min_f0_voiced_fraction=args.min_f0_voiced_fraction,
        max_f0_octave_jump_fraction=args.max_f0_octave_jump_fraction,
    )


def _error(message: str) -> int:
    print(f"audit_dataset: error: {message}", file=sys.stderr)
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _parser().parse_args(argv)

    sources: list[tuple[str, Path]] = []
    if args.dataset_dir is not None:
        jsonl = args.dataset_dir / "dataset.jsonl"
        csv_path = args.dataset_dir / "metadata.csv"
        if jsonl.is_file():
            sources.append((args.dataset_split, jsonl))
        elif csv_path.is_file():
            sources.append((args.dataset_split, csv_path))
        else:
            return _error(f"no dataset.jsonl or metadata.csv in {args.dataset_dir}")
    for spec in args.manifest:
        split, sep, path = spec.partition("=")
        if not sep or not split or not path:
            return _error(f"--manifest expects SPLIT=PATH, got {spec!r}")
        if not Path(path).is_file():
            return _error(f"manifest not found: {path}")
        sources.append((split, Path(path)))
    if not sources:
        return _error("give --dataset-dir or --manifest")
    if args.jobs < 1:
        return _error("--jobs must be >= 1")

    output: Path = args.output
    summary_path: Path = args.summary or output.with_name(
        output.name.removesuffix(".jsonl") + ".summary.json"
    )

    items: list[Item] = []
    inputs_info: list[dict[str, Any]] = []
    for split, path in sources:
        rows, invalid = read_items(
            path, split, args.default_language, args.default_corpus
        )
        items.extend(rows)
        inputs_info.append(
            {
                "split": split,
                "manifest": str(path),
                "rows": len(rows),
                "invalid": invalid,
            }
        )

    protected = {p.resolve() for _, p in sources}
    protected |= {p.parent.resolve() / "config.json" for _, p in sources}
    protected |= {Path(i.resolved_path).resolve() for i in items if i.resolved_path}
    for out in (output, summary_path):
        if out.resolve() in protected:
            return _error(f"refusing to write over an input: {out}")
    if output.resolve() == summary_path.resolve():
        return _error("--output and --summary must differ")

    thresholds = _thresholds(args)
    if args.no_f0:
        f0_extractor, f0_missing = None, "disabled"
    else:
        f0_extractor, f0_missing = _load_f0_extractor()
        if f0_extractor is None:
            _LOGGER.warning("F0 not measured: %s", f0_missing)

    job = partial(_measure_job, thresholds=thresholds, f0_extractor=f0_extractor)
    if args.jobs == 1:
        results = [job(item) for item in items]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(job, items, chunksize=16))
    if f0_extractor is None:
        for res in results:
            if res["missing"].get("f0") == "disabled":
                res["missing"]["f0"] = f0_missing

    duplicates = _apply_duplicates(items, results)

    tool = {
        "name": TOOL_NAME,
        "git_commit": _git_commit(),
        "thresholds_version": THRESHOLDS_VERSION,
        "thresholds_sha256": thresholds.sha256(),
    }
    records: list[dict[str, Any]] = []
    for item, res in zip(items, results, strict=True):
        reasons = sorted(set(res["reasons"]))
        records.append(
            {
                "id": item.id,
                "split": item.split,
                "language": item.language,
                "speaker": item.speaker,
                "corpus": item.corpus,
                "text": item.text,
                "audio_path": item.audio_path,
                "decision": decide(reasons),
                "reasons": reasons,
                "metrics": {k: _round(v) for k, v in res["metrics"].items()},
                "missing": dict(sorted(res["missing"].items())),
                "not_run": dict(NOT_RUN),
                "duplicates": res["duplicates"],
                "tool": tool,
            }
        )

    id_counts = Counter((r["split"], r["id"]) for r in records)
    missing_summary: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        for group, reason in r["missing"].items():
            missing_summary[group][reason] += 1
    summary = {
        "tool": tool,
        "thresholds": thresholds.as_dict(),
        "inputs": inputs_info,
        "totals": _stats(records),
        "by_split": _group_stats(records, "split"),
        "by_language": _group_stats(records, "language"),
        "by_corpus": _group_stats(records, "corpus"),
        "by_speaker": _group_stats(records, "speaker"),
        "missing": {
            g: dict(sorted(c.items())) for g, c in sorted(missing_summary.items())
        },
        "not_run": {check: len(records) for check in NOT_RUN},
        "duplicate_ids": sorted(f"{s}:{i}" for (s, i), n in id_counts.items() if n > 1),
        "duplicates": duplicates,
        # First rows per reason, in input order, to listen to before trusting a
        # threshold (wrongly excluded rows are found here, not in the counts).
        "reason_examples": _reason_examples(records),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    with open(summary_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(
            json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        )

    totals = summary["totals"]
    _LOGGER.info(
        "audited %d rows: keep %d, review %d, reject %d -> %s, %s",
        totals["utterances"],
        totals["keep"],
        totals["review"],
        totals["reject"],
        output,
        summary_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
