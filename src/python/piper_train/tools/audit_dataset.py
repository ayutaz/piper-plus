"""Read-only audit of a TTS training dataset (issue #1450).

Measures every utterance of one or more manifests and writes, per utterance,
a decision candidate (``keep`` / ``review`` / ``reject``), the reasons, the
measurements, the measurements that could not be taken (``missing``), the
checks that do not apply to the file (``not_applicable``, for example the SNR
of an utterance without a pause), the checks this tool does not run
(``not_run``) and the tool revision. Neither ``missing`` nor
``not_applicable`` decides anything: a check that cannot be made is not a
failed check. A summary
gives retention per language / speaker / corpus / split and the split overlap
of audio, text and speakers.

The tool never writes to its inputs: manifests and audio are only read, and it
refuses an output path that is one of its inputs. Applying the decisions
(dropping rows from ``dataset.jsonl``) is a separate, explicit step:
``python -m piper_train.tools.apply_audit``.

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

Effective band (``reject``: ``band_cutoff60_low``)
    ``cutoff60_hz``: the highest frequency within 60 dB of the peak of the
    power spectrum averaged over the active frames only (Hann, 2048-point
    FFT, hop 512, at the file's own sample rate, DC removed; active as
    defined under Silence). ``reject`` below 8000 Hz. It measures the shape of
    the recording's band (a low-pass, audio resampled from a lower rate, a
    narrow-band channel), not how much high-frequency energy the voice has.
    The 8 kHz default comes from the #1450 audit of the train splits only:
    of the utterances the old per-utterance gate rejected, 98-99 % in ja / en
    / zh were not low-pass shaped (cutoff60 medians 12-15 kHz, most read
    correctly by ASR) while the recordings judged truly band-limited stopped
    at 4.8-6.8 kHz. It has not been checked by listening. The cutoff cannot
    exceed Nyquist: 16 kHz audio passes only when its spectrum reaches 8 kHz.
    ``hi_ratio`` (energy in 5.5-9 kHz over the total energy of the long-term
    spectrum of the whole file) and ``fmax99`` / ``fmax999`` (the lowest
    frequency below which 99 % / 99.9 % of that energy lies) are recorded as
    measurements. They decide nothing by default: per utterance they follow
    the voice (short utterances, humming, low or breathy voices fall below
    them in full-band recordings). ``--hi-ratio-min`` / ``--fmax999-min``
    turn them into ``review`` reasons (``band_hi_ratio_low`` /
    ``band_fmax999_low``). Their old defaults ``hi_ratio >= 0.0005`` and
    ``fmax999 >= 6000 Hz`` are the v9 data gate ("案 Z") of the zero-shot
    research branch (``docs/design/zero-shot-noise-root-cause-pqmf.md`` §5.6
    and ``zero-shot-decoder-p1-train-spec-2026-10-29.json`` on
    ``feat/zero-shot-speaker-identity``), made to remove band-limited corpora
    such as Zeroth-Korean (fmax99 median 3.0 kHz), not single utterances.
Silence (``reject``: ``silent``)
    A 30 ms frame is active when its RMS is at least -34 dB relative to the
    file's peak sample: the RMS 0.02 (-34 dBFS) of
    ``piper_train.norm_audio.energy_vad_numpy`` applied after peak
    normalisation, so a quiet recording (AISHELL-3 peaks of 0.03-0.08) is not
    silence. A file is ``silent`` when its peak is below 0.01 (-40 dBFS,
    ``--min-peak``) or no frame is active. Every such file was also silent
    under the earlier absolute -34 dBFS rule. Preprocessing differs:
    ``preprocess`` uses the absolute -34 dBFS only to trim leading / trailing
    silence and keeps a file in which no frame reaches it untrimmed, and
    ``prepare_multilingual_dataset`` runs no VAD at all for AISHELL-3 and
    CML-TTS; neither drops a file as silent nor normalises its level.
    Leading / trailing silence (relative to the peak) is measured;
    ``--max-edge-silence`` (off by default, preprocessing trims edges) turns
    it into ``review``.
Clipping (``review``: ``clipping``, provisional)
    Fraction of samples in runs of >= 3 consecutive samples at ``|x| >=
    0.999`` (a single full-scale peak of a normalised file is not clipping);
    ``review`` above 0.1 %.
Background noise (``review``: ``low_snr``, provisional)
    Frame-energy percentile SNR: 95th minus 10th percentile of 30 ms frame
    power in dB; ``review`` below 15 dB. The 10th percentile is the noise
    floor estimate (``noise_floor_dbfs``). It is only an estimate of the
    noise when the quietest frames are noise, so the SNR is not judged
    (``not_applicable``, ``snr_db`` ``null``) in two cases.
    ``digital_silence``: the noise floor is below -100 dBFS (pauses of digital
    silence: nothing to measure; over 10 % of the ja files).
    ``no_pauses``: more than 90 % of the frames are active
    (``--snr-max-active-fraction``) and the spectral flatness of the quietest 10 % of
    frames (200 Hz up to 8 kHz or 0.8 x cutoff60, ``noise_flatness``) is
    below 0.3 (``--min-noise-flatness``; white noise is about 0.56, a voiced
    frame near 0), so those frames are voice. On the ja corpus all 25 old
    ``low_snr`` files were such utterances (active fraction 0.91-0.97,
    flatness 0.001-0.28, median 0.06; 21 of them read correctly by ASR).
    Broadband noise loud enough to fill the pauses makes every frame active
    but keeps a high flatness, and is still judged. Strongly coloured noise
    (brown, rumble) that fills the pauses has a low flatness like voice and
    is not judged (``no_pauses``): a missed check, never a wrong exclusion.
    Files with pauses are judged whatever their flatness.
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
Transcript (``reject``: ``text_empty``; ``review``: ``text_too_short``)
    The text after NFKC, case folding and removing punctuation, symbols and
    spaces (as for text duplicates). ``text_empty``: nothing is left (CML-TTS
    segments whose transcript is ``-``, ``—`` or ``.``): there is nothing to
    phonemise. ``text_too_short``: fewer than 2 characters are left
    (``--min-text-chars``). A manifest row without a ``text`` field is
    ``missing`` ``text: no_text_field`` and not judged.
Speaking rate (``review``: ``text_rate_low``, provisional)
    Finds a transcript that covers only part of the audio (the first sentence
    of several) without ASR. ``text_units`` counts the transcript: the kana of
    the reading for ``ja`` (``pyopenjtalk.g2p(..., kana=True)`` of the NFKC
    text, small ャュョァィゥェォ not counted, ``text_unit`` ``kana``), the
    characters left after the normalisation above for ``zh`` (one Han
    character per syllable), ``ko`` (one Hangul block per syllable) and
    ``en`` / ``es`` / ``fr`` / ``pt`` / ``sv`` (letters, ``text_unit``
    ``char``). ``speech_sec`` is ``duration_sec x active_fraction``,
    ``text_rate`` their ratio and ``text_rate_rel`` the ratio to the median
    ``text_rate`` of the same corpus, language and speaker. ``review`` below
    0.4 (``--min-text-rate-rel``; 0 turns the reason off). The 0.4 comes from
    the #1450 audit of the ja train split: below it were 554 of 60,233
    utterances (0.9 %), 329 of them from the speaker whose transcripts often
    stop after the first sentence, and 34 of the 43 that ASR had read were
    misread (CER > 0.3); 0.5 doubles the rows and lowers that share to about
    60 %. Not judged (``not_applicable`` ``text_rate``): no transcript
    (``no_text``), a language without a counter (``no_counter``), no active
    frame (``silent``), and a speaker with fewer than 20 measured rates
    (``few_utterances``, ``--min-rate-utterances``): a median of a few rows
    says nothing about the speaker. Without pyopenjtalk the ``ja`` rate is
    ``missing`` (``pyopenjtalk_unavailable``). The speaker's median includes
    the truncated rows, so a speaker whose transcripts are mostly truncated
    (CML-TTS dev / test: 25-56 %) is not found by this check.
External transcript score (``review``: ``transcript_score_low`` /
``transcript_score_high``, off by default)
    ``--transcript-score-field NAME`` reads a number from the manifest rows
    (CML-TTS ``levenshtein``, the CER of an ASR run elsewhere) into
    ``transcript_score``. ``--min-transcript-score`` makes a lower score a
    ``review`` (``transcript_score_low``, a similarity: the #1450 audit used
    ``levenshtein < 0.7``); ``--max-transcript-score`` makes a higher score a
    ``review`` (``transcript_score_high``, an error rate). A row without the
    field, or with a value that is not a finite number, is ``missing``
    (``no_field`` / ``invalid_value``) and not judged; LJSpeech ``.csv``
    rows have no named fields.
Missing data
    ``audio_missing`` / ``audio_unreadable`` / ``too_short`` (fewer samples
    than one 2048-point frame) are ``reject`` candidates: such a row cannot be
    trained on. The measurements that could not be taken are ``null`` in
    ``metrics`` with the reason in ``missing``.

Not run
-------
ASR, phoneme recognition and forced alignment (reading mismatches) are not
run by this version; every record says so in ``not_run`` and they never
decide anything. The speaking rate and an external score column (above) are
the reading checks this version makes. A later version can fill them per language with a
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
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from piper_train import worker_threads


_LOGGER = logging.getLogger("piper_train.tools.audit_dataset")

TOOL_NAME = "piper_train.tools.audit_dataset"
# Bump when a measurement definition or a default threshold changes, so
# records made with different rules are not compared as if they were equal.
THRESHOLDS_VERSION = "3"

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
        "band_cutoff60_low",
        "duplicate_audio",
        "text_empty",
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
        "band_hi_ratio_low",
        "band_fmax999_low",
        "text_too_short",
        "text_rate_low",
        "transcript_score_low",
        "transcript_score_high",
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
    cutoff60_min_hz: float = 8000.0
    cutoff_range_db: float = 60.0
    hi_ratio_min: float | None = None
    fmax999_min_hz: float | None = None
    hi_band_low_hz: float = 5500.0
    hi_band_high_hz: float = 9000.0
    band_n_fft: int = 2048
    band_hop: int = 512
    frame_sec: float = 0.03
    # dB relative to the file's peak: the -34 dBFS of energy_vad_numpy applied
    # after peak normalisation, so the recording level does not matter.
    silence_rel_db: float = round(20.0 * math.log10(0.02), 2)  # -33.98
    min_peak: float = 0.01
    clip_level: float = 0.999
    clip_min_run: int = 3
    max_clip_fraction: float = 0.001
    min_snr_db: float = 15.0
    snr_max_active_fraction: float = 0.9
    min_noise_flatness: float = 0.3
    digital_silence_dbfs: float = -100.0
    min_text_chars: int = 2
    min_text_rate_rel: float = 0.4
    min_rate_utterances: int = 20
    transcript_score_field: str | None = None
    min_transcript_score: float | None = None
    max_transcript_score: float | None = None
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


def band_cutoff(
    audio: np.ndarray,
    sample_rate: int,
    active_rel_db: float = -33.98,
    range_db: float = 60.0,
    n_fft: int = 2048,
    hop: int = 512,
) -> float | None:
    """Highest frequency within ``range_db`` of the spectral peak (``cutoff60``).

    The power spectrum is averaged over the active frames only (frame RMS at
    or above ``active_rel_db`` relative to the file's peak sample), so pauses,
    the recording level and the length of the utterance do not move it. A
    recording that lost the top of its band (low-pass, resampled from a lower
    rate, a narrow-band channel) stops well below Nyquist; a full-band
    recording of a voice with little high-frequency energy (humming, a low or
    breathy voice) still reaches it, because breath and room noise stay within
    60 dB. Returns None when no frame is active. The caller checks that the
    signal holds at least ``n_fft`` samples.
    """
    x = np.asarray(audio, dtype=np.float64)
    x = x - x.mean()
    peak = float(np.max(np.abs(x)))
    if not math.isfinite(peak) or peak <= 0.0:
        return None
    frames = _frames(x, n_fft, hop)
    rms_db = 10.0 * np.log10(np.mean(frames**2, axis=1) / peak**2 + 1e-30)
    active = frames[rms_db >= active_rel_db]
    if len(active) == 0:
        return None
    power = (np.abs(np.fft.rfft(active * np.hanning(n_fft), axis=1)) ** 2).mean(axis=0)
    db = 10.0 * np.log10(power + 1e-30)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    return float(freqs[np.flatnonzero(db >= db.max() - range_db)[-1]])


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


def spectral_flatness(
    frames: np.ndarray, sample_rate: int, band: tuple[float, float] = (200.0, 8000.0)
) -> float | None:
    """Median over frames of the spectral flatness in ``band``.

    Flatness is the geometric over the arithmetic mean of the power, measured
    in ``band`` (capped at Nyquist) to ignore mains hum and the roll-off above
    8 kHz: about 0.56 for white noise, near 0 for a voiced frame. Over the
    whole band it mostly measures the spectral tilt, so strongly coloured
    noise (brown, rumble) also scores low; flatness within narrow bands did
    not separate quiet voice from noise on the ja corpus (#1450).
    """
    if len(frames) == 0:
        return None
    length = frames.shape[1]
    power = np.abs(np.fft.rfft(frames * np.hanning(length), axis=1)) ** 2 + 1e-30
    freqs = np.fft.rfftfreq(length, 1.0 / sample_rate)
    keep = (freqs >= band[0]) & (freqs <= min(band[1], sample_rate / 2))
    if not keep.any():
        return None
    p = power[:, keep]
    flatness = np.exp(np.mean(np.log(p), axis=1)) / np.mean(p, axis=1)
    return float(np.median(flatness))


def frame_metrics(
    audio: np.ndarray,
    sample_rate: int,
    frame_sec: float,
    silence_rel_db: float,
    digital_silence_dbfs: float = -100.0,
    flatness_high_hz: float = 8000.0,
) -> dict[str, float | None] | None:
    """Silence and percentile-SNR measurements over non-overlapping frames.

    A frame is active when its RMS is at or above ``silence_rel_db`` relative
    to the file's peak sample. ``noise_flatness`` is the spectral flatness of
    the quietest 10 % of frames (those above ``digital_silence_dbfs``) between
    200 Hz and ``flatness_high_hz`` (give a frequency below the recording's
    cutoff, so the empty top of a band-limited file does not count): high when they are noise
    (pauses, or noise loud enough to fill them), low when they are voice (an
    utterance without a pause).
    """
    frame_len = max(1, round(frame_sec * sample_rate))
    n = len(audio) // frame_len
    if n < 2:
        return None
    frames = np.asarray(audio[: n * frame_len], dtype=np.float64).reshape(n, frame_len)
    power = np.mean(frames**2, axis=1)
    db = 10.0 * np.log10(power + 1e-12)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 0.0:
        active = db - 20.0 * math.log10(peak) >= silence_rel_db
    else:
        active = np.zeros(n, dtype=bool)
    frame_dur = frame_len / sample_rate
    if active.any():
        idx = np.flatnonzero(active)
        leading = float(idx[0] * frame_dur)
        trailing = float((n - 1 - idx[-1]) * frame_dur)
    else:
        leading = trailing = float(n * frame_dur)
    noise = float(np.percentile(db, 10))
    speech = float(np.percentile(db, 95))
    quiet = frames[(db <= noise) & (db > digital_silence_dbfs)]
    return {
        "active_fraction": float(active.mean()),
        "leading_silence_sec": leading,
        "trailing_silence_sec": trailing,
        "noise_floor_dbfs": noise,
        "snr_db": speech - noise,
        "noise_flatness": spectral_flatness(
            quiet, sample_rate, (200.0, flatness_high_hz)
        ),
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
# Transcript length
# ---------------------------------------------------------------------------

# Languages whose transcript length is counted (``text_units``). ``ja``: kana
# of the reading, since kanji stand for one to several morae; the others:
# characters after ``normalize_text`` (letters, or one Han character / Hangul
# block per syllable).
KANA_LANGUAGES = frozenset({"ja"})
CHAR_LANGUAGES = frozenset({"zh", "ko", "en", "es", "fr", "pt", "sv"})
_SMALL_KANA = frozenset("ャュョァィゥェォ")

KanaCounter = Callable[[str], int]


def _primary_language(language: str) -> str:
    return language.strip().lower().replace("_", "-").split("-")[0]


def _kana_count(text: str) -> int:
    import pyopenjtalk  # noqa: PLC0415 — optional, loaded on the first ja row

    kana = pyopenjtalk.g2p(unicodedata.normalize("NFKC", text), kana=True)
    return sum(
        1 for ch in kana if unicodedata.category(ch)[0] == "L" and ch not in _SMALL_KANA
    )


def _load_kana_counter() -> tuple[KanaCounter | None, str | None]:
    """Return ``(counter, None)`` or ``(None, reason it is unavailable)``."""
    try:
        import pyopenjtalk  # noqa: F401, PLC0415
    except Exception as exc:  # noqa: BLE001 — any import failure means "missing"
        return None, f"pyopenjtalk_unavailable: {type(exc).__name__}: {exc}"
    return _kana_count, None


def count_text_units(text: str, language: str) -> tuple[int, str] | None:
    """``(count, unit)`` of a transcript, or None for a language without a
    counter. Raises when the counter for the language cannot be loaded."""
    lang = _primary_language(language)
    if lang in KANA_LANGUAGES:
        counter, why = _load_kana_counter()
        if counter is None:
            raise RuntimeError(why)
        return counter(text), "kana"
    if lang in CHAR_LANGUAGES:
        return len(normalize_text(text)), "char"
    return None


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
    has_text: bool = True  # False when the manifest row has no text field
    # --transcript-score-field: the value, or why there is none.
    transcript_score: float | None = None
    transcript_score_missing: str | None = None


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


def _score_value(row: dict[str, Any], field: str) -> tuple[float | None, str | None]:
    """The number in ``row[field]`` or ``(None, why there is none)``."""
    value = row.get(field)
    if value is None:
        return None, "no_field"
    if isinstance(value, bool):
        return None, "invalid_value"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None, "invalid_value"
    if not math.isfinite(number):
        return None, "invalid_value"
    return number, None


def _jsonl_items(
    manifest: Path,
    split: str,
    default_language: str,
    default_corpus: str,
    score_field: str | None = None,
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
            score, score_missing = (
                _score_value(row, score_field) if score_field else (None, None)
            )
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
                    has_text=row.get("text") is not None,
                    transcript_score=score,
                    transcript_score_missing=score_missing,
                )
            )
    return items, invalid


def _ljspeech_items(
    manifest: Path,
    split: str,
    default_language: str,
    default_corpus: str,
    *,
    single_speaker: bool = False,
    score_field: str | None = None,
) -> tuple[list[Item], int]:
    """The rows of an LJSpeech ``metadata.csv``, read as preprocess reads them.

    ``id|text`` or ``id|speaker|text``; with *single_speaker* a third column
    is LJSpeech's ``id|text|normalized_text`` (the last column is the text,
    the second is not read). A row preprocess stops on (fewer than 2 or more
    than 3 columns, an empty id, text or read speaker) counts as invalid.
    """
    import csv  # noqa: PLC0415

    wav_dirs = [manifest.parent / "wav", manifest.parent / "wavs"]
    items: list[Item] = []
    invalid = 0
    with open(manifest, encoding="utf-8", newline="") as f:
        # Split on "|" only: a " in the text is literal, not a csv quote.
        for row in csv.reader(f, delimiter="|", quoting=csv.QUOTE_NONE):
            if not 2 <= len(row) <= 3:
                invalid += 1
                continue
            filename, text = row[0], row[-1]
            reads_speaker = len(row) == 3 and not single_speaker
            speaker = row[1] if reads_speaker else "unknown"
            read = [filename, text, speaker] if reads_speaker else [filename, text]
            if any(not value.strip() for value in read):
                invalid += 1
                continue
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
                    # The columns of metadata.csv have no names.
                    transcript_score_missing="no_field" if score_field else None,
                )
            )
    return items, invalid


def read_items(
    manifest: Path,
    split: str,
    default_language: str,
    default_corpus: str,
    *,
    single_speaker: bool = False,
    score_field: str | None = None,
) -> tuple[list[Item], int]:
    if manifest.suffix.lower() == ".csv":
        return _ljspeech_items(
            manifest,
            split,
            default_language,
            default_corpus,
            single_speaker=single_speaker,
            score_field=score_field,
        )
    return _jsonl_items(manifest, split, default_language, default_corpus, score_field)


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
    "noise_flatness",
    "cutoff60_hz",
    "hi_ratio",
    "fmax99_hz",
    "fmax999_hz",
    "f0_voiced_fraction",
    "f0_median_hz",
    "f0_p5_hz",
    "f0_p95_hz",
    "f0_octave_jump_fraction",
    "audio_sha256",
    "text_units",
    "text_unit",
    "speech_sec",
    "text_rate",
    "text_rate_rel",
    "transcript_score",
)


def text_check(item: Item, thresholds: Thresholds) -> tuple[list[str], str | None]:
    """Reasons from the transcript, or ``([], "no_text_field")``.

    ``text_empty``: nothing is left after removing punctuation, symbols and
    spaces (``-``, ``—``, ``.``): there is nothing to phonemise.
    ``text_too_short``: fewer than ``min_text_chars`` characters are left.
    """
    if not item.has_text:
        return [], "no_text_field"
    length = len(normalize_text(item.text))
    if length == 0:
        return ["text_empty"], None
    if length < thresholds.min_text_chars:
        return ["text_too_short"], None
    return [], None


def measure(
    item: Item, thresholds: Thresholds, f0_extractor: F0Extractor | None
) -> dict[str, Any]:
    """Measurements, missing measurements and per-file reasons of one row.

    ``not_applicable`` holds the checks that do not apply to this file (a
    measurement that exists but cannot answer the question, for example the
    noise of an utterance without a pause); they decide nothing.
    """
    res = _measure_audio(item, thresholds, f0_extractor)
    text_reasons, text_missing = text_check(item, thresholds)
    res["reasons"].extend(text_reasons)
    if text_missing is not None:
        res["missing"]["text"] = text_missing
    _measure_text_rate(item, res)
    score_check(item, thresholds, res)
    return res


def _measure_text_rate(item: Item, res: dict[str, Any]) -> None:
    """``text_units`` / ``speech_sec`` / ``text_rate`` of one row.

    The comparison with the speaker's median needs every row and is made by
    ``_apply_text_rate``. A row that cannot be measured gets the reason in
    ``not_applicable`` (nothing to measure) or ``missing`` (not measured).
    """
    metrics, missing = res["metrics"], res["missing"]
    not_applicable = res["not_applicable"]
    if not item.has_text or not normalize_text(item.text):
        not_applicable["text_rate"] = "no_text"
        return
    lang = _primary_language(item.language)
    if lang not in KANA_LANGUAGES and lang not in CHAR_LANGUAGES:
        not_applicable["text_rate"] = "no_counter"
        return
    duration, active = metrics["duration_sec"], metrics["active_fraction"]
    if duration is None or active is None:
        missing["text_rate"] = missing.get("audio") or missing.get(
            "silence", "no_audio_measurement"
        )
        return
    if not active:
        not_applicable["text_rate"] = "silent"
        return
    metrics["speech_sec"] = duration * active
    try:
        counted = count_text_units(item.text, item.language)
    except Exception as exc:  # noqa: BLE001 — recorded, never fatal
        message = str(exc) if isinstance(exc, RuntimeError) else ""
        missing["text_rate"] = (
            message
            if message.startswith("pyopenjtalk_unavailable")
            else f"error: {type(exc).__name__}"
        )
        return
    if counted is None or counted[0] <= 0:
        not_applicable["text_rate"] = "no_text"
        return
    metrics["text_units"], metrics["text_unit"] = counted
    metrics["text_rate"] = counted[0] / metrics["speech_sec"]


def score_check(item: Item, thresholds: Thresholds, res: dict[str, Any]) -> None:
    """``transcript_score`` from ``--transcript-score-field`` and its reasons."""
    if thresholds.transcript_score_field is None:
        return
    score = item.transcript_score
    if score is None:
        res["missing"]["transcript_score"] = item.transcript_score_missing or "no_field"
        return
    res["metrics"]["transcript_score"] = score
    low, high = thresholds.min_transcript_score, thresholds.max_transcript_score
    if low is not None and score < low:
        res["reasons"].append("transcript_score_low")
    if high is not None and score > high:
        res["reasons"].append("transcript_score_high")


def _measure_audio(
    item: Item, thresholds: Thresholds, f0_extractor: F0Extractor | None
) -> dict[str, Any]:
    metrics: dict[str, Any] = dict.fromkeys(_METRIC_KEYS)
    missing: dict[str, str] = {}
    not_applicable: dict[str, str] = {}
    reasons: list[str] = []
    t = thresholds

    def _result(reasons: list[str]) -> dict[str, Any]:
        return {
            "metrics": metrics,
            "missing": missing,
            "not_applicable": not_applicable,
            "reasons": reasons,
        }

    def _skip_all(reason: str) -> None:
        for group in ("silence", "snr", "band", "f0"):
            missing.setdefault(group, reason)

    if item.resolved_path is None:
        missing["audio"] = "audio_missing"
        _skip_all("audio_missing")
        return _result(["audio_missing"])

    import soundfile as sf  # noqa: PLC0415

    try:
        samples, sample_rate = sf.read(
            item.resolved_path, dtype="float32", always_2d=True
        )
    except Exception as exc:  # noqa: BLE001 — any decode failure is "unreadable"
        missing["audio"] = f"audio_unreadable: {type(exc).__name__}"
        _skip_all("audio_unreadable")
        return _result(["audio_unreadable"])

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
        return _result(["too_short"])

    if metrics["clip_fraction"] > t.max_clip_fraction:
        reasons.append("clipping")

    cutoff = band_cutoff(
        mono, sample_rate, t.silence_rel_db, t.cutoff_range_db, t.band_n_fft, t.band_hop
    )
    frames = frame_metrics(
        mono,
        sample_rate,
        t.frame_sec,
        t.silence_rel_db,
        t.digital_silence_dbfs,
        # Stay below the transition band of a band-limited recording.
        min(8000.0, 0.8 * cutoff) if cutoff else 8000.0,
    )
    mono_peak = float(np.max(np.abs(mono)))
    if frames is None:
        missing["silence"] = missing["snr"] = "too_short"
    else:
        metrics.update(frames)
    if mono_peak < t.min_peak or (frames is not None and not frames["active_fraction"]):
        # Nothing to judge: band, noise and F0 of silence mean nothing.
        for group in ("snr", "band", "f0"):
            missing[group] = "silent"
        for key in ("noise_floor_dbfs", "snr_db", "noise_flatness"):
            metrics[key] = None
        return _result(["silent"])
    if frames is not None:
        if frames["noise_floor_dbfs"] < t.digital_silence_dbfs:
            # Pauses of digital silence: there is no noise to measure.
            not_applicable["snr"] = "digital_silence"
        elif frames["active_fraction"] > t.snr_max_active_fraction and (
            frames["noise_flatness"] is None
            or frames["noise_flatness"] < t.min_noise_flatness
        ):
            # No pause, and the quietest frames are voice, not noise that
            # fills the pauses: the percentile has no noise to measure.
            not_applicable["snr"] = "no_pauses"
        elif frames["snr_db"] < t.min_snr_db:
            reasons.append("low_snr")
        if "snr" in not_applicable:
            metrics["snr_db"] = None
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
        if t.hi_ratio_min is not None and band["hi_ratio"] < t.hi_ratio_min:
            reasons.append("band_hi_ratio_low")
        if t.fmax999_min_hz is not None and band["fmax999_hz"] < t.fmax999_min_hz:
            reasons.append("band_fmax999_low")
    if cutoff is None:
        missing.setdefault("band", "no_active_frames")
    else:
        metrics["cutoff60_hz"] = cutoff
        if cutoff < t.cutoff60_min_hz:
            reasons.append("band_cutoff60_low")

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

    return _result(reasons)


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


def _apply_text_rate(
    items: list[Item], results: list[dict[str, Any]], thresholds: Thresholds
) -> None:
    """``text_rate_rel`` against the median rate of the row's speaker.

    Speakers are grouped by corpus, language and speaker id across splits.
    A group is judged when it has at least ``min_rate_utterances`` rows with
    a transcript, a counter and measured audio, and as many measured rates.
    Otherwise its rows with a rate are ``few_utterances``; so are the rows
    whose count is missing (no pyopenjtalk) when the group is too small even
    with them, so that the record of a small speaker does not depend on an
    optional package.
    """
    eligible: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for i, (item, res) in enumerate(zip(items, results, strict=True)):
        if "text_rate" in res["not_applicable"]:
            continue
        if res["metrics"]["speech_sec"] is None:
            continue  # audio not measured: missing already
        key = (item.corpus, _primary_language(item.language), item.speaker)
        eligible[key].append(i)
    minimum = thresholds.min_rate_utterances
    for members in eligible.values():
        rates = [
            results[i]["metrics"]["text_rate"]
            for i in members
            if results[i]["metrics"]["text_rate"] is not None
        ]
        if len(members) < minimum or len(rates) < minimum:
            for i in members:
                if len(members) < minimum or results[i]["metrics"]["text_rate"]:
                    results[i]["missing"].pop("text_rate", None)
                    results[i]["not_applicable"]["text_rate"] = "few_utterances"
            continue
        median = float(np.median(rates))
        for i in members:
            rate = results[i]["metrics"]["text_rate"]
            if rate is None or median <= 0.0:
                continue
            rel = rate / median
            results[i]["metrics"]["text_rate_rel"] = rel
            if rel < thresholds.min_text_rate_rel:
                results[i]["reasons"].append("text_rate_low")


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
    p.add_argument(
        "--single-speaker",
        action="store_true",
        help="LJSpeech metadata.csv: a 3rd column is the normalized text "
        "(id|text|normalized_text), not id|speaker|text, as with "
        "piper_train.preprocess --single-speaker",
    )
    p.add_argument("--default-corpus", default="unknown")
    p.add_argument("--jobs", type=int, default=1, help="worker processes")
    p.add_argument("--no-f0", action="store_true", help="skip F0 (pyworld)")
    p.add_argument(
        "--cutoff60-min",
        type=float,
        default=d.cutoff60_min_hz,
        help=(
            "reject (band_cutoff60_low) below this cutoff60 in Hz: the highest "
            "frequency within 60 dB of the spectral peak of the active frames. "
            "The default 8000 comes from measurements of the #1450 train "
            "splits only (band rejects that were low-pass shaped vs not) and "
            "has not been checked by listening (default: %(default)s)"
        ),
    )
    p.add_argument(
        "--hi-ratio-min",
        type=float,
        default=d.hi_ratio_min,
        help=(
            "review (band_hi_ratio_low) below this 5.5-9 kHz energy share; off "
            "by default: per utterance it follows the voice (short, humming, "
            "low or breathy), not the recording. The v9 corpus gate used 0.0005"
        ),
    )
    p.add_argument(
        "--fmax999-min",
        type=float,
        default=d.fmax999_min_hz,
        help=(
            "review (band_fmax999_low) below this 99.9 %% energy edge in Hz; off "
            "by default for the same reason. The v9 corpus gate used 6000"
        ),
    )
    p.add_argument("--hi-band-low", type=float, default=d.hi_band_low_hz)
    p.add_argument("--hi-band-high", type=float, default=d.hi_band_high_hz)
    p.add_argument(
        "--silence-rel-db",
        type=float,
        default=d.silence_rel_db,
        help=(
            "a 30 ms frame is active at or above this RMS in dB relative to "
            "the file's peak sample (default: %(default)s)"
        ),
    )
    p.add_argument(
        "--min-peak",
        type=float,
        default=d.min_peak,
        help=(
            "reject as silent when the peak sample is below this (default: "
            "%(default)s, -40 dBFS)"
        ),
    )
    p.add_argument("--clip-level", type=float, default=d.clip_level)
    p.add_argument("--max-clip-fraction", type=float, default=d.max_clip_fraction)
    p.add_argument("--min-snr-db", type=float, default=d.min_snr_db)
    p.add_argument(
        "--snr-max-active-fraction",
        type=float,
        default=d.snr_max_active_fraction,
        help=(
            "above this active fraction a file has no pause; its SNR is "
            "not_applicable (no_pauses) unless the quietest frames are noise "
            "(see --min-noise-flatness) (default: %(default)s)"
        ),
    )
    p.add_argument(
        "--min-noise-flatness",
        type=float,
        default=d.min_noise_flatness,
        help=(
            "in a file without a pause, the quietest 10 %% of frames count as "
            "noise (and the SNR is judged) at this spectral flatness or more; "
            "below it they are voice (default: %(default)s)"
        ),
    )
    p.add_argument(
        "--min-text-chars",
        type=int,
        default=d.min_text_chars,
        help=(
            "review (text_too_short) a transcript with fewer characters after "
            "removing punctuation, symbols and spaces (default: %(default)s)"
        ),
    )
    p.add_argument(
        "--min-text-rate-rel",
        type=float,
        default=d.min_text_rate_rel,
        help=(
            "review (text_rate_low) a row whose speaking rate (kana for ja, "
            "characters otherwise, per second of active audio) is below this "
            "share of its speaker's median: a transcript that covers only "
            "part of the audio. 0 turns the reason off (default: %(default)s)"
        ),
    )
    p.add_argument(
        "--min-rate-utterances",
        type=int,
        default=d.min_rate_utterances,
        help=(
            "judge the speaking rate only for speakers with at least this "
            "many measured rows (default: %(default)s)"
        ),
    )
    p.add_argument(
        "--transcript-score-field",
        metavar="NAME",
        default=d.transcript_score_field,
        help=(
            "read a transcript score from this manifest field (CML-TTS "
            "levenshtein, an external ASR CER); rows without it are missing"
        ),
    )
    p.add_argument(
        "--min-transcript-score",
        type=float,
        default=d.min_transcript_score,
        help="review (transcript_score_low) below this score (a similarity)",
    )
    p.add_argument(
        "--max-transcript-score",
        type=float,
        default=d.max_transcript_score,
        help="review (transcript_score_high) above this score (an error rate)",
    )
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
        cutoff60_min_hz=args.cutoff60_min,
        hi_ratio_min=args.hi_ratio_min,
        fmax999_min_hz=args.fmax999_min,
        hi_band_low_hz=args.hi_band_low,
        hi_band_high_hz=args.hi_band_high,
        silence_rel_db=args.silence_rel_db,
        min_peak=args.min_peak,
        clip_level=args.clip_level,
        max_clip_fraction=args.max_clip_fraction,
        min_snr_db=args.min_snr_db,
        snr_max_active_fraction=args.snr_max_active_fraction,
        min_noise_flatness=args.min_noise_flatness,
        min_text_chars=args.min_text_chars,
        min_text_rate_rel=args.min_text_rate_rel,
        min_rate_utterances=args.min_rate_utterances,
        transcript_score_field=args.transcript_score_field,
        min_transcript_score=args.min_transcript_score,
        max_transcript_score=args.max_transcript_score,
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
    if args.min_rate_utterances < 1:
        return _error("--min-rate-utterances must be >= 1")
    if args.transcript_score_field is None and (
        args.min_transcript_score is not None or args.max_transcript_score is not None
    ):
        return _error(
            "--min-transcript-score / --max-transcript-score need "
            "--transcript-score-field"
        )

    output: Path = args.output
    summary_path: Path = args.summary or output.with_name(
        output.name.removesuffix(".jsonl") + ".summary.json"
    )

    items: list[Item] = []
    inputs_info: list[dict[str, Any]] = []
    for split, path in sources:
        rows, invalid = read_items(
            path,
            split,
            args.default_language,
            args.default_corpus,
            single_speaker=args.single_speaker,
            score_field=args.transcript_score_field,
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
        # One thread per numerical library in each worker (worker_threads).
        with worker_threads.process_pool(args.jobs) as pool:
            results = list(pool.map(job, items, chunksize=16))
    if f0_extractor is None:
        for res in results:
            if res["missing"].get("f0") == "disabled":
                res["missing"]["f0"] = f0_missing

    duplicates = _apply_duplicates(items, results)
    _apply_text_rate(items, results, thresholds)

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
                "not_applicable": dict(sorted(res["not_applicable"].items())),
                "not_run": dict(NOT_RUN),
                "duplicates": res["duplicates"],
                "tool": tool,
            }
        )

    id_counts = Counter((r["split"], r["id"]) for r in records)
    missing_summary: dict[str, Counter] = defaultdict(Counter)
    not_applicable_summary: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        for group, reason in r["missing"].items():
            missing_summary[group][reason] += 1
        for group, reason in r["not_applicable"].items():
            not_applicable_summary[group][reason] += 1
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
        "not_applicable": {
            g: dict(sorted(c.items()))
            for g, c in sorted(not_applicable_summary.items())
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
