"""Unit tests for scripts/audio_signal_metrics.py (#1441).

Every signal is generated in the test (sine tones, silence, band-limited
noise), so no model, recording or network access is needed.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import wave
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "audio_signal_metrics.py"
SR = 22050


def _load():
    spec = importlib.util.spec_from_file_location("audio_signal_metrics", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def asm():
    return _load()


def _tone(freq: float, seconds: float, amplitude: float = 0.5) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    # Two harmonics so the signal looks a little more like a voiced sound.
    return amplitude * (
        0.7 * np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(2 * np.pi * 2 * freq * t)
    )


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(SR * seconds))


def _utterance(freq: float = 200.0, pause: float = 0.3) -> np.ndarray:
    return np.concatenate(
        [
            _silence(0.1),
            _tone(freq, 0.5),
            _silence(pause),
            _tone(freq, 0.5),
            _silence(0.2),
        ]
    )


def _write_wav(path: Path, signal: np.ndarray, sample_rate: int = SR) -> Path:
    pcm = np.clip(np.round(signal * 32767), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    return path


# ---------------------------------------------------------------------------
# Pauses and utterance length
# ---------------------------------------------------------------------------


def test_pause_stats_measure_leading_trailing_and_internal_pauses(asm):
    stats = asm.pause_stats(_utterance(pause=0.3), SR)
    assert stats["na_reasons"] == {}
    assert stats["leading_silence_sec"] == pytest.approx(0.1, abs=0.02)
    assert stats["trailing_silence_sec"] == pytest.approx(0.2, abs=0.02)
    assert stats["pause_count"] == 1
    assert stats["pause_total_sec"] == pytest.approx(0.3, abs=0.02)
    assert stats["pause_max_sec"] == pytest.approx(0.3, abs=0.02)
    assert stats["speech_span_sec"] == pytest.approx(1.3, abs=0.03)


def test_short_gap_is_not_a_pause(asm):
    stats = asm.pause_stats(_utterance(pause=0.05), SR)
    assert stats["pause_count"] == 0
    assert stats["pause_total_sec"] == 0.0


def test_silence_has_no_pause_measurement(asm):
    stats = asm.pause_stats(_silence(1.0), SR)
    for key in ("speech_span_sec", "pause_count", "pause_total_sec"):
        assert stats[key] is None
        assert stats["na_reasons"][key] == "no_speech_frames"


# ---------------------------------------------------------------------------
# F0 / VUV
# ---------------------------------------------------------------------------


def test_f0_track_finds_the_tone_frequency_and_voicing(asm):
    f0, voiced = asm.f0_track(_utterance(freq=200.0), SR)
    summary = asm.f0_summary(f0, voiced)
    assert summary["na_reasons"] == {}
    assert summary["f0_mean_hz"] == pytest.approx(200.0, rel=0.02)
    assert summary["f0_std_hz"] < 5.0
    # 1.0 s of tone out of 1.6 s.
    assert summary["voiced_ratio"] == pytest.approx(1.0 / 1.6, abs=0.07)


def test_unvoiced_signal_has_no_f0_but_a_measured_voiced_ratio(asm):
    f0, voiced = asm.f0_track(_silence(0.5), SR)
    summary = asm.f0_summary(f0, voiced)
    assert summary["f0_mean_hz"] is None
    assert summary["na_reasons"]["f0_mean_hz"] == "no_voiced_frames"
    assert summary["voiced_ratio"] == 0.0


# ---------------------------------------------------------------------------
# Reference-based metrics and alignment
# ---------------------------------------------------------------------------


def test_identical_reference_has_zero_error_and_records_alignment(asm):
    signal = _utterance()
    result = asm.reference_metrics(signal, SR, signal, SR)
    assert result["na_reasons"] == {}
    assert result["f0_rmse_cents"] == pytest.approx(0.0, abs=1.0)
    assert result["vuv_error_rate"] == pytest.approx(0.0, abs=0.01)
    assert result["high_band_lsd_db"] == pytest.approx(0.0, abs=0.01)
    alignment = result["alignment"]
    assert alignment["method"] == "dtw"
    assert alignment["feature"] == "log_magnitude_spectrum"
    assert alignment["hop_ms"] == pytest.approx(10.0)
    assert alignment["frames_reference"] == alignment["frames_hypothesis"]


def test_pitch_shift_of_one_semitone_is_about_100_cents(asm):
    reference = _utterance(freq=200.0)
    hypothesis = _utterance(freq=200.0 * 2 ** (100 / 1200))
    result = asm.reference_metrics(reference, SR, hypothesis, SR)
    assert result["f0_rmse_cents"] == pytest.approx(100.0, abs=20.0)


def test_dtw_aligns_a_longer_pause(asm):
    reference = _utterance(pause=0.3)
    hypothesis = _utterance(pause=0.6)
    result = asm.reference_metrics(reference, SR, hypothesis, SR)
    alignment = result["alignment"]
    assert alignment["method"] == "dtw"
    assert alignment["frames_hypothesis"] > alignment["frames_reference"]
    assert alignment["path_length"] >= alignment["frames_hypothesis"]
    # Same pitch: after alignment the F0 error stays small.
    assert result["f0_rmse_cents"] < 30.0
    assert result["vuv_error_rate"] < 0.1


def test_missing_high_band_increases_high_band_error(asm):
    rng = np.random.default_rng(0)
    base = _utterance()
    spectrum = np.fft.rfft(rng.standard_normal(base.size))
    freqs = np.fft.rfftfreq(base.size, 1 / SR)
    spectrum[freqs < 6000] = 0
    hiss = np.fft.irfft(spectrum, n=base.size)
    hiss = 0.05 * hiss / np.max(np.abs(hiss))
    reference = base + hiss * (np.abs(base) > 0)
    same = asm.reference_metrics(reference, SR, reference, SR)
    dull = asm.reference_metrics(reference, SR, base, SR)
    assert dull["high_band_lsd_db"] > same["high_band_lsd_db"] + 3.0
    assert dull["alignment"]["high_band_hz"] == pytest.approx(4000.0)


def test_large_inputs_fall_back_to_linear_alignment_and_say_so(asm):
    signal = _utterance()
    result = asm.reference_metrics(signal, SR, signal, SR, max_dtw_cells=100)
    assert result["alignment"]["method"] == "linear"
    assert result["alignment"]["dtw_skipped_reason"] == "too_many_cells"
    assert result["f0_rmse_cents"] == pytest.approx(0.0, abs=1.0)


def test_sample_rate_mismatch_is_not_applicable_with_reason(asm):
    signal = _utterance()
    result = asm.reference_metrics(signal, SR, signal, 16000)
    for key in asm.REFERENCE_METRIC_KEYS:
        assert result[key] is None
        assert result["na_reasons"][key] == "sample_rate_mismatch"
    assert result["alignment"] is None


# ---------------------------------------------------------------------------
# Speaker similarity
# ---------------------------------------------------------------------------


def test_cosine_similarity(asm):
    assert asm.cosine_similarity([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == (
        pytest.approx(1.0),
        None,
    )
    assert asm.cosine_similarity([1.0, 0.0], [0.0, 1.0]) == (pytest.approx(0.0), None)


@pytest.mark.parametrize(
    ("left", "right", "reason"),
    [
        ([1.0, 2.0], [1.0, 2.0, 3.0], "embedding_dimension_mismatch"),
        ([0.0, 0.0], [1.0, 2.0], "zero_norm_embedding"),
        ([math.nan, 1.0], [1.0, 2.0], "non_finite_embedding"),
        ([], [], "empty_embedding"),
        (["a"], [1.0], "non_numeric_embedding"),
    ],
)
def test_cosine_similarity_reports_why_it_is_missing(asm, left, right, reason):
    assert asm.cosine_similarity(left, right) == (None, reason)


# ---------------------------------------------------------------------------
# File-level entry point
# ---------------------------------------------------------------------------


def test_compute_signal_metrics_without_reference_or_embedding(asm, tmp_path):
    wav = _write_wav(tmp_path / "a.wav", _utterance())
    result = asm.compute_signal_metrics(wav)
    metrics = result["metrics"]
    assert set(metrics) == set(asm.SIGNAL_METRIC_KEYS)
    assert metrics["pause_count"] == 1
    assert metrics["f0_mean_hz"] == pytest.approx(200.0, rel=0.02)
    for key in asm.REFERENCE_METRIC_KEYS:
        assert metrics[key] is None
        assert result["na_reasons"][key] == "no_reference_audio"
    assert metrics["speaker_similarity"] is None
    assert result["na_reasons"]["speaker_similarity"] == "no_speaker_embedding"
    assert result["alignment"] is None
    json.dumps(result, allow_nan=False)


def test_compute_signal_metrics_with_reference_and_embedding(asm, tmp_path):
    wav = _write_wav(tmp_path / "a.wav", _utterance())
    ref = _write_wav(tmp_path / "ref.wav", _utterance())
    result = asm.compute_signal_metrics(
        wav,
        reference_path=ref,
        speaker_embedding={
            "reference": [0.1, 0.2, 0.3],
            "synthesized": [0.1, 0.2, 0.3],
        },
    )
    assert result["metrics"]["f0_rmse_cents"] == pytest.approx(0.0, abs=1.0)
    assert result["metrics"]["speaker_similarity"] == pytest.approx(1.0)
    assert result["alignment"]["method"] == "dtw"
    assert result["na_reasons"] == {}
    json.dumps(result, allow_nan=False)


def test_compute_signal_metrics_missing_reference_file_is_missing(asm, tmp_path):
    wav = _write_wav(tmp_path / "a.wav", _utterance())
    result = asm.compute_signal_metrics(wav, reference_path=tmp_path / "nope.wav")
    for key in asm.REFERENCE_METRIC_KEYS:
        assert result["metrics"][key] is None
        assert result["na_reasons"][key] == "reference_audio_unreadable"


def test_signal_config_is_recorded(asm):
    config = asm.signal_config()
    assert config["f0"]["method"] == "normalized_autocorrelation"
    assert config["pause"]["threshold_db"] == pytest.approx(-40.0)
    assert config["alignment"]["method"] == "dtw"
    json.dumps(config, allow_nan=False)
