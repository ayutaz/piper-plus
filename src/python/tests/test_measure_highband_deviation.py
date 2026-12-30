"""Tests for ``piper_train.tools.measure_highband_deviation`` (issue #1443).

The metric, ported from the research branch ``feat/zero-shot-speaker-identity``:
the Welch power (nperseg 1024) of each file is summed per 500 Hz band from
2750 to 10250 Hz and divided by the file's total power, in dB; the bands are
averaged over the files in dB, and ``abs_mean_db`` is the mean over the bands
of |synthesized mean - real mean|.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib

import numpy as np
import pytest
import soundfile as sf

from piper_train.tools import measure_highband_deviation as hb


pytestmark = pytest.mark.unit


SR = 22050


def _write(path: pathlib.Path, audio: np.ndarray, sr: int = SR) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio.astype(np.float32), sr, subtype="FLOAT")
    return path


def _noise(seed: int, seconds: float = 1.0, sr: int = SR) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(int(sr * seconds)) * 0.1


def _sine(freq: float, seconds: float = 1.0, sr: int = SR) -> np.ndarray:
    t = np.arange(int(sr * seconds)) / sr
    return 0.5 * np.sin(2 * np.pi * freq * t)


# --- band edges -----------------------------------------------------------


def test_band_edges_cover_2750_to_10250_in_500_hz_steps():
    edges = hb.high_band_edges(SR)
    assert edges[0] == 2750
    assert edges[-1] == 10250
    assert np.all(np.diff(edges) == 500)
    assert len(edges) - 1 == 15


def test_band_edges_stop_at_nyquist_for_a_lower_rate():
    # 16 kHz: Nyquist 8000 Hz, so the last full band ends at 7750 Hz.
    edges = hb.high_band_edges(16000)
    assert edges[0] == 2750
    assert edges[-1] == 7750
    assert len(edges) - 1 == 10


def test_band_edges_need_at_least_one_band():
    with pytest.raises(ValueError, match="no 500 Hz band"):
        hb.high_band_edges(5000)


# --- band shares from a spectrum (hand computed) --------------------------


def test_band_shares_include_the_low_edge_and_exclude_the_high_edge():
    # Bins exactly on 2750 and 3250 Hz: 2750 belongs to the first band,
    # 3250 to the second.
    freqs = np.array([0.0, 1000.0, 2750.0, 3000.0, 3250.0, 3500.0])
    power = np.array([10.0, 20.0, 1.0, 2.0, 4.0, 3.0])
    shares = hb.band_shares_from_spectrum(freqs, power, [2750, 3250, 3750])
    total = power.sum()  # 40: bins outside every band count in the total
    assert shares == pytest.approx(
        [10 * math.log10(3.0 / total), 10 * math.log10(7.0 / total)]
    )


def test_an_empty_band_is_floored_not_minus_infinity():
    freqs = np.array([0.0, 3000.0])
    power = np.array([1.0, 1.0])
    shares = hb.band_shares_from_spectrum(freqs, power, [2750, 3250, 3750])
    assert shares[0] == pytest.approx(10 * math.log10(0.5))
    assert shares[1] == pytest.approx(-200.0)  # 10 * log10(1e-20)


def test_silence_is_an_error_not_a_number():
    with pytest.raises(ValueError, match="no power"):
        hb.band_shares_db(np.zeros(SR, dtype=np.float32), SR)


def test_a_sine_in_the_first_band_puts_its_power_there():
    shares = hb.band_shares_db(_sine(3000.0), SR)
    assert shares[0] > -0.1
    assert np.all(shares[1:] < -40.0)


# --- deviation from band shares (hand computed) ---------------------------


def test_deviation_averages_files_in_db_then_compares_the_means():
    test = np.array([[-10.0, -20.0], [-12.0, -22.0]])  # mean [-11, -21]
    real = np.array([[-10.0, -25.0]])
    out = hb.deviation_from_shares(test, real)
    assert out["per_band_db"] == pytest.approx([-1.0, 4.0])
    assert out["abs_mean_db"] == pytest.approx(2.5)
    assert out["signed_mean_db"] == pytest.approx(1.5)
    assert out["n_test"] == 2
    assert out["n_real"] == 1


def test_deviation_of_a_voice_with_itself_is_zero():
    wavs = [_noise(1), _noise(2)]
    out = hb.voice_deviation(wavs, wavs, SR)
    assert out["abs_mean_db"] == pytest.approx(0.0, abs=1e-9)


def test_deviation_needs_files_on_both_sides():
    with pytest.raises(ValueError, match="synthesized"):
        hb.voice_deviation([], [_noise(1)], SR)
    with pytest.raises(ValueError, match="real"):
        hb.voice_deviation([_noise(1)], [], SR)


# --- reading directories ---------------------------------------------------


def test_real_audio_is_resampled_to_the_synthesized_rate(tmp_path):
    # The same noise at 44.1 kHz and at 22.05 kHz differs only above 11 kHz,
    # which no band reaches, so the deviation stays small.
    rng = np.random.default_rng(3)
    hi = rng.standard_normal(44100) * 0.1
    test_dir = tmp_path / "synth"
    real_dir = tmp_path / "real"
    import soxr

    _write(test_dir / "a.wav", soxr.resample(hi, 44100, SR, quality="HQ"))
    _write(real_dir / "a.wav", hi, sr=44100)
    report = hb.measure_voice(test_dir, real_dir, resampler="soxr-hq")
    assert report["sample_rate"] == SR
    assert report["abs_mean_db"] < 0.05
    assert report["resampler"] == "soxr-hq"


def test_the_resampler_can_be_chosen_and_is_recorded(tmp_path):
    _write(tmp_path / "synth" / "a.wav", _noise(4))
    _write(tmp_path / "real" / "a.wav", _noise(5, sr=44100), sr=44100)
    a = hb.measure_voice(tmp_path / "synth", tmp_path / "real", resampler="soxr-hq")
    b = hb.measure_voice(
        tmp_path / "synth", tmp_path / "real", resampler="torchaudio-kaiser-best"
    )
    assert a["resampler"] == "soxr-hq"
    assert b["resampler"] == "torchaudio-kaiser-best"
    assert a["abs_mean_db"] == pytest.approx(b["abs_mean_db"], abs=0.05)


def test_an_unknown_resampler_is_an_error(tmp_path):
    _write(tmp_path / "synth" / "a.wav", _noise(4))
    _write(tmp_path / "real" / "a.wav", _noise(5))
    with pytest.raises(ValueError, match="resampler"):
        hb.measure_voice(tmp_path / "synth", tmp_path / "real", resampler="linear")


def test_synthesized_files_at_two_rates_are_an_error(tmp_path):
    _write(tmp_path / "synth" / "a.wav", _noise(4))
    _write(tmp_path / "synth" / "b.wav", _noise(5, sr=16000), sr=16000)
    _write(tmp_path / "real" / "a.wav", _noise(6))
    with pytest.raises(ValueError, match="one sample rate"):
        hb.measure_voice(tmp_path / "synth", tmp_path / "real")


def test_an_empty_directory_is_an_error(tmp_path):
    (tmp_path / "synth").mkdir()
    _write(tmp_path / "real" / "a.wav", _noise(6))
    with pytest.raises(ValueError, match="no wav"):
        hb.measure_voice(tmp_path / "synth", tmp_path / "real")


def test_the_report_pins_every_file_by_sha256(tmp_path):
    path = _write(tmp_path / "synth" / "a.wav", _noise(4))
    _write(tmp_path / "real" / "b.wav", _noise(5))
    report = hb.measure_voice(tmp_path / "synth", tmp_path / "real")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert report["files"]["synthesized"] == [{"file": "a.wav", "sha256": digest}]
    assert report["files"]["real"][0]["file"] == "b.wav"


# --- set layout and CLI ------------------------------------------------------


def _make_set(root: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    set_dir = root / "set"
    synth = root / "synth"
    groups = {}
    for i, group in enumerate(("ja_a", "ja_b")):
        _write(set_dir / "groups" / group / "speaker" / "r0.wav", _noise(10 + i))
        _write(set_dir / "groups" / group / "speaker" / "c0.wav", _noise(20 + i))
        _write(set_dir / "groups" / group / "floor" / "f0.wav", _noise(30 + i))
        _write(synth / group / "s0.wav", _noise(40 + i))
        groups[group] = {"references": ["r0.wav"]}
    (set_dir / "set.json").write_text(json.dumps({"groups": groups}))
    return set_dir, synth


def test_set_mode_measures_every_group_against_its_speaker_files(tmp_path):
    set_dir, synth = _make_set(tmp_path)
    report = hb.measure_set(set_dir, synth)
    assert sorted(report["groups"]) == ["ja_a", "ja_b"]
    assert report["groups"]["ja_a"]["n_real"] == 2  # references count as real
    assert report["abs_mean_db"] == pytest.approx(
        np.mean([g["abs_mean_db"] for g in report["groups"].values()])
    )


def test_set_mode_without_a_shared_group_is_an_error(tmp_path):
    set_dir, _ = _make_set(tmp_path)
    (tmp_path / "other").mkdir()
    with pytest.raises(ValueError, match="no group"):
        hb.measure_set(set_dir, tmp_path / "other")


def test_cli_writes_the_report(tmp_path, capsys):
    set_dir, synth = _make_set(tmp_path)
    out = tmp_path / "report.json"
    assert (
        hb.main(
            ["--set-dir", str(set_dir), "--synth-root", str(synth), "--out", str(out)]
        )
        == 0
    )
    report = json.loads(out.read_text())
    assert report["schema"] == hb.SCHEMA
    assert report["resampler"] == "soxr-hq"
    assert "mean" in capsys.readouterr().out


def test_cli_single_voice_mode(tmp_path):
    _write(tmp_path / "synth" / "a.wav", _noise(4))
    _write(tmp_path / "real" / "a.wav", _noise(5))
    out = tmp_path / "r.json"
    hb.main(
        [
            "--test",
            str(tmp_path / "synth"),
            "--real",
            str(tmp_path / "real"),
            "--resampler",
            "torchaudio-kaiser-best",
            "--out",
            str(out),
        ]
    )
    report = json.loads(out.read_text())
    assert report["resampler"] == "torchaudio-kaiser-best"
    assert report["n_test"] == 1
