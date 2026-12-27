#!/usr/bin/env python3
"""Tests for the benchmark tools.

These tests are designed to run without actual TTS models by using
mock/dummy data where inference would otherwise be needed.

Usage:
    uv run python -m pytest tools/benchmark/test_benchmark.py -v
"""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

# ---------------------------------------------------------------------------
# Locate project root and benchmark directory
# ---------------------------------------------------------------------------

BENCHMARK_DIR = Path(__file__).resolve().parent
TEXTS_DIR = BENCHMARK_DIR / "texts"
MODELS_YAML = BENCHMARK_DIR / "models.yaml"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _create_wav(path: Path, *, sample_rate: int = 22050, duration_sec: float = 1.0) -> None:
    """Create a minimal mono 16-bit WAV file with a sine wave."""
    n_frames = int(sample_rate * duration_sec)
    t = np.linspace(0, duration_sec, n_frames, endpoint=False)
    # 440 Hz sine at -6 dBFS
    samples = (np.sin(2 * np.pi * 440 * t) * 16384).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())


def _create_silent_wav(path: Path, *, sample_rate: int = 22050, duration_sec: float = 1.0) -> None:
    """Create a silent mono 16-bit WAV file."""
    n_frames = int(sample_rate * duration_sec)
    data = b"\x00\x00" * n_frames
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(data)


# ===========================================================================
# TestModelsConfig
# ===========================================================================


class TestModelsConfig:
    """models.yaml parsing tests."""

    def test_load_models_config(self):
        """models.yaml should parse correctly and contain expected keys."""
        with open(MODELS_YAML, encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        models = raw.get("models", [])
        assert len(models) > 0, "models.yaml should define at least one model"

        for model in models:
            assert "name" in model, "Each model must have a 'name' key"
            assert "type" in model, "Each model must have a 'type' key"

    def test_known_model_types(self):
        """All model types should be known values."""
        with open(MODELS_YAML, encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        known_types = {"piper-plus", "external"}
        for model in raw.get("models", []):
            assert model["type"] in known_types, (
                f"Unknown model type '{model['type']}' for model '{model['name']}'"
            )

    def test_piper_plus_models_have_path(self):
        """piper-plus type models must have a 'path' key."""
        with open(MODELS_YAML, encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        for model in raw.get("models", []):
            if model["type"] == "piper-plus":
                assert "path" in model, (
                    f"piper-plus model '{model['name']}' must have a 'path' key"
                )

    def test_external_models_have_command(self):
        """External type models must have a 'command' key."""
        with open(MODELS_YAML, encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        for model in raw.get("models", []):
            if model["type"] == "external":
                assert "command" in model, (
                    f"external model '{model['name']}' must have a 'command' key"
                )

    def test_env_var_expansion(self):
        """${MODELS_DIR} should be expanded using os.environ."""
        from generate_samples import _expand_env  # noqa: PLC0415

        # Set a test environment variable
        os.environ["MODELS_DIR"] = "/tmp/test_models"
        try:
            result = _expand_env("${MODELS_DIR}/some-model.onnx")
            assert result == "/tmp/test_models/some-model.onnx"
        finally:
            del os.environ["MODELS_DIR"]

    def test_env_var_expansion_missing(self):
        """Missing env vars should be left as-is."""
        from generate_samples import _expand_env  # noqa: PLC0415

        # Ensure the var does not exist
        os.environ.pop("NONEXISTENT_VAR_XYZ", None)
        result = _expand_env("${NONEXISTENT_VAR_XYZ}/path")
        assert result == "${NONEXISTENT_VAR_XYZ}/path"

    def test_load_models_config_expands_env(self):
        """_load_models_config should expand environment variables in paths."""
        from generate_samples import _load_models_config  # noqa: PLC0415

        os.environ["MODELS_DIR"] = "/data/test"
        try:
            models = _load_models_config(MODELS_YAML)
            # At least one piper-plus model should have an expanded path
            piper_models = [m for m in models if m.get("type") == "piper-plus"]
            assert len(piper_models) > 0
            for m in piper_models:
                assert "${MODELS_DIR}" not in m["path"], (
                    f"Path not expanded for model '{m['name']}': {m['path']}"
                )
                assert m["path"].startswith("/data/test")
        finally:
            del os.environ["MODELS_DIR"]


# ===========================================================================
# TestComputeMetrics
# ===========================================================================


class TestComputeMetrics:
    """Automatic metrics computation tests."""

    def test_compute_audio_duration(self):
        """WAV file duration should be computed correctly."""
        from compute_metrics import _read_wav_info  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "test.wav"
            _create_wav(wav_path, sample_rate=22050, duration_sec=2.0)
            info = _read_wav_info(wav_path)
            assert abs(info["duration_sec"] - 2.0) < 0.01

    def test_compute_audio_duration_short(self):
        """Short audio duration should also be handled correctly."""
        from compute_metrics import _read_wav_info  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "short.wav"
            _create_wav(wav_path, sample_rate=22050, duration_sec=0.1)
            info = _read_wav_info(wav_path)
            assert abs(info["duration_sec"] - 0.1) < 0.01

    def test_sample_rate_check(self):
        """Sample rate verification should flag mismatches."""
        from compute_metrics import _read_wav_info  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmpdir:
            # Correct sample rate
            wav_ok = Path(tmpdir) / "ok.wav"
            _create_wav(wav_ok, sample_rate=22050)
            info_ok = _read_wav_info(wav_ok)
            assert info_ok["sample_rate_ok"] is True

            # Wrong sample rate
            wav_bad = Path(tmpdir) / "bad.wav"
            _create_wav(wav_bad, sample_rate=16000)
            info_bad = _read_wav_info(wav_bad)
            assert info_bad["sample_rate_ok"] is False

    def test_compute_rms(self):
        """RMS level should be a reasonable negative dB value for a sine wave."""
        from compute_metrics import _compute_rms_db  # noqa: PLC0415

        # -6 dBFS sine wave (amplitude = 0.5)
        t = np.linspace(0, 1.0, 22050, endpoint=False)
        audio = 0.5 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
        rms = _compute_rms_db(audio)
        # RMS of a sine with amplitude 0.5 is 0.5/sqrt(2) ~ -6 dB + (-3 dB) = ~ -9 dB
        assert -12.0 < rms < -5.0, f"RMS {rms} dB out of expected range"

    def test_compute_rms_silence(self):
        """RMS of silence should be -100 dB."""
        from compute_metrics import _compute_rms_db  # noqa: PLC0415

        audio = np.zeros(22050, dtype=np.float32)
        rms = _compute_rms_db(audio)
        assert rms == -100.0

    def test_compute_peak_db(self):
        """Peak level should match the expected amplitude."""
        from compute_metrics import _compute_peak_db  # noqa: PLC0415

        # Full-scale signal
        audio = np.ones(1000, dtype=np.float32)
        peak = _compute_peak_db(audio)
        assert abs(peak - 0.0) < 0.1, f"Expected ~0 dBFS, got {peak}"

    def test_silence_ratio(self):
        """Silence ratio should be 1.0 for a fully silent signal."""
        from compute_metrics import _compute_silence_ratio  # noqa: PLC0415

        audio = np.zeros(22050, dtype=np.float32)  # 1 second of silence
        ratio = _compute_silence_ratio(audio)
        assert ratio == 1.0

    def test_silence_ratio_loud(self):
        """Silence ratio should be ~0.0 for a loud signal."""
        from compute_metrics import _compute_silence_ratio  # noqa: PLC0415

        t = np.linspace(0, 1.0, 22050, endpoint=False)
        audio = 0.5 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
        ratio = _compute_silence_ratio(audio)
        assert ratio < 0.05, f"Expected near-zero silence ratio, got {ratio}"

    def test_silence_ratio_empty(self):
        """Empty audio has no silence ratio (None), not a 0.0 that reads as speech."""
        from compute_metrics import _compute_silence_ratio  # noqa: PLC0415

        audio = np.array([], dtype=np.float32)
        assert _compute_silence_ratio(audio) is None
        # shorter than one 10 ms frame: no frame to judge either
        assert _compute_silence_ratio(np.ones(10, dtype=np.float32)) is None

    def test_scan_samples_dir(self):
        """_scan_samples_dir should find WAV files in model/lang/ structure."""
        from compute_metrics import _scan_samples_dir  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            # Create model/lang/text_id.wav structure
            (base / "model-a" / "ja").mkdir(parents=True)
            (base / "model-a" / "en").mkdir(parents=True)
            _create_wav(base / "model-a" / "ja" / "000.wav")
            _create_wav(base / "model-a" / "ja" / "001.wav")
            _create_wav(base / "model-a" / "en" / "000.wav")

            samples = _scan_samples_dir(base)
            assert len(samples) == 3
            models = {s["model"] for s in samples}
            assert models == {"model-a"}
            langs = {s["language"] for s in samples}
            assert langs == {"ja", "en"}

    def test_utmos_audio_loader_reads_first_channel_and_resamples(self):
        """UTMOS audio loading works without torchaudio/torchcodec."""
        soundfile = pytest.importorskip(
            "soundfile", reason="UTMOS audio loading requires soundfile"
        )
        from compute_metrics import _load_utmos_audio  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "stereo.wav"
            n_frames = 22050
            first = np.sin(np.linspace(0, 2 * np.pi, n_frames, endpoint=False))
            second = np.zeros(n_frames)
            soundfile.write(wav_path, np.column_stack((first, second)), 22050)

            audio, sample_rate = _load_utmos_audio(wav_path)

        assert sample_rate == 16000
        assert audio.shape == (16000,)
        assert audio.dtype == np.float32
        assert np.max(np.abs(audio)) > 0.5

    def test_utmos_scores_use_fake_predictor_without_model_download(self, monkeypatch):
        """UTMOS scoring uses the loaded waveform and keeps the JSON score shape."""
        torch = pytest.importorskip("torch", reason="UTMOS scoring requires torch")
        soundfile = pytest.importorskip(
            "soundfile", reason="UTMOS audio loading requires soundfile"
        )
        from compute_metrics import _compute_utmos_scores  # noqa: PLC0415

        seen: list[tuple[tuple[int, ...], int]] = []

        class FakePredictor:
            def to(self, _device):
                return self

            def eval(self):
                return self

            def __call__(self, waveform, *, sr):
                seen.append((tuple(waveform.shape), sr))
                return torch.tensor(3.25, device=waveform.device)

        monkeypatch.setattr(torch.hub, "load", lambda *args, **kwargs: FakePredictor())

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "sample.wav"
            _create_wav(wav_path, sample_rate=22050)
            scores = _compute_utmos_scores([wav_path])

        assert scores == {str(wav_path): 3.25}
        assert seen == [((1, 16000), 16000)]

    def test_utmos_all_failures_exit_without_writing_report(self, monkeypatch):
        """--utmos must fail instead of writing an all-missing report."""
        import compute_metrics  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmpdir:
            samples_dir = Path(tmpdir) / "samples"
            wav_path = samples_dir / "model-a" / "ja" / "000.wav"
            wav_path.parent.mkdir(parents=True)
            _create_wav(wav_path)
            output_path = Path(tmpdir) / "metrics.json"

            monkeypatch.setattr(compute_metrics, "_compute_utmos_scores", lambda _: {})
            monkeypatch.setattr(
                sys,
                "argv",
                [
                    "compute_metrics.py",
                    "--samples-dir",
                    str(samples_dir),
                    "--output",
                    str(output_path),
                    "--utmos",
                ],
            )

            with pytest.raises(SystemExit) as exc_info:
                compute_metrics.main()

        assert exc_info.value.code == 1
        assert not output_path.exists()


# ===========================================================================
# TestMosSurvey
# ===========================================================================


class TestMosSurvey:
    """MOS survey HTML generation tests."""

    def _make_samples_dir(self, tmpdir: str) -> Path:
        """Create a minimal samples directory with WAV files."""
        base = Path(tmpdir)
        for model in ("model-a", "model-b"):
            for lang in ("ja", "en"):
                d = base / model / lang
                d.mkdir(parents=True)
                _create_wav(d / "000.wav", duration_sec=0.5)
                _create_wav(d / "001.wav", duration_sec=0.5)
        return base

    def test_generate_html_contains_audio(self):
        """Generated HTML should contain base64-encoded audio data URIs."""
        from generate_mos_survey import _generate_html, _scan_samples  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmpdir:
            samples_dir = self._make_samples_dir(tmpdir)
            samples = _scan_samples(samples_dir)
            assert len(samples) > 0

            html = _generate_html(
                samples,
                texts={},
                evaluator_id_hint=5,
                randomize=False,
                blind=True,
            )

            assert "data:audio/wav;base64," in html
            assert "<audio" in html
            assert "MOS Evaluation Survey" in html

    def test_generate_html_contains_all_samples(self):
        """HTML should contain one card per sample."""
        from generate_mos_survey import _generate_html, _scan_samples  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmpdir:
            samples_dir = self._make_samples_dir(tmpdir)
            samples = _scan_samples(samples_dir)
            n = len(samples)

            html = _generate_html(
                samples,
                texts={},
                evaluator_id_hint=5,
                randomize=False,
                blind=True,
            )

            # Each sample should have a rating group
            assert html.count('class="rating-group"') == n

    def test_generate_html_randomizes(self):
        """Randomization should produce different orderings (probabilistic)."""
        import random as _random  # noqa: PLC0415

        from generate_mos_survey import _generate_html, _scan_samples  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmpdir:
            samples_dir = self._make_samples_dir(tmpdir)
            samples = _scan_samples(samples_dir)

            # Generate two HTMLs with different seeds
            _random.seed(42)
            html_a = _generate_html(
                samples[:],
                texts={},
                evaluator_id_hint=5,
                randomize=True,
                blind=True,
            )

            _random.seed(99)
            html_b = _generate_html(
                samples[:],
                texts={},
                evaluator_id_hint=5,
                randomize=True,
                blind=True,
            )

            # With 8 samples, probability of identical ordering is 1/8! ~ 0.002%
            # We check the SAMPLE_METADATA JSON array ordering differs
            assert html_a != html_b, (
                "Two different random seeds should produce different HTML output"
            )

    def test_generate_html_blind_hides_model_name(self):
        """Blind mode should not show model names in the HTML."""
        from generate_mos_survey import _generate_html, _scan_samples  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmpdir:
            samples_dir = self._make_samples_dir(tmpdir)
            samples = _scan_samples(samples_dir)

            html = _generate_html(
                samples,
                texts={},
                evaluator_id_hint=5,
                randomize=False,
                blind=True,
            )

            # In blind mode, model name should only appear in JS metadata,
            # not in visible card headers (i.e., no "model-a / ja" labels)
            assert "model-a / ja" not in html
            assert "model-b / en" not in html

    def test_encode_wav_base64(self):
        """_encode_wav_base64 should produce a valid data URI."""
        from generate_mos_survey import _encode_wav_base64  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "test.wav"
            _create_wav(wav_path, duration_sec=0.1)
            data_uri = _encode_wav_base64(wav_path)
            assert data_uri.startswith("data:audio/wav;base64,")
            # Verify the base64 content is decodable
            import base64  # noqa: PLC0415

            b64_part = data_uri.split(",", 1)[1]
            decoded = base64.b64decode(b64_part)
            # Should start with RIFF header
            assert decoded[:4] == b"RIFF"


# ===========================================================================
# TestTextFiles
# ===========================================================================


class TestTextFiles:
    """Test sentence file validation."""

    EXPECTED_LANGUAGES = ["ja", "en", "zh", "es", "fr", "pt"]

    def test_all_languages_have_texts(self):
        """All 6 languages should have a text file."""
        for lang in self.EXPECTED_LANGUAGES:
            txt_path = TEXTS_DIR / f"{lang}.txt"
            assert txt_path.exists(), f"Missing text file for language '{lang}'"

    def test_each_file_has_10_lines(self):
        """Each text file should contain exactly 10 non-empty lines."""
        for lang in self.EXPECTED_LANGUAGES:
            txt_path = TEXTS_DIR / f"{lang}.txt"
            lines = [
                line.strip()
                for line in txt_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            assert len(lines) == 10, (
                f"{lang}.txt has {len(lines)} non-empty lines, expected 10"
            )

    def test_no_empty_lines_in_middle(self):
        """Text files should not have blank lines between sentences."""
        for lang in self.EXPECTED_LANGUAGES:
            txt_path = TEXTS_DIR / f"{lang}.txt"
            content = txt_path.read_text(encoding="utf-8")
            # Strip trailing whitespace/newlines, then check
            stripped = content.rstrip()
            lines = stripped.split("\n")
            for i, line in enumerate(lines):
                assert line.strip(), (
                    f"{lang}.txt has empty line at position {i + 1}"
                )

    def test_text_files_are_utf8(self):
        """All text files should be valid UTF-8."""
        for lang in self.EXPECTED_LANGUAGES:
            txt_path = TEXTS_DIR / f"{lang}.txt"
            # This will raise UnicodeDecodeError if not valid UTF-8
            txt_path.read_text(encoding="utf-8")

    def test_load_texts_function(self):
        """_load_texts should load the correct number of sentences."""
        from generate_samples import _load_texts  # noqa: PLC0415

        texts = _load_texts(TEXTS_DIR, self.EXPECTED_LANGUAGES)
        assert len(texts) == 6
        for lang in self.EXPECTED_LANGUAGES:
            assert lang in texts
            assert len(texts[lang]) == 10


# ===========================================================================
# TestGenerateSamplesHelpers
# ===========================================================================


class TestGenerateSamplesHelpers:
    """Tests for helper functions in generate_samples.py."""

    def test_audio_float_to_int16(self):
        """_audio_float_to_int16 should normalize and clip to int16 range."""
        from generate_samples import _audio_float_to_int16  # noqa: PLC0415

        audio = np.array([0.0, 0.5, 1.0, -0.5, -1.0], dtype=np.float32)
        result = _audio_float_to_int16(audio)
        assert result.dtype == np.int16
        # Max absolute value should be near 32767
        assert np.max(np.abs(result)) <= 32767

    def test_write_wav_creates_file(self):
        """_write_wav should create a valid WAV file."""
        from generate_samples import _write_wav  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "out.wav"
            data = np.zeros(22050, dtype=np.int16)
            _write_wav(str(out), 22050, data)
            assert out.exists()
            with wave.open(str(out), "rb") as wf:
                assert wf.getframerate() == 22050
                assert wf.getnchannels() == 1
                assert wf.getnframes() == 22050

    def test_read_wav_duration(self):
        """_read_wav_duration should return correct duration."""
        from generate_samples import _read_wav_duration  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "test.wav"
            _create_wav(wav_path, sample_rate=22050, duration_sec=1.5)
            duration = _read_wav_duration(str(wav_path))
            assert abs(duration - 1.5) < 0.01

    def test_rtf_is_none_when_audio_has_no_duration(self):
        """A zero-length clip has no RTF; 0.0 would read as infinitely fast."""
        from generate_samples import _rtf  # noqa: PLC0415

        assert _rtf(0.5, 0.0) is None
        assert _rtf(0.5, 2.0) == pytest.approx(0.25)

    def test_rtf_summary_skips_missing_values(self):
        from generate_samples import _summarize_rtf  # noqa: PLC0415

        summary = _summarize_rtf(
            [
                {"model": "m", "language": "ja", "rtf": 0.2},
                {"model": "m", "language": "ja", "rtf": None},
                {"model": "m", "language": "ja", "rtf": 0.4},
                {"model": "m", "language": "en", "rtf": None},
            ]
        )
        assert summary[("m", "ja")] == {
            "n": 2,
            "missing": 1,
            "mean": pytest.approx(0.3),
        }
        assert summary[("m", "en")] == {"n": 0, "missing": 1, "mean": None}


# ===========================================================================
# TestMissingMeasurements (#1441)
# ===========================================================================


def _run_compute_metrics(monkeypatch, samples_dir: Path, output: Path, *extra: str):
    import compute_metrics  # noqa: PLC0415

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compute_metrics.py",
            "--samples-dir",
            str(samples_dir),
            "--output",
            str(output),
            *extra,
        ],
    )
    compute_metrics.main()
    return json.loads(output.read_text(encoding="utf-8"))


class TestMissingMeasurements:
    """Missing RTF / UTMOS values stay missing instead of entering the mean."""

    def _make_samples(self, root: Path, n: int = 4) -> Path:
        samples_dir = root / "samples"
        lang_dir = samples_dir / "model-a" / "ja"
        lang_dir.mkdir(parents=True)
        for i in range(n):
            _create_wav(lang_dir / f"{i:03d}.wav")
        return samples_dir

    def test_missing_rtf_is_excluded_from_aggregate_and_counted(
        self, monkeypatch, tmp_path
    ):
        samples_dir = self._make_samples(tmp_path)
        (samples_dir / "generation_results.json").write_text(
            json.dumps(
                {
                    "results": [
                        {
                            "model": "model-a",
                            "language": "ja",
                            "text_id": "000",
                            "rtf": 0.2,
                        },
                        {
                            "model": "model-a",
                            "language": "ja",
                            "text_id": "001",
                            "rtf": 0.4,
                        },
                        # no rtf key at all
                        {"model": "model-a", "language": "ja", "text_id": "002"},
                        # legacy sentinel written by older tools
                        {
                            "model": "model-a",
                            "language": "ja",
                            "text_id": "003",
                            "rtf": -1.0,
                        },
                    ]
                }
            )
        )
        report = _run_compute_metrics(monkeypatch, samples_dir, tmp_path / "m.json")

        agg = report["aggregate_metrics"][0]
        assert agg["rtf_mean"] == pytest.approx(0.3)
        assert agg["rtf_std"] == pytest.approx(0.1)
        assert agg["rtf_min"] == pytest.approx(0.2)
        assert agg["rtf_n"] == 2
        assert agg["rtf_missing"] == 2
        per_sample = {m["text_id"]: m for m in report["per_sample_metrics"]}
        assert per_sample["002"]["rtf"] is None
        assert per_sample["003"]["rtf"] is None
        assert per_sample["000"]["rtf"] == pytest.approx(0.2)

    def test_samples_absent_from_generation_results_count_as_missing_rtf(
        self, monkeypatch, tmp_path
    ):
        samples_dir = self._make_samples(tmp_path, n=2)
        (samples_dir / "generation_results.json").write_text(
            json.dumps(
                {
                    "results": [
                        {
                            "model": "model-a",
                            "language": "ja",
                            "text_id": "000",
                            "rtf": 0.2,
                        }
                    ]
                }
            )
        )
        report = _run_compute_metrics(monkeypatch, samples_dir, tmp_path / "m.json")
        agg = report["aggregate_metrics"][0]
        assert agg["rtf_n"] == 1
        assert agg["rtf_missing"] == 1

    def test_all_rtf_missing_reports_no_mean(self, monkeypatch, tmp_path):
        samples_dir = self._make_samples(tmp_path, n=1)
        (samples_dir / "generation_results.json").write_text(
            json.dumps(
                {
                    "results": [
                        {
                            "model": "model-a",
                            "language": "ja",
                            "text_id": "000",
                            "rtf": None,
                        }
                    ]
                }
            )
        )
        report = _run_compute_metrics(monkeypatch, samples_dir, tmp_path / "m.json")
        agg = report["aggregate_metrics"][0]
        assert "rtf_mean" not in agg
        assert agg["rtf_n"] == 0
        assert agg["rtf_missing"] == 1

    def test_no_generation_results_reports_no_rtf_fields(self, monkeypatch, tmp_path):
        samples_dir = self._make_samples(tmp_path, n=1)
        report = _run_compute_metrics(monkeypatch, samples_dir, tmp_path / "m.json")
        agg = report["aggregate_metrics"][0]
        assert not any(key.startswith("rtf") for key in agg)
        assert "rtf" not in report["per_sample_metrics"][0]

    def test_failed_utmos_is_null_and_counted(self, monkeypatch, tmp_path):
        import compute_metrics  # noqa: PLC0415

        samples_dir = self._make_samples(tmp_path, n=2)
        wavs = sorted((samples_dir / "model-a" / "ja").glob("*.wav"))
        monkeypatch.setattr(
            compute_metrics,
            "_compute_utmos_scores",
            lambda _paths: {str(wavs[0]): 3.5, str(wavs[1]): None},
        )
        report = _run_compute_metrics(
            monkeypatch, samples_dir, tmp_path / "m.json", "--utmos"
        )
        per_sample = {m["text_id"]: m for m in report["per_sample_metrics"]}
        assert per_sample["000"]["utmos"] == pytest.approx(3.5)
        assert per_sample["001"]["utmos"] is None
        agg = report["aggregate_metrics"][0]
        assert agg["utmos_mean"] == pytest.approx(3.5)
        assert agg["utmos_n"] == 1
        assert agg["utmos_missing"] == 1

    def test_utmos_failure_is_recorded_as_none(self, monkeypatch, tmp_path):
        torch = pytest.importorskip("torch", reason="UTMOS scoring requires torch")
        pytest.importorskip(
            "soundfile", reason="UTMOS audio loading requires soundfile"
        )
        import compute_metrics  # noqa: PLC0415

        class FailingPredictor:
            def to(self, _device):
                return self

            def eval(self):
                return self

            def __call__(self, waveform, *, sr):
                raise RuntimeError("boom")

        monkeypatch.setattr(torch.hub, "load", lambda *a, **k: FailingPredictor())
        wav_path = tmp_path / "x.wav"
        _create_wav(wav_path)
        assert compute_metrics._compute_utmos_scores([wav_path]) == {
            str(wav_path): None
        }

    def test_zero_length_wav_is_missing_not_a_crash(self, monkeypatch, tmp_path):
        """generate_samples can write an empty clip; its levels are unmeasured."""
        samples_dir = self._make_samples(tmp_path, n=1)
        empty = samples_dir / "model-a" / "ja" / "001.wav"
        with wave.open(str(empty), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(22050)
            wf.writeframes(b"")
        report = _run_compute_metrics(monkeypatch, samples_dir, tmp_path / "m.json")
        per_sample = {m["text_id"]: m for m in report["per_sample_metrics"]}
        assert per_sample["001"]["rms_db"] is None
        assert per_sample["001"]["peak_db"] is None
        assert per_sample["001"]["silence_ratio"] is None
        agg = report["aggregate_metrics"][0]
        assert agg["n_samples"] == 2
        assert agg["rms_db_missing"] == 1
        assert agg["peak_db_missing"] == 1
        assert agg["silence_ratio_missing"] == 1
        assert agg["rms_db_mean"] == pytest.approx(per_sample["000"]["rms_db"])


# ===========================================================================
# Fixed measurement conditions (#1441)
# ===========================================================================


class _FakeSessionOptions:
    def __init__(self, intra: int = 1, inter: int = 1):
        self.intra_op_num_threads = intra
        self.inter_op_num_threads = inter


class _FakeSession:
    """Stands in for an ORT session: 1 s of a 440 Hz tone per run."""

    def __init__(self, intra: int = 1, inter: int = 1):
        self.calls = 0
        self._options = _FakeSessionOptions(intra, inter)

    def get_inputs(self):
        return []

    def get_outputs(self):
        # The audio is read by name (ort_utils.check_audio_output_declared).
        return [SimpleNamespace(name="output")]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def get_session_options(self):
        return self._options

    def run(self, _outputs, _inputs):
        self.calls += 1
        t = np.linspace(0, 1.0, 22050, endpoint=False)
        return [np.sin(2 * np.pi * 440 * t).astype(np.float32).reshape(1, 1, -1)]


def _write_generation_inputs(root: Path, *, external: bool = False) -> dict:
    model_path = root / "model.onnx"
    model_path.write_bytes(b"\0" * 1234)
    config_path = root / "config.json"
    config_path.write_text(
        json.dumps({"phoneme_id_map": {"a": [1]}, "language_id_map": {"ja": 0}}),
        encoding="utf-8",
    )
    texts_dir = root / "texts"
    texts_dir.mkdir()
    (texts_dir / "ja.txt").write_text("こんにちは\nありがとう。\n", encoding="utf-8")
    models = [
        {
            "name": "m",
            "type": "piper-plus",
            "path": str(model_path),
            "config": str(config_path),
        }
    ]
    if external:
        models = [{"name": "ext", "type": "external", "command": "tts {output}"}]
    models_yaml = root / "models.yaml"
    models_yaml.write_text(yaml.safe_dump({"models": models}), encoding="utf-8")
    return {"models_yaml": models_yaml, "texts_dir": texts_dir, "out": root / "out"}


def _run_generate(paths: dict, *extra: str) -> dict:
    import generate_samples  # noqa: PLC0415

    generate_samples.main(
        [
            "--models-config",
            str(paths["models_yaml"]),
            "--texts-dir",
            str(paths["texts_dir"]),
            "--output-dir",
            str(paths["out"]),
            "--languages",
            "ja",
            *extra,
        ]
    )
    return json.loads(
        (paths["out"] / "generation_results.json").read_text(encoding="utf-8")
    )


class TestMeasurementConditions:
    def test_percentile_is_linear_and_missing_is_none(self):
        from generate_samples import PERCENTILE_METHOD, _percentile  # noqa: PLC0415

        assert _percentile([1.0, 2.0, 3.0, 4.0], 50) == pytest.approx(2.5)
        assert _percentile([1.0, 2.0, 3.0, 4.0], 95) == pytest.approx(3.85)
        assert _percentile([5.0], 95) == pytest.approx(5.0)
        assert _percentile([], 50) is None
        assert _percentile([4.0, 1.0, 3.0, 2.0], 50) == pytest.approx(2.5)
        assert "linear" in PERCENTILE_METHOD

    def test_measure_discards_warmup_and_keeps_repeats(self):
        from generate_samples import _measure  # noqa: PLC0415

        elapsed = iter([9.0, 8.0, 0.1, 0.2, 0.3])
        calls = []

        def run_once():
            value = next(elapsed)
            calls.append(value)
            return f"audio-{value}", value

        audio, latencies = _measure(run_once, warmup=2, repeats=3)
        assert len(calls) == 5
        assert latencies == [0.1, 0.2, 0.3]
        assert audio == "audio-0.3"

    @pytest.mark.parametrize("repeats", [0, -1])
    def test_measure_rejects_non_positive_repeats(self, repeats):
        from generate_samples import _measure  # noqa: PLC0415

        with pytest.raises(ValueError):
            _measure(lambda: (None, 0.1), warmup=0, repeats=repeats)

    def test_fallback_session_uses_requested_threads(self, monkeypatch):
        import types  # noqa: PLC0415

        import generate_samples  # noqa: PLC0415

        captured = {}

        class FakeOptions:
            intra_op_num_threads = 0
            inter_op_num_threads = 0

        def fake_session(path, sess_options=None, providers=None):
            captured["options"] = sess_options
            captured["providers"] = providers
            return "session"

        fake_ort = types.SimpleNamespace(
            SessionOptions=FakeOptions, InferenceSession=fake_session
        )
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
        monkeypatch.setitem(sys.modules, "piper_train.ort_utils", None)
        session = generate_samples._create_onnx_session(
            "m.onnx", device="cpu", intra_op_threads=3, inter_op_threads=2
        )
        assert session == "session"
        assert captured["options"].intra_op_num_threads == 3
        assert captured["options"].inter_op_num_threads == 2
        assert captured["providers"] == ["CPUExecutionProvider"]

    def test_ort_utils_session_receives_requested_threads(self, monkeypatch):
        import types  # noqa: PLC0415

        import generate_samples  # noqa: PLC0415

        captured = {}

        def fake_create(path, **kwargs):
            captured.update(kwargs)
            return "cached-session"

        fake_utils = types.SimpleNamespace(
            create_session_with_cache=fake_create,
            resolve_session_speaker_embedding_dim=lambda session, config: None,
            warmup_onnx_session=lambda session, speaker_embedding_dim=None: None,
        )
        monkeypatch.setitem(sys.modules, "piper_train.ort_utils", fake_utils)
        session = generate_samples._create_onnx_session(
            "m.onnx", device="cpu", intra_op_threads=3, inter_op_threads=2
        )
        assert session == "cached-session"
        assert captured["intra_op_threads"] == 3
        assert captured["inter_op_threads"] == 2

    def test_generation_records_fixed_conditions(self, monkeypatch, tmp_path):
        import generate_samples  # noqa: PLC0415

        session = _FakeSession()
        requested = {}

        def fake_create(
            path, device="cpu", config=None, intra_op_threads=1, inter_op_threads=1
        ):
            requested.update(intra=intra_op_threads, inter=inter_op_threads)
            return session

        monkeypatch.setattr(generate_samples, "_create_onnx_session", fake_create)
        monkeypatch.setattr(
            generate_samples,
            "_text_to_phoneme_ids",
            lambda text, *a, **k: ([1, 2, 3, 4], [None] * 4),
        )
        paths = _write_generation_inputs(tmp_path)
        data = _run_generate(paths, "--warmup", "2", "--repeats", "3")

        assert requested == {"intra": 1, "inter": 1}
        # 2 sentences x (2 warmup + 3 measured)
        assert session.calls == 10
        conditions = data["measurement_conditions"]
        assert conditions["warmup"] == 2
        assert conditions["repeats"] == 3
        assert conditions["intra_op_threads"] == 1
        assert conditions["inter_op_threads"] == 1
        for key in (
            "onnxruntime_version",
            "providers",
            "platform",
            "machine",
            "processor",
            "cpu_count",
            "python_version",
            "percentile_method",
        ):
            assert key in conditions
        model_info = data["models"]["m"]
        assert model_info["model_size_bytes"] == 1234
        assert model_info["threads_controlled"] is True
        assert model_info["intra_op_threads"] == 1
        assert model_info["providers"] == ["CPUExecutionProvider"]
        assert "peak_rss_bytes" in model_info
        if model_info["peak_rss_bytes"] is None:
            assert model_info["peak_rss_reason"]
        result = data["results"][0]
        assert len(result["latency_sec"]) == 3
        assert result["rtf_p50"] is not None
        assert result["rtf_p95"] >= result["rtf_p50"]
        assert result["rtf"] == pytest.approx(result["rtf_p50"], abs=1e-4)
        assert result["input_chars"] == len("こんにちは")
        assert result["input_phonemes"] == 4

    def test_thread_settings_that_differ_from_the_request_are_refused(
        self, monkeypatch, tmp_path
    ):
        """PIPER_PLUS_INTRA_THREADS can override the argument; never record a lie."""
        import generate_samples  # noqa: PLC0415

        monkeypatch.setattr(
            generate_samples,
            "_create_onnx_session",
            lambda *a, **k: _FakeSession(intra=4),
        )
        monkeypatch.setattr(
            generate_samples,
            "_text_to_phoneme_ids",
            lambda text, *a, **k: ([1, 2, 3, 4], [None] * 4),
        )
        paths = _write_generation_inputs(tmp_path)
        with pytest.raises(RuntimeError, match="intra_op_threads"):
            _run_generate(paths)

    def test_external_model_marks_threads_uncontrolled(self, monkeypatch, tmp_path):
        import generate_samples  # noqa: PLC0415

        calls = []

        def fake_external(command, text, lang, voice, output_path):
            calls.append(output_path)
            _create_wav(Path(output_path), duration_sec=0.5)
            return 0.1

        monkeypatch.setattr(generate_samples, "_synthesize_external", fake_external)
        paths = _write_generation_inputs(tmp_path, external=True)
        data = _run_generate(paths, "--warmup", "1", "--repeats", "2")
        assert len(calls) == 2 * 3
        model_info = data["models"]["ext"]
        assert model_info["threads_controlled"] is False
        assert model_info["model_size_bytes"] is None
        assert data["results"][0]["latency_sec"] == [0.1, 0.1]
        assert data["results"][0]["rtf"] == pytest.approx(0.2)

    @pytest.mark.parametrize(
        ("platform_name", "maxrss", "expected"),
        [("darwin", 4096, 4096), ("linux", 4096, 4096 * 1024)],
    )
    def test_peak_rss_units(self, monkeypatch, platform_name, maxrss, expected):
        import types  # noqa: PLC0415

        import generate_samples  # noqa: PLC0415

        fake_resource = types.SimpleNamespace(
            RUSAGE_SELF=0,
            getrusage=lambda _who: types.SimpleNamespace(ru_maxrss=maxrss),
        )
        monkeypatch.setitem(sys.modules, "resource", fake_resource)
        monkeypatch.setattr(generate_samples.sys, "platform", platform_name)
        assert generate_samples._peak_rss_bytes() == (expected, None)

    def test_peak_rss_without_resource_module_is_null_with_reason(self, monkeypatch):
        import generate_samples  # noqa: PLC0415

        monkeypatch.setitem(sys.modules, "resource", None)
        value, reason = generate_samples._peak_rss_bytes()
        assert value is None
        assert reason


def _write_generation_results(samples_dir: Path, results: list[dict], **extra) -> None:
    (samples_dir / "generation_results.json").write_text(
        json.dumps({"results": results, **extra}), encoding="utf-8"
    )


class TestPerformanceAggregate:
    def test_aggregate_reports_rtf_and_latency_percentiles(self, monkeypatch, tmp_path):
        samples_dir = tmp_path / "samples"
        lang_dir = samples_dir / "m" / "ja"
        lang_dir.mkdir(parents=True)
        for i in range(4):
            _create_wav(lang_dir / f"{i:03d}.wav")
        conditions = {"warmup": 2, "repeats": 2, "intra_op_threads": 1}
        models = {"m": {"model_size_bytes": 1234, "peak_rss_bytes": 99}}
        _write_generation_results(
            samples_dir,
            [
                {
                    "model": "m",
                    "language": "ja",
                    "text_id": f"{i:03d}",
                    "text": f"t{i}",
                    "rtf": 0.1 * (i + 1),
                    "latency_sec": [0.1 * (i + 1), 0.1 * (i + 1) + 0.05],
                }
                for i in range(4)
            ],
            measurement_conditions=conditions,
            models=models,
        )
        report = _run_compute_metrics(monkeypatch, samples_dir, tmp_path / "m.json")
        agg = report["aggregate_metrics"][0]
        assert agg["rtf_p50"] == pytest.approx(0.25)
        assert agg["rtf_p95"] == pytest.approx(0.385)
        assert agg["latency_sec_n"] == 8
        # Pooled runs: 0.10, 0.15, ..., 0.45
        assert agg["latency_sec_p50"] == pytest.approx(0.275)
        assert agg["latency_sec_p95"] == pytest.approx(0.4325)
        assert agg["latency_sec_missing"] == 0
        assert report["measurement_conditions"] == conditions
        assert report["models"] == models
        per_sample = {m["text_id"]: m for m in report["per_sample_metrics"]}
        assert per_sample["001"]["text"] == "t1"
        assert per_sample["001"]["latency_sec"] == [0.2, 0.25]

    def test_legacy_generation_results_have_no_latency_fields(
        self, monkeypatch, tmp_path
    ):
        samples_dir = tmp_path / "samples"
        lang_dir = samples_dir / "m" / "ja"
        lang_dir.mkdir(parents=True)
        _create_wav(lang_dir / "000.wav")
        _write_generation_results(
            samples_dir,
            [{"model": "m", "language": "ja", "text_id": "000", "rtf": 0.2}],
        )
        report = _run_compute_metrics(monkeypatch, samples_dir, tmp_path / "m.json")
        agg = report["aggregate_metrics"][0]
        assert agg["rtf_p50"] == pytest.approx(0.2)
        assert not any(key.startswith("latency_sec") for key in agg)
        assert "measurement_conditions" not in report


# ===========================================================================
# Per-language comparison (#1441)
# ===========================================================================

_LANGS = ("ja", "en", "zh", "es", "fr", "pt")
_CONDITIONS = {
    "warmup": 2,
    "repeats": 3,
    "intra_op_threads": 1,
    "inter_op_threads": 1,
    "onnxruntime_version": "1.22.0",
}


def _report(rtf=None, utmos=None, *, languages=_LANGS, conditions=_CONDITIONS):
    """A compute_metrics.py report with one sample per language."""
    rtf = rtf or {}
    utmos = utmos or {}
    aggregate, per_sample = [], []
    for lang in languages:
        r = rtf.get(lang, 0.2)
        u = utmos.get(lang, 3.5)
        aggregate.append(
            {
                "model": "m",
                "language": lang,
                "n_samples": 1,
                "rtf_p50": r,
                "rtf_p95": r,
                "utmos_mean": u,
                "silence_ratio_mean": 0.1,
                "rms_db_mean": -20.0,
            }
        )
        per_sample.append(
            {
                "model": "m",
                "language": lang,
                "text_id": "000",
                "text": f"text-{lang}",
                "rtf": r,
                "utmos": u,
                "rms_db": -20.0,
            }
        )
    report = {"aggregate_metrics": aggregate, "per_sample_metrics": per_sample}
    if conditions is not None:
        report["measurement_conditions"] = dict(conditions)
    return report


class TestLanguageComparison:
    def test_single_language_rtf_regression_hidden_by_the_overall_mean(self):
        from compute_metrics import compare_metrics  # noqa: PLC0415

        baseline = _report()
        candidate = _report(
            rtf={"ja": 0.4, "en": 0.15, "zh": 0.15, "es": 0.15, "fr": 0.15, "pt": 0.15}
        )
        base_mean = np.mean([a["rtf_p50"] for a in baseline["aggregate_metrics"]])
        cand_mean = np.mean([a["rtf_p50"] for a in candidate["aggregate_metrics"]])
        assert cand_mean <= base_mean  # the overall mean does not show it
        result = compare_metrics(baseline, candidate)
        assert result["regressed_languages"] == ["ja"]
        ja = next(g for g in result["groups"] if g["language"] == "ja")
        assert ja["status"] == "regressed"
        assert ja["metrics"]["rtf_p50"]["regressed"] is True
        assert ja["metrics"]["rtf_p50"]["delta"] == pytest.approx(0.2)
        en = next(g for g in result["groups"] if g["language"] == "en")
        assert en["status"] == "ok"
        assert result["input_mismatch"] == []

    def test_utmos_drop_regresses_and_rise_does_not(self):
        from compute_metrics import compare_metrics  # noqa: PLC0415

        result = compare_metrics(_report(), _report(utmos={"fr": 3.2, "es": 4.0}))
        assert result["regressed_languages"] == ["fr"]

    def test_thresholds_can_be_overridden(self):
        from compute_metrics import compare_metrics  # noqa: PLC0415

        candidate = _report(utmos={"fr": 3.2})
        assert compare_metrics(_report(), candidate)["regressed_languages"] == ["fr"]
        relaxed = compare_metrics(_report(), candidate, {"utmos_mean": 0.5})
        assert relaxed["regressed_languages"] == []
        assert relaxed["thresholds"]["utmos_mean"] == 0.5

    def test_missing_language_is_missing_and_regressed_not_zero(self):
        from compute_metrics import compare_metrics  # noqa: PLC0415

        candidate = _report(languages=("ja", "en", "zh", "es", "fr"))
        result = compare_metrics(_report(), candidate)
        assert result["regressed_languages"] == ["pt"]
        pt = next(g for g in result["groups"] if g["language"] == "pt")
        assert pt["status"] == "missing"
        assert pt["metrics"]["rtf_p50"]["candidate"] is None
        assert pt["metrics"]["rtf_p50"]["missing"] is True
        assert result["missing"]["languages"] == ["pt"]
        assert result["missing"]["count"] > 0

    def test_missing_sample_and_value_are_counted(self):
        from compute_metrics import compare_metrics  # noqa: PLC0415

        baseline = _report()
        extra = dict(baseline["per_sample_metrics"][0], text_id="001", text="more")
        baseline["per_sample_metrics"].append(extra)
        candidate = _report()
        zh = next(s for s in candidate["per_sample_metrics"] if s["language"] == "zh")
        zh["utmos"] = None
        result = compare_metrics(baseline, candidate)
        assert result["missing"]["samples"] == ["m/ja/001"]
        zh_group = next(g for g in result["groups"] if g["language"] == "zh")
        assert zh_group["missing_values"] == 1
        assert zh_group["status"] == "regressed"
        assert sorted(result["regressed_languages"]) == ["ja", "zh"]

    def test_new_metric_without_baseline_is_not_a_regression(self):
        from compute_metrics import compare_metrics  # noqa: PLC0415

        baseline = _report()
        for agg in baseline["aggregate_metrics"]:
            del agg["utmos_mean"]
        result = compare_metrics(baseline, _report())
        assert result["regressed_languages"] == []

    def test_input_mismatch_is_reported(self):
        from compute_metrics import compare_metrics  # noqa: PLC0415

        candidate = _report(conditions=dict(_CONDITIONS, repeats=5, intra_op_threads=4))
        candidate["per_sample_metrics"][1]["text"] = "different"
        extra = dict(candidate["per_sample_metrics"][0], text_id="009", text="new")
        candidate["per_sample_metrics"].append(extra)
        result = compare_metrics(_report(), candidate)
        fields = {item["field"] for item in result["input_mismatch"]}
        assert "measurement_conditions.repeats" in fields
        assert "measurement_conditions.intra_op_threads" in fields
        assert "text:m/en/000" in fields
        assert "sample_set:m/ja" in fields

    def test_conditions_on_one_side_only_are_a_mismatch(self):
        from compute_metrics import compare_metrics  # noqa: PLC0415

        result = compare_metrics(_report(), _report(conditions=None))
        assert {item["field"] for item in result["input_mismatch"]} == {
            "measurement_conditions"
        }

    def test_model_mapping_compares_two_models_of_one_run(self):
        from compute_metrics import compare_metrics  # noqa: PLC0415

        report = _report()
        other = _report(rtf={"ja": 0.5})
        for row in other["aggregate_metrics"] + other["per_sample_metrics"]:
            row["model"] = "n"
        report["aggregate_metrics"] += other["aggregate_metrics"]
        report["per_sample_metrics"] += other["per_sample_metrics"]
        result = compare_metrics(
            report, report, baseline_model="m", candidate_model="n"
        )
        assert result["regressed_languages"] == ["ja"]
        assert {g["model"] for g in result["groups"]} == {"n"}

    def test_markdown_table_has_one_row_per_language_and_metric(self):
        from compute_metrics import (  # noqa: PLC0415
            compare_metrics,
            render_comparison_markdown,
        )

        result = compare_metrics(_report(), _report(rtf={"ja": 0.4}))
        markdown = render_comparison_markdown(result)
        assert "| Model | Language | Metric |" in markdown
        assert "| m | ja | rtf_p50 | 0.2000 | 0.4000 |" in markdown
        assert "regressed" in markdown
        for lang in _LANGS:
            assert f"| m | {lang} | utmos_mean |" in markdown


class TestLanguageComparisonCli:
    def _write(self, path: Path, data: dict) -> Path:
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def _run(self, monkeypatch, *argv: str):
        import compute_metrics  # noqa: PLC0415

        monkeypatch.setattr(sys, "argv", ["compute_metrics.py", *argv])
        compute_metrics.main()

    def test_compare_two_files_writes_json_and_markdown(self, monkeypatch, tmp_path):
        base = self._write(tmp_path / "b.json", _report())
        cand = self._write(tmp_path / "c.json", _report(rtf={"zh": 0.5}))
        out_json = tmp_path / "cmp.json"
        out_md = tmp_path / "cmp.md"
        self._run(
            monkeypatch,
            "--compare-baseline",
            str(base),
            "--compare-candidate",
            str(cand),
            "--compare-output",
            str(out_json),
            "--compare-markdown",
            str(out_md),
        )
        result = json.loads(out_json.read_text(encoding="utf-8"))
        assert result["regressed_languages"] == ["zh"]
        assert "--compare-baseline" in result["argv"]
        assert "| m | zh | rtf_p50 |" in out_md.read_text(encoding="utf-8")

    def test_fail_on_regression_exits_1(self, monkeypatch, tmp_path):
        base = self._write(tmp_path / "b.json", _report())
        cand = self._write(tmp_path / "c.json", _report(rtf={"zh": 0.5}))
        with pytest.raises(SystemExit) as exc:
            self._run(
                monkeypatch,
                "--compare-baseline",
                str(base),
                "--compare-candidate",
                str(cand),
                "--compare-output",
                str(tmp_path / "cmp.json"),
                "--fail-on-regression",
            )
        assert exc.value.code == 1

    def test_input_mismatch_exits_nonzero_unless_allowed(self, monkeypatch, tmp_path):
        base = self._write(tmp_path / "b.json", _report())
        cand = self._write(
            tmp_path / "c.json", _report(conditions=dict(_CONDITIONS, warmup=0))
        )
        out_json = tmp_path / "cmp.json"
        argv = [
            "--compare-baseline",
            str(base),
            "--compare-candidate",
            str(cand),
            "--compare-output",
            str(out_json),
        ]
        with pytest.raises(SystemExit) as exc:
            self._run(monkeypatch, *argv)
        assert exc.value.code == 2
        # The report is still written so the mismatch can be inspected.
        result = json.loads(out_json.read_text(encoding="utf-8"))
        assert result["input_mismatch"][0]["field"] == "measurement_conditions.warmup"
        self._run(monkeypatch, *argv, "--allow-input-mismatch")

    def test_compare_against_freshly_computed_metrics(self, monkeypatch, tmp_path):
        samples_dir = tmp_path / "samples"
        for lang in ("ja", "en"):
            (samples_dir / "m" / lang).mkdir(parents=True)
            _create_wav(samples_dir / "m" / lang / "000.wav")
        _write_generation_results(
            samples_dir,
            [
                {"model": "m", "language": lang, "text_id": "000", "rtf": 0.2}
                for lang in ("ja", "en")
            ],
        )
        baseline = tmp_path / "base.json"
        self._run(
            monkeypatch, "--samples-dir", str(samples_dir), "--output", str(baseline)
        )
        # Candidate run lost the English clip.
        (samples_dir / "m" / "en" / "000.wav").unlink()
        (samples_dir / "m" / "en").rmdir()
        out_json = tmp_path / "cmp.json"
        self._run(
            monkeypatch,
            "--samples-dir",
            str(samples_dir),
            "--output",
            str(tmp_path / "cand.json"),
            "--compare-baseline",
            str(baseline),
            "--compare-output",
            str(out_json),
        )
        result = json.loads(out_json.read_text(encoding="utf-8"))
        assert result["regressed_languages"] == ["en"]
        assert result["missing"]["languages"] == ["en"]
