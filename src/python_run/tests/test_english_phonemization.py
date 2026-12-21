#!/usr/bin/env python3
"""Test English phonemization functionality.

Note: piper-plus does NOT depend on espeak-ng at runtime.  English G2P uses
``g2p-en`` (Apache-2.0); see ``piper_plus/phonemize/english.py``.  The legacy
``espeak_phonemizer.py`` module was removed as dead code.
"""

import importlib
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest


# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from piper_plus.config import PhonemeType, PiperConfig


# Import PiperVoice separately to avoid import issues during testing
try:
    from piper_plus.voice import PiperVoice
except ImportError:
    PiperVoice = None


class TestVoicePhonemizerIntegration:
    """Test voice.py phonemizer integration"""

    @pytest.fixture
    def mock_config(self):
        """Create a mock PiperConfig for testing"""
        config = MagicMock(spec=PiperConfig)
        config.phoneme_type = PhonemeType.MULTILINGUAL
        config.sample_rate = 16000
        config.phoneme_id_map = {
            "^": [1],
            "$": [2],
            "_": [0],
            " ": [3],
            "h": [20],
            "ə": [59],
            "l": [24],
            "ˈ": [120],
            "o": [27],
            "ʊ": [100],
            "w": [35],
            "ɜ": [62],
            "ː": [122],
            "d": [17],
            "ɹ": [88],
        }
        return config

    def test_phonemes_to_ids_with_ipa(self, mock_config):
        """Test conversion of IPA phonemes to IDs"""
        if PiperVoice is None:
            pytest.skip("PiperVoice not available")

        voice = MagicMock()
        voice.config = mock_config

        # Test with IPA phonemes
        test_phonemes = ["h", "ə", "l", "ˈ", "o", "ʊ"]

        import piper_plus.voice

        ids = piper_plus.voice.PiperVoice.phonemes_to_ids(voice, test_phonemes)

        # Should start with BOS
        assert ids[0] == 1  # BOS = ^

        # Should contain mapped phoneme IDs
        assert 20 in ids  # h
        assert 59 in ids  # ə
        assert 24 in ids  # l
        assert 120 in ids  # ˈ

        # Should end with EOS
        assert ids[-1] == 2  # EOS = $


class TestCLIIntegration:
    """Test CLI integration with English models"""

    @pytest.mark.skipif(
        not (
            Path(__file__).parent.parent.parent.parent
            / "test"
            / "models"
            / "multilingual-test-medium.onnx"
        ).exists(),
        reason="Test model not available",
    )
    def test_cli_english_synthesis(self, tmp_path):
        """Test English synthesis via CLI"""
        output_file = tmp_path / "test_output.wav"

        # Construct the model path dynamically
        model_path = (
            Path(__file__).parent.parent.parent.parent
            / "test"
            / "models"
            / "multilingual-test-medium.onnx"
        )

        # Run piper-plus CLI
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "piper_plus",
                "--model",
                str(model_path),
                "--output_file",
                str(output_file),
            ],
            check=False,
            input="Hello world",
            text=True,
            capture_output=True,
            cwd=Path(__file__).parent.parent,
        )

        # Should succeed
        assert result.returncode == 0, f"CLI failed with: {result.stderr}"

        # Should create output file
        assert output_file.exists()
        assert output_file.stat().st_size > 0

        # Verify it's a valid WAV file
        import wave

        with wave.open(str(output_file), "rb") as wav:
            assert wav.getnchannels() == 1  # Mono
            assert wav.getsampwidth() == 2  # 16-bit
            assert wav.getframerate() in [16000, 22050]  # Common TTS sample rates



# ---------------------------------------------------------------------------
# nltk >= 3.9 reads ``averaged_perceptron_tagger_eng`` in ``pos_tag``, but the
# bundled g2p_en only fetches the old ``averaged_perceptron_tagger`` name.
# The English phonemizer fetches the ``_eng`` tagger itself before the first
# G2p() so that a fresh environment does not fail with LookupError.
# These tests mock nltk.data.find / nltk.download and never use the network.
# ---------------------------------------------------------------------------
ENGLISH_MODULE = "piper_plus.phonemize.english"
_ENG_TAGGER = "averaged_perceptron_tagger_eng"


def _fake_find(missing):
    """Return an nltk.data.find replacement that misses names containing *missing*."""

    def find(resource_name, *args, **kwargs):
        if missing is not None and missing in resource_name:
            raise LookupError(f"Resource {resource_name} not found.")
        return f"/fake/nltk_data/{resource_name}"

    return find


class TestNltkEngTagger:
    @pytest.fixture
    def nltk_mod(self, monkeypatch):
        nltk = pytest.importorskip("nltk")
        monkeypatch.setattr(nltk, "__version__", "3.10.4")
        download = MagicMock(return_value=True)
        monkeypatch.setattr(nltk, "download", download)
        return nltk

    def test_downloads_eng_tagger_when_missing(self, nltk_mod, monkeypatch):
        english = importlib.import_module(ENGLISH_MODULE)
        monkeypatch.setattr(nltk_mod.data, "find", _fake_find(_ENG_TAGGER))

        english._ensure_nltk_eng_tagger()

        nltk_mod.download.assert_called_once_with(_ENG_TAGGER)

    def test_no_download_when_present(self, nltk_mod, monkeypatch):
        english = importlib.import_module(ENGLISH_MODULE)
        find = MagicMock(side_effect=_fake_find(None))
        monkeypatch.setattr(nltk_mod.data, "find", find)

        english._ensure_nltk_eng_tagger()

        find.assert_called_once()
        assert _ENG_TAGGER in find.call_args.args[0]
        nltk_mod.download.assert_not_called()

    def test_noop_before_nltk_3_9(self, nltk_mod, monkeypatch):
        english = importlib.import_module(ENGLISH_MODULE)
        monkeypatch.setattr(nltk_mod, "__version__", "3.8.1")
        find = MagicMock(side_effect=_fake_find(_ENG_TAGGER))
        monkeypatch.setattr(nltk_mod.data, "find", find)

        english._ensure_nltk_eng_tagger()

        find.assert_not_called()
        nltk_mod.download.assert_not_called()

    def test_does_not_touch_nltk_data_path(self, nltk_mod, monkeypatch):
        english = importlib.import_module(ENGLISH_MODULE)
        monkeypatch.setattr(nltk_mod.data, "find", _fake_find(_ENG_TAGGER))
        before = list(nltk_mod.data.path)

        english._ensure_nltk_eng_tagger()

        assert nltk_mod.data.path == before

    def test_get_g2p_ensures_tagger_before_first_instance(self, monkeypatch):
        english = importlib.import_module(ENGLISH_MODULE)
        calls = []
        monkeypatch.setattr(english, "_ensure_nltk_eng_tagger", lambda: calls.append(1))
        monkeypatch.setattr(english, "_g2p_instance", None)
        monkeypatch.setattr(english, "_g2p_unavailable", False)

        english._get_g2p()
        english._get_g2p()

        assert calls == [1]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
