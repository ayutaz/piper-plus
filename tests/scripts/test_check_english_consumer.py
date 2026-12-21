"""Tests for the fixture check of scripts/check_english_consumer.py (#1060).

The consumer check looped over ``fixture["cases"]`` and
``fixture["mixed_cases"]``; with both lists empty it compared nothing and
reported success.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_english_consumer.py"
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "english_g2p_compat.json"


@pytest.fixture
def consumer(monkeypatch):
    spec = importlib.util.spec_from_file_location("check_english_consumer", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "check_english_consumer", module)
    spec.loader.exec_module(module)
    return module


def _write(tmp_path, data) -> Path:
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_the_committed_fixture_loads(consumer):
    fixture = consumer.load_fixture(FIXTURE)
    assert fixture["cases"]
    assert fixture["mixed_cases"]


@pytest.mark.parametrize(
    "data",
    [
        {"cases": [], "mixed_cases": []},
        {"cases": [{"text": "a"}], "mixed_cases": []},
        {"cases": [], "mixed_cases": [{"text": "a"}]},
        {"mixed_cases": [{"text": "a"}]},
        {"cases": {"text": "a"}, "mixed_cases": [{"text": "a"}]},
        [],
    ],
)
def test_a_fixture_without_cases_fails(consumer, tmp_path, data):
    with pytest.raises(ValueError):
        consumer.load_fixture(_write(tmp_path, data))


def test_an_unreadable_fixture_fails(consumer, tmp_path):
    path = tmp_path / "fixture.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        consumer.load_fixture(path)


def _write_wav(path: Path, samples: list[int]) -> Path:
    import array
    import wave

    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(22050)
        stream.writeframes(array.array("h", samples).tobytes())
    return path


@pytest.mark.parametrize(
    "samples",
    [
        [0] * 4000,
        # One loud sample in silence is not speech (#1060).
        [32767] + [0] * 3999,
        # Neither is 1-LSB noise, nonzero in every sample.
        [1, -1] * 2000,
    ],
    ids=["silent", "one-sample", "lsb-noise"],
)
def test_silent_or_near_silent_wav_fails(consumer, tmp_path, samples):
    wav = _write_wav(tmp_path / "en.wav", samples)
    with pytest.raises(ValueError, match="Silent"):
        consumer.check_wav(wav)


def test_audible_wav_passes(consumer, tmp_path):
    wav = _write_wav(tmp_path / "en.wav", [0, 1200, -1200, 300] * 1000)
    result = consumer.check_wav(wav)
    assert result["frames"] == 4000
    assert result["sample_rate"] == 22050


def test_check_wav_runs_under_isolated_mode(tmp_path):
    """The consumer runs with ``python -I``, which leaves scripts/ off sys.path."""
    import subprocess

    wav = _write_wav(tmp_path / "en.wav", [32767] + [0] * 3999)
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('c', {str(SCRIPT)!r})\n"
        "m = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(m)\n"
        f"m.check_wav(__import__('pathlib').Path({str(wav)!r}))\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert result.returncode == 1
    assert "Silent waveform" in result.stderr
