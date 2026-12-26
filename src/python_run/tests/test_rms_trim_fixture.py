"""RMS silence trim against the shared fixture (#1084).

``tests/fixtures/short_text/rms_trim_cases.json`` is generated from
``voice._trim_silence`` by ``scripts/regenerate_rms_trim_fixture.py``; every
runtime trims the same cases. This file checks that the fixture is current,
the canonical helpers, and the two Python synthesis entries that fall back to
the RMS trim when the model has no ``durations`` output: ``PiperVoice`` and
the PiperPlus API engine (int16 and float32 output).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from piper_plus.api import engine
from piper_plus.config import PiperConfig
from piper_plus.util import audio_float_to_int16
from piper_plus.voice import PiperVoice, _rms_trim_range, _trim_silence


REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "short_text" / "rms_trim_cases.json"
GENERATOR_PATH = REPO_ROOT / "scripts" / "regenerate_rms_trim_fixture.py"

FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
CASES = FIXTURE["cases"]
CASE_IDS = [case["name"] for case in CASES]

# BOS + 3 phonemes + EOS: body 3 >= MIN_BODY_FOR_STRATEGY_A and shorter than
# MIN_PHONEME_IDS, so Strategy A pads it and the trim runs.
SHORT_IDS = [1, 10, 10, 10, 2]
ID_MAP = {"_": [0], "^": [1], "$": [2], "a": [10]}


def _expand(runs: list[list[int]]) -> np.ndarray:
    return np.concatenate(
        [np.full(count, value, dtype=np.int16) for count, value in runs]
    )


def _model_float(runs: list[list[int]]) -> np.ndarray:
    """Model output whose peak-normalised int16 is about the case's values.

    The peak stays <= 0.01, so the conversion scales by 32767 / 0.01 and
    maps ``value * 0.01 / 32767`` back to ``value`` (+/- one step).
    """
    return (_expand(runs).astype(np.float64) * (0.01 / 32767.0)).astype(np.float32)


def _session_without_durations(audio: np.ndarray) -> MagicMock:
    session = MagicMock()
    session.get_inputs.return_value = []
    out = MagicMock()
    out.name = "output"
    session.get_outputs.return_value = [out]
    session.run.return_value = [audio.reshape(1, 1, -1)]
    return session


@pytest.mark.unit
def test_fixture_matches_voice_trim_silence():
    spec = importlib.util.spec_from_file_location(
        "regenerate_rms_trim_fixture", GENERATOR_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.build_fixture() == FIXTURE, (
        "tests/fixtures/short_text/rms_trim_cases.json is stale; run "
        "`python scripts/regenerate_rms_trim_fixture.py`"
    )


@pytest.mark.unit
def test_fixture_constants_match_the_contract():
    import tomllib

    trim = tomllib.loads(
        (REPO_ROOT / "docs/spec/short-text-contract.toml").read_text(encoding="utf-8")
    )["trim"]
    for key in (
        "threshold_rms",
        "window_size",
        "min_samples",
        "int16_divisor",
        "rms_window",
    ):
        assert FIXTURE[key] == trim[key], key


@pytest.mark.unit
@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_trim_silence_keeps_the_expected_slice(case):
    audio = _expand(case["runs"])
    assert len(audio) == case["length"]
    expected = (case["expected_start"], case["expected_end"])
    assert _rms_trim_range(audio) == expected
    np.testing.assert_array_equal(_trim_silence(audio), audio[slice(*expected)])


@pytest.mark.unit
@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_piper_voice_falls_back_to_the_rms_trim(case):
    config = PiperConfig(
        num_symbols=100,
        num_speakers=1,
        sample_rate=22050,
        noise_scale=0.667,
        length_scale=1.0,
        noise_w=0.8,
        phoneme_id_map=ID_MAP,
        phoneme_type="multilingual",
    )
    model_audio = _model_float(case["runs"])
    voice = MagicMock()
    voice.config = config
    voice.session = _session_without_durations(model_audio)

    audio_bytes, durations, _ = PiperVoice._synthesize_ids_core(voice, SHORT_IDS)

    assert durations is None
    pcm = audio_float_to_int16(model_audio)
    expected = pcm[case["expected_start"] : case["expected_end"]]
    np.testing.assert_array_equal(np.frombuffer(audio_bytes, dtype=np.int16), expected)


@pytest.mark.unit
@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
@pytest.mark.parametrize("entry", ["synthesize", "synthesize_float"])
def test_api_engine_falls_back_to_the_rms_trim(case, entry):
    model_audio = _model_float(case["runs"])
    session = _session_without_durations(model_audio)
    config = {"phoneme_id_map": ID_MAP, "audio": {"sample_rate": 22050}}

    out = getattr(engine, entry)(session, SHORT_IDS, config=config)

    whole = (
        engine.audio_float_to_int16(model_audio)
        if entry == "synthesize"
        else np.clip(model_audio, -1.0, 1.0).astype(np.float32)
    )
    np.testing.assert_array_equal(
        out, whole[case["expected_start"] : case["expected_end"]]
    )
