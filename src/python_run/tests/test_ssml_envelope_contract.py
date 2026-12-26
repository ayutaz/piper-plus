"""SSML envelope contract: SSML input stays one unit in the runtime (#1080).

Reads ``envelope_cases`` from ``tests/fixtures/ssml/contract.json`` (the
``[ssml_envelope]`` section of ``docs/spec/ssml-contract.toml``). Every text
is a complete ``<speak>`` envelope with two sentences ("A. B."). When
``whole_unit`` is true the sentence splitter returns one element equal to the
text (both trimmed of Unicode White_Space); when false the text is split into
two or more sentences.

The cases go through the production entry points: ``PiperVoice._split_sentences``,
``PiperVoice.phonemize`` and ``PiperPlus.synthesize_stream``. The short-text
strategy does not use the envelope rule: it skips what ``SSMLParser.is_ssml``
detects (#1092; tests/fixtures/short_text/contract.json).
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from piper_plus.api.api import PiperPlus
from piper_plus.config import PhonemeType, PiperConfig
from piper_plus.phonemize.ssml import is_ssml_envelope
from piper_plus.text_sanitize import strip_control_chars
from piper_plus.voice import PiperVoice


FIXTURE_PATH = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "ssml"
    / "contract.json"
)


def _fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


ENVELOPE_CASES = _fixture()["envelope_cases"]
WHITE_SPACE = "".join(chr(cp) for cp in _fixture()["whitespace"]["code_points"])
CASE_IDS = [case["id"] for case in ENVELOPE_CASES]


def _make_voice() -> PiperVoice:
    config = PiperConfig(
        num_symbols=100,
        num_speakers=1,
        sample_rate=22050,
        length_scale=1.0,
        noise_scale=0.4,
        noise_w=0.5,
        phoneme_id_map={"_": [0], "^": [1], "$": [2], "a": [10]},
        phoneme_type=PhonemeType.MULTILINGUAL,
    )
    return PiperVoice(session=MagicMock(), config=config)


def _build_tts(tmp_path: Path) -> PiperPlus:
    config = {"audio": {"sample_rate": 22050}, "phoneme_id_map": {"_": [0]}}
    onnx = tmp_path / "model.onnx"
    cfg = tmp_path / "config.json"
    onnx.write_bytes(b"fake-onnx-model")
    cfg.write_text(json.dumps(config), encoding="utf-8")
    session = MagicMock()
    with (
        patch("piper_plus.api.api.resolve_model", return_value=(onnx, cfg)),
        patch("piper_plus.api.api.load_config", return_value=config),
        patch("piper_plus.api.api.create_ort_session", return_value=session),
        patch("piper_plus.api.api.warmup_session"),
    ):
        return PiperPlus(str(onnx), device="cpu")


def _assert_split(case: dict, units: list[str]) -> None:
    if case["whole_unit"]:
        assert len(units) == 1, (case["id"], units)
        assert units[0].strip(WHITE_SPACE) == case["text"].strip(WHITE_SPACE), (
            case["id"],
            units,
        )
    else:
        assert len(units) >= 2, (case["id"], units)


def _case_after_sanitize(case: dict) -> dict:
    """The envelope case a public entry point actually sees.

    ``PiperVoice.phonemize`` / ``synthesize_stream_raw`` and
    ``PiperPlus.synthesize_stream`` strip Unicode Cc characters first
    (``docs/spec/input-sanitize-contract.toml``) before the envelope check:
    the U+001C of ``leading_info_separator`` is removed and the U+0085 of
    ``leading_next_line`` becomes a space. Apart from leading White_Space
    (which the envelope rule skips), the sanitized text is another case of
    the fixture ("plain"), whose ``whole_unit`` then applies.
    """
    sanitized = strip_control_chars(case["text"])
    if sanitized == case["text"]:
        return case
    key = sanitized.lstrip(WHITE_SPACE)
    matches = [
        other
        for other in ENVELOPE_CASES
        if other["text"] == other["text"].lstrip(WHITE_SPACE) == key
    ]
    assert matches, f"{case['id']}: sanitized text {sanitized!r} is not a fixture case"
    return matches[0]


def test_fixture_has_envelope_cases():
    assert len(ENVELOPE_CASES) >= 10
    assert any(case["whole_unit"] for case in ENVELOPE_CASES)
    assert any(not case["whole_unit"] for case in ENVELOPE_CASES)
    envelope = _fixture()["ssml_envelope"]
    assert envelope["prefix"] == "<speak"
    assert envelope["case_sensitive"] is True


@pytest.mark.parametrize("case", ENVELOPE_CASES, ids=CASE_IDS)
def test_is_ssml_envelope_matches_fixture(case):
    assert is_ssml_envelope(case["text"]) is case["whole_unit"]


@pytest.mark.parametrize("case", ENVELOPE_CASES, ids=CASE_IDS)
def test_voice_split_sentences_keeps_envelope_whole(case):
    _assert_split(case, _make_voice()._split_sentences(case["text"]))


@pytest.mark.parametrize("case", ENVELOPE_CASES, ids=CASE_IDS)
def test_piper_plus_synthesize_stream_keeps_envelope_whole(case, tmp_path):
    tts = _build_tts(tmp_path)
    units: list[str] = []

    def record(text, **_kwargs):
        units.append(text)
        return np.array([0], dtype=np.int16)

    # A unit goes to the plain path or, when it is SSML, to the SSML path
    # (#1080); both are recorded in order.
    tts._synthesize_raw = record
    tts._synthesize_ssml = record

    list(tts.synthesize_stream(case["text"]))

    _assert_split(_case_after_sanitize(case), units)


@pytest.mark.parametrize("case", ENVELOPE_CASES, ids=CASE_IDS)
def test_voice_phonemize_keeps_envelope_whole(case):
    voice = _make_voice()
    seen: list[str] = []
    voice._phonemize_one_factory = MagicMock(
        return_value=lambda sentence: seen.append(sentence) or ["a"]
    )

    voice.phonemize(case["text"])

    _assert_split(_case_after_sanitize(case), seen)
