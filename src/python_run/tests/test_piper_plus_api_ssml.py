"""SSML through the public PiperPlus API (#1080).

``PiperPlus.synthesize`` / ``synthesize_stream`` / ``tts_to_file`` (and
Wyoming, which sits on ``synthesize``) render SSML input with the same rules as
``PiperVoice._synthesize_ssml_segments`` instead of reading the tags as text.
The rules are the ``[synthesis]`` section of ``docs/spec/ssml-contract.toml``;
the cases are ``synthesis_cases`` in ``tests/fixtures/ssml/contract.json``,
run here through PiperPlus with a fake model: the phonemizer passes the
segment text through as the "IDs", and ``engine.synthesize`` records the text
and length_scale and returns a one-sample marker. The output must be the
fixture's steps laid out in order (a marker per speech step, zero samples per
silence step).
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from piper_plus.api.api import PiperPlus
from piper_plus.phonemize.ssml import SSMLInputError


REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "ssml" / "contract.json"
MARKER = 1  # one int16 sample of value 1 per speech step
RATE_TOLERANCE = 1e-9


def _fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


SYNTHESIS_CASES = _fixture()["synthesis_cases"]
CASE_IDS = [case["id"] for case in SYNTHESIS_CASES]
SIZE_ERROR_CASES = [case for case in _fixture()["size_cases"] if case["error"]]


class _FakeModel:
    """Records what PiperPlus feeds ``engine.synthesize``."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, float]] = []

    def __call__(self, _session, phoneme_ids, **kwargs):
        self.calls.append((phoneme_ids[0], kwargs["length_scale"]))
        return np.array([MARKER], dtype=np.int16)


def _build_tts(tmp_path: Path, sample_rate: int = 22050) -> PiperPlus:
    config = {"audio": {"sample_rate": sample_rate}, "phoneme_id_map": {"_": [0]}}
    onnx = tmp_path / "model.onnx"
    cfg = tmp_path / "config.json"
    onnx.write_bytes(b"fake-onnx-model")
    cfg.write_text(json.dumps(config), encoding="utf-8")
    with (
        patch("piper_plus.api.api.resolve_model", return_value=(onnx, cfg)),
        patch("piper_plus.api.api.load_config", return_value=config),
        patch("piper_plus.api.api.create_ort_session"),
        patch("piper_plus.api.api.warmup_session"),
    ):
        tts = PiperPlus(str(onnx), device="cpu")
    # The phonemizer passes the text through, so the fake model sees it.
    tts._voice._phonemize_one_factory = lambda _language_id: (
        lambda text, **_kwargs: [text]
    )
    tts._voice._phonemes_to_ids_and_prosody = lambda phonemes: (phonemes, None)
    return tts


@pytest.fixture()
def fake_model(monkeypatch) -> _FakeModel:
    model = _FakeModel()
    monkeypatch.setattr("piper_plus.api.api.engine_synthesize", model)
    return model


def _expected_audio(expected: list[dict]) -> np.ndarray:
    parts = [
        np.array([MARKER], dtype=np.int16)
        if "speech" in step
        else np.zeros(step["silence"], dtype=np.int16)
        for step in expected
    ]
    return np.concatenate(parts) if parts else np.array([], dtype=np.int16)


def _assert_steps(case: dict, calls, audio: np.ndarray, length_scale: float) -> None:
    want = [
        (step["speech"], step["rate"] * length_scale)
        for step in case["expected"]
        if "speech" in step
    ]
    assert [text for text, _ in calls] == [text for text, _ in want], case["id"]
    for (_, got), (_, wanted) in zip(calls, want, strict=True):
        assert abs(got - wanted) <= RATE_TOLERANCE, (case["id"], calls)
    np.testing.assert_array_equal(audio, _expected_audio(case["expected"]))


def test_fixture_has_synthesis_cases():
    assert len(SYNTHESIS_CASES) >= 10
    assert SIZE_ERROR_CASES


@pytest.mark.parametrize("case", SYNTHESIS_CASES, ids=CASE_IDS)
def test_synthesize_renders_synthesis_case(case, tmp_path, fake_model):
    tts = _build_tts(tmp_path, case["sample_rate"])
    tts._ssml_sentence_silence = case["sentence_silence"]
    tts.length_scale = 1.5

    result = tts.synthesize(case["ssml"])

    assert result.sample_rate == case["sample_rate"]
    _assert_steps(case, fake_model.calls, result.audio, 1.5)


@pytest.mark.parametrize("case", SYNTHESIS_CASES, ids=CASE_IDS)
def test_synthesize_stream_renders_synthesis_case(case, tmp_path, fake_model):
    tts = _build_tts(tmp_path, case["sample_rate"])
    tts._ssml_sentence_silence = case["sentence_silence"]

    results = list(tts.synthesize_stream(case["ssml"]))

    # The SSML document is one unit: one chunk.
    assert len(results) == 1, case["id"]
    _assert_steps(case, fake_model.calls, results[0].audio, 1.0)


def test_tts_to_file_renders_ssml(tmp_path, fake_model):
    case = SYNTHESIS_CASES[0]
    tts = _build_tts(tmp_path, case["sample_rate"])
    tts._ssml_sentence_silence = case["sentence_silence"]

    result = tts.tts_to_file(case["ssml"], tmp_path / "out.wav")

    assert (tmp_path / "out.wav").exists()
    _assert_steps(case, fake_model.calls, result.audio, 1.0)


def test_tags_are_not_read_as_text(tmp_path, fake_model):
    tts = _build_tts(tmp_path)

    tts.synthesize(
        '<speak>Hello<break time="10ms"/><prosody rate="slow">world</prosody></speak>'
    )
    list(tts.synthesize_stream('<speak version="1.0">One. Two.</speak>'))

    spoken = [text for text, _ in fake_model.calls]
    assert spoken == ["Hello", "world", "One. Two."]
    assert not any("<" in text or ">" in text for text in spoken)


def test_control_chars_are_stripped_before_ssml_detection(tmp_path, fake_model):
    tts = _build_tts(tmp_path)

    tts.synthesize("\x1c<speak>Hi</speak>")

    assert [text for text, _ in fake_model.calls] == ["Hi"]


@pytest.mark.parametrize(
    "case", SIZE_ERROR_CASES, ids=[c["id"] for c in SIZE_ERROR_CASES]
)
def test_ssml_over_the_size_limit_is_an_error(case, tmp_path, fake_model):
    parts = case["ssml_parts"]
    text = parts["prefix"] + parts["repeat"] * parts["count"] + parts["suffix"]
    tts = _build_tts(tmp_path)

    # The same exception as PiperVoice's SSML entry point (process_ssml).
    with pytest.raises(SSMLInputError):
        tts.synthesize(text)
    with pytest.raises(SSMLInputError):
        list(tts.synthesize_stream(text))
    assert fake_model.calls == []


def test_plain_text_is_unchanged(tmp_path, fake_model):
    tts = _build_tts(tmp_path)

    results = list(tts.synthesize_stream("This is one. This is two."))

    assert [text for text, _ in fake_model.calls] == ["This is one.", "This is two."]
    assert [r.audio.tolist() for r in results] == [[MARKER], [MARKER]]
