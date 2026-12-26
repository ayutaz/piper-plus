"""SSML synthesis of the HF Space tabs (#1080).

Both tabs render SSML by the rules of the Python runtime
(PiperVoice._render_ssml, docs/spec/ssml-contract.toml [synthesis]):
control characters are removed first, SSML is detected and parsed by
piper_plus_g2p.ssml, each segment's text is synthesized at length_scale x
rate, a <break> adds round(sample_rate * break_ms / 1000) zero samples, and
when anything was output round(sentence_silence * sample_rate) zero samples
end the document. The expected steps come from the shared fixture
tests/fixtures/ssml/contract.json ``synthesis_cases``; the model is a fake
that returns a marker of non-zero samples and records what it was given.
"""

import json
from pathlib import Path

import app
import gradio as gr
import numpy as np
import pytest
import zero_shot


def _find_fixture(relative: str) -> Path:
    """``relative`` is the path from the repository root, written in full so
    scripts/check_helper_fixture_triggers.py sees which fixture is opened."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / relative
        if candidate.exists():
            return candidate
    raise FileNotFoundError(relative)


_SSML_FIXTURE = json.loads(
    _find_fixture("tests/fixtures/ssml/contract.json").read_text(encoding="utf-8")
)
SYNTHESIS_CASES = _SSML_FIXTURE["synthesis_cases"]
MAX_CODE_POINTS = _SSML_FIXTURE["size_limit"]["max_code_points"]

MARK_SAMPLES = 40
MODEL_NAME = "Multilingual (English)"
BASE_LENGTH_SCALE = 1.1
REFERENCE = (16000, np.ones(16000, dtype=np.int16))


class _Input:
    def __init__(self, name):
        self.name = name


class FakeSession:
    """The main tab's ONNX session: a constant marker per run.

    ``samples_per_length_scale`` makes the marker length follow the
    length_scale fed to the model (for the prosody-rate tests).
    """

    def __init__(self, samples_per_length_scale=None):
        self.samples_per_length_scale = samples_per_length_scale
        self.length_scales = []

    def get_inputs(self):
        return [_Input("input"), _Input("input_lengths"), _Input("scales")]

    def get_outputs(self):
        # The audio is read by name (docs/spec/onnx-io-signature.toml
        # [runtime_feed]).
        return [_Input("output")]

    def run(self, _output_names, feed):
        length_scale = float(feed["scales"][1])
        self.length_scales.append(length_scale)
        if self.samples_per_length_scale is None:
            n = MARK_SAMPLES
        else:
            n = round(self.samples_per_length_scale * length_scale)
        return [np.full((1, 1, n), 0.5, dtype=np.float32)]


MAIN_MARK = int(np.clip(0.5 * 32767, -32768, 32767))


@pytest.fixture
def main_tab(monkeypatch):
    """synthesize_speech() with the model, config and phonemizer replaced."""

    def setup(sample_rate, sentence_silence=None, samples_per_length_scale=None):
        texts = []
        session = FakeSession(samples_per_length_scale)
        config = {
            "audio": {"sample_rate": sample_rate},
            "num_speakers": 1,
            "phoneme_id_map": {"^": [1], "$": [2], "a": [3]},
            "language_id_map": {},
        }

        def text_to_phoneme_ids_and_prosody(text, _id_map, **_kwargs):
            texts.append(text)
            return [1, 3, 2], [None, None, None]

        monkeypatch.setattr(app, "load_model_config", lambda _path: config)
        monkeypatch.setattr(app, "_get_session", lambda _path: session)
        monkeypatch.setattr(
            app, "text_to_phoneme_ids_and_prosody", text_to_phoneme_ids_and_prosody
        )
        if sentence_silence is not None:
            monkeypatch.setattr(
                zero_shot, "SSML_SENTENCE_SILENCE", sentence_silence, raising=False
            )
        return texts, session

    return setup


class FakeVoice:
    """The zero-shot tab's PiperVoice: a constant marker per segment."""

    MARK = 1000

    def __init__(self, sample_rate, samples_per_length_scale=None):
        self.samples_per_length_scale = samples_per_length_scale
        self.length_scales = []

        class _Config:
            pass

        self.config = _Config()
        self.config.sample_rate = sample_rate
        self.config.language_id_map = dict(
            zip(zero_shot.LANGUAGES, range(6), strict=True)
        )

    def synthesize_ids_to_raw(self, _ids, *, length_scale, **_kwargs):
        self.length_scales.append(length_scale)
        if self.samples_per_length_scale is None:
            n = MARK_SAMPLES
        else:
            n = round(self.samples_per_length_scale * length_scale)
        return np.full(n, self.MARK, dtype=np.int16).tobytes()


@pytest.fixture
def zero_shot_tab(monkeypatch):
    """A ZeroShotEngine with the model, encoder and phonemizer replaced."""

    def setup(sample_rate, sentence_silence=None, samples_per_length_scale=None):
        texts = []
        engine = zero_shot.ZeroShotEngine(downloader=lambda _name: None)
        voice = FakeVoice(sample_rate, samples_per_length_scale)
        monkeypatch.setattr(engine, "load", lambda: None)
        engine.voice = voice
        engine.encoder = object()
        monkeypatch.setattr(
            zero_shot,
            "extract_speaker_embedding",
            lambda *_a, **_kw: np.zeros(192, dtype=np.float32),
        )

        def phoneme_ids_for_base(text, _language, _voice, **_kwargs):
            texts.append(text)
            return [1, 3, 2]

        monkeypatch.setattr(zero_shot, "phoneme_ids_for_base", phoneme_ids_for_base)
        monkeypatch.setattr(zero_shot, "get_engine", lambda: engine)
        if sentence_silence is not None:
            monkeypatch.setattr(
                zero_shot, "SSML_SENTENCE_SILENCE", sentence_silence, raising=False
            )
        return texts, voice

    return setup


def _expected_audio(case, mark):
    layout = [
        np.full(MARK_SAMPLES, mark, dtype=np.int16)
        if "speech" in step
        else np.zeros(step["silence"], dtype=np.int16)
        for step in case["expected"]
    ]
    return np.concatenate(layout) if layout else np.zeros(0, dtype=np.int16)


def _expected_speech(case):
    steps = [s for s in case["expected"] if "speech" in s]
    return (
        [s["speech"] for s in steps],
        [BASE_LENGTH_SCALE * s["rate"] for s in steps],
    )


@pytest.mark.parametrize(
    "case", SYNTHESIS_CASES, ids=[c["id"] for c in SYNTHESIS_CASES]
)
def test_main_tab_synthesis_case(main_tab, case):
    texts, session = main_tab(case["sample_rate"], case["sentence_silence"])
    sample_rate, audio = app.synthesize_speech(
        case["ssml"], MODEL_NAME, 0, BASE_LENGTH_SCALE, 0.4, 0.5
    )
    expected_texts, expected_scales = _expected_speech(case)
    assert texts == expected_texts
    assert session.length_scales == pytest.approx(expected_scales, rel=1e-6)
    assert sample_rate == case["sample_rate"]
    assert np.asarray(audio).tolist() == _expected_audio(case, MAIN_MARK).tolist()


@pytest.mark.parametrize(
    "case", SYNTHESIS_CASES, ids=[c["id"] for c in SYNTHESIS_CASES]
)
def test_zero_shot_tab_synthesis_case(zero_shot_tab, case):
    texts, voice = zero_shot_tab(case["sample_rate"], case["sentence_silence"])
    sample_rate, audio = app.synthesize_zero_shot_ui(
        case["ssml"], "en", REFERENCE, BASE_LENGTH_SCALE, 0.667, 0.8
    )
    expected_texts, expected_scales = _expected_speech(case)
    assert texts == expected_texts
    assert voice.length_scales == pytest.approx(expected_scales)
    assert sample_rate == case["sample_rate"]
    assert np.asarray(audio).tolist() == _expected_audio(case, FakeVoice.MARK).tolist()


def _tab(request, name):
    return request.getfixturevalue(name)


def _synthesize(tab, text, length_scale=1.0):
    if tab == "main_tab":
        return app.synthesize_speech(text, MODEL_NAME, 0, length_scale, 0.4, 0.5)
    return app.synthesize_zero_shot_ui(text, "ja", REFERENCE, length_scale, 0.667, 0.8)


TABS = ["main_tab", "zero_shot_tab"]


@pytest.mark.parametrize("tab", TABS)
def test_break_inserts_silence_between_segments(request, tab):
    texts, _ = _tab(request, tab)(22050, sentence_silence=0.0)
    _, audio = _synthesize(
        tab, '<speak>こんにちは<break time="500ms"/>さようなら</speak>'
    )
    assert texts == ["こんにちは", "さようなら"]
    audio = np.asarray(audio)
    assert len(audio) == 2 * MARK_SAMPLES + 11025
    assert np.all(audio[MARK_SAMPLES : MARK_SAMPLES + 11025] == 0)
    assert np.all(audio[:MARK_SAMPLES] != 0)
    assert np.all(audio[-MARK_SAMPLES:] != 0)


@pytest.mark.parametrize("tab", TABS)
@pytest.mark.parametrize(
    ("rate", "expected_samples"),
    [("x-slow", 1500), ("medium", 1000), ("fast", 800), ("50%", 2000)],
)
def test_prosody_rate_changes_length(request, tab, rate, expected_samples):
    texts, _ = _tab(request, tab)(
        22050, sentence_silence=0.0, samples_per_length_scale=1000
    )
    _, audio = _synthesize(
        tab, f'<speak><prosody rate="{rate}">今日は良い天気ですね</prosody></speak>'
    )
    assert texts == ["今日は良い天気ですね"]
    assert len(audio) == expected_samples


@pytest.mark.parametrize("tab", TABS)
def test_default_sentence_silence_is_piper_voice_default(request, tab):
    """Without an override the document ends with 0.2 s (PiperVoice's
    DEFAULT_SENTENCE_SILENCE): 4410 samples at 22050 Hz."""
    _tab(request, tab)(22050)
    _, audio = _synthesize(tab, "<speak>今日は良い天気ですね</speak>")
    assert len(audio) == MARK_SAMPLES + 4410
    assert np.all(np.asarray(audio)[MARK_SAMPLES:] == 0)


@pytest.mark.parametrize("tab", TABS)
def test_control_characters_are_stripped_before_detection(request, tab):
    """input-sanitize-contract: U+001C is removed first, so the input is SSML."""
    texts, _ = _tab(request, tab)(22050, sentence_silence=0.0)
    _, audio = _synthesize(tab, '\u001c<speak>A<break time="10ms"/>B</speak>')
    assert texts == ["A", "B"]
    assert len(audio) == 2 * MARK_SAMPLES + 220


@pytest.mark.parametrize("tab", TABS)
def test_ssml_over_the_size_limit_is_a_gradio_error(request, tab):
    texts, _ = _tab(request, tab)(22050)
    with pytest.raises(gr.Error, match="too large"):
        _synthesize(tab, "<speak>" + "a" * MAX_CODE_POINTS + "</speak>")
    assert texts == []


@pytest.mark.parametrize("tab", TABS)
def test_plain_text_is_one_utterance(request, tab):
    """Plain text keeps the one-call path (no SSML parsing, no silence)."""
    texts, _ = _tab(request, tab)(22050, sentence_silence=0.2)
    text = "こんにちは、今日は良い天気ですね。"
    _, audio = _synthesize(tab, text, length_scale=1.0)
    assert texts == [text]
    assert len(audio) == MARK_SAMPLES


# PiperVoice._render_ssml synthesizes a punctuation-only segment by its IDs and
# never fails on it, so a document such as <speak>Hello<break/>.</speak> is
# not rejected. When no ID can be made for a segment, its audio is skipped and
# the break and the document silence stay.
PUNCTUATION_CASES = [
    ('<speak>Hello<break time="1s"/>.</speak>', "Hello", ".", "en", 1000),
    ('<speak>こんにちは<break time="500ms"/>。</speak>', "こんにちは", "。", "ja", 500),
]


@pytest.mark.parametrize(
    ("ssml", "speech", "punctuation", "_lang", "break_ms"), PUNCTUATION_CASES
)
def test_main_tab_punctuation_only_segment_is_not_an_error(
    main_tab, monkeypatch, ssml, speech, punctuation, _lang, break_ms
):
    texts, _ = main_tab(22050)

    def text_to_phoneme_ids_and_prosody(text, _id_map, **_kwargs):
        texts.append(text)
        return ([1, 3, 2], [None] * 3) if text == speech else ([], [])

    monkeypatch.setattr(
        app, "text_to_phoneme_ids_and_prosody", text_to_phoneme_ids_and_prosody
    )
    _, audio = app.synthesize_speech(ssml, MODEL_NAME, 0, 1.0, 0.4, 0.5)
    audio = np.asarray(audio)
    assert texts == [speech, punctuation]
    assert len(audio) == MARK_SAMPLES + round(22050 * break_ms / 1000) + 4410
    assert np.all(audio[:MARK_SAMPLES] == MAIN_MARK)
    assert np.all(audio[MARK_SAMPLES:] == 0)


@pytest.mark.parametrize(
    ("ssml", "speech", "punctuation", "language", "break_ms"), PUNCTUATION_CASES
)
def test_zero_shot_punctuation_only_segment_is_not_an_error(
    monkeypatch, ssml, speech, punctuation, language, break_ms
):
    """Through the real phoneme_ids_for_base and the zs-v1 phoneme map: the
    punctuation-only segment is synthesized from its IDs (BOS/EOS) instead of
    failing with "Text produced no phonemes"."""
    from piper_plus.config import PiperConfig
    from piper_plus.voice import PiperVoice

    config = json.loads(zero_shot.CONFIG_PATH.read_text(encoding="utf-8"))
    voice = PiperVoice(session=None, config=PiperConfig.from_dict(config))
    fed: list[list[int]] = []

    def synthesize_ids_to_raw(ids, **_kwargs):
        fed.append(list(ids))
        return np.full(MARK_SAMPLES, FakeVoice.MARK, dtype=np.int16).tobytes()

    monkeypatch.setattr(voice, "synthesize_ids_to_raw", synthesize_ids_to_raw)
    engine = zero_shot.ZeroShotEngine(downloader=lambda _name: None)
    monkeypatch.setattr(engine, "load", lambda: None)
    engine.voice = voice
    engine.encoder = object()
    monkeypatch.setattr(
        zero_shot,
        "extract_speaker_embedding",
        lambda *_a, **_kw: np.zeros(192, dtype=np.float32),
    )
    monkeypatch.setattr(zero_shot, "get_engine", lambda: engine)

    sample_rate, audio = app.synthesize_zero_shot_ui(
        ssml, language, REFERENCE, 1.0, 0.667, 0.8
    )
    audio = np.asarray(audio)
    assert len(fed) == 2
    assert fed[0] == zero_shot.phoneme_ids_for_base(speech, language, voice)
    assert fed[1]  # BOS/EOS at least
    silence = round(sample_rate * break_ms / 1000)
    assert audio.tolist() == (
        [FakeVoice.MARK] * MARK_SAMPLES
        + [0] * silence
        + [FakeVoice.MARK] * MARK_SAMPLES
        + [0] * round(0.2 * sample_rate)
    )


def test_zero_shot_plain_punctuation_is_still_rejected(monkeypatch):
    """Plain text with no speech keeps the error of the zero-shot tab."""
    from piper_plus.config import PiperConfig
    from piper_plus.voice import PiperVoice

    config = json.loads(zero_shot.CONFIG_PATH.read_text(encoding="utf-8"))
    voice = PiperVoice(session=None, config=PiperConfig.from_dict(config))
    with pytest.raises(zero_shot.ZeroShotInputError, match="no phonemes"):
        zero_shot.phoneme_ids_for_base("。", "ja", voice)


def test_main_tab_prosody_rate_multiplies_the_config_length_scale(main_tab):
    """#1071 x #1080: a scale left None takes config.json's ``inference``
    value first, and the segment's rate multiplies that value."""
    _, session = main_tab(22050, sentence_silence=0.0)
    config = app.load_model_config("unused")
    config["inference"] = {"noise_scale": 0.667, "length_scale": 0.8, "noise_w": 0.8}
    app.synthesize_speech(
        '<speak><prosody rate="x-slow">今日は良い天気ですね</prosody></speak>',
        MODEL_NAME,
        0,
    )
    assert session.length_scales == pytest.approx([0.8 * 1.5])


def test_zero_shot_tab_prosody_rate_multiplies_the_config_length_scale(
    zero_shot_tab,
):
    """The zero-shot engine fills an unset length_scale from the zs-v1
    config (``default_scales``) before the rate multiplies it."""
    _, voice = zero_shot_tab(22050, sentence_silence=0.0)
    zero_shot.get_engine().synthesize(
        '<speak><prosody rate="x-slow">今日は良い天気ですね</prosody></speak>',
        "ja",
        REFERENCE,
    )
    assert voice.length_scales == pytest.approx([zero_shot.default_scales()[1] * 1.5])
