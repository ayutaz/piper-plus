"""PiperVoice feeds the A1/A2/A3 of its G2P to ``prosody_features``.

A model trained with ``--prosody-dim`` declares the ONNX input
``prosody_features`` (int64 ``[1, T, 3]``). The training data holds the
A1/A2/A3 the training-side G2P gives each phoneme
(``piper_plus_g2p`` ``phonemize_with_prosody``), on the IDs of that phoneme;
BOS, PAD, EOS, pauses and the pitch marks ``[`` ``]`` ``#`` get zeros. The
runtime used to feed zeros for every text, so the model never saw the
accent of Japanese or the stress of the other languages at inference.

These tests compare the rows the runtime builds from text with:

* the training side (``MultilingualPhonemizer.phonemize_with_prosody`` and
  ``PiperEncoder.encode_with_prosody``, as ``piper_train.preprocess``
  writes them) for a multilingual model, in every language of the test
  model and for mixed text;
* ``tests/fixtures/g2p/ja_openjtalk_runtime_ids.json``, the IDs and prosody
  the C++ and Go runtimes also compare with, for a single-language
  ``openjtalk`` model;

and check that every synthesis path from text (``synthesize``,
``synthesize_stream_raw``, ``synthesize_with_timing``, SSML, ``[[ ]]`` inline
phonemes, short-text padding) feeds those rows to the model
(``test/models/multilingual-test-medium.onnx``), and that the audio is the
audio of the same IDs and rows given to ``synthesize_ids_to_raw``.

The training side drops a phoneme missing from the id map and maps a
phoneme with several IDs to several IDs; the cases here use phonemes of the
test model's map only (checked), so both ways of aligning prosody give the
same rows.
"""

from __future__ import annotations

import io
import json
import wave
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL = REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx"
CONFIG = REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx.json"
OPENJTALK_FIXTURE = (
    REPO_ROOT / "tests" / "fixtures" / "g2p" / "ja_openjtalk_runtime_ids.json"
)
GOLDEN = REPO_ROOT / "tests" / "fixtures" / "preprocess" / "legacy_paths_golden.json"

LANGUAGE_IDS = {"ja": 0, "en": 1, "zh": 2, "es": 3, "fr": 4, "pt": 5}

# (language id key, text): one sentence each, every phoneme in the test
# model's id map.
MULTILINGUAL_CASES = [
    ("ja", "こんにちは。"),
    ("ja", "今日はいい天気ですね、散歩に行きましょう。"),
    ("ja", "本当ですか？"),
    ("ja", "東京タワーへ行きました"),
    ("ja", "ギットハブ"),
    ("ja", "今日はgoodな日です。"),
    ("en", "Hello, how are you doing today."),
    ("en", "This is a pen."),
    ("zh", "你好，世界。"),
    ("zh", "我喜欢Python编程。"),
    ("es", "Hola, buenos días."),
    ("fr", "Les enfants jouent dans le jardin."),
    ("pt", "Obrigado pela ajuda."),
]

pytestmark = pytest.mark.unit


def _rows(prosody) -> list[list[int]]:
    return [[0, 0, 0] if p is None else [p.a1, p.a2, p.a3] for p in prosody]


def _training_ids_and_rows(
    text: str, id_map: dict, languages: list[str], latin: str
) -> tuple[list[int], list[list[int]]]:
    """IDs and prosody rows ``piper_train.preprocess`` writes for ``text``."""
    from piper_plus_g2p.encode.encoder import PiperEncoder
    from piper_plus_g2p.encode.pua import map_token
    from piper_plus_g2p.multilingual import MultilingualPhonemizer

    tokens, prosody = MultilingualPhonemizer(
        languages, default_latin_language=latin
    ).phonemize_with_prosody(text)
    eos_tokens = {"$", "?", "?!", "?.", "?~"}
    clean, clean_prosody, last_eos = [], [], "$"
    for token, row in zip(tokens, prosody, strict=True):
        if token in eos_tokens:
            last_eos = token
            continue
        clean.append(token)
        clean_prosody.append(row)
    missing = [t for t in clean if map_token(t) not in id_map]
    assert not missing, f"{text!r}: not in the id map: {missing}"
    assert all(len(id_map[map_token(t)]) == 1 for t in clean)
    ids, prosody_out = PiperEncoder(id_map).encode_with_prosody(
        clean, clean_prosody, eos_token=last_eos
    )
    return ids, _rows(prosody_out)


class _RecordingSession:
    """An ORT session that keeps the feeds of every ``run``."""

    def __init__(self, session) -> None:
        self._session = session
        self.feeds: list[dict] = []

    def get_inputs(self):
        return self._session.get_inputs()

    def get_outputs(self):
        return self._session.get_outputs()

    def run(self, output_names, feeds, *args, **kwargs):
        self.feeds.append({k: np.array(v) for k, v in feeds.items()})
        return self._session.run(output_names, feeds, *args, **kwargs)


@pytest.fixture(scope="module")
def model_voice():
    if not MODEL.exists():
        pytest.skip(f"{MODEL.name} not available locally")
    pytest.importorskip("pyopenjtalk")
    from piper_plus.voice import PiperVoice

    voice = PiperVoice.load(str(MODEL))
    assert "prosody_features" in {i.name for i in voice.session.get_inputs()}
    return voice


def _recording(model_voice):
    from piper_plus.voice import PiperVoice

    recorder = _RecordingSession(model_voice.session)
    return PiperVoice(session=recorder, config=model_voice.config), recorder


def _expected(model_voice, language: str, text: str):
    config = model_voice.config
    languages = model_voice._multilingual_languages()
    latin = model_voice._latin_language(LANGUAGE_IDS[language], languages)
    return _training_ids_and_rows(text, config.phoneme_id_map, languages, latin)


def _padded(ids: list[int], rows: list[list[int]]):
    """Strategy A: pad IDs after BOS and before EOS, with zero rows."""
    from piper_plus.voice import MIN_PHONEME_IDS

    needed = MIN_PHONEME_IDS - len(ids)
    if needed <= 0:
        return ids, rows
    front, back = needed // 2, needed - needed // 2
    zero = [[0, 0, 0]]
    return (
        ids[:1] + [0] * front + ids[1:-1] + [0] * back + ids[-1:],
        rows[:1] + zero * front + rows[1:-1] + zero * back + rows[-1:],
    )


def _fed(feed: dict) -> tuple[list[int], list[list[int]]]:
    return feed["input"][0].tolist(), feed["prosody_features"][0].tolist()


# ---------------------------------------------------------------------------
# IDs and rows from text, without inference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("language", "text"), MULTILINGUAL_CASES)
def test_multilingual_rows_match_training(model_voice, language, text):
    ids, rows = _expected(model_voice, language, text)
    [phonemes] = model_voice.phonemize(text, language_id=LANGUAGE_IDS[language])
    got_ids, got_rows = model_voice._phonemes_to_ids_and_prosody(phonemes)
    assert got_ids == ids
    assert got_rows == rows
    assert any(row != [0, 0, 0] for row in rows)


G2P_GOLDEN = REPO_ROOT / "tests" / "fixtures" / "g2p" / "phoneme_test_cases_golden.json"


def _aligned_training_ids_and_rows(
    text: str, id_map: dict, languages: list[str], latin: str, *, japanese: bool
) -> tuple[list[int], list[list[int]]]:
    """Training rows on the ids of their phoneme, for any text.

    As ``piper_train.tools.prepare_multilingual_dataset`` (the 6-language
    training data): a phoneme missing from the map is dropped with its row.
    The EOS is the Japanese question marker; in other languages ``?`` is a
    phoneme (``PiperVoice.phonemes_to_ids``).
    """
    from piper_plus_g2p.encode.encoder import PiperEncoder
    from piper_plus_g2p.encode.pua import map_token
    from piper_plus_g2p.multilingual import MultilingualPhonemizer

    tokens, prosody = MultilingualPhonemizer(
        languages, default_latin_language=latin
    ).phonemize_with_prosody(text)
    eos_tokens = {"$", "?", "?!", "?.", "?~"} if japanese else {"$"}
    ids, rows, last_eos = [], [], "$"
    for token, row in zip(tokens, prosody, strict=True):
        if token in eos_tokens:
            last_eos = token
            continue
        for ch in map_token(token):
            if ch in id_map:
                ids.extend(id_map[ch])
                rows.extend([row] * len(id_map[ch]))
    ids, rows = PiperEncoder(id_map)._post_process(ids, rows, last_eos)
    return ids, _rows(rows)


def test_golden_cases_rows_match_training(model_voice):
    """Every one-sentence case of the G2P golden and the openjtalk fixture."""
    languages = model_voice._multilingual_languages()
    id_map = model_voice.config.phoneme_id_map
    cases = [
        (c["language"], c["input"])
        for c in json.loads(G2P_GOLDEN.read_text(encoding="utf-8"))["test_cases"]
        if c["language"] in LANGUAGE_IDS
    ]
    fixture = json.loads(OPENJTALK_FIXTURE.read_text(encoding="utf-8"))
    cases += [("ja", c["text"]) for c in fixture["cases"]]
    cases += [(language, text) for language, text in MULTILINGUAL_CASES]
    cases += [("zh", "我喜欢Python和AI。"), ("ja", "東京とBeijingは遠い。")]
    failures, compared = [], 0
    for language, text in cases:
        language_id = LANGUAGE_IDS[language]
        sentences = model_voice.phonemize(text, language_id=language_id)
        if len(sentences) != 1:
            continue
        compared += 1
        got = model_voice._phonemes_to_ids_and_prosody(sentences[0])
        expected = _aligned_training_ids_and_rows(
            text,
            id_map,
            languages,
            model_voice._latin_language(language_id, languages),
            japanese=language == "ja",
        )
        if got != expected:
            failures.append(f"{language}: {text!r}")
    assert not failures, failures
    assert compared >= 300


def test_openjtalk_rows_match_runtime_fixture(monkeypatch):
    """Single-language openjtalk model: ``ja_openjtalk_runtime_ids.json``.

    The fixture pins the G2P without a custom dictionary
    (``scripts/regenerate_ja_openjtalk_runtime_ids.py``), so the default
    dictionary a repository checkout finds is left out.
    """
    pytest.importorskip("pyopenjtalk")
    from piper_plus.phonemize import japanese

    monkeypatch.setattr(japanese, "get_default_dictionary", lambda: None)
    from piper_plus.config import PiperConfig
    from piper_plus.voice import PiperVoice

    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    config = PiperConfig.from_dict(golden["cases"]["ja"]["config"])
    voice = PiperVoice(session=None, config=config)  # type: ignore[arg-type]
    fixture = json.loads(OPENJTALK_FIXTURE.read_text(encoding="utf-8"))
    compared = 0
    for case in fixture["cases"]:
        sentences = voice.phonemize(case["text"])
        assert len(sentences) == len(case["sentences"]), case["text"]
        for phonemes, expected in zip(sentences, case["sentences"], strict=True):
            ids, rows = voice._phonemes_to_ids_and_prosody(phonemes)
            assert ids == expected["phoneme_ids"], expected["text"]
            assert rows == [r or [0, 0, 0] for r in expected["prosody"]], expected[
                "text"
            ]
            compared += 1
    assert compared >= 17


def test_phonemes_without_prosody_get_none(model_voice):
    """A plain phoneme list (no G2P prosody) keeps the old zero feed."""
    ids, rows = model_voice._phonemes_to_ids_and_prosody(["k", "o"])
    assert ids == model_voice.phonemes_to_ids(["k", "o"])
    assert rows is None


# ---------------------------------------------------------------------------
# What reaches the model
# ---------------------------------------------------------------------------


def test_stream_feeds_text_prosody(model_voice):
    voice, recorder = _recording(model_voice)
    text = "今日はいい天気ですね、散歩に行きましょう。本当ですか？"
    list(voice.synthesize_stream_raw(text, language_id=0))
    expected = [
        _expected(model_voice, "ja", "今日はいい天気ですね、散歩に行きましょう。"),
        _expected(model_voice, "ja", "本当ですか？"),
    ]
    assert [_fed(f) for f in recorder.feeds] == expected


def test_synthesize_feeds_text_prosody(model_voice):
    voice, recorder = _recording(model_voice)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        voice.synthesize("Hello, how are you doing today.", wav_file, language_id=1)
    assert [_fed(f) for f in recorder.feeds] == [
        _expected(model_voice, "en", "Hello, how are you doing today.")
    ]


def test_timing_feeds_text_prosody(model_voice):
    voice, recorder = _recording(model_voice)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        voice.synthesize_with_timing("你好，世界。", wav_file, language_id=2)
    assert [_fed(f) for f in recorder.feeds] == [
        _expected(model_voice, "zh", "你好，世界。")
    ]


def test_ssml_feeds_prosody_per_segment(model_voice):
    voice, recorder = _recording(model_voice)
    text = '<speak>こんにちは。<break time="100ms"/>東京タワーへ行きました</speak>'
    list(voice.synthesize_stream_raw(text, language_id=0))
    expected = [
        _padded(*_expected(model_voice, "ja", "こんにちは。")),
        _padded(*_expected(model_voice, "ja", "東京タワーへ行きました")),
    ]
    assert [_fed(f) for f in recorder.feeds] == expected


def test_inline_phonemes_get_zero_rows(model_voice):
    """``[[ ]]`` phonemes get zeros; the text around keeps its rows."""
    voice, recorder = _recording(model_voice)
    list(voice.synthesize_stream_raw("[[ a ]]こんにちは。", language_id=0))
    ids, rows = _expected(model_voice, "ja", "こんにちは。")
    a_id = model_voice.config.phoneme_id_map["a"][0]
    assert [_fed(f) for f in recorder.feeds] == [
        (ids[:2] + [a_id, 0] + ids[2:], rows[:2] + [[0, 0, 0]] * 2 + rows[2:])
    ]


def test_short_text_padding_gets_zero_rows(model_voice):
    voice, recorder = _recording(model_voice)
    list(voice.synthesize_stream_raw("はい。", language_id=0))
    ids, rows = _expected(model_voice, "ja", "はい。")
    assert len(ids) < 15
    assert [_fed(f) for f in recorder.feeds] == [_padded(ids, rows)]
    assert any(row != [0, 0, 0] for row in rows)


def test_text_audio_equals_ids_with_prosody(model_voice):
    """Audio from text == audio of the training IDs and rows; != zero rows."""
    text = "今日はいい天気ですね、散歩に行きましょう。"
    ids, rows = _expected(model_voice, "ja", text)
    scales = {"noise_scale": 0.0, "noise_w": 0.0, "length_scale": 1.0}
    [from_text] = list(
        model_voice.synthesize_stream_raw(
            text, language_id=0, sentence_silence=0.0, **scales
        )
    )
    with_prosody = model_voice.synthesize_ids_to_raw(
        ids, language_id=0, prosody_features=rows, **scales
    )
    without = model_voice.synthesize_ids_to_raw(ids, language_id=0, **scales)
    assert with_prosody in from_text
    assert without not in from_text


TEXT_PROSODY_FIXTURE = (
    REPO_ROOT / "tests" / "fixtures" / "g2p" / "text_prosody_cases.json"
)


def _text_prosody_cases() -> list[dict]:
    return json.loads(TEXT_PROSODY_FIXTURE.read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize(
    "case",
    _text_prosody_cases(),
    ids=lambda c: f"{c['config']}-{c['language']}-{c['text']}",
)
def test_text_prosody_fixture(case):
    """``text_prosody_cases.json``: the IDs and rows C++ / Rust / Go compare with.

    Korean is not one of the languages ``PiperVoice`` segments text into
    (``_multilingual_languages``), so its cases are left to the runtimes
    that read Korean.
    """
    if case["language"] == "ko":
        pytest.skip("PiperVoice does not phonemize Korean")
    if case["language"] == "ja":
        pytest.importorskip("pyopenjtalk")
    from piper_plus.config import PiperConfig
    from piper_plus.voice import PiperVoice

    fixture = json.loads(TEXT_PROSODY_FIXTURE.read_text(encoding="utf-8"))
    config = fixture["configs"][case["config"]]
    voice = PiperVoice(session=None, config=PiperConfig.from_dict(config))  # type: ignore[arg-type]
    [phonemes] = voice.phonemize(
        case["text"], language_id=config["language_id_map"][case["language"]]
    )
    ids, rows = voice._phonemes_to_ids_and_prosody(phonemes)
    assert ids == case["phoneme_ids"]
    assert rows == case["prosody_features"]
