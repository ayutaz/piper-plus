"""Regression tests for model PUA maps in synthesis and phoneme timing."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from piper_plus_g2p.base import ProsodyInfo
from piper_plus_g2p.encode.pua import FIXED_PUA_MAPPING


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))
# inference.py falls back to ``piper_plus_text_splitter``, the copy the image
# ships; load the same file under that name so the test venv needs no piper_plus.
_splitter_path = (
    Path(__file__).resolve().parents[2] / "src/python_run/piper_plus/text_splitter.py"
)
_splitter_spec = importlib.util.spec_from_file_location(
    "piper_plus_text_splitter", _splitter_path
)
_splitter = importlib.util.module_from_spec(_splitter_spec)
sys.modules.setdefault("piper_plus_text_splitter", _splitter)
_splitter_spec.loader.exec_module(_splitter)
sys.path.insert(0, str(Path(__file__).resolve().parent))

import inference  # noqa: E402


TOKENS = ["sh", "ch", "N_n", "N_uvular"]


@pytest.fixture
def phonemizer(monkeypatch):
    prosody = [ProsodyInfo(1, 2, 3), None, ProsodyInfo(4, 5, 6), None]
    fake = SimpleNamespace(phonemize_with_prosody=lambda _text: (TOKENS, prosody))
    monkeypatch.setattr(
        inference,
        "get_text_phonemizer",
        lambda _language, _language_id_map, _phoneme_type=None: fake,
    )


@pytest.fixture(params=["pua", "legacy"])
def id_map(request):
    return {
        (chr(FIXED_PUA_MAPPING[token]) if request.param == "pua" else token): [i]
        for i, token in enumerate(TOKENS, start=10)
    }


def test_synthesis_keeps_all_tokens_and_aligned_prosody(phonemizer, id_map, caplog):
    ids, prosody = inference.text_to_phoneme_ids_and_prosody("音声", id_map)
    assert ids == [10, 11, 12, 13]
    assert prosody == [
        {"a1": 1, "a2": 2, "a3": 3},
        None,
        {"a1": 4, "a2": 5, "a3": 6},
        None,
    ]
    assert "Unknown phoneme" not in caplog.text


def test_timing_keeps_tokens_ids_and_prosody(phonemizer, id_map, caplog):
    engine = object.__new__(inference.PiperInferenceEngine)
    engine.phoneme_id_map = id_map
    engine.language_id_map = {}
    engine.num_speakers = None  # config without num_speakers: no bound
    engine.phoneme_type = None
    engine.inference = None  # no inference section: 0.4 / 1.0 / 0.5
    engine.has_durations = True
    engine.has_sid = engine.has_lid = engine.has_speaker_embedding = False
    # No speaker_embedding input: no width (resolved at load in __init__).
    engine.speaker_emb_dim = None
    engine.has_prosody = True
    engine.hop_size = 256
    engine.sample_rate = 22050
    engine.model = MagicMock()
    # A graph as exported: "output" (float32 audio) and float32 "durations"
    # (docs/spec/onnx-io-signature.toml [runtime_feed]).
    engine.model.get_outputs.return_value = [
        SimpleNamespace(name="output"),
        SimpleNamespace(name="durations"),
    ]
    engine.model.run.return_value = [
        np.zeros((1, 1, 1024), dtype=np.float32),
        np.array([[1, 2, 3, 4]], dtype=np.float32),
    ]
    result = engine.synthesize_with_timing("音声")
    assert [p["phoneme"] for p in result["phonemes"]] == TOKENS
    inputs = engine.model.run.call_args.args[1]
    assert inputs["input"].tolist() == [[10, 11, 12, 13]]
    assert inputs["prosody_features"].tolist() == [
        [[1, 2, 3], [0, 0, 0], [4, 5, 6], [0, 0, 0]]
    ]
    assert "Unknown phoneme" not in caplog.text


def test_explicit_legacy_ids_take_precedence(phonemizer):
    mapping = {token: [i] for i, token in enumerate(TOKENS, start=10)}
    mapping.update({chr(FIXED_PUA_MAPPING[token]): [99] for token in TOKENS})
    ids, _ = inference.text_to_phoneme_ids_and_prosody("音声", mapping)
    assert ids == [10, 11, 12, 13]


# ---------------------------------------------------------------------------
# Issue #1078: the server feeds the model the IDs it was trained on.
#
# Before the fix the server mapped the G2P tokens to IDs on its own, with no
# BOS / EOS and no PAD between them ("はい。" -> [54, 10, 9, 8, 11] instead of
# [1, 0, 54, 0, 10, 0, 9, 0, 8, 0, 11, 0, 2]), so the short-text padding and
# trims never ran and the real test model read "はい。" in 0.14 s.
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL = REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx"
MODEL_CONFIG = MODEL.with_name(MODEL.name + ".json")
OPENJTALK_GOLDEN = (
    REPO_ROOT / "tests" / "fixtures" / "preprocess" / "legacy_paths_golden.json"
)

# Training-side sentence-end markers of the Japanese G2P
# (piper_train.preprocess, _phonemize_batch_multilingual_impl).
_PREPROCESS_EOS_TOKENS = frozenset({"$", "?", "?!", "?.", "?~"})


def _model_config() -> dict:
    import json  # noqa: PLC0415

    return json.loads(MODEL_CONFIG.read_text(encoding="utf-8"))


def _training_ids(text: str, language: str, config: dict) -> list[int]:
    """The IDs the training-side encoder writes for ``text``.

    Japanese: ``piper_train.preprocess`` (strip the sentence-end markers,
    the last one is the EOS). Other languages:
    ``prepare_multilingual_dataset._post_process_ids``, which is
    ``PiperEncoder`` with ``$`` as the EOS.
    """
    from piper_plus_g2p.encode.encoder import PiperEncoder  # noqa: PLC0415
    from piper_plus_g2p.multilingual import MultilingualPhonemizer  # noqa: PLC0415
    from piper_plus_g2p.registry import get_phonemizer  # noqa: PLC0415

    id_map = config["phoneme_id_map"]
    if language != "ja":
        tokens, _ = get_phonemizer(language).phonemize_with_prosody(text)
        return PiperEncoder(id_map).encode(tokens)
    tokens, _ = MultilingualPhonemizer(
        list(config["language_id_map"])
    ).phonemize_with_prosody(text)
    eos = "$"
    for token in tokens:
        if token in _PREPROCESS_EOS_TOKENS:
            eos = token
    clean = [t for t in tokens if t not in _PREPROCESS_EOS_TOKENS]
    return PiperEncoder(id_map).encode(clean, eos_token=eos)


TRAINING_ID_TEXTS = [
    ("ja", "はい。"),
    ("ja", "元気ですか？"),
    ("ja", "こんにちは、今日はいい天気ですね。"),
    ("en", "Hello."),
    ("en", "Is it raining?"),
]


@pytest.mark.parametrize(("language", "text"), TRAINING_ID_TEXTS)
def test_server_ids_are_the_training_ids(language, text):
    config = _model_config()
    ids, prosody = inference.text_to_phoneme_ids_and_prosody(
        text,
        config["phoneme_id_map"],
        language=language,
        language_id_map=config["language_id_map"],
        phoneme_type=config["phoneme_type"],
    )
    assert ids == _training_ids(text, language, config), text
    assert len(prosody) == len(ids)


def test_server_openjtalk_ids_are_bracketed():
    """openjtalk models: ``^`` + token IDs (no PAD) + ``$`` or the marker."""
    import json  # noqa: PLC0415

    golden = json.loads(OPENJTALK_GOLDEN.read_text(encoding="utf-8"))["cases"]["ja"]
    config = golden["config"]
    id_map = config["phoneme_id_map"]
    eos = id_map["$"][0]
    for text, row in zip(golden["texts"], golden["dataset"], strict=True):
        ids, _ = inference.text_to_phoneme_ids_and_prosody(
            text, id_map, language="ja", phoneme_type=config["phoneme_type"]
        )
        since_300 = row["phoneme_ids"]
        is_question = since_300[-1] != eos and text.endswith(("?", "？"))
        assert ids == (since_300 if is_question else [*since_300, eos]), text


def _engine_with_fake_model(config: dict, output_names: list[str], outputs):
    engine = object.__new__(inference.PiperInferenceEngine)
    engine.phoneme_id_map = config["phoneme_id_map"]
    engine.language_id_map = config["language_id_map"]
    engine.num_speakers = config.get("num_speakers")
    engine.phoneme_type = config["phoneme_type"]
    engine.inference = config.get("inference")
    engine.has_durations = "durations" in output_names
    engine.has_sid = engine.has_lid = engine.has_speaker_embedding = False
    # No speaker_embedding input: no width (resolved at load in __init__).
    engine.speaker_emb_dim = None
    engine.has_prosody = True
    engine.hop_size = 256
    engine.sample_rate = 22050
    engine.model = MagicMock()
    engine.model.get_outputs.return_value = [
        SimpleNamespace(name=name) for name in output_names
    ]
    engine.model.run.side_effect = outputs
    return engine


def test_short_text_padding_reaches_the_model():
    """ "はい。" (13 IDs) is padded to 15 between BOS and EOS (Strategy A)."""
    config = _model_config()
    expected = _training_ids("はい。", "ja", config)
    assert len(expected) == 13

    def run(_names, inputs):
        n = inputs["input"].shape[1]
        return [
            np.ones((1, 1, n * 256), dtype=np.float32),
            np.ones((1, n), dtype=np.float32),
        ]

    engine = _engine_with_fake_model(config, ["output", "durations"], run)
    audio = engine.synthesize("はい。")
    fed = engine.model.run.call_args.args[1]["input"].tolist()[0]
    assert fed == [expected[0], 0, *expected[1:-1], 0, expected[-1]]
    # The padding, BOS and EOS frames are trimmed off again: 11 frames left,
    # then the sentence silence (streaming-api-contract.toml [non_streaming]).
    silence = int(engine.sentence_silence * engine.sample_rate)
    assert len(audio) == 11 * 256 + silence
    assert not audio[11 * 256 :].any()


def test_timing_skips_pad_bos_and_eos():
    """PAD / BOS / EOS advance the cursor but emit no entry
    (``docs/spec/phoneme-timing-contract.toml`` [calculation.special_ids])."""
    config = _model_config()
    ids, _ = inference.text_to_phoneme_ids_and_prosody(
        "はい。",
        config["phoneme_id_map"],
        language="ja",
        language_id_map=config["language_id_map"],
        phoneme_type=config["phoneme_type"],
    )
    assert len(ids) == 13

    def run(_names, inputs):
        n = inputs["input"].shape[1]
        return [
            np.zeros((1, 1, n * 256), dtype=np.float32),
            np.arange(1, n + 1, dtype=np.float32).reshape(1, -1),
        ]

    engine = _engine_with_fake_model(config, ["output", "durations"], run)
    result = engine.synthesize_with_timing("はい。")
    # Read as synthesize reads it (Issue #1503): Strategy A pads the 13 IDs
    # to 15, one PAD after BOS and one before EOS.
    fed = engine.model.run.call_args.args[1]["input"].tolist()[0]
    assert fed == [ids[0], 0, *ids[1:-1], 0, ids[-1]]
    assert [p["phoneme"] for p in result["phonemes"]] == ["h", "a", "]", "[", "i"]
    frame_ms = 256 / 22050 * 1000
    # The walk is over the IDs fed (as PiperVoice): "h" comes after BOS
    # (1 frame), the front pad (2) and the layout's PAD (3). The durations
    # (120 frames) outrun the 15 frames of audio, so the trim would keep
    # nothing and leaves the audio whole: no front cut moves the walk
    # ([calculation.post_trim_offset]).
    assert result["phonemes"][0]["start_ms"] == pytest.approx(6 * frame_ms)
    # The audio synthesize sends ([calculation.total_duration_ms]): the 15
    # frames and the sentence silence, not the cursor walk over all 15 IDs.
    silence = int(engine.sentence_silence * engine.sample_rate)
    assert result["total_duration_ms"] == pytest.approx(
        (15 * 256 + silence) / 22050 * 1000
    )
    assert len(engine.synthesize("はい。")) == 15 * 256 + silence


@pytest.mark.skipif(
    not MODEL.exists(), reason="test/models/multilingual-test-medium.onnx"
)
def test_real_model_reads_a_short_text_at_full_length(monkeypatch):
    """Before the fix "はい。" came out 0.14 s long on the test model.

    With BOS / EOS the model reads it in 0.21 s (the BOS, EOS and padding
    frames trimmed off), as long as the speech of ``PiperVoice``, which adds
    the Strategy C silence around it.
    """
    monkeypatch.setenv("PIPER_PLUS_DISABLE_CACHE", "1")
    monkeypatch.setenv("PIPER_PLUS_DISABLE_WARMUP", "1")
    engine = inference.PiperInferenceEngine(str(MODEL), str(MODEL_CONFIG), device="cpu")
    audio = engine.synthesize(
        "はい。", language="ja", noise_scale=0.0, noise_scale_w=0.0
    )
    assert len(audio) / engine.sample_rate >= 0.18


# ---------------------------------------------------------------------------
# CJK punctuation with one language (docs/spec/cjk-punctuation-contract.toml)
# ---------------------------------------------------------------------------

CJK_PUNCTUATION_FIXTURE = (
    REPO_ROOT / "tests" / "fixtures" / "g2p" / "cjk_punctuation_cases.json"
)


def _cjk_punctuation_cases() -> list[tuple[str, str, str]]:
    """(language, text with a CJK character, the same text in ASCII)."""
    import json  # noqa: PLC0415

    fixture = json.loads(CJK_PUNCTUATION_FIXTURE.read_text(encoding="utf-8"))
    latin = {row["char"]: row["latin"] for row in fixture["neutral"]}
    cases = []
    for language in fixture["latin_languages"]:
        for char in ("，", "！", "、", "。", "３", "「"):
            cases.append((language, f"Hello{char}world", f"Hello{latin[char]}world"))
    return cases


@pytest.mark.parametrize(("language", "text", "ascii_text"), _cjk_punctuation_cases())
def test_one_latin_language_reads_cjk_punctuation_as_ascii(
    language, text, ascii_text, monkeypatch
):
    """``language="en"`` (or es / fr) used the Latin G2P directly, without the
    rewrite ``MultilingualPhonemizer`` applies to a Latin segment, so
    "Hello，world" was read as "helloworld". The server must feed the IDs the
    training side writes for the ASCII text, as the Python runtime does.

    A Latin language the model lacks (sv for the 6-language test model) is an
    error before any G2P (docs/spec/cli-flag-contract.toml
    [language_resolution], #1019); its CJK rewrite is checked by the G2P
    contract tests."""
    config = _model_config()

    def run(_names, inputs):
        n = inputs["input"].shape[1]
        return [
            np.ones((1, 1, n * 256), dtype=np.float32),
            np.ones((1, n), dtype=np.float32),
        ]

    engine = _engine_with_fake_model(config, ["output", "durations"], run)
    if language not in config.get("language_id_map", {}):
        with pytest.raises(inference.LanguageNotInModelError, match=language):
            engine.synthesize(text, language=language)
        engine.model.run.assert_not_called()
        return
    encoded: list[list[int]] = []
    real_encode = inference.text_to_phoneme_ids_and_prosody

    def recording_encode(*args, **kwargs):
        ids, prosody = real_encode(*args, **kwargs)
        encoded.append(list(ids))
        return ids, prosody

    monkeypatch.setattr(inference, "text_to_phoneme_ids_and_prosody", recording_encode)
    engine.synthesize(text, language=language)
    # A terminator (。 ！) ends a sentence, so the text is read one sentence
    # at a time (Issue #1503), as the ASCII text is split; each sentence's
    # IDs (before its own Strategy A padding) are the training IDs.
    sentences = inference._split_sentences(ascii_text)
    assert encoded == [
        _training_ids(sentence, language, config) for sentence in sentences
    ], text
    assert engine.model.run.call_count == len(sentences), text
