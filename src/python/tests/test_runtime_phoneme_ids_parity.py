"""The runtime writes the phoneme IDs the training-side preprocessing writes.

Issue #1068. ``PiperVoice.phonemes_to_ids`` (``src/python_run``) is compared
with the training side:

* multilingual / bilingual, every language but Japanese:
  ``_post_process_ids`` (``piper_train/tools/prepare_multilingual_dataset.py``,
  which wrote the released 6-language datasets) and
  ``PiperEncoder._post_process`` (``piper_plus_g2p``), given the same
  phonemes. ``BOS, PAD, (id, PAD)..., EOS``; a ``?`` is a phoneme and EOS
  is ``$``.
* multilingual / bilingual, Japanese: ``piper_train.preprocess`` (the 6-language
  Japanese data was made on that path, as JA+EN v4): the same layout, but a
  question ending in ``?`` ends with ``?`` as the EOS. ``_preprocess_ids``
  repeats its steps and is checked against
  ``tests/fixtures/preprocess/legacy_paths_golden.json``.
* openjtalk: ``piper_train.preprocess`` (``^`` + tokens, no PAD), pinned by
  the same golden, and the ``^ ... $`` form used before #300.
"""

from __future__ import annotations

import json
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import pytest


pytest.importorskip("pyopenjtalk", reason="pyopenjtalk required for Japanese G2P")
pytest.importorskip("pypinyin", reason="pypinyin required for Chinese G2P")

REPO_ROOT = Path(__file__).resolve().parents[3]


_PACKAGE_PREFIXES = ("piper_plus", "piper_plus_g2p", "piper_train")


@contextmanager
def _checkout_imports():
    """Import source packages from this checkout without leaking state."""
    saved_path = sys.path[:]
    saved_modules = {
        name: module
        for name, module in sys.modules.items()
        if name in _PACKAGE_PREFIXES
        or any(name.startswith(f"{prefix}.") for prefix in _PACKAGE_PREFIXES)
    }
    for name in list(saved_modules):
        sys.modules.pop(name, None)
    sys.path[:0] = [
        str(REPO_ROOT / "src/python_run"),
        str(REPO_ROOT / "src/python"),
        str(REPO_ROOT / "src/python/g2p"),
    ]
    try:
        yield
    finally:
        sys.path[:] = saved_path
        for name in list(sys.modules):
            if name in _PACKAGE_PREFIXES or any(
                name.startswith(f"{prefix}.") for prefix in _PACKAGE_PREFIXES
            ):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


with _checkout_imports():
    from piper_plus_g2p.encode.encoder import PiperEncoder  # noqa: E402
    from piper_plus_g2p.japanese import JapanesePhonemizer  # noqa: E402
    from piper_plus_g2p.multilingual import MultilingualPhonemizer  # noqa: E402
    from piper_train.tools.prepare_multilingual_dataset import (  # noqa: E402
        _post_process_ids,
    )


GOLDEN = REPO_ROOT / "tests" / "fixtures" / "preprocess" / "legacy_paths_golden.json"
PARITY_FIXTURE = (
    REPO_ROOT / "tests" / "fixtures" / "audio-corpus" / "parity" / "deterministic_phoneme_ids.jsonl"
)
JA_RUNTIME_IDS = REPO_ROOT / "tests" / "fixtures" / "g2p" / "ja_openjtalk_runtime_ids.json"
JA_RUNTIME_IDS_SCRIPT = REPO_ROOT / "scripts" / "regenerate_ja_openjtalk_runtime_ids.py"
MULTILINGUAL_CONFIG = (
    REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx.json"
)

# Pauses (``_``), questions, CJK punctuation and Latin-script languages.
NON_JAPANESE_TEXTS: list[tuple[str, str]] = [
    ("en", "Hello world."),
    ("en", "Hello, how are you?"),
    ("en", "Is it raining?"),
    ("zh", "你好，世界。"),
    ("zh", "你好吗？"),
    ("es", "¿Dónde está la biblioteca?"),
    ("fr", "Il fait beau aujourd'hui."),
    ("pt", "O gato está dormindo."),
]
JAPANESE_TEXTS: list[str] = [
    "こんにちは。",
    "こんにちは、今日はいい天気ですね。",
    "元気ですか？",
    "東京でcoffeeを飲みます。",
]

# piper_train.preprocess (_phonemize_batch_multilingual_impl): the EOS markers
# it strips from the tokens, keeping the last one as the EOS.
_PREPROCESS_EOS_TOKENS = frozenset({"$", "?", "?!", "?.", "?~"})


def _preprocess_ids(text: str, languages: list[str], id_map) -> list[int]:
    """The IDs ``piper_train.preprocess`` writes for a multilingual ``text``.

    The steps of ``_phonemize_batch_multilingual_impl``: strip the EOS
    markers, keep the last one, and encode with it as the EOS (a marker that
    is not a key of the id map, such as the raw ``?!``, falls back to ``$``).
    """
    tokens, _ = MultilingualPhonemizer(languages).phonemize_with_prosody(text)
    clean = [t for t in tokens if t not in _PREPROCESS_EOS_TOKENS]
    last_eos = "$"
    for token in tokens:
        if token in _PREPROCESS_EOS_TOKENS:
            last_eos = token
    return PiperEncoder(id_map).encode(clean, eos_token=last_eos)


@pytest.fixture
def runtime():
    """``piper_plus`` from the source tree (CI does not install it here).

    Other tests may have put a stub ``piper_plus`` in ``sys.modules``
    (test_wyoming_handler.py): the real package replaces it for this test and
    the previous entries are restored afterwards.
    """

    with _checkout_imports():
        from piper_plus.config import PiperConfig  # noqa: PLC0415
        from piper_plus.voice import PiperVoice  # noqa: PLC0415

        def build(config: dict):
            return PiperVoice(session=None, config=PiperConfig.from_dict(config))  # type: ignore[arg-type]

        yield build


@pytest.mark.unit
def test_checkout_import_context_replaces_preloaded_runtime_without_leaking():
    fake = types.ModuleType("piper_plus")
    fake.__path__ = ["/wrong/checkout"]
    before_path = sys.path[:]
    sys.modules["piper_plus"] = fake
    try:
        with _checkout_imports():
            import piper_plus.voice as voice_module

            assert Path(voice_module.__file__).is_relative_to(
                REPO_ROOT / "src/python_run"
            )
        assert sys.path == before_path
        assert sys.modules["piper_plus"] is fake
    finally:
        sys.modules.pop("piper_plus", None)


def _raw_ids(phonemes: list[str], id_map: dict[str, list[int]]) -> list[int]:
    """The training-side lookup: one entry per known phoneme, no wrapper."""
    raw: list[int] = []
    for phoneme in phonemes:
        raw.extend(id_map.get(phoneme, []))
    return raw


def _multilingual_config() -> dict:
    config = json.loads(MULTILINGUAL_CONFIG.read_text(encoding="utf-8"))
    assert config["phoneme_type"] == "multilingual"
    return config


@pytest.mark.unit
@pytest.mark.parametrize(("language", "text"), NON_JAPANESE_TEXTS)
def test_multilingual_ids_match_post_process_ids(runtime, language, text):
    config = _multilingual_config()
    id_map = config["phoneme_id_map"]
    voice = runtime(config)

    sentences = voice.phonemize(text, language_id=config["language_id_map"][language])
    assert sentences, text
    for phonemes in sentences:
        raw = _raw_ids(phonemes, id_map)
        expected, _ = _post_process_ids(raw, [None] * len(raw), id_map)
        encoder_ids, _ = PiperEncoder(id_map)._post_process(raw, [None] * len(raw), "$")
        assert expected == encoder_ids  # the two training-side copies agree
        assert voice.phonemes_to_ids(phonemes) == expected, (text, phonemes)


@pytest.mark.unit
@pytest.mark.parametrize("text", JAPANESE_TEXTS)
def test_japanese_ids_match_preprocess(runtime, text):
    """Text to IDs: the runtime and ``piper_train.preprocess`` agree."""
    config = _multilingual_config()
    id_map = config["phoneme_id_map"]
    voice = runtime(config)

    sentences = voice.phonemize(text, language_id=config["language_id_map"]["ja"])
    assert len(sentences) == 1, text
    ids = voice.phonemes_to_ids(sentences[0])
    assert ids == _preprocess_ids(text, ["ja", "en"], id_map), text


@pytest.mark.unit
def test_japanese_question_ends_with_its_marker(runtime):
    config = _multilingual_config()
    id_map = config["phoneme_id_map"]
    voice = runtime(config)
    pad, eos, question = id_map["_"][0], id_map["$"][0], id_map["?"][0]
    ja, en = config["language_id_map"]["ja"], config["language_id_map"]["en"]

    def ids(text: str, language_id: int) -> list[int]:
        (phonemes,) = voice.phonemize(text, language_id=language_id)
        return voice.phonemes_to_ids(phonemes)

    assert ids("元気ですか？", ja)[-2:] == [pad, question]
    assert ids("Is it raining?", en)[-3:] == [question, pad, eos]

    # "?!" (PUA U+E016): the sentence splitter cuts "？！" after "？", so
    # set the marker by hand. preprocess looks up the raw "?!", which is
    # not a key of the id map, and ends with "$".
    (phonemes,) = voice.phonemize("元気ですか？", language_id=ja)
    phonemes.eos = "\ue016"
    assert voice.phonemes_to_ids(phonemes)[-2:] == [pad, eos]
    assert _preprocess_ids("元気ですか?!", ["ja", "en"], id_map)[-2:] == [pad, eos]


@pytest.mark.unit
@pytest.mark.parametrize("case", ["ja-en", "ja-en-zh-es-fr-pt"])
def test_preprocess_ids_helper_matches_the_golden(case):
    """``_preprocess_ids`` writes what ``piper_train.preprocess`` wrote."""
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))["cases"][case]
    config = golden["config"]
    languages = list(config["language_id_map"])
    for text, row in zip(golden["texts"], golden["dataset"], strict=True):
        assert _preprocess_ids(text, languages, config["phoneme_id_map"]) == row[
            "phoneme_ids"
        ], text


@pytest.mark.unit
@pytest.mark.parametrize("phoneme_type", ["multilingual", "bilingual"])
def test_synthetic_phonemes_match_training(runtime, phoneme_type):
    """Edge cases the G2P rarely produces: pauses in a row, multi-ID phonemes."""
    id_map = {
        "_": [0],
        "^": [1],
        "$": [2],
        "?": [3],
        "a": [10],
        "b": [11],
        "x": [12, 13],
    }
    voice = runtime(
        {
            "audio": {"sample_rate": 22050},
            "num_symbols": 64,
            "num_speakers": 1,
            "phoneme_type": phoneme_type,
            "phoneme_id_map": id_map,
        }
    )
    for phonemes in (
        [],
        ["a"],
        ["_"],
        ["a", "_", "_", "b"],
        ["_", "a", "_"],
        ["x", "a", "?"],
    ):
        raw = _raw_ids(phonemes, id_map)
        expected, _ = _post_process_ids(raw, [None] * len(raw), id_map)
        assert voice.phonemes_to_ids(phonemes) == expected, phonemes


@pytest.mark.unit
def test_openjtalk_ids_match_preprocess(runtime):
    """``piper_train.preprocess`` openjtalk output (``^`` + tokens, no PAD).

    ``legacy_paths_golden.json`` is what preprocess writes to dataset.jsonl
    now. A question ends with its marker there and in the runtime. A
    statement ends without an EOS in the training data written since #300
    (the G2P stopped returning ``$``), and with ``$`` before #300, when
    preprocess wrote ``^ ... $``: the runtime keeps that ``$``, which the
    released openjtalk models were trained with, and which the short-text
    padding and the EOS trim need as the last ID.
    """
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))["cases"]["ja"]
    config = golden["config"]
    assert config["phoneme_type"] == "openjtalk"
    id_map = config["phoneme_id_map"]
    eos = id_map["$"][0]
    voice = runtime(config)

    for text, row in zip(golden["texts"], golden["dataset"], strict=True):
        sentences = voice.phonemize(text)
        assert len(sentences) == 1, text
        ids = voice.phonemes_to_ids(sentences[0])
        since_300 = row["phoneme_ids"]
        is_question = since_300[-1] != eos and text.endswith(("?", "？"))
        # Before #300: ``^`` + tokens + ``$`` (a question: its marker).
        before_300 = since_300 if is_question else [*since_300, eos]
        assert ids == before_300, text
        if is_question:
            assert ids == since_300, text
        else:
            assert ids[:-1] == since_300, text  # only the trailing EOS differs


@pytest.mark.unit
def test_audio_parity_fixture_is_in_the_training_layout(runtime):
    """``deterministic_phoneme_ids.jsonl`` is what training writes for its text."""
    config = json.loads(MULTILINGUAL_CONFIG.read_text(encoding="utf-8"))
    id_map = config["phoneme_id_map"]
    fixture = json.loads(PARITY_FIXTURE.read_text(encoding="utf-8").splitlines()[0])
    voice = runtime(config)

    (phonemes,) = voice.phonemize(
        "こんにちは、今日はいい天気ですね。", language_id=fixture["language_id"]
    )
    raw = _raw_ids(phonemes, id_map)
    expected, _ = _post_process_ids(raw, [None] * len(raw), id_map)
    assert fixture["phoneme_ids"] == expected
    assert voice.phonemes_to_ids(phonemes) == expected


@pytest.mark.unit
def test_ja_openjtalk_runtime_ids_fixture_is_current(runtime):
    """``ja_openjtalk_runtime_ids.json`` is what this runtime writes now.

    The Go runtime built with libopenjtalk is compared with the fixture
    (``src/go/piperplus/openjtalk_runtime_ids_test.go``), so the fixture has
    to follow the Python runtime: regenerate it with
    ``scripts/regenerate_ja_openjtalk_runtime_ids.py``.
    """
    import importlib.util  # noqa: PLC0415

    spec = importlib.util.spec_from_file_location(
        "regenerate_ja_openjtalk_runtime_ids", JA_RUNTIME_IDS_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)

    config = json.loads(GOLDEN.read_text(encoding="utf-8"))["cases"]["ja"]["config"]
    voice = runtime(config)
    rows = generator.build(voice, JapanesePhonemizer().phonemize_with_prosody)
    fixture = json.loads(JA_RUNTIME_IDS.read_text(encoding="utf-8"))
    assert rows == fixture["cases"], (
        "run python scripts/regenerate_ja_openjtalk_runtime_ids.py"
    )
