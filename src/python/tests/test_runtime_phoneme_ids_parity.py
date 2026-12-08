"""The runtime writes the phoneme IDs the training-side preprocessing writes.

Issue #1068. ``PiperVoice.phonemes_to_ids`` (``src/python_run``) and the
training-side functions are given the same phonemes, and the IDs must be
equal:

* multilingual / bilingual: ``_post_process_ids``
  (``piper_train/tools/prepare_multilingual_dataset.py``, which wrote the
  released 6-language datasets) and ``PiperEncoder._post_process``
  (``piper_plus_g2p``, used by ``piper_train.preprocess``).
* openjtalk: ``piper_train.preprocess`` (``^`` + tokens, no PAD), pinned by
  ``tests/fixtures/preprocess/legacy_paths_golden.json``.

The phonemes come from the runtime G2P, so the comparison is about the ID
layout only (``PiperVoice.phonemize`` is not part of this issue).
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest


pytest.importorskip("pyopenjtalk", reason="pyopenjtalk required for Japanese G2P")
pytest.importorskip("pypinyin", reason="pypinyin required for Chinese G2P")

from piper_plus_g2p.encode.encoder import PiperEncoder  # noqa: E402
from piper_train.tools.prepare_multilingual_dataset import (  # noqa: E402
    _post_process_ids,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
GOLDEN = REPO_ROOT / "tests" / "fixtures" / "preprocess" / "legacy_paths_golden.json"
PARITY_FIXTURE = (
    REPO_ROOT / "tests" / "fixtures" / "audio-corpus" / "parity" / "deterministic_phoneme_ids.jsonl"
)
MULTILINGUAL_CONFIG = (
    REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx.json"
)

# Pauses (``_``), questions, CJK punctuation and Latin-script languages.
MULTILINGUAL_TEXTS: list[tuple[str, str]] = [
    ("en", "Hello world."),
    ("en", "Hello, how are you?"),
    ("en", "Is it raining?"),
    ("ja", "こんにちは。"),
    ("ja", "こんにちは、今日はいい天気ですね。"),
    ("ja", "元気ですか？"),
    ("zh", "你好，世界。"),
    ("zh", "你好吗？"),
    ("es", "¿Dónde está la biblioteca?"),
    ("fr", "Il fait beau aujourd'hui."),
    ("pt", "O gato está dormindo."),
    ("ja", "東京でcoffeeを飲みます。"),
]


@pytest.fixture
def runtime():
    """``piper_plus`` from the source tree (CI does not install it here).

    Other tests may have put a stub ``piper_plus`` in ``sys.modules``
    (test_wyoming_handler.py): the real package replaces it for this test and
    the previous entries are restored afterwards.
    """

    def is_runtime(name: str) -> bool:
        return name == "piper_plus" or name.startswith("piper_plus.")

    saved = {n: m for n, m in sys.modules.items() if is_runtime(n)}
    real = isinstance(saved.get("piper_plus"), types.ModuleType) and hasattr(
        saved["piper_plus"], "__path__"
    )
    if not real:
        for name in saved:
            del sys.modules[name]
    try:
        try:
            from piper_plus.config import PiperConfig  # noqa: PLC0415
            from piper_plus.voice import PiperVoice  # noqa: PLC0415
        except ImportError:
            sys.path.insert(0, str(REPO_ROOT / "src" / "python_run"))
            from piper_plus.config import PiperConfig  # noqa: PLC0415
            from piper_plus.voice import PiperVoice  # noqa: PLC0415

        def build(config: dict):
            return PiperVoice(session=None, config=PiperConfig.from_dict(config))  # type: ignore[arg-type]

        yield build
    finally:
        if not real:
            for name in [n for n in sys.modules if is_runtime(n)]:
                del sys.modules[name]
            sys.modules.update(saved)


def _raw_ids(phonemes: list[str], id_map: dict[str, list[int]]) -> list[int]:
    """The training-side lookup: one entry per known phoneme, no wrapper."""
    raw: list[int] = []
    for phoneme in phonemes:
        raw.extend(id_map.get(phoneme, []))
    return raw


@pytest.mark.unit
@pytest.mark.parametrize(("language", "text"), MULTILINGUAL_TEXTS)
def test_multilingual_ids_match_training(runtime, language, text):
    config = json.loads(MULTILINGUAL_CONFIG.read_text(encoding="utf-8"))
    assert config["phoneme_type"] == "multilingual"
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
def test_openjtalk_ids_match_preprocess_golden(runtime):
    """``piper_train.preprocess`` openjtalk output (``^`` + tokens, no PAD).

    ``legacy_paths_golden.json`` is what preprocess writes to dataset.jsonl.
    A question ends with its marker in both. A statement ends without an EOS
    in the training data written since #300 (the G2P stopped returning
    ``$``) and with ``$`` before that; the runtime keeps the ``$`` so that the
    last ID is always an EOS (the short-text padding and the EOS trim treat
    the last ID as the EOS).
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
        expected = row["phoneme_ids"]
        if text.endswith(("?", "？")):
            assert ids == expected, text
        else:
            assert ids == [*expected, eos], text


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
