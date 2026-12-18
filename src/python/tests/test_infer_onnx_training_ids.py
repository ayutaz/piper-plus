"""``infer_onnx`` gives the model the IDs it was trained on (issue #1078).

``text_to_phoneme_ids_and_prosody`` is shared by the ``infer_onnx`` CLI, the
docker WebUI, the HF Space and the docker inference server. Its IDs must be
the training layout, the same as ``PiperVoice.phonemes_to_ids`` and the C++
runtime (``src/cpp/tests/test_phoneme_ids_layout.cpp``):

* multilingual / bilingual: ``BOS, PAD, (id, PAD)..., EOS``; a Japanese
  question ends with ``?`` as the EOS (``piper_train.preprocess``).
* openjtalk: ``BOS, id..., EOS`` with no PAD; a question ends with its
  marker (``tests/fixtures/preprocess/legacy_paths_golden.json``, plus the
  ``$`` of statements that the runtimes keep).

Before the fix the openjtalk path returned the bare token IDs (no BOS, no
EOS), and a Japanese question on a multilingual model ended with
``?, PAD, $``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from piper_train.infer_onnx import (
    ids_have_bos_eos,
    text_to_phoneme_ids_and_prosody,
)


pytest.importorskip("pyopenjtalk", reason="pyopenjtalk required for Japanese G2P")

REPO_ROOT = Path(__file__).resolve().parents[3]
MULTILINGUAL_CONFIG = (
    REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx.json"
)
GOLDEN = REPO_ROOT / "tests" / "fixtures" / "preprocess" / "legacy_paths_golden.json"
PARITY_FIXTURE = (
    REPO_ROOT
    / "tests"
    / "fixtures"
    / "audio-corpus"
    / "parity"
    / "deterministic_phoneme_ids.jsonl"
)

# The expected IDs of src/cpp/tests/test_phoneme_ids_layout.cpp (textCases),
# written by the training-side preprocessing for the multilingual test model.
MULTILINGUAL_CASES: list[tuple[str, str, list[int]]] = [
    (
        "en",
        "Hello world.",
        [1, 0, 54, 0, 68, 0, 77, 0, 87, 0, 14, 0, 74, 0, 89, 0,
         63, 0, 87, 0, 72, 0, 75, 0, 77, 0, 40, 0, 91, 0, 2],
    ),
    (
        "en",
        "Is it raining?",
        [1, 0, 73, 0, 50, 0, 89, 0, 73, 0, 38, 0, 89, 0, 80, 0,
         87, 0, 13, 0, 73, 0, 57, 0, 73, 0, 79, 0, 3, 0, 2],
    ),
    (
        "ja",
        "元気ですか？",
        [1, 0, 35, 0, 13, 0, 9, 0, 8, 0, 28, 0, 32, 0, 11,
         0, 40, 0, 13, 0, 48, 0, 17, 0, 32, 0, 10, 0, 3],
    ),
    (
        "ja",
        "こんにちは。",
        [1, 0, 32, 0, 14, 0, 8, 0, 27, 0, 57, 0,
         11, 0, 46, 0, 11, 0, 63, 0, 10, 0, 2],
    ),
]  # fmt: skip


def _multilingual_config() -> dict:
    return json.loads(MULTILINGUAL_CONFIG.read_text(encoding="utf-8"))


@pytest.mark.unit
@pytest.mark.parametrize(("language", "text", "expected"), MULTILINGUAL_CASES)
def test_multilingual_ids_are_the_training_ids(language, text, expected):
    config = _multilingual_config()
    ids, prosody = text_to_phoneme_ids_and_prosody(
        text,
        config["phoneme_id_map"],
        language=language,
        language_id_map=config["language_id_map"],
        phoneme_type=config["phoneme_type"],
    )
    assert ids == expected, text
    assert len(prosody) == len(ids)
    # BOS, the PAD after it and EOS carry no prosody.
    assert prosody[0] is None and prosody[1] is None and prosody[-1] is None


@pytest.mark.unit
def test_multilingual_ids_match_the_audio_parity_fixture():
    config = _multilingual_config()
    fixture = json.loads(PARITY_FIXTURE.read_text(encoding="utf-8").splitlines()[0])
    ids, _ = text_to_phoneme_ids_and_prosody(
        "こんにちは、今日はいい天気ですね。",
        config["phoneme_id_map"],
        language="ja",
        language_id_map=config["language_id_map"],
        phoneme_type=config["phoneme_type"],
    )
    assert ids == fixture["phoneme_ids"]


@pytest.mark.unit
@pytest.mark.parametrize("pass_phoneme_type", [True, False])
def test_openjtalk_ids_are_the_training_ids(pass_phoneme_type):
    """``^`` + token IDs (no PAD), then the question marker or ``$``.

    Without ``phoneme_type`` (older callers), a Japanese model with no
    ``language_id_map`` is taken for an openjtalk model, as before.
    """
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))["cases"]["ja"]
    config = golden["config"]
    id_map = config["phoneme_id_map"]
    eos = id_map["$"][0]
    kwargs = {"phoneme_type": config["phoneme_type"]} if pass_phoneme_type else {}

    for text, row in zip(golden["texts"], golden["dataset"], strict=True):
        ids, prosody = text_to_phoneme_ids_and_prosody(
            text, id_map, language="ja", **kwargs
        )
        since_300 = row["phoneme_ids"]
        is_question = since_300[-1] != eos and text.endswith(("?", "？"))
        expected = since_300 if is_question else [*since_300, eos]
        assert ids == expected, text
        assert len(prosody) == len(ids)
        assert ids_have_bos_eos(ids, id_map), text


@pytest.mark.unit
def test_bracketed_ids_get_the_short_text_steps():
    """A question that ends with ``?`` as its EOS is bracketed too."""
    config = _multilingual_config()
    id_map = config["phoneme_id_map"]
    for language, text, _ in MULTILINGUAL_CASES:
        ids, _ = text_to_phoneme_ids_and_prosody(
            text,
            id_map,
            language=language,
            language_id_map=config["language_id_map"],
            phoneme_type=config["phoneme_type"],
        )
        assert ids_have_bos_eos(ids, id_map), text
