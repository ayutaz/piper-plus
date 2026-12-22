"""Japanese question marker (EOS) from the end of a sentence (Issue #204).

Cases: tests/fixtures/g2p/ja_question_marker_cases.json, read by every
runtime. Trailing whitespace and closing punctuation are skipped before the
marker is read, so 「元気ですか？」 is a question; the splitter keeps the
closing punctuation in the sentence it ends (Issue #1079).
Spec: docs/spec/japanese-question-marker-contract.toml.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).parent.parent))

from piper_plus.config import PiperConfig  # noqa: E402
from piper_plus.phonemize.japanese import (  # noqa: E402
    HAS_PYOPENJTALK,
    _get_question_type,
    phonemize_japanese_with_prosody,
)
from piper_plus.voice import PiperVoice  # noqa: E402


pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "g2p" / "ja_question_marker_cases.json"
DATA = json.loads(FIXTURE.read_text(encoding="utf-8"))
MULTILINGUAL_CONFIG = (
    REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx.json"
)
BRACKETED = [
    ("元気ですか？」", "元気ですか？"),
    ("「元気ですか？」", "元気ですか？"),
    ("元気ですか？！」", "元気ですか？！"),
]


@pytest.mark.parametrize(
    "case", DATA["cases"], ids=[repr(c["text"]) for c in DATA["cases"]]
)
def test_question_type_matches_fixture(case):
    assert _get_question_type(case["text"]) == case["expected"]


def test_fixture_closing_punctuation_is_the_splitter_set():
    from piper_plus.text_splitter import _CLOSING_PUNCTUATION

    assert set(DATA["closing_punctuation"]) == set(_CLOSING_PUNCTUATION)


@pytest.mark.skipif(not HAS_PYOPENJTALK, reason="pyopenjtalk not installed")
@pytest.mark.parametrize(("text", "bare"), BRACKETED)
def test_openjtalk_voice_keeps_the_marker(text, bare):
    tokens, _ = phonemize_japanese_with_prosody(text)
    bare_tokens, _ = phonemize_japanese_with_prosody(bare)

    assert tokens == bare_tokens
    assert tokens[-1] != "$"


@pytest.mark.skipif(not HAS_PYOPENJTALK, reason="pyopenjtalk not installed")
@pytest.mark.parametrize(("text", "bare"), BRACKETED)
def test_multilingual_voice_keeps_the_marker(text, bare):
    config = json.loads(MULTILINGUAL_CONFIG.read_text(encoding="utf-8"))
    voice = PiperVoice(session=None, config=PiperConfig.from_dict(config))  # type: ignore[arg-type]
    ja = config["language_id_map"]["ja"]
    (bare_sentence,) = voice.phonemize(bare, language_id=ja)

    (sentence,) = voice.phonemize(text, language_id=ja)

    assert bare_sentence.eos != "$"
    assert sentence.eos == bare_sentence.eos
    assert voice.phonemes_to_ids(sentence) == voice.phonemes_to_ids(bare_sentence)
