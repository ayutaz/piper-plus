"""labels_to_tokens: the label-driven core shared by OpenJTalk and other frontends."""

from pathlib import Path

import pytest

pyopenjtalk = pytest.importorskip("pyopenjtalk")

from piper_plus_g2p.japanese import (  # noqa: E402
    JapanesePhonemizer,
    _get_question_type,
    labels_to_tokens,
)

_SYMBOLS = {"_", "#", "[", "]", "^", "$", "?", "?!", "?.", "?~"}

_JSUT_LAB = (
    Path(__file__).resolve().parents[5]
    / "mecari-eval/data/external/jsut-label/labels/basic5000/BASIC5000_0001.lab"
)


@pytest.mark.parametrize(
    "text",
    [
        "水をマレーシアから買わなくてはならないのです。",
        "木曜日、停戦会談は、何の進展もないまま終了しました。",
        "本当ですか？",
    ],
)
def test_labels_to_tokens_matches_phonemize(text):
    labels = pyopenjtalk.extract_fullcontext(text)
    got = labels_to_tokens(labels, _get_question_type(text))
    assert got == JapanesePhonemizer().phonemize_with_prosody(text)


def test_labels_to_tokens_jsut_gold():
    if not _JSUT_LAB.exists():
        pytest.skip(f"jsut-label not found: {_JSUT_LAB}")
    lines = _JSUT_LAB.read_text(encoding="utf-8").splitlines()
    labels = [line.split(maxsplit=2)[2] for line in lines if line.strip()]
    tokens, prosody = labels_to_tokens(labels, "$")
    phonemes = [t for t in tokens if t not in _SYMBOLS]
    expected = "m i z u o m a r e e sh i a k a r a k a w a n a k u t e w a n a r a n a i n o d e s u"
    assert phonemes == expected.split()
    first = prosody[0]
    assert (first.a1, first.a2, first.a3) == (-2, 1, 3)
