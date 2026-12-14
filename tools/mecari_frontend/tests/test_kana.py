"""Task 2: kana mora -> OpenJTalk phoneme table."""

import json

import pytest

from .conftest import MECARI_EVAL


pyopenjtalk = pytest.importorskip("pyopenjtalk")

from mecari_frontend.kana import (  # noqa: E402
    MORA_TABLE,
    mora_phonemes,
    split_moras,
    to_hiragana,
)


_STANDALONE_UNREADABLE = {"っ", "ー"}


def _katakana(s: str) -> str:
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in s)


@pytest.mark.parametrize("mora", sorted(set(MORA_TABLE) - _STANDALONE_UNREADABLE))
def test_table_matches_openjtalk(mora):
    # fold devoiced vowels (A I U E O) only; "N" must stay uppercase
    expected = [
        p.lower() if p in "AIUEO" else p
        for p in pyopenjtalk.g2p(_katakana(mora)).split()
    ]
    assert list(MORA_TABLE[mora]) == expected


def test_split_and_convert():
    assert split_moras("きょーわ") == ["きょ", "ー", "わ"]
    assert split_moras("キョーワ") == ["きょ", "ー", "わ"]
    assert mora_phonemes(split_moras("とーきょー")) == [
        ("t", "o"),
        ("o",),
        ("ky", "o"),
        ("o",),
    ]
    assert mora_phonemes(split_moras("かっぱん")) == [
        ("k", "a"),
        ("cl",),
        ("p", "a"),
        ("N",),
    ]


def test_to_hiragana():
    assert to_hiragana("ヴァイオリン") == "ゔぁいおりん"


def test_unknown_mora_raises():
    with pytest.raises(ValueError, match="ゟ"):
        mora_phonemes(["ゟ"])


def test_leading_long_vowel_raises():
    with pytest.raises(ValueError):
        mora_phonemes(["ー", "あ"])


def _mecari_prons():
    for name in ("jsut5000", "yomi300"):
        path = MECARI_EVAL / "results" / "preds" / name / "mecari_raw.jsonl"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                for tok in rec.get("tokens", []):
                    for part in tok["parts"]:
                        pron = part["pron"]
                        if pron.startswith("sil") or pron == "∅":
                            continue
                        yield rec["id"], pron


def test_covers_mecari_outputs():
    prons = set(_mecari_prons())
    if not prons:
        pytest.skip(
            "mecari-eval Mecari outputs not found (results/preds/*/mecari_raw.jsonl)"
        )
    failures = []
    for rec_id, pron in sorted(prons):
        try:
            mora_phonemes(split_moras(pron))
        except ValueError as e:
            failures.append((rec_id, pron, str(e)))
    assert not failures, failures[:20]


def test_long_vowel_after_n_and_sokuon():
    assert mora_phonemes(split_moras("んー")) == [("N",), ("N",)]
    assert mora_phonemes(split_moras("あっー")) == [("a",), ("cl",)]
