"""Task 3: OpenJTalk-style labels (A1/A2/A3, pauses, devoicing) from Mecari output."""

import json

import pytest

from mecari_frontend.labels import mecari_record_to_labels
from piper_plus_g2p.japanese import labels_to_tokens

from .conftest import MECARI_EVAL


_SYMBOLS = {"_", "#", "[", "]", "^", "$", "?", "?!", "?.", "?~"}


def part(pron, phrase_start=False, accent_type=0, has_accent=True):
    return {
        "pron": pron,
        "has_accent": has_accent,
        "phrase_start": phrase_start,
        "accent_type": accent_type,
    }


def record(*parts):
    return {
        "tokens": [
            {"surface": p["pron"], "is_semiotic": False, "parts": [p]} for p in parts
        ]
    }


def run(rec, marker="$", devoice="none"):
    return labels_to_tokens(mecari_record_to_labels(rec, devoice=devoice), marker)


def phonemes_with_prosody(tokens, prosody):
    return [(t, p) for t, p in zip(tokens, prosody, strict=True) if t not in _SYMBOLS]


def test_jsut_0001_flat_and_downstep():
    rec = record(
        part("みず", phrase_start=True),
        part("お"),
        part("まれーしあ", phrase_start=True, accent_type=2),
        part("から"),
    )
    tokens, prosody = run(rec)
    ph = phonemes_with_prosody(tokens, prosody)
    m_first = ph[0]
    assert m_first[0] == "m"
    assert (m_first[1].a1, m_first[1].a2, m_first[1].a3) == (-2, 1, 3)
    ma = ph[5]  # m i z u o | m
    assert ma[0] == "m"
    assert (ma[1].a1, ma[1].a2, ma[1].a3) == (-1, 1, 7)
    i = tokens.index("r")
    assert tokens[i : i + 3] == ["r", "e", "]"]


def test_pause_starts_new_phrase():
    rec = record(part("みず", phrase_start=True), part("sil-m"), part("お"))
    tokens, prosody = run(rec)
    assert "_" in tokens
    o = next(p for t, p in zip(tokens, prosody, strict=True) if t == "o")
    assert o.a2 == 1


def test_edge_pauses_are_dropped():
    rec = record(part("ほんとー", phrase_start=True), part("ですか"), part("sil-m"))
    tokens, _ = run(rec, marker="?")
    assert tokens[-3:] == ["k", "a", "?"]
    rec = record(
        part("sil-m"), part("みず", phrase_start=True), part("sil-m"), part("sil-s")
    )
    tokens, _ = run(rec)
    assert "_" not in tokens


def test_consecutive_pauses_merge():
    rec = record(
        part("みず", phrase_start=True),
        part("sil-m"),
        part("sil-s"),
        part("やま", phrase_start=True),
    )
    tokens, _ = run(rec)
    assert tokens.count("_") == 1


def test_empty_pron_is_ignored():
    rec = record(
        part("みず", phrase_start=True), part("∅"), part("やま", phrase_start=True)
    )
    tokens, _ = run(rec)
    assert "_" not in tokens
    assert [t for t in tokens if t not in _SYMBOLS] == [
        "m",
        "i",
        "z",
        "u",
        "y",
        "a",
        "m",
        "a",
    ]


def test_long_vowel_across_parts():
    rec = record(part("か", phrase_start=True), part("ー"))
    tokens, _ = run(rec)
    assert [t for t in tokens if t not in _SYMBOLS] == ["k", "a", "a"]


def test_no_moras_gives_no_labels():
    assert mecari_record_to_labels(record(part("sil-m"))) == []
    assert mecari_record_to_labels({"tokens": []}) == []


def test_devoice_rules():
    tokens, _ = run(record(part("です", phrase_start=True)), devoice="rules")
    assert [t for t in tokens if t not in _SYMBOLS] == ["d", "e", "s", "U"]
    tokens, _ = run(record(part("きた", phrase_start=True)), devoice="rules")
    assert [t for t in tokens if t not in _SYMBOLS] == ["k", "I", "t", "a"]
    # accent nucleus on き: not devoiced
    tokens, _ = run(
        record(part("きた", phrase_start=True, accent_type=1)), devoice="rules"
    )
    assert [t for t in tokens if t not in _SYMBOLS] == ["k", "i", "t", "a"]
    # never two devoiced moras in a row: し is devoiced, so き is not
    tokens, _ = run(record(part("しきち", phrase_start=True)), devoice="rules")
    ph = [t for t in tokens if t not in _SYMBOLS]
    assert ph == ["sh", "I", "k", "i", "ch", "i"]


def test_devoice_none():
    tokens, _ = run(
        record(part("きた", phrase_start=True), part("です")), devoice="none"
    )
    assert not any(t in {"A", "I", "U", "E", "O"} for t in tokens)


def _load_raw(rec_id):
    path = MECARI_EVAL / "results" / "preds" / "jsut5000" / "mecari_raw.jsonl"
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["id"] == rec_id and rec["model"] == "mecari_prons_pitch":
                return rec
    return None


def test_real_record_basic5000_0001():
    rec = _load_raw("BASIC5000_0001")
    if rec is None:
        pytest.skip("mecari-eval jsut5000/mecari_raw.jsonl not found")
    tokens, _ = run(rec)
    expected = "m i z u o m a r e e sh i a k a r a k a w a n a k u t e w a n a r a n a i n o d e s u"
    assert [t for t in tokens if t not in _SYMBOLS] == expected.split()


def test_empty_pron_on_punctuation_is_pause():
    rec = {
        "tokens": [
            {"surface": "みず", "is_semiotic": False, "parts": [part("みず", True)]},
            {"surface": "、", "is_semiotic": False, "parts": [part("∅")]},
            {"surface": "やま", "is_semiotic": False, "parts": [part("やま", True)]},
        ]
    }
    tokens, _ = run(rec)
    assert tokens.count("_") == 1


def test_long_vowel_after_n_and_sokuon():
    tokens, _ = run(record(part("うんー", phrase_start=True)))
    assert [t for t in tokens if t not in _SYMBOLS] == ["u", "N_uvular", "N_uvular"]
    tokens, _ = run(record(part("あっー", phrase_start=True)))
    assert [t for t in tokens if t not in _SYMBOLS] == ["a", "cl"]
