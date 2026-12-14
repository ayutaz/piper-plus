"""Tests for the sentence-level frontend comparison metrics."""

from mecari_frontend.metrics import (
    Counts,
    devoice_agreement,
    score_sentence,
    summarize,
)
from piper_plus_g2p.base import ProsodyInfo


_SYMS = {"[", "]", "#", "_", "?", "$", "^"}


def _with_prosody(tokens: list[str]) -> tuple[list[str], list]:
    """Give every phoneme a distinct ProsodyInfo; symbols get None."""
    prosody = []
    n = 0
    for tok in tokens:
        if tok in _SYMS:
            prosody.append(None)
        else:
            n += 1
            prosody.append(ProsodyInfo(a1=n - 3, a2=n, a3=10 - n))
    return tokens, prosody


def test_identical():
    seq = _with_prosody(["m", "i", "[", "z", "u", "]", "o", "_", "a", "#", "k", "a"])
    s = score_sentence(seq, seq)
    assert s.phoneme_exact is True
    assert s.edits == 0
    assert s.gold_len == 8
    for sym, expected_tp in {"[": 1, "]": 1, "_": 1, "#": 1}.items():
        c = s.symbols[sym]
        assert (c.tp, c.fp, c.fn) == (expected_tp, 0, 0)
    assert s.a123_match == s.a123_total == 8


def test_symbol_shift():
    gold = _with_prosody(["m", "i", "[", "z", "u", "]", "o"])
    pred = _with_prosody(["m", "i", "[", "z", "u", "o", "]"])
    s = score_sentence(pred, gold)
    assert s.phoneme_exact is True
    assert (s.symbols["]"].tp, s.symbols["]"].fp, s.symbols["]"].fn) == (0, 1, 1)
    assert s.symbols["["].tp == 1


def test_devoice_folding():
    gold = _with_prosody(["d", "e", "s", "u"])
    pred = _with_prosody(["d", "e", "s", "U"])
    s = score_sentence(pred, gold)
    assert s.phoneme_exact is True
    assert s.edits == 0

    c = devoice_agreement(["s", "u"], ["s", "U"])
    assert (c.tp, c.fp, c.fn) == (0, 0, 1)
    c = devoice_agreement(["k", "I", "t", "a"], ["k", "I", "t", "a"])
    assert (c.tp, c.fp, c.fn) == (1, 0, 0)


def test_substitution_and_insertion_edits():
    gold = _with_prosody(["k", "a", "t", "a"])
    pred = _with_prosody(["g", "a", "t", "a", "N_n"])
    s = score_sentence(pred, gold)
    assert s.phoneme_exact is False
    assert s.edits == 2
    assert s.gold_len == 4
    # only aligned phonemes are compared for A1/A2/A3
    assert s.a123_total == 3


def test_a123_mismatch_counted():
    gold_tokens, gold_prosody = _with_prosody(["k", "a"])
    pred_prosody = [ProsodyInfo(a1=0, a2=1, a3=2), gold_prosody[1]]
    s = score_sentence((gold_tokens, pred_prosody), (gold_tokens, gold_prosody))
    assert (s.a123_match, s.a123_total) == (1, 2)


def test_counts_scores():
    c = Counts(tp=3, fp=1, fn=2)
    assert c.precision == 0.75
    assert c.recall == 0.6
    assert abs(c.f1 - 2 * 0.75 * 0.6 / 1.35) < 1e-9
    assert Counts().f1 == 0.0


def test_summarize():
    a = _with_prosody(["k", "a", "[", "t", "a"])
    b = _with_prosody(["k", "a", "t", "a"])
    scores = [score_sentence(a, a), score_sentence(b, a)]
    out = summarize(scores)
    assert out["n"] == 2
    assert out["phoneme_exact"] == 1.0
    assert out["per"] == 0.0
    assert out["symbols"]["["]["tp"] == 1
    assert out["symbols"]["["]["fn"] == 1
    assert out["symbols"]["["]["recall"] == 0.5
    assert out["a123"] == 1.0
