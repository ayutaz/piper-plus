"""Compare piper token sequences (phonemes, prosody symbols, A1/A2/A3).

Tokens are the output of ``labels_to_tokens``: phonemes such as ``"m"``,
``"ky"``, ``"N_n"`` mixed with the symbols ``[ ] # _`` and question markers.
Devoiced vowels (``A I U E O``) are folded to lowercase before phonemes are
compared; devoicing itself is scored separately by :func:`devoice_agreement`.
"""

from __future__ import annotations

import difflib
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from piper_plus_g2p.base import ProsodyInfo


__all__ = [
    "SYMBOLS",
    "Counts",
    "SentenceScore",
    "devoice_agreement",
    "score_sentence",
    "summarize",
]

SYMBOLS: tuple[str, ...] = ("[", "]", "#", "_")
_NON_PHONEMES = frozenset(SYMBOLS) | {"^", "$", "?", "?!", "?.", "?~"}
_DEVOICED = frozenset("AIUEO")
_VOWELS = frozenset("aiueo")

TokensWithProsody = tuple[Sequence[str], Sequence[ProsodyInfo | None]]


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def __iadd__(self, other: Counts) -> Counts:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        return self

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


@dataclass
class SentenceScore:
    phoneme_exact: bool
    edits: int
    gold_len: int
    symbols: dict[str, Counts] = field(default_factory=dict)
    a123_match: int = 0
    a123_total: int = 0


def _fold(tok: str) -> str:
    return tok.lower() if tok in _DEVOICED else tok


def _split(
    tokens: Sequence[str], prosody: Sequence[ProsodyInfo | None] | None
) -> tuple[list[str], list[ProsodyInfo | None], dict[str, list[int]]]:
    """Phonemes (folded), their prosody, and symbol positions.

    A symbol's position is the index of the phoneme before it (-1 at the start).
    """
    phonemes: list[str] = []
    phon_prosody: list[ProsodyInfo | None] = []
    positions: dict[str, list[int]] = {s: [] for s in SYMBOLS}
    for i, tok in enumerate(tokens):
        if tok in _NON_PHONEMES:
            if tok in positions:
                positions[tok].append(len(phonemes) - 1)
            continue
        phonemes.append(_fold(tok))
        phon_prosody.append(prosody[i] if prosody is not None else None)
    return phonemes, phon_prosody, positions


def _alignment(gold: list[str], pred: list[str]) -> dict[int, int]:
    """Map pred phoneme index -> gold phoneme index over matching blocks."""
    sm = difflib.SequenceMatcher(None, gold, pred, autojunk=False)
    pred_to_gold: dict[int, int] = {}
    for block in sm.get_matching_blocks():
        for k in range(block.size):
            pred_to_gold[block.b + k] = block.a + k
    return pred_to_gold


def _edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def score_sentence(pred: TokensWithProsody, gold: TokensWithProsody) -> SentenceScore:
    """Score one predicted token sequence against the gold one."""
    gold_ph, gold_pr, gold_pos = _split(*gold)
    pred_ph, pred_pr, pred_pos = _split(*pred)
    pred_to_gold = _alignment(gold_ph, pred_ph)
    pred_to_gold[-1] = -1  # symbols before the first phoneme

    symbols: dict[str, Counts] = {}
    for sym in SYMBOLS:
        remaining = Counter(gold_pos[sym])
        c = Counts()
        for j in pred_pos[sym]:
            g = pred_to_gold.get(j)
            if g is not None and remaining[g] > 0:
                remaining[g] -= 1
                c.tp += 1
            else:
                c.fp += 1
        c.fn = sum(remaining.values())
        symbols[sym] = c

    a123_match = a123_total = 0
    for j, g in pred_to_gold.items():
        if j < 0:
            continue
        p, q = pred_pr[j], gold_pr[g]
        if p is None or q is None:
            continue
        a123_total += 1
        a123_match += (p.a1, p.a2, p.a3) == (q.a1, q.a2, q.a3)

    return SentenceScore(
        phoneme_exact=gold_ph == pred_ph,
        edits=_edit_distance(gold_ph, pred_ph),
        gold_len=len(gold_ph),
        symbols=symbols,
        a123_match=a123_match,
        a123_total=a123_total,
    )


def devoice_agreement(pred_tokens: Sequence[str], ojt_tokens: Sequence[str]) -> Counts:
    """Devoicing of aligned vowels in ``pred`` against OpenJTalk (the reference)."""
    pred_raw = [t for t in pred_tokens if t not in _NON_PHONEMES]
    ojt_raw = [t for t in ojt_tokens if t not in _NON_PHONEMES]
    pred_to_ojt = _alignment([_fold(t) for t in ojt_raw], [_fold(t) for t in pred_raw])
    c = Counts()
    for j, g in pred_to_ojt.items():
        if _fold(pred_raw[j]) not in _VOWELS:
            continue
        p, o = pred_raw[j] in _DEVOICED, ojt_raw[g] in _DEVOICED
        if p and o:
            c.tp += 1
        elif p:
            c.fp += 1
        elif o:
            c.fn += 1
    return c


def _counts_dict(c: Counts) -> dict[str, float]:
    return {
        "tp": c.tp,
        "fp": c.fp,
        "fn": c.fn,
        "precision": c.precision,
        "recall": c.recall,
        "f1": c.f1,
    }


def summarize(scores: list[SentenceScore]) -> dict:
    """Aggregate sentence scores into corpus-level rates."""
    n = len(scores)
    edits = sum(s.edits for s in scores)
    gold_len = sum(s.gold_len for s in scores)
    totals = {sym: Counts() for sym in SYMBOLS}
    for s in scores:
        for sym in SYMBOLS:
            totals[sym] += s.symbols.get(sym, Counts())
    a_match = sum(s.a123_match for s in scores)
    a_total = sum(s.a123_total for s in scores)
    return {
        "n": n,
        "phoneme_exact": sum(s.phoneme_exact for s in scores) / n if n else 0.0,
        "per": edits / gold_len if gold_len else 0.0,
        "symbols": {sym: _counts_dict(c) for sym, c in totals.items()},
        "a123": a_match / a_total if a_total else 0.0,
    }
