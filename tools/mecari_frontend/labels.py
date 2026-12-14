"""Build minimal OpenJTalk-style full-context labels from a Mecari analysis.

The labels carry only what ``piper_plus_g2p.japanese.labels_to_tokens`` reads:
the phoneme (``-ph+``) and ``/A:a1+a2+a3/``. Feeding them through that same
function gives Mecari output exactly the symbol insertion OpenJTalk gets.

Rules (see the plan, Task 3):

* Parts whose ``pron`` starts with ``sil`` are pauses. Pauses at the very start
  or end of the record are dropped (OpenJTalk covers those with ``sil``);
  consecutive pauses collapse into one ``pau``. A pause always ends the
  current accent phrase. ``∅`` parts have no pronunciation and are skipped.
* A part with ``has_accent and phrase_start`` starts a new accent phrase.
* The nucleus k of a phrase is the first mora marked by a part's
  ``accent_type`` (1-based within that part); a phrase without one gets
  k = N (OpenJTalk's convention for flat phrases).
* Mora i (1-based) of an N-mora phrase: a1 = i - k, a2 = i, a3 = N - i + 1.
* ``devoice="rules"`` uppercases the vowel of a high-vowel mora with a
  voiceless onset when (a) the next mora in the same pause group starts with a
  voiceless consonant, or (b) it is す after で/ま right before a pause or the
  end; never on a real accent nucleus or right after a devoiced mora.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .kana import mora_phonemes, split_moras


__all__ = ["mecari_record_to_labels"]

_SIL = "xx^xx-sil+xx=xx/A:xx+xx+xx/"
_PAU = "xx^xx-pau+xx=xx/A:xx+xx+xx/"
_EMPTY_PRON = "∅"
_VOWELS = ("a", "i", "u", "e", "o")
_VOICELESS = frozenset(
    ("k", "ky", "s", "sh", "t", "ch", "ts", "h", "hy", "f", "p", "py")
)


@dataclass
class _Mora:
    phonemes: tuple[str, ...]
    phrase: int  # index into phrases
    nucleus: bool = False  # real accent nucleus (not the flat k = N stand-in)
    devoiced: bool = False


# Punctuation that Mecari sometimes gives an empty (``∅``) pron instead of a
# ``sil`` part; JSUT's hand labels put a pause there (277 of 278 sentences).
_PAUSE_PUNCT = frozenset("、。，．,.！？!?")


def _iter_parts(record: dict):
    for tok in record.get("tokens", []):
        surface = tok.get("surface", "")
        for part in tok.get("parts", []):
            yield surface, part


def _build(record: dict) -> list[_Mora | None]:
    """Moras in order, with ``None`` for (internal) pauses."""
    seq: list[_Mora | None] = []
    phrase_len: list[int] = []
    phrase_has_nucleus: list[bool] = []
    pause_pending = False

    for surface, part in _iter_parts(record):
        pron = part.get("pron", "")
        if pron.startswith("sil"):
            pause_pending = True
            continue
        if not pron or pron == _EMPTY_PRON:
            if surface and set(surface) <= _PAUSE_PUNCT:
                pause_pending = True
            continue
        moras = split_moras(pron)
        if not moras:
            continue

        new_phrase = (
            not phrase_len
            or pause_pending
            or (part.get("has_accent") and part.get("phrase_start"))
        )
        if pause_pending and seq:
            seq.append(None)
        pause_pending = False
        if new_phrase:
            phrase_len.append(0)
            phrase_has_nucleus.append(False)
        ph_idx = len(phrase_len) - 1

        k = part.get("accent_type", 0) if part.get("has_accent") else 0
        for j, mora in enumerate(moras):
            if mora == "ー":
                prev = next((m for m in reversed(seq) if m is not None), None)
                if prev is not None and prev.phonemes == ("cl",):
                    continue  # っー: nothing to lengthen
                if prev is not None and prev.phonemes == ("N",):
                    phonemes = ("N",)
                elif prev is None or prev.phonemes[-1].lower() not in _VOWELS:
                    raise ValueError(
                        f"long vowel mark without a preceding vowel in {pron!r}"
                    )
                else:
                    phonemes = (prev.phonemes[-1].lower(),)
            else:
                (phonemes,) = mora_phonemes([mora])
            is_nucleus = (
                0 < k <= len(moras) and j == k - 1 and not phrase_has_nucleus[ph_idx]
            )
            if is_nucleus:
                phrase_has_nucleus[ph_idx] = True
            seq.append(_Mora(phonemes, ph_idx, nucleus=is_nucleus))
            phrase_len[ph_idx] += 1

    while seq and seq[-1] is None:
        seq.pop()
    return seq


def _devoice(seq: list[_Mora | None]) -> None:
    for i, m in enumerate(seq):
        if m is None or len(m.phonemes) != 2:
            continue
        cons, vowel = m.phonemes
        if cons not in _VOICELESS or vowel not in ("i", "u") or m.nucleus:
            continue
        prev = seq[i - 1] if i > 0 else None
        if prev is not None and prev.devoiced:
            continue
        nxt = seq[i + 1] if i + 1 < len(seq) else None
        rule_a = nxt is not None and nxt.phonemes[0] in _VOICELESS
        rule_b = (
            m.phonemes == ("s", "u")
            and nxt is None
            and prev is not None
            and prev.phonemes in (("d", "e"), ("m", "a"))
        )
        if rule_a or rule_b:
            m.devoiced = True
            m.phonemes = (cons, vowel.upper())


def mecari_record_to_labels(
    record: dict, devoice: Literal["none", "rules"] = "none"
) -> list[str]:
    """Render a Mecari analysis record as labels for ``labels_to_tokens``.

    ``record`` has the shape written by ``mecari-eval/node/mecari_run.js``:
    ``{"tokens": [{"surface", "is_semiotic", "parts": [{"pron", "has_accent",
    "phrase_start", "accent_type"}]}]}``. Returns ``[]`` when there is no
    pronounceable mora.
    """
    if devoice not in ("none", "rules"):
        raise ValueError(f"devoice must be 'none' or 'rules', not {devoice!r}")
    seq = _build(record)
    if not seq:
        return []
    if devoice == "rules":
        _devoice(seq)

    sizes: dict[int, int] = {}
    nucleus_at: dict[int, int] = {}
    for m in seq:
        if m is None:
            continue
        sizes[m.phrase] = sizes.get(m.phrase, 0) + 1
        if m.nucleus:
            nucleus_at[m.phrase] = sizes[m.phrase]

    labels = [_SIL]
    pos: dict[int, int] = {}
    for m in seq:
        if m is None:
            labels.append(_PAU)
            continue
        n = sizes[m.phrase]
        i = pos[m.phrase] = pos.get(m.phrase, 0) + 1
        k = nucleus_at.get(m.phrase, n)
        a1, a2, a3 = i - k, i, n - i + 1
        for ph in m.phonemes:
            labels.append(f"xx^xx-{ph}+xx=xx/A:{a1}+{a2}+{a3}/")
    labels.append(_SIL)
    return labels
