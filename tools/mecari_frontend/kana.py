"""Kana -> OpenJTalk phoneme conversion for Mecari pronunciations.

Mecari's ``prons`` models output hiragana with ``ー`` for long vowels. This
module splits that into moras and maps each mora to the phonemes OpenJTalk
would emit (lowercase: devoicing is decided later, in ``labels.py``). Every
table entry is checked against ``pyopenjtalk.g2p`` in ``tests/test_kana.py``.
"""

from __future__ import annotations


__all__ = ["MORA_TABLE", "mora_phonemes", "split_moras", "to_hiragana"]

_TABLE: dict[str, tuple[str, ...]] = {}


def _add(kana: str, *phonemes: str) -> None:
    _TABLE[kana] = tuple(phonemes)


for _kana, _v in zip("あいうえお", "aiueo", strict=True):
    _add(_kana, _v)
for _c, _row in {
    "k": "かきくけこ",
    "g": "がぎぐげご",
    "n": "なにぬねの",
    "b": "ばびぶべぼ",
    "p": "ぱぴぷぺぽ",
    "m": "まみむめも",
    "r": "らりるれろ",
}.items():
    for _kana, _v in zip(_row, "aiueo", strict=True):
        _add(_kana, _c, _v)
for _kana, _ph in {
    "さ": ("s", "a"), "し": ("sh", "i"), "す": ("s", "u"), "せ": ("s", "e"), "そ": ("s", "o"),
    "ざ": ("z", "a"), "じ": ("j", "i"), "ず": ("z", "u"), "ぜ": ("z", "e"), "ぞ": ("z", "o"),
    "た": ("t", "a"), "ち": ("ch", "i"), "つ": ("ts", "u"), "て": ("t", "e"), "と": ("t", "o"),
    "だ": ("d", "a"), "ぢ": ("j", "i"), "づ": ("z", "u"), "で": ("d", "e"), "ど": ("d", "o"),
    "は": ("h", "a"), "ひ": ("h", "i"), "ふ": ("f", "u"), "へ": ("h", "e"), "ほ": ("h", "o"),
    "や": ("y", "a"), "ゆ": ("y", "u"), "よ": ("y", "o"),
    "わ": ("w", "a"), "を": ("o",), "ん": ("N",), "っ": ("cl",), "ゔ": ("v", "u"),
    # small kana standing alone (e.g. after a mora they cannot combine with)
    "ぁ": ("a",), "ぃ": ("i",), "ぅ": ("u",), "ぇ": ("e",), "ぉ": ("o",),
    "ゃ": ("y", "a"), "ゅ": ("y", "u"), "ょ": ("y", "o"), "ゎ": ("w", "a"),
}.items():  # fmt: skip
    _add(_kana, *_ph)

# Palatalised (yoon) moras: <i-row kana> + ゃゅょ
for _base, _c in {
    "き": "ky", "ぎ": "gy", "に": "ny", "ひ": "hy", "び": "by", "ぴ": "py",
    "み": "my", "り": "ry", "し": "sh", "じ": "j", "ち": "ch", "ぢ": "j",
}.items():  # fmt: skip
    for _small, _v in zip("ゃゅょ", "auo", strict=True):
        _add(_base + _small, _c, _v)
    if _c in ("sh", "j", "ch"):
        _add(_base + "ぇ", _c, "e")

# Loanword moras
for _kana, _ph in {
    "いぇ": ("y", "e"),
    "うぃ": ("w", "i"), "うぇ": ("w", "e"), "うぉ": ("w", "o"),
    "ゔぁ": ("v", "a"), "ゔぃ": ("v", "i"), "ゔぇ": ("v", "e"), "ゔぉ": ("v", "o"),
    "てぃ": ("t", "i"), "でぃ": ("d", "i"), "とぅ": ("t", "u"), "どぅ": ("d", "u"),
    "てゅ": ("ty", "u"), "でゅ": ("dy", "u"),
    "ふぁ": ("f", "a"), "ふぃ": ("f", "i"), "ふぇ": ("f", "e"), "ふぉ": ("f", "o"),
    "つぁ": ("ts", "a"), "つぃ": ("ts", "i"), "つぇ": ("ts", "e"), "つぉ": ("ts", "o"),
    "くぁ": ("kw", "a"), "ぐぁ": ("gw", "a"),
    "すぃ": ("s", "i"), "ずぃ": ("z", "i"),
}.items():  # fmt: skip
    _add(_kana, *_ph)

MORA_TABLE: dict[str, tuple[str, ...]] = dict(_TABLE)

_SMALL = set("ぁぃぅぇぉゃゅょゎ")
_LONG = "ー"


def to_hiragana(text: str) -> str:
    """Fold katakana (ァ..ヶ) to hiragana; other characters are kept."""
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in text)


def split_moras(kana: str) -> list[str]:
    """Split kana into moras.

    A small kana joins the preceding mora only when the combination is a known
    mora (``きょ``, ``てぃ`` ...); otherwise it stands alone (``がぁ`` -> ``が``,
    ``ぁ``), as OpenJTalk reads it.
    """
    moras: list[str] = []
    for ch in to_hiragana(kana):
        if ch in _SMALL and moras and moras[-1] + ch in MORA_TABLE:
            moras[-1] += ch
        else:
            moras.append(ch)
    return moras


def mora_phonemes(moras: list[str]) -> list[tuple[str, ...]]:
    """Map moras to OpenJTalk phonemes (``ー`` repeats the previous vowel)."""
    out: list[tuple[str, ...]] = []
    for i, mora in enumerate(moras):
        if mora == _LONG:
            prev = out[-1] if out else ()
            if prev == ("N",):
                out.append(("N",))
                continue
            if prev == ("cl",):
                continue
            if not prev or prev[-1] not in ("a", "i", "u", "e", "o"):
                raise ValueError(
                    f"long vowel mark without a preceding vowel at {i} in {''.join(moras)!r}"
                )
            out.append((prev[-1],))
            continue
        phonemes = MORA_TABLE.get(mora)
        if phonemes is None:
            raise ValueError(f"unknown mora {mora!r} in {''.join(moras)!r}")
        out.append(phonemes)
    return out
