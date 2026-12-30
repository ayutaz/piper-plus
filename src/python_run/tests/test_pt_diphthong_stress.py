"""Stress (A2) placement on Portuguese diphthongs and hiatuses (runtime).

The word list and the expected values are those of the training-side test
``src/python/g2p/tests/test_portuguese_diphthong_stress.py``, which derives
them from Portuguese syllabification and stress rules (not from an
implementation output):

* a falling diphthong (vowel + unstressed ``i``/``u``, and the nasal
  ``ãe``/``ão``/``õe``) is one syllable whose nucleus is the first vowel;
* ``i``/``u`` stay in hiatus when accented, before ``nh``, before a nasal
  coda, before an ``l``/``r``/``z`` coda and before the other high vowel;
* an acute or circumflex accent wins over a later tilde (``órgão``);
* rising sequences (``dia``) are two syllables.

The words go through the language-code entry the multilingual phonemizer
uses (``_get_phonemize_with_prosody_func``) for every BR / EU code, so the
test covers the path ``PiperVoice`` takes from text to ``prosody_features``.
The phoneme lists also pin that moving the stress mark does not change the
phonemes.
"""

from __future__ import annotations

import pytest

from piper_plus.phonemize.multilingual import _get_phonemize_with_prosody_func
from piper_plus.phonemize.token_mapper import map_sequence


pytestmark = pytest.mark.unit

# (word, BR phonemes, index of the phoneme that carries A2=2)
BR_CASES = [
    # falling oral diphthongs, oxytone by the default rule
    ("mais", ["m", "a", "i", "s"], 1),
    ("pai", ["p", "a", "i"], 1),
    ("teu", ["t", "e", "u"], 1),
    ("meu", ["m", "e", "u"], 1),
    ("sei", ["s", "e", "i"], 1),
    ("foi", ["f", "o", "i"], 1),
    ("dois", ["d", "o", "i", "s"], 1),
    ("fui", ["f", "u", "i"], 1),
    ("viu", ["v", "i", "u"], 1),
    ("azuis", ["a", "z", "u", "i", "s"], 2),
    ("quais", ["k", "w", "a", "i", "s"], 2),
    ("cantei", ["k", "ã", "t", "e", "i"], 3),
    ("partiu", ["p", "a", "ʁ", "tʃ", "i", "u"], 4),
    ("falou", ["f", "a", "l", "o"], 3),
    # falling diphthong in the penultimate (paroxytone) syllable
    ("muito", ["m", "u", "i", "t", "u"], 1),
    ("noite", ["n", "o", "i", "tʃ", "i"], 1),
    ("coisa", ["k", "o", "i", "z", "a"], 1),
    ("queijo", ["k", "e", "i", "ʒ", "u"], 1),
    ("praia", ["p", "ʁ", "a", "i", "a"], 2),
    ("saia", ["s", "a", "i", "a"], 1),
    ("ideia", ["i", "d", "e", "i", "a"], 2),
    ("Europa", ["e", "u", "ɾ", "o", "p", "a"], 3),
    # accented first vowel of a falling diphthong
    ("céu", ["s", "ɛ", "u"], 1),
    ("chapéu", ["ʃ", "a", "p", "ɛ", "u"], 3),
    ("herói", ["e", "ɾ", "ɔ", "i"], 2),
    # nasal diphthongs
    ("mãe", ["m", "ã", "i"], 1),
    ("pão", ["p", "ã", "u"], 1),
    ("põe", ["p", "õ", "i"], 1),
    ("órgão", ["ɔ", "ʁ", "ɡ", "ã", "u"], 0),
    # hiatus: accented i/u
    ("país", ["p", "a", "i", "s"], 2),
    ("saída", ["s", "a", "i", "d", "a"], 2),
    ("ruído", ["ʁ", "u", "i", "d", "u"], 2),
    # hiatus without an accent mark
    ("caiu", ["k", "a", "i", "u"], 2),
    ("rainha", ["ʁ", "a", "i", "ɲ", "a"], 2),
    ("ainda", ["a", "ĩ", "d", "a"], 1),
    ("ruim", ["ʁ", "u", "ĩ"], 2),
    ("Raul", ["ʁ", "a", "u", "w"], 2),
    ("cair", ["k", "a", "i", "ʁ"], 2),
    ("juiz", ["ʒ", "u", "i", "z"], 2),
    # rising sequence: two syllables
    ("dia", ["dʒ", "i", "a"], 1),
]

# (word, EU phonemes, index of the phoneme that carries A2=2)
EU_CASES = [
    ("mais", ["m", "a", "i", "ʃ"], 1),
    ("teu", ["t", "e", "u"], 1),
    ("noite", ["n", "o", "i", "t", "ɨ"], 1),
    ("cantei", ["k", "ã", "t", "e", "i"], 3),
    ("pão", ["p", "ã", "u"], 1),
    ("país", ["p", "a", "i", "ʃ"], 2),
]

BR_CODES = ["pt", "pt-BR", "pt-br"]
EU_CODES = ["pt-PT", "pt-pt"]


def _phonemize(code: str, text: str):
    """Tokens and rows without the ``^`` / ``$`` of the runtime G2P."""
    tokens, rows = _get_phonemize_with_prosody_func(code)(text)
    assert tokens[0] == "^" and tokens[-1] == "$"
    assert rows[0] is None and rows[-1] is None
    return tokens[1:-1], rows[1:-1]


def _stress_positions(rows) -> list[int]:
    return [i for i, row in enumerate(rows) if row is not None and row[1] == 2]


@pytest.mark.parametrize("code", BR_CODES)
@pytest.mark.parametrize(
    ("word", "phonemes", "stress"), BR_CASES, ids=[c[0] for c in BR_CASES]
)
def test_br_stress_on_syllable_nucleus(code, word, phonemes, stress):
    tokens, rows = _phonemize(code, word)
    assert tokens == map_sequence(phonemes)
    assert _stress_positions(rows) == [stress], (
        f"{code} {word!r}: A2=2 on "
        f"{[tokens[i] for i in _stress_positions(rows)]}, "
        f"expected on {tokens[stress]!r} at {stress}"
    )


@pytest.mark.parametrize("code", EU_CODES)
@pytest.mark.parametrize(
    ("word", "phonemes", "stress"), EU_CASES, ids=[c[0] for c in EU_CASES]
)
def test_eu_stress_on_syllable_nucleus(code, word, phonemes, stress):
    tokens, rows = _phonemize(code, word)
    assert tokens == map_sequence(phonemes)
    assert _stress_positions(rows) == [stress]


def test_stress_per_word_in_phrase():
    tokens, rows = _phonemize("pt", "Meu pai, mais muito.")
    assert tokens == [
        "m", "e", "u", " ",
        "p", "a", "i", ",", " ",
        "m", "a", "i", "s", " ",
        "m", "u", "i", "t", "u", ".",
    ]  # fmt: skip
    assert _stress_positions(rows) == [1, 5, 10, 15]
