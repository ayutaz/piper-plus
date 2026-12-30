"""Stress (A2) placement on Portuguese diphthongs and hiatuses.

The expected values come from Portuguese syllabification and stress rules,
not from the implementation output:

* A falling diphthong (vowel + unstressed ``i``/``u``, and the nasal
  ``ãe``/``ão``/``õe``) is one syllable whose nucleus is the first vowel,
  so the stress mark goes on the first vowel: ``mais`` -> m **a** i s,
  ``muito`` -> m **u** i t u.
* ``iu``/``ui`` are falling diphthongs too (``partiu`` -> stress on ``i``,
  ``fui`` -> stress on ``u``); in ``caiu`` the ``i`` starts the ``iu``
  diphthong and is in hiatus with the ``a`` before it.
* ``i``/``u`` stay in hiatus (their own syllable) when written with an
  accent (``país``, ``saída``, ``ruído``), before ``nh`` (``rainha``),
  before a nasal coda (``ainda``, ``ruim``) and before an ``l``/``r``/``z``
  coda (``Raul``, ``cair``, ``juiz``).
* An acute or circumflex accent marks the stress even when a later
  syllable carries a tilde (``órgão``).
* Rising sequences (``i``/``u`` + vowel, e.g. ``dia``) are two syllables
  and are not merged.

The phoneme lists are the rule-derived pronunciations; they also pin that
moving the stress mark does not change the phonemes.
"""

import pytest

from piper_plus_g2p.portuguese import Dialect, PortuguesePhonemizer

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


def _stress_positions(prosody):
    return [i for i, info in enumerate(prosody) if info is not None and info.a2 == 2]


@pytest.mark.parametrize(
    ("word", "phonemes", "stress"), BR_CASES, ids=[c[0] for c in BR_CASES]
)
def test_br_stress_on_syllable_nucleus(word, phonemes, stress):
    tokens, prosody = PortuguesePhonemizer().phonemize_with_prosody(word)
    assert tokens == phonemes
    assert _stress_positions(prosody) == [stress], (
        f"{word!r}: A2=2 on {[tokens[i] for i in _stress_positions(prosody)]}, "
        f"expected on {tokens[stress]!r} at {stress}"
    )


# (word, EU phonemes, index of the phoneme that carries A2=2)
EU_CASES = [
    ("mais", ["m", "a", "i", "ʃ"], 1),
    ("teu", ["t", "e", "u"], 1),
    ("noite", ["n", "o", "i", "t", "ɨ"], 1),
    ("cantei", ["k", "ã", "t", "e", "i"], 3),
    ("pão", ["p", "ã", "u"], 1),
    ("país", ["p", "a", "i", "ʃ"], 2),
]


@pytest.mark.parametrize(
    ("word", "phonemes", "stress"), EU_CASES, ids=[c[0] for c in EU_CASES]
)
def test_eu_stress_on_syllable_nucleus(word, phonemes, stress):
    tokens, prosody = PortuguesePhonemizer(dialect=Dialect.EU).phonemize_with_prosody(
        word
    )
    assert tokens == phonemes
    assert _stress_positions(prosody) == [stress]


def test_stress_per_word_in_phrase():
    tokens, prosody = PortuguesePhonemizer().phonemize_with_prosody(
        "Meu pai, mais muito."
    )
    assert tokens == [
        "m", "e", "u", " ",
        "p", "a", "i", ",", " ",
        "m", "a", "i", "s", " ",
        "m", "u", "i", "t", "u", ".",
    ]  # fmt: skip
    assert _stress_positions(prosody) == [1, 5, 10, 15]
