//! Stress (A2) placement on Portuguese diphthongs and hiatuses.
//!
//! The word list and the expected values are those of the canonical Python
//! test `src/python/g2p/tests/test_portuguese_diphthong_stress.py`, which
//! takes them from Portuguese syllabification and stress rules:
//!
//! * A falling diphthong (vowel + unstressed `i`/`u`, and the nasal
//!   `ãe`/`ão`/`õe`) is one syllable whose nucleus is the first vowel, so
//!   the stress mark goes on the first vowel (`mais`, `muito`, `partiu`).
//! * `i`/`u` stay in hiatus when accented (`país`), before `nh` (`rainha`),
//!   before a nasal coda (`ainda`, `ruim`), before an `l`/`r`/`z` coda
//!   (`Raul`, `cair`, `juiz`) and before the other high vowel (`caiu`).
//! * An acute or circumflex accent wins over a later tilde (`órgão`).
//!
//! The phoneme lists also pin that moving the stress mark does not change
//! the phonemes. This file covers piper-core's own port
//! (`piper_plus::phonemize::portuguese`); the same list is in piper-plus-g2p's
//! `tests/pt_diphthong_stress.rs`.

use piper_plus::phonemize::Phonemizer;
use piper_plus::phonemize::portuguese::{EuropeanPortuguesePhonemizer, PortuguesePhonemizer};
use piper_plus_g2p::token_map::token_to_pua;

/// (word, BR phonemes, index of the phoneme that carries A2=2)
const BR_CASES: &[(&str, &[&str], usize)] = &[
    // falling oral diphthongs, oxytone by the default rule
    ("mais", &["m", "a", "i", "s"], 1),
    ("pai", &["p", "a", "i"], 1),
    ("teu", &["t", "e", "u"], 1),
    ("meu", &["m", "e", "u"], 1),
    ("sei", &["s", "e", "i"], 1),
    ("foi", &["f", "o", "i"], 1),
    ("dois", &["d", "o", "i", "s"], 1),
    ("fui", &["f", "u", "i"], 1),
    ("viu", &["v", "i", "u"], 1),
    ("azuis", &["a", "z", "u", "i", "s"], 2),
    ("quais", &["k", "w", "a", "i", "s"], 2),
    ("cantei", &["k", "ã", "t", "e", "i"], 3),
    ("partiu", &["p", "a", "ʁ", "tʃ", "i", "u"], 4),
    ("falou", &["f", "a", "l", "o"], 3),
    // falling diphthong in the penultimate (paroxytone) syllable
    ("muito", &["m", "u", "i", "t", "u"], 1),
    ("noite", &["n", "o", "i", "tʃ", "i"], 1),
    ("coisa", &["k", "o", "i", "z", "a"], 1),
    ("queijo", &["k", "e", "i", "ʒ", "u"], 1),
    ("praia", &["p", "ʁ", "a", "i", "a"], 2),
    ("saia", &["s", "a", "i", "a"], 1),
    ("ideia", &["i", "d", "e", "i", "a"], 2),
    ("Europa", &["e", "u", "ɾ", "o", "p", "a"], 3),
    // accented first vowel of a falling diphthong
    ("céu", &["s", "ɛ", "u"], 1),
    ("chapéu", &["ʃ", "a", "p", "ɛ", "u"], 3),
    ("herói", &["e", "ɾ", "ɔ", "i"], 2),
    // nasal diphthongs
    ("mãe", &["m", "ã", "i"], 1),
    ("pão", &["p", "ã", "u"], 1),
    ("põe", &["p", "õ", "i"], 1),
    ("órgão", &["ɔ", "ʁ", "ɡ", "ã", "u"], 0),
    // hiatus: accented i/u
    ("país", &["p", "a", "i", "s"], 2),
    ("saída", &["s", "a", "i", "d", "a"], 2),
    ("ruído", &["ʁ", "u", "i", "d", "u"], 2),
    // hiatus without an accent mark
    ("caiu", &["k", "a", "i", "u"], 2),
    ("rainha", &["ʁ", "a", "i", "ɲ", "a"], 2),
    ("ainda", &["a", "ĩ", "d", "a"], 1),
    ("ruim", &["ʁ", "u", "ĩ"], 2),
    ("Raul", &["ʁ", "a", "u", "w"], 2),
    ("cair", &["k", "a", "i", "ʁ"], 2),
    ("juiz", &["ʒ", "u", "i", "z"], 2),
    // rising sequence: two syllables
    ("dia", &["dʒ", "i", "a"], 1),
];

/// (word, EU phonemes, index of the phoneme that carries A2=2)
const EU_CASES: &[(&str, &[&str], usize)] = &[
    ("mais", &["m", "a", "i", "ʃ"], 1),
    ("teu", &["t", "e", "u"], 1),
    ("noite", &["n", "o", "i", "t", "ɨ"], 1),
    ("cantei", &["k", "ã", "t", "e", "i"], 3),
    ("pão", &["p", "ã", "u"], 1),
    ("país", &["p", "a", "i", "ʃ"], 2),
];

/// The IPA token as this crate emits it (`tʃ` / `dʒ` are one PUA codepoint).
fn crate_token(token: &str) -> String {
    if token.chars().count() == 1 {
        return token.to_string();
    }
    token_to_pua(token)
        .unwrap_or_else(|| panic!("multi-codepoint token {token:?} has no PUA mapping"))
        .to_string()
}

fn check(phonemizer: &dyn Phonemizer, cases: &[(&str, &[&str], usize)]) {
    let mut failures = Vec::new();
    for &(word, phonemes, stress) in cases {
        let (tokens, prosody) = phonemizer
            .phonemize_with_prosody(word)
            .unwrap_or_else(|e| panic!("{word:?}: {e}"));
        let expected: Vec<String> = phonemes.iter().map(|t| crate_token(t)).collect();
        let stressed: Vec<usize> = prosody
            .iter()
            .enumerate()
            .filter(|(_, p)| p.is_some_and(|info| info.a2 == 2))
            .map(|(i, _)| i)
            .collect();
        if tokens != expected || stressed != [stress] {
            failures.push(format!(
                "{word:?}: tokens {tokens:?} A2=2 at {stressed:?}, \
                 expected tokens {expected:?} A2=2 at [{stress}]"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} words differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn br_stress_on_syllable_nucleus() {
    check(&PortuguesePhonemizer::new(), BR_CASES);
}

#[test]
fn eu_stress_on_syllable_nucleus() {
    check(&EuropeanPortuguesePhonemizer::new(), EU_CASES);
}

#[test]
fn stress_per_word_in_phrase() {
    let (tokens, prosody) = PortuguesePhonemizer::new()
        .phonemize_with_prosody("Meu pai, mais muito.")
        .unwrap();
    let expected: Vec<String> = [
        "m", "e", "u", " ", "p", "a", "i", ",", " ", "m", "a", "i", "s", " ", "m", "u", "i", "t",
        "u", ".",
    ]
    .iter()
    .map(|t| t.to_string())
    .collect();
    assert_eq!(tokens, expected);
    let stressed: Vec<usize> = prosody
        .iter()
        .enumerate()
        .filter(|(_, p)| p.is_some_and(|info| info.a2 == 2))
        .map(|(i, _)| i)
        .collect();
    assert_eq!(stressed, [1, 5, 10, 15]);
}
