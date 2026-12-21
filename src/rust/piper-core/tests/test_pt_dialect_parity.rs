//! Portuguese BR / EU dialect parity (`docs/spec/pt-dialect-contract.toml`).
//!
//! Reads `tests/fixtures/g2p/pt_dialect_parity.json`, the tokens the
//! canonical Python `PortuguesePhonemizer` gives for each word under BR and
//! EU. Every runtime has the same test; this one covers piper-core's own
//! port (`piper_plus::phonemize::portuguese`), separate from piper-plus-g2p's.
//! The fixture spells the affricates `tʃ` / `dʒ` in IPA; this crate holds
//! them as one PUA codepoint, which the EU rules must still treat as a
//! consonant (estilo, altitude).

use std::path::Path;

use piper_plus::phonemize::Phonemizer;
use piper_plus::phonemize::portuguese::{EuropeanPortuguesePhonemizer, PortuguesePhonemizer};
use piper_plus_g2p::token_map::token_to_pua;
use serde_json::Value;

fn load_fixture() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .expect("repository root")
        .join("tests/fixtures/g2p/pt_dialect_parity.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("cannot parse {}: {e}", path.display()))
}

/// The fixture's IPA token, as this crate emits it.
fn expected_token(token: &str) -> String {
    if token.chars().count() == 1 {
        return token.to_string();
    }
    token_to_pua(token)
        .unwrap_or_else(|| panic!("multi-codepoint token {token:?} has no PUA mapping"))
        .to_string()
}

fn check(dialect: &str, phonemizer: &dyn Phonemizer) {
    let fixture = load_fixture();
    let mut failures = Vec::new();
    let mut count = 0;
    for case in fixture["test_cases"].as_array().expect("test_cases") {
        let phenomenon = case["phenomenon"].as_str().unwrap();
        for example in case["examples"].as_array().expect("examples") {
            let word = example["word"].as_str().unwrap();
            let want: Vec<String> = example[dialect]
                .as_array()
                .unwrap_or_else(|| panic!("{word}: {dialect}"))
                .iter()
                .map(|t| expected_token(t.as_str().unwrap()))
                .collect();
            let (got, prosody) = phonemizer.phonemize_with_prosody(word).unwrap();
            assert_eq!(got.len(), prosody.len(), "{dialect} {word}: prosody length");
            if got != want {
                failures.push(format!("{phenomenon} / {word}: got {got:?}, want {want:?}"));
            }
            count += 1;
        }
    }
    assert!(count > 0, "fixture has no examples");
    assert!(
        failures.is_empty(),
        "{dialect} drift:\n{}",
        failures.join("\n")
    );
}

#[test]
fn pt_br_matches_fixture() {
    check("br", &PortuguesePhonemizer::new());
}

#[test]
fn pt_eu_matches_fixture() {
    check("eu", &EuropeanPortuguesePhonemizer::new());
}
