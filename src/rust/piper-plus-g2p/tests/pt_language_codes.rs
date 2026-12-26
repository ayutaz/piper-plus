//! Portuguese language codes through the multilingual entry
//! (`docs/spec/pt-dialect-contract.toml` `[language_codes]`, Issue #1399).
//!
//! `pt` / `pt-BR` / `pt-br` must reach the Brazilian phonemizer and
//! `pt-PT` / `pt-pt` the European one when the caller names the language
//! (`MultilingualPhonemizer::phonemize_with_language`, which piper-core's
//! `PiperVoice` and piper-wasm's `WasmPhonemizer` call). The expected tokens
//! come from `tests/fixtures/g2p/pt_dialect_parity.json`, the same fixture
//! `pt_dialect_parity.rs` reads; `tʃ` / `dʒ` are written there in IPA and
//! held here as one PUA codepoint.

#![cfg(all(feature = "portuguese", feature = "spanish"))]

use std::collections::HashMap;
use std::path::Path;

use piper_plus_g2p::Phonemizer;
use piper_plus_g2p::language_code::{
    PORTUGUESE_CODES, language_id_key, phonemizer_language, register_portuguese_dialects, specified,
};
use piper_plus_g2p::multilingual::MultilingualPhonemizer;
use piper_plus_g2p::portuguese::PortuguesePhonemizer;
use piper_plus_g2p::spanish::SpanishPhonemizer;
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

/// A model-like phonemizer: the languages of a `language_id_map` with `es`
/// first, so Latin text that is not routed to Portuguese reads as Spanish.
fn model_phonemizer() -> MultilingualPhonemizer {
    let mut languages = vec!["es".to_string(), "pt".to_string()];
    let mut phonemizers: HashMap<String, Box<dyn Phonemizer>> = HashMap::new();
    phonemizers.insert("es".into(), Box::new(SpanishPhonemizer::new()));
    phonemizers.insert("pt".into(), Box::new(PortuguesePhonemizer::new()));
    register_portuguese_dialects(&mut languages, &mut phonemizers);
    MultilingualPhonemizer::new(languages, "es".into(), phonemizers)
}

fn dialect_of(code: &str) -> &'static str {
    match code {
        "pt" | "pt-BR" | "pt-br" => "br",
        "pt-PT" | "pt-pt" => "eu",
        other => panic!("not a Portuguese code: {other}"),
    }
}

#[test]
fn the_five_codes_are_the_contract_codes() {
    assert_eq!(PORTUGUESE_CODES, ["pt", "pt-BR", "pt-br", "pt-PT", "pt-pt"]);
}

#[test]
fn every_portuguese_code_reads_its_dialect_from_the_fixture() {
    let fixture = load_fixture();
    let phonemizer = model_phonemizer();
    let mut failures = Vec::new();
    let mut count = 0;
    for code in PORTUGUESE_CODES {
        let dialect = dialect_of(code);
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
                let (got, prosody) = phonemizer.phonemize_with_language(word, code).unwrap();
                assert_eq!(got.len(), prosody.len(), "{code} {word}: prosody length");
                if got != want {
                    failures.push(format!(
                        "{code} {phenomenon} / {word}: got {got:?}, want {want:?}"
                    ));
                }
                count += 1;
            }
        }
    }
    assert!(count > 0, "fixture has no examples");
    assert!(failures.is_empty(), "drift:\n{}", failures.join("\n"));
}

#[test]
fn every_portuguese_code_uses_the_pt_language_id() {
    for code in PORTUGUESE_CODES {
        assert_eq!(language_id_key(code), "pt", "{code}");
    }
    assert_eq!(language_id_key("es"), "es");
}

#[test]
fn only_the_contract_spellings_select_a_dialect() {
    assert_eq!(phonemizer_language("pt"), "pt");
    assert_eq!(phonemizer_language("pt-BR"), "pt");
    assert_eq!(phonemizer_language("pt-br"), "pt");
    assert_eq!(phonemizer_language("pt-PT"), "pt-PT");
    assert_eq!(phonemizer_language("pt-pt"), "pt-PT");
    // Other spellings are not in the contract and pass through unchanged,
    // so a language_id_map lookup rejects them.
    for other in ["PT-pt", "PT", "pt_PT", "pt-Pt"] {
        assert_eq!(phonemizer_language(other), other);
        assert_eq!(language_id_key(other), other);
    }
}

#[test]
fn registering_dialects_needs_pt_in_the_model() {
    let mut languages = vec!["es".to_string()];
    let mut phonemizers: HashMap<String, Box<dyn Phonemizer>> = HashMap::new();
    phonemizers.insert("es".into(), Box::new(SpanishPhonemizer::new()));
    register_portuguese_dialects(&mut languages, &mut phonemizers);
    assert_eq!(languages, ["es"]);
    assert!(!phonemizers.contains_key("pt-PT"));
}

/// An empty code is no code: the caller asked for auto-detection
/// (Issue #1399 rule 8).
#[test]
fn an_empty_code_is_no_code() {
    assert_eq!(specified(Some("")), None);
    assert_eq!(specified(None), None);
    assert_eq!(specified(Some("pt-PT")), Some("pt-PT"));
}
