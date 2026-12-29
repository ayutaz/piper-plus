//! `PiperEncoder::encode_ipa` with a phoneme-alias model map
//! (`docs/spec/phoneme-alias-contract.toml` `[encoding]`).
//!
//! An alias key is an ordinary `phoneme_id_map` key with its canonical key's
//! ids, so the comma (alias of `_`) is the PAD id. The training layout puts
//! no extra PAD after an id that is itself PAD, so `b,` is `b, PAD, PAD`, not
//! three PADs. Every `token_cases` entry of
//! `tests/fixtures/phoneme_aliases/cases.json` (generated from the training
//! side), written as one IPA string, encodes to the fixture's ids with the
//! fixture's `phoneme_id_map`.
//!
//! ```sh
//! cargo test -p piper-plus-g2p --test test_phoneme_alias_encode
//! ```

use std::path::PathBuf;

use piper_plus_g2p::{PhonemeIdMap, PiperEncoder, UnknownTokenMode};
use serde_json::Value;

fn fixture() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../tests/fixtures/phoneme_aliases/cases.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&text).expect("fixture parses")
}

#[test]
fn encode_ipa_token_cases_follow_the_training_layout() {
    let doc = fixture();
    let map: PhonemeIdMap =
        serde_json::from_value(doc["phoneme_id_map"].clone()).expect("phoneme_id_map");
    let encoder = PiperEncoder::new(map, UnknownTokenMode::Strict).expect("encoder");
    let cases = doc["token_cases"].as_array().expect("token_cases");
    assert!(!cases.is_empty());
    let mut failures = Vec::new();
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let ipa: String = case["tokens"]
            .as_array()
            .expect("tokens")
            .iter()
            .map(|t| t.as_str().expect("token"))
            .collect();
        let expected: Vec<i64> = serde_json::from_value(case["phoneme_ids"].clone()).unwrap();
        match encoder.encode_ipa(&ipa) {
            Ok(ids) if ids == expected => {}
            Ok(ids) => failures.push(format!(
                "{name} {ipa:?}: expected {expected:?}\n  actual   {ids:?}"
            )),
            Err(e) => failures.push(format!("{name} {ipa:?}: error {e}")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
