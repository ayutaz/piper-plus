#![cfg(feature = "onnx")]
//! piper-core's text path writes the phoneme IDs the training side writes
//! (Issue #1066).
//!
//! `tests/fixtures/g2p/encode_training_layout.json` gives phoneme tokens (BOS /
//! EOS stripped, as a phonemizer returns them) and the IDs the canonical
//! training encoder, `_post_process_ids` in
//! `src/python/piper_train/tools/prepare_multilingual_dataset.py`, writes for
//! them: `BOS, PAD, (id, PAD)..., EOS`, no extra PAD after an id that is itself
//! PAD (the pause `_`), and a token missing from the map dropped with no PAD.
//!
//! Each case goes through `tokens_to_ids_and_prosody`, the part of
//! `text_to_ids_and_prosody` (the path `PiperVoice::synthesize_with_params`
//! and `PiperVoice::phonemize_to_ids` use) after phonemization, with the
//! phonemizer `PiperVoice::create_phonemizer` builds for the fixture's config.
//! The Rust phonemizers return a multi-character token (`N_n`, `tone2`, `aʊ`,
//! ...) as its PUA codepoint, so the fixture's tokens are mapped with
//! `token_to_pua` first, as `map_token` does on the training side. No ONNX
//! model is loaded.
//!
//! Run: cargo test -p piper-plus --features onnx --test test_encode_training_layout
//!
//! `src/rust/piper-plus-g2p/tests/encode_training_layout.rs` checks the same
//! fixture against `PiperEncoder`.

use std::path::PathBuf;

use piper_plus::phonemize::ProsodyInfo;
use piper_plus::{PiperVoice, VoiceConfig, tokens_to_ids_and_prosody};
use piper_plus_g2p::token_map::token_to_pua;
use serde_json::Value;

const FIXTURE: &str = "tests/fixtures/g2p/encode_training_layout.json";

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn load_json(relative: &str) -> Value {
    let path = repo_root().join(relative);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("cannot parse {}: {e}", path.display()))
}

/// The dictionaries of the English (CMU) and Chinese (pinyin) phonemizers,
/// found as `create_phonemizer` finds them next to a model.
fn dictionary_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../piper-plus-g2p/data")
}

/// A token as a Rust phonemizer returns it: its PUA codepoint when it has one.
fn as_phonemizer_token(token: &str) -> String {
    token_to_pua(token).map_or_else(|| token.to_owned(), String::from)
}

#[test]
fn text_path_writes_the_training_layout() {
    let doc = load_json(FIXTURE);
    let config: VoiceConfig = serde_json::from_value(load_json(
        doc["phoneme_id_map"]
            .as_str()
            .expect("fixture phoneme_id_map is a path"),
    ))
    .expect("config parses as VoiceConfig");
    let phonemizer = PiperVoice::create_phonemizer(&config, Some(&dictionary_dir()))
        .expect("create_phonemizer for the fixture's config");

    let cases = doc["cases"].as_array().expect("fixture has cases");
    assert!(!cases.is_empty(), "fixture has no cases");

    let mut failures = Vec::new();
    let mut compared = 0;
    for case in cases {
        let name = case["name"].as_str().expect("case name");
        let tokens: Vec<String> = case["tokens"]
            .as_array()
            .unwrap_or_else(|| panic!("case {name}: tokens"))
            .iter()
            .map(|t| as_phonemizer_token(t.as_str().expect("token is a string")))
            .collect();
        let eos = case["eos"]
            .as_str()
            .unwrap_or_else(|| panic!("case {name}: eos"));
        let expected: Vec<i64> = serde_json::from_value(case["expected_ids"].clone())
            .unwrap_or_else(|e| panic!("case {name}: expected_ids: {e}"));
        let prosody: Vec<Option<ProsodyInfo>> = vec![None; tokens.len()];

        match tokens_to_ids_and_prosody(phonemizer.as_ref(), &config, &tokens, &prosody, eos) {
            Ok((ids, _)) if ids == expected => {}
            Ok((ids, _)) => failures.push(format!(
                "case {name}: ids differ\n  expected {expected:?}\n  actual   {ids:?}"
            )),
            Err(e) => failures.push(format!("case {name}: error {e}")),
        }
        compared += 1;
    }

    assert_eq!(compared, cases.len(), "every case is compared");
    assert!(
        failures.is_empty(),
        "{} of {} cases differ from the training layout:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}
