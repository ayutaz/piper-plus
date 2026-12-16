//! `PiperEncoder` writes the phoneme IDs the training side writes (Issue #1069).
//!
//! `tests/fixtures/g2p/encode_training_layout.json` gives phoneme tokens of the
//! six trained languages and the IDs `_post_process_ids`
//! (`src/python/piper_train/tools/prepare_multilingual_dataset.py`) writes for
//! them: `BOS, PAD, (id, PAD)..., EOS`, no extra PAD after an id that is itself
//! PAD (the pause `_`), and a token missing from the map dropped with no PAD.
//! `src/python/tests/test_encode_training_layout_fixture.py` checks the
//! fixture against that function.
use std::path::PathBuf;

use piper_plus_g2p::{PhonemeIdMap, PiperEncoder, ProsodyInfo, UnknownTokenMode};
use serde_json::Value;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn load_json(relative: &str) -> Value {
    let path = repo_root().join(relative);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

struct Case {
    name: String,
    tokens: Vec<String>,
    eos: String,
    expected: Vec<i64>,
}

fn load() -> (PiperEncoder, Vec<Case>) {
    let doc = load_json("tests/fixtures/g2p/encode_training_layout.json");
    let config = load_json(doc["phoneme_id_map"].as_str().unwrap());
    let id_map: PhonemeIdMap = serde_json::from_value(config["phoneme_id_map"].clone()).unwrap();
    let encoder = PiperEncoder::new(id_map, UnknownTokenMode::Skip).unwrap();
    let cases = doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| Case {
            name: c["name"].as_str().unwrap().to_owned(),
            tokens: serde_json::from_value(c["tokens"].clone()).unwrap(),
            eos: c["eos"].as_str().unwrap().to_owned(),
            expected: serde_json::from_value(c["expected_ids"].clone()).unwrap(),
        })
        .collect();
    (encoder, cases)
}

#[test]
fn encode_writes_the_training_layout() {
    let (encoder, cases) = load();
    assert!(cases.len() >= 6, "fixture has too few cases");
    for case in &cases {
        let ids = encoder
            .encode_with_eos(&case.tokens, Some(&case.eos))
            .unwrap();
        assert_eq!(ids, case.expected, "case {}", case.name);
    }
}

#[test]
fn encode_with_prosody_writes_the_same_ids_and_zero_prosody_on_pad() {
    let (encoder, cases) = load();
    for case in &cases {
        let prosody: Vec<Option<ProsodyInfo>> = (0..case.tokens.len())
            .map(|i| {
                Some(ProsodyInfo {
                    a1: i as i32 + 1,
                    a2: 1,
                    a3: 1,
                })
            })
            .collect();
        let (ids, features) = encoder
            .encode_with_prosody_and_eos(&case.tokens, &prosody, Some(&case.eos))
            .unwrap();
        assert_eq!(ids, case.expected, "case {}", case.name);
        assert_eq!(features.len(), ids.len(), "case {}", case.name);
        // BOS, the PAD after it and EOS carry no prosody.
        assert_eq!(features[0], [0, 0, 0], "case {}", case.name);
        assert_eq!(features[1], [0, 0, 0], "case {}", case.name);
        assert_eq!(features[ids.len() - 1], [0, 0, 0], "case {}", case.name);
        // Every PAD after a phoneme id carries no prosody.
        for i in 2..ids.len() - 1 {
            if ids[i] == 0 && ids[i - 1] != 0 {
                assert_eq!(features[i], [0, 0, 0], "case {} at {i}", case.name);
            }
        }
    }
}
