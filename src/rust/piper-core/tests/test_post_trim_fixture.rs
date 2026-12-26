//! Normalise-then-trim and the hop size against the shared fixtures (#1084).
//!
//! `tests/fixtures/short_text/post_trim_cases.json` (generated from the
//! Python runtime by `scripts/regenerate_post_trim_fixture.py`) puts the peak
//! of the model output in the part the post trim cuts. `OnnxEngine::synthesize`
//! converts the whole output with `audio_float_to_int16` and then cuts it with
//! `apply_post_trim`; the same two calls run here, and every int16 sample is
//! compared, so normalising after the cut would fail.
//!
//! `trim.hop_size_cases` of `tests/fixtures/short_text/contract.json` pins how
//! `audio.hop_size` of config.json becomes `VoiceConfig::audio.hop_size`.
//!
//! `engine.rs` is gated behind the `onnx` feature, so this file is too.

#![cfg(feature = "onnx")]

use std::fs;

use piper_plus::audio::audio_float_to_int16;
use piper_plus::config::VoiceConfig;
use piper_plus::engine::apply_post_trim;
use serde::Deserialize;

const POST_TRIM_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../tests/fixtures/short_text/post_trim_cases.json"
);
const CONTRACT_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../tests/fixtures/short_text/contract.json"
);

#[derive(Debug, Deserialize)]
struct PostTrimFixture {
    cases: Vec<PostTrimCase>,
}

#[derive(Debug, Deserialize)]
struct PostTrimCase {
    name: String,
    runs: Vec<(usize, f32)>,
    length: usize,
    was_padded: bool,
    front_pad: usize,
    back_pad: usize,
    hop_size: u32,
    durations: Option<Vec<f32>>,
    expected_length: usize,
    expected_runs: Vec<(usize, i16)>,
}

#[derive(Debug, Deserialize)]
struct Contract {
    trim: ContractTrim,
}

#[derive(Debug, Deserialize)]
struct ContractTrim {
    default_hop_size: u32,
    hop_size_cases: Vec<HopCase>,
}

#[derive(Debug, Deserialize)]
struct HopCase {
    name: String,
    hop_size: Option<i64>,
    expected: u32,
}

fn read(path: &str) -> Vec<u8> {
    fs::read(path).unwrap_or_else(|e| panic!("failed to read {path}: {e}"))
}

fn expand<T: Copy>(runs: &[(usize, T)]) -> Vec<T> {
    runs.iter()
        .flat_map(|&(count, value)| std::iter::repeat_n(value, count))
        .collect()
}

#[test]
fn whole_output_is_normalised_before_the_post_trim() {
    let fixture: PostTrimFixture =
        serde_json::from_slice(&read(POST_TRIM_PATH)).expect("post_trim_cases.json");
    assert!(!fixture.cases.is_empty(), "fixture has no cases");
    let mut failures = Vec::new();
    for case in &fixture.cases {
        let audio = expand(&case.runs);
        assert_eq!(audio.len(), case.length, "{}: runs vs length", case.name);
        let out = apply_post_trim(
            audio_float_to_int16(&audio),
            case.durations.as_deref(),
            case.was_padded,
            case.front_pad,
            case.back_pad,
            case.hop_size,
        );
        let expected = expand(&case.expected_runs);
        assert_eq!(expected.len(), case.expected_length, "{}", case.name);
        if out != expected {
            failures.push(format!(
                "{}: got {} samples (first {:?}), want {} samples (first {:?})",
                case.name,
                out.len(),
                out.first(),
                expected.len(),
                expected.first()
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "post trim mismatches:\n{}",
        failures.join("\n")
    );
}

#[test]
fn config_hop_size_follows_the_contract() {
    let contract: Contract = serde_json::from_slice(&read(CONTRACT_PATH)).expect("contract.json");
    assert!(!contract.trim.hop_size_cases.is_empty());
    for case in &contract.trim.hop_size_cases {
        let audio = match case.hop_size {
            Some(hop) => format!(r#"{{"sample_rate": 22050, "hop_size": {hop}}}"#),
            None => r#"{"sample_rate": 22050}"#.to_string(),
        };
        let json = format!(r#"{{"phoneme_id_map": {{"a": [1]}}, "audio": {audio}}}"#);
        let config: VoiceConfig = serde_json::from_str(&json)
            .unwrap_or_else(|e| panic!("{}: config did not load: {e}", case.name));
        assert_eq!(config.audio.hop_size, case.expected, "{}", case.name);
    }
    assert_eq!(
        contract.trim.default_hop_size,
        piper_plus::engine::DEFAULT_HOP_SIZE
    );
}
