//! Cross-runtime parity test for the RMS silence trim (Strategy A fallback
//! used when the model exposes no `durations`, #1084).
//!
//! Loads `tests/fixtures/short_text/rms_trim_cases.json` (generated from
//! `_trim_silence` in `src/python_run/piper_plus/voice.py` by
//! `scripts/regenerate_rms_trim_fixture.py`) and checks that the Rust
//! `trim_silence` keeps exactly `audio[expected_start..expected_end]`.
//!
//! The same cases are also run through `apply_post_trim`, the helper the
//! inference path (`OnnxEngine::synthesize`) calls, with `durations = None`
//! and `was_padded = true`, so the production branch is pinned and not only
//! the leaf function.
//!
//! `engine.rs` is gated behind the `onnx` feature, so this file is too.

#![cfg(feature = "onnx")]

use std::fs;

use piper_plus::engine::{apply_post_trim, trim_silence};
use serde::Deserialize;

const FIXTURE_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../tests/fixtures/short_text/rms_trim_cases.json"
);

#[derive(Debug, Deserialize)]
struct Fixture {
    schema_version: u32,
    threshold_rms: f64,
    window_size: usize,
    min_samples: usize,
    int16_divisor: u32,
    rms_window: String,
    cases: Vec<Case>,
}

#[derive(Debug, Deserialize)]
struct Case {
    name: String,
    runs: Vec<(usize, i16)>,
    length: usize,
    expected_start: usize,
    expected_end: usize,
}

fn load_fixture() -> Fixture {
    let bytes = fs::read(FIXTURE_PATH).unwrap_or_else(|e| {
        panic!(
            "Failed to read RMS trim fixture at {}: {}\n\
             Run `python scripts/regenerate_rms_trim_fixture.py` to (re)generate.",
            FIXTURE_PATH, e
        )
    });
    serde_json::from_slice(&bytes).expect("rms_trim_cases.json is malformed")
}

fn expand(case: &Case) -> Vec<i16> {
    let mut audio = Vec::with_capacity(case.length);
    for &(count, value) in &case.runs {
        audio.extend(std::iter::repeat_n(value, count));
    }
    assert_eq!(
        audio.len(),
        case.length,
        "{}: runs expand to {} samples, length says {}",
        case.name,
        audio.len(),
        case.length
    );
    audio
}

/// Runs `trim` over every case and panics with the list of failing case names.
fn check_all(label: &str, trim: impl Fn(&[i16]) -> Vec<i16>) {
    let fixture = load_fixture();
    assert!(!fixture.cases.is_empty(), "fixture has no cases");
    let mut failures = Vec::new();
    for case in &fixture.cases {
        let audio = expand(case);
        let expected = &audio[case.expected_start..case.expected_end];
        let got = trim(&audio);
        if got.as_slice() != expected {
            failures.push(format!(
                "{} (len {}: expected {}..{} = {} samples, got {} samples)",
                case.name,
                case.length,
                case.expected_start,
                case.expected_end,
                expected.len(),
                got.len()
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{label}: {} case(s) differ from the Python canonical _trim_silence:\n  {}",
        failures.len(),
        failures.join("\n  ")
    );
}

#[test]
fn fixture_header_matches_rust_assumptions() {
    let fixture = load_fixture();
    assert_eq!(fixture.schema_version, 1, "unsupported schema_version");
    assert!((fixture.threshold_rms - 0.01).abs() < 1e-12);
    assert_eq!(fixture.window_size, 256);
    assert_eq!(fixture.min_samples, 2205);
    assert_eq!(fixture.int16_divisor, 32768);
    assert_eq!(fixture.rms_window, "non_overlapping_drop_remainder");
}

#[test]
fn trim_silence_matches_shared_cases() {
    check_all("trim_silence", trim_silence);
}

#[test]
fn post_trim_without_durations_matches_shared_cases() {
    // Production path: padded short text, model without a `durations`
    // output -> RMS fallback. front/back pad and hop must not matter here.
    check_all(
        "apply_post_trim(durations=None, was_padded=true)",
        |audio| apply_post_trim(audio.to_vec(), None, true, 3, 3, 256),
    );
}

#[test]
fn post_trim_without_padding_or_durations_is_identity() {
    let fixture = load_fixture();
    for case in &fixture.cases {
        let audio = expand(case);
        let got = apply_post_trim(audio.clone(), None, false, 0, 0, 256);
        assert_eq!(
            got, audio,
            "{}: unpadded output must be untouched",
            case.name
        );
    }
}
