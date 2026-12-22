//! Japanese question marker (EOS) chosen from the end of a sentence.
//!
//! Reads the shared fixture `tests/fixtures/g2p/ja_question_marker_cases.json`
//! and checks [`get_question_type`] against every case. Trailing whitespace
//! and the closing punctuation of `docs/spec/text-splitter-contract.toml` are
//! skipped before the marker is read, so `「元気ですか？」` keeps its `?`
//! (Issue #204 / #1079). All mismatches are reported at once, and a fixture
//! with too few cases fails rather than passing vacuously.
#![cfg(feature = "japanese")]

use std::path::{Path, PathBuf};

use piper_plus::phonemize::japanese::get_question_type;
use serde_json::Value;

const MIN_CASES: usize = 20;
const MARKERS: &[&str] = &["?", "?!", "?.", "?~"];

fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("tests/fixtures/g2p/ja_question_marker_cases.json")
}

fn load_fixture() -> Value {
    let path = fixture_path();
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("cannot parse {}: {e}", path.display()))
}

#[test]
fn every_fixture_case_matches() {
    let fixture = load_fixture();
    let cases = fixture["cases"].as_array().expect("`cases` is an array");
    assert!(
        cases.len() >= MIN_CASES,
        "fixture has {} cases, expected at least {MIN_CASES}",
        cases.len()
    );

    let mut failures = Vec::new();
    for case in cases {
        let text = case["text"].as_str().expect("case.text is a string");
        let expected = case["expected"]
            .as_str()
            .expect("case.expected is a string");
        let got = get_question_type(text);
        if got != expected {
            failures.push(format!("{text:?}: expected {expected:?}, got {got:?}"));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} cases failed:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

/// Each closing character of the fixture, after each marker, keeps the marker.
#[test]
fn every_closing_punctuation_is_skipped() {
    let fixture = load_fixture();
    let closing = fixture["closing_punctuation"]
        .as_array()
        .expect("`closing_punctuation` is an array");
    assert_eq!(closing.len(), 14, "the splitter contract lists 14 closers");

    let mut failures = Vec::new();
    for c in closing {
        let c = c.as_str().expect("closing entry is a string");
        for marker in MARKERS {
            for text in [format!("本当{marker}{c}"), format!("本当{marker}{c}{c} ")] {
                let got = get_question_type(&text);
                if got != *marker {
                    failures.push(format!("{text:?}: expected {marker:?}, got {got:?}"));
                }
            }
        }
        // A closer alone is not a question.
        let got = get_question_type(c);
        if got != "$" {
            failures.push(format!("{c:?}: expected \"$\", got {got:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
