//! Cross-runtime parity test: Rust split_sentences against contract.json.
//!
//! Loads `tests/fixtures/text_splitter/contract.json` and asserts that the
//! Rust streaming module's behaviour matches the `runtimes.rust.*` projection
//! of the toml-generated fixture:
//!
//! 1. Each closing-punctuation codepoint listed in `runtimes.rust.closing_punctuation`
//!    is greedily consumed after a sentence terminator (post-consume strategy).
//! 2. Each sentence-terminator codepoint listed in `runtimes.rust.sentence_terminators`
//!    triggers a chunk split.
//! 3. The rust terminator set equals `canonical.sentence_terminators` (no
//!    omitted codepoint; U+FF0E was aligned in Issue #1093).
//! 4. Every `split_cases` entry splits to exactly its `expected` chunks, and
//!    the non-terminating abbreviation list matches
//!    `canonical.non_terminating_abbreviations` (Issue #831).
//! 5. A run of terminators, with the closing punctuation right after it, is
//!    one sentence boundary (`canonical.terminator_runs`, Issue #1079).
//!
//! The drift gate (`parity-hub.yml` text-splitter matrix entry) ensures the fixture stays in
//! sync with `docs/spec/text-splitter-contract.toml`.

use std::fs;
use std::path::PathBuf;

use piper_plus::streaming::{NON_TERMINATING_ABBREVIATIONS, split_sentences};
use serde_json::Value;

fn fixture_path() -> PathBuf {
    // tests live at src/rust/piper-core/tests/, repo root is 4 parents up.
    let here = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    here.parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("tests/fixtures/text_splitter/contract.json")
}

fn load_fixture() -> Value {
    let path = fixture_path();
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read fixture {}: {}", path.display(), e));
    serde_json::from_str(&text).expect("fixture is valid JSON")
}

fn cp_to_char(cp: u64) -> char {
    char::from_u32(cp as u32).unwrap_or_else(|| panic!("invalid codepoint {cp}"))
}

#[test]
fn fixture_loads_with_rust_runtime_section() {
    let fixture = load_fixture();
    assert_eq!(fixture["schema_version"], 1);
    assert!(fixture["runtimes"]["rust"].is_object());
    assert_eq!(fixture["runtimes"]["rust"]["strategy"], "post-consume");
}

#[test]
fn rust_consumes_each_listed_closing_punctuation() {
    let fixture = load_fixture();
    let codepoints: Vec<u64> = fixture["runtimes"]["rust"]["closing_punctuation"]
        .as_array()
        .expect("closing_punctuation array")
        .iter()
        .map(|v| v.as_u64().expect("u64 codepoint"))
        .collect();

    for cp in codepoints {
        let close = cp_to_char(cp);
        // Build "Hi.<close> Next." — after period, the closing char must be
        // greedily consumed into the first chunk; no leak into the second.
        let input = format!("Hi.{close} Next.");
        let chunks = split_sentences(&input);
        assert_eq!(
            chunks.len(),
            2,
            "codepoint U+{cp:04X} ({close:?}): expected 2 chunks, got {chunks:?} for input {input:?}"
        );
        assert!(
            chunks[0].ends_with(close),
            "codepoint U+{cp:04X} ({close:?}): expected first chunk to end with the closing punct, got {:?}",
            chunks[0]
        );
        assert!(
            !chunks[1].starts_with(close),
            "codepoint U+{cp:04X} ({close:?}): closing punct leaked into second chunk: {:?}",
            chunks[1]
        );
    }
}

#[test]
fn rust_splits_on_each_listed_sentence_terminator() {
    let fixture = load_fixture();
    let codepoints: Vec<u64> = fixture["runtimes"]["rust"]["sentence_terminators"]
        .as_array()
        .expect("sentence_terminators array")
        .iter()
        .map(|v| v.as_u64().expect("u64 codepoint"))
        .collect();

    for cp in codepoints {
        let term = cp_to_char(cp);
        // Western-style terminators (.!?) require trailing whitespace per the
        // streaming.rs algorithm to recognise the boundary cleanly. CJK ones
        // (。！？) split immediately, so use a space after either case.
        let input = format!("a{term} b{term}");
        let chunks = split_sentences(&input);
        assert_eq!(
            chunks.len(),
            2,
            "codepoint U+{cp:04X} ({term:?}): expected 2 chunks, got {chunks:?} for input {input:?}"
        );
    }
}

#[test]
fn rust_terminators_match_canonical() {
    // Issue #1093: rust used to omit U+FF0E (．). The runtime row must now
    // equal the canonical set, and the fullwidth full stop must split.
    let fixture = load_fixture();
    assert_eq!(
        fixture["runtimes"]["rust"]["sentence_terminators"],
        fixture["canonical"]["sentence_terminators"],
    );
    let chunks = split_sentences("a\u{FF0E} b\u{FF0E}");
    assert_eq!(chunks, vec!["a\u{FF0E}", "b\u{FF0E}"]);
}

#[test]
fn rust_matches_each_split_case() {
    // Issue #831: a full stop between digits ("3.14") or inside "e.g." /
    // "i.e." does not end a sentence. split_cases is the shared expectation.
    let fixture = load_fixture();
    let cases = fixture["split_cases"]
        .as_array()
        .expect("split_cases array");
    assert!(!cases.is_empty(), "split_cases must not be empty");

    let mut mismatches = Vec::new();
    for case in cases {
        let input = case["input"].as_str().expect("split_cases input string");
        let expected: Vec<String> = case["expected"]
            .as_array()
            .expect("split_cases expected array")
            .iter()
            .map(|v| v.as_str().expect("expected chunk string").to_string())
            .collect();
        let actual = split_sentences(input);
        if actual != expected {
            mismatches.push(format!(
                "input {input:?}: expected {expected:?}, got {actual:?}"
            ));
        }
    }
    assert!(
        mismatches.is_empty(),
        "split_cases mismatches:\n{}",
        mismatches.join("\n")
    );
}

#[test]
fn rust_takes_a_terminator_run_as_one_boundary() {
    // Issue #1079: a terminator that ends a sentence also takes the
    // terminators right after it, then the closing punctuation right after
    // that run, as one boundary.
    let fixture = load_fixture();
    assert_eq!(fixture["canonical"]["terminator_runs"], "one-boundary");
    assert_eq!(
        split_sentences("Wait... what?! 「本当？！」次。"),
        vec!["Wait...", "what?!", "「本当？！」", "次。"]
    );
    // The run comes first, then the closing punctuation; a terminator after
    // the closing punctuation starts the next chunk.
    assert_eq!(split_sentences("本当？」！"), vec!["本当？」", "！"]);
    // Whitespace ends the run.
    assert_eq!(split_sentences("Wait. . ."), vec!["Wait.", ".", "."]);
}

#[test]
fn rust_non_terminating_abbreviations_match_fixture() {
    let fixture = load_fixture();
    let canonical: Vec<&str> = fixture["canonical"]["non_terminating_abbreviations"]
        .as_array()
        .expect("non_terminating_abbreviations array")
        .iter()
        .map(|v| v.as_str().expect("abbreviation string"))
        .collect();
    assert_eq!(NON_TERMINATING_ABBREVIATIONS, canonical.as_slice());
}
