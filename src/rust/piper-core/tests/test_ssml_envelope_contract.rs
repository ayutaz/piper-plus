//! SSML envelope contract for the Rust sentence splitter and short-text
//! strategy (#1080).
//!
//! Reads `envelope_cases` from the shared fixture
//! `tests/fixtures/ssml/contract.json` (generated from the Python canonical
//! `piper_plus_g2p.ssml.is_ssml_envelope`) and passes each `text` through the
//! production splitter [`piper_plus::streaming::split_sentences`]. Every text
//! is a complete envelope whose body holds two sentences ("A. B."):
//!
//!   - `whole_unit: true`  -> one element, equal to the text once both are
//!     trimmed of Unicode White_Space;
//!   - `whole_unit: false` -> two or more elements.
//!
//! The envelope (`docs/spec/ssml-contract.toml` `[ssml_envelope]`) is the
//! lowercase `<speak` after leading White_Space, followed by White_Space,
//! `>` or `/`. Strategy C does not use it: it leaves an input alone when SSML detection (`[detection]`)
//! matches, which is checked here against `detection.regex`.

use std::path::{Path, PathBuf};

use piper_plus::short_text::{is_short_text, wrap_short_text_ssml};
use piper_plus::ssml::{is_ssml_envelope, is_unicode_white_space};
use piper_plus::streaming::{SentenceStream, split_input_sentences, split_sentences};
use regex::Regex;
use serde_json::Value;

fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("tests/fixtures/ssml/contract.json")
}

fn load_fixture() -> Value {
    let path = fixture_path();
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("cannot parse {}: {e}", path.display()))
}

fn envelope_cases(fixture: &Value) -> Vec<(String, String, bool)> {
    let cases = fixture["envelope_cases"]
        .as_array()
        .expect("contract.json must carry envelope_cases");
    assert!(!cases.is_empty(), "envelope_cases is empty");
    cases
        .iter()
        .map(|c| {
            (
                c["id"].as_str().expect("id").to_string(),
                c["text"].as_str().expect("text").to_string(),
                c["whole_unit"].as_bool().expect("whole_unit"),
            )
        })
        .collect()
}

fn trim_ws(text: &str) -> &str {
    text.trim_matches(is_unicode_white_space)
}

#[test]
fn split_sentences_keeps_envelope_cases() {
    let fixture = load_fixture();
    let mut failures = Vec::new();
    for (id, text, whole) in envelope_cases(&fixture) {
        let parts = split_sentences(&text);
        let ok = if whole {
            parts.len() == 1 && trim_ws(&parts[0]) == trim_ws(&text)
        } else {
            parts.len() >= 2
        };
        if !ok {
            failures.push(format!(
                "{id}: split_sentences({text:?}) = {parts:?}, whole_unit {whole}"
            ));
        }
        if is_ssml_envelope(&text) != whole {
            failures.push(format!("{id}: is_ssml_envelope({text:?}) != {whole}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn short_text_follows_detection_not_the_envelope() {
    // Strategy C leaves an input alone when the SSML parser would detect it
    // (`detection.regex`: White_Space or `>` after `<speak`), not when it is
    // merely an envelope: `<speaker>` and a bare `<speak` are short plain
    // text (#1092, #1080).
    let fixture = load_fixture();
    let pattern = fixture["detection"]["regex"]
        .as_str()
        .expect("detection.regex");
    let detection = Regex::new(&format!("(?s){pattern}")).expect("detection.regex compiles");

    // Short inputs (at most 10 non-whitespace code points): the leading part
    // of every envelope case up to its first `>`, plus a few tag shapes.
    let mut inputs: Vec<String> = envelope_cases(&fixture)
        .into_iter()
        .map(|(_, text, _)| text[..=text.find('>').expect("case has a tag")].to_string())
        .collect();
    inputs.extend(
        [
            "<speak",
            "<speaker>",
            "<speak/>",
            "<speak\u{3000}>hi",
            "<speak\t>hi",
            "<SPEAK>hi",
        ]
        .map(String::from),
    );

    let mut failures = Vec::new();
    for short in &inputs {
        let expected_short = !detection.is_match(short);
        if is_short_text(short) != expected_short {
            failures.push(format!("is_short_text({short:?}) != {expected_short}"));
        }
        let wrapped = wrap_short_text_ssml(short) != *short;
        if wrapped != expected_short {
            failures.push(format!(
                "wrap_short_text_ssml({short:?}) wrapped = {wrapped}"
            ));
        }
    }
    // The envelope also takes `/` after the tag name; detection does not.
    // `<speaker>` is plain text for both.
    assert!(is_ssml_envelope("<speak/>"));
    assert!(is_short_text("<speak/>"));
    assert!(!is_ssml_envelope("<speaker>"));
    assert!(is_short_text("<speaker>"));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `leading_info_separator` (U+001C before `<speak>`) is not an envelope for
/// the helper, but the entry points strip Unicode Cc first
/// (`docs/spec/input-sanitize-contract.toml`), as Python's
/// `synthesize_stream_raw` does, so the envelope becomes one unit there
/// (#1080 第 4 B). Goes through the production entries
/// [`split_input_sentences`] (CLI `--stream`) and
/// [`SentenceStream::from_text`] (`PiperVoice::synthesize_stream`).
#[test]
fn entry_strips_control_chars_before_the_envelope() {
    let fixture = load_fixture();
    let (_, text, whole) = envelope_cases(&fixture)
        .into_iter()
        .find(|(id, _, _)| id == "leading_info_separator")
        .expect("leading_info_separator case");
    assert!(!whole, "the helper-level case stays false");
    assert!(split_sentences(&text).len() >= 2);

    let want = vec!["<speak>A. B.</speak>".to_string()];
    assert_eq!(split_input_sentences(&text), want);
    let units: Vec<String> = SentenceStream::from_text(&text, |s| Ok(s.to_string()))
        .filter_map(Result::ok)
        .map(|chunk| chunk.result)
        .collect();
    assert_eq!(units, want);
}
