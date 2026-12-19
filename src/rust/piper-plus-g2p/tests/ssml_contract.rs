//! Cross-runtime SSML contract test.
//!
//! Reads `tests/fixtures/ssml/contract.json`, which
//! `scripts/regenerate_ssml_fixture.py` generates from the Python canonical
//! parser (`src/python/g2p/piper_plus_g2p/ssml.py`), and checks
//! [`SsmlParser`] against it:
//!
//!   - the constants (`break_strength`, `prosody_rate.named_map`,
//!     `segment_defaults`, `detection`), through the parser's behaviour
//!     because the tables are private;
//!   - every entry of `cases`: the number of segments, each `text` and
//!     `break_ms` must match exactly, and each `rate` within 1e-5.
//!
//! `divergent_cases` are inputs on which runtimes disagree; they are not
//! asserted here. All mismatches are reported at once, and a fixture with
//! fewer than 20 cases fails rather than passing vacuously.

use std::path::{Path, PathBuf};

use piper_plus_g2p::ssml::{SsmlParser, SsmlSegment};
use serde_json::Value;

const RATE_TOLERANCE: f64 = 1e-5;
const MIN_CASES: usize = 20;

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

fn single(ssml: &str) -> Vec<SsmlSegment> {
    SsmlParser::parse(ssml)
}

/// `break_ms` of the silence produced by `<speak>a<break .../>b</speak>`
/// (0 when the break is dropped, as for `strength="none"`).
fn break_ms_of(break_tag: &str) -> u32 {
    let segments = single(&format!("<speak>a{break_tag}b</speak>"));
    segments.iter().map(|s| s.break_ms).sum()
}

/// `rate` of the text inside `<prosody rate="...">`.
fn rate_of(rate: &str) -> f32 {
    let segments = single(&format!(
        "<speak><prosody rate=\"{rate}\">a</prosody></speak>"
    ));
    segments[0].rate
}

fn format_segments(segments: &[SsmlSegment]) -> String {
    let parts: Vec<String> = segments
        .iter()
        .map(|s| {
            format!(
                "{{text: {:?}, break_ms: {}, rate: {}}}",
                s.text, s.break_ms, s.rate
            )
        })
        .collect();
    format!("[{}]", parts.join(", "))
}

#[test]
fn break_strength_map_matches_fixture() {
    let fixture = load_fixture();
    let bs = &fixture["break_strength"];
    let map = bs["map"].as_object().expect("break_strength.map");
    assert!(!map.is_empty(), "break_strength.map is empty");
    for (strength, ms) in map {
        let expected = ms.as_u64().expect("break ms") as u32;
        assert_eq!(
            break_ms_of(&format!("<break strength=\"{strength}\"/>")),
            expected,
            "strength {strength:?}"
        );
        if bs["case_insensitive"].as_bool() == Some(true) {
            let upper = strength.to_ascii_uppercase();
            assert_eq!(
                break_ms_of(&format!("<break strength=\"{upper}\"/>")),
                expected,
                "strength {upper:?} (case-insensitive)"
            );
        }
    }

    let default_ms = bs["default_ms"].as_u64().expect("default_ms") as u32;
    assert_eq!(break_ms_of("<break/>"), default_ms, "<break/> default");
    let default_strength = bs["default_strength"].as_str().expect("default_strength");
    assert_eq!(map[default_strength].as_u64(), Some(u64::from(default_ms)));

    let fallback = bs["unknown_strength_fallback_ms"]
        .as_u64()
        .expect("unknown_strength_fallback_ms") as u32;
    assert_eq!(
        break_ms_of("<break strength=\"no-such-strength\"/>"),
        fallback,
        "unknown strength"
    );
}

#[test]
fn prosody_rate_named_map_matches_fixture() {
    let fixture = load_fixture();
    let pr = &fixture["prosody_rate"];
    let named = pr["named_map"].as_object().expect("prosody_rate.named_map");
    assert!(!named.is_empty(), "prosody_rate.named_map is empty");
    for (name, rate) in named {
        let expected = rate.as_f64().expect("rate");
        let actual = f64::from(rate_of(name));
        assert!(
            (actual - expected).abs() <= RATE_TOLERANCE,
            "rate {name:?}: expected {expected}, got {actual}"
        );
    }
    let fallback = pr["parsing"]["fallback_rate"]
        .as_f64()
        .expect("fallback_rate");
    let actual = f64::from(rate_of("no-such-rate"));
    assert!(
        (actual - fallback).abs() <= RATE_TOLERANCE,
        "unknown rate: expected {fallback}, got {actual}"
    );
    let default_rate = pr["default_rate"].as_f64().expect("default_rate");
    let actual = f64::from(single("<speak><prosody>a</prosody></speak>")[0].rate);
    assert!(
        (actual - default_rate).abs() <= RATE_TOLERANCE,
        "prosody without rate: expected {default_rate}, got {actual}"
    );
}

#[test]
fn segment_defaults_match_fixture() {
    let fixture = load_fixture();
    let d = &fixture["segment_defaults"];
    let seg = SsmlSegment::default();
    assert_eq!(seg.text, d["text"].as_str().expect("text"));
    assert_eq!(
        u64::from(seg.break_ms),
        d["break_ms"].as_u64().expect("break_ms")
    );
    let rate = d["rate"].as_f64().expect("rate");
    assert!((f64::from(seg.rate) - rate).abs() <= RATE_TOLERANCE);
}

#[test]
fn detection_matches_fixture() {
    let fixture = load_fixture();
    let det = &fixture["detection"];
    assert_eq!(det["regex"].as_str(), Some(r"^\s*<speak[\s>]"));
    assert!(SsmlParser::is_ssml("<speak>a</speak>"));
    assert!(SsmlParser::is_ssml(
        "  \n\t<speak version=\"1.1\">a</speak>"
    ));
    assert!(!SsmlParser::is_ssml("<speakers>a</speakers>"));
    assert!(!SsmlParser::is_ssml("x <speak>a</speak>"));
    if det["case_sensitive"].as_bool() == Some(true) {
        assert!(!SsmlParser::is_ssml("<SPEAK>a</SPEAK>"));
    }
}

#[test]
fn every_case_matches_python() {
    let fixture = load_fixture();
    let cases = fixture["cases"].as_array().expect("cases");
    assert!(
        cases.len() >= MIN_CASES,
        "{}: only {} cases (need at least {MIN_CASES})",
        fixture_path().display(),
        cases.len()
    );

    let mut failures = Vec::new();
    for case in cases {
        let id = case["id"].as_str().expect("id");
        let ssml = case["ssml"].as_str().expect("ssml");
        let expected = case["expected"].as_array().expect("expected");
        let actual = SsmlParser::parse(ssml);

        let mut ok = actual.len() == expected.len();
        if ok {
            for (seg, exp) in actual.iter().zip(expected) {
                let text = exp["text"].as_str().expect("text");
                let break_ms = exp["break_ms"].as_u64().expect("break_ms");
                let rate = exp["rate"].as_f64().expect("rate");
                if seg.text != text
                    || u64::from(seg.break_ms) != break_ms
                    || (f64::from(seg.rate) - rate).abs() > RATE_TOLERANCE
                {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            failures.push(format!(
                "{id}: ssml {ssml:?}\n  expected {}\n  actual   {}",
                serde_json::to_string(expected).unwrap(),
                format_segments(&actual)
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} SSML cases differ from the Python parser:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}
