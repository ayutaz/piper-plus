//! Cross-runtime SSML contract test.
//!
//! Reads `tests/fixtures/ssml/contract.json`, which
//! `scripts/regenerate_ssml_fixture.py` generates from the Python canonical
//! parser (`src/python/g2p/piper_plus_g2p/ssml.py`), and checks
//! [`SsmlParser`] against it:
//!
//!   - the constants (`break_strength`, `prosody_rate.named_map`,
//!     `prosody_rate.max_rate`, `break_time.max_ms`,
//!     `break_time.empty_value_ms`, `number.grammar`, `whitespace.code_points`,
//!     `size_limit.max_code_points`, `segment_defaults`, `walk_semantics`,
//!     `detection`, `ssml_envelope`), both against the public constants and
//!     through the parser's behaviour;
//!   - every entry of `cases`: the number of segments, each `text` and
//!     `break_ms` must match exactly, and each `rate` within 1e-5. Every
//!     runtime agrees on every case (#1080);
//!   - every entry of `xml_cases` (XML well-formedness as ElementTree
//!     judges it) the same way;
//!   - every entry of `size_cases` through [`SsmlParser::try_parse`].
//!
//! All mismatches are reported at once, and a fixture with fewer than 20
//! cases fails rather than passing vacuously.

use std::path::{Path, PathBuf};

use piper_plus_g2p::ssml::{
    MAX_BREAK_MS, MAX_RATE, MAX_SSML_CODE_POINTS, SsmlParser, SsmlSegment, UNICODE_WHITE_SPACE,
    is_ssml_envelope, is_unicode_white_space,
};
use regex::Regex;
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

fn segments_match(actual: &[SsmlSegment], expected: &[Value]) -> bool {
    actual.len() == expected.len()
        && actual.iter().zip(expected).all(|(seg, exp)| {
            let text = exp["text"].as_str().expect("text");
            let break_ms = exp["break_ms"].as_u64().expect("break_ms");
            let rate = exp["rate"].as_f64().expect("rate");
            seg.text == text
                && u64::from(seg.break_ms) == break_ms
                && (f64::from(seg.rate) - rate).abs() <= RATE_TOLERANCE
        })
}

fn whitespace_set(fixture: &Value) -> Vec<char> {
    fixture["whitespace"]["code_points"]
        .as_array()
        .expect("whitespace.code_points")
        .iter()
        .map(|cp| char::from_u32(cp.as_u64().expect("code point") as u32).expect("valid char"))
        .collect()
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
fn break_time_constants_match_fixture() {
    let fixture = load_fixture();
    let bt = &fixture["break_time"];
    let max_ms = bt["max_ms"].as_u64().expect("break_time.max_ms") as u32;
    assert_eq!(MAX_BREAK_MS, max_ms, "MAX_BREAK_MS");

    // Clamped per break, at and above the ceiling.
    assert_eq!(
        break_ms_of(&format!("<break time=\"{max_ms}ms\"/>")),
        max_ms
    );
    assert_eq!(
        break_ms_of(&format!("<break time=\"{}ms\"/>", max_ms + 1)),
        max_ms
    );
    assert_eq!(
        break_ms_of(&format!("<break time=\"{}\"/>", max_ms - 1)),
        max_ms - 1
    );
    // The ceiling is per break: two of them add up past it without an error.
    let two = SsmlParser::try_parse(&format!(
        "<speak>a<break time=\"{max_ms}ms\"/><break time=\"{max_ms}ms\"/>b</speak>"
    ))
    .expect("two long breaks are not an error");
    let total: u64 = two.iter().map(|s| u64::from(s.break_ms)).sum();
    assert_eq!(total, 2 * u64::from(max_ms), "no limit on the total");

    // A present but empty `time` wins over strength and gives empty_value_ms.
    let empty_ms = bt["empty_value_ms"].as_u64().expect("empty_value_ms") as u32;
    assert_eq!(break_ms_of("<break time=\"\"/>"), empty_ms, "time=\"\"");
    assert_eq!(
        break_ms_of("<break time=\"\" strength=\"strong\"/>"),
        empty_ms,
        "time=\"\" beats strength"
    );
    let unparseable = bt["unparseable_fallback_ms"]
        .as_u64()
        .expect("unparseable_fallback_ms") as u32;
    assert_eq!(break_ms_of("<break time=\"abc\"/>"), unparseable);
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
fn prosody_rate_ceiling_matches_fixture() {
    let fixture = load_fixture();
    let pr = &fixture["prosody_rate"];
    let max_rate = pr["max_rate"].as_f64().expect("prosody_rate.max_rate");
    let default_rate = pr["default_rate"].as_f64().expect("default_rate");
    assert!((f64::from(MAX_RATE) - max_rate).abs() <= RATE_TOLERANCE);

    let close = |value: &str, expected: f64| {
        let actual = f64::from(rate_of(value));
        assert!(
            (actual - expected).abs() <= RATE_TOLERANCE,
            "rate {value:?}: expected {expected}, got {actual}"
        );
    };
    close(&format!("{max_rate}"), max_rate);
    close(&format!("{}", max_rate * 2.0), max_rate);
    // 100 / pct above the ceiling is clamped too.
    close(&format!("{}%", 100.0 / (max_rate * 2.0)), max_rate);
    // Zero, negative and unparseable give the default.
    for bad in ["0", "-1", "0%", "-50%", "inf", "nan"] {
        close(bad, default_rate);
    }
}

#[test]
fn number_grammar_matches_fixture() {
    let fixture = load_fixture();
    let grammar = fixture["number"]["grammar"]
        .as_str()
        .expect("number.grammar");
    let re = Regex::new(grammar).expect("number.grammar compiles");
    let valid = ["500", "+500", "500.", ".5", "-0", "1.25"];
    let invalid = [
        "1e3",
        "inf",
        "nan",
        "1_000",
        "５００",
        "5 00",
        "0x10",
        "",
        "+",
        ".",
        "5O0",
    ];
    for s in valid {
        assert!(re.is_match(s), "grammar rejects {s:?}");
    }
    for s in invalid {
        assert!(!re.is_match(s), "grammar accepts {s:?}");
        assert_eq!(
            break_ms_of(&format!("<break time=\"{s}ms\"/>")),
            0,
            "time {s:?}ms must be unparseable"
        );
        let rate = f64::from(rate_of(s));
        assert!(
            (rate - 1.0).abs() <= RATE_TOLERANCE,
            "rate {s:?} must be unparseable, got {rate}"
        );
    }
    assert_eq!(break_ms_of("<break time=\"500.ms\"/>"), 500);
    assert_eq!(break_ms_of("<break time=\".5s\"/>"), 500);
    assert_eq!(break_ms_of("<break time=\"+2S\"/>"), 2000);
    assert_eq!(fixture["number"]["overflow"].as_str(), Some("+inf"));
    // A grammar-valid number too long for binary64 is +inf -> clamped.
    let huge = "9".repeat(400);
    assert_eq!(
        break_ms_of(&format!("<break time=\"{huge}\"/>")),
        MAX_BREAK_MS
    );
}

#[test]
fn whitespace_set_matches_fixture() {
    let fixture = load_fixture();
    let set = whitespace_set(&fixture);
    assert_eq!(set.len(), 25, "whitespace.code_points");
    assert_eq!(UNICODE_WHITE_SPACE.as_slice(), set.as_slice());
    // The helper agrees with the fixture on every code point, and so does
    // `char::is_whitespace` (the Unicode White_Space property).
    for c in (0..=0x10FFFFu32).filter_map(char::from_u32) {
        let expected = set.contains(&c);
        assert_eq!(is_unicode_white_space(c), expected, "U+{:04X}", c as u32);
        assert_eq!(c.is_whitespace(), expected, "U+{:04X}", c as u32);
    }

    for &ws in &set {
        let cp = ws as u32;
        // Leading whitespace is skipped by detection and by the envelope.
        let doc = format!("{ws}{ws}<speak>a<break time=\"100ms\"/></speak>");
        assert!(SsmlParser::is_ssml(&doc), "detection after U+{cp:04X}");
        assert!(is_ssml_envelope(&doc), "envelope after U+{cp:04X}");
        let segments = SsmlParser::try_parse(&doc).expect("parses");
        assert_eq!(
            segments.len(),
            2,
            "U+{cp:04X}: {}",
            format_segments(&segments)
        );
        assert_eq!(segments[0].text, "a");
        assert_eq!(segments[1].break_ms, 100);
        // Attribute values are trimmed of the set. U+000B and U+000C are not
        // allowed in XML, so they cannot appear in an attribute.
        if ws != '\u{0B}' && ws != '\u{0C}' {
            assert_eq!(
                break_ms_of(&format!("<break time=\"{ws}250ms{ws}\"/>")),
                250,
                "time trimmed of U+{cp:04X}"
            );
            let rate = f64::from(rate_of(&format!("{ws}slow{ws}")));
            assert!(
                (rate - 1.25).abs() <= RATE_TOLERANCE,
                "rate trimmed of U+{cp:04X}"
            );
        }
    }
    for not_ws in ['\u{FEFF}', '\u{1C}', '\u{1F}', '\u{200B}'] {
        let doc = format!("{not_ws}<speak>a</speak>");
        assert!(!SsmlParser::is_ssml(&doc), "U+{:04X}", not_ws as u32);
        assert!(!is_ssml_envelope(&doc), "U+{:04X}", not_ws as u32);
    }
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
fn walk_semantics_match_fixture() {
    let fixture = load_fixture();
    let w = &fixture["walk_semantics"];
    let flag = |key: &str| {
        w[key]
            .as_bool()
            .unwrap_or_else(|| panic!("walk_semantics.{key} missing"))
    };

    if flag("tail_inherits_parent_rate") {
        let s = single(
            "<speak><prosody rate=\"slow\">a<prosody rate=\"fast\">b</prosody>c</prosody>d</speak>",
        );
        let rates: Vec<(String, f32)> = s.iter().map(|x| (x.text.clone(), x.rate)).collect();
        assert_eq!(rates.len(), 4, "{rates:?}");
        assert!((rates[2].1 - 1.25).abs() < 1e-5, "tail c: {rates:?}");
        assert!((rates[3].1 - 1.0).abs() < 1e-5, "tail d: {rates:?}");
    }
    if flag("merge_drops_empty_zero_break") {
        let s = single("<speak>a<break time=\"0ms\"/>b</speak>");
        assert_eq!(s.len(), 2, "{}", format_segments(&s));
        let s = single("<speak><break time=\"300ms\"/></speak>");
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].break_ms, 300);
        assert!(s[0].text.is_empty());
    }
    let empty = w["empty_result_replacement"]
        .as_str()
        .expect("empty_result_replacement");
    assert_eq!(empty, "single empty segment");
    assert_eq!(single("<speak></speak>"), vec![SsmlSegment::default()]);
    if flag("strip_xml_namespace_for_tag_match") {
        let s = single(
            "<speak xmlns=\"http://www.w3.org/2001/10/synthesis\">a<break time=\"100ms\"/><prosody rate=\"slow\">b</prosody></speak>",
        );
        assert_eq!(s.len(), 3, "{}", format_segments(&s));
        assert_eq!(s[1].break_ms, 100);
        assert!((s[2].rate - 1.25).abs() < 1e-5);
    }
}

#[test]
fn detection_matches_fixture() {
    let fixture = load_fixture();
    let det = &fixture["detection"];
    let pattern = det["regex"].as_str().expect("detection.regex");
    let re = Regex::new(&format!("(?s){pattern}")).expect("detection.regex compiles");
    let mut probes: Vec<String> = [
        "<speak>a</speak>",
        "<speak version=\"1.1\">a</speak>",
        "<speak\t>a</speak>",
        "<speak\n>a</speak>",
        "<speak\r>a</speak>",
        "<speakers>a</speakers>",
        "<speak/>",
        "<speak",
        "<speak\u{3000}>a</speak>",
        "<speak\u{0B}>a</speak>",
        "x <speak>a</speak>",
        "<SPEAK>a</SPEAK>",
        "<Speak>a</Speak>",
        "\u{FEFF}<speak>a</speak>",
        "\u{1C}<speak>a</speak>",
        "\u{3000}\u{85}<speak>a</speak>",
        "",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect();
    for ws in whitespace_set(&fixture) {
        probes.push(format!("{ws}<speak>a</speak>"));
        probes.push(format!("<speak{ws}>a</speak>"));
    }
    for probe in &probes {
        assert_eq!(
            SsmlParser::is_ssml(probe),
            re.is_match(probe),
            "is_ssml({probe:?}) disagrees with detection.regex"
        );
    }
    if det["case_sensitive"].as_bool() == Some(true) {
        assert!(!SsmlParser::is_ssml("<SPEAK>a</SPEAK>"));
    }
}

#[test]
fn envelope_rule_matches_fixture() {
    let fixture = load_fixture();
    let env = &fixture["ssml_envelope"];
    let prefix = env["prefix"].as_str().expect("ssml_envelope.prefix");
    assert_eq!(prefix, "<speak");
    assert_eq!(env["case_sensitive"].as_bool(), Some(true));
    let boundary = env["tag_name_boundary_required"]
        .as_bool()
        .expect("ssml_envelope.tag_name_boundary_required");
    // After the tag name comes White_Space, `>` or `/` (#1080, #1092);
    // `<speaker>` and a bare `<speak` are plain text.
    let mut tails: Vec<String> = vec![">".into(), "/>".into()];
    tails.extend(whitespace_set(&fixture).iter().map(|ws| format!("{ws}>")));
    for tail in &tails {
        let text = format!("\u{3000} {prefix}{tail}");
        assert!(is_ssml_envelope(&text), "{text:?}");
    }
    for text in ["<speak", "<speaker>", "<speakers>A.</speakers>"] {
        assert_eq!(is_ssml_envelope(text), !boundary, "{text:?}");
    }
    assert!(!is_ssml_envelope("<SPEAK>"));
    assert!(!is_ssml_envelope("x<speak>"));
    for case in fixture["envelope_cases"]
        .as_array()
        .expect("envelope_cases")
    {
        let text = case["text"].as_str().expect("text");
        let whole = case["whole_unit"].as_bool().expect("whole_unit");
        assert_eq!(
            is_ssml_envelope(text),
            whole,
            "{}: {text:?}",
            case["id"].as_str().unwrap_or("?")
        );
    }
}

/// Parse every entry of `fixture[key]` with `parse` and `try_parse` and
/// compare with the expected segments; report all mismatches at once.
fn check_case_list(key: &str, min_cases: usize) {
    let fixture = load_fixture();
    let cases = fixture[key]
        .as_array()
        .unwrap_or_else(|| panic!("contract.json must carry {key}"));
    assert!(
        cases.len() >= min_cases,
        "{}: only {} {key} (need at least {min_cases})",
        fixture_path().display(),
        cases.len()
    );

    let mut failures = Vec::new();
    for case in cases {
        let id = case["id"].as_str().expect("id");
        let ssml = case["ssml"].as_str().expect("ssml");
        let expected = case["expected"].as_array().expect("expected");
        let actual = SsmlParser::parse(ssml);
        if !segments_match(&actual, expected) {
            failures.push(format!(
                "{id}: ssml {ssml:?}\n  expected {}\n  actual   {}",
                serde_json::to_string(expected).unwrap(),
                format_segments(&actual)
            ));
            continue;
        }
        // The checking form gives the same segments below the size limit.
        match SsmlParser::try_parse(ssml) {
            Ok(checked) if checked == actual => {}
            other => failures.push(format!("{id}: try_parse differs from parse: {other:?}")),
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} {key} differ from the Python parser:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

#[test]
fn every_case_matches_python() {
    check_case_list("cases", MIN_CASES);
}

/// `xml_cases`: XML well-formedness and content rules (comments, CDATA,
/// entities, namespaces, duplicate attributes, PIs, DOCTYPE, ...) as
/// ElementTree applies them; a document that is not well formed falls back
/// to the stripped text.
#[test]
fn every_xml_case_matches_python() {
    check_case_list("xml_cases", MIN_CASES);
}

#[test]
fn size_cases_match_fixture() {
    let fixture = load_fixture();
    let max = fixture["size_limit"]["max_code_points"]
        .as_u64()
        .expect("size_limit.max_code_points") as usize;
    assert_eq!(MAX_SSML_CODE_POINTS, max, "MAX_SSML_CODE_POINTS");

    let cases = fixture["size_cases"].as_array().expect("size_cases");
    assert!(!cases.is_empty(), "size_cases is empty");
    let mut failures = Vec::new();
    for case in cases {
        let id = case["id"].as_str().expect("id");
        let parts = &case["ssml_parts"];
        let repeat = parts["repeat"].as_str().expect("repeat");
        let count = parts["count"].as_u64().expect("count") as usize;
        let body = repeat.repeat(count);
        let input = format!(
            "{}{}{}",
            parts["prefix"].as_str().expect("prefix"),
            body,
            parts["suffix"].as_str().expect("suffix")
        );
        let want_error = case["error"].as_bool().expect("error");
        match SsmlParser::try_parse(&input) {
            Err(e) if want_error => {
                assert!(!e.to_string().is_empty());
            }
            Err(e) => failures.push(format!("{id}: unexpected error {e}")),
            Ok(_) if want_error => failures.push(format!(
                "{id}: {} code points accepted",
                input.chars().count()
            )),
            Ok(segments) => {
                let ok = segments.len() == 1
                    && segments[0].text == body
                    && segments[0].break_ms == 0
                    && (segments[0].rate - 1.0).abs() < 1e-6;
                if !ok {
                    failures.push(format!(
                        "{id}: {} segments, first text len {}",
                        segments.len(),
                        segments.first().map_or(0, |s| s.text.chars().count())
                    ));
                }
            }
        }
        // `parse` keeps its infallible signature and does not check the size.
        assert!(!SsmlParser::parse(&input).is_empty(), "{id}: parse");
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
