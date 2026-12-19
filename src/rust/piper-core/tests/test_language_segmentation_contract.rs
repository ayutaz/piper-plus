//! Cross-runtime language segmentation contract (Issue #1095) — piper-core
//! side.
//!
//! piper-core re-exports the segmenter via `piper_plus::phonemize::multilingual`
//! (which forwards to `piper_plus_g2p`). This consumer loads its own copy of
//! the shared fixture (`tests/fixtures/language_segmentation_cases.json`,
//! mirrored byte-for-byte from the canonical
//! `tests/fixtures/g2p/language_segmentation_cases.json` by
//! `scripts/check_language_segmentation_consistency.py`) and checks that
//! `segment_text` returns exactly each case's `expected` segments.
//!
//! Cases listed under `known_divergences.rust` are expected to still differ;
//! once one matches, the test fails so the entry gets removed (stale check).
//!
//! Sister of `piper-plus-g2p`'s `language_segmentation_contract` (same
//! fixture, which also checks `segment_text_structured`).

use std::collections::BTreeMap;
use std::path::PathBuf;

use piper_plus::phonemize::multilingual::{UnicodeLanguageDetector, segment_text};
use serde_json::Value;

const RUNTIME_KEY: &str = "rust";

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/language_segmentation_cases.json")
}

fn strings(v: &Value, what: &str) -> Vec<String> {
    v.as_array()
        .unwrap_or_else(|| panic!("{what} must be an array"))
        .iter()
        .map(|s| s.as_str().expect("string").to_string())
        .collect()
}

#[test]
fn test_language_segmentation_contract() {
    let path = fixture_path();
    let raw = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "cannot read {} ({e}); re-sync via \
             `python scripts/check_language_segmentation_consistency.py --fix`",
            path.display()
        )
    });
    let json: Value = serde_json::from_str(&raw)
        .unwrap_or_else(|e| panic!("cannot parse {}: {e}", path.display()));
    assert_eq!(
        json["schema_version"].as_u64(),
        Some(1),
        "unexpected schema_version"
    );

    let cases = json["cases"].as_array().expect("`cases` array");
    assert!(!cases.is_empty(), "fixture has no cases");

    let known: BTreeMap<String, String> = json["known_divergences"]
        .as_object()
        .expect("`known_divergences` object")
        .get(RUNTIME_KEY)
        .and_then(Value::as_object)
        .map(|m| {
            m.iter()
                .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string()))
                .collect()
        })
        .unwrap_or_default();

    let ids: Vec<&str> = cases
        .iter()
        .map(|c| c["id"].as_str().expect("case `id`"))
        .collect();
    let unknown: Vec<&String> = known
        .keys()
        .filter(|id| !ids.contains(&id.as_str()))
        .collect();
    assert!(
        unknown.is_empty(),
        "known_divergences.{RUNTIME_KEY} names case ids that do not exist: {unknown:?}"
    );

    let mut failures: Vec<String> = Vec::new();
    let mut matched = 0usize;
    for case in cases {
        let id = case["id"].as_str().expect("case `id`");
        let languages = strings(&case["languages"], &format!("{id}.languages"));
        let default_latin = case["default_latin"]
            .as_str()
            .expect("case `default_latin`");
        let text = case["text"].as_str().expect("case `text`");
        let expected: Vec<(String, String)> = case["expected"]
            .as_array()
            .expect("case `expected`")
            .iter()
            .map(|s| {
                (
                    s["language"]
                        .as_str()
                        .expect("segment `language`")
                        .to_string(),
                    s["text"].as_str().expect("segment `text`").to_string(),
                )
            })
            .collect();

        let det = UnicodeLanguageDetector::new(&languages, default_latin);
        let actual = segment_text(text, &det);
        let same = actual == expected;
        match (known.get(id), same) {
            (None, true) => matched += 1,
            (None, false) => failures.push(format!(
                "[{id}] text={text:?} languages={languages:?} default_latin={default_latin:?}\n    \
                 expected: {expected:?}\n    actual:   {actual:?}"
            )),
            (Some(_), false) => {}
            (Some(reason), true) => failures.push(format!(
                "[{id}] now matches the fixture; remove it from known_divergences.{RUNTIME_KEY} \
                 (reason was: {reason})"
            )),
        }
    }

    assert!(
        failures.is_empty(),
        "segment_text: {} of {} cases failed ({matched} matched, {} known divergences)\n  {}",
        failures.len(),
        cases.len(),
        known.len(),
        failures.join("\n  ")
    );
}
