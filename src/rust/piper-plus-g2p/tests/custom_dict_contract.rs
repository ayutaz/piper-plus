//! Custom-dictionary apply contract (Issue #1085).
//!
//! Reads `tests/fixtures/dictionary/apply_cases.json`, which
//! `scripts/regenerate_custom_dict_fixture.py` builds from the canonical
//! Python `CustomDictionary` (`src/python/g2p/piper_plus_g2p/custom_dict.py`).
//! Every runtime has the same test, so a runtime whose word boundaries,
//! key order or priority rules drift from Python fails here.
//!
//! For each case the dictionaries are written to files in order, loaded into
//! an empty `CustomDictionary`, and every input must come out exactly as the
//! fixture expects. Cases that use a format Rust does not read (see
//! `format_support`; TSV is C#-only) are skipped.
//!
//! `serde_json` here is built without `preserve_order`, so the keys of one
//! dictionary are written back in sorted order. No case depends on the order
//! of keys inside one file.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use piper_plus_g2p::custom_dict::CustomDictionary;
use serde_json::Value;

const RUNTIME: &str = "rust";

static COUNTER: AtomicU32 = AtomicU32::new(0);

fn load_fixture() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .expect("repository root")
        .join("tests/fixtures/dictionary/apply_cases.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("cannot parse {}: {e}", path.display()))
}

fn supported_formats(fixture: &Value) -> Vec<String> {
    fixture["format_support"]
        .as_object()
        .expect("format_support")
        .iter()
        .filter(|(_, runtimes)| {
            runtimes
                .as_array()
                .expect("format_support list")
                .iter()
                .any(|r| r.as_str() == Some(RUNTIME))
        })
        .map(|(format, _)| format.clone())
        .collect()
}

/// A fresh directory for one case's dictionary files.
fn case_dir(case_id: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
        "piper_custom_dict_contract_{}_{}_{}",
        std::process::id(),
        id,
        case_id
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Writes the case's dictionaries and loads them, in order, into an empty
/// dictionary.
fn build_dictionary(case_id: &str, dictionaries: &[Value]) -> CustomDictionary {
    let dir = case_dir(case_id);
    let mut dict = CustomDictionary::new();
    for (i, d) in dictionaries.iter().enumerate() {
        let format = d["format"].as_str().expect("format");
        assert_eq!(format, "json", "{case_id}: Rust reads only json");
        let path = dir.join(format!("dict{i}.json"));
        std::fs::write(&path, serde_json::to_string(&d["content"]).unwrap()).unwrap();
        dict.load_dictionary(&path)
            .unwrap_or_else(|e| panic!("{case_id}: cannot load {}: {e}", path.display()));
    }
    let _ = std::fs::remove_dir_all(&dir);
    dict
}

#[test]
fn custom_dictionary_matches_python_fixture() {
    let fixture = load_fixture();
    assert_eq!(fixture["schema_version"], 1, "unknown schema_version");
    let formats = supported_formats(&fixture);
    assert!(
        formats.iter().any(|f| f == "json"),
        "format_support.json must list rust"
    );

    let cases = fixture["cases"].as_array().expect("cases");
    assert!(!cases.is_empty(), "fixture has no cases");

    let mut ran = 0;
    let mut failures = Vec::new();
    for case in cases {
        let id = case["id"].as_str().expect("case id");
        let dictionaries = case["dictionaries"].as_array().expect("dictionaries");
        let readable = dictionaries.iter().all(|d| {
            let format = d["format"].as_str().expect("format");
            formats.iter().any(|f| f == format)
        });
        if !readable {
            continue;
        }

        let dict = build_dictionary(id, dictionaries);
        for input in case["inputs"].as_array().expect("inputs") {
            let text = input["text"].as_str().expect("text");
            let expected = input["expected"].as_str().expect("expected");
            let actual = dict.apply_to_text(text);
            if actual != expected {
                failures.push(format!(
                    "{id}: text={text:?} expected={expected:?} actual={actual:?}"
                ));
            }
            ran += 1;
        }
    }

    assert!(ran > 0, "no fixture input ran");
    assert!(
        failures.is_empty(),
        "{} of {ran} inputs differ from apply_cases.json:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
