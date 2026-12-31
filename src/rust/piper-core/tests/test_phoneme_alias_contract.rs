//! Phoneme aliases in a model config (`docs/spec/phoneme-alias-contract.toml`).
//!
//! A model trained with phoneme aliases has `phoneme_id_aliases`
//! (`{alias key: canonical key}`) in its config, and every alias key is an
//! ordinary `phoneme_id_map` key with its canonical key's ids. The expected
//! values come from `tests/fixtures/phoneme_aliases/cases.json`, generated
//! from the training side (`scripts/build_phoneme_alias_fixture.py`).
//!
//! The tests load the small multilingual test model
//! (`test/models/multilingual-test-medium.onnx`) through `PiperVoice::load`
//! with a config written to a temp directory: the test model's config with
//! the fixture's `phoneme_id_map` and `phoneme_id_aliases`. They check, through
//! the production entries:
//!
//! - `[encoding]`: `token_cases` through `tokens_to_ids_and_prosody` (the
//!   encoder `PiperVoice` synthesizes with) and `text_cases` through
//!   `PiperVoice::phonemize_to_ids_with_language` give the fixture's ids;
//! - `[reverse_map]`: timing names (`voice::synthesis_timing`, which
//!   `PiperVoice::synthesize_with_timing` and the CLI use) skip alias keys:
//!   `reverse_map_collisions`;
//! - `[config]`: the three kinds of invalid `phoneme_id_aliases` are load
//!   errors (`piper-plus: config: phoneme_id_aliases: ...`);
//! - `[phoneme_silence]`: every `phoneme_silence_aliases` key in
//!   `SynthesisParams::phoneme_silence` is refused before any inference.
//!
//! Without the test model the tests that need it print `skip:` and return,
//! as the other model tests do.
//!
//! ```sh
//! cargo test -p piper-plus --features onnx --test test_phoneme_alias_contract
//! ```

#![cfg(feature = "onnx")]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use piper_plus::error::PiperError;
use piper_plus::phonemize::ProsodyInfo;
use piper_plus::{PiperVoice, SynthesisParams, SynthesisResult, tokens_to_ids_and_prosody};
use piper_plus_g2p::token_map::token_to_pua;
use serde_json::{Value, json};

const FIXTURE: &str = "tests/fixtures/phoneme_aliases/cases.json";

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .expect("repo root")
        .to_path_buf()
}

fn load_json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("cannot parse {}: {e}", path.display()))
}

fn fixture() -> Value {
    load_json(&repo_root().join(FIXTURE))
}

fn test_model() -> PathBuf {
    repo_root().join("test/models/multilingual-test-medium.onnx")
}

/// The fixture's `phoneme_id_aliases`: alias key -> canonical key.
fn aliases(doc: &Value) -> HashMap<String, String> {
    serde_json::from_value(doc["phoneme_id_aliases"].clone()).expect("phoneme_id_aliases")
}

/// The test model's config with the fixture's `phoneme_id_map`, and
/// `phoneme_id_aliases` set to `aliases` (left out when `None`).
fn alias_config(doc: &Value, aliases: Option<Value>) -> Value {
    let mut config = load_json(&repo_root().join("test/models/multilingual-test-medium.onnx.json"));
    config["phoneme_id_map"] = doc["phoneme_id_map"].clone();
    if let Some(aliases) = aliases {
        config["phoneme_id_aliases"] = aliases;
    }
    config
}

/// Write `config` to `dir` and load the test model with it.
fn load_with(dir: &Path, config: &Value) -> Result<PiperVoice, PiperError> {
    let path = dir.join("alias.onnx.json");
    std::fs::write(&path, serde_json::to_string(config).unwrap()).expect("write config");
    PiperVoice::load(&test_model(), Some(&path), "cpu")
}

/// The test model with the fixture's aliased config, or `None` (skip) when
/// the model is absent.
fn alias_voice(dir: &Path) -> Option<PiperVoice> {
    if !test_model().exists() {
        eprintln!("skip: {} not found", test_model().display());
        return None;
    }
    let doc = fixture();
    let config = alias_config(&doc, Some(doc["phoneme_id_aliases"].clone()));
    Some(load_with(dir, &config).expect("the aliased config loads"))
}

/// The English (CMU) and Chinese (pinyin) dictionaries, as `PiperVoice::load`
/// finds them next to a model.
fn dictionary_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../piper-plus-g2p/data")
}

/// A token as a Rust phonemizer returns it: its PUA codepoint when it has one.
fn as_phonemizer_token(token: &str) -> String {
    token_to_pua(token).map_or_else(|| token.to_owned(), String::from)
}

/// `[encoding]` `token_cases`: the encoder `PiperVoice` synthesizes with
/// writes the fixture's ids (an alias key encodes as its canonical id, a
/// comma as two PADs in a row, `?` as its own id).
#[test]
fn token_cases_encode_as_the_fixture() {
    let dir = tempfile::tempdir().unwrap();
    let Some(voice) = alias_voice(dir.path()) else {
        return;
    };
    let phonemizer = PiperVoice::create_phonemizer(voice.config(), Some(&dictionary_dir()))
        .expect("create_phonemizer");
    let doc = fixture();
    let cases = doc["token_cases"].as_array().expect("token_cases");
    assert!(!cases.is_empty());
    let mut failures = Vec::new();
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let tokens: Vec<String> = case["tokens"]
            .as_array()
            .expect("tokens")
            .iter()
            .map(|t| as_phonemizer_token(t.as_str().expect("token")))
            .collect();
        let expected: Vec<i64> = serde_json::from_value(case["phoneme_ids"].clone()).unwrap();
        let prosody: Vec<Option<ProsodyInfo>> = vec![None; tokens.len()];
        match tokens_to_ids_and_prosody(phonemizer.as_ref(), voice.config(), &tokens, &prosody, "$")
        {
            Ok((ids, _)) if ids == expected => {}
            Ok((ids, _)) => {
                failures.push(format!("{name}: expected {expected:?}\n  actual   {ids:?}"))
            }
            Err(e) => failures.push(format!("{name}: error {e}")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `[encoding]` `text_cases`: language + text through the G2P and the
/// model's map give the fixture's ids.
#[test]
fn text_cases_encode_as_the_fixture() {
    let dir = tempfile::tempdir().unwrap();
    let Some(voice) = alias_voice(dir.path()) else {
        return;
    };
    let doc = fixture();
    let cases = doc["text_cases"].as_array().expect("text_cases");
    assert!(!cases.is_empty());
    let mut failures = Vec::new();
    for case in cases {
        let language = case["language"].as_str().expect("language");
        let text = case["text"].as_str().expect("text");
        let expected: Vec<i64> = serde_json::from_value(case["phoneme_ids"].clone()).unwrap();
        match voice.phonemize_to_ids_with_language(text, Some(language)) {
            Ok(ids) if ids == expected => {}
            Ok(ids) => failures.push(format!(
                "{language} {text:?}: expected {expected:?}\n  actual   {ids:?}"
            )),
            Err(e) => failures.push(format!("{language} {text:?}: error {e}")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `[reverse_map]`: the timing names of the colliding ids are their
/// canonical keys (`reverse_map_collisions`). PAD / BOS / EOS have no timing
/// entry (`docs/spec/phoneme-timing-contract.toml` `[calculation.special_ids]`),
/// so the PAD id's name is checked on the reverse map the timing builds.
#[test]
fn timing_names_skip_alias_keys() {
    let dir = tempfile::tempdir().unwrap();
    let Some(voice) = alias_voice(dir.path()) else {
        return;
    };
    let doc = fixture();
    let collisions: Vec<(i64, String)> = doc["reverse_map_collisions"]
        .as_object()
        .expect("reverse_map_collisions")
        .iter()
        .map(|(id, name)| (id.parse().unwrap(), name.as_str().unwrap().to_owned()))
        .collect();
    assert!(!collisions.is_empty());

    // One synthesis result whose ids are every colliding id that has a
    // timing entry, between BOS and EOS.
    let named: Vec<&(i64, String)> = collisions
        .iter()
        .filter(|(id, _)| !piper_plus::timing::is_special_phoneme_id(*id))
        .collect();
    let mut ids = vec![1];
    ids.extend(named.iter().map(|(id, _)| *id));
    ids.push(2);
    let result = SynthesisResult {
        audio: vec![0; 256 * ids.len()],
        sample_rate: 22050,
        infer_seconds: 0.0,
        audio_seconds: 0.0,
        durations: Some(vec![1.0; ids.len()]),
        phoneme_ids: Some(ids),
        leading_silence_seconds: 0.0,
        front_trim_samples: 0,
    };
    let timing = piper_plus::voice::synthesis_timing(&result, voice.config())
        .expect("timing")
        .expect("durations given");
    let got: Vec<&str> = timing.phonemes.iter().map(|p| p.phoneme.as_str()).collect();
    let want: Vec<&str> = named.iter().map(|(_, name)| name.as_str()).collect();
    assert_eq!(got, want, "timing names of {named:?}");

    // The PAD id (and any other special id in the collisions) on the reverse
    // map the timing names come from.
    let reverse = piper_plus::timing::build_phoneme_id_reverse_map(
        &voice.config().phoneme_id_map_without_aliases(),
        None,
    );
    for (id, name) in &collisions {
        assert_eq!(reverse.get(id), Some(name), "reverse map name of id {id}");
    }

    // End to end: no alias key names a timing entry of a real synthesis.
    let alias_keys = aliases(&doc);
    let mut voice = voice;
    for case in doc["text_cases"].as_array().expect("text_cases") {
        let language = case["language"].as_str().unwrap();
        let text = case["text"].as_str().unwrap();
        let params = SynthesisParams {
            language_override: Some(language.to_owned()),
            noise_scale: 0.0,
            noise_w: 0.0,
            ..Default::default()
        };
        let (_, timing) = voice
            .synthesize_with_timing(text, &params)
            .unwrap_or_else(|e| panic!("{language} {text:?}: {e}"));
        let Some(timing) = timing else {
            eprintln!("skip: the test model has no durations output");
            return;
        };
        for entry in &timing.phonemes {
            assert!(
                !alias_keys.contains_key(&entry.phoneme),
                "{language} {text:?}: timing entry named by the alias key {:?}",
                entry.phoneme
            );
        }
    }
}

/// `[config]` `invalid`: a value that is not an object of string -> string,
/// a key missing from `phoneme_id_map`, an alias with other ids than its
/// canonical key, and a canonical key that is itself an alias (an alias
/// pointing at itself, a chain) are load errors.
#[test]
fn invalid_aliases_are_load_errors() {
    let dir = tempfile::tempdir().unwrap();
    let doc = fixture();
    let prefix = "piper-plus: config: phoneme_id_aliases: ";
    let cases = [
        ("an array", json!([[",", "_"]])),
        ("a non-string value", json!({",": 0})),
        ("an alias key missing from the map", json!({"@@@": "_"})),
        ("a canonical key missing from the map", json!({",": "@@@"})),
        ("other ids than the canonical key", json!({",": "a"})),
        ("an alias pointing at itself", json!({"#": "#"})),
        ("a chain of aliases", json!({",": ".", ".": "_"})),
    ];
    for (what, aliases) in cases {
        let config = alias_config(&doc, Some(aliases));
        match load_with(dir.path(), &config) {
            Ok(_) => panic!("{what}: loaded"),
            Err(PiperError::InvalidConfig { reason }) => {
                assert!(reason.starts_with(prefix), "{what}: {reason}");
                assert!(!reason.contains('\n'), "{what}: {reason}");
            }
            Err(other) => panic!("{what}: not a config error: {other}"),
        }
    }
}

/// `[phoneme_silence]` `alias_key`: a `--phoneme-silence` key that is an
/// alias is refused before synthesis, naming the key and its canonical key.
#[test]
fn phoneme_silence_alias_keys_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let Some(mut voice) = alias_voice(dir.path()) else {
        return;
    };
    let doc = fixture();
    let alias_keys = aliases(&doc);
    let keys = doc["phoneme_silence_aliases"]
        .as_array()
        .expect("phoneme_silence_aliases");
    assert!(!keys.is_empty());
    let runs = voice.engine().session_run_counter();
    for key in keys {
        let key = key.as_str().unwrap();
        let canonical = &alias_keys[key];
        let line = format!(
            "piper-plus: phoneme-silence: '{key}' is an alias of '{canonical}' in this model"
        );
        let params = SynthesisParams {
            language_override: Some("en".to_owned()),
            phoneme_silence: HashMap::from([(key.to_owned(), 0.3)]),
            ..Default::default()
        };
        let before = runs.load(Ordering::Relaxed);
        match voice.synthesize_with_params("Hello, world.", &params) {
            Err(PiperError::InvalidArgument { reason }) => assert_eq!(reason, line),
            Err(other) => panic!("{key:?}: {other}"),
            Ok(_) => panic!("{key:?}: synthesized"),
        }
        match voice.synthesize_stream("Hello, world.", &params).next() {
            Some(Err(PiperError::InvalidArgument { reason })) => assert_eq!(reason, line),
            Some(Err(other)) => panic!("{key:?} stream: {other}"),
            Some(Ok(_)) | None => panic!("{key:?} stream: not refused"),
        }
        assert_eq!(
            runs.load(Ordering::Relaxed),
            before,
            "{key:?}: no inference before the refusal"
        );
    }

    // The canonical key itself stays accepted.
    let params = SynthesisParams {
        language_override: Some("en".to_owned()),
        phoneme_silence: HashMap::from([("_".to_owned(), 0.0)]),
        noise_scale: 0.0,
        noise_w: 0.0,
        ..Default::default()
    };
    voice
        .synthesize_with_params("Hello, world.", &params)
        .expect("a canonical key is accepted");
}
