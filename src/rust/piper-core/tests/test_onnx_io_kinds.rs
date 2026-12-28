//! ONNX feed / output rule per model kind (`docs/spec/onnx-io-signature.toml`
//! `[runtime_feed]`).
//!
//! The runtime feeds exactly the inputs the graph declares, with the declared
//! dtype and width, and reads the outputs by name. The shared fixture
//! `tests/fixtures/onnx_io_kinds/cases.json` (built by `build_fixtures.py`
//! from `export_onnx.py`) holds one small ONNX and config per case, what each
//! case must give (`expect` audio / error, `warning`, `durations`), and the
//! values a runtime must feed (`expected_feed`, computed with the training
//! side `piper_train.ort_utils.build_conditioning_feed`, not copied from a
//! runtime).
//!
//! Every Rust entry point that runs the graph is driven on every case:
//! `OnnxEngine::synthesize` / `warmup`, `PiperVoice::synthesize_with_params`
//! (plain text and SSML), `synthesize_stream`, `synthesize_sentence_of_input`
//! and `warmup`, and `WasmVoice::synthesize_ids` /
//! `synthesize_ids_with_embedding` (the second feed in `wasm.rs`). After each
//! call the values the entry point fed (`last_conditioning_feed`, the value
//! the ONNX tensors are made from) are compared with `expected_feed`. The CLI
//! is covered in `piper-cli/tests`.
//!
//! ```sh
//! cargo test -p piper-plus --features onnx --test test_onnx_io_kinds
//! ```

#![cfg(feature = "onnx")]

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::Ordering;

use piper_plus::config::VoiceConfig;
use piper_plus::engine::{
    ConditioningFeed, DURATIONS_DTYPE_WARNING_PREFIX, OUTPUT_DTYPE_ERROR_PREFIX,
    OUTPUT_MISSING_ERROR_PREFIX, SPEAKER_EMBEDDING_WRONG_DIM_PREFIX,
};
use piper_plus::wasm::WasmVoice;
use piper_plus::{OnnxEngine, PiperError, PiperVoice, SynthesisParams, SynthesisRequest};
use serde_json::Value;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .expect("repo root")
        .to_path_buf()
}

fn fixture_doc() -> &'static Value {
    static DOC: OnceLock<Value> = OnceLock::new();
    DOC.get_or_init(|| {
        let path = repo_root().join("tests/fixtures/onnx_io_kinds/cases.json");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        serde_json::from_str(&text).expect("cases.json parses")
    })
}

/// What a case must give.
#[derive(Debug, Clone, PartialEq)]
enum Expect {
    Audio,
    /// The error prefix (`errors.<code>` in cases.json).
    Error(String),
    /// `"expect": "load-error"`: loading the voice fails with this prefix
    /// (no synthesis runs). Kept out of [`load_cases`].
    LoadError(String),
}

#[derive(Debug)]
struct Case {
    name: String,
    model: PathBuf,
    config: PathBuf,
    raw: Value,
    /// `speaker_embedding_width`: the width fed and checked (None = the graph
    /// has no speaker_embedding).
    width: Option<usize>,
    wrong_dim_width: Option<usize>,
    language_id: Option<i64>,
    language: Option<String>,
    expect: Expect,
    /// `"durations": "absent"`: the result carries no durations.
    durations_absent: bool,
    /// The graph declares a `durations` output.
    declares_durations: bool,
}

impl Case {
    fn declares(&self, input: &str) -> bool {
        self.raw["inputs"].get(input).is_some()
    }

    fn scenarios(&self) -> &serde_json::Map<String, Value> {
        let scenarios = self.raw["expected_feed"]
            .as_object()
            .expect("expected_feed");
        assert!(scenarios.contains_key("default"), "{}", self.name);
        scenarios
    }

    fn caller_embedding(&self) -> Option<Vec<f32>> {
        // cases.json `caller_embedding`: 1/sqrt(width) in every element.
        self.width
            .map(|w| vec![(1.0 / (w as f64).sqrt()) as f32; w])
    }
}

/// Copies of the fixture models and configs. OnnxEngine writes its
/// `.opt.onnx` cache next to the model, so loading the files in place would
/// write into tests/fixtures/onnx_io_kinds/ (the other runtimes' tests copy
/// or disable the cache too).
fn fixture_copy(root: &Path, rel: &str) -> PathBuf {
    static DIR: OnceLock<tempfile::TempDir> = OnceLock::new();
    let dir = DIR.get_or_init(|| tempfile::tempdir().expect("temp dir"));
    let src = root.join(rel);
    let dst = dir.path().join(src.file_name().expect("file name"));
    // Tests run in parallel: copy under a lock, so no test reads a file
    // another one is still writing.
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !dst.exists() {
        std::fs::copy(&src, &dst).unwrap_or_else(|e| panic!("copy {}: {e}", src.display()));
    }
    dst
}

/// The cases that load (`expect` audio / error).
fn load_cases() -> (Vec<i64>, Vec<Case>) {
    let (ids, cases) = all_cases();
    let cases = cases
        .into_iter()
        .filter(|c| !matches!(c.expect, Expect::LoadError(_)))
        .collect();
    (ids, cases)
}

/// The `expect: load-error` cases.
fn load_error_cases() -> Vec<Case> {
    let (_, cases) = all_cases();
    let cases: Vec<Case> = cases
        .into_iter()
        .filter(|c| matches!(c.expect, Expect::LoadError(_)))
        .collect();
    assert!(!cases.is_empty(), "cases.json has load-error cases");
    cases
}

fn all_cases() -> (Vec<i64>, Vec<Case>) {
    let root = repo_root();
    let doc = fixture_doc();
    assert_eq!(doc["schema_version"], 2, "cases.json schema_version");
    let phoneme_ids: Vec<i64> = doc["phoneme_ids"]
        .as_array()
        .expect("phoneme_ids")
        .iter()
        .map(|v| v.as_i64().expect("phoneme id"))
        .collect();
    let cases = doc["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .map(|c| Case {
            name: c["name"].as_str().expect("name").to_string(),
            model: fixture_copy(&root, c["model"].as_str().expect("model")),
            config: fixture_copy(&root, c["config"].as_str().expect("config")),
            raw: c.clone(),
            width: c["speaker_embedding_width"].as_u64().map(|d| d as usize),
            wrong_dim_width: c["wrong_dim_width"].as_u64().map(|d| d as usize),
            language_id: c["language_id"].as_i64(),
            language: c["language"].as_str().map(str::to_string),
            expect: match c["expect"].as_str().expect("expect") {
                "audio" => Expect::Audio,
                kind @ ("error" | "load-error") => {
                    let code = c["error"].as_str().expect("error code");
                    let prefix = doc["errors"][code]
                        .as_str()
                        .unwrap_or_else(|| panic!("errors.{code} in cases.json"))
                        .to_string();
                    if kind == "error" {
                        Expect::Error(prefix)
                    } else {
                        Expect::LoadError(prefix)
                    }
                }
                other => panic!("unknown expect {other:?}"),
            },
            durations_absent: c["durations"] == "absent",
            declares_durations: c["outputs"].get("durations").is_some(),
        })
        .collect::<Vec<_>>();
    assert_eq!(cases.len(), 13, "cases.json has 13 cases");
    (phoneme_ids, cases)
}

/// Compare the values an entry point fed with `expected` (an
/// `expected_feed.<scenario>` object): the same set of inputs, and for each
/// the shape, the dtype and the values (`fill` = every element, or `values`).
fn assert_feed_matches(entry: &str, case: &Case, actual: &ConditioningFeed, expected: &Value) {
    let actual = serde_json::to_value(actual).expect("feed to json");
    assert_feed_json_matches(entry, &case.name, &actual, expected);
}

fn assert_feed_json_matches(entry: &str, case: &str, actual: &Value, expected: &Value) {
    let as_u64s = |v: &Value| -> Vec<u64> {
        v.as_array()
            .expect("array")
            .iter()
            .map(|x| x.as_u64().expect("u64"))
            .collect()
    };
    for name in ["sid", "lid", "speaker_embedding", "speaker_embedding_mask"] {
        match (expected.get(name), actual.get(name)) {
            (None, None) => {}
            (Some(want), None) => panic!("{entry} [{case}]: {name} not fed; expected {want}"),
            (None, Some(_)) => panic!("{entry} [{case}]: {name} fed but not expected"),
            (Some(want), Some(got)) => {
                let want_shape = as_u64s(&want["shape"]);
                assert_eq!(
                    as_u64s(&got["shape"]),
                    want_shape,
                    "{entry} [{case}]: {name} shape"
                );
                let got_values = got["values"].as_array().expect("values");
                let n: u64 = want_shape.iter().product();
                assert_eq!(
                    got_values.len() as u64,
                    n,
                    "{entry} [{case}]: {name} length"
                );
                let want_values: Vec<f64> = match want.get("fill") {
                    Some(fill) => vec![fill.as_f64().expect("fill"); n as usize],
                    None => want["values"]
                        .as_array()
                        .expect("values")
                        .iter()
                        .map(|v| v.as_f64().expect("value"))
                        .collect(),
                };
                for (i, (g, w)) in got_values.iter().zip(&want_values).enumerate() {
                    let g = g.as_f64().expect("number");
                    assert!(
                        (g - w).abs() <= 1e-6,
                        "{entry} [{case}]: {name}[{i}] = {g}, expected {w}"
                    );
                }
                // dtype: int64 inputs are fed as integers, float32 as floats.
                let is_int = want["dtype"] == "int64";
                assert_eq!(
                    got_values.iter().all(Value::is_i64),
                    is_int,
                    "{entry} [{case}]: {name} dtype (expected {})",
                    want["dtype"]
                );
            }
        }
    }
}

/// `expected_feed.default` with `lid` 0: a warmup passes no language.
fn warmup_feed(case: &Case) -> Value {
    let mut feed = case.scenarios()["default"].clone();
    if let Some(lid) = feed.get_mut("lid") {
        lid["fill"] = 0.into();
    }
    feed
}

fn assert_error_prefix<T: std::fmt::Debug>(
    entry: &str,
    case: &Case,
    prefix: &str,
    result: Result<T, PiperError>,
) {
    let msg = match result {
        Err(PiperError::Inference(msg)) => msg,
        Err(PiperError::InvalidArgument { reason }) => reason,
        other => panic!(
            "{entry} [{}]: expected an error {prefix:?}, got {other:?}",
            case.name
        ),
    };
    assert!(
        msg.starts_with(prefix),
        "{entry} [{}]: error must start with {prefix:?}, got {msg:?}",
        case.name
    );
}

type Outcome = Result<(Vec<i16>, Option<Vec<f32>>), PiperError>;

/// The result of an entry point on a case: audio for an `audio` case (with
/// durations unless the graph has none or the case says `absent`), the
/// case's error otherwise. `check_durations` is false for results that never
/// carry durations (SSML joins segments).
fn check_outcome(entry: &str, case: &Case, result: Outcome, check_durations: bool) {
    match &case.expect {
        Expect::Error(prefix) => assert_error_prefix(entry, case, prefix, result),
        Expect::LoadError(_) => panic!("{entry} [{}]: a load-error case ran", case.name),
        Expect::Audio => {
            let (audio, durations) =
                result.unwrap_or_else(|e| panic!("{entry} [{}]: {e}", case.name));
            assert!(!audio.is_empty(), "{entry} [{}]: empty audio", case.name);
            if !check_durations {
                return;
            }
            if case.durations_absent || !case.declares_durations {
                assert!(
                    durations.is_none(),
                    "{entry} [{}]: durations must be absent, got {durations:?}",
                    case.name
                );
            } else {
                assert!(
                    durations.is_some_and(|d| !d.is_empty()),
                    "{entry} [{}]: durations expected",
                    case.name
                );
            }
        }
    }
}

fn load_engine(case: &Case) -> OnnxEngine {
    let config = VoiceConfig::load(&case.config)
        .unwrap_or_else(|e| panic!("VoiceConfig::load {}: {e}", case.name));
    OnnxEngine::load(&case.model, &config, "cpu")
        .unwrap_or_else(|e| panic!("OnnxEngine::load {}: {e}", case.name))
}

fn load_voice(case: &Case) -> PiperVoice {
    PiperVoice::load(&case.model, Some(&case.config), "cpu")
        .unwrap_or_else(|e| panic!("PiperVoice::load {}: {e}", case.name))
}

fn load_wasm(case: &Case) -> WasmVoice {
    let model = std::fs::read(&case.model).expect("model bytes");
    let config = std::fs::read_to_string(&case.config).expect("config");
    WasmVoice::load_from_bytes(&model, &config)
        .unwrap_or_else(|e| panic!("WasmVoice::load_from_bytes {}: {e}", case.name))
}

#[test]
fn prefixes_match_the_contract() {
    let spec = std::fs::read_to_string(repo_root().join("docs/spec/onnx-io-signature.toml"))
        .expect("read onnx-io-signature.toml");
    for (key, value) in [
        ("audio_dtype_error", OUTPUT_DTYPE_ERROR_PREFIX),
        ("audio_missing_error", OUTPUT_MISSING_ERROR_PREFIX),
        ("durations_dtype_warning", DURATIONS_DTYPE_WARNING_PREFIX),
        (
            "speaker_embedding_width_error",
            SPEAKER_EMBEDDING_WRONG_DIM_PREFIX,
        ),
    ] {
        assert!(
            spec.contains(&format!("{key} = \"{value}\"")),
            "{value:?} must equal [runtime_feed] {key}"
        );
    }
    let doc = fixture_doc();
    assert_eq!(doc["errors"]["output-dtype"], OUTPUT_DTYPE_ERROR_PREFIX);
    assert_eq!(doc["errors"]["output-missing"], OUTPUT_MISSING_ERROR_PREFIX);
    assert_eq!(
        doc["errors"]["speaker-embedding-wrong-dim"],
        SPEAKER_EMBEDDING_WRONG_DIM_PREFIX
    );
    assert_eq!(
        doc["warnings"]["durations-dtype"],
        DURATIONS_DTYPE_WARNING_PREFIX
    );
}

/// Every case loads through every loader (`config_gates_load = false`: a
/// config with num_speakers 1 and a graph with sid, or without
/// language_id_map and a graph with lid, loads), and the capabilities follow
/// the graph.
#[test]
fn every_case_loads_and_capabilities_follow_the_graph() {
    let (_, cases) = load_cases();
    for case in &cases {
        let engine = load_engine(case);
        let caps = engine.capabilities();
        assert_eq!(caps.has_sid, case.declares("sid"), "{}", case.name);
        assert_eq!(caps.has_lid, case.declares("lid"), "{}", case.name);
        assert_eq!(
            caps.has_speaker_embedding,
            case.declares("speaker_embedding"),
            "{}",
            case.name
        );
        assert_eq!(
            caps.has_speaker_embedding_mask,
            case.declares("speaker_embedding_mask"),
            "{}",
            case.name
        );
        if let Some(width) = case.width {
            assert_eq!(caps.speaker_embedding_dim, width, "{}", case.name);
        }
        let _ = load_voice(case);
        let wasm = load_wasm(case);
        let caps = wasm.capabilities();
        assert_eq!(caps.has_sid, case.declares("sid"), "{}", case.name);
        assert_eq!(caps.has_lid, case.declares("lid"), "{}", case.name);
        assert_eq!(
            caps.has_speaker_embedding,
            case.declares("speaker_embedding"),
            "{}",
            case.name
        );
        assert_eq!(
            caps.has_speaker_embedding_mask,
            case.declares("speaker_embedding_mask"),
            "{}",
            case.name
        );
        if let Some(width) = case.width {
            assert_eq!(caps.speaker_embedding_dim, width, "{}", case.name);
        }
    }
}

/// `OnnxEngine::synthesize` (the phoneme-ID API) in every scenario of
/// `expected_feed`.
#[test]
fn engine_synthesize_feeds_expected_values_every_case() {
    let (ids, cases) = load_cases();
    for case in &cases {
        let mut engine = load_engine(case);
        for (scenario, expected) in case.scenarios() {
            let mut request = SynthesisRequest {
                phoneme_ids: ids.clone(),
                language_id: case.language_id,
                ..SynthesisRequest::default()
            };
            match scenario.as_str() {
                "default" => {}
                "with_embedding" => request.speaker_embedding = case.caller_embedding(),
                "with_speaker_id_1" => request.speaker_id = Some(1),
                other => panic!("unknown scenario {other}"),
            }
            let entry = format!("OnnxEngine::synthesize({scenario})");
            let result = engine.synthesize(&request);
            check_outcome(&entry, case, result.map(|r| (r.audio, r.durations)), true);
            let feed = engine
                .last_conditioning_feed()
                .unwrap_or_else(|| panic!("{entry} [{}]: no feed", case.name));
            assert_feed_matches(&entry, case, feed, expected);
        }
    }
}

/// The feed for a speaker id of 1 together with the caller embedding
/// (`[runtime_feed]`: `sid` is fed whenever declared, also with an
/// embedding): `expected_feed.with_embedding` with the `sid` of
/// `expected_feed.with_speaker_id_1`. A graph without `sid` gets
/// `with_embedding` as it is (the id is not used).
fn id_and_embedding_feed(case: &Case) -> Value {
    let scenarios = case.scenarios();
    let mut feed = scenarios["with_embedding"].clone();
    match scenarios
        .get("with_speaker_id_1")
        .and_then(|f| f.get("sid"))
    {
        Some(sid) => feed["sid"] = sid.clone(),
        None => assert!(
            !case.declares("sid"),
            "[{}] declares sid but lists no with_speaker_id_1",
            case.name
        ),
    }
    feed
}

/// A speaker id and a speaker embedding together are not refused: every
/// entry point that takes both feeds `sid` = the id (when the graph
/// declares it), the embedding and mask 1 (#426 / `[runtime_feed]`; the
/// training side `build_conditioning_feed` takes both too).
#[test]
fn speaker_id_with_embedding_feeds_both_every_case() {
    let (ids, cases) = load_cases();
    let mut ran = 0;
    let mut with_sid = 0;
    for case in cases.iter().filter(|c| c.width.is_some()) {
        let expected = id_and_embedding_feed(case);
        let embedding = case.caller_embedding().expect("width");

        let mut engine = load_engine(case);
        let entry = "OnnxEngine::synthesize(id+embedding)";
        let result = engine.synthesize(&SynthesisRequest {
            phoneme_ids: ids.clone(),
            language_id: case.language_id,
            speaker_id: Some(1),
            speaker_embedding: Some(embedding.clone()),
            ..SynthesisRequest::default()
        });
        check_outcome(entry, case, result.map(|r| (r.audio, r.durations)), true);
        let feed = engine
            .last_conditioning_feed()
            .unwrap_or_else(|| panic!("{entry} [{}]: no feed", case.name));
        assert_feed_matches(entry, case, feed, &expected);

        let mut voice = load_voice(case);
        let params = SynthesisParams {
            speaker_id: Some(1),
            speaker_embedding: Some(embedding.clone()),
            language_override: case.language.clone(),
            ..SynthesisParams::default()
        };
        let check = |entry: &str, voice: &PiperVoice, result: Outcome, durations: bool| {
            let entry = format!("{entry}(id+embedding)");
            check_outcome(&entry, case, result, durations);
            let feed = voice
                .engine()
                .last_conditioning_feed()
                .unwrap_or_else(|| panic!("{entry} [{}]: no feed", case.name));
            assert_feed_matches(&entry, case, feed, &expected);
        };
        let r = voice.synthesize_with_params("hello world", &params);
        check(
            "PiperVoice::synthesize_with_params",
            &voice,
            r.map(|r| (r.audio, r.durations)),
            true,
        );
        let r = voice.synthesize_with_params("<speak>hello world</speak>", &params);
        check(
            "PiperVoice::synthesize_with_params(ssml)",
            &voice,
            r.map(|r| (r.audio, r.durations)),
            false,
        );
        let r = voice
            .synthesize_stream("hello world.", &params)
            .next()
            .expect("one chunk")
            .map(|c| (c.result.audio, c.result.durations));
        check("PiperVoice::synthesize_stream", &voice, r, true);
        let r = voice.synthesize_sentence_of_input("hello world.", &params, false);
        check(
            "PiperVoice::synthesize_sentence_of_input",
            &voice,
            r.map(|r| (r.audio, r.durations)),
            true,
        );

        let mut wasm = load_wasm(case);
        let entry = "WasmVoice::synthesize_ids_with_embedding(id+embedding)";
        let result = wasm.synthesize_ids_with_embedding(
            &ids,
            Some(1),
            case.language_id,
            Some(&embedding),
            0.667,
            1.0,
            0.8,
        );
        match &case.expect {
            Expect::Error(prefix) => assert_error_prefix(entry, case, prefix, result),
            Expect::LoadError(_) => unreachable!("filtered out by load_cases"),
            Expect::Audio => {
                let r = result.unwrap_or_else(|e| panic!("{entry} [{}]: {e}", case.name));
                assert!(!r.audio_samples.is_empty(), "{entry} [{}]", case.name);
            }
        }
        let feed = wasm
            .last_conditioning_feed()
            .unwrap_or_else(|| panic!("{entry} [{}]: no feed", case.name));
        assert_feed_matches(entry, case, feed, &expected);

        ran += 1;
        if case.declares("sid") {
            with_sid += 1;
        }
    }
    assert!(ran >= 8, "expected the embedding cases");
    assert!(
        with_sid >= 2,
        "expected fixture-426-sid-mask and sid-single-speaker-config"
    );
}

/// An embedding whose width is not the graph's is refused before the
/// session runs, through every entry point that takes an embedding.
#[test]
fn wrong_dim_embedding_is_refused_before_the_session_runs() {
    let (ids, cases) = load_cases();
    let mut ran = 0;
    for case in &cases {
        let Some(wrong) = case.wrong_dim_width else {
            continue;
        };
        for len in [wrong, case.width.expect("width") - 1] {
            let embedding = vec![0.05_f32; len];

            let mut engine = load_engine(case);
            let runs = engine.session_run_counter();
            let result = engine.synthesize(&SynthesisRequest {
                phoneme_ids: ids.clone(),
                language_id: case.language_id,
                speaker_embedding: Some(embedding.clone()),
                ..SynthesisRequest::default()
            });
            assert_error_prefix(
                "OnnxEngine::synthesize",
                case,
                SPEAKER_EMBEDDING_WRONG_DIM_PREFIX,
                result,
            );
            assert_eq!(
                runs.load(Ordering::SeqCst),
                0,
                "[{}] the session must not run",
                case.name
            );

            let mut voice = load_voice(case);
            let params = SynthesisParams {
                speaker_embedding: Some(embedding.clone()),
                language_override: case.language.clone(),
                ..SynthesisParams::default()
            };
            assert_error_prefix(
                "PiperVoice::synthesize_with_params",
                case,
                SPEAKER_EMBEDDING_WRONG_DIM_PREFIX,
                voice.synthesize_with_params("hello", &params),
            );
            assert_error_prefix(
                "PiperVoice::synthesize_with_params(ssml)",
                case,
                SPEAKER_EMBEDDING_WRONG_DIM_PREFIX,
                voice.synthesize_with_params("<speak>hello</speak>", &params),
            );
            let first = voice.synthesize_stream("hello. world.", &params).next();
            assert_error_prefix(
                "PiperVoice::synthesize_stream",
                case,
                SPEAKER_EMBEDDING_WRONG_DIM_PREFIX,
                first.expect("one chunk").map(|c| c.result.audio),
            );
            assert_eq!(
                voice.engine().session_run_counter().load(Ordering::SeqCst),
                0,
                "[{}] the session must not run",
                case.name
            );

            let mut wasm = load_wasm(case);
            assert_error_prefix(
                "WasmVoice::synthesize_ids_with_embedding",
                case,
                SPEAKER_EMBEDDING_WRONG_DIM_PREFIX,
                wasm.synthesize_ids_with_embedding(
                    &ids,
                    None,
                    case.language_id,
                    Some(&embedding),
                    0.667,
                    1.0,
                    0.8,
                ),
            );
        }
        ran += 1;
    }
    assert!(ran >= 8, "expected the embedding cases in cases.json");
}

/// Warmup passes no language / speaker: lid 0, sid 0, the zero embedding and
/// mask 0 are still fed. A case whose outputs are wrong fails the warmup
/// with that error instead of misreading the audio or panicking (the CLI
/// logs it and goes on), through both `OnnxEngine::warmup` and
/// `PiperVoice::warmup`.
#[test]
fn engine_and_voice_warmup_every_case() {
    let (_, cases) = load_cases();
    for case in &cases {
        let mut engine = load_engine(case);
        let result = engine.warmup(1);
        match &case.expect {
            Expect::Error(prefix) => {
                assert_error_prefix("OnnxEngine::warmup", case, prefix, result)
            }
            Expect::LoadError(_) => unreachable!("filtered out by load_cases"),
            Expect::Audio => {
                result.unwrap_or_else(|e| panic!("OnnxEngine::warmup {}: {e}", case.name))
            }
        }
        assert_feed_matches(
            "OnnxEngine::warmup",
            case,
            engine.last_conditioning_feed().expect("feed"),
            &warmup_feed(case),
        );

        let mut voice = load_voice(case);
        let result = voice.warmup(1);
        match &case.expect {
            Expect::Error(prefix) => {
                assert_error_prefix("PiperVoice::warmup", case, prefix, result)
            }
            Expect::LoadError(_) => unreachable!("filtered out by load_cases"),
            Expect::Audio => {
                result.unwrap_or_else(|e| panic!("PiperVoice::warmup {}: {e}", case.name))
            }
        }
        assert_feed_matches(
            "PiperVoice::warmup",
            case,
            voice.engine().last_conditioning_feed().expect("feed"),
            &warmup_feed(case),
        );
    }
}

/// The text entry points of `PiperVoice` (plain text, SSML, the sentence
/// stream and `synthesize_sentence_of_input`) on every case, with the
/// case's language: the feed is the case's `expected_feed`.
#[test]
fn voice_text_entry_points_feed_expected_values_every_case() {
    let (_, cases) = load_cases();
    for case in &cases {
        let mut voice = load_voice(case);
        for (scenario, expected) in case.scenarios() {
            let mut params = SynthesisParams {
                language_override: case.language.clone(),
                ..SynthesisParams::default()
            };
            match scenario.as_str() {
                "default" => {}
                "with_embedding" => params.speaker_embedding = case.caller_embedding(),
                "with_speaker_id_1" => params.speaker_id = Some(1),
                other => panic!("unknown scenario {other}"),
            }
            let check = |entry: &str, voice: &PiperVoice, result: Outcome, durations: bool| {
                let entry = format!("{entry}({scenario})");
                check_outcome(&entry, case, result, durations);
                let feed = voice
                    .engine()
                    .last_conditioning_feed()
                    .unwrap_or_else(|| panic!("{entry} [{}]: no feed", case.name));
                assert_feed_matches(&entry, case, feed, expected);
            };

            let r = voice.synthesize_with_params("hello world", &params);
            check(
                "PiperVoice::synthesize_with_params",
                &voice,
                r.map(|r| (r.audio, r.durations)),
                true,
            );

            let r = voice.synthesize_with_params(
                "<speak>hello <break time=\"100ms\"/> world</speak>",
                &params,
            );
            check(
                "PiperVoice::synthesize_with_params(ssml)",
                &voice,
                r.map(|r| (r.audio, r.durations)),
                false,
            );

            let r = voice
                .synthesize_stream("hello world.", &params)
                .next()
                .expect("one chunk")
                .map(|c| (c.result.audio, c.result.durations));
            check("PiperVoice::synthesize_stream", &voice, r, true);

            let r = voice.synthesize_sentence_of_input("hello world.", &params, false);
            check(
                "PiperVoice::synthesize_sentence_of_input",
                &voice,
                r.map(|r| (r.audio, r.durations)),
                true,
            );
        }
    }
}

/// The second feed (`wasm.rs`) in every scenario of `expected_feed`.
#[test]
fn wasm_feeds_expected_values_every_case() {
    let (ids, cases) = load_cases();
    for case in &cases {
        let mut voice = load_wasm(case);
        for (scenario, expected) in case.scenarios() {
            let (entry, result) = match scenario.as_str() {
                "default" => (
                    "WasmVoice::synthesize_ids",
                    voice.synthesize_ids(&ids, None, case.language_id, 0.667, 1.0, 0.8),
                ),
                "with_embedding" => {
                    let emb = case.caller_embedding().expect("width");
                    (
                        "WasmVoice::synthesize_ids_with_embedding",
                        voice.synthesize_ids_with_embedding(
                            &ids,
                            None,
                            case.language_id,
                            Some(&emb),
                            0.667,
                            1.0,
                            0.8,
                        ),
                    )
                }
                "with_speaker_id_1" => (
                    "WasmVoice::synthesize_ids",
                    voice.synthesize_ids(&ids, Some(1), case.language_id, 0.667, 1.0, 0.8),
                ),
                other => panic!("unknown scenario {other}"),
            };
            let entry = format!("{entry}({scenario})");
            // WasmVoice does not read durations.
            match &case.expect {
                Expect::Error(prefix) => assert_error_prefix(&entry, case, prefix, result),
                Expect::LoadError(_) => unreachable!("filtered out by load_cases"),
                Expect::Audio => {
                    let r = result.unwrap_or_else(|e| panic!("{entry} [{}]: {e}", case.name));
                    assert!(!r.audio_samples.is_empty(), "{entry} [{}]", case.name);
                }
            }
            let feed = voice
                .last_conditioning_feed()
                .unwrap_or_else(|| panic!("{entry} [{}]: no feed", case.name));
            assert_feed_matches(&entry, case, feed, expected);
        }
    }
}

/// An embedding for a graph that does not declare `speaker_embedding` is
/// not fed (the graph would reject an undeclared input), and is not a
/// wrong-dim error either.
#[test]
fn embedding_for_a_graph_without_the_input_is_not_fed() {
    let (ids, cases) = load_cases();
    let mut ran = 0;
    for case in cases
        .iter()
        .filter(|c| c.width.is_none() && c.expect == Expect::Audio)
    {
        let embedding = vec![0.1_f32; 100];
        let mut voice = load_wasm(case);
        voice
            .synthesize_ids_with_embedding(
                &ids,
                None,
                case.language_id,
                Some(&embedding),
                0.667,
                1.0,
                0.8,
            )
            .unwrap_or_else(|e| panic!("{}: {e}", case.name));
        let feed = voice.last_conditioning_feed().unwrap();
        assert!(feed.speaker_embedding.is_none(), "{}", case.name);
        assert!(feed.speaker_embedding_mask.is_none(), "{}", case.name);

        let mut engine = load_engine(case);
        engine
            .synthesize(&SynthesisRequest {
                phoneme_ids: ids.clone(),
                language_id: case.language_id,
                speaker_embedding: Some(embedding),
                ..SynthesisRequest::default()
            })
            .unwrap_or_else(|e| panic!("{}: {e}", case.name));
        let feed = engine.last_conditioning_feed().unwrap();
        assert!(feed.speaker_embedding.is_none(), "{}", case.name);
        assert!(feed.speaker_embedding_mask.is_none(), "{}", case.name);
        ran += 1;
    }
    assert!(ran >= 3, "expected kinds without speaker_embedding");
}

/// `expect: load-error` (`symbolic-embedding-width-no-config-dim`): a
/// symbolic `speaker_embedding` width and no config.json
/// `speaker_embedding_dim` fails the load of every public loader with the
/// case's error (`piper-plus: speaker_embedding: dim-unknown`), instead of
/// assuming 192. The config itself reads.
#[test]
fn load_error_cases_fail_every_loader() {
    for case in load_error_cases() {
        let Expect::LoadError(prefix) = &case.expect else {
            unreachable!()
        };
        let config = VoiceConfig::load(&case.config)
            .unwrap_or_else(|e| panic!("VoiceConfig::load {}: {e}", case.name));
        let model = std::fs::read(&case.model).expect("model bytes");
        let config_json = std::fs::read_to_string(&case.config).expect("config");
        for (entry, err) in [
            (
                "OnnxEngine::load",
                OnnxEngine::load(&case.model, &config, "cpu").err(),
            ),
            (
                "PiperVoice::load",
                PiperVoice::load(&case.model, Some(&case.config), "cpu").err(),
            ),
            (
                "WasmVoice::load_from_bytes",
                WasmVoice::load_from_bytes(&model, &config_json).err(),
            ),
        ] {
            match err {
                Some(PiperError::ModelLoad(message)) => assert!(
                    message.starts_with(prefix.as_str()),
                    "{entry} [{}]: {message:?} must start with {prefix:?}",
                    case.name
                ),
                other => panic!(
                    "{entry} [{}]: expected ModelLoad({prefix:?}...), got {other:?}",
                    case.name
                ),
            }
        }
    }
}

/// A copy of `case`'s model in its own directory (the engine writes its
/// `.opt.onnx` cache next to the model) and its config.json with the
/// top-level `speaker_embedding_dim` set to `dim` (`None` removes the key).
fn with_config_dim(case: &Case, dim: Option<Value>) -> (tempfile::TempDir, PathBuf, String) {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = dir.path().join("model.onnx");
    std::fs::copy(&case.model, &model).expect("copy model");
    let mut config: Value =
        serde_json::from_str(&std::fs::read_to_string(&case.config).expect("config"))
            .expect("config json");
    match dim {
        Some(dim) => config["speaker_embedding_dim"] = dim,
        None => {
            config
                .as_object_mut()
                .unwrap()
                .remove("speaker_embedding_dim");
        }
    }
    let config = serde_json::to_string(&config).unwrap();
    std::fs::write(dir.path().join("model.onnx.json"), &config).expect("write config");
    (dir, model, config)
}

/// Load `model` with `config` through `OnnxEngine::load`, `PiperVoice::load`
/// and `WasmVoice::load_from_bytes`: the resolved width of each, or the
/// error message.
fn load_width_everywhere(model: &Path, config: &str) -> Vec<(&'static str, Result<usize, String>)> {
    let config_path = model.with_extension("onnx.json");
    let message = |e: PiperError| match e {
        PiperError::ModelLoad(m) => m,
        other => format!("not ModelLoad: {other:?}"),
    };
    let voice_config = VoiceConfig::load(&config_path).expect("config reads");
    vec![
        (
            "OnnxEngine::load",
            OnnxEngine::load(model, &voice_config, "cpu")
                .map(|e| e.capabilities().speaker_embedding_dim)
                .map_err(message),
        ),
        (
            "PiperVoice::load",
            PiperVoice::load(model, Some(&config_path), "cpu")
                .map(|v| v.engine().capabilities().speaker_embedding_dim)
                .map_err(message),
        ),
        (
            "WasmVoice::load_from_bytes",
            WasmVoice::load_from_bytes(&std::fs::read(model).unwrap(), config)
                .map(|v| v.capabilities().speaker_embedding_dim)
                .map_err(message),
        ),
    ]
}

/// The load-time width rule (Issue #1082, `resolve_speaker_embedding_dim`)
/// on every loader: a static graph width is checked against config.json
/// `speaker_embedding_dim` (`config-dim-mismatch`); a symbolic one takes the
/// config value, whatever it is (no 192); a config value that is not a
/// positive JSON integer is `invalid-config-dim`; a graph without
/// `speaker_embedding` ignores the key.
#[test]
fn speaker_embedding_dim_is_resolved_at_load_on_every_loader() {
    use serde_json::json;
    let (_, cases) = load_cases();
    let symbolic = cases
        .iter()
        .find(|c| c.name == "symbolic-embedding-width")
        .expect("symbolic-embedding-width");
    let fixed = cases
        .iter()
        .find(|c| {
            c.width.is_some()
                && c.raw["speaker_embedding_dim"].is_u64()
                && c.expect == Expect::Audio
        })
        .expect("a case with a fixed width");
    let fixed_width = fixed.width.unwrap();
    let absent = cases
        .iter()
        .find(|c| c.width.is_none() && c.expect == Expect::Audio)
        .expect("a case without speaker_embedding");

    let expect_ok = |case: &Case, dim: Option<Value>, want: usize| {
        let (_dir, model, config) = with_config_dim(case, dim.clone());
        for (entry, got) in load_width_everywhere(&model, &config) {
            assert_eq!(got, Ok(want), "{entry} [{}] config dim {dim:?}", case.name);
        }
    };
    let expect_err = |case: &Case, dim: Option<Value>, code: &str| {
        let (_dir, model, config) = with_config_dim(case, dim.clone());
        let prefix = format!("piper-plus: speaker_embedding: {code} (");
        for (entry, got) in load_width_everywhere(&model, &config) {
            match got {
                Err(m) if m.starts_with(&prefix) => {}
                other => panic!(
                    "{entry} [{}] config dim {dim:?}: expected {prefix:?}, got {other:?}",
                    case.name
                ),
            }
        }
    };

    // Fixed width: the graph's, checked against the config.
    expect_ok(fixed, None, fixed_width);
    expect_ok(fixed, Some(json!(fixed_width)), fixed_width);
    expect_err(fixed, Some(json!(fixed_width + 1)), "config-dim-mismatch");
    // Symbolic width: the config value (also one other than 192).
    expect_ok(symbolic, Some(json!(192)), 192);
    expect_ok(symbolic, Some(json!(100)), 100);
    expect_err(symbolic, None, "dim-unknown");
    // `null` is the same as no key.
    expect_err(symbolic, Some(Value::Null), "dim-unknown");
    // Not a positive JSON integer: invalid-config-dim, not a parser error.
    for bad in [
        json!(0),
        json!(-1),
        json!(192.5),
        json!("192"),
        json!(true),
        json!([192]),
    ] {
        expect_err(symbolic, Some(bad.clone()), "invalid-config-dim");
        expect_err(fixed, Some(bad), "invalid-config-dim");
    }
    // No speaker_embedding input: no width, the key is ignored.
    for any in [None, Some(json!(192)), Some(json!("192")), Some(json!(0))] {
        expect_ok(absent, any, 0);
    }
}

/// With a symbolic width the resolved config value is the width of the zero
/// fallback and of the `wrong-dim` check on `OnnxEngine::synthesize` and
/// `WasmVoice`: a config of 100 refuses a 192-value embedding before the
/// session runs (no 192 is assumed).
#[test]
fn symbolic_width_follows_the_config_value_on_synthesis() {
    use serde_json::json;
    let (ids, cases) = load_cases();
    let symbolic = cases
        .iter()
        .find(|c| c.name == "symbolic-embedding-width")
        .expect("symbolic-embedding-width");
    let (_dir, model, config) = with_config_dim(symbolic, Some(json!(100)));
    let voice_config = VoiceConfig::load(&model.with_extension("onnx.json")).unwrap();
    let mut engine = OnnxEngine::load(&model, &voice_config, "cpu").unwrap();
    let result = engine.synthesize(&SynthesisRequest {
        phoneme_ids: ids.clone(),
        language_id: symbolic.language_id,
        speaker_embedding: Some(vec![0.1; 192]),
        ..SynthesisRequest::default()
    });
    assert_error_prefix(
        "OnnxEngine::synthesize",
        symbolic,
        SPEAKER_EMBEDDING_WRONG_DIM_PREFIX,
        result,
    );
    assert!(
        engine.last_conditioning_feed().is_none(),
        "the session must not run"
    );

    let mut wasm = WasmVoice::load_from_bytes(&std::fs::read(&model).unwrap(), &config).unwrap();
    let result = wasm.synthesize_ids_with_embedding(
        &ids,
        None,
        symbolic.language_id,
        Some(&[0.1; 192]),
        0.667,
        1.0,
        0.8,
    );
    assert_error_prefix(
        "WasmVoice::synthesize_ids_with_embedding",
        symbolic,
        SPEAKER_EMBEDDING_WRONG_DIM_PREFIX,
        result,
    );
}

/// A copy of `case`'s model in its own directory and its config.json without
/// `num_languages` (the fixture files are not edited).
fn without_num_languages(case: &Case) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().expect("temp dir");
    let model = dir.path().join("model.onnx");
    std::fs::copy(&case.model, &model).expect("copy model");
    let mut config: Value =
        serde_json::from_str(&std::fs::read_to_string(&case.config).expect("config"))
            .expect("config json");
    config.as_object_mut().unwrap().remove("num_languages");
    std::fs::write(
        dir.path().join("model.onnx.json"),
        serde_json::to_string(&config).unwrap(),
    )
    .expect("write config");
    (dir, model)
}

/// `[runtime_feed]` lid / `config_gates_load = false`: the lid of the text
/// entry points is the caller's language looked up in `language_id_map`
/// (else the language the text is detected as), whether or not the config
/// has `num_languages`. Every audio case that declares lid and names a
/// language runs with `num_languages` removed from its config: with the
/// case's language the feed is `expected_feed.default`; without a language
/// "hello world" is detected as English, so lid is the map's `en` id.
#[test]
fn voice_lid_follows_the_language_without_num_languages() {
    let (_, cases) = load_cases();
    let mut ran = 0;
    for case in cases
        .iter()
        .filter(|c| matches!(c.expect, Expect::Audio) && c.declares("lid") && c.language.is_some())
    {
        ran += 1;
        let (_dir, model) = without_num_languages(case);
        let mut voice = PiperVoice::load(&model, Some(&model.with_extension("onnx.json")), "cpu")
            .unwrap_or_else(|e| panic!("PiperVoice::load {}: {e}", case.name));
        assert!(
            !voice.config().is_multilingual(),
            "[{}]: num_languages must be gone",
            case.name
        );
        let expected = &case.scenarios()["default"];
        let en_id = voice.config().language_id_map["en"];
        let mut detected = expected.clone();
        detected["lid"]["fill"] = en_id.into();

        for (label, language, expected) in [
            ("language", case.language.clone(), expected),
            ("detected", None, &detected),
        ] {
            let params = SynthesisParams {
                language_override: language,
                ..SynthesisParams::default()
            };
            let check = |entry: &str, voice: &PiperVoice, result: Outcome, durations: bool| {
                let entry = format!("{entry}({label}, no num_languages)");
                check_outcome(&entry, case, result, durations);
                let feed = voice
                    .engine()
                    .last_conditioning_feed()
                    .unwrap_or_else(|| panic!("{entry} [{}]: no feed", case.name));
                assert_feed_matches(&entry, case, feed, expected);
            };

            let r = voice.synthesize_with_params("hello world", &params);
            check(
                "PiperVoice::synthesize_with_params",
                &voice,
                r.map(|r| (r.audio, r.durations)),
                true,
            );

            let r = voice.synthesize_with_params(
                "<speak>hello <break time=\"100ms\"/> world</speak>",
                &params,
            );
            check(
                "PiperVoice::synthesize_with_params(ssml)",
                &voice,
                r.map(|r| (r.audio, r.durations)),
                false,
            );

            let r = voice
                .synthesize_stream("hello world.", &params)
                .next()
                .expect("one chunk")
                .map(|c| (c.result.audio, c.result.durations));
            check("PiperVoice::synthesize_stream", &voice, r, true);

            let r = voice.synthesize_sentence_of_input("hello world.", &params, false);
            check(
                "PiperVoice::synthesize_sentence_of_input",
                &voice,
                r.map(|r| (r.audio, r.durations)),
                true,
            );
        }
    }
    assert!(ran >= 3, "expected the cases with lid and a language");
}

/// The merge of `[runtime_feed]` lid (#1471) with `--language` resolution
/// (#1417, `docs/spec/cli-flag-contract.toml` `[language_resolution]` /
/// `pt-dialect-contract.toml` `[language_codes]`): a config with
/// `language_id_map` but no `num_languages` still resolves the caller's code
/// through the map. The five Portuguese codes feed the map's `pt` id, and a
/// code the map lacks fails with `UnsupportedLanguage` before the session runs
/// (no feed, no session run), whether or not `num_languages` is there.
#[test]
fn voice_language_codes_resolve_through_the_map_without_num_languages() {
    let (_, cases) = load_cases();
    let case = cases
        .iter()
        .find(|c| c.name == "multilingual-prosody")
        .expect("multilingual-prosody case");
    let dir = tempfile::tempdir().expect("temp dir");
    let model = dir.path().join("model.onnx");
    std::fs::copy(&case.model, &model).expect("copy model");
    let mut config: Value =
        serde_json::from_str(&std::fs::read_to_string(&case.config).expect("config"))
            .expect("config json");
    let map = config.as_object_mut().unwrap();
    map.remove("num_languages");
    // The graph's lid table has two rows: ja = 0, pt = 1.
    map.insert(
        "language_id_map".into(),
        serde_json::json!({"ja": 0, "pt": 1}),
    );
    let config_path = model.with_extension("onnx.json");
    std::fs::write(&config_path, serde_json::to_string(&config).unwrap()).expect("write config");

    let mut voice = PiperVoice::load(&model, Some(&config_path), "cpu").expect("PiperVoice::load");
    assert!(
        !voice.config().is_multilingual(),
        "num_languages must be gone"
    );
    let runs = voice.engine().session_run_counter();

    for code in ["pt", "pt-BR", "pt-br", "pt-PT", "pt-pt"] {
        let params = SynthesisParams {
            language_override: Some(code.to_string()),
            ..SynthesisParams::default()
        };
        voice
            .synthesize_with_params("ola mundo", &params)
            .unwrap_or_else(|e| panic!("{code}: {e}"));
        let lid = voice
            .engine()
            .last_conditioning_feed()
            .and_then(|feed| feed.lid.clone())
            .unwrap_or_else(|| panic!("{code}: lid not fed"));
        assert_eq!(lid.values, vec![1], "{code}: the map's pt id");
    }

    for code in ["en", "ko", "pt_PT"] {
        let params = SynthesisParams {
            language_override: Some(code.to_string()),
            ..SynthesisParams::default()
        };
        let before = runs.load(Ordering::Relaxed);
        match voice.synthesize_with_params("hello", &params) {
            Err(e @ PiperError::UnsupportedLanguage { .. }) => {
                // `[language_id.error_codes]`: the error is the one coded
                // line (B-2 D9), also as the error's Display.
                let message = e.to_string();
                assert!(
                    message.starts_with(piper_plus::config::UNKNOWN_LANGUAGE_CODE_PREFIX),
                    "{message}"
                );
                assert!(message.contains(&format!("'{code}'")), "{message}");
                assert!(message.contains("available: ja, pt"), "{message}");
            }
            other => panic!("{code}: expected UnsupportedLanguage, got {other:?}"),
        }
        assert_eq!(
            runs.load(Ordering::Relaxed),
            before,
            "{code}: refused before the session runs"
        );
    }
}

/// `tests/fixtures/onnx_io_kinds/invalid_input_cases.json` `api_cases` for
/// `rust` (B-2, `docs/spec/inference-input-contract.toml` `[speaker_id]` /
/// `[speaker_embedding.api]`), through every public entry that takes a
/// speaker id and an embedding: `OnnxEngine::synthesize`,
/// `PiperVoice::synthesize_with_params` and
/// `WasmVoice::synthesize_ids_with_embedding`. An error case fails with the
/// case's `line_prefix` before the session runs; a success case feeds the
/// case's `feed`.
#[test]
fn invalid_input_api_cases() {
    let root = repo_root();
    let path = root.join("tests/fixtures/onnx_io_kinds/invalid_input_cases.json");
    let doc: Value = serde_json::from_str(
        &std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display())),
    )
    .expect("invalid_input_cases.json parses");
    let ids: Vec<i64> = doc["phoneme_ids"]
        .as_array()
        .expect("phoneme_ids")
        .iter()
        .map(|v| v.as_i64().expect("id"))
        .collect();
    let width = doc["embedding_files"]["width"].as_u64().expect("width") as usize;
    let caller = vec![(1.0 / (width as f64).sqrt()) as f32; width];
    let mut ran = 0;
    for case in doc["api_cases"].as_array().expect("api_cases") {
        let applies = case["applies_to"]
            .as_array()
            .is_some_and(|a| a.iter().any(|r| r == "rust"))
            && case["not_applies"].get("rust").is_none();
        // The B-7 config cases (`config_text`) are run by
        // `config_text_api_cases`.
        if !applies || case.get("config_text").is_some() {
            continue;
        }
        let id = case["id"].as_str().unwrap();
        let name = case["model"].as_str().unwrap();
        let model = fixture_copy(&root, &format!("tests/fixtures/onnx_io_kinds/{name}.onnx"));
        let config_path = fixture_copy(
            &root,
            &format!("tests/fixtures/onnx_io_kinds/{name}.onnx.json"),
        );
        let config = VoiceConfig::load(&config_path).expect("config");
        let speaker_id = case["call"]["speaker_id"].as_i64();
        let embedding: Option<Vec<f32>> = match &case["call"]["speaker_embedding"] {
            Value::Null => None,
            Value::String(s) if s == "caller" => Some(caller.clone()),
            Value::Array(items) => Some(
                items
                    .iter()
                    .map(|v| v.as_f64().expect("a number") as f32)
                    .collect(),
            ),
            other => panic!("{id}: speaker_embedding {other} is not a Rust API value"),
        };
        let expect = &case["expect"];
        let prefix = expect["line_prefix"].as_str();
        let check = |entry: &str,
                     result: Result<(), PiperError>,
                     runs: u64,
                     feed: Option<&ConditioningFeed>| {
            match prefix {
                Some(prefix) => {
                    let msg = match result {
                        Err(PiperError::InvalidArgument { reason }) => reason,
                        other => panic!("{entry} [{id}]: expected {prefix:?}, got {other:?}"),
                    };
                    assert!(
                        msg.starts_with(prefix),
                        "{entry} [{id}]: expected {prefix:?}, got {msg:?}"
                    );
                    assert_eq!(runs, 0, "{entry} [{id}]: the session must not run");
                }
                None => {
                    result.unwrap_or_else(|e| panic!("{entry} [{id}]: {e}"));
                    let feed = serde_json::to_value(feed.expect("a feed")).expect("feed json");
                    assert_feed_json_matches(entry, id, &feed, &expect["feed"]);
                }
            }
        };

        let mut engine = OnnxEngine::load(&model, &config, "cpu").expect("load");
        let result = engine
            .synthesize(&SynthesisRequest {
                phoneme_ids: ids.clone(),
                speaker_id,
                speaker_embedding: embedding.clone(),
                ..SynthesisRequest::default()
            })
            .map(|_| ());
        let runs = engine.session_run_counter().load(Ordering::SeqCst);
        check(
            "OnnxEngine::synthesize",
            result,
            runs,
            engine.last_conditioning_feed(),
        );

        let mut voice = PiperVoice::load(&model, Some(&config_path), "cpu").expect("load");
        let params = SynthesisParams {
            speaker_id,
            speaker_embedding: embedding.clone(),
            language_override: config
                .language_id_map
                .contains_key("en")
                .then(|| "en".to_string()),
            ..SynthesisParams::default()
        };
        let result = voice
            .synthesize_with_params("a bad cab", &params)
            .map(|_| ());
        let runs = voice.engine().session_run_counter().load(Ordering::SeqCst);
        let mut feed = voice.engine().last_conditioning_feed().cloned();
        if let Some(feed) = feed.as_mut() {
            // The text path feeds the language of the text; the case's feed
            // is the phoneme-id one (lid 0).
            feed.lid = None;
        }
        let mut voice_expect = expect.clone();
        if let Some(f) = voice_expect.get_mut("feed").and_then(Value::as_object_mut) {
            f.remove("lid");
        }
        match prefix {
            Some(_) => check("PiperVoice::synthesize_with_params", result, runs, None),
            None => {
                result.unwrap_or_else(|e| panic!("PiperVoice [{id}]: {e}"));
                let feed = serde_json::to_value(feed.expect("a feed")).expect("feed json");
                assert_feed_json_matches(
                    "PiperVoice::synthesize_with_params",
                    id,
                    &feed,
                    &voice_expect["feed"],
                );
            }
        }

        let model_bytes = std::fs::read(&model).expect("model bytes");
        let config_text = std::fs::read_to_string(&config_path).expect("config");
        let mut wasm = WasmVoice::load_from_bytes(&model_bytes, &config_text).expect("load");
        let result = wasm
            .synthesize_ids_with_embedding(
                &ids,
                speaker_id,
                None,
                embedding.as_deref(),
                0.667,
                1.0,
                0.8,
            )
            .map(|_| ());
        let feed = wasm.last_conditioning_feed().cloned();
        let runs = if prefix.is_some() && feed.is_some() {
            1
        } else {
            0
        };
        check(
            "WasmVoice::synthesize_ids_with_embedding",
            result,
            runs,
            feed.as_ref(),
        );
        ran += 1;
    }
    assert!(ran >= 6, "expected the rust api_cases, ran {ran}");
}

/// The B-7 `api_cases` (`config_text`, `docs/spec/inference-input-contract.toml`
/// `[config_file.wrong_dtype]`) through every public entry that reads a
/// config: `VoiceConfig::from_json_str` / `VoiceConfig::load`,
/// `PiperVoice::load` (with `--config`'s path and with the config beside the
/// model) and `WasmVoice::load_from_bytes`. The case's `config_text` is
/// written as it is (not parsed and written again, which would turn `2.0`
/// into `2`). An error case fails at load with
/// `PiperError::InvalidConfig` whose message is the contract line: the
/// `line_prefix` alone from a string, and ` [<path>]` after it from a file.
/// A success case loads everywhere and synthesizes the fixture's phoneme ids
/// with no speaker given (`call: {}`), feeding the case's `feed`.
#[test]
fn config_text_api_cases() {
    let root = repo_root();
    let path = root.join("tests/fixtures/onnx_io_kinds/invalid_input_cases.json");
    let doc: Value = serde_json::from_str(
        &std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display())),
    )
    .expect("invalid_input_cases.json parses");
    let ids: Vec<i64> = doc["phoneme_ids"]
        .as_array()
        .expect("phoneme_ids")
        .iter()
        .map(|v| v.as_i64().expect("id"))
        .collect();
    let mut ran = 0;
    for case in doc["api_cases"].as_array().expect("api_cases") {
        let applies = case["applies_to"]
            .as_array()
            .is_some_and(|a| a.iter().any(|r| r == "rust"))
            && case["not_applies"].get("rust").is_none();
        let Some(text) = case["config_text"].as_str() else {
            continue;
        };
        if !applies {
            continue;
        }
        let id = case["id"].as_str().unwrap();
        let name = case["model"].as_str().unwrap();
        let dir = tempfile::tempdir().expect("temp dir");
        let model = dir.path().join(format!("{name}.onnx"));
        std::fs::copy(
            root.join(format!("tests/fixtures/onnx_io_kinds/{name}.onnx")),
            &model,
        )
        .expect("copy the model");
        let beside = dir.path().join(format!("{name}.onnx.json"));
        std::fs::write(&beside, text).expect("write the config beside the model");
        let explicit = dir.path().join("config.json");
        std::fs::write(&explicit, text).expect("write the config");
        let model_bytes = std::fs::read(&model).expect("model bytes");
        let expect = &case["expect"];

        if let Some(prefix) = expect["line_prefix"].as_str() {
            let check = |entry: &str, err: Option<PiperError>, want: String| {
                let err =
                    err.unwrap_or_else(|| panic!("{entry} [{id}]: loaded, expected {want:?}"));
                match &err {
                    PiperError::InvalidConfig { reason } => {
                        assert_eq!(reason, &want, "{entry} [{id}]: the reason")
                    }
                    other => {
                        panic!("{entry} [{id}]: expected InvalidConfig {want:?}, got {other:?}")
                    }
                }
                assert_eq!(err.to_string(), want, "{entry} [{id}]: the message");
            };
            let at = |p: &Path| format!("{prefix} [{}]", p.display());
            check(
                "VoiceConfig::from_json_str",
                VoiceConfig::from_json_str(text).err(),
                prefix.to_string(),
            );
            check(
                "VoiceConfig::load",
                VoiceConfig::load(&explicit).err(),
                at(&explicit),
            );
            check(
                "PiperVoice::load(config path)",
                PiperVoice::load(&model, Some(&explicit), "cpu").err(),
                at(&explicit),
            );
            check(
                "PiperVoice::load(config beside the model)",
                PiperVoice::load(&model, None, "cpu").err(),
                at(&beside),
            );
            check(
                "WasmVoice::load_from_bytes",
                WasmVoice::load_from_bytes(&model_bytes, text).err(),
                prefix.to_string(),
            );
            ran += 1;
            continue;
        }

        assert_eq!(expect["exit"], 0, "{id}: neither line_prefix nor exit 0");
        let config = VoiceConfig::from_json_str(text)
            .unwrap_or_else(|e| panic!("VoiceConfig::from_json_str [{id}]: {e}"));
        VoiceConfig::load(&explicit).unwrap_or_else(|e| panic!("VoiceConfig::load [{id}]: {e}"));

        let mut engine = OnnxEngine::load(&model, &config, "cpu").expect("load");
        engine
            .synthesize(&SynthesisRequest {
                phoneme_ids: ids.clone(),
                ..SynthesisRequest::default()
            })
            .unwrap_or_else(|e| panic!("OnnxEngine::synthesize [{id}]: {e}"));
        let feed = serde_json::to_value(engine.last_conditioning_feed().expect("a feed"))
            .expect("feed json");
        assert_feed_json_matches("OnnxEngine::synthesize", id, &feed, &expect["feed"]);

        // The text path feeds the language of the text; the case's feed is
        // the phoneme-id one.
        let mut voice_feed = expect["feed"].clone();
        if let Some(f) = voice_feed.as_object_mut() {
            f.remove("lid");
        }
        for (entry, config_path) in [
            ("PiperVoice::load(config path)", Some(explicit.as_path())),
            ("PiperVoice::load(config beside the model)", None),
        ] {
            let mut voice = PiperVoice::load(&model, config_path, "cpu")
                .unwrap_or_else(|e| panic!("{entry} [{id}]: {e}"));
            let params = SynthesisParams {
                language_override: config
                    .language_id_map
                    .contains_key("en")
                    .then(|| "en".to_string()),
                ..SynthesisParams::default()
            };
            voice
                .synthesize_with_params("a bad cab", &params)
                .unwrap_or_else(|e| panic!("{entry} [{id}]: {e}"));
            let mut feed = voice
                .engine()
                .last_conditioning_feed()
                .cloned()
                .expect("a feed");
            feed.lid = None;
            let feed = serde_json::to_value(feed).expect("feed json");
            assert_feed_json_matches(entry, id, &feed, &voice_feed);
        }

        let mut wasm = WasmVoice::load_from_bytes(&model_bytes, text)
            .unwrap_or_else(|e| panic!("WasmVoice::load_from_bytes [{id}]: {e}"));
        wasm.synthesize_ids(&ids, None, None, 0.667, 1.0, 0.8)
            .unwrap_or_else(|e| panic!("WasmVoice::synthesize_ids [{id}]: {e}"));
        let feed = serde_json::to_value(wasm.last_conditioning_feed().expect("a feed"))
            .expect("feed json");
        assert_feed_json_matches("WasmVoice::synthesize_ids", id, &feed, &expect["feed"]);
        ran += 1;
    }
    assert!(ran >= 8, "expected the 8 rust config api_cases, ran {ran}");
}

/// A `tracing` writer that keeps what it is given (the warnings of
/// [`library_warns_once_per_voice_for_a_code_without_a_language_map`]).
#[derive(Clone, Default)]
struct CapturedLog(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for CapturedLog {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl CapturedLog {
    /// The captured lines under `target`.
    fn lines_of(&self, target: &str) -> Vec<String> {
        String::from_utf8_lossy(&self.0.lock().unwrap())
            .lines()
            .filter(|l| l.contains(target))
            .map(str::to_string)
            .collect()
    }
}

/// `docs/spec/cli-flag-contract.toml` `[language_resolution]`
/// library_no_map_warning: a `PiperVoice` given a language code for a model
/// whose config has no `language_id_map` (`lid-without-language-map`, and
/// `"language_id_map": {}`, which is no map) logs one warning per voice
/// (under `NO_LANGUAGE_MAP_WARNING_TARGET`), however many calls and entry
/// points; the lid is 0. A second voice warns once again. No warning without
/// a language, nor for a model with a map.
#[test]
fn library_warns_once_per_voice_for_a_code_without_a_language_map() {
    use piper_plus::voice::NO_LANGUAGE_MAP_WARNING_TARGET;
    let (_, cases) = load_cases();
    let find = |name: &str| {
        cases
            .iter()
            .find(|c| c.name == name)
            .unwrap_or_else(|| panic!("case {name}"))
    };
    let map_less = find("lid-without-language-map");
    let mapped = find("multilingual-prosody");

    let empty_map_dir = tempfile::tempdir().expect("temp dir");
    let empty_map_model = empty_map_dir.path().join("model.onnx");
    std::fs::copy(&map_less.model, &empty_map_model).expect("copy model");
    let mut config: Value =
        serde_json::from_str(&std::fs::read_to_string(&map_less.config).expect("config"))
            .expect("config json");
    config["language_id_map"] = serde_json::json!({});
    let empty_map_config = empty_map_dir.path().join("model.onnx.json");
    std::fs::write(&empty_map_config, serde_json::to_string(&config).unwrap())
        .expect("write config");

    let log = CapturedLog::default();
    let writer = log.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::WARN)
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        let en = SynthesisParams {
            language_override: Some("en".to_string()),
            ..SynthesisParams::default()
        };
        let load = |model: &Path, config: &Path| {
            PiperVoice::load(model, Some(config), "cpu")
                .unwrap_or_else(|e| panic!("PiperVoice::load {}: {e}", model.display()))
        };
        for (label, model, config) in [
            (
                "no map",
                map_less.model.as_path(),
                map_less.config.as_path(),
            ),
            (
                "{} map",
                empty_map_model.as_path(),
                empty_map_config.as_path(),
            ),
        ] {
            let before = log.lines_of(NO_LANGUAGE_MAP_WARNING_TARGET).len();
            let mut voice = load(model, config);
            // No language: no warning.
            voice
                .synthesize_with_params("hello world", &SynthesisParams::default())
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            assert_eq!(
                log.lines_of(NO_LANGUAGE_MAP_WARNING_TARGET).len(),
                before,
                "{label}: warned without a language"
            );
            for _ in 0..2 {
                voice
                    .synthesize_with_params("hello world", &en)
                    .unwrap_or_else(|e| panic!("{label}: {e}"));
                let feed = voice.engine().last_conditioning_feed().expect("feed");
                assert_eq!(
                    feed.lid.as_ref().map(|t| t.values.clone()),
                    Some(vec![0]),
                    "{label}: lid"
                );
                voice
                    .phonemize_to_ids_with_language("hello world", Some("en"))
                    .unwrap_or_else(|e| panic!("{label}: {e}"));
            }
            let lines = log.lines_of(NO_LANGUAGE_MAP_WARNING_TARGET);
            assert_eq!(lines.len(), before + 1, "{label}: one warning: {lines:?}");
            let line = lines.last().unwrap();
            assert!(
                line.contains("WARN") && line.contains("no language_id_map"),
                "{label}: {line}"
            );
            // Not an openjtalk model: the code picks the phonemizer
            // (`[language_resolution]` no_map / no_map_openjtalk).
            assert!(
                line.contains("the language only selects the phonemizer"),
                "{label}: {line}"
            );

            // A code no G2P reads stops text on a map-less model, before the
            // session runs (`[language_resolution]` no_map_unknown_text_code).
            let xx = SynthesisParams {
                language_override: Some("xx".to_string()),
                ..SynthesisParams::default()
            };
            let runs = voice.engine().session_run_counter();
            let runs_before = runs.load(Ordering::Relaxed);
            let direct = voice.synthesize_with_params("hello world", &xx).err();
            let streamed = {
                let first = voice.synthesize_stream("hello world.", &xx).next();
                first.and_then(Result::err)
            };
            let phonemized = voice
                .phonemize_to_ids_with_language("hello world", Some("xx"))
                .err();
            for err in [direct, streamed, phonemized] {
                let err = err.unwrap_or_else(|| panic!("{label}: xx must be refused"));
                assert!(
                    err.to_string()
                        .starts_with("piper-plus: language_id: unknown-language-code ("),
                    "{label}: {err}"
                );
            }
            assert_eq!(runs.load(Ordering::Relaxed), runs_before, "{label}: ran");

            // Another voice of the same model warns once again.
            let other = load(model, config);
            other
                .phonemize_to_ids_with_language("hello world", Some("ja"))
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            other
                .phonemize_to_ids_with_language("hello world", Some("ja"))
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            assert_eq!(
                log.lines_of(NO_LANGUAGE_MAP_WARNING_TARGET).len(),
                before + 2,
                "{label}: one warning for the second voice"
            );
        }

        let before = log.lines_of(NO_LANGUAGE_MAP_WARNING_TARGET).len();
        let mut voice = load(&mapped.model, &mapped.config);
        voice
            .synthesize_with_params("hello world", &en)
            .expect("mapped synthesis");
        assert_eq!(
            log.lines_of(NO_LANGUAGE_MAP_WARNING_TARGET).len(),
            before,
            "a model with a map does not warn"
        );
    });
}

/// `SynthesisParams::language_id` (`[language_resolution]` language_set on
/// the library's text entry points): the id is fed as lid when it is in the
/// model's language set, wins over the language the text is detected as,
/// and is refused before the session runs outside it; a map-less model with
/// one language drops it with one warning per voice.
#[test]
fn library_language_id_follows_the_language_set() {
    use piper_plus::voice::NO_LANGUAGE_MAP_WARNING_TARGET;
    let (_, cases) = load_cases();
    let find = |name: &str| {
        cases
            .iter()
            .find(|c| c.name == name)
            .unwrap_or_else(|| panic!("case {name}"))
    };
    let mapped = find("multilingual-prosody");
    let map_less = find("lid-without-language-map");
    let dir = tempfile::tempdir().expect("temp dir");
    let edited = |name: &str, base: &Case, patch: Value| -> (PathBuf, PathBuf) {
        let sub = dir.path().join(name);
        std::fs::create_dir_all(&sub).unwrap();
        let model = sub.join("model.onnx");
        std::fs::copy(&base.model, &model).expect("copy model");
        let mut config: Value =
            serde_json::from_str(&std::fs::read_to_string(&base.config).expect("config"))
                .expect("config json");
        for (key, value) in patch.as_object().unwrap() {
            if value.is_null() {
                config.as_object_mut().unwrap().remove(key);
            } else {
                config[key] = value.clone();
            }
        }
        let path = sub.join("model.onnx.json");
        std::fs::write(&path, serde_json::to_string(&config).unwrap()).unwrap();
        (model, path)
    };
    let sparse = edited(
        "sparse",
        mapped,
        serde_json::json!({"language_id_map": {"ja": 0, "en": 2}, "num_languages": 3}),
    );
    let no_map_two = edited(
        "no-map-two",
        map_less,
        serde_json::json!({"num_languages": 2}),
    );
    let no_map_one = edited(
        "no-map-one",
        map_less,
        serde_json::json!({"num_languages": 1}),
    );
    let base = |c: &Case| (c.model.clone(), c.config.clone());

    let log = CapturedLog::default();
    let writer = log.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::WARN)
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        // (label, model, id, Some(lid fed) | None = refused, warnings)
        type Run<'a> = (&'a str, (PathBuf, PathBuf), i64, Option<i64>, usize);
        let runs: Vec<Run> = vec![
            // "hello world" is detected as English (en = 1): the id wins.
            ("map, id 0", base(mapped), 0, Some(0), 0),
            ("map, id 1", base(mapped), 1, Some(1), 0),
            ("map, id 5", base(mapped), 5, None, 0),
            ("map, id -1", base(mapped), -1, None, 0),
            // The graph's language table has 2 rows: the sparse map's id 2
            // would pass the check and fail in ONNX Runtime, so id 0 shows
            // the passing side (as the shared case sparse-map-id-0).
            ("sparse map, id 0", sparse.clone(), 0, Some(0), 0),
            ("sparse map, id 1", sparse, 1, None, 0),
            (
                "no map, 2 languages, id 1",
                no_map_two.clone(),
                1,
                Some(1),
                0,
            ),
            ("no map, 2 languages, id 2", no_map_two, 2, None, 0),
            ("no map, 1 language, id 1", no_map_one, 1, Some(0), 1),
        ];
        for (label, (model, config), id, fed, warnings) in runs {
            let before = log.lines_of(NO_LANGUAGE_MAP_WARNING_TARGET).len();
            let mut voice = PiperVoice::load(&model, Some(&config), "cpu")
                .unwrap_or_else(|e| panic!("{label}: load: {e}"));
            let params = SynthesisParams {
                language_id: Some(id),
                ..SynthesisParams::default()
            };
            let runs = voice.engine().session_run_counter();
            for _ in 0..2 {
                let result = voice.synthesize_with_params("hello world", &params);
                match fed {
                    Some(lid) => {
                        result.unwrap_or_else(|e| panic!("{label}: {e}"));
                        let feed = voice.engine().last_conditioning_feed().expect("feed");
                        assert_eq!(
                            feed.lid.as_ref().map(|t| t.values.clone()),
                            Some(vec![lid]),
                            "{label}: lid"
                        );
                    }
                    None => {
                        let err = result.expect_err(label);
                        // `InvalidArgument` (Display "invalid argument: <reason>"),
                        // the reason the coded line.
                        let Err(PiperError::InvalidArgument { reason }) = Err::<(), _>(err) else {
                            panic!("{label}: not InvalidArgument");
                        };
                        assert!(
                            reason.starts_with("piper-plus: language_id: out-of-range ("),
                            "{label}: {reason}"
                        );
                        assert_eq!(runs.load(Ordering::Relaxed), 0, "{label}: ran");
                    }
                }
            }
            assert_eq!(
                log.lines_of(NO_LANGUAGE_MAP_WARNING_TARGET).len(),
                before + warnings,
                "{label}: warnings"
            );
        }
    });
}
