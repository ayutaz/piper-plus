//! ONNX feed / output rule per model kind (`docs/spec/onnx-io-signature.toml`
//! `[runtime_feed]`).
//!
//! The runtime feeds exactly the inputs the graph declares, with the declared
//! dtype and width, and reads the audio output by name, checking that it is
//! float32. The shared fixture `tests/fixtures/onnx_io_kinds/cases.json`
//! (built by `build_fixtures.py` from `export_onnx.py`) holds one small ONNX
//! and config per model kind; every case must give audio, and the
//! `fp16-output` case must fail with `piper-plus: output: wrong-dtype`.
//!
//! Every Rust entry point that runs the graph is driven here:
//! `OnnxEngine::synthesize` / `warmup`, `PiperVoice::warmup`, and
//! `WasmVoice::synthesize_ids` / `synthesize_ids_with_embedding` (the second
//! feed in `wasm.rs`). The CLI is covered in `piper-cli/tests`.
//!
//! ```sh
//! cargo test -p piper-plus --features onnx --test test_onnx_io_kinds
//! ```

#![cfg(feature = "onnx")]

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use piper_plus::config::VoiceConfig;
use piper_plus::engine::OUTPUT_DTYPE_ERROR_PREFIX;
use piper_plus::wasm::WasmVoice;
use piper_plus::{OnnxEngine, PiperError, PiperVoice, SynthesisRequest};
use serde_json::Value;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .expect("repo root")
        .to_path_buf()
}

#[derive(Debug)]
struct Case {
    name: String,
    model: PathBuf,
    config: PathBuf,
    speaker_embedding_dim: Option<usize>,
    language_id: Option<i64>,
    expect_error: bool,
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
    if !dst.exists() {
        std::fs::copy(&src, &dst).unwrap_or_else(|e| panic!("copy {}: {e}", src.display()));
    }
    dst
}

fn load_cases() -> (Vec<i64>, Vec<Case>) {
    let root = repo_root();
    let path = root.join("tests/fixtures/onnx_io_kinds/cases.json");
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let doc: Value = serde_json::from_str(&text).expect("cases.json parses");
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
            speaker_embedding_dim: c["speaker_embedding_dim"].as_u64().map(|d| d as usize),
            language_id: c["language_id"].as_i64(),
            expect_error: match c["expect"].as_str().expect("expect") {
                "audio" => false,
                "error" => {
                    assert_eq!(c["error"].as_str(), Some("output-dtype"), "{c}");
                    true
                }
                other => panic!("unknown expect {other:?}"),
            },
        })
        .collect::<Vec<_>>();
    assert!(!cases.is_empty(), "cases.json has no cases");
    (phoneme_ids, cases)
}

/// The case declares `inputs.<name>` in the fixture.
fn declares(case_name: &str, input: &str) -> bool {
    let root = repo_root();
    let text = std::fs::read_to_string(root.join("tests/fixtures/onnx_io_kinds/cases.json"))
        .expect("read cases.json");
    let doc: Value = serde_json::from_str(&text).expect("parse");
    doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == case_name)
        .map(|c| c["inputs"].get(input).is_some())
        .unwrap_or(false)
}

fn assert_wrong_dtype<T: std::fmt::Debug>(entry: &str, case: &Case, result: Result<T, PiperError>) {
    match result {
        Err(PiperError::Inference(msg)) => assert!(
            msg.starts_with(OUTPUT_DTYPE_ERROR_PREFIX),
            "{entry} [{}]: error must start with {OUTPUT_DTYPE_ERROR_PREFIX:?}, got {msg:?}",
            case.name
        ),
        other => panic!(
            "{entry} [{}]: expected Inference({OUTPUT_DTYPE_ERROR_PREFIX} ...), got {other:?}",
            case.name
        ),
    }
}

fn assert_audio(entry: &str, case: &Case, audio: &[i16]) {
    assert!(
        !audio.is_empty(),
        "{entry} [{}]: expected non-empty audio",
        case.name
    );
}

#[test]
fn prefix_matches_the_contract() {
    let spec = std::fs::read_to_string(repo_root().join("docs/spec/onnx-io-signature.toml"))
        .expect("read onnx-io-signature.toml");
    assert!(
        spec.contains(&format!(
            "audio_dtype_error = \"{OUTPUT_DTYPE_ERROR_PREFIX}\""
        )),
        "OUTPUT_DTYPE_ERROR_PREFIX must equal [runtime_feed] audio_dtype_error"
    );
}

#[test]
fn engine_capabilities_follow_the_graph() {
    let (_, cases) = load_cases();
    for case in &cases {
        let config = VoiceConfig::load(&case.config).expect("config");
        let engine = OnnxEngine::load(&case.model, &config, "cpu")
            .unwrap_or_else(|e| panic!("load {}: {e}", case.name));
        let caps = engine.capabilities();
        assert_eq!(caps.has_sid, declares(&case.name, "sid"), "{}", case.name);
        assert_eq!(caps.has_lid, declares(&case.name, "lid"), "{}", case.name);
        assert_eq!(
            caps.has_speaker_embedding,
            declares(&case.name, "speaker_embedding"),
            "{}",
            case.name
        );
        assert_eq!(
            caps.has_speaker_embedding_mask,
            declares(&case.name, "speaker_embedding_mask"),
            "{}",
            case.name
        );
        if let Some(dim) = case.speaker_embedding_dim {
            assert_eq!(caps.speaker_embedding_dim, dim, "{}", case.name);
        }
    }
}

/// `OnnxEngine::synthesize` with no speaker id / embedding: sid 0, lid (the
/// case's language id, or 0), zero embedding of the graph width, mask 0.
#[test]
fn engine_synthesize_without_embedding_every_kind() {
    let (ids, cases) = load_cases();
    for case in &cases {
        let config = VoiceConfig::load(&case.config).expect("config");
        let mut engine = OnnxEngine::load(&case.model, &config, "cpu")
            .unwrap_or_else(|e| panic!("load {}: {e}", case.name));
        let request = SynthesisRequest {
            phoneme_ids: ids.clone(),
            language_id: case.language_id,
            ..SynthesisRequest::default()
        };
        let result = engine.synthesize(&request);
        if case.expect_error {
            assert_wrong_dtype("OnnxEngine::synthesize", case, result);
        } else {
            let result = result.unwrap_or_else(|e| panic!("synthesize {}: {e}", case.name));
            assert_audio("OnnxEngine::synthesize", case, &result.audio);
        }
    }
}

/// `OnnxEngine::synthesize` with a caller embedding of the graph width
/// (mask 1, sid still fed as 0 where declared).
#[test]
fn engine_synthesize_with_embedding_every_embedding_kind() {
    let (ids, cases) = load_cases();
    let mut ran = 0;
    for case in &cases {
        let Some(dim) = case.speaker_embedding_dim else {
            continue;
        };
        let config = VoiceConfig::load(&case.config).expect("config");
        let mut engine = OnnxEngine::load(&case.model, &config, "cpu")
            .unwrap_or_else(|e| panic!("load {}: {e}", case.name));
        let request = SynthesisRequest {
            phoneme_ids: ids.clone(),
            language_id: case.language_id,
            speaker_embedding: Some(vec![0.1; dim]),
            ..SynthesisRequest::default()
        };
        let result = engine.synthesize(&request);
        if case.expect_error {
            assert_wrong_dtype("OnnxEngine::synthesize(embedding)", case, result);
        } else {
            let result = result.unwrap_or_else(|e| panic!("synthesize {}: {e}", case.name));
            assert_audio("OnnxEngine::synthesize(embedding)", case, &result.audio);
        }
        ran += 1;
    }
    assert!(ran >= 3, "expected the embedding kinds in cases.json");
}

/// Warmup passes no language / speaker: lid 0 and sid 0 must still be fed,
/// and the `fp16-output` kind fails with `piper-plus: output: wrong-dtype`
/// instead of misreading the audio or panicking, through both
/// `OnnxEngine::warmup` and `PiperVoice::warmup`.
#[test]
fn engine_and_voice_warmup_every_kind() {
    let (_, cases) = load_cases();
    let mut voice_ran = 0;
    for case in &cases {
        let config = VoiceConfig::load(&case.config).expect("config");
        let mut engine = OnnxEngine::load(&case.model, &config, "cpu")
            .unwrap_or_else(|e| panic!("load {}: {e}", case.name));
        let result = engine.warmup(1);
        if case.expect_error {
            assert_wrong_dtype("OnnxEngine::warmup", case, result);
        } else {
            result.unwrap_or_else(|e| panic!("OnnxEngine::warmup {}: {e}", case.name));
        }

        let mut voice = PiperVoice::load(&case.model, Some(&case.config), "cpu")
            .unwrap_or_else(|e| panic!("PiperVoice::load {}: {e}", case.name));
        let result = voice.warmup(1);
        if case.expect_error {
            assert_wrong_dtype("PiperVoice::warmup", case, result);
        } else {
            result.unwrap_or_else(|e| panic!("PiperVoice::warmup {}: {e}", case.name));
        }
        voice_ran += 1;
    }
    assert_eq!(voice_ran, cases.len(), "PiperVoice::warmup on every kind");
}

/// The second feed (`wasm.rs`) without an embedding: zero embedding of the
/// graph width, mask 0 where declared.
#[test]
fn wasm_synthesize_ids_every_kind() {
    let (ids, cases) = load_cases();
    for case in &cases {
        let model = std::fs::read(&case.model).expect("model bytes");
        let config = std::fs::read_to_string(&case.config).expect("config");
        let mut voice = WasmVoice::load_from_bytes(&model, &config)
            .unwrap_or_else(|e| panic!("WasmVoice::load_from_bytes {}: {e}", case.name));
        let caps = voice.capabilities().clone();
        assert_eq!(caps.has_sid, declares(&case.name, "sid"), "{}", case.name);
        assert_eq!(caps.has_lid, declares(&case.name, "lid"), "{}", case.name);
        assert_eq!(
            caps.has_speaker_embedding,
            declares(&case.name, "speaker_embedding"),
            "{}",
            case.name
        );
        assert_eq!(
            caps.has_speaker_embedding_mask,
            declares(&case.name, "speaker_embedding_mask"),
            "{}",
            case.name
        );
        if let Some(dim) = case.speaker_embedding_dim {
            assert_eq!(caps.speaker_embedding_dim, dim, "{}", case.name);
        }
        let result = voice.synthesize_ids(&ids, None, case.language_id, 0.667, 1.0, 0.8);
        if case.expect_error {
            assert_wrong_dtype("WasmVoice::synthesize_ids", case, result);
        } else {
            let result =
                result.unwrap_or_else(|e| panic!("WasmVoice::synthesize_ids {}: {e}", case.name));
            assert_audio("WasmVoice::synthesize_ids", case, &result.audio_samples);
        }
    }
}

/// `WasmVoice::synthesize_ids_with_embedding` with an embedding of the graph
/// width (mask 1 where declared).
#[test]
fn wasm_synthesize_ids_with_embedding_every_embedding_kind() {
    let (ids, cases) = load_cases();
    let mut ran = 0;
    for case in &cases {
        let Some(dim) = case.speaker_embedding_dim else {
            continue;
        };
        let model = std::fs::read(&case.model).expect("model bytes");
        let config = std::fs::read_to_string(&case.config).expect("config");
        let mut voice = WasmVoice::load_from_bytes(&model, &config)
            .unwrap_or_else(|e| panic!("WasmVoice::load_from_bytes {}: {e}", case.name));
        let embedding = vec![0.1_f32; dim];
        let result = voice.synthesize_ids_with_embedding(
            &ids,
            None,
            case.language_id,
            Some(&embedding),
            0.667,
            1.0,
            0.8,
        );
        if case.expect_error {
            assert_wrong_dtype("WasmVoice::synthesize_ids_with_embedding", case, result);
        } else {
            let result = result.unwrap_or_else(|e| {
                panic!(
                    "WasmVoice::synthesize_ids_with_embedding {}: {e}",
                    case.name
                )
            });
            assert_audio(
                "WasmVoice::synthesize_ids_with_embedding",
                case,
                &result.audio_samples,
            );
        }
        ran += 1;
    }
    assert!(ran >= 3, "expected the embedding kinds in cases.json");
}

/// An embedding for a graph that does not declare `speaker_embedding` is
/// not fed (the graph would reject an undeclared input), as
/// `OnnxEngine::synthesize` does.
#[test]
fn embedding_for_a_graph_without_the_input_is_not_fed() {
    let (ids, cases) = load_cases();
    let case = cases
        .iter()
        .find(|c| c.speaker_embedding_dim.is_none() && !c.expect_error)
        .expect("a kind without speaker_embedding");
    let model = std::fs::read(&case.model).expect("model bytes");
    let config = std::fs::read_to_string(&case.config).expect("config");
    let mut voice = WasmVoice::load_from_bytes(&model, &config).expect("load");
    let embedding = vec![0.1_f32; 192];
    let result = voice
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
    assert_audio(
        "WasmVoice::synthesize_ids_with_embedding",
        case,
        &result.audio_samples,
    );

    let voice_config = VoiceConfig::load(&case.config).expect("config");
    let mut engine = OnnxEngine::load(&case.model, &voice_config, "cpu").expect("load");
    let result = engine
        .synthesize(&SynthesisRequest {
            phoneme_ids: ids.clone(),
            language_id: case.language_id,
            speaker_embedding: Some(embedding),
            ..SynthesisRequest::default()
        })
        .unwrap_or_else(|e| panic!("{}: {e}", case.name));
    assert_audio("OnnxEngine::synthesize(embedding)", case, &result.audio);
}
