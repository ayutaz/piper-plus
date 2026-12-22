//! How config.json is interpreted (Issues #1071 / #1082).
//!
//! Every case comes from the shared fixture
//! `tests/fixtures/config/config_interpretation_cases.json`, which all
//! runtimes read (rules: `docs/spec/inference-input-contract.toml`):
//!
//! - scales: explicit value > config `inference` section > 0.4 / 1.0 / 0.5
//!   (`noise_w`, else the legacy `noise_scale_w`);
//! - `phoneme_type`: absent = multilingual; only `openjtalk` / `bilingual` /
//!   `multilingual` load, anything else fails with `unsupported-phoneme-type`;
//! - `speaker_embedding` width: the graph's static width, checked against the
//!   optional config `speaker_embedding_dim`; a dynamic width needs the config.
//!
//! The `onnx` tests go through the production entry points (`VoiceConfig::load`,
//! `OnnxEngine::load` / `synthesize`, `PiperVoice::load`) with the in-tree
//! test models.

use std::path::{Path, PathBuf};

use piper_plus::config::{
    PhonemeType, SpeakerEmbeddingAxis, VoiceConfig, resolve_speaker_embedding_dim,
};
use serde_json::{Value, json};

const FIXTURE: &str = "tests/fixtures/config/config_interpretation_cases.json";

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .expect("repo root")
        .to_path_buf()
}

fn fixture() -> Value {
    let path = repo_root().join(FIXTURE);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{} must be readable: {e}", path.display()));
    serde_json::from_str(&text).expect("fixture is JSON")
}

fn cases<'a>(fixture: &'a Value, section: &str) -> &'a [Value] {
    fixture[section]["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("{section}.cases must be an array"))
}

fn opt_f32(v: &Value, key: &str) -> Option<f32> {
    v.get(key).and_then(Value::as_f64).map(|x| x as f32)
}

fn assert_close(name: &str, what: &str, got: f32, want: f32) {
    assert!(
        (got - want).abs() <= 1e-6,
        "{name}: {what} = {got}, expected {want}"
    );
}

// ---------------------------------------------------------------------------
// scales (#1071)
// ---------------------------------------------------------------------------

fn config_with_inference(inference: &Value) -> VoiceConfig {
    let mut json = json!({"phoneme_id_map": {"^": [1], "_": [0], "$": [2]}});
    if !inference.is_null() {
        json["inference"] = inference.clone();
    }
    VoiceConfig::from_json_str(&json.to_string()).expect("config with inference section")
}

#[test]
fn fallback_constants_match_the_fixture() {
    let fx = fixture();
    let fallback = &fx["scales"]["fallback"];
    assert_close(
        "fallback",
        "noise_scale",
        piper_plus::config::DEFAULT_NOISE_SCALE,
        opt_f32(fallback, "noise_scale").unwrap(),
    );
    assert_close(
        "fallback",
        "length_scale",
        piper_plus::config::DEFAULT_LENGTH_SCALE,
        opt_f32(fallback, "length_scale").unwrap(),
    );
    assert_close(
        "fallback",
        "noise_w",
        piper_plus::config::DEFAULT_NOISE_W,
        opt_f32(fallback, "noise_w").unwrap(),
    );
}

#[test]
fn scales_follow_the_fixture() {
    let fx = fixture();
    let cases = cases(&fx, "scales");
    assert!(!cases.is_empty());
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let config = config_with_inference(&case["config_inference"]);
        let explicit = &case["explicit"];
        let got = config.resolve_scales(
            opt_f32(explicit, "noise_scale"),
            opt_f32(explicit, "length_scale"),
            opt_f32(explicit, "noise_w"),
        );
        let want = &case["expected"];
        assert_close(
            name,
            "noise_scale",
            got.noise_scale,
            opt_f32(want, "noise_scale").unwrap(),
        );
        assert_close(
            name,
            "length_scale",
            got.length_scale,
            opt_f32(want, "length_scale").unwrap(),
        );
        assert_close(
            name,
            "noise_w",
            got.noise_w,
            opt_f32(want, "noise_w").unwrap(),
        );
    }
}

// ---------------------------------------------------------------------------
// phoneme_type (#1082)
// ---------------------------------------------------------------------------

fn phoneme_type_config(case: &Value) -> String {
    let mut json = json!({
        "phoneme_id_map": {"^": [1], "_": [0], "$": [2]},
        "language_id_map": {"ja": 0, "en": 1}
    });
    if case["present"].as_bool().unwrap() {
        json["phoneme_type"] = case["value"].clone();
    }
    json.to_string()
}

#[test]
fn phoneme_type_follows_the_fixture() {
    let fx = fixture();
    let section = &fx["phoneme_type"];
    let code = section["error_code"].as_str().unwrap();
    let prefix = section["error_prefix"].as_str().unwrap();
    assert_eq!(
        PhonemeType::default().phonemizer_kind(),
        section["default"].as_str().unwrap()
    );
    for case in cases(&fx, "phoneme_type") {
        let name = case["name"].as_str().unwrap();
        let loaded = VoiceConfig::from_json_str(&phoneme_type_config(case));
        if let Some(kind) = case["expected_kind"].as_str() {
            let config = loaded.unwrap_or_else(|e| panic!("{name}: must load, got {e}"));
            assert_eq!(config.phoneme_type.phonemizer_kind(), kind, "{name}");
        } else {
            let want = case["expected_error"].as_str().unwrap();
            assert_eq!(want, code);
            let err = loaded
                .err()
                .unwrap_or_else(|| panic!("{name}: must fail to load"))
                .to_string();
            assert!(
                err.contains(&format!("{prefix}{want}")),
                "{name}: error {err:?} must contain {prefix}{want}"
            );
        }
    }
}

/// The file loader (used by the CLI and `PiperVoice::load`) rejects the value
/// while reading the file.
#[test]
fn config_file_with_espeak_fails_to_load() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.json");
    std::fs::write(
        &path,
        json!({
            "phoneme_type": "espeak",
            "phoneme_id_map": {"^": [1], "_": [0], "$": [2]}
        })
        .to_string(),
    )
    .unwrap();
    let err = VoiceConfig::load(&path).expect_err("espeak must not load");
    assert!(
        err.to_string()
            .contains("piper-plus: config: unsupported-phoneme-type"),
        "{err}"
    );
}

// ---------------------------------------------------------------------------
// speaker_embedding width (#1082)
// ---------------------------------------------------------------------------

fn axis(graph_dim: &Value) -> SpeakerEmbeddingAxis {
    match graph_dim {
        Value::Null => SpeakerEmbeddingAxis::Absent,
        Value::String(s) if s == "dynamic" => SpeakerEmbeddingAxis::Dynamic,
        Value::Number(n) => SpeakerEmbeddingAxis::Static(n.as_u64().unwrap() as usize),
        other => panic!("unexpected graph_dim {other}"),
    }
}

#[test]
fn speaker_embedding_dim_follows_the_fixture() {
    let fx = fixture();
    let section = &fx["speaker_embedding_dim"];
    let prefix = section["error_prefix"].as_str().unwrap();
    for case in cases(&fx, "speaker_embedding_dim") {
        let name = case["name"].as_str().unwrap();
        let config_dim = case["config_dim"].as_i64();
        let got = resolve_speaker_embedding_dim(axis(&case["graph_dim"]), config_dim);
        if let Some(code) = case["expected_error"].as_str() {
            let err = got
                .err()
                .unwrap_or_else(|| panic!("{name}: must fail"))
                .to_string();
            assert!(
                err.contains(&format!("{prefix}{code}")),
                "{name}: error {err:?} must contain {prefix}{code}"
            );
        } else {
            let want = case["expected"].as_u64().map(|d| d as usize);
            assert_eq!(
                got.unwrap_or_else(|e| panic!("{name}: {e}")),
                want,
                "{name}"
            );
        }
    }
}

/// The config key is read from config.json (top-level integer).
#[test]
fn speaker_embedding_dim_is_read_from_config() {
    let config = VoiceConfig::from_json_str(
        &json!({"phoneme_id_map": {"^": [1]}, "speaker_embedding_dim": 192}).to_string(),
    )
    .unwrap();
    assert_eq!(config.speaker_embedding_dim, Some(192));
    let config =
        VoiceConfig::from_json_str(&json!({"phoneme_id_map": {"^": [1]}}).to_string()).unwrap();
    assert_eq!(config.speaker_embedding_dim, None);
}

// ---------------------------------------------------------------------------
// Production entry points (real ONNX models)
// ---------------------------------------------------------------------------

#[cfg(feature = "onnx")]
mod entry_points {
    use super::*;
    use piper_plus::engine::{OnnxEngine, SynthesisRequest};

    fn models_dir() -> PathBuf {
        repo_root().join("test").join("models")
    }

    /// `test/models/zero-shot-test.onnx`: static 192-wide `speaker_embedding`.
    fn zero_shot_model() -> Option<PathBuf> {
        let p = models_dir().join("zero-shot-test.onnx");
        p.is_file().then_some(p)
    }

    /// `test/models/multilingual-test-medium.onnx`: no `speaker_embedding`.
    fn multilingual_model() -> Option<PathBuf> {
        let p = models_dir().join("multilingual-test-medium.onnx");
        p.is_file().then_some(p)
    }

    fn model_config(name: &str, edit: impl FnOnce(&mut Value)) -> VoiceConfig {
        let path = models_dir().join(format!("{name}.onnx.json"));
        let mut json: Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        edit(&mut json);
        VoiceConfig::from_json_str(&json.to_string()).expect("edited test config")
    }

    /// Copy the model into its own directory so the optimized-model cache of
    /// one test does not race another.
    fn isolated(model: &Path) -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let copy = dir.path().join("model.onnx");
        std::fs::copy(model, &copy).unwrap();
        (dir, copy)
    }

    #[test]
    fn engine_load_checks_config_dim_against_static_graph() {
        let Some(model) = zero_shot_model() else {
            eprintln!("SKIP: zero-shot-test.onnx missing");
            return;
        };
        let (_dir, model) = isolated(&model);

        let ok = model_config("zero-shot-test", |c| {
            c["speaker_embedding_dim"] = json!(192)
        });
        let engine = OnnxEngine::load(&model, &ok, "cpu").expect("matching config dim loads");
        assert_eq!(engine.capabilities().speaker_embedding_dim, Some(192));

        let none = model_config("zero-shot-test", |_| {});
        let engine = OnnxEngine::load(&model, &none, "cpu").expect("no config dim loads");
        assert_eq!(engine.capabilities().speaker_embedding_dim, Some(192));

        for (dim, code) in [(256, "config-dim-mismatch"), (0, "invalid-config-dim")] {
            let bad = model_config("zero-shot-test", |c| {
                c["speaker_embedding_dim"] = json!(dim)
            });
            let err = OnnxEngine::load(&model, &bad, "cpu")
                .err()
                .unwrap_or_else(|| panic!("speaker_embedding_dim {dim} must fail the load"))
                .to_string();
            assert!(
                err.contains(&format!("piper-plus: speaker_embedding: {code}")),
                "{err}"
            );
        }
    }

    #[test]
    fn engine_without_speaker_embedding_input_needs_no_width() {
        let Some(model) = multilingual_model() else {
            eprintln!("SKIP: multilingual-test-medium.onnx missing");
            return;
        };
        let (_dir, model) = isolated(&model);
        let config = model_config("multilingual-test-medium", |c| {
            c["speaker_embedding_dim"] = json!(192)
        });
        let engine = OnnxEngine::load(&model, &config, "cpu").expect("no input, no width");
        assert_eq!(engine.capabilities().speaker_embedding_dim, None);
    }

    #[test]
    fn caller_embedding_of_the_wrong_width_is_rejected() {
        let Some(model) = zero_shot_model() else {
            eprintln!("SKIP: zero-shot-test.onnx missing");
            return;
        };
        let (_dir, model) = isolated(&model);
        let config = model_config("zero-shot-test", |_| {});
        let mut engine = OnnxEngine::load(&model, &config, "cpu").unwrap();
        let err = engine
            .synthesize(&SynthesisRequest {
                phoneme_ids: vec![1, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 2],
                speaker_embedding: Some(vec![0.1; 256]),
                ..Default::default()
            })
            .expect_err("a 256-value embedding for a 192-wide model must fail");
        assert!(
            err.to_string()
                .contains("piper-plus: speaker_embedding: wrong-dim"),
            "{err}"
        );
    }

    /// `OnnxEngine::synthesize` with no explicit scales uses the config's
    /// `inference` section: noise 0 makes the output deterministic, so the
    /// audio must equal the one synthesized with the same values given
    /// explicitly, and `length_scale` 2.0 from the config must make it longer
    /// than an explicit `length_scale` 1.0.
    #[test]
    fn engine_takes_unset_scales_from_the_config_inference_section() {
        let Some(model) = multilingual_model() else {
            eprintln!("SKIP: multilingual-test-medium.onnx missing");
            return;
        };
        let (_dir, model) = isolated(&model);
        let ids: Vec<i64> = vec![1, 10, 0, 11, 0, 12, 0, 13, 0, 14, 0, 15, 0, 16, 0, 17, 0, 2];

        let from_config =
            model_config(
                "multilingual-test-medium",
                |c| {
                    c["inference"] =
                        json!({"noise_scale": 0.0, "length_scale": 2.0, "noise_scale_w": 0.0})
                },
            );
        let mut engine = OnnxEngine::load(&model, &from_config, "cpu").unwrap();
        let implicit = engine
            .synthesize(&SynthesisRequest {
                phoneme_ids: ids.clone(),
                language_id: Some(0),
                ..Default::default()
            })
            .unwrap();
        let explicit_short = engine
            .synthesize(&SynthesisRequest {
                phoneme_ids: ids.clone(),
                language_id: Some(0),
                length_scale: Some(1.0),
                ..Default::default()
            })
            .unwrap();

        let default_config = model_config("multilingual-test-medium", |_| {});
        let mut engine = OnnxEngine::load(&model, &default_config, "cpu").unwrap();
        let explicit = engine
            .synthesize(&SynthesisRequest {
                phoneme_ids: ids,
                language_id: Some(0),
                noise_scale: Some(0.0),
                length_scale: Some(2.0),
                noise_w: Some(0.0),
                ..Default::default()
            })
            .unwrap();

        assert_eq!(
            implicit.audio, explicit.audio,
            "unset scales must come from config.json inference (0.0 / 2.0 / noise_scale_w 0.0)"
        );
        assert!(
            explicit_short.audio.len() < implicit.audio.len(),
            "an explicit length_scale 1.0 must win over the config's 2.0 ({} vs {})",
            explicit_short.audio.len(),
            implicit.audio.len()
        );
    }

    /// `PiperVoice::load` (the library entry) fails on an unsupported
    /// `phoneme_type` instead of continuing with another phonemizer.
    #[test]
    fn voice_load_rejects_espeak_config() {
        let Some(model) = multilingual_model() else {
            eprintln!("SKIP: multilingual-test-medium.onnx missing");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.json");
        let mut json: Value = serde_json::from_str(
            &std::fs::read_to_string(models_dir().join("multilingual-test-medium.onnx.json"))
                .unwrap(),
        )
        .unwrap();
        json["phoneme_type"] = json!("espeak");
        std::fs::write(&config_path, json.to_string()).unwrap();
        let err = piper_plus::PiperVoice::load(&model, Some(&config_path), "cpu")
            .err()
            .expect("espeak config must not load")
            .to_string();
        assert!(
            err.contains("piper-plus: config: unsupported-phoneme-type"),
            "{err}"
        );
    }
}
