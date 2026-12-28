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
    ConfigDim, PhonemeType, SpeakerEmbeddingAxis, VoiceConfig, resolve_speaker_embedding_dim,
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
    // `config` (optional): other keys written next to phoneme_type, e.g. an
    // openjtalk config with two languages. `expected_kind` does not depend on
    // them.
    if let Some(extra) = case.get("config").and_then(Value::as_object) {
        for (key, value) in extra {
            json[key] = value.clone();
        }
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
        section["default"].as_str()
    );
    for case in cases(&fx, "phoneme_type") {
        let name = case["name"].as_str().unwrap();
        let loaded = VoiceConfig::from_json_str(&phoneme_type_config(case));
        if let Some(kind) = case["expected_kind"].as_str() {
            let config = loaded.unwrap_or_else(|e| panic!("{name}: must load, got {e}"));
            assert_eq!(config.phoneme_type.phonemizer_kind(), Some(kind), "{name}");
            // The case's other keys reached the config (an openjtalk config
            // with two languages is a multilingual model to the lid input).
            if let Some(n) = case["config"]["num_languages"].as_u64() {
                assert_eq!(config.num_languages as u64, n, "{name}");
                assert_eq!(config.is_multilingual(), n > 1, "{name}");
            }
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
        // The value goes through config.json parsing, as in a real load: a
        // value that is not a JSON integer must reach the resolver and fail
        // with `invalid-config-dim`, not with a JSON type error.
        let mut json = json!({"phoneme_id_map": {"^": [1], "_": [0], "$": [2]}});
        if !case["config_dim"].is_null() {
            json["speaker_embedding_dim"] = case["config_dim"].clone();
        }
        let config = VoiceConfig::from_json_str(&json.to_string())
            .unwrap_or_else(|e| panic!("{name}: config must parse, got {e}"));
        let got = resolve_speaker_embedding_dim(
            axis(&case["graph_dim"]),
            config.speaker_embedding_dim.as_ref(),
        );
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

/// The config key is read from config.json (top-level). A value that is not
/// a JSON integer is kept as read, so the load of a model that has a
/// `speaker_embedding` input fails with `invalid-config-dim`, and the config
/// itself still loads (a model without the input does not use the width).
#[test]
fn speaker_embedding_dim_is_read_from_config() {
    let read = |value: Value| {
        let mut json = json!({"phoneme_id_map": {"^": [1]}});
        json["speaker_embedding_dim"] = value;
        VoiceConfig::from_json_str(&json.to_string())
            .unwrap_or_else(|e| panic!("config must load, got {e}"))
            .speaker_embedding_dim
    };
    assert_eq!(read(json!(192)), Some(ConfigDim::Integer(192)));
    assert_eq!(read(json!(-1)), Some(ConfigDim::Integer(-1)));
    assert_eq!(read(Value::Null), None);
    assert_eq!(
        read(json!(192.5)),
        Some(ConfigDim::NotInteger("192.5".into()))
    );
    assert_eq!(
        read(json!("192")),
        Some(ConfigDim::NotInteger("\"192\"".into()))
    );
    assert_eq!(
        read(json!(true)),
        Some(ConfigDim::NotInteger("true".into()))
    );
    let config =
        VoiceConfig::from_json_str(&json!({"phoneme_id_map": {"^": [1]}}).to_string()).unwrap();
    assert_eq!(config.speaker_embedding_dim, None);
}

// ---------------------------------------------------------------------------
// Public API kept from before #1071 / #1082 (crates.io compatibility)
// ---------------------------------------------------------------------------

/// The scale fields and arguments stay `f32`; a value given there is an
/// explicit value and wins over the config's `inference` section. Their
/// `Default` is the fallback 0.4 / 1.0 / 0.5.
#[cfg(feature = "onnx")]
#[test]
fn scale_fields_keep_their_f32_types_and_defaults() {
    use piper_plus::config::{DEFAULT_LENGTH_SCALE, DEFAULT_NOISE_SCALE, DEFAULT_NOISE_W, Scales};
    use piper_plus::{SynthesisParams, SynthesisRequest};

    let request = SynthesisRequest::default();
    let (n, l, w): (f32, f32, f32) = (request.noise_scale, request.length_scale, request.noise_w);
    assert_eq!(
        (n, l, w),
        (DEFAULT_NOISE_SCALE, DEFAULT_LENGTH_SCALE, DEFAULT_NOISE_W)
    );
    let params = SynthesisParams::default();
    let (n, l, w): (f32, f32, f32) = (params.noise_scale, params.length_scale, params.noise_w);
    assert_eq!(
        (n, l, w),
        (DEFAULT_NOISE_SCALE, DEFAULT_LENGTH_SCALE, DEFAULT_NOISE_W)
    );

    let request = piper_plus::input::JsonlUtterance::parse(r#"{"phoneme_ids": [1, 2]}"#)
        .unwrap()
        .to_request(0.3, 1.1, 0.7);
    assert_eq!(
        (request.noise_scale, request.length_scale, request.noise_w),
        (0.3, 1.1, 0.7)
    );

    let scales = Scales {
        noise_scale: 0.667,
        length_scale: 1.25,
        noise_w: 0.8,
    };
    let request = SynthesisRequest::default().with_scales(scales);
    assert_eq!(
        (request.noise_scale, request.length_scale, request.noise_w),
        (0.667, 1.25, 0.8)
    );
    let params = SynthesisParams::default().with_scales(scales);
    assert_eq!(
        (params.noise_scale, params.length_scale, params.noise_w),
        (0.667, 1.25, 0.8)
    );
}

/// `PhonemeType::Espeak` / `Text` and `VoiceConfig::needs_prosody` are kept
/// (deprecated). No config.json reads as `Espeak` / `Text` (the load fails
/// with `unsupported-phoneme-type`), and every type that loads uses prosody.
#[test]
#[allow(deprecated)]
fn deprecated_config_api_is_kept() {
    assert_eq!(PhonemeType::Espeak.phonemizer_kind(), None);
    assert_eq!(PhonemeType::Text.phonemizer_kind(), None);
    for value in ["openjtalk", "bilingual", "multilingual"] {
        let config = VoiceConfig::from_json_str(
            &json!({
                "phoneme_type": value,
                "phoneme_id_map": {"^": [1]},
                "language_id_map": {"ja": 0}
            })
            .to_string(),
        )
        .unwrap();
        assert!(config.needs_prosody(), "{value}");
    }
    let config =
        VoiceConfig::from_json_str(&json!({"phoneme_id_map": {"^": [1]}}).to_string()).unwrap();
    assert!(config.needs_prosody(), "phoneme_type absent = multilingual");
    for value in ["espeak", "text"] {
        let err = VoiceConfig::from_json_str(
            &json!({"phoneme_type": value, "phoneme_id_map": {"^": [1]}}).to_string(),
        )
        .expect_err("espeak / text must not load");
        assert!(
            err.to_string()
                .contains("piper-plus: config: unsupported-phoneme-type"),
            "{value}: {err}"
        );
    }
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
        assert_eq!(engine.capabilities().speaker_embedding_dim, 192);

        let none = model_config("zero-shot-test", |_| {});
        let engine = OnnxEngine::load(&model, &none, "cpu").expect("no config dim loads");
        assert_eq!(engine.capabilities().speaker_embedding_dim, 192);

        for (dim, code) in [
            (json!(256), "config-dim-mismatch"),
            (json!(0), "invalid-config-dim"),
            // Not a JSON integer, even though it reads as the graph's 192.
            (json!("192"), "invalid-config-dim"),
            (json!(192.5), "invalid-config-dim"),
        ] {
            let bad = model_config("zero-shot-test", |c| {
                c["speaker_embedding_dim"] = dim.clone()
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
        for dim in [json!(192), json!("192")] {
            let config = model_config("multilingual-test-medium", |c| {
                c["speaker_embedding_dim"] = dim.clone()
            });
            let engine = OnnxEngine::load(&model, &config, "cpu").expect("no input, no width");
            assert!(!engine.capabilities().has_speaker_embedding);
            assert_eq!(engine.capabilities().speaker_embedding_dim, 0);
        }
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

    /// `OnnxEngine::resolve_scales` with no explicit scales takes the config's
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
        let unset = engine.resolve_scales(None, None, None);
        assert_eq!(
            (unset.noise_scale, unset.length_scale, unset.noise_w),
            (0.0, 2.0, 0.0)
        );
        let implicit = engine
            .synthesize(
                &SynthesisRequest {
                    phoneme_ids: ids.clone(),
                    language_id: Some(0),
                    ..Default::default()
                }
                .with_scales(unset),
            )
            .unwrap();
        let explicit_short = engine
            .synthesize(
                &SynthesisRequest {
                    phoneme_ids: ids.clone(),
                    language_id: Some(0),
                    ..Default::default()
                }
                .with_scales(engine.resolve_scales(None, Some(1.0), None)),
            )
            .unwrap();

        let default_config = model_config("multilingual-test-medium", |_| {});
        let mut engine = OnnxEngine::load(&model, &default_config, "cpu").unwrap();
        let explicit = engine
            .synthesize(&SynthesisRequest {
                phoneme_ids: ids,
                language_id: Some(0),
                noise_scale: 0.0,
                length_scale: 2.0,
                noise_w: 0.0,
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

    /// `PiperVoice::resolve_scales` / `text_to_wav_file` (no scale arguments)
    /// take the config's `inference` section; an explicit value wins.
    #[test]
    fn voice_takes_unset_scales_from_the_config_inference_section() {
        let Some(model) = multilingual_model() else {
            eprintln!("SKIP: multilingual-test-medium.onnx missing");
            return;
        };
        let (dir, model) = isolated(&model);
        let config_path = dir.path().join("config.json");
        let mut json: Value = serde_json::from_str(
            &std::fs::read_to_string(models_dir().join("multilingual-test-medium.onnx.json"))
                .unwrap(),
        )
        .unwrap();
        json["inference"] = json!({"noise_scale": 0.0, "length_scale": 2.0, "noise_w": 0.0});
        std::fs::write(&config_path, json.to_string()).unwrap();
        let mut voice = piper_plus::PiperVoice::load(&model, Some(&config_path), "cpu").unwrap();

        let unset = voice.resolve_scales(None, None, None);
        assert_eq!(
            (unset.noise_scale, unset.length_scale, unset.noise_w),
            (0.0, 2.0, 0.0)
        );
        let explicit = voice.resolve_scales(Some(0.4), None, Some(0.5));
        assert_eq!(
            (
                explicit.noise_scale,
                explicit.length_scale,
                explicit.noise_w
            ),
            (0.4, 2.0, 0.5)
        );

        let text = "今日は良い天気ですね。";
        let params = piper_plus::SynthesisParams::default();
        let from_config = voice
            .synthesize_with_params(text, &params.clone().with_scales(unset))
            .unwrap();
        let wav = dir.path().join("out.wav");
        let file_result = voice.text_to_wav_file(text, &wav, None, None).unwrap();
        assert_eq!(
            file_result.audio, from_config.audio,
            "text_to_wav_file takes no scales, so it must use the config's inference section"
        );
        let fallback = voice
            .synthesize_with_params(
                text,
                &piper_plus::SynthesisParams {
                    noise_scale: 0.0,
                    noise_w: 0.0,
                    ..params
                },
            )
            .unwrap();
        assert!(
            fallback.audio.len() < from_config.audio.len(),
            "an explicit length_scale 1.0 must win over the config's 2.0"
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

// ---------------------------------------------------------------------------
// default_languages (#1442): the languages of a config without a map
// ---------------------------------------------------------------------------

/// A config without a language_id_map is phonemized over the fixture's
/// languages whatever its `language` block says (an upstream voice's
/// `en_GB`); the case's `language` (the code given with the text) adds `sv`
/// to a multilingual config only for the code `sv`, and `pt-PT` reads `pt`
/// as European Portuguese. No code a G2P reads stops a map-less config, a
/// `bilingual` one given `sv` / `es` / `pt-PT` included. Python and Go read
/// the same cases. The Latin-script reading (`latin_language`, `latin_texts`)
/// is checked through the phonemizer in `voice::default_language_tests` and
/// the CLI.
#[test]
fn default_languages_ignore_the_language_block() {
    let fx = fixture();
    let cases = cases(&fx, "default_languages");
    assert!(!cases.is_empty());
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let mut json = json!({"phoneme_id_map": {"^": [1], "_": [0], "$": [2]}});
        for (key, value) in case["config"].as_object().unwrap() {
            json[key] = value.clone();
        }
        let config =
            VoiceConfig::from_json_str(&json.to_string()).unwrap_or_else(|e| panic!("{name}: {e}"));
        let expected: Vec<String> = case["expected_languages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        let code = case.get("language").and_then(Value::as_str);
        assert_eq!(config.phonemizer_languages_for(code), expected, "{name}");
        if let Some(code) = code {
            assert_eq!(
                config.resolve_text_language_id(code).ok(),
                Some(None),
                "{name}: {code} reads without an ID"
            );
        }
        if code.is_none() {
            assert_eq!(config.phonemizer_languages(), expected, "{name}");
        }
    }
}
