//! Acceptance ranges of the three synthesis scales (Issue #1084 item 8).
//!
//! Spec: `docs/spec/inference-input-contract.toml` `[scales]` —
//! noise_scale and noise_w in `[0, 5]`, length_scale in `(0, 5]`, NaN and
//! infinities rejected. A rejected value fails before inference with a message
//! that starts `piper-plus: scales: <code>`.
//!
//! The cases come from the shared fixture
//! `tests/fixtures/phoneme_input/scale_range_cases.json`: each case sets one
//! scale to `value` and leaves the other two at the fixture `defaults`.
//!
//! The `onnx`-gated tests run every public synthesis entry point of
//! piper-core against the small multilingual test model (tracked in git):
//! `OnnxEngine::synthesize`, `PiperVoice::synthesize_with_params`,
//! `PiperVoice::synthesize_stream`, `PiperVoice::synthesize_sentences`,
//! `PiperVoice::synthesize_sentence_of_input`, `PiperVoice::synthesize_text`
//! and `WasmVoice::synthesize_ids`.

use std::path::PathBuf;

use piper_plus::PiperError;
use serde_json::Value;

const SCALE_RANGE_FIXTURE: &str = "tests/fixtures/phoneme_input/scale_range_cases.json";

fn repo_root() -> PathBuf {
    // tests live at src/rust/piper-core/tests/; the repo root is 3 parents up
    // from the crate dir.
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[derive(Debug, Clone)]
struct ScaleCase {
    name: String,
    error_code: Option<String>,
    noise_scale: f32,
    length_scale: f32,
    noise_w: f32,
}

fn scale_cases() -> Vec<ScaleCase> {
    let path = repo_root().join(SCALE_RANGE_FIXTURE);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read fixture {}: {e}", path.display()));
    let fixture: Value = serde_json::from_str(&text).expect("fixture is valid JSON");
    let default = |key: &str| {
        fixture["defaults"][key]
            .as_f64()
            .unwrap_or_else(|| panic!("defaults.{key} is a number")) as f32
    };
    let cases = fixture["cases"].as_array().expect("cases is an array");
    assert!(!cases.is_empty(), "cases must not be empty");
    cases
        .iter()
        .map(|case| {
            let name = case["name"].as_str().expect("name is a string").to_string();
            let value = case["value"].as_f64().expect("value is a number") as f32;
            let valid = case["valid"].as_bool().expect("valid is a bool");
            let error_code = case["error_code"].as_str().map(String::from);
            assert_eq!(
                valid,
                error_code.is_none(),
                "{name}: an invalid case needs an error_code, a valid one none"
            );
            let mut out = ScaleCase {
                name,
                error_code,
                noise_scale: default("noise_scale"),
                length_scale: default("length_scale"),
                noise_w: default("noise_w"),
            };
            match case["scale"].as_str().expect("scale is a string") {
                "noise_scale" => out.noise_scale = value,
                "length_scale" => out.length_scale = value,
                "noise_w" => out.noise_w = value,
                other => panic!("{}: unknown scale {other:?}", out.name),
            }
            out
        })
        .collect()
}

/// A valid case must be accepted; an invalid one rejected with its code.
fn assert_outcome<T>(entry: &str, case: &ScaleCase, result: Result<T, PiperError>) {
    match (&case.error_code, result) {
        (None, Ok(_)) => {}
        (None, Err(e)) => panic!("{entry} / {}: valid scales were rejected: {e}", case.name),
        (Some(code), Ok(_)) => panic!(
            "{entry} / {}: out-of-range scales were accepted (expected {code})",
            case.name
        ),
        (Some(code), Err(e)) => {
            let msg = e.to_string();
            assert!(
                msg.contains(&format!("piper-plus: scales: {code}")),
                "{entry} / {}: error lacks \"piper-plus: scales: {code}\": {msg}",
                case.name
            );
        }
    }
}

/// Model-free: the range check every entry point calls, on the fixture cases.
#[test]
fn validate_scales_follows_the_range_fixture() {
    for case in scale_cases() {
        let result =
            piper_plus::scales::validate_scales(case.noise_scale, case.length_scale, case.noise_w);
        assert_outcome("scales::validate_scales", &case, result);
    }
}

/// NaN and infinities are not representable in the JSON fixture.
#[test]
fn validate_scales_rejects_nan_and_infinity() {
    use piper_plus::scales::validate_scales;
    for (scales, code) in [
        ((f32::NAN, 1.0, 0.5), "noise-scale-out-of-range"),
        ((0.4, f32::NAN, 0.5), "length-scale-out-of-range"),
        ((0.4, 1.0, f32::NAN), "noise-w-out-of-range"),
        ((f32::INFINITY, 1.0, 0.5), "noise-scale-out-of-range"),
        ((0.4, f32::INFINITY, 0.5), "length-scale-out-of-range"),
        ((0.4, 1.0, f32::NEG_INFINITY), "noise-w-out-of-range"),
    ] {
        let err = validate_scales(scales.0, scales.1, scales.2)
            .expect_err("NaN / infinity must be rejected")
            .to_string();
        assert!(
            err.contains(&format!("piper-plus: scales: {code}")),
            "{scales:?}: {err}"
        );
    }
}

#[cfg(feature = "onnx")]
mod with_model {
    use super::{ScaleCase, assert_outcome, repo_root, scale_cases};
    use piper_plus::config::VoiceConfig;
    use piper_plus::engine::{OnnxEngine, SynthesisRequest};
    use piper_plus::wasm::WasmVoice;
    use piper_plus::{PiperError, PiperVoice, SynthesisParams};
    use std::path::PathBuf;

    /// `tests/fixtures/audio-corpus/parity/phoneme_ids.jsonl` の ID 列。
    const PHONEME_IDS: [i64; 12] = [1, 10, 0, 11, 0, 12, 0, 13, 0, 14, 0, 2];
    const TEXT: &str = "こんにちは";

    fn model_path() -> PathBuf {
        let model = repo_root().join("test/models/multilingual-test-medium.onnx");
        assert!(model.is_file(), "test model missing: {}", model.display());
        model
    }

    fn config_path() -> PathBuf {
        repo_root().join("test/models/multilingual-test-medium.onnx.json")
    }

    fn voice() -> PiperVoice {
        PiperVoice::load(&model_path(), Some(&config_path()), "cpu").expect("load test model")
    }

    fn params(case: &ScaleCase) -> SynthesisParams {
        SynthesisParams {
            language_override: Some("ja".to_string()),
            noise_scale: case.noise_scale,
            length_scale: case.length_scale,
            noise_w: case.noise_w,
            ..Default::default()
        }
    }

    fn nan_cases() -> Vec<ScaleCase> {
        let base = ScaleCase {
            name: String::new(),
            error_code: None,
            noise_scale: 0.4,
            length_scale: 1.0,
            noise_w: 0.5,
        };
        vec![
            ScaleCase {
                name: "noise_scale_nan".into(),
                error_code: Some("noise-scale-out-of-range".into()),
                noise_scale: f32::NAN,
                ..base.clone()
            },
            ScaleCase {
                name: "length_scale_nan".into(),
                error_code: Some("length-scale-out-of-range".into()),
                length_scale: f32::NAN,
                ..base.clone()
            },
            ScaleCase {
                name: "noise_w_inf".into(),
                error_code: Some("noise-w-out-of-range".into()),
                noise_w: f32::INFINITY,
                ..base
            },
        ]
    }

    fn all_cases() -> Vec<ScaleCase> {
        let mut cases = scale_cases();
        cases.extend(nan_cases());
        cases
    }

    #[test]
    fn engine_synthesize_checks_scale_range() {
        let config = VoiceConfig::load(&config_path()).expect("load config");
        let mut engine = OnnxEngine::load(&model_path(), &config, "cpu").expect("load engine");
        for case in all_cases() {
            let request = SynthesisRequest {
                phoneme_ids: PHONEME_IDS.to_vec(),
                language_id: Some(0),
                noise_scale: case.noise_scale,
                length_scale: case.length_scale,
                noise_w: case.noise_w,
                ..Default::default()
            };
            assert_outcome("OnnxEngine::synthesize", &case, engine.synthesize(&request));
        }
    }

    #[test]
    fn voice_synthesize_with_params_checks_scale_range() {
        let mut voice = voice();
        for case in all_cases() {
            let result = voice.synthesize_with_params(TEXT, &params(&case));
            assert_outcome("PiperVoice::synthesize_with_params", &case, result);
        }
    }

    #[test]
    fn voice_synthesize_stream_checks_scale_range() {
        let mut voice = voice();
        for case in all_cases() {
            let result: Result<Vec<_>, PiperError> = voice
                .synthesize_stream("今日は晴れです。明日は雨です。", &params(&case))
                .collect();
            if let Ok(chunks) = &result {
                assert_eq!(chunks.len(), 2, "{}", case.name);
            }
            assert_outcome("PiperVoice::synthesize_stream", &case, result);
        }
        // With no sentence to synthesize, out-of-range scales still fail.
        let bad = ScaleCase {
            name: "empty_text_length_scale_0".into(),
            error_code: Some("length-scale-out-of-range".into()),
            noise_scale: 0.4,
            length_scale: 0.0,
            noise_w: 0.5,
        };
        let result: Result<Vec<_>, PiperError> =
            voice.synthesize_stream("", &params(&bad)).collect();
        assert_outcome("PiperVoice::synthesize_stream(\"\")", &bad, result);
    }

    #[test]
    fn voice_synthesize_sentences_checks_scale_range() {
        let mut voice = voice();
        for case in all_cases() {
            let sentences = vec!["今日は晴れです。".to_string(), "明日は雨です。".to_string()];
            let result: Result<Vec<_>, PiperError> = voice
                .synthesize_sentences(sentences, &params(&case))
                .collect();
            if let Ok(chunks) = &result {
                assert_eq!(chunks.len(), 2, "{}", case.name);
            }
            assert_outcome("PiperVoice::synthesize_sentences", &case, result);
        }
    }

    #[test]
    fn voice_synthesize_sentence_of_input_checks_scale_range() {
        let mut voice = voice();
        for case in all_cases() {
            for input_is_short in [true, false] {
                let result =
                    voice.synthesize_sentence_of_input(TEXT, &params(&case), input_is_short);
                assert_outcome("PiperVoice::synthesize_sentence_of_input", &case, result);
            }
        }
    }

    #[test]
    #[allow(deprecated)]
    fn voice_synthesize_text_checks_scale_range() {
        let mut voice = voice();
        for case in all_cases() {
            let result = voice.synthesize_text(
                TEXT,
                None,
                Some("ja"),
                case.noise_scale,
                case.length_scale,
                case.noise_w,
            );
            assert_outcome("PiperVoice::synthesize_text", &case, result);
        }
    }

    #[test]
    fn wasm_voice_synthesize_ids_checks_scale_range() {
        let model = std::fs::read(model_path()).expect("read model");
        let config = std::fs::read_to_string(config_path()).expect("read config");
        let mut voice = WasmVoice::load_from_bytes(&model, &config).expect("load wasm voice");
        for case in all_cases() {
            let result = voice.synthesize_ids(
                &PHONEME_IDS,
                None,
                Some(0),
                case.noise_scale,
                case.length_scale,
                case.noise_w,
            );
            assert_outcome("WasmVoice::synthesize_ids", &case, result);
        }
    }

    /// The range applies to what the caller passed, not to the value an SSML
    /// `<prosody rate>` makes of it: length_scale 5.0 (the ceiling) inside
    /// `rate="x-slow"` (×1.5) reaches the model as 7.5 and must still play.
    #[test]
    fn ssml_rate_is_applied_after_the_range_check() {
        let mut voice = voice();
        let params = SynthesisParams {
            language_override: Some("ja".to_string()),
            length_scale: 5.0,
            ..Default::default()
        };
        let result = voice
            .synthesize_with_params(
                "<speak><prosody rate=\"x-slow\">こんにちは</prosody></speak>",
                &params,
            )
            .expect("SSML rate must not trip the scale range check");
        assert!(!result.audio.is_empty());
    }
}
