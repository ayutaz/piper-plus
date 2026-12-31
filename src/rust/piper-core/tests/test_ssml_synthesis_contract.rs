//! SSML synthesis contract (#1080): what the synthesis path does with the
//! parsed segments (`docs/spec/ssml-contract.toml` `[synthesis]`).
//!
//! Reads `synthesis_cases` from the shared fixture
//! `tests/fixtures/ssml/contract.json` (generated from the Python runtime's
//! `PiperVoice._synthesize_ssml_segments`) and runs each `ssml` through the
//! production SSML synthesis function `piper_plus::segments::synthesize_ssml`
//! with a fake model. The fake model records each call (text, rate) and
//! returns a short marker; the expected steps then give the exact audio:
//!
//!   - `{"speech": text, "rate": r}` -> one model call with that text and
//!     rate, whose marker samples appear in the output;
//!   - `{"silence": n}` -> n zero samples (a `<break>`, or the sentence
//!     silence at the end, both rounded half to even).
//!
//! No short-text padding (Strategy C) is added per segment. The test at the
//! bottom checks that on the real `PiperVoice` with the small test model.

#![cfg(feature = "onnx")]

use std::path::{Path, PathBuf};

use piper_plus::segments::synthesize_ssml;
use piper_plus::{PiperVoice, SynthesisParams, SynthesisResult};
use serde_json::Value;

/// Samples the fake model returns for each call (non-zero, so they cannot
/// be confused with silence).
const MARKER: [i16; 7] = [7; 7];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn load_fixture() -> Value {
    let path = repo_root().join("tests/fixtures/ssml/contract.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("cannot parse {}: {e}", path.display()))
}

fn marker_result(sample_rate: u32) -> SynthesisResult {
    SynthesisResult {
        audio: MARKER.to_vec(),
        sample_rate,
        infer_seconds: 0.0,
        audio_seconds: MARKER.len() as f64 / f64::from(sample_rate),
        durations: None,
        phoneme_ids: None,
        leading_silence_seconds: 0.0,
        front_trim_samples: 0,
    }
}

#[test]
fn synthesis_cases_match_python() {
    let fixture = load_fixture();
    let synthesis = &fixture["synthesis"];
    assert_eq!(
        synthesis["short_text_padding_per_segment"].as_bool(),
        Some(false)
    );
    assert_eq!(
        synthesis["sentence_silence_added_by"].as_str(),
        Some("library")
    );
    let cases = fixture["synthesis_cases"]
        .as_array()
        .expect("contract.json must carry synthesis_cases");
    assert!(!cases.is_empty(), "synthesis_cases is empty");

    let mut failures = Vec::new();
    for case in cases {
        let id = case["id"].as_str().expect("id");
        let ssml = case["ssml"].as_str().expect("ssml");
        let sample_rate = case["sample_rate"].as_u64().expect("sample_rate") as u32;
        let sentence_silence = case["sentence_silence"].as_f64().expect("sentence_silence");

        let mut want_calls: Vec<(String, f64)> = Vec::new();
        let mut want_audio: Vec<i16> = Vec::new();
        for step in case["expected"].as_array().expect("expected") {
            if let Some(text) = step.get("speech") {
                want_calls.push((
                    text.as_str().expect("speech").to_string(),
                    step["rate"].as_f64().expect("rate"),
                ));
                want_audio.extend(MARKER);
            } else {
                let n = step["silence"].as_u64().expect("silence") as usize;
                want_audio.resize(want_audio.len() + n, 0);
            }
        }

        let mut calls: Vec<(String, f32)> = Vec::new();
        let out = synthesize_ssml(ssml, sample_rate, sentence_silence, |text, rate| {
            calls.push((text.to_string(), rate));
            Ok(marker_result(sample_rate))
        });
        let out = match out {
            Ok(out) => out,
            Err(e) => {
                failures.push(format!("{id}: error {e}"));
                continue;
            }
        };

        let calls_match = calls.len() == want_calls.len()
            && calls
                .iter()
                .zip(&want_calls)
                .all(|((t, r), (wt, wr))| t == wt && (f64::from(*r) - wr).abs() <= 1e-5);
        if !calls_match {
            failures.push(format!("{id}: calls {calls:?}, want {want_calls:?}"));
        }
        if out.audio != want_audio {
            failures.push(format!(
                "{id}: {} samples ({} zero), want {} ({} zero)",
                out.audio.len(),
                out.audio.iter().filter(|s| **s == 0).count(),
                want_audio.len(),
                want_audio.iter().filter(|s| **s == 0).count()
            ));
        }
        assert_eq!(out.sample_rate, sample_rate);
    }
    assert!(
        failures.is_empty(),
        "ssml synthesis:\n{}",
        failures.join("\n")
    );
}

/// On the real voice, an SSML document is synthesized segment by segment
/// with no short-text padding, and ends with `sentence_silence` once.
/// The same short text as plain text is padded (Strategy C), which is how
/// the two differ.
#[test]
fn voice_ssml_path_has_no_per_segment_padding() {
    let model = repo_root().join("test/models/multilingual-test-medium.onnx");
    if !model.exists() {
        eprintln!("skip: {} not found", model.display());
        return;
    }
    let mut voice = match PiperVoice::load(&model, None, "cpu") {
        Ok(v) => v,
        Err(e) => {
            eprintln!("skip: failed to load test model: {e}");
            return;
        }
    };
    // sentence_silence 0 for `plain`: plain text ends every sentence with
    // the sentence silence (#1503), which is not part of the speech.
    let base = SynthesisParams {
        language_override: Some("ja".to_string()),
        noise_scale: 0.0,
        noise_w: 0.0,
        sentence_silence: 0.0,
        ..Default::default()
    };
    let text = "こんにちは";
    let plain = voice.synthesize_with_params(text, &base).expect("plain");
    let sr = plain.sample_rate;
    // Strategy C pads short plain text with 300 ms on each side.
    let pad = (u64::from(sr) * 300 / 1000) as usize;
    assert!(plain.audio.len() > 2 * pad);
    let speech = &plain.audio[pad..plain.audio.len() - pad];

    let no_silence = SynthesisParams {
        sentence_silence: 0.0,
        ..base.clone()
    };
    let ssml = voice
        .synthesize_with_params(&format!("<speak>{text}</speak>"), &no_silence)
        .expect("ssml");
    assert_eq!(ssml.audio, speech, "SSML segment must not be padded");

    // Cc is stripped before SSML detection, as Python's synthesize_stream_raw
    // does (input-sanitize contract): U+001C<speak> is the same document.
    let separated = voice
        .synthesize_with_params(&format!("\u{1c}<speak>{text}</speak>"), &no_silence)
        .expect("ssml after U+001C");
    assert_eq!(
        separated.audio, speech,
        "U+001C<speak> must be read as SSML"
    );

    let with_silence = SynthesisParams {
        sentence_silence: 0.2,
        ..base
    };
    let ssml = voice
        .synthesize_with_params(&format!("<speak>{text}</speak>"), &with_silence)
        .expect("ssml");
    let tail = (0.2 * f64::from(sr)).round_ties_even() as usize;
    assert_eq!(ssml.audio.len(), speech.len() + tail);
    assert_eq!(&ssml.audio[..speech.len()], speech);
    assert!(ssml.audio[speech.len()..].iter().all(|s| *s == 0));
}
