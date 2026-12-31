//! Plain non-streaming synthesis is sentence by sentence (Issue #1503).
//!
//! `docs/spec/streaming-api-contract.toml` `[non_streaming]`: an entry that
//! returns the whole input's audio at once (`PiperVoice::synthesize_with_params`,
//! `PiperVoice::synthesize_with_timing`, `PiperVoice::text_to_wav_file`) splits
//! plain text with `streaming::split_sentences`, runs one inference per
//! sentence in order, and returns, for every sentence, its audio (its own
//! Strategy A / B and post-trim; Strategy C decided once for the whole input)
//! followed by trunc(sentence_silence * sample_rate) zeros, the last sentence
//! included. `sentence_silence` defaults to 0.2 s; 0 adds nothing. SSML stays
//! one unit. The canonical is the Python runtime's `PiperVoice.synthesize`
//! (`synthesize_stream_raw` / `_stream_phonemes_to_audio`), and
//! `synthesize_with_timing` for the timing offsets
//! (`docs/spec/phoneme-timing-contract.toml` `[concatenation]`).
//!
//! The first tests hand `segments::synthesize_text_sentences` (the loop
//! `PiperVoice::synthesize_with_params` runs) a fake model and check the
//! inference calls and the returned samples for every
//! `tests/fixtures/text_splitter/contract.json` `split_cases` entry. The
//! tests in `with_model` run the public entries against the small
//! multilingual test model when it is present and count the ONNX session runs.

#![cfg(feature = "onnx")]

use std::cell::RefCell;
use std::fs;
use std::path::PathBuf;
use std::rc::Rc;

use piper_plus::SynthesisResult;
use piper_plus::error::PiperError;
use serde_json::Value;

const SAMPLE_RATE: u32 = 22050;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .expect("repo root")
        .to_path_buf()
}

/// `split_cases` of `tests/fixtures/text_splitter/contract.json`:
/// `(input, expected sentences)`.
fn split_cases() -> Vec<(String, Vec<String>)> {
    let path = repo_root().join("tests/fixtures/text_splitter/contract.json");
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read fixture {}: {}", path.display(), e));
    let fixture: Value = serde_json::from_str(&text).expect("fixture is valid JSON");
    let cases = fixture["split_cases"]
        .as_array()
        .expect("split_cases is an array");
    assert!(!cases.is_empty(), "split_cases must not be empty");
    cases
        .iter()
        .map(|case| {
            let input = case["input"].as_str().expect("input").to_string();
            let expected = case["expected"]
                .as_array()
                .expect("expected is an array")
                .iter()
                .map(|s| s.as_str().expect("expected entry").to_string())
                .collect();
            (input, expected)
        })
        .collect()
}

/// `[non_streaming]` `default_sentence_silence` of the contract.
fn contract_default_sentence_silence() -> f64 {
    let path = repo_root().join("docs/spec/streaming-api-contract.toml");
    let text = fs::read_to_string(&path).expect("read streaming-api-contract.toml");
    let section = text
        .split("\n[non_streaming]\n")
        .nth(1)
        .expect("[non_streaming] section");
    let line = section
        .lines()
        .find(|l| l.starts_with("default_sentence_silence"))
        .expect("default_sentence_silence");
    line.split('=')
        .nth(1)
        .unwrap()
        .trim()
        .parse()
        .expect("a number")
}

/// trunc(sentence_silence * sample_rate), as Python's `int(...)`.
fn silence_samples(seconds: f64, sample_rate: u32) -> usize {
    if seconds > 0.0 {
        (seconds * f64::from(sample_rate)) as usize
    } else {
        0
    }
}

/// The fake model's audio for the `index`-th call: never zero, so the
/// silence between sentences can be told from speech.
fn fake_audio(sentence: &str, index: usize) -> Vec<i16> {
    vec![(index + 1) as i16; sentence.chars().count() + 1]
}

fn fake_result(sentence: &str, index: usize) -> SynthesisResult {
    let audio = fake_audio(sentence, index);
    SynthesisResult {
        audio_seconds: audio.len() as f64 / f64::from(SAMPLE_RATE),
        audio,
        sample_rate: SAMPLE_RATE,
        infer_seconds: 0.5,
        durations: Some(vec![2.0, 3.0, 1.0, 4.0]),
        // BOS, two phonemes, EOS
        phoneme_ids: Some(vec![1, 10, 11, 2]),
        leading_silence_seconds: 0.0,
        front_trim_samples: 0,
    }
}

type Calls = Rc<RefCell<Vec<(String, bool)>>>;

fn fake_model(calls: Calls) -> impl FnMut(&str, bool) -> Result<SynthesisResult, PiperError> {
    move |sentence: &str, input_is_short: bool| {
        let index = calls.borrow().len();
        calls
            .borrow_mut()
            .push((sentence.to_string(), input_is_short));
        Ok(fake_result(sentence, index))
    }
}

#[test]
fn split_cases_run_one_inference_per_sentence_and_join_with_silence() {
    let default = contract_default_sentence_silence();
    assert_eq!(
        piper_plus::SynthesisParams::default().sentence_silence,
        default,
        "SynthesisParams::default().sentence_silence is the contract default"
    );
    for silence in [default, 0.0, 0.05, 0.251] {
        for (input, expected) in split_cases() {
            let calls: Calls = Rc::new(RefCell::new(Vec::new()));
            let joined = piper_plus::segments::synthesize_text_sentences(
                &input,
                SAMPLE_RATE,
                silence,
                fake_model(Rc::clone(&calls)),
            )
            .unwrap_or_else(|e| panic!("input {input:?}: {e}"));

            // One inference per sentence, in order, each with the whole
            // input's Strategy C decision.
            let input_is_short = piper_plus::short_text::is_short_text(&input);
            let want_calls: Vec<(String, bool)> = expected
                .iter()
                .map(|s| (s.clone(), input_is_short))
                .collect();
            assert_eq!(*calls.borrow(), want_calls, "inference for {input:?}");

            // [sentence audio] + silence for every sentence, the last included.
            let gap = silence_samples(silence, SAMPLE_RATE);
            let mut want = Vec::new();
            let mut offsets = Vec::new();
            for (i, sentence) in expected.iter().enumerate() {
                offsets.push(want.len());
                want.extend(fake_audio(sentence, i));
                want.extend(std::iter::repeat_n(0i16, gap));
            }
            assert_eq!(
                joined.result.audio, want,
                "samples for {input:?} at {silence}"
            );
            assert_eq!(joined.result.sample_rate, SAMPLE_RATE);
            assert_eq!(
                joined.result.audio_seconds,
                want.len() as f64 / f64::from(SAMPLE_RATE)
            );
            assert_eq!(joined.result.infer_seconds, 0.5 * expected.len() as f64);
            let unit_offsets: Vec<usize> = joined.units.iter().map(|u| u.offset_samples).collect();
            assert_eq!(unit_offsets, offsets, "unit offsets for {input:?}");
            let unit_sentences: Vec<&str> =
                joined.units.iter().map(|u| u.sentence.as_str()).collect();
            assert_eq!(unit_sentences, expected, "unit sentences for {input:?}");
        }
    }
}

/// One sentence keeps its durations and phoneme IDs (they still line up with
/// the audio, the silence is after them); more than one has no single
/// duration tensor, so none is made up.
#[test]
fn joined_result_keeps_durations_only_for_one_sentence() {
    let calls: Calls = Rc::new(RefCell::new(Vec::new()));
    let one = piper_plus::segments::synthesize_text_sentences(
        "Hello world.",
        SAMPLE_RATE,
        0.2,
        fake_model(Rc::clone(&calls)),
    )
    .unwrap();
    assert_eq!(one.result.durations, Some(vec![2.0, 3.0, 1.0, 4.0]));
    assert_eq!(one.result.phoneme_ids, Some(vec![1, 10, 11, 2]));

    let two = piper_plus::segments::synthesize_text_sentences(
        "Hello. World!",
        SAMPLE_RATE,
        0.2,
        fake_model(Rc::new(RefCell::new(Vec::new()))),
    )
    .unwrap();
    assert_eq!(two.result.durations, None);
    assert_eq!(two.result.phoneme_ids, None);
}

/// `tests/fixtures/ssml/contract.json` `plain_sentence_silence_cases`: the
/// silence after a plain sentence is trunc(sentence_silence * sample_rate)
/// samples in binary64 (not round-half-even, which is SSML's).
#[test]
fn plain_sentence_silence_cases_match_the_fixture() {
    let path = repo_root().join("tests/fixtures/ssml/contract.json");
    let fixture: Value =
        serde_json::from_str(&fs::read_to_string(&path).expect("read ssml contract")).unwrap();
    let cases = fixture["plain_sentence_silence_cases"]
        .as_array()
        .expect("plain_sentence_silence_cases");
    assert!(!cases.is_empty());
    for case in cases {
        let id = case["id"].as_str().unwrap();
        let text = case["text"].as_str().unwrap();
        let sample_rate = case["sample_rate"].as_u64().unwrap() as u32;
        let seconds = case["sentence_silence"].as_f64().unwrap();
        let want = case["silence_samples"].as_u64().unwrap() as usize;
        assert_eq!(
            piper_plus::segments::plain_sentence_silence_samples(sample_rate, seconds),
            want,
            "{id}"
        );
        let joined =
            piper_plus::segments::synthesize_text_sentences(text, sample_rate, seconds, |s, _| {
                let mut r = fake_result(s, 0);
                r.sample_rate = sample_rate;
                Ok(r)
            })
            .unwrap();
        let speech = fake_audio(text, 0).len();
        assert_eq!(joined.units.len(), 1, "{id}");
        assert_eq!(joined.result.audio.len(), speech + want, "{id}");
        assert!(
            joined.result.audio[speech..].iter().all(|&s| s == 0),
            "{id}"
        );
    }
}

#[test]
fn an_error_stops_at_the_failing_sentence() {
    let calls: Calls = Rc::new(RefCell::new(Vec::new()));
    let recorder = Rc::clone(&calls);
    let err = piper_plus::segments::synthesize_text_sentences(
        "Ok one. Bad two. Never three.",
        SAMPLE_RATE,
        0.2,
        move |s: &str, short: bool| {
            recorder.borrow_mut().push((s.to_string(), short));
            if s.starts_with("Bad") {
                Err(PiperError::Inference("boom".to_string()))
            } else {
                Ok(fake_result(s, 0))
            }
        },
    )
    .expect_err("the second sentence fails");
    assert!(matches!(err, PiperError::Inference(ref m) if m == "boom"));
    assert_eq!(calls.borrow().len(), 2, "no inference past the failure");
}

/// `docs/spec/phoneme-timing-contract.toml` `[concatenation]`: each sentence's
/// entries are shifted by the samples already emitted (the earlier sentences'
/// audio and their sentence silence), PAD / BOS / EOS give no entry, a
/// sentence's Strategy C lead is added to its own entries, and the total is
/// the emitted length, the last silence included.
#[test]
fn timing_offsets_count_the_emitted_samples() {
    let config: piper_plus::VoiceConfig = serde_json::from_str(&format!(
        r#"{{"phoneme_id_map": {{"_": [0], "^": [1], "$": [2], "a": [10], "b": [11]}},
            "audio": {{"sample_rate": {SAMPLE_RATE}, "hop_size": 256}}}}"#
    ))
    .unwrap();
    let silence = 0.2;
    let lead = 0.01;
    let mut index = 0;
    let joined = piper_plus::segments::synthesize_text_sentences(
        "Hello. World! Again.",
        SAMPLE_RATE,
        silence,
        |sentence: &str, _short: bool| {
            let mut r = fake_result(sentence, index);
            if index == 1 {
                r.leading_silence_seconds = lead;
            }
            index += 1;
            Ok(r)
        },
    )
    .unwrap();
    assert_eq!(joined.units.len(), 3);
    let timing = piper_plus::voice::sentences_timing(&joined, &config)
        .unwrap()
        .expect("durations give timing");

    let frame_ms = 256.0 / f64::from(SAMPLE_RATE) * 1000.0;
    let gap = silence_samples(silence, SAMPLE_RATE);
    let mut want = Vec::new();
    let mut emitted = 0usize;
    for (i, unit) in joined.units.iter().enumerate() {
        assert_eq!(unit.offset_samples, emitted, "unit {i} offset");
        let mut offset_ms = emitted as f64 / f64::from(SAMPLE_RATE) * 1000.0;
        if i == 1 {
            offset_ms += lead * 1000.0;
        }
        // durations [2, 3, 1, 4] over [BOS, a, b, EOS]: a = frames 2..5,
        // b = frames 5..6.
        want.push((
            "a".to_string(),
            offset_ms + 2.0 * frame_ms,
            offset_ms + 5.0 * frame_ms,
        ));
        want.push((
            "b".to_string(),
            offset_ms + 5.0 * frame_ms,
            offset_ms + 6.0 * frame_ms,
        ));
        emitted += unit.audio_samples + gap;
    }
    assert_eq!(emitted, joined.result.audio.len());
    assert_eq!(timing.phonemes.len(), want.len());
    for (got, (phoneme, start, end)) in timing.phonemes.iter().zip(&want) {
        assert_eq!(&got.phoneme, phoneme);
        assert!((got.start_ms - start).abs() < 1e-9, "{got:?} want {start}");
        assert!((got.end_ms - end).abs() < 1e-9, "{got:?} want {end}");
    }
    let total = joined.result.audio.len() as f64 / f64::from(SAMPLE_RATE) * 1000.0;
    assert!((timing.total_duration_ms - total).abs() < 1e-9);
    assert_eq!(timing.sample_rate, SAMPLE_RATE);
}

#[test]
fn timing_is_none_without_durations() {
    let config: piper_plus::VoiceConfig =
        serde_json::from_str(r#"{"phoneme_id_map": {"a": [10]}}"#).unwrap();
    let joined = piper_plus::segments::synthesize_text_sentences(
        "Hello. World!",
        SAMPLE_RATE,
        0.2,
        |sentence: &str, _short: bool| {
            let mut r = fake_result(sentence, 0);
            r.durations = None;
            Ok(r)
        },
    )
    .unwrap();
    assert!(
        piper_plus::voice::sentences_timing(&joined, &config)
            .unwrap()
            .is_none()
    );
}

/// `docs/spec/phoneme-timing-contract.toml` `[calculation.post_trim_offset]`
/// (Issue #1447): one inference's timing points into the audio the caller
/// receives, after the post-trim. Every case of
/// `tests/fixtures/phoneme_timing/post_trim_offset_cases.json` goes through
/// the production steps with a fake model output: Strategy A padding
/// (`pad_short_phonemes`), the post-inference step of `OnnxEngine::synthesize`
/// (`engine::finish_inference`: int16 conversion and post-trim), Strategy C
/// (`voice::apply_short_text_silence`), the sentence loop
/// (`segments::synthesize_text_sentences`) and the timing of
/// `PiperVoice::synthesize_with_timing` (`voice::sentences_timing`). The
/// expected entries come from the fixture, computed from the formula by
/// `scripts/regenerate_post_trim_timing_fixture.py`.
#[test]
fn post_trim_offset_cases_match_the_fixture() {
    let path = repo_root().join("tests/fixtures/phoneme_timing/post_trim_offset_cases.json");
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read fixture {}: {}", path.display(), e));
    let fixture: Value = serde_json::from_str(&text).expect("fixture is valid JSON");
    let tolerance = fixture["tolerance_ms"].as_f64().expect("tolerance_ms");
    let cases = fixture["cases"].as_array().expect("cases is an array");
    assert!(!cases.is_empty(), "cases must not be empty");

    let ids_of = |v: &Value| -> Vec<i64> {
        v.as_array()
            .expect("an id array")
            .iter()
            .map(|id| id.as_i64().expect("an id"))
            .collect()
    };
    let samples_of = |v: &Value| -> usize { v.as_u64().expect("a sample count") as usize };
    let mut failures = Vec::new();

    for case in cases {
        let name = case["name"].as_str().expect("name");
        let inputs = &case["inputs"];
        let expected = &case["expected"];
        let ids = ids_of(&inputs["phoneme_ids"]);
        let durations: Vec<f32> = inputs["durations"]
            .as_array()
            .expect("durations")
            .iter()
            .map(|d| d.as_f64().expect("a duration") as f32)
            .collect();
        let sample_rate = inputs["sample_rate"].as_u64().expect("sample_rate") as u32;
        let hop = inputs["hop_length"].as_u64().expect("hop_length") as u32;
        let unit_offset = samples_of(&inputs["unit_offset_samples"]);
        let model_samples = samples_of(&expected["model_audio_samples"]);

        // One name per id ("p<id>"); PAD / BOS / EOS keep their symbols.
        let mut map = serde_json::Map::new();
        map.insert("_".into(), serde_json::json!([0]));
        map.insert("^".into(), serde_json::json!([1]));
        map.insert("$".into(), serde_json::json!([2]));
        for id in ids.iter().filter(|id| **id > 2) {
            map.insert(format!("p{id}"), serde_json::json!([id]));
        }
        let config: piper_plus::VoiceConfig = serde_json::from_value(serde_json::json!({
            "phoneme_id_map": map,
            "audio": {"sample_rate": sample_rate, "hop_size": hop},
        }))
        .unwrap();

        // Strategy A as the engine applies it.
        let (fed, _, was_padded, front_pad, back_pad) = piper_plus::pad_short_phonemes(&ids, None);
        assert_eq!(fed, ids_of(&expected["phoneme_ids_fed"]), "{name}: fed ids");
        assert_eq!(
            was_padded,
            expected["was_padded"].as_bool().unwrap(),
            "{name}"
        );
        assert_eq!(front_pad, samples_of(&expected["front_pad"]), "{name}");
        assert_eq!(back_pad, samples_of(&expected["back_pad"]), "{name}");
        assert_eq!(
            durations.len(),
            fed.len(),
            "{name}: one duration per fed id"
        );

        // The fake model's audio: never silent, alternating sign.
        let model_audio: Vec<f32> = (0..model_samples)
            .map(|i| if i % 2 == 0 { 0.25 } else { -0.25 })
            .collect();
        let unit = |input_is_short: bool| {
            let mut r = piper_plus::engine::finish_inference(
                &model_audio,
                Some(durations.clone()),
                fed.clone(),
                was_padded,
                front_pad,
                back_pad,
                hop,
                sample_rate,
                0.0,
            );
            if input_is_short {
                piper_plus::voice::apply_short_text_silence(&mut r);
            }
            r
        };

        // Where the unit starts in the delivered stream: Strategy C's front
        // pad of a short input, or earlier audio and its sentence silence.
        let lead = (u64::from(sample_rate) * 300 / 1000) as usize;
        let silence = 0.2;
        let gap = silence_samples(silence, sample_rate);
        let (text, earlier) = if unit_offset == 0 {
            ("This sentence is long enough not to be short.", None)
        } else if unit_offset == lead {
            ("はい。", None)
        } else {
            assert!(unit_offset > gap, "{name}: unsupported offset");
            (
                "This is the earlier sentence. This is the later one.",
                Some(unit_offset - gap),
            )
        };
        let mut index = 0;
        let joined = piper_plus::segments::synthesize_text_sentences(
            text,
            sample_rate,
            silence,
            |_sentence: &str, input_is_short: bool| {
                index += 1;
                match earlier {
                    Some(n) if index == 1 => Ok(SynthesisResult {
                        audio: vec![7; n],
                        sample_rate,
                        infer_seconds: 0.0,
                        audio_seconds: n as f64 / f64::from(sample_rate),
                        durations: None,
                        phoneme_ids: None,
                        leading_silence_seconds: 0.0,
                        front_trim_samples: 0,
                    }),
                    _ => Ok(unit(input_is_short)),
                }
            },
        )
        .unwrap();
        let last = joined.units.last().expect("a unit");
        assert_eq!(
            joined.units.len(),
            if earlier.is_some() { 2 } else { 1 },
            "{name}"
        );
        let lead_samples =
            (last.result.leading_silence_seconds * f64::from(sample_rate)).round() as usize;
        assert_eq!(
            last.offset_samples + lead_samples,
            unit_offset,
            "{name}: unit offset"
        );
        // The delivered unit audio (Strategy C pads aside) is the trimmed audio.
        assert_eq!(
            last.audio_samples - 2 * lead_samples,
            samples_of(&expected["unit_audio_samples"]),
            "{name}: delivered unit length"
        );

        let timing = piper_plus::voice::sentences_timing(&joined, &config)
            .unwrap()
            .expect("durations give timing");
        let want = expected["entries"].as_array().expect("entries");
        let mut check = |label: &str, got: &[piper_plus::timing::PhonemeTimingInfo]| {
            assert_eq!(got.len(), want.len(), "{name} ({label}): entry count");
            for (g, w) in got.iter().zip(want) {
                let id = w["phoneme_id"].as_i64().unwrap();
                assert_eq!(g.phoneme, format!("p{id}"), "{name} ({label})");
                for (field, value) in [
                    ("start_ms", g.start_ms),
                    ("end_ms", g.end_ms),
                    ("duration_ms", g.duration_ms),
                ] {
                    let w = w[field].as_f64().unwrap();
                    if (value - w).abs() > tolerance {
                        failures.push(format!("{name} ({label}): p{id} {field} {value}, want {w}"));
                    }
                }
            }
        };
        check("sentences_timing", &timing.phonemes);
        // One sentence: the joined result carries the sentence's durations,
        // so the per-inference timing of the returned result agrees.
        if earlier.is_none() {
            let single = piper_plus::voice::synthesis_timing(&joined.result, &config)
                .unwrap()
                .expect("durations give timing");
            check("synthesis_timing", &single.phonemes);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

mod with_model {
    use super::{repo_root, silence_samples, split_cases};
    use piper_plus::{PiperVoice, SynthesisParams};
    use std::sync::atomic::Ordering;

    fn load_test_voice() -> Option<PiperVoice> {
        let model = repo_root().join("test/models/multilingual-test-medium.onnx");
        if !model.exists() {
            eprintln!("skip: {} not found", model.display());
            return None;
        }
        match PiperVoice::load(&model, None, "cpu") {
            Ok(v) => Some(v),
            Err(e) => {
                eprintln!("skip: failed to load test model: {e}");
                None
            }
        }
    }

    fn ja_params(sentence_silence: f64) -> SynthesisParams {
        SynthesisParams {
            language_override: Some("ja".to_string()),
            noise_scale: 0.0,
            noise_w: 0.0,
            sentence_silence,
            ..Default::default()
        }
    }

    /// Through `PiperVoice::synthesize_with_params`, every `split_cases`
    /// input runs the ONNX session `len(expected)` times.
    #[test]
    fn synthesize_with_params_runs_one_inference_per_split_case_sentence() {
        let Some(mut voice) = load_test_voice() else {
            return;
        };
        let runs = voice.engine().session_run_counter();
        let params = SynthesisParams {
            noise_scale: 0.0,
            noise_w: 0.0,
            ..Default::default()
        };
        let cases = split_cases();
        let total = cases.len();
        let mut failed = Vec::new();
        for (input, expected) in cases {
            let before = runs.load(Ordering::Relaxed);
            match voice.synthesize_with_params(&input, &params) {
                Ok(result) => {
                    assert_eq!(
                        runs.load(Ordering::Relaxed) - before,
                        expected.len() as u64,
                        "session runs for {input:?}"
                    );
                    if expected.is_empty() {
                        assert!(result.audio.is_empty(), "no sentence, no audio: {input:?}");
                    }
                }
                Err(e) => {
                    // The test model cannot voice every fixture sentence (G2P
                    // gaps unrelated to splitting); it still must not run more
                    // inferences than sentences.
                    assert!(
                        runs.load(Ordering::Relaxed) - before <= expected.len() as u64,
                        "session runs for failing {input:?}"
                    );
                    eprintln!("note: {input:?}: {e}");
                    failed.push(input);
                }
            }
        }
        assert!(
            failed.len() * 4 <= total,
            "too many split_cases fail to synthesize with the test model: {failed:?}"
        );
    }

    /// The returned samples are, for every sentence, the sentence's chunk
    /// (what `synthesize_stream` yields for it: its own Strategy A / B and
    /// trim, the input's Strategy C) followed by trunc(silence * sr) zeros,
    /// the last sentence included; 0 s adds nothing and nothing is
    /// crossfaded. `text_to_wav_file` writes the same samples.
    #[test]
    fn synthesize_with_params_joins_sentence_audio_and_silence() {
        let Some(mut voice) = load_test_voice() else {
            return;
        };
        let runs = voice.engine().session_run_counter();
        // Long input (no Strategy C) and short input (Strategy C on every
        // sentence, decided once for the whole input).
        for text in [
            "今日は良い天気ですね。明日は雨が降るでしょう！",
            "はい。いいえ。",
        ] {
            for silence in [0.2, 0.0, 0.123] {
                let params = ja_params(silence);
                let chunks: Vec<_> = voice
                    .synthesize_stream(text, &params)
                    .collect::<Result<Vec<_>, _>>()
                    .expect("streaming synthesis succeeds");
                assert_eq!(chunks.len(), 2, "{text:?}");
                let sr = chunks[0].result.sample_rate;
                let gap = silence_samples(silence, sr);
                let mut want = Vec::new();
                for chunk in &chunks {
                    want.extend_from_slice(&chunk.result.audio);
                    want.extend(std::iter::repeat_n(0i16, gap));
                }

                let before = runs.load(Ordering::Relaxed);
                let joined = voice
                    .synthesize_with_params(text, &params)
                    .expect("synthesis succeeds");
                assert_eq!(runs.load(Ordering::Relaxed) - before, 2, "{text:?}");
                assert_eq!(joined.audio, want, "{text:?} at {silence}");
                assert_eq!(joined.sample_rate, sr);
            }
        }

        // text_to_wav_file: the default 0.2 s, the config's scales.
        let text = "今日は良い天気ですね。明日は雨が降るでしょう！";
        let dir = tempfile::tempdir().unwrap();
        let wav = dir.path().join("out.wav");
        let before = runs.load(Ordering::Relaxed);
        let written = voice.text_to_wav_file(text, &wav, None, None).unwrap();
        assert_eq!(runs.load(Ordering::Relaxed) - before, 2);
        let tail = silence_samples(0.2, written.sample_rate);
        assert!(written.audio.len() > tail);
        assert!(
            written.audio[written.audio.len() - tail..]
                .iter()
                .all(|&s| s == 0)
        );
    }

    /// `PiperVoice::synthesize_with_timing`: the same samples as
    /// `synthesize_with_params`; the second sentence's entries are its own
    /// entries shifted by the first sentence's audio plus the silence; the
    /// total is the returned length.
    #[test]
    fn synthesize_with_timing_offsets_follow_the_emitted_samples() {
        let Some(mut voice) = load_test_voice() else {
            return;
        };
        let first = "今日は良い天気ですね。";
        let second = "明日は雨が降るでしょう！";
        let text = format!("{first}{second}");
        let silence = 0.2;
        let params = ja_params(silence);

        let runs = voice.engine().session_run_counter();
        let before = runs.load(Ordering::Relaxed);
        let (result, timing) = voice
            .synthesize_with_timing(&text, &params)
            .expect("synthesis succeeds");
        assert_eq!(runs.load(Ordering::Relaxed) - before, 2);
        let Some(timing) = timing else {
            eprintln!("skip: the test model has no durations output");
            return;
        };
        let plain = voice.synthesize_with_params(&text, &params).unwrap();
        assert_eq!(result.audio, plain.audio);

        let alone = |voice: &mut PiperVoice, s: &str| {
            voice
                .synthesize_with_timing(s, &ja_params(0.0))
                .expect("sentence alone")
        };
        let (a_audio, a_timing) = alone(&mut voice, first);
        let (_, b_timing) = alone(&mut voice, second);
        let (a_timing, b_timing) = (a_timing.unwrap(), b_timing.unwrap());
        let sr = f64::from(result.sample_rate);
        let offset_ms = (a_audio.audio.len() + silence_samples(silence, result.sample_rate)) as f64
            / sr
            * 1000.0;

        assert_eq!(
            timing.phonemes.len(),
            a_timing.phonemes.len() + b_timing.phonemes.len()
        );
        let shifted = a_timing
            .phonemes
            .iter()
            .map(|p| (p, 0.0))
            .chain(b_timing.phonemes.iter().map(|p| (p, offset_ms)));
        for (got, (want, shift)) in timing.phonemes.iter().zip(shifted) {
            assert_eq!(got.phoneme, want.phoneme);
            assert!((got.start_ms - (want.start_ms + shift)).abs() < 1e-6);
            assert!((got.end_ms - (want.end_ms + shift)).abs() < 1e-6);
        }
        let total = result.audio.len() as f64 / sr * 1000.0;
        assert!((timing.total_duration_ms - total).abs() < 1e-9);
    }

    /// Unchanged: an SSML document is one unit (one segment, one inference;
    /// the sentence silence once at the end).
    #[test]
    fn ssml_stays_one_unit() {
        let Some(mut voice) = load_test_voice() else {
            return;
        };
        let runs = voice.engine().session_run_counter();
        let before = runs.load(Ordering::Relaxed);
        voice
            .synthesize_with_params(
                "<speak>今日は良い天気ですね。明日は雨が降るでしょう！</speak>",
                &ja_params(0.2),
            )
            .expect("SSML synthesis succeeds");
        assert_eq!(runs.load(Ordering::Relaxed) - before, 1);
    }

    /// `[calculation.post_trim_offset]` (#1447) on the real model: 「はい。」
    /// is padded (Strategy A) and short (Strategy C). Each entry of
    /// `synthesize_with_timing` is the cursor walk over the fed ids and the
    /// model's durations, moved by the Strategy C lead and back by the
    /// samples the durations-based trim cut from the head
    /// (int(sum(d[0..1 + front_pad]) * hop)), and lies inside the delivered
    /// speech.
    #[test]
    fn padded_short_text_timing_points_into_the_trimmed_audio() {
        let Some(mut voice) = load_test_voice() else {
            return;
        };
        let text = "はい。";
        let params = ja_params(0.0);
        let (result, timing) = voice
            .synthesize_with_timing(text, &params)
            .expect("synthesis succeeds");
        let Some(timing) = timing else {
            eprintln!("skip: the test model has no durations output");
            return;
        };
        let ids = voice
            .phonemize_to_ids_with_language(text, Some("ja"))
            .expect("phonemize");
        let (fed, _, was_padded, front_pad, _) = piper_plus::pad_short_phonemes(&ids, None);
        assert!(was_padded, "「はい。」 is padded");
        assert_eq!(result.phoneme_ids.as_deref(), Some(fed.as_slice()));
        let durations = result.durations.as_deref().expect("durations");
        assert_eq!(durations.len(), fed.len());

        let sr = f64::from(result.sample_rate);
        let hop = f64::from(voice.config().audio.resolved_hop_size());
        let frame_ms = hop / sr * 1000.0;
        let front_sum: f32 = durations[..=front_pad].iter().sum();
        let front_trim = (front_sum * hop as f32) as usize;
        assert!(front_trim > 0, "the head is cut");
        let lead = (u64::from(result.sample_rate) * 300 / 1000) as usize;
        let shift_ms = (lead as f64 - front_trim as f64) / sr * 1000.0;

        let mut want = Vec::new();
        let mut cursor = 0.0;
        for (id, d) in fed.iter().zip(durations) {
            let len = f64::from(d.max(0.0)).ceil() * frame_ms;
            if *id > 2 {
                want.push((cursor + shift_ms, cursor + len + shift_ms));
            }
            cursor += len;
        }
        assert_eq!(timing.phonemes.len(), want.len());
        for (got, (start, end)) in timing.phonemes.iter().zip(&want) {
            assert!((got.start_ms - start).abs() < 1e-6, "{got:?} want {start}");
            assert!((got.end_ms - end).abs() < 1e-6, "{got:?} want {end}");
        }
        let lead_ms = lead as f64 / sr * 1000.0;
        let speech_end_ms = (result.audio.len() - lead) as f64 / sr * 1000.0;
        let first = timing.phonemes.first().expect("an entry");
        let last = timing.phonemes.last().expect("an entry");
        assert!(first.start_ms >= lead_ms, "{first:?} before the speech");
        assert!(last.end_ms <= speech_end_ms, "{last:?} after the speech");
    }
}
