//! Library streaming synthesis API (Issue #1126).
//!
//! `streaming::SentenceStream` is the sentence-by-sentence loop that
//! `PiperVoice::synthesize_stream` and `piper-cli --streaming` run. These tests
//! hand it a counting closure in place of the ONNX session, so they can check
//! how many times inference runs and when:
//!
//! - N sentences (as `split_sentences` yields them for the
//!   `tests/fixtures/text_splitter/contract.json` `split_cases`) run inference
//!   N times and yield N chunks, one per sentence, in order.
//! - Inference is lazy: the first chunk is out after one inference call, not
//!   after the whole input has been synthesized.
//!
//! The `onnx`-gated tests at the bottom run `PiperVoice::synthesize_stream`
//! against the small multilingual test model when it is present, and count
//! the ONNX session runs with `OnnxEngine::session_run_counter` (Issue #1089):
//! one run per `split_cases` sentence, and one run when the first chunk is out.

use std::cell::RefCell;
use std::fs;
use std::path::PathBuf;
use std::rc::Rc;

use piper_plus::error::PiperError;
use piper_plus::streaming::{SentenceStream, split_sentences};
use serde_json::Value;

fn repo_root() -> PathBuf {
    // tests live at src/rust/piper-core/tests/, repo root is 3 parents up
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
            let input = case["input"]
                .as_str()
                .expect("input is a string")
                .to_string();
            let expected = case["expected"]
                .as_array()
                .expect("expected is an array")
                .iter()
                .map(|s| s.as_str().expect("expected entry is a string").to_string())
                .collect();
            (input, expected)
        })
        .collect()
}

/// A stand-in for the ONNX session: records every text it is asked to
/// synthesize and returns that text's length as the "audio".
fn counting_synth(
    calls: Rc<RefCell<Vec<String>>>,
) -> impl FnMut(&str) -> Result<usize, PiperError> {
    move |sentence: &str| {
        calls.borrow_mut().push(sentence.to_string());
        Ok(sentence.chars().count())
    }
}

#[test]
fn split_cases_run_inference_once_per_sentence() {
    for (input, expected) in split_cases() {
        let calls = Rc::new(RefCell::new(Vec::new()));
        let stream = SentenceStream::from_text(&input, counting_synth(Rc::clone(&calls)));
        assert_eq!(stream.sentence_count(), expected.len(), "input {input:?}");

        let chunks: Vec<_> = stream
            .collect::<Result<Vec<_>, _>>()
            .unwrap_or_else(|e| panic!("input {input:?}: {e}"));

        assert_eq!(
            chunks.len(),
            expected.len(),
            "one chunk per sentence for {input:?}"
        );
        assert_eq!(*calls.borrow(), expected, "inference input for {input:?}");
        for (i, chunk) in chunks.iter().enumerate() {
            assert_eq!(chunk.index, i, "input {input:?}");
            assert_eq!(chunk.sentence, expected[i], "input {input:?}");
            assert_eq!(chunk.result, expected[i].chars().count(), "input {input:?}");
        }
    }
}

/// Issue #1089: for every `split_cases` input, the first chunk is out after
/// exactly one inference call, and each later chunk adds exactly one.
#[test]
fn split_cases_first_chunk_after_one_inference() {
    for (input, expected) in split_cases() {
        let calls = Rc::new(RefCell::new(Vec::new()));
        let mut stream = SentenceStream::from_text(&input, counting_synth(Rc::clone(&calls)));
        assert!(
            calls.borrow().is_empty(),
            "no inference before next(): {input:?}"
        );

        for (i, sentence) in expected.iter().enumerate() {
            let chunk = stream
                .next()
                .unwrap_or_else(|| panic!("input {input:?}: chunk {i} missing"))
                .unwrap_or_else(|e| panic!("input {input:?}: {e}"));
            assert_eq!(
                calls.borrow().len(),
                i + 1,
                "inference calls when chunk {i} is out for {input:?}"
            );
            assert_eq!(&chunk.sentence, sentence, "input {input:?}");
        }
        assert!(stream.next().is_none(), "no extra chunk for {input:?}");
        assert_eq!(calls.borrow().len(), expected.len(), "input {input:?}");
    }
}

#[test]
fn from_text_splits_like_split_sentences() {
    let text = "今日は晴れです。明日は雨でしょう！Hello. World?";
    let calls = Rc::new(RefCell::new(Vec::new()));
    let sentences: Vec<String> = SentenceStream::from_text(text, counting_synth(Rc::clone(&calls)))
        .map(|chunk| chunk.unwrap().sentence)
        .collect();
    assert_eq!(sentences, split_sentences(text));
}

#[test]
fn first_chunk_does_not_wait_for_the_whole_input() {
    let text = "One. Two. Three. Four.";
    let calls = Rc::new(RefCell::new(Vec::new()));
    let mut stream = SentenceStream::from_text(text, counting_synth(Rc::clone(&calls)));

    // Building the stream runs no inference.
    assert!(calls.borrow().is_empty());

    let first = stream.next().expect("a first chunk").expect("no error");
    assert_eq!(first.index, 0);
    assert_eq!(first.sentence, "One.");
    assert_eq!(*calls.borrow(), vec!["One.".to_string()]);

    let second = stream.next().expect("a second chunk").expect("no error");
    assert_eq!(second.sentence, "Two.");
    assert_eq!(calls.borrow().len(), 2);

    // The whole input is never handed to inference.
    let rest: Vec<_> = stream.collect::<Result<Vec<_>, _>>().unwrap();
    assert_eq!(rest.len(), 2);
    assert!(!calls.borrow().iter().any(|c| c == text));
    assert_eq!(calls.borrow().len(), 4);
}

#[test]
fn empty_input_runs_no_inference() {
    for text in ["", "   ", "\n\t"] {
        let calls = Rc::new(RefCell::new(Vec::new()));
        let mut stream = SentenceStream::from_text(text, counting_synth(Rc::clone(&calls)));
        assert_eq!(stream.sentence_count(), 0);
        assert!(stream.next().is_none());
        assert!(calls.borrow().is_empty());
    }
}

#[test]
fn new_streams_caller_supplied_sentences() {
    let sentences = vec!["a".to_string(), "bb".to_string(), "ccc".to_string()];
    let calls = Rc::new(RefCell::new(Vec::new()));
    let stream = SentenceStream::new(sentences.clone(), counting_synth(Rc::clone(&calls)));
    assert_eq!(stream.size_hint(), (1, Some(3)));
    let lengths: Vec<usize> = stream.map(|c| c.unwrap().result).collect();
    assert_eq!(lengths, vec![1, 2, 3]);
    assert_eq!(*calls.borrow(), sentences);
}

#[test]
fn an_error_ends_the_stream_at_the_failing_sentence() {
    let calls = Rc::new(RefCell::new(Vec::new()));
    let recorder = Rc::clone(&calls);
    let mut stream = SentenceStream::from_text("Ok one. Bad two. Never three.", move |s: &str| {
        recorder.borrow_mut().push(s.to_string());
        if s.starts_with("Bad") {
            Err(PiperError::Inference("boom".to_string()))
        } else {
            Ok(())
        }
    });

    assert!(stream.next().unwrap().is_ok());
    let err = stream.next().unwrap().expect_err("second sentence fails");
    assert!(matches!(err, PiperError::Inference(ref m) if m == "boom"));
    // The stream is fused after the error: no further inference.
    assert!(stream.next().is_none());
    assert!(stream.next().is_none());
    assert_eq!(calls.borrow().len(), 2);
}

/// Issue #1416: dropping the stream after the first chunk synthesizes none of
/// the remaining sentences, either while the stream lives or when it is
/// dropped. The closure counts the calls, so this needs no model.
#[test]
fn dropping_the_stream_synthesizes_no_remaining_sentence() {
    let calls = Rc::new(RefCell::new(Vec::new()));
    let mut stream =
        SentenceStream::from_text("One. Two. Three.", counting_synth(Rc::clone(&calls)));
    assert!(calls.borrow().is_empty(), "no inference before next()");

    let first = stream.next().expect("a first chunk").expect("no error");
    assert_eq!(first.sentence, "One.");
    assert_eq!(*calls.borrow(), vec!["One.".to_string()]);
    assert_eq!(stream.sentence_count(), 2, "two sentences still pending");

    drop(stream);
    assert_eq!(
        *calls.borrow(),
        vec!["One.".to_string()],
        "dropping the stream synthesizes no remaining sentence"
    );
}

/// Issue #1416: `take(1)` stops the stream after one chunk; the other
/// sentences are never synthesized.
#[test]
fn take_one_synthesizes_only_the_first_sentence() {
    let calls = Rc::new(RefCell::new(Vec::new()));
    let chunks: Vec<_> =
        SentenceStream::from_text("One. Two. Three.", counting_synth(Rc::clone(&calls)))
            .take(1)
            .collect::<Result<Vec<_>, _>>()
            .expect("no error");
    assert_eq!(chunks.len(), 1);
    assert_eq!(*calls.borrow(), vec!["One.".to_string()]);
}

#[cfg(feature = "onnx")]
mod with_model {
    use super::{repo_root, split_cases};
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

    /// Issue #1089: through the public entry `PiperVoice::synthesize_stream`,
    /// every `split_cases` input runs the ONNX session `len(expected)` times
    /// and yields `len(expected)` chunks, and the first chunk is out after one
    /// session run (the whole input is not synthesized first).
    #[test]
    fn synthesize_stream_runs_one_inference_per_split_case_sentence() {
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
        let mut skipped = Vec::new();
        for (input, expected) in cases {
            let before = runs.load(Ordering::Relaxed);
            let mut stream = voice.synthesize_stream(&input, &params);
            assert_eq!(
                runs.load(Ordering::Relaxed) - before,
                0,
                "building the stream runs no inference: {input:?}"
            );

            let mut chunks = 0;
            let mut failed = None;
            for chunk in stream.by_ref() {
                let chunk = match chunk {
                    Ok(chunk) => chunk,
                    Err(e) => {
                        failed = Some(e);
                        break;
                    }
                };
                chunks += 1;
                assert_eq!(
                    runs.load(Ordering::Relaxed) - before,
                    chunks as u64,
                    "session runs when chunk {} is out for {input:?}",
                    chunk.index
                );
                assert_eq!(chunk.sentence, expected[chunk.index], "input {input:?}");
                assert!(!chunk.result.audio.is_empty(), "input {input:?}");
            }
            if let Some(e) = failed {
                // The test model cannot voice every fixture sentence (G2P
                // gaps unrelated to streaming). The stream still must have run
                // one inference per chunk it yielded, and end at the error.
                assert!(stream.next().is_none(), "stream ends after an error");
                assert!(
                    runs.load(Ordering::Relaxed) - before <= chunks as u64 + 1,
                    "no inference past the failing sentence for {input:?}"
                );
                eprintln!("note: {input:?} stopped at sentence {chunks}: {e}");
                skipped.push(input);
                continue;
            }
            assert_eq!(chunks, expected.len(), "chunks for {input:?}");
            assert_eq!(
                runs.load(Ordering::Relaxed) - before,
                expected.len() as u64,
                "session runs for {input:?}"
            );
        }
        eprintln!(
            "{} of {total} split_cases ran end to end; stopped early: {skipped:?}",
            total - skipped.len()
        );
        assert!(
            skipped.len() * 4 <= total,
            "too many split_cases fail to synthesize with the test model: {skipped:?}"
        );
    }

    /// Issue #1416: through `PiperVoice::synthesize_stream`, dropping the
    /// stream after the first chunk runs the ONNX session no more: one run
    /// after `next()`, still one after `drop(stream)`. `take(1)` stops the
    /// same way.
    #[test]
    fn dropping_the_stream_runs_no_more_inference() {
        let Some(mut voice) = load_test_voice() else {
            return;
        };
        let runs = voice.engine().session_run_counter();
        let params = SynthesisParams {
            language_override: Some("ja".to_string()),
            noise_scale: 0.0,
            noise_w: 0.0,
            ..Default::default()
        };
        let text = "今日は良い天気ですね。明日は雨が降るでしょう！週末は晴れます。";

        let before = runs.load(Ordering::Relaxed);
        let mut stream = voice.synthesize_stream(text, &params);
        assert_eq!(stream.sentence_count(), 3, "three sentences");
        assert_eq!(
            runs.load(Ordering::Relaxed) - before,
            0,
            "building the stream runs no inference"
        );

        let first = stream
            .next()
            .expect("a first chunk")
            .expect("first sentence synthesizes");
        assert_eq!(first.index, 0);
        assert!(!first.result.audio.is_empty());
        assert_eq!(
            runs.load(Ordering::Relaxed) - before,
            1,
            "one session run when the first chunk is out"
        );

        drop(stream);
        assert_eq!(
            runs.load(Ordering::Relaxed) - before,
            1,
            "dropping the stream runs no more inference"
        );

        // take(1): the same, through the iterator adapter.
        let before = runs.load(Ordering::Relaxed);
        let chunks: Vec<_> = voice
            .synthesize_stream(text, &params)
            .take(1)
            .collect::<Result<Vec<_>, _>>()
            .expect("first sentence synthesizes");
        assert_eq!(chunks.len(), 1);
        assert_eq!(
            runs.load(Ordering::Relaxed) - before,
            1,
            "take(1) runs the session once"
        );
    }

    /// Each streamed chunk is exactly what synthesizing its sentence alone
    /// produces (noise off so ORT output is deterministic). Both sentences
    /// are long, so Strategy C (decided per input, #1421) is off either way.
    #[test]
    fn synthesize_stream_matches_per_sentence_synthesis() {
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
        // sentence_silence 0: the non-streaming synthesis of one sentence
        // ends with the sentence silence (#1503); a stream chunk has none.
        let params = SynthesisParams {
            language_override: Some("ja".to_string()),
            noise_scale: 0.0,
            noise_w: 0.0,
            sentence_silence: 0.0,
            ..Default::default()
        };
        let text = "今日は良い天気ですね。明日は雨が降るでしょう！";

        let chunks: Vec<_> = voice
            .synthesize_stream(text, &params)
            .collect::<Result<Vec<_>, _>>()
            .expect("streaming synthesis succeeds");
        assert_eq!(chunks.len(), 2);

        for (i, chunk) in chunks.iter().enumerate() {
            assert_eq!(chunk.index, i);
            let alone = voice
                .synthesize_with_params(&chunk.sentence, &params)
                .expect("per-sentence synthesis succeeds");
            assert!(!chunk.result.audio.is_empty());
            assert_eq!(chunk.result.audio, alone.audio, "sentence {i}");
            assert_eq!(chunk.result.sample_rate, alone.sample_rate);
        }
    }

    /// One `tests/fixtures/short_text/contract.json` `stream_cases` entry.
    struct StreamCase {
        name: String,
        text: String,
        sentences: Vec<String>,
        sentence_is_short: Vec<bool>,
        strategy_c: bool,
    }

    fn short_text_stream_cases() -> (u32, Vec<StreamCase>) {
        let path = repo_root().join("tests/fixtures/short_text/contract.json");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read fixture {}: {}", path.display(), e));
        let fixture: serde_json::Value = serde_json::from_str(&text).expect("valid JSON");
        let pad_ms = fixture["ssml_injection"]["silence_pad_ms"]
            .as_u64()
            .expect("silence_pad_ms") as u32;
        let strings = |v: &serde_json::Value| -> Vec<String> {
            v.as_array()
                .expect("array")
                .iter()
                .map(|s| s.as_str().expect("string").to_string())
                .collect()
        };
        let cases = fixture["stream_cases"]
            .as_array()
            .expect("stream_cases is an array")
            .iter()
            .map(|case| StreamCase {
                name: case["name"].as_str().expect("name").to_string(),
                text: case["text"].as_str().expect("text").to_string(),
                sentences: strings(&case["sentences"]),
                sentence_is_short: case["sentence_is_short"]
                    .as_array()
                    .expect("sentence_is_short")
                    .iter()
                    .map(|b| b.as_bool().expect("bool"))
                    .collect(),
                strategy_c: case["strategy_c"].as_bool().expect("strategy_c"),
            })
            .collect();
        (pad_ms, cases)
    }

    /// The speech of a chunk with the Strategy C silence taken off when it
    /// was added.
    fn speech(audio: &[i16], padded: bool, pad: usize) -> &[i16] {
        if padded {
            assert!(
                audio.len() > 2 * pad,
                "a padded chunk is longer than the pads"
            );
            assert!(
                audio[..pad].iter().all(|&s| s == 0),
                "leading pad is silence"
            );
            assert!(
                audio[audio.len() - pad..].iter().all(|&s| s == 0),
                "trailing pad is silence"
            );
            &audio[pad..audio.len() - pad]
        } else {
            audio
        }
    }

    /// Issue #1421: Strategy C (the 300 ms silence around short plain text)
    /// is decided once for the whole input and every chunk of that input
    /// gets the same decision, like the Python reference
    /// (`PiperVoice.synthesize_stream_raw` / `PiperPlus.synthesize_stream`).
    /// A short sentence inside a long input gets no silence, and where a
    /// sentence sits does not change its chunk (Strategy A / B stay per
    /// sentence). Checked through `synthesize_stream` (core split) and
    /// `synthesize_sentences` (caller split) for every `stream_cases` entry:
    /// chunk i minus the input's Strategy C pads is the speech of sentence i
    /// synthesized alone minus that sentence's own pads.
    #[test]
    fn strategy_c_is_decided_once_per_input_for_every_chunk() {
        let Some(mut voice) = load_test_voice() else {
            return;
        };
        let (pad_ms, cases) = short_text_stream_cases();
        assert!(!cases.is_empty(), "contract.json must carry stream_cases");
        let mut failures = Vec::new();
        for case in &cases {
            let language = if case.text.is_ascii() { "en" } else { "ja" };
            // sentence_silence 0: `alone` (non-streaming, one sentence) would
            // otherwise end with the sentence silence (#1503); chunks have none.
            let params = SynthesisParams {
                language_override: Some(language.to_string()),
                noise_scale: 0.0,
                noise_w: 0.0,
                sentence_silence: 0.0,
                ..Default::default()
            };
            let alone: Vec<_> = case
                .sentences
                .iter()
                .map(|s| {
                    voice
                        .synthesize_with_params(s, &params)
                        .unwrap_or_else(|e| panic!("{}: synthesize {s:?}: {e}", case.name))
                })
                .collect();

            let streamed: Vec<_> = voice
                .synthesize_stream(&case.text, &params)
                .collect::<Result<Vec<_>, _>>()
                .unwrap_or_else(|e| panic!("{}: synthesize_stream: {e}", case.name));
            let caller_split: Vec<_> = voice
                .synthesize_sentences(case.sentences.clone(), &params)
                .collect::<Result<Vec<_>, _>>()
                .unwrap_or_else(|e| panic!("{}: synthesize_sentences: {e}", case.name));

            for (entry, chunks) in [
                ("synthesize_stream", &streamed),
                ("synthesize_sentences", &caller_split),
            ] {
                let got: Vec<&str> = chunks.iter().map(|c| c.sentence.as_str()).collect();
                if got != case.sentences {
                    failures.push(format!(
                        "{} {entry}: sentences {got:?}, want {:?}",
                        case.name, case.sentences
                    ));
                    continue;
                }
                for (i, chunk) in chunks.iter().enumerate() {
                    let result = &chunk.result;
                    let pad = (result.sample_rate * pad_ms / 1000) as usize;
                    let want_len = alone[i].audio.len()
                        - 2 * pad * usize::from(case.sentence_is_short[i])
                        + 2 * pad * usize::from(case.strategy_c);
                    if result.audio.len() != want_len {
                        failures.push(format!(
                            "{} {entry}: chunk {i} {:?} has {} samples, want {want_len} \
                             (strategy_c {}, sentence alone short {})",
                            case.name,
                            chunk.sentence,
                            result.audio.len(),
                            case.strategy_c,
                            case.sentence_is_short[i]
                        ));
                        continue;
                    }
                    if speech(&result.audio, case.strategy_c, pad)
                        != speech(&alone[i].audio, case.sentence_is_short[i], pad)
                    {
                        failures.push(format!(
                            "{} {entry}: chunk {i} speech differs from the sentence alone",
                            case.name
                        ));
                    }
                    let want_lead = if case.strategy_c {
                        pad as f64 / f64::from(result.sample_rate)
                    } else {
                        0.0
                    };
                    if (result.leading_silence_seconds - want_lead).abs() > 1e-9 {
                        failures.push(format!(
                            "{} {entry}: chunk {i} leading_silence_seconds {}, want {want_lead}",
                            case.name, result.leading_silence_seconds
                        ));
                    }
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
