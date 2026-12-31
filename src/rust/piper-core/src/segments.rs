//! Orchestrate real synthesis calls for SSML and phoneme silence boundaries.
use crate::{PiperError, SynthesisRequest, SynthesisResult};
use std::collections::HashMap;

fn empty(sample_rate: u32) -> SynthesisResult {
    SynthesisResult {
        audio: Vec::new(),
        sample_rate,
        infer_seconds: 0.0,
        audio_seconds: 0.0,
        durations: None,
        phoneme_ids: None,
        leading_silence_seconds: 0.0,
        front_trim_samples: 0,
    }
}

fn append(out: &mut SynthesisResult, part: SynthesisResult, silence_seconds: f64) {
    let samples = (silence_seconds * f64::from(out.sample_rate)).round() as usize;
    append_samples(out, part, samples);
}

fn append_samples(out: &mut SynthesisResult, part: SynthesisResult, silence_samples: usize) {
    out.infer_seconds += part.infer_seconds;
    out.audio.extend(part.audio);
    out.audio.resize(out.audio.len() + silence_samples, 0);
    out.audio_seconds = out.audio.len() as f64 / f64::from(out.sample_rate);
}

/// Samples of an SSML `<break>`: round(sample_rate * ms / 1000) with
/// Python's round (half to even), as `_synthesize_ssml_segments` in the
/// Python runtime and `docs/spec/ssml-contract.toml` define it (#1080).
/// Going through seconds (`ms / 1000 * sample_rate`) would round 220.5 up.
fn break_samples(sample_rate: u32, break_ms: u32) -> usize {
    (f64::from(sample_rate) * f64::from(break_ms) / 1000.0).round_ties_even() as usize
}

/// Synthesize an SSML document segment by segment
/// (`docs/spec/ssml-contract.toml` `[synthesis]`, #1080). The canonical is the
/// Python runtime's `PiperVoice._synthesize_ssml_segments`:
///
/// - each segment's text (if any) goes to `synthesize(text, rate)`, which
///   must not add short-text padding (Strategy C) per segment;
/// - each `<break>` adds round_half_even(sample_rate * ms / 1000) zeros;
/// - when anything was output and `sentence_silence > 0`, the document ends
///   with round_half_even(sentence_silence * sample_rate) zeros, once.
///
/// An SSML input over `MAX_SSML_CODE_POINTS` code points is
/// `PiperError::InvalidArgument` (`SsmlParser::try_parse`).
///
/// Public only so that `tests/test_ssml_synthesis_contract.rs` can run it
/// with a fake model; use `PiperVoice::synthesize_with_params`.
#[doc(hidden)]
pub fn synthesize_ssml<F>(
    text: &str,
    sample_rate: u32,
    sentence_silence: f64,
    mut synthesize: F,
) -> Result<SynthesisResult, PiperError>
where
    F: FnMut(&str, f32) -> Result<SynthesisResult, PiperError>,
{
    // The synthesis entry point checks the size limit (#1080).
    let segments =
        crate::ssml::SsmlParser::try_parse(text).map_err(|e| PiperError::InvalidArgument {
            reason: e.to_string(),
        })?;
    let mut out = empty(sample_rate);
    let mut any_output = false;
    for segment in segments {
        let part = if segment.text.is_empty() {
            empty(sample_rate)
        } else {
            any_output = true;
            synthesize(&segment.text, segment.rate)?
        };
        any_output |= segment.break_ms > 0;
        append_samples(&mut out, part, break_samples(sample_rate, segment.break_ms));
    }
    if any_output && sentence_silence > 0.0 {
        let samples = (sentence_silence * f64::from(sample_rate)).round_ties_even() as usize;
        append_samples(&mut out, empty(sample_rate), samples);
    }
    Ok(out)
}

/// Samples of the silence after each sentence of plain text:
/// trunc(sentence_silence * sample_rate), as the Python runtime's
/// `synthesize_stream_raw` computes `int(sentence_silence * sample_rate)`
/// (`docs/spec/streaming-api-contract.toml` `[non_streaming]`,
/// `docs/spec/ssml-contract.toml` `[synthesis]` `plain_sentence_silence_samples`).
/// 0, a negative value or NaN gives 0.
pub fn plain_sentence_silence_samples(sample_rate: u32, sentence_silence: f64) -> usize {
    if sentence_silence > 0.0 {
        (sentence_silence * f64::from(sample_rate)) as usize
    } else {
        0
    }
}

/// One sentence of [`synthesize_text_sentences`].
#[doc(hidden)]
#[derive(Debug)]
pub struct SentenceUnit {
    /// The sentence as it was synthesized.
    pub sentence: String,
    /// Samples already in the joined audio when this sentence's audio starts
    /// (the earlier sentences' audio and silence).
    pub offset_samples: usize,
    /// Samples of this sentence's audio (its Strategy C pads included, the
    /// sentence silence after it not included).
    pub audio_samples: usize,
    /// The sentence's synthesis, its audio moved into the joined result
    /// (`audio` is empty here; `durations` / `phoneme_ids` /
    /// `leading_silence_seconds` / `front_trim_samples` are the sentence's own).
    pub result: SynthesisResult,
}

/// The joined audio of [`synthesize_text_sentences`] and its sentences.
#[doc(hidden)]
#[derive(Debug)]
pub struct JoinedSentences {
    /// Every sentence's audio, each followed by the sentence silence.
    pub result: SynthesisResult,
    /// The sentences in order, with where each one sits in `result.audio`.
    pub units: Vec<SentenceUnit>,
}

/// Synthesize plain text sentence by sentence and join the audio
/// (`docs/spec/streaming-api-contract.toml` `[non_streaming]`, Issue #1503).
/// The canonical is the Python runtime's `PiperVoice.synthesize`
/// (`synthesize_stream_raw` / `_stream_phonemes_to_audio`):
///
/// - `text` is split with [`crate::streaming::split_sentences`]; each sentence
///   goes to `synthesize(sentence, input_is_short)` once, in order, where
///   `input_is_short` is [`crate::short_text::is_short_text`] of the whole
///   `text` (Strategy C is decided once per input, #1421);
/// - after every sentence, the last included, come
///   [`plain_sentence_silence_samples`] zeros; 0 s adds nothing (no crossfade);
/// - no sentence (empty or whitespace-only text): no inference, empty audio.
///
/// `text` must already be stripped of control characters and must not be
/// SSML (the caller checks both, as `PiperVoice::synthesize_with_params` does).
/// The first error stops the loop; later sentences are not synthesized.
///
/// The joined result keeps `durations` / `phoneme_ids` / `front_trim_samples`
/// only when there is one sentence (the silence comes after them, so they still line up); with
/// more there is no single duration tensor and none is made up. Use
/// `PiperVoice::synthesize_with_timing` for the timing of the joined audio.
///
/// Public only so that `tests/test_nonstreaming_sentences.rs` can run it with
/// a fake model; use `PiperVoice::synthesize_with_params`.
#[doc(hidden)]
pub fn synthesize_text_sentences<F>(
    text: &str,
    sample_rate: u32,
    sentence_silence: f64,
    mut synthesize: F,
) -> Result<JoinedSentences, PiperError>
where
    F: FnMut(&str, bool) -> Result<SynthesisResult, PiperError>,
{
    let input_is_short = crate::short_text::is_short_text(text);
    let gap = plain_sentence_silence_samples(sample_rate, sentence_silence);
    let mut out = empty(sample_rate);
    let mut units = Vec::new();
    for sentence in crate::streaming::split_sentences(text) {
        let mut part = synthesize(&sentence, input_is_short)?;
        let audio = std::mem::take(&mut part.audio);
        let offset_samples = out.audio.len();
        let audio_samples = audio.len();
        let speech = SynthesisResult {
            audio,
            infer_seconds: part.infer_seconds,
            ..empty(sample_rate)
        };
        append_samples(&mut out, speech, gap);
        units.push(SentenceUnit {
            sentence,
            offset_samples,
            audio_samples,
            result: part,
        });
    }
    if let [only] = units.as_slice() {
        out.durations = only.result.durations.clone();
        out.phoneme_ids = only.result.phoneme_ids.clone();
        // The durations walk the model's audio; the post-trim cut this much
        // from its head (`[calculation.post_trim_offset]`, #1447).
        out.front_trim_samples = only.result.front_trim_samples;
    }
    // The silence at the head of the joined audio is the first sentence's
    // Strategy C lead.
    out.leading_silence_seconds = units
        .first()
        .map_or(0.0, |u| u.result.leading_silence_seconds);
    Ok(JoinedSentences { result: out, units })
}

/// Split original IDs (and aligned prosody) at requested boundaries, then
/// synthesize each phrase. This also works with models without durations.
/// Segmented audio has no single model duration tensor; do not fabricate one.
pub fn synthesize_phoneme_silence<F>(
    request: &SynthesisRequest,
    silence: &HashMap<String, f32>,
    id_map: &HashMap<String, Vec<i64>>,
    sample_rate: u32,
    mut synthesize: F,
) -> Result<SynthesisResult, PiperError>
where
    F: FnMut(&SynthesisRequest) -> Result<SynthesisResult, PiperError>,
{
    request.validate()?;
    if request
        .prosody_features
        .as_ref()
        .is_some_and(|p| p.len() != request.phoneme_ids.len())
    {
        return Err(PiperError::InvalidArgument {
            reason: "prosody length differs from phoneme IDs".into(),
        });
    }
    if silence.is_empty() {
        return synthesize(request);
    }
    let mut boundaries = Vec::new();
    for (token, seconds) in silence {
        if !seconds.is_finite() || *seconds < 0.0 {
            return Err(PiperError::InvalidArgument {
                reason: "phoneme silence must be finite and non-negative".into(),
            });
        }
        let ids = id_map
            .get(token)
            .filter(|ids| !ids.is_empty())
            .ok_or_else(|| PiperError::UnknownPhoneme {
                phoneme: token.clone(),
            })?;
        for end in ids.len()..=request.phoneme_ids.len() {
            if request.phoneme_ids[end - ids.len()..end] == ids[..] && *seconds > 0.0 {
                boundaries.push((end, *seconds));
            }
        }
    }
    boundaries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
    boundaries.dedup_by_key(|(end, _)| *end);
    if boundaries.is_empty() {
        return synthesize(request);
    }
    if boundaries.last().map(|(end, _)| *end) != Some(request.phoneme_ids.len()) {
        boundaries.push((request.phoneme_ids.len(), 0.0));
    }
    let mut out = empty(sample_rate);
    let mut start = 0;
    for (end, seconds) in boundaries {
        let mut phrase = request.clone();
        phrase.phoneme_ids = request.phoneme_ids[start..end].to_vec();
        phrase.prosody_features = request
            .prosody_features
            .as_ref()
            .map(|p| p[start..end].to_vec());
        if phrase.phoneme_ids.first() != Some(&1) {
            phrase.phoneme_ids.insert(0, 1);
            if let Some(p) = &mut phrase.prosody_features {
                p.insert(0, [0; 3]);
            }
        }
        if phrase.phoneme_ids.last() != Some(&2) {
            phrase.phoneme_ids.push(2);
            if let Some(p) = &mut phrase.prosody_features {
                p.push([0; 3]);
            }
        }
        // A trailing EOS alone is a boundary marker, not an utterance.
        if phrase.phoneme_ids.iter().any(|id| *id != 1 && *id != 2) {
            append(&mut out, synthesize(&phrase)?, f64::from(seconds));
        }
        start = end;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ssml_routes_text_rate_and_break_into_audio() {
        let mut calls = Vec::new();
        let out = synthesize_ssml(
            "<speak>A<break time=\"500ms\"/><prosody rate=\"slow\">B</prosody></speak>",
            1000,
            0.0,
            |text, rate| {
                calls.push((text.to_string(), rate));
                let mut part = empty(1000);
                part.audio = vec![7; 10];
                Ok(part)
            },
        )
        .unwrap();
        assert_eq!(calls, vec![("A".into(), 1.0), ("B".into(), 1.25)]);
        assert_eq!(out.audio.len(), 520);
        assert!(out.audio[10..510].iter().all(|sample| *sample == 0));
    }
    #[test]
    fn ssml_break_samples_round_half_to_even() {
        // #1080: a <break> is round(sample_rate * ms / 1000) samples with
        // Python's round (half to even), as `_synthesize_ssml_segments` and
        // `docs/spec/ssml-contract.toml` define it. 22050 Hz x 10 ms is 220.5
        // -> 220, x 30 ms is 661.5 -> 662.
        for (ms, samples) in [(10u32, 220usize), (30, 662), (50, 1102), (500, 11025)] {
            let out = synthesize_ssml(
                &format!("<speak>A<break time=\"{ms}ms\"/></speak>"),
                22050,
                0.0,
                |_, _| Ok(empty(22050)),
            )
            .unwrap();
            assert_eq!(out.audio.len(), samples, "{ms} ms at 22050 Hz");
        }
    }
    #[test]
    fn ssml_over_the_size_limit_is_rejected_before_synthesis() {
        // #1080: the synthesis path uses `SsmlParser::try_parse`, so an SSML
        // input over `MAX_SSML_CODE_POINTS` code points is an error and no
        // segment reaches the model. The limit counts code points: astral
        // characters count once.
        let limit = crate::ssml::MAX_SSML_CODE_POINTS;
        let frame = "<speak></speak>".chars().count();
        let at_limit = format!("<speak>{}</speak>", "\u{20BB7}".repeat(limit - frame));
        let over = format!("<speak>{}</speak>", "a".repeat(limit - frame + 1));
        let mut calls = 0;
        let mut synth = |_: &str, _: f32| {
            calls += 1;
            Ok(empty(1000))
        };
        assert!(synthesize_ssml(&at_limit, 1000, 0.0, &mut synth).is_ok());
        let err = synthesize_ssml(&over, 1000, 0.0, &mut synth).unwrap_err();
        assert!(
            matches!(err, PiperError::InvalidArgument { .. }),
            "unexpected error: {err:?}"
        );
        assert_eq!(calls, 1, "only the input at the limit is synthesized");
    }
    #[test]
    fn phoneme_silence_splits_requests_and_preserves_conditioning() {
        let request = SynthesisRequest {
            phoneme_ids: vec![1, 10, 0, 11, 2],
            prosody_features: Some(vec![[3; 3]; 5]),
            speaker_embedding: Some(vec![0.5; 192]),
            ..Default::default()
        };
        let mut calls = 0;
        let result = synthesize_phoneme_silence(
            &request,
            &HashMap::from([("_".into(), 0.5)]),
            &HashMap::from([("_".into(), vec![0])]),
            1000,
            |part| {
                calls += 1;
                assert_eq!(
                    part.phoneme_ids.len(),
                    part.prosody_features.as_ref().unwrap().len()
                );
                assert_eq!(part.speaker_embedding, request.speaker_embedding);
                let mut out = empty(1000);
                out.audio = vec![9; 10];
                Ok(out)
            },
        )
        .unwrap();
        assert_eq!(calls, 2);
        assert_eq!(result.audio.len(), 520);
        assert_eq!(&result.audio[10..510], &[0; 500]);
    }
}
