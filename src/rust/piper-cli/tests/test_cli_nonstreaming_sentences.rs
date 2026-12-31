//! The CLI's plain non-streaming text input is synthesized sentence by
//! sentence (Issue #1503, `docs/spec/streaming-api-contract.toml`
//! `[non_streaming]`).
//!
//! `--text` (and every `--batch` line) goes to `PiperVoice::synthesize_with_params`
//! (`PiperVoice::synthesize_with_timing` with `--output-timing` / `--timing`),
//! which splits it with the text-splitter rules, runs one inference per
//! sentence and puts trunc(--sentence-silence * sample_rate) zeros after every
//! sentence, the last included. The CLI adds no silence of its own on these
//! paths. The checks compare a two-sentence input with each sentence run
//! alone with `--sentence-silence 0` (noise off, so ORT is deterministic):
//! the two-sentence output must be sentence 1, silence, sentence 2, silence.

use assert_cmd::Command;
use std::path::{Path, PathBuf};

const FIRST: &str = "今日は良い天気ですね。";
const SECOND: &str = "明日は雨が降るでしょう！";

fn cli() -> Command {
    Command::cargo_bin("piper-plus-cli").expect("piper-plus-cli binary should be built")
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .expect("repo root")
        .to_path_buf()
}

fn model_or_skip() -> Option<(PathBuf, PathBuf)> {
    let models = repo_root().join("test").join("models");
    let model = models.join("multilingual-test-medium.onnx");
    if !model.exists() {
        eprintln!("SKIP: test model not found at {:?}", model);
        return None;
    }
    Some((model, models.join("multilingual-test-medium.onnx.json")))
}

fn sample_rate(config: &Path) -> u32 {
    let value: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(config).unwrap()).unwrap();
    value["audio"]["sample_rate"].as_u64().unwrap() as u32
}

/// A deterministic Japanese run of the test model.
fn base_cmd(model: &Path, config: &Path) -> Command {
    let mut cmd = cli();
    cmd.args([
        "--model",
        model.to_str().unwrap(),
        "--config",
        config.to_str().unwrap(),
        "--language",
        "ja",
        "--noise-scale",
        "0",
        "--noise-w",
        "0",
        "--no-warmup",
        "--quiet",
    ]);
    cmd
}

fn pcm(bytes: &[u8]) -> Vec<i16> {
    bytes
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]))
        .collect()
}

/// The samples of a 16-bit PCM WAV file.
fn wav_samples(path: &Path) -> Vec<i16> {
    let bytes = std::fs::read(path).unwrap();
    let mut pos = 12;
    while pos + 8 <= bytes.len() {
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        if &bytes[pos..pos + 4] == b"data" {
            return pcm(&bytes[pos + 8..pos + 8 + size]);
        }
        pos += 8 + size + (size & 1);
    }
    panic!("no data chunk in {}", path.display());
}

/// `--output-raw` samples of `text` with `--sentence-silence silence`
/// (`None`: the flag left out).
fn raw(model: &Path, config: &Path, text: &str, silence: Option<&str>) -> Vec<i16> {
    let mut cmd = base_cmd(model, config);
    cmd.args(["--text", text, "--output-raw"]);
    if let Some(silence) = silence {
        cmd.args(["--sentence-silence", silence]);
    }
    let out = cmd.assert().success().get_output().stdout.clone();
    pcm(&out)
}

/// Sentence 1, `gap` zeros, sentence 2, `gap` zeros.
fn joined(first: &[i16], second: &[i16], gap: usize) -> Vec<i16> {
    let mut want = first.to_vec();
    want.extend(std::iter::repeat_n(0i16, gap));
    want.extend_from_slice(second);
    want.extend(std::iter::repeat_n(0i16, gap));
    want
}

#[test]
fn text_input_puts_the_silence_after_every_sentence() {
    let Some((model, config)) = model_or_skip() else {
        return;
    };
    let sr = sample_rate(&config);
    let first = raw(&model, &config, FIRST, Some("0"));
    let second = raw(&model, &config, SECOND, Some("0"));
    assert!(!first.is_empty() && !second.is_empty());
    let text = format!("{FIRST}{SECOND}");

    // trunc(0.1 * sr); the default 0.2; 0 joins the sentences as they are.
    for (flag, seconds) in [(Some("0.1"), 0.1), (None, 0.2), (Some("0"), 0.0)] {
        let gap = (seconds * f64::from(sr)) as usize;
        assert_eq!(
            raw(&model, &config, &text, flag),
            joined(&first, &second, gap),
            "--sentence-silence {flag:?}"
        );
    }
}

#[test]
fn batch_line_puts_the_silence_after_every_sentence() {
    let Some((model, config)) = model_or_skip() else {
        return;
    };
    let sr = sample_rate(&config);
    let first = raw(&model, &config, FIRST, Some("0"));
    let second = raw(&model, &config, SECOND, Some("0"));

    let tmp = tempfile::tempdir().unwrap();
    let batch = tmp.path().join("lines.txt");
    std::fs::write(&batch, format!("{FIRST}{SECOND}\n{FIRST}\n")).unwrap();
    let out = tmp.path().join("out");
    std::fs::create_dir(&out).unwrap();
    base_cmd(&model, &config)
        .args([
            "--batch",
            batch.to_str().unwrap(),
            "--output-dir",
            out.to_str().unwrap(),
            "--sentence-silence",
            "0.1",
        ])
        .assert()
        .success();

    let gap = (0.1 * f64::from(sr)) as usize;
    assert_eq!(
        wav_samples(&out.join("0001.wav")),
        joined(&first, &second, gap)
    );
    let mut one = first.clone();
    one.extend(std::iter::repeat_n(0i16, gap));
    assert_eq!(wav_samples(&out.join("0002.wav")), one);
}

/// `--output-timing`: the second sentence's entries are its own entries
/// shifted by sentence 1's audio plus the silence
/// (`docs/spec/phoneme-timing-contract.toml` `[concatenation]`), and the
/// total is the written WAV's length.
#[test]
fn output_timing_offsets_follow_the_emitted_samples() {
    let Some((model, config)) = model_or_skip() else {
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let run = |text: &str, silence: &str, name: &str| -> (Vec<i16>, serde_json::Value) {
        let wav = tmp.path().join(format!("{name}.wav"));
        let timing = tmp.path().join(format!("{name}.json"));
        base_cmd(&model, &config)
            .args([
                "--text",
                text,
                "--sentence-silence",
                silence,
                "--output-file",
                wav.to_str().unwrap(),
                "--output-timing",
                timing.to_str().unwrap(),
            ])
            .assert()
            .success();
        let value = serde_json::from_str(&std::fs::read_to_string(&timing).unwrap()).unwrap();
        (wav_samples(&wav), value)
    };
    let (first_audio, first_timing) = run(FIRST, "0", "first");
    let (_, second_timing) = run(SECOND, "0", "second");
    let (audio, timing) = run(&format!("{FIRST}{SECOND}"), "0.2", "both");

    let sr = timing["sample_rate"].as_f64().unwrap();
    let gap = (0.2 * sr) as usize;
    let offset_ms = (first_audio.len() + gap) as f64 / sr * 1000.0;
    let entries = |v: &serde_json::Value| v["phonemes"].as_array().unwrap().clone();
    let (a, b, all) = (
        entries(&first_timing),
        entries(&second_timing),
        entries(&timing),
    );
    assert_eq!(all.len(), a.len() + b.len());
    let want = a
        .iter()
        .map(|e| (e, 0.0))
        .chain(b.iter().map(|e| (e, offset_ms)));
    for (got, (want, shift)) in all.iter().zip(want) {
        assert_eq!(got["phoneme"], want["phoneme"]);
        let close = |key: &str| {
            (got[key].as_f64().unwrap() - (want[key].as_f64().unwrap() + shift)).abs() < 1e-6
        };
        assert!(
            close("start_ms") && close("end_ms"),
            "{got} vs {want} + {shift}"
        );
    }
    let total = timing["total_duration_ms"].as_f64().unwrap();
    assert!((total - audio.len() as f64 / sr * 1000.0).abs() < 1e-6);
}

/// `--output-timing` of a padded short text points into the written WAV
/// (`docs/spec/phoneme-timing-contract.toml` `[calculation.post_trim_offset]`,
/// Issue #1447). 「はい。」 is padded (Strategy A) and short (Strategy C): each
/// entry is the cursor walk over the ids fed to the model and its durations,
/// moved by the Strategy C lead and back by the samples the durations-based
/// trim cut from the head (int(sum(d[0..1 + front_pad]) * hop)). The
/// durations come from the library run with the same settings.
#[test]
fn output_timing_of_a_padded_short_text_points_into_the_wav() {
    let Some((model, config)) = model_or_skip() else {
        return;
    };
    let text = "はい。";
    let tmp = tempfile::tempdir().unwrap();
    let wav = tmp.path().join("hai.wav");
    let timing_path = tmp.path().join("hai.json");
    base_cmd(&model, &config)
        .args([
            "--text",
            text,
            "--output-file",
            wav.to_str().unwrap(),
            "--output-timing",
            timing_path.to_str().unwrap(),
        ])
        .assert()
        .success();
    let timing: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&timing_path).unwrap()).unwrap();
    let audio = wav_samples(&wav);

    let mut voice = piper_plus::PiperVoice::load(&model, Some(config.as_path()), "cpu")
        .expect("load the test model");
    let params = piper_plus::SynthesisParams {
        language_override: Some("ja".to_string()),
        noise_scale: 0.0,
        noise_w: 0.0,
        ..Default::default()
    };
    let result = voice
        .synthesize_with_params(text, &params)
        .expect("synthesis");
    assert_eq!(result.audio, audio, "the CLI writes the library's audio");
    let Some(durations) = result.durations.as_deref() else {
        eprintln!("SKIP: the test model has no durations output");
        return;
    };
    let ids = voice
        .phonemize_to_ids_with_language(text, Some("ja"))
        .expect("phonemize");
    let (fed, _, was_padded, front_pad, _) = piper_plus::pad_short_phonemes(&ids, None);
    assert!(was_padded, "「はい。」 is padded");
    assert_eq!(result.phoneme_ids.as_deref(), Some(fed.as_slice()));

    let sr = f64::from(sample_rate(&config));
    let hop = f64::from(voice.config().audio.resolved_hop_size());
    let frame_ms = hop / sr * 1000.0;
    let front_sum: f32 = durations[..=front_pad].iter().sum();
    let front_trim = (front_sum * hop as f32) as usize;
    assert!(front_trim > 0, "the head is cut");
    let lead = (sr as u64 * 300 / 1000) as usize;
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

    let entries = timing["phonemes"].as_array().unwrap();
    assert_eq!(entries.len(), want.len());
    for (got, (start, end)) in entries.iter().zip(&want) {
        let close = |key: &str, w: f64| (got[key].as_f64().unwrap() - w).abs() < 1e-6;
        assert!(
            close("start_ms", *start) && close("end_ms", *end),
            "{got} want {start}..{end}"
        );
    }
    let lead_ms = lead as f64 / sr * 1000.0;
    // The WAV: lead, speech, lead, then the sentence silence.
    let gap = piper_plus::segments::plain_sentence_silence_samples(
        result.sample_rate,
        params.sentence_silence,
    );
    let speech_end_ms = (audio.len() - lead - gap) as f64 / sr * 1000.0;
    let first = entries.first().unwrap()["start_ms"].as_f64().unwrap();
    let last = entries.last().unwrap()["end_ms"].as_f64().unwrap();
    assert!(first >= lead_ms, "first entry {first} before the speech");
    assert!(last <= speech_end_ms, "last entry {last} after the speech");
}
