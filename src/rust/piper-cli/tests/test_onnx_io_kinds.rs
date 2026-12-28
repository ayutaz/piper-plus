//! CLI side of the ONNX feed / output rule (`docs/spec/onnx-io-signature.toml`
//! `[runtime_feed]`, `[runtime_feed.cli]`, `[runtime_feed.jsonl_ids]`) on
//! every case in `tests/fixtures/onnx_io_kinds/cases.json`.
//!
//! Every input path of the CLI runs every case: JSONL `phoneme_ids` on stdin
//! (with and without the warmup), `--streaming` JSONL, `--text` and
//! `--batch`. For each run:
//!
//! - an `audio` case writes a WAV (or PCM); the values fed to the graph are
//!   read from the engine's debug log line `onnx feed: <json>` and compared
//!   with the case's `expected_feed` (computed with the training side
//!   `piper_train.ort_utils.build_conditioning_feed`);
//! - an `error` case exits non-zero with one stderr line that starts with the
//!   case's error (`piper-plus: output: wrong-dtype` / `missing`), no
//!   `Error:` / `Caused by:` chain, and leaves no output file behind (an
//!   existing one is not truncated);
//! - the `int64-durations` case gives audio and logs
//!   `piper-plus: durations: wrong-dtype`.
//!
//! `--speaker-embedding FILE` (`docs/spec/inference-input-contract.toml`
//! `[speaker_embedding.file]`): a zero-shot graph (speaker_embedding without
//! speaker_embedding_mask) takes the values padded / truncated to the width
//! resolved at load (the graph's, else config.json `speaker_embedding_dim`);
//! any other graph gets the file as it is and a width it does not take is
//! `piper-plus: speaker_embedding: wrong-dim`, as is a JSONL
//! `speaker_embedding` of the wrong width. A symbolic width without
//! `speaker_embedding_dim` (`expect: load-error`) fails the load with
//! `piper-plus: speaker_embedding: dim-unknown`.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use assert_cmd::Command;
use serde_json::Value;

const WRONG_DIM: &str = "piper-plus: speaker_embedding: wrong-dim";

fn cli() -> Command {
    let mut cmd =
        Command::cargo_bin("piper-plus-cli").expect("piper-plus-cli binary should be built");
    // The engine logs the values it feeds at debug level (`onnx feed: ...`).
    cmd.env("RUST_LOG", "info,piper_plus::engine=debug")
        .env("NO_COLOR", "1");
    cmd
}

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
        let text =
            std::fs::read_to_string(repo_root().join("tests/fixtures/onnx_io_kinds/cases.json"))
                .expect("read cases.json");
        serde_json::from_str(&text).expect("cases.json parses")
    })
}

/// A copy of a fixture file in a temp directory shared by this test binary.
/// The engine writes its `.opt.onnx` cache next to the model, so passing the
/// fixture paths to `--model` wrote into tests/fixtures/onnx_io_kinds/, and a
/// stale cache there would outlive a rebuilt fixture (piper-core's test
/// copies the models the same way).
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

struct Case {
    name: String,
    model: PathBuf,
    config: PathBuf,
    raw: Value,
    width: Option<usize>,
    wrong_dim_width: Option<usize>,
    declares_mask: bool,
    language_id: Option<i64>,
    language: Option<String>,
    /// The error prefix of an `error` case.
    error: Option<String>,
    /// The warning prefix the case must log.
    warning: Option<String>,
}

impl Case {
    fn expected_feed(&self, scenario: &str) -> Option<&Value> {
        self.raw["expected_feed"].get(scenario)
    }

    fn args(&self) -> Vec<String> {
        vec![
            "--model".into(),
            self.model.display().to_string(),
            "--config".into(),
            self.config.display().to_string(),
        ]
    }
}

/// The cases that load (`expect` audio / error); the `load-error` ones are
/// in [`load_error_cases`].
fn load_cases() -> (Vec<i64>, Vec<Case>) {
    let (ids, cases) = all_cases();
    let cases = cases
        .into_iter()
        .filter(|c| c.raw["expect"] != "load-error")
        .collect();
    (ids, cases)
}

/// The `expect: load-error` cases and their error prefix.
fn load_error_cases() -> Vec<(Case, String)> {
    let doc = fixture_doc();
    let (_, cases) = all_cases();
    let cases: Vec<(Case, String)> = cases
        .into_iter()
        .filter(|c| c.raw["expect"] == "load-error")
        .map(|c| {
            let code = c.raw["error"].as_str().expect("error code");
            let prefix = doc["errors"][code]
                .as_str()
                .expect("errors.<code>")
                .to_string();
            (c, prefix)
        })
        .collect();
    assert!(!cases.is_empty(), "cases.json has load-error cases");
    cases
}

fn all_cases() -> (Vec<i64>, Vec<Case>) {
    let root = repo_root();
    let doc = fixture_doc();
    let ids = doc["phoneme_ids"]
        .as_array()
        .expect("phoneme_ids")
        .iter()
        .map(|v| v.as_i64().expect("id"))
        .collect();
    let cases: Vec<Case> = doc["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .map(|c| Case {
            name: c["name"].as_str().unwrap().to_string(),
            model: fixture_copy(&root, c["model"].as_str().unwrap()),
            config: fixture_copy(&root, c["config"].as_str().unwrap()),
            raw: c.clone(),
            width: c["speaker_embedding_width"].as_u64().map(|d| d as usize),
            wrong_dim_width: c["wrong_dim_width"].as_u64().map(|d| d as usize),
            declares_mask: c["inputs"].get("speaker_embedding_mask").is_some(),
            language_id: c["language_id"].as_i64(),
            language: c["language"].as_str().map(str::to_string),
            error: (c["expect"] == "error").then(|| {
                let code = c["error"].as_str().expect("error code");
                doc["errors"][code]
                    .as_str()
                    .expect("errors.<code>")
                    .to_string()
            }),
            warning: c["warning"].as_str().map(|code| {
                doc["warnings"][code]
                    .as_str()
                    .expect("warnings.<code>")
                    .to_string()
            }),
        })
        .collect();
    assert_eq!(cases.len(), 13, "cases.json has 13 cases");
    (ids, cases)
}

fn jsonl_line(ids: &[i64], language_id: Option<i64>, extra: &[(&str, Value)]) -> String {
    let mut line = serde_json::json!({ "phoneme_ids": ids });
    if let Some(lid) = language_id {
        line["language_id"] = lid.into();
    }
    for (k, v) in extra {
        line[*k] = v.clone();
    }
    format!("{line}\n")
}

fn write_raw_embedding(dir: &Path, name: &str, values: &[f32]) -> PathBuf {
    let path = dir.join(name);
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&path, bytes).unwrap();
    path
}

/// cases.json `caller_embedding`: 1/sqrt(width) in every element.
fn caller_embedding(width: usize) -> Vec<f32> {
    vec![(1.0 / (width as f64).sqrt()) as f32; width]
}

/// Remove ANSI escape sequences (in case the log is coloured).
fn strip_ansi(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            for c in chars.by_ref() {
                if c.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// The feeds the engine logged (`onnx feed: <json>`), in order.
fn logged_feeds(stderr: &str) -> Vec<Value> {
    stderr
        .lines()
        .map(strip_ansi)
        .filter_map(|l| {
            l.find("onnx feed: ")
                .map(|i| serde_json::from_str(&l[i + "onnx feed: ".len()..]).expect("feed json"))
        })
        .collect()
}

fn assert_feed_matches(label: &str, case: &str, actual: &Value, expected: &Value) {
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
            (Some(want), None) => panic!("{label} [{case}]: {name} not fed; expected {want}"),
            (None, Some(_)) => panic!("{label} [{case}]: {name} fed but not expected"),
            (Some(want), Some(got)) => {
                let want_shape = as_u64s(&want["shape"]);
                assert_eq!(
                    as_u64s(&got["shape"]),
                    want_shape,
                    "{label} [{case}]: {name} shape"
                );
                let got_values = got["values"].as_array().expect("values");
                let n: u64 = want_shape.iter().product();
                assert_eq!(
                    got_values.len() as u64,
                    n,
                    "{label} [{case}]: {name} length"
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
                        "{label} [{case}]: {name}[{i}] = {g}, expected {w}"
                    );
                }
                assert_eq!(
                    got_values.iter().all(Value::is_i64),
                    want["dtype"] == "int64",
                    "{label} [{case}]: {name} dtype (expected {})",
                    want["dtype"]
                );
            }
        }
    }
}

/// The last logged feed (the synthesis; the warmup logs before it) matches
/// `expected`.
fn assert_last_feed(label: &str, case: &Case, stderr: &str, expected: &Value) {
    let feeds = logged_feeds(stderr);
    let last = feeds
        .last()
        .unwrap_or_else(|| panic!("{label} [{}]: no `onnx feed:` line: {stderr}", case.name));
    assert_feed_matches(label, &case.name, last, expected);
}

/// `[runtime_feed.cli]`: a failed run exits non-zero and its stderr has the
/// error as one line starting with `prefix` (the last line), and no
/// `Error:` / `Caused by:` chain.
fn assert_error_line(label: &str, case: &str, output: &std::process::Output, prefix: &str) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "{label} [{case}]: expected failure: {stderr}"
    );
    let last = stderr.lines().last().unwrap_or_default();
    assert!(
        last.starts_with(prefix),
        "{label} [{case}]: the last stderr line must start with {prefix:?}, got {last:?}\n{stderr}"
    );
    for line in stderr.lines() {
        assert!(
            !line.starts_with("Error:") && !line.trim_start().starts_with("Caused by"),
            "{label} [{case}]: anyhow chain on stderr: {stderr}"
        );
    }
}

/// An audio case gives audio; an error case fails with its error line and
/// leaves `out` absent (or, when `keep` is given, unchanged).
fn check_run(
    label: &str,
    case: &Case,
    output: &std::process::Output,
    out: Option<&Path>,
    keep: Option<&[u8]>,
) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    match &case.error {
        Some(prefix) => {
            assert_error_line(label, &case.name, output, prefix);
            if let Some(out) = out {
                match keep {
                    Some(bytes) => assert_eq!(
                        std::fs::read(out).ok().as_deref(),
                        Some(bytes),
                        "{label} [{}]: an existing output must not be truncated",
                        case.name
                    ),
                    None => assert!(
                        !out.exists(),
                        "{label} [{}]: a failed run must not leave {}",
                        case.name,
                        out.display()
                    ),
                }
            }
        }
        None => {
            assert!(
                output.status.success(),
                "{label} [{}]: expected success: {stderr}",
                case.name
            );
            if let Some(out) = out {
                let bytes = std::fs::read(out).expect("output wav");
                assert!(bytes.len() > 44, "{label} [{}]: empty WAV", case.name);
                assert_eq!(&bytes[0..4], b"RIFF");
            } else {
                assert!(!output.stdout.is_empty(), "{label} [{}]: no PCM", case.name);
            }
            if let Some(warning) = &case.warning {
                assert!(
                    stderr.contains(warning.as_str()),
                    "{label} [{}]: stderr must carry {warning:?}: {stderr}",
                    case.name
                );
            }
        }
    }
}

fn run(case: &Case, extra: &[&str], stdin: Option<String>) -> std::process::Output {
    let mut cmd = cli();
    cmd.args(case.args()).args(extra);
    if let Some(stdin) = stdin {
        cmd.write_stdin(stdin);
    }
    cmd.output().expect("run piper-plus-cli")
}

/// JSONL `phoneme_ids` on stdin, with and without the warmup: the default
/// feed (sid 0 / lid / zero embedding of the graph width / mask 0, each only
/// when declared), or the case's error with no output file.
#[test]
fn jsonl_phoneme_ids_every_case() {
    let (ids, cases) = load_cases();
    let tmp = tempfile::tempdir().unwrap();
    for case in &cases {
        for warmup in [false, true] {
            let label = if warmup { "jsonl+warmup" } else { "jsonl" };
            let out = tmp.path().join(format!("{}-{label}.wav", case.name));
            let mut extra = vec!["--output-file", out.to_str().unwrap()];
            if !warmup {
                extra.push("--no-warmup");
            }
            let output = run(case, &extra, Some(jsonl_line(&ids, case.language_id, &[])));
            check_run(label, case, &output, Some(&out), None);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_last_feed(label, case, &stderr, case.expected_feed("default").unwrap());
        }
    }
}

/// A failed run does not truncate an existing output file.
#[test]
fn failed_jsonl_run_keeps_an_existing_output_file() {
    let (ids, cases) = load_cases();
    let tmp = tempfile::tempdir().unwrap();
    let mut ran = 0;
    for case in cases.iter().filter(|c| c.error.is_some()) {
        let out = tmp.path().join(format!("{}-existing.wav", case.name));
        std::fs::write(&out, b"keep me").unwrap();
        let output = run(
            case,
            &["--output-file", out.to_str().unwrap(), "--no-warmup"],
            Some(jsonl_line(&ids, case.language_id, &[])),
        );
        check_run(
            "jsonl existing",
            case,
            &output,
            Some(&out),
            Some(b"keep me"),
        );
        ran += 1;
    }
    assert!(ran >= 2, "expected the error cases");
}

/// JSONL `speaker_id: 1` and `--speaker 1`: `expected_feed.with_speaker_id_1`.
#[test]
fn speaker_id_1_every_case_that_lists_it() {
    let (ids, cases) = load_cases();
    let tmp = tempfile::tempdir().unwrap();
    let mut ran = 0;
    for case in &cases {
        let Some(expected) = case.expected_feed("with_speaker_id_1") else {
            continue;
        };
        let out = tmp.path().join(format!("{}-sid1.wav", case.name));
        let line = jsonl_line(&ids, case.language_id, &[("speaker_id", 1.into())]);
        let output = run(
            case,
            &["--output-file", out.to_str().unwrap(), "--no-warmup"],
            Some(line),
        );
        check_run("jsonl speaker_id 1", case, &output, Some(&out), None);
        assert_last_feed(
            "jsonl speaker_id 1",
            case,
            &String::from_utf8_lossy(&output.stderr),
            expected,
        );

        let out = tmp.path().join(format!("{}-flag-sid1.wav", case.name));
        let output = run(
            case,
            &[
                "--output-file",
                out.to_str().unwrap(),
                "--no-warmup",
                "--speaker",
                "1",
            ],
            Some(jsonl_line(&ids, case.language_id, &[])),
        );
        check_run("--speaker 1", case, &output, Some(&out), None);
        assert_last_feed(
            "--speaker 1",
            case,
            &String::from_utf8_lossy(&output.stderr),
            expected,
        );
        ran += 1;
    }
    assert!(ran >= 3, "expected the cases with sid");
}

/// `--streaming` JSONL goes through the same feed and writes raw PCM.
#[test]
fn streaming_jsonl_phoneme_ids_every_case() {
    let (ids, cases) = load_cases();
    for case in &cases {
        let output = run(
            case,
            &["--streaming", "--no-warmup"],
            Some(jsonl_line(&ids, case.language_id, &[])),
        );
        check_run("--streaming", case, &output, None, None);
        assert_last_feed(
            "--streaming",
            case,
            &String::from_utf8_lossy(&output.stderr),
            case.expected_feed("default").unwrap(),
        );
    }
}

/// `--text` (with the case's `--language`) writes a WAV or fails with the
/// case's error and no file.
#[test]
fn text_every_case() {
    let (_, cases) = load_cases();
    let tmp = tempfile::tempdir().unwrap();
    for case in &cases {
        let out = tmp.path().join(format!("{}-text.wav", case.name));
        let mut extra = vec![
            "--text",
            "hello world",
            "--output-file",
            out.to_str().unwrap(),
            "--no-warmup",
        ];
        if let Some(language) = &case.language {
            extra.extend(["--language", language.as_str()]);
        }
        let output = run(case, &extra, None);
        check_run("--text", case, &output, Some(&out), None);
        assert_last_feed(
            "--text",
            case,
            &String::from_utf8_lossy(&output.stderr),
            case.expected_feed("default").unwrap(),
        );
    }
}

/// `--batch` writes `0001.wav` or fails with the case's error and no file.
/// Without `--language` the multilingual text is read as English, so lid
/// is the config's `en` id (or 0 without a language_id_map).
#[test]
fn batch_every_case() {
    let (_, cases) = load_cases();
    let tmp = tempfile::tempdir().unwrap();
    let batch = tmp.path().join("batch.txt");
    std::fs::write(&batch, "hello world\n").unwrap();
    for case in &cases {
        let dir = tmp.path().join(format!("{}-batch", case.name));
        let mut extra = vec![
            "--batch".to_string(),
            batch.display().to_string(),
            "--output-dir".to_string(),
            dir.display().to_string(),
            "--no-warmup".to_string(),
        ];
        if let Some(language) = &case.language {
            extra.extend(["--language".to_string(), language.clone()]);
        }
        let extra: Vec<&str> = extra.iter().map(String::as_str).collect();
        let output = run(case, &extra, None);
        check_run("--batch", case, &output, Some(&dir.join("0001.wav")), None);
        assert_last_feed(
            "--batch",
            case,
            &String::from_utf8_lossy(&output.stderr),
            case.expected_feed("default").unwrap(),
        );
    }
}

/// `--speaker-embedding FILE` of 1/sqrt(width) values (the graph width):
/// `expected_feed.with_embedding` on JSONL, `--streaming` and `--text`.
#[test]
fn speaker_embedding_file_every_embedding_case() {
    let (ids, cases) = load_cases();
    let tmp = tempfile::tempdir().unwrap();
    let mut ran = 0;
    for case in &cases {
        let Some(width) = case.width else {
            continue;
        };
        let expected = case
            .expected_feed("with_embedding")
            .expect("with_embedding");
        let emb = write_raw_embedding(
            tmp.path(),
            &format!("{}-emb.bin", case.name),
            &caller_embedding(width),
        );
        let emb = emb.to_str().unwrap();

        let out = tmp.path().join(format!("{}-emb.wav", case.name));
        let output = run(
            case,
            &[
                "--output-file",
                out.to_str().unwrap(),
                "--speaker-embedding",
                emb,
            ],
            Some(jsonl_line(&ids, case.language_id, &[])),
        );
        check_run("jsonl --speaker-embedding", case, &output, Some(&out), None);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_last_feed("jsonl --speaker-embedding", case, &stderr, expected);

        let output = run(
            case,
            &["--streaming", "--no-warmup", "--speaker-embedding", emb],
            Some(jsonl_line(&ids, case.language_id, &[])),
        );
        check_run("--streaming --speaker-embedding", case, &output, None, None);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_last_feed("--streaming --speaker-embedding", case, &stderr, expected);

        let out = tmp.path().join(format!("{}-emb-text.wav", case.name));
        let mut extra = vec![
            "--text",
            "hello world",
            "--output-file",
            out.to_str().unwrap(),
            "--no-warmup",
            "--speaker-embedding",
            emb,
        ];
        if let Some(language) = &case.language {
            extra.extend(["--language", language.as_str()]);
        }
        let output = run(case, &extra, None);
        check_run(
            "--text --speaker-embedding",
            case,
            &output,
            Some(&out),
            None,
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_last_feed("--text --speaker-embedding", case, &stderr, expected);
        ran += 1;
    }
    assert!(ran >= 8, "expected the embedding cases");
}

/// The feed for a speaker id of 1 together with the caller embedding:
/// `expected_feed.with_embedding` with the `sid` of
/// `expected_feed.with_speaker_id_1` (`[runtime_feed]`: `sid` is fed
/// whenever declared, also with an embedding). A graph without `sid` gets
/// `with_embedding` as it is.
fn id_and_embedding_feed(case: &Case) -> Value {
    let mut feed = case
        .expected_feed("with_embedding")
        .expect("with_embedding")
        .clone();
    match case
        .expected_feed("with_speaker_id_1")
        .and_then(|f| f.get("sid"))
    {
        Some(sid) => feed["sid"] = sid.clone(),
        None => assert!(
            case.raw["inputs"].get("sid").is_none(),
            "[{}] declares sid but lists no with_speaker_id_1",
            case.name
        ),
    }
    feed
}

/// A JSONL line with both `speaker_id` and `speaker_embedding` (and
/// `--speaker 1` with a line `speaker_embedding`) is not refused: the
/// graph gets `sid` = 1 when it declares it, the embedding and mask 1, on
/// the JSONL stdin path and on `--streaming` JSONL.
#[test]
fn jsonl_speaker_id_with_embedding_feeds_both() {
    let (ids, cases) = load_cases();
    let tmp = tempfile::tempdir().unwrap();
    let mut ran = 0;
    let mut with_sid = 0;
    for case in &cases {
        let Some(width) = case.width else {
            continue;
        };
        let expected = id_and_embedding_feed(case);
        let emb: Value = caller_embedding(width).into();
        let both = jsonl_line(
            &ids,
            case.language_id,
            &[("speaker_id", 1.into()), ("speaker_embedding", emb.clone())],
        );

        let out = tmp.path().join(format!("{}-sid-emb.wav", case.name));
        let output = run(
            case,
            &["--output-file", out.to_str().unwrap(), "--no-warmup"],
            Some(both.clone()),
        );
        check_run(
            "jsonl speaker_id+embedding",
            case,
            &output,
            Some(&out),
            None,
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_last_feed("jsonl speaker_id+embedding", case, &stderr, &expected);

        let output = run(case, &["--streaming", "--no-warmup"], Some(both));
        check_run(
            "--streaming speaker_id+embedding",
            case,
            &output,
            None,
            None,
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_last_feed("--streaming speaker_id+embedding", case, &stderr, &expected);

        let out = tmp.path().join(format!("{}-flag-sid-emb.wav", case.name));
        let output = run(
            case,
            &[
                "--output-file",
                out.to_str().unwrap(),
                "--no-warmup",
                "--speaker",
                "1",
            ],
            Some(jsonl_line(
                &ids,
                case.language_id,
                &[("speaker_embedding", emb)],
            )),
        );
        check_run(
            "--speaker 1 + jsonl embedding",
            case,
            &output,
            Some(&out),
            None,
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_last_feed("--speaker 1 + jsonl embedding", case, &stderr, &expected);

        ran += 1;
        if case.raw["inputs"].get("sid").is_some() {
            with_sid += 1;
        }
    }
    assert!(ran >= 8, "expected the embedding cases");
    assert!(
        with_sid >= 2,
        "expected fixture-426-sid-mask and sid-single-speaker-config"
    );
}

/// A zero-shot graph (no mask) takes the file padded / truncated to the
/// width resolved at load: the graph's static width, or config.json
/// `speaker_embedding_dim` when the axis is symbolic.
#[test]
fn speaker_embedding_file_is_fitted_to_the_resolved_width_for_a_zero_shot_graph() {
    let (ids, cases) = load_cases();
    let tmp = tempfile::tempdir().unwrap();
    let zero_shot: Vec<&Case> = cases
        .iter()
        .filter(|c| c.width.is_some() && !c.declares_mask && c.error.is_none())
        .collect();
    assert!(
        zero_shot
            .iter()
            .any(|c| c.name == "symbolic-embedding-width"),
        "the symbolic case is a zero-shot graph"
    );
    for case in zero_shot {
        let width = case.width.unwrap();
        fit_one_case(&ids, case, tmp.path(), width);
    }
}

fn fit_one_case(ids: &[i64], case: &Case, tmp: &Path, width: usize) {
    for len in [width / 2, width + 64] {
        let emb = write_raw_embedding(tmp, &format!("{}-{len}.bin", case.name), &vec![0.05; len]);
        let out = tmp.join(format!("{}-{len}.wav", case.name));
        let output = run(
            case,
            &[
                "--output-file",
                out.to_str().unwrap(),
                "--no-warmup",
                "--speaker-embedding",
                emb.to_str().unwrap(),
            ],
            Some(jsonl_line(ids, case.language_id, &[])),
        );
        check_run(
            &format!("{len}-value file"),
            case,
            &output,
            Some(&out),
            None,
        );
        let feeds = logged_feeds(&String::from_utf8_lossy(&output.stderr));
        let fed = feeds.last().expect("feed")["speaker_embedding"]["values"]
            .as_array()
            .unwrap()
            .len();
        assert_eq!(
            fed, width,
            "[{}] {len}-value file fitted to {width}",
            case.name
        );
    }
}

/// Every path that does not fit the embedding to the model refuses a width
/// the graph does not take with one `piper-plus: speaker_embedding:
/// wrong-dim` line, before the session runs and without an output file:
/// `--speaker-embedding` for a graph with a mask (JSONL, `--streaming`,
/// `--text`), and a JSONL `speaker_embedding` for every embedding graph.
#[test]
fn wrong_dim_embedding_is_one_error_line_on_every_path() {
    let (ids, cases) = load_cases();
    let tmp = tempfile::tempdir().unwrap();
    let mut ran = 0;
    for case in &cases {
        let Some(wrong) = case.wrong_dim_width else {
            continue;
        };
        let values = vec![0.05_f32; wrong];

        // JSONL `speaker_embedding` of the wrong width (every embedding graph,
        // zero-shot included: the line is not fitted).
        let line = jsonl_line(
            &ids,
            case.language_id,
            &[("speaker_embedding", serde_json::json!(values))],
        );
        let out = tmp.path().join(format!("{}-jsonl-wrongdim.wav", case.name));
        let output = run(
            case,
            &["--output-file", out.to_str().unwrap()],
            Some(line.clone()),
        );
        assert_error_line("jsonl speaker_embedding", &case.name, &output, WRONG_DIM);
        assert!(!out.exists(), "[{}] no output on wrong-dim", case.name);
        let output = run(case, &["--streaming", "--no-warmup"], Some(line));
        assert_error_line(
            "--streaming jsonl speaker_embedding",
            &case.name,
            &output,
            WRONG_DIM,
        );
        assert!(
            output.stdout.is_empty(),
            "[{}] no PCM on wrong-dim",
            case.name
        );

        if !case.declares_mask {
            ran += 1;
            continue;
        }
        // `--speaker-embedding` for a graph with a mask is not fitted.
        let emb = write_raw_embedding(tmp.path(), &format!("{}-wrong.bin", case.name), &values);
        let emb = emb.to_str().unwrap();
        let out = tmp.path().join(format!("{}-file-wrongdim.wav", case.name));
        let output = run(
            case,
            &[
                "--output-file",
                out.to_str().unwrap(),
                "--speaker-embedding",
                emb,
            ],
            Some(jsonl_line(&ids, case.language_id, &[])),
        );
        assert_error_line("--speaker-embedding", &case.name, &output, WRONG_DIM);
        assert!(!out.exists(), "[{}] no output on wrong-dim", case.name);

        let output = run(
            case,
            &["--streaming", "--no-warmup", "--speaker-embedding", emb],
            Some(jsonl_line(&ids, case.language_id, &[])),
        );
        assert_error_line(
            "--streaming --speaker-embedding",
            &case.name,
            &output,
            WRONG_DIM,
        );

        let out = tmp.path().join(format!("{}-text-wrongdim.wav", case.name));
        let mut extra = vec![
            "--text",
            "hello world",
            "--output-file",
            out.to_str().unwrap(),
            "--no-warmup",
            "--speaker-embedding",
            emb,
        ];
        if let Some(language) = &case.language {
            extra.extend(["--language", language.as_str()]);
        }
        let output = run(case, &extra, None);
        assert_error_line("--text --speaker-embedding", &case.name, &output, WRONG_DIM);
        assert!(!out.exists(), "[{}] no output on wrong-dim", case.name);
        ran += 1;
    }
    assert!(ran >= 8, "expected the embedding cases");
}

/// `[runtime_feed.jsonl_ids]`: a JSONL speaker_id / language_id that is not
/// a JSON integer >= 0 is one error line (`wrong-dtype` / `out-of-range`),
/// with and without `--streaming`, and no output file.
#[test]
fn jsonl_id_types_are_checked() {
    let (ids, cases) = load_cases();
    let tmp = tempfile::tempdir().unwrap();
    let case = cases
        .iter()
        .find(|c| c.name == "fixture-426-sid-mask")
        .expect("a case with sid");
    for field in ["speaker_id", "language_id"] {
        for (value, code) in [
            (serde_json::json!("1"), "wrong-dtype"),
            (serde_json::json!(1.5), "wrong-dtype"),
            (serde_json::json!(true), "wrong-dtype"),
            (serde_json::json!(-1), "out-of-range"),
        ] {
            let prefix = format!("piper-plus: {field}: {code}");
            let line = jsonl_line(&ids, None, &[(field, value.clone())]);
            let out = tmp.path().join(format!("{field}-{code}.wav"));
            let output = run(
                case,
                &["--output-file", out.to_str().unwrap(), "--no-warmup"],
                Some(line.clone()),
            );
            assert_error_line(
                &format!("jsonl {field}={value}"),
                &case.name,
                &output,
                &prefix,
            );
            assert!(!out.exists(), "{field}={value}: no output");

            let output = run(case, &["--streaming", "--no-warmup"], Some(line));
            assert_error_line(
                &format!("--streaming jsonl {field}={value}"),
                &case.name,
                &output,
                &prefix,
            );
        }
        // null is "not given": 0 is fed where declared.
        let line = jsonl_line(&ids, None, &[(field, Value::Null)]);
        let out = tmp.path().join(format!("{field}-null.wav"));
        let output = run(
            case,
            &["--output-file", out.to_str().unwrap(), "--no-warmup"],
            Some(line),
        );
        assert!(output.status.success(), "{field}=null");
        assert_last_feed(
            &format!("jsonl {field}=null"),
            case,
            &String::from_utf8_lossy(&output.stderr),
            case.expected_feed("default").unwrap(),
        );
    }
}

/// `[runtime_feed.cli]` / `[speaker_embedding.file]`: a `--speaker-embedding`
/// file that cannot be read is one stderr line, before the model runs, with
/// no output file: `piper-plus: speaker_embedding: file-not-found` for a
/// missing file, `...: unreadable` for a truncated `.npy`, an unsupported
/// dtype, raw data that is not a multiple of 4 bytes, a directory, or a file
/// with no values (0-byte raw data, a shape (0,) `.npy`).
#[test]
fn speaker_embedding_file_errors_are_one_line() {
    let (ids, cases) = load_cases();
    let tmp = tempfile::tempdir().unwrap();
    let case = cases
        .iter()
        .find(|c| c.width == Some(192) && c.error.is_none())
        .expect("an embedding case");
    let npy = |descr: &str, shape: &str, data_len: usize| -> Vec<u8> {
        let header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
        let pad = 63 - (10 + header.len()) % 64;
        let header = format!("{header}{}\n", " ".repeat(pad));
        let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
        bytes.extend_from_slice(&(header.len() as u16).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend(std::iter::repeat_n(0u8, data_len));
        bytes
    };
    let missing = tmp.path().join("missing.npy");
    // 192 float32 values need 768 bytes.
    let truncated = tmp.path().join("truncated.npy");
    std::fs::write(&truncated, npy("<f4", "(192,)", 16)).unwrap();
    let int_npy = tmp.path().join("int.npy");
    std::fs::write(&int_npy, npy("<i4", "(192,)", 768)).unwrap();
    let odd_raw = tmp.path().join("odd.bin");
    std::fs::write(&odd_raw, [0u8; 767]).unwrap();
    let directory = tmp.path().join("a-directory");
    std::fs::create_dir(&directory).unwrap();
    // Files with no values: 0-byte raw data and a shape (0,) `.npy`.
    let empty_raw = tmp.path().join("empty.bin");
    std::fs::write(&empty_raw, b"").unwrap();
    let empty_npy = tmp.path().join("empty.npy");
    std::fs::write(&empty_npy, npy("<f4", "(0,)", 0)).unwrap();
    const NOT_FOUND: &str = "piper-plus: speaker_embedding: file-not-found";
    const UNREADABLE: &str = "piper-plus: speaker_embedding: unreadable";
    for (file, prefix) in [
        (&missing, NOT_FOUND),
        (&truncated, UNREADABLE),
        (&int_npy, UNREADABLE),
        (&odd_raw, UNREADABLE),
        (&directory, UNREADABLE),
        (&empty_raw, UNREADABLE),
        (&empty_npy, UNREADABLE),
    ] {
        let out = tmp.path().join("emb-error.wav");
        let output = run(
            case,
            &[
                "--output-file",
                out.to_str().unwrap(),
                "--speaker-embedding",
                file.to_str().unwrap(),
            ],
            Some(jsonl_line(&ids, case.language_id, &[])),
        );
        assert_error_line(
            &format!("--speaker-embedding {}", file.display()),
            &case.name,
            &output,
            prefix,
        );
        assert!(
            logged_feeds(&String::from_utf8_lossy(&output.stderr)).is_empty(),
            "the model must not run"
        );
        assert!(!out.exists(), "no output file");
    }
}

/// `--output-timing` (and the deprecated `--timing`) on every audio case,
/// with and without `--quiet`, on plain text and on SSML. With float32
/// durations the plain-text timing is written. Without usable durations the
/// audio is still written, no timing file is created (an existing one keeps
/// its content), exit is 0, and stderr has exactly one `piper-plus:
/// durations: <code> (...); no timing written to <path>` line, also with
/// `--quiet` (the engine's own durations warning is not a second one). The
/// code: `wrong-dtype` (int64-durations), `missing` (a graph without a
/// durations output), `unavailable` (float32 durations, but the SSML
/// synthesis joins segments and has no aligned durations).
#[test]
fn output_timing_without_usable_durations_warns_once_and_writes_the_audio() {
    let (_, cases) = load_cases();
    let tmp = tempfile::tempdir().unwrap();
    let mut seen = std::collections::BTreeSet::new();
    const SSML: &str = "<speak>hello <break time=\"200ms\"/> world</speak>";
    for case in cases.iter().filter(|c| c.error.is_none()) {
        let declares_durations = case.raw["outputs"].get("durations").is_some();
        let graph_code = if case.raw["durations"] == "absent" {
            Some("wrong-dtype")
        } else if !declares_durations {
            Some("missing")
        } else {
            None
        };
        for ssml in [false, true] {
            let code = graph_code.or(ssml.then_some("unavailable"));
            for quiet in [false, true] {
                for alias in [false, true] {
                    let tag = format!(
                        "{}-{}-{}-{}",
                        case.name,
                        if ssml { "ssml" } else { "text" },
                        if quiet { "quiet" } else { "loud" },
                        if alias { "alias" } else { "file" }
                    );
                    let out = tmp.path().join(format!("{tag}.wav"));
                    let timing = tmp.path().join(format!("{tag}-timing.json"));
                    let mut extra = vec![
                        "--text".to_string(),
                        if ssml { SSML } else { "hello world" }.to_string(),
                        "--output-file".to_string(),
                        out.display().to_string(),
                        "--no-warmup".to_string(),
                    ];
                    if let Some(language) = &case.language {
                        extra.extend(["--language".to_string(), language.clone()]);
                    }
                    if quiet {
                        extra.push("--quiet".to_string());
                    }
                    if alias {
                        extra.extend(["--timing".to_string(), "json".to_string()]);
                    } else {
                        extra.extend(["--output-timing".to_string(), timing.display().to_string()]);
                    }
                    // An existing timing file must keep its content when no
                    // timing is written.
                    let old = b"previous timing";
                    if code.is_some() && !alias {
                        std::fs::write(&timing, old).unwrap();
                    }
                    let extra: Vec<&str> = extra.iter().map(String::as_str).collect();
                    let output = run(case, &extra, None);
                    let label = format!(
                        "{}{}{}",
                        if alias { "--timing" } else { "--output-timing" },
                        if quiet { " --quiet" } else { "" },
                        if ssml { " (SSML)" } else { "" }
                    );
                    let stderr = String::from_utf8_lossy(&output.stderr);
                    assert!(
                        output.status.success(),
                        "{label} [{}]: exit must be 0: {stderr}",
                        case.name
                    );
                    let wav = std::fs::read(&out).expect("the audio is written");
                    assert!(wav.len() > 44, "{label} [{}]: empty WAV", case.name);
                    let lines: Vec<&str> = stderr
                        .lines()
                        .filter(|l| l.contains("piper-plus: durations:"))
                        .collect();
                    match code {
                        Some(code) => {
                            let target = if alias {
                                "stderr".to_string()
                            } else {
                                timing.display().to_string()
                            };
                            assert_eq!(
                                lines.len(),
                                1,
                                "{label} [{}]: one durations line: {stderr}",
                                case.name
                            );
                            assert!(
                                lines[0].starts_with(&format!("piper-plus: durations: {code} ("))
                                    && lines[0]
                                        .ends_with(&format!("; no timing written to {target}")),
                                "{label} [{}]: {:?}",
                                case.name,
                                lines[0]
                            );
                            if !alias {
                                assert_eq!(
                                    std::fs::read(&timing).unwrap(),
                                    old,
                                    "{label} [{}]: the existing timing file is unchanged",
                                    case.name
                                );
                            }
                            seen.insert(code);
                        }
                        None => {
                            assert!(lines.is_empty(), "{label} [{}]: {stderr}", case.name);
                            if !alias {
                                let text =
                                    std::fs::read_to_string(&timing).expect("timing written");
                                assert!(text.contains("phonemes"), "[{}] {text}", case.name);
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(
        seen.into_iter().collect::<Vec<_>>(),
        ["missing", "unavailable", "wrong-dtype"],
        "every durations code is exercised"
    );
}

/// `expect: load-error` (`symbolic-embedding-width-no-config-dim`): a
/// symbolic `speaker_embedding` width and no config.json
/// `speaker_embedding_dim` fails the load on every CLI path with one
/// `piper-plus: speaker_embedding: dim-unknown` line and exit 1, before
/// any synthesis and without an output file (no 192 is assumed).
#[test]
fn load_error_cases_fail_on_every_cli_path() {
    let (ids, _) = load_cases();
    let tmp = tempfile::tempdir().unwrap();
    for (case, prefix) in load_error_cases() {
        let emb = write_raw_embedding(tmp.path(), "load-error.bin", &vec![0.05; 192]);
        let batch = tmp.path().join("load-error-batch.jsonl");
        std::fs::write(&batch, "{\"text\": \"hello\"}\n").unwrap();
        let out = tmp.path().join("load-error.wav");
        let out_s = out.display().to_string();
        let emb_s = emb.display().to_string();
        let batch_s = batch.display().to_string();
        let out_dir = tmp.path().join("load-error-out");
        let out_dir_s = out_dir.display().to_string();
        let jsonl = jsonl_line(&ids, case.language_id, &[]);
        let paths: Vec<(&str, Vec<&str>, Option<String>)> = vec![
            ("jsonl", vec!["--output-file", &out_s], Some(jsonl.clone())),
            (
                "jsonl --no-warmup",
                vec!["--output-file", &out_s, "--no-warmup"],
                Some(jsonl.clone()),
            ),
            (
                "jsonl --speaker-embedding",
                vec!["--output-file", &out_s, "--speaker-embedding", &emb_s],
                Some(jsonl.clone()),
            ),
            (
                "--text",
                vec![
                    "--text",
                    "hello world",
                    "--output-file",
                    &out_s,
                    "--language",
                    "en",
                ],
                None,
            ),
            (
                "--text --quiet",
                vec!["--text", "hello world", "--output-file", &out_s, "--quiet"],
                None,
            ),
            ("--streaming", vec!["--streaming"], Some(jsonl.clone())),
            (
                "--batch",
                vec!["--batch", &batch_s, "--output-dir", &out_dir_s],
                None,
            ),
        ];
        for (label, extra, stdin) in paths {
            let output = run(&case, &extra, stdin);
            assert_error_line(label, &case.name, &output, &prefix);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(
                output.status.code(),
                Some(1),
                "{label} [{}]: exit 1: {stderr}",
                case.name
            );
            assert_eq!(
                stderr
                    .lines()
                    .filter(|l| l.contains("piper-plus: speaker_embedding:"))
                    .count(),
                1,
                "{label} [{}]: one error line: {stderr}",
                case.name
            );
            assert!(logged_feeds(&stderr).is_empty(), "{label}: nothing runs");
            assert!(!out.exists(), "{label} [{}]: no output file", case.name);
            assert!(
                std::fs::read_dir(&out_dir).map_or(true, |mut d| d.next().is_none()),
                "{label} [{}]: no batch output",
                case.name
            );
            assert!(output.stdout.is_empty(), "{label} [{}]: no PCM", case.name);
        }
    }
}

/// `[runtime_feed]` lid / `config_gates_load = false`: `--language` decides
/// lid through `language_id_map` whether or not the config has
/// `num_languages`. Every audio case that declares lid and names a language
/// runs with `num_languages` removed from a copy of its config (the fixture
/// files are not edited) on `--text`, `--batch`, `--streaming --text` and a
/// `--streaming` JSONL `text` line (the line format the streaming path
/// reads): the feed is `expected_feed.default` (lid = the map's id
/// of the case's language).
#[test]
fn language_decides_lid_without_num_languages() {
    let (_, cases) = load_cases();
    let tmp = tempfile::tempdir().unwrap();
    let batch = tmp.path().join("batch.txt");
    std::fs::write(&batch, "hello world\n").unwrap();
    let mut ran = 0;
    for case in cases.iter().filter(|c| {
        c.raw["expect"] == "audio" && c.raw["inputs"].get("lid").is_some() && c.language.is_some()
    }) {
        ran += 1;
        let dir = tmp.path().join(&case.name);
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("model.onnx");
        std::fs::copy(&case.model, &model).expect("copy model");
        let mut config: Value =
            serde_json::from_str(&std::fs::read_to_string(&case.config).expect("config"))
                .expect("config json");
        config.as_object_mut().unwrap().remove("num_languages");
        let config_path = dir.join("model.onnx.json");
        std::fs::write(&config_path, serde_json::to_string(&config).unwrap()).unwrap();
        let language = case.language.clone().unwrap();
        let expected = case.expected_feed("default").unwrap();

        let out = dir.join("text.wav");
        let batch_dir = dir.join("batch");
        let runs: Vec<(&str, Vec<String>, Option<String>, Option<PathBuf>)> = vec![
            (
                "--text",
                vec![
                    "--text".into(),
                    "hello world".into(),
                    "--output-file".into(),
                    out.display().to_string(),
                ],
                None,
                Some(out.clone()),
            ),
            (
                "--batch",
                vec![
                    "--batch".into(),
                    batch.display().to_string(),
                    "--output-dir".into(),
                    batch_dir.display().to_string(),
                ],
                None,
                Some(batch_dir.join("0001.wav")),
            ),
            (
                "--streaming --text",
                vec!["--streaming".into(), "--text".into(), "hello world.".into()],
                None,
                None,
            ),
            (
                "--streaming JSONL text",
                vec!["--streaming".into()],
                Some(serde_json::json!({ "text": "hello world" }).to_string() + "\n"),
                None,
            ),
        ];
        for (label, args, stdin, out) in runs {
            let label = format!("{label} --language {language} (no num_languages)");
            let mut cmd = cli();
            cmd.args(["--model", model.to_str().unwrap()])
                .args(["--config", config_path.to_str().unwrap()])
                .args(["--language", language.as_str(), "--no-warmup"])
                .args(&args);
            if let Some(stdin) = stdin {
                cmd.write_stdin(stdin);
            }
            let output = cmd.output().expect("run piper-plus-cli");
            check_run(&label, case, &output, out.as_deref(), None);
            assert_last_feed(
                &label,
                case,
                &String::from_utf8_lossy(&output.stderr),
                expected,
            );
        }
    }
    assert!(ran >= 3, "expected the cases with lid and a language");
}

/// A copy of `case`'s model and of its config edited by `edit`, in `dir`.
/// The fixture files are not edited.
fn edited_copy(case: &Case, dir: &Path, edit: impl FnOnce(&mut Value)) -> (PathBuf, PathBuf) {
    std::fs::create_dir_all(dir).unwrap();
    let model = dir.join("model.onnx");
    std::fs::copy(&case.model, &model).expect("copy model");
    let mut config: Value =
        serde_json::from_str(&std::fs::read_to_string(&case.config).expect("config"))
            .expect("config json");
    edit(&mut config);
    let config_path = dir.join("model.onnx.json");
    std::fs::write(&config_path, serde_json::to_string(&config).unwrap()).unwrap();
    (model, config_path)
}

fn run_model(
    model: &Path,
    config: &Path,
    extra: &[&str],
    stdin: Option<String>,
) -> std::process::Output {
    let mut cmd = cli();
    cmd.args(["--model", model.to_str().unwrap()])
        .args(["--config", config.to_str().unwrap()])
        .args(extra);
    if let Some(stdin) = stdin {
        cmd.write_stdin(stdin);
    }
    cmd.output().expect("run piper-plus-cli")
}

fn lid_feed(value: i64) -> Value {
    serde_json::json!({ "lid": { "dtype": "int64", "shape": [1], "fill": value } })
}

/// Lines of `stderr` that are the map-less language warning.
fn language_warnings(stderr: &str) -> Vec<&str> {
    stderr
        .lines()
        .filter(|l| l.starts_with("warning:") && l.contains("no language_id_map"))
        .collect()
}

/// `docs/spec/cli-flag-contract.toml` `[language_resolution]` for a JSONL
/// `phoneme_ids` line's `language_id` (non-streaming and `--streaming`):
///
/// - a model with a `language_id_map` (`multilingual-prosody`: ja 0 / en 1,
///   num_languages 2): an id among the map's values is fed as it is; any
///   other id is one error line `piper-plus: language_id: out-of-range`, exit
///   non-zero, no output file (an existing one is left as it was) and no
///   inference (no `onnx feed:` line). `num_languages` is not read (a sparse
///   map and a stale count are in [`jsonl_language_id_cases_every_case`]);
/// - a model without a map and `num_languages` <= 1
///   (`lid-without-language-map`): the id is dropped with one warning line
///   (none with `--quiet`, and one per run for several lines) and the
///   graph's lid gets 0;
/// - no map and `num_languages` > 1: an id in [0, num_languages) is fed as it
///   is (an id outside it is the same error; see
///   [`jsonl_language_id_cases_every_case`]).
///
/// The engine layer (`OnnxEngine::synthesize` with a `SynthesisRequest`) does
/// not check the id (`[runtime_feed]` lid, #1471): piper-core's tests feed it
/// as it is.
#[test]
fn jsonl_language_id_follows_the_model_language_map() {
    let (ids, cases) = load_cases();
    let tmp = tempfile::tempdir().unwrap();
    let find = |name: &str| cases.iter().find(|c| c.name == name).expect(name);
    let mapped = find("multilingual-prosody");
    let map_less = find("lid-without-language-map");
    let line = |lid: i64| jsonl_line(&ids, Some(lid), &[]);

    // A / D: fed, and the map-less id dropped with a warning.
    let n2 = edited_copy(mapped, &tmp.path().join("n2"), |_| {});
    let no_map = edited_copy(map_less, &tmp.path().join("no-map"), |_| {});
    let no_map_n3 = edited_copy(map_less, &tmp.path().join("no-map-n3"), |c| {
        c["num_languages"] = 3.into();
    });
    let audio_runs: Vec<(&str, &(PathBuf, PathBuf), String, i64, usize)> = vec![
        ("map, lid 0", &n2, line(0), 0, 0),
        ("map, lid 1", &n2, line(1), 1, 0),
        ("no map, lid 1", &no_map, line(1), 0, 1),
        ("no map, lid 0", &no_map, line(0), 0, 1),
        ("no map, two lines", &no_map, line(1) + &line(1), 0, 1),
        ("no map, num_languages 3, lid 1", &no_map_n3, line(1), 1, 0),
    ];
    for (label, (model, config), stdin, lid, warnings) in audio_runs {
        for streaming in [false, true] {
            for quiet in [false, true] {
                let label = format!("{label} streaming={streaming} quiet={quiet}");
                let out = tmp.path().join("out.wav");
                let out_arg = out.display().to_string();
                let mut extra = vec!["--no-warmup"];
                if streaming {
                    extra.push("--streaming");
                } else {
                    extra.extend(["--output-file", out_arg.as_str()]);
                }
                if quiet {
                    extra.push("--quiet");
                }
                let output = run_model(model, config, &extra, Some(stdin.clone()));
                let stderr = String::from_utf8_lossy(&output.stderr);
                assert!(output.status.success(), "{label}: {stderr}");
                let feeds = logged_feeds(&stderr);
                assert!(!feeds.is_empty(), "{label}: no feed: {stderr}");
                for feed in &feeds {
                    assert_feed_matches(&label, "lid", feed, &lid_feed(lid));
                }
                let want = if quiet { 0 } else { warnings };
                let got = language_warnings(&stderr);
                assert_eq!(got.len(), want, "{label}: warnings {got:?}\n{stderr}");
                if let Some(w) = got.first() {
                    assert!(
                        w.contains("language_id 1") || w.contains("language_id 0"),
                        "{w}"
                    );
                }
            }
        }
    }

    // C: at or above the language count, before any inference.
    let no_n = edited_copy(mapped, &tmp.path().join("no-n"), |c| {
        c.as_object_mut().unwrap().remove("num_languages");
    });
    let prefix = "piper-plus: language_id: out-of-range";
    for (label, (model, config), lid) in [
        ("num_languages 2, lid 4", &n2, 4),
        ("num_languages 2, lid 2", &n2, 2),
        ("map of 2 without num_languages, lid 2", &no_n, 2),
    ] {
        let out = tmp.path().join(format!("{lid}-{}.wav", label.len()));
        let output = run_model(
            model,
            config,
            &["--no-warmup", "--output-file", out.to_str().unwrap()],
            Some(line(lid)),
        );
        assert_error_line(label, "lid", &output, prefix);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(logged_feeds(&stderr).is_empty(), "{label}: ran: {stderr}");
        assert!(!out.exists(), "{label}: no output");

        std::fs::write(&out, b"keep").unwrap();
        let output = run_model(
            model,
            config,
            &["--no-warmup", "--output-file", out.to_str().unwrap()],
            Some(line(lid)),
        );
        assert_error_line(label, "lid", &output, prefix);
        assert_eq!(std::fs::read(&out).unwrap(), b"keep", "{label}: kept");

        let output = run_model(
            model,
            config,
            &["--no-warmup", "--streaming"],
            Some(line(lid)),
        );
        let label = format!("--streaming {label}");
        assert_error_line(&label, "lid", &output, prefix);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(logged_feeds(&stderr).is_empty(), "{label}: ran: {stderr}");
        assert!(output.stdout.is_empty(), "{label}: PCM written");
    }
}

/// `[language_resolution]` no_map for `--language` on a graph with lid and
/// no `language_id_map` (`lid-without-language-map`): one warning line
/// (none with `--quiet`), exit 0, lid 0 on `--text` and `--streaming`.
#[test]
fn language_code_without_a_map_warns_and_feeds_lid_0() {
    let (_, cases) = load_cases();
    let tmp = tempfile::tempdir().unwrap();
    let case = cases
        .iter()
        .find(|c| c.name == "lid-without-language-map")
        .expect("lid-without-language-map");
    let (model, config) = edited_copy(case, &tmp.path().join("m0"), |_| {});
    let out = tmp.path().join("out.wav");
    let out_arg = out.display().to_string();
    for streaming in [false, true] {
        for quiet in [false, true] {
            let label = format!("--language en streaming={streaming} quiet={quiet}");
            let mut extra = vec!["--no-warmup", "--language", "en", "--text", "hello world."];
            if streaming {
                extra.push("--streaming");
            } else {
                extra.extend(["--output-file", out_arg.as_str()]);
            }
            if quiet {
                extra.push("--quiet");
            }
            let output = run_model(&model, &config, &extra, None);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "{label}: {stderr}");
            assert_last_feed(&label, case, &stderr, &lid_feed(0));
            assert_eq!(
                language_warnings(&stderr).len(),
                usize::from(!quiet),
                "{label}: {stderr}"
            );
            // The library's once-per-voice warning is not a second line
            // (`[language_resolution]` library_no_map_warning).
            assert!(
                !stderr.contains(piper_plus::voice::NO_LANGUAGE_MAP_WARNING_TARGET),
                "{label}: the library warning is shown too: {stderr}"
            );
        }
    }
}

/// `[language_resolution]` no_map_unknown_text_code: on a model without a
/// `language_id_map`, a `--language` code that no G2P reads (`xx`) stops text
/// input with one line `piper-plus: language_id: unknown-language-code`,
/// exit 1, before inference (no `onnx feed:` line, no output, no PCM); with
/// `--quiet` and no `RUST_LOG` it is the only stderr line.
#[test]
fn unknown_language_code_without_a_map_stops_text_input() {
    let (_, cases) = load_cases();
    let tmp = tempfile::tempdir().unwrap();
    let case = cases
        .iter()
        .find(|c| c.name == "lid-without-language-map")
        .expect("lid-without-language-map");
    let (model, config) = edited_copy(case, &tmp.path().join("m0"), |_| {});
    let out = tmp.path().join("out.wav");
    let out_arg = out.display().to_string();
    let prefix = "piper-plus: language_id: unknown-language-code";
    for streaming in [false, true] {
        let label = format!("--language xx streaming={streaming}");
        let mut extra = vec!["--no-warmup", "--language", "xx", "--text", "hello world."];
        if streaming {
            extra.push("--streaming");
        } else {
            extra.extend(["--output-file", out_arg.as_str()]);
        }
        let output = run_model(&model, &config, &extra, None);
        assert_error_line(&label, "lid", &output, prefix);
        assert_eq!(output.status.code(), Some(1), "{label}: exit 1");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(logged_feeds(&stderr).is_empty(), "{label}: ran: {stderr}");
        assert!(!out.exists(), "{label}: output written");
        assert!(output.stdout.is_empty(), "{label}: PCM written");

        let output = cli()
            .env_remove("RUST_LOG")
            .args(["--model", model.to_str().unwrap()])
            .args(["--config", config.to_str().unwrap()])
            .args(&extra)
            .arg("--quiet")
            .output()
            .expect("run piper-plus-cli");
        let stderr = String::from_utf8_lossy(&output.stderr);
        let lines: Vec<&str> = stderr.lines().filter(|l| !l.is_empty()).collect();
        assert_eq!(output.status.code(), Some(1), "{label} quiet: {stderr}");
        assert_eq!(lines.len(), 1, "{label} quiet: {stderr}");
        assert!(lines[0].starts_with(prefix), "{label} quiet: {stderr}");
    }
}

/// `[language_resolution]` jsonl_language_code / no_map_unknown_text_code
/// on the `--streaming` JSONL `text` line, the entry that sends a line's text
/// to the G2P:
///
/// - map-less model (`lid-without-language-map`): `"language": "en"` warns
///   once (none with `--quiet`) and lid gets 0; `"language": "xx"` (no G2P
///   reads it) is one line `piper-plus: language_id: unknown-language-code`,
///   exit 1, no inference, no PCM;
/// - model with a map (`multilingual-prosody`, ja 0 / en 1): `"en"` feeds
///   lid 1 with no warning; `"de"` is the unknown-language-code line.
#[test]
fn streaming_jsonl_text_line_language_follows_the_language_flag() {
    let (_, cases) = load_cases();
    let tmp = tempfile::tempdir().unwrap();
    let find = |name: &str| cases.iter().find(|c| c.name == name).expect(name);
    let map_less = edited_copy(
        find("lid-without-language-map"),
        &tmp.path().join("no-map"),
        |_| {},
    );
    let mapped = edited_copy(
        find("multilingual-prosody"),
        &tmp.path().join("map"),
        |_| {},
    );
    let line = |code: &str| format!("{{\"text\": \"hello world.\", \"language\": \"{code}\"}}\n");
    for (label, (model, config), code, lid, warnings) in [
        ("no map, en", &map_less, "en", 0, 1),
        ("map, en", &mapped, "en", 1, 0),
    ] {
        for quiet in [false, true] {
            let label = format!("{label} quiet={quiet}");
            let mut extra = vec!["--no-warmup", "--streaming"];
            if quiet {
                extra.push("--quiet");
            }
            let output = run_model(model, config, &extra, Some(line(code)));
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "{label}: {stderr}");
            assert!(!output.stdout.is_empty(), "{label}: no PCM");
            let feeds = logged_feeds(&stderr);
            assert!(!feeds.is_empty(), "{label}: no feed: {stderr}");
            for feed in &feeds {
                assert_feed_matches(&label, "lid", feed, &lid_feed(lid));
            }
            let want = if quiet { 0 } else { warnings };
            assert_eq!(language_warnings(&stderr).len(), want, "{label}: {stderr}");
            assert!(
                !stderr.contains(piper_plus::voice::NO_LANGUAGE_MAP_WARNING_TARGET),
                "{label}: the library warning is shown too: {stderr}"
            );
        }
    }
    let prefix = "piper-plus: language_id: unknown-language-code";
    for (label, (model, config), code) in
        [("no map, xx", &map_less, "xx"), ("map, de", &mapped, "de")]
    {
        let output = run_model(
            model,
            config,
            &["--no-warmup", "--streaming"],
            Some(line(code)),
        );
        assert_error_line(label, "lid", &output, prefix);
        assert_eq!(output.status.code(), Some(1), "{label}: exit 1");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(logged_feeds(&stderr).is_empty(), "{label}: ran: {stderr}");
        assert!(output.stdout.is_empty(), "{label}: PCM written");
    }
}

/// `[runtime_feed]` lid (#1471): the engine layer does not check or truncate
/// a numeric language id. `OnnxEngine::synthesize` with a `SynthesisRequest`
/// and `WasmVoice::synthesize_ids` feed the id as it is, even beyond the
/// config's language count (`multilingual-prosody`, lid 4: ONNX Runtime
/// refuses it) and on a model without a `language_id_map`
/// (`lid-without-language-map`, lid 1). Only the entry points apply
/// `[language_resolution]` (see the JSONL test above).
#[test]
fn engine_layer_feeds_the_language_id_as_it_is() {
    use piper_plus::wasm::WasmVoice;
    use piper_plus::{OnnxEngine, SynthesisRequest, VoiceConfig};

    let (ids, cases) = load_cases();
    let tmp = tempfile::tempdir().unwrap();
    for (name, lid, runs) in [
        ("multilingual-prosody", 4, false),
        ("lid-without-language-map", 1, true),
    ] {
        let case = cases.iter().find(|c| c.name == name).expect(name);
        let (model, config_path) = edited_copy(case, &tmp.path().join(name), |_| {});
        let config = VoiceConfig::load(&config_path).expect("config");
        let mut engine = OnnxEngine::load(&model, &config, "cpu").expect("engine");
        let result = engine.synthesize(&SynthesisRequest {
            phoneme_ids: ids.clone(),
            language_id: Some(lid),
            ..SynthesisRequest::default()
        });
        assert_eq!(
            result.is_ok(),
            runs,
            "[{name}] engine lid {lid}: {result:?}"
        );
        let fed = engine.last_conditioning_feed().expect("feed");
        assert_eq!(
            fed.lid.as_ref().map(|t| t.values.clone()),
            Some(vec![lid]),
            "[{name}] engine"
        );

        let mut wasm = WasmVoice::load_from_bytes(
            &std::fs::read(&model).unwrap(),
            &std::fs::read_to_string(&config_path).unwrap(),
        )
        .expect("wasm voice");
        let result = wasm.synthesize_ids(&ids, None, Some(lid), 0.667, 1.0, 0.8);
        assert_eq!(result.is_ok(), runs, "[{name}] WasmVoice lid {lid}");
        let fed = wasm.last_conditioning_feed().expect("feed");
        assert_eq!(
            fed.lid.as_ref().map(|t| t.values.clone()),
            Some(vec![lid]),
            "[{name}] WasmVoice"
        );
    }
}

/// The shared JSONL `language_id` cases
/// (`tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json`, built from
/// the training side `piper_train.infer_onnx._resolve_jsonl_languages`;
/// `docs/spec/cli-flag-contract.toml`
/// `[language_resolution.jsonl_language_id]`) on the CLI's JSONL entry,
/// non-streaming and `--streaming`. Each case runs a temp copy of
/// `<model>.onnx` with `<model>.onnx.json` after `config_patch` (null removes
/// the key):
///
/// - `warn`: one map-less warning line (none with `--quiet`), exit 0, audio,
///   and the graph's lid gets `expect.lid`;
/// - `pass`: no warning, exit 0, audio, lid gets `expect.lid`;
/// - `error`: exit 1 with one stderr line starting with `expect.line_prefix`
///   (`piper-plus: language_id: out-of-range ...` for an id,
///   `unknown-language-code` for a line's `"language"`; the only line with
///   `--quiet` and no `RUST_LOG`), no inference (no `onnx feed:` line), no
///   output file and an existing one left as it was, no PCM on `--streaming`.
#[test]
fn jsonl_language_id_cases_every_case() {
    let root = repo_root();
    let fixtures = root.join("tests/fixtures/onnx_io_kinds");
    let doc: Value = serde_json::from_str(
        &std::fs::read_to_string(fixtures.join("jsonl_language_id_cases.json"))
            .expect("read jsonl_language_id_cases.json"),
    )
    .expect("jsonl_language_id_cases.json parses");
    let cases = doc["cases"].as_array().expect("cases");
    assert!(!cases.is_empty(), "no cases");
    let tmp = tempfile::tempdir().unwrap();
    // Every case runs; the failing ones are listed together at the end.
    let mut failed = Vec::new();
    for case in cases {
        let id = case["id"].as_str().expect("id");
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_jsonl_language_id_case(case, &fixtures, tmp.path());
        }));
        if outcome.is_err() {
            failed.push(id.to_string());
        }
    }
    assert!(failed.is_empty(), "failed cases: {failed:?}");
}

/// The shared JSONL `language_id` cases
/// (`tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json`) on the
/// `--streaming` JSONL `text` line: the line's `phoneme_ids` are replaced by
/// `"text": "hello world."`, the rest of the line (`language_id`,
/// `"language"`) and `expect` stay. `[language_resolution]`
/// jsonl_language_code holds for every entry that sends text to the G2P, so
/// the expectations are the fixture's, with one rule of the contract on top:
/// no_map_unknown_text_code, a map-less model given a `"language"` (and no
/// `language_id`) that no G2P reads (`xx`) stops with
/// `piper-plus: language_id: unknown-language-code` instead of warning.
#[test]
fn jsonl_language_id_cases_on_streaming_text_lines() {
    let root = repo_root();
    let fixtures = root.join("tests/fixtures/onnx_io_kinds");
    let doc: Value = serde_json::from_str(
        &std::fs::read_to_string(fixtures.join("jsonl_language_id_cases.json"))
            .expect("read jsonl_language_id_cases.json"),
    )
    .expect("jsonl_language_id_cases.json parses");
    let cases = doc["cases"].as_array().expect("cases");
    let tmp = tempfile::tempdir().unwrap();
    let mut failed = Vec::new();
    for case in cases {
        let id = case["id"].as_str().expect("id");
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_text_line_language_case(case, &fixtures, tmp.path());
        }));
        if outcome.is_err() {
            failed.push(id.to_string());
        }
    }
    assert!(failed.is_empty(), "failed cases: {failed:?}");
}

/// One case of [`jsonl_language_id_cases_on_streaming_text_lines`].
fn run_text_line_language_case(case: &Value, fixtures: &Path, tmp: &Path) {
    let id = case["id"].as_str().expect("id");
    let model_name = case["model"].as_str().expect("model");
    let dir = tmp.join(id);
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("model.onnx");
    std::fs::copy(fixtures.join(format!("{model_name}.onnx")), &model).expect("copy model");
    let mut config: Value = serde_json::from_str(
        &std::fs::read_to_string(fixtures.join(format!("{model_name}.onnx.json")))
            .expect("read config"),
    )
    .expect("config json");
    for (key, value) in case["config_patch"].as_object().expect("config_patch") {
        let object = config.as_object_mut().expect("config object");
        if value.is_null() {
            object.remove(key);
        } else {
            object.insert(key.clone(), value.clone());
        }
    }
    let map_less = config["language_id_map"]
        .as_object()
        .is_none_or(|map| map.is_empty());
    let config_path = dir.join("model.onnx.json");
    std::fs::write(&config_path, serde_json::to_string(&config).unwrap()).unwrap();

    let mut line = case["jsonl"].as_object().expect("jsonl").clone();
    line.remove("phoneme_ids");
    line.insert("text".into(), "hello world.".into());
    let stdin = format!("{}\n", serde_json::to_string(&line).unwrap());

    let code = line
        .get("language")
        .and_then(Value::as_str)
        .filter(|_| line.get("language_id").is_none_or(Value::is_null));
    let unknown_text_code =
        map_less && code.is_some_and(|c| !piper_plus::config::G2P_LANGUAGE_CODES.contains(&c));
    let (result, prefix) = if unknown_text_code {
        ("error", "piper-plus: language_id: unknown-language-code")
    } else {
        (
            case["expect"]["result"].as_str().expect("expect.result"),
            case["expect"]["line_prefix"].as_str().unwrap_or_default(),
        )
    };
    match result {
        "warn" | "pass" => {
            let lid = case["expect"]["lid"].as_i64().expect("expect.lid");
            for quiet in [false, true] {
                let label = format!("{id} text line quiet={quiet}");
                let mut extra = vec!["--no-warmup", "--streaming"];
                if quiet {
                    extra.push("--quiet");
                }
                let output = run_model(&model, &config_path, &extra, Some(stdin.clone()));
                let stderr = String::from_utf8_lossy(&output.stderr);
                assert!(output.status.success(), "{label}: {stderr}");
                assert!(!output.stdout.is_empty(), "{label}: no PCM");
                let feeds = logged_feeds(&stderr);
                assert!(!feeds.is_empty(), "{label}: no feed: {stderr}");
                for feed in &feeds {
                    assert_feed_matches(&label, "lid", feed, &lid_feed(lid));
                }
                let want = usize::from(result == "warn" && !quiet);
                let got = language_warnings(&stderr);
                assert_eq!(got.len(), want, "{label}: warnings {got:?}\n{stderr}");
                assert!(
                    !stderr.contains(piper_plus::voice::NO_LANGUAGE_MAP_WARNING_TARGET),
                    "{label}: the library warning is shown too: {stderr}"
                );
            }
        }
        "error" => {
            let label = format!("{id} text line");
            let output = run_model(
                &model,
                &config_path,
                &["--no-warmup", "--streaming"],
                Some(stdin.clone()),
            );
            assert_error_line(&label, "lid", &output, prefix);
            assert_eq!(output.status.code(), Some(1), "{label}: exit 1");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(logged_feeds(&stderr).is_empty(), "{label}: ran: {stderr}");
            assert!(output.stdout.is_empty(), "{label}: PCM written");
        }
        other => panic!("{id}: unknown expect.result {other:?}"),
    }
}

/// One case of [`jsonl_language_id_cases_every_case`].
fn run_jsonl_language_id_case(case: &Value, fixtures: &Path, tmp: &Path) {
    {
        let id = case["id"].as_str().expect("id");
        let model_name = case["model"].as_str().expect("model");
        let dir = tmp.join(id);
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("model.onnx");
        std::fs::copy(fixtures.join(format!("{model_name}.onnx")), &model).expect("copy model");
        let mut config: Value = serde_json::from_str(
            &std::fs::read_to_string(fixtures.join(format!("{model_name}.onnx.json")))
                .expect("read config"),
        )
        .expect("config json");
        for (key, value) in case["config_patch"].as_object().expect("config_patch") {
            let object = config.as_object_mut().expect("config object");
            if value.is_null() {
                object.remove(key);
            } else {
                object.insert(key.clone(), value.clone());
            }
        }
        let config_path = dir.join("model.onnx.json");
        std::fs::write(&config_path, serde_json::to_string(&config).unwrap()).unwrap();
        let stdin = format!("{}\n", serde_json::to_string(&case["jsonl"]).unwrap());
        let result = case["expect"]["result"].as_str().expect("expect.result");
        match result {
            "warn" | "pass" => {
                let lid = case["expect"]["lid"].as_i64().expect("expect.lid");
                for streaming in [false, true] {
                    for quiet in [false, true] {
                        let label = format!("{id} streaming={streaming} quiet={quiet}");
                        let out = dir.join("out.wav");
                        let _ = std::fs::remove_file(&out);
                        let out_arg = out.display().to_string();
                        let mut extra = vec!["--no-warmup"];
                        if streaming {
                            extra.push("--streaming");
                        } else {
                            extra.extend(["--output-file", out_arg.as_str()]);
                        }
                        if quiet {
                            extra.push("--quiet");
                        }
                        let output = run_model(&model, &config_path, &extra, Some(stdin.clone()));
                        let stderr = String::from_utf8_lossy(&output.stderr);
                        assert!(output.status.success(), "{label}: {stderr}");
                        if streaming {
                            assert!(!output.stdout.is_empty(), "{label}: no PCM");
                        } else {
                            let bytes = std::fs::read(&out).expect("output wav");
                            assert!(bytes.len() > 44 && &bytes[0..4] == b"RIFF", "{label}");
                        }
                        let feeds = logged_feeds(&stderr);
                        assert!(!feeds.is_empty(), "{label}: no feed: {stderr}");
                        for feed in &feeds {
                            assert_feed_matches(&label, "lid", feed, &lid_feed(lid));
                        }
                        let want = usize::from(result == "warn" && !quiet);
                        let got = language_warnings(&stderr);
                        assert_eq!(got.len(), want, "{label}: warnings {got:?}\n{stderr}");
                    }
                }
            }
            "error" => {
                // The line every runtime prints (B-2 D9) and exit 1 (D8).
                let prefix = case["expect"]["line_prefix"]
                    .as_str()
                    .expect("expect.line_prefix");
                let out = dir.join("out.wav");
                let out_arg = out.display().to_string();
                let file_args = ["--no-warmup", "--output-file", out_arg.as_str()];
                let output = run_model(&model, &config_path, &file_args, Some(stdin.clone()));
                assert_error_line(id, "lid", &output, prefix);
                assert_eq!(output.status.code(), Some(1), "{id}: exit 1");
                let stderr = String::from_utf8_lossy(&output.stderr);
                assert!(logged_feeds(&stderr).is_empty(), "{id}: ran: {stderr}");
                assert!(
                    !out.exists(),
                    "{id}: a failed run must not leave the output"
                );

                std::fs::write(&out, b"keep").unwrap();
                let output = run_model(&model, &config_path, &file_args, Some(stdin.clone()));
                assert_error_line(id, "lid", &output, prefix);
                assert_eq!(std::fs::read(&out).unwrap(), b"keep", "{id}: kept");

                let label = format!("--streaming {id}");
                let output = run_model(
                    &model,
                    &config_path,
                    &["--no-warmup", "--streaming"],
                    Some(stdin.clone()),
                );
                assert_error_line(&label, "lid", &output, prefix);
                let stderr = String::from_utf8_lossy(&output.stderr);
                assert!(logged_feeds(&stderr).is_empty(), "{label}: ran: {stderr}");
                assert!(output.stdout.is_empty(), "{label}: PCM written");

                // Without any log, the error is the only stderr line.
                for streaming in [false, true] {
                    let label = format!("{id} streaming={streaming} quiet, no RUST_LOG");
                    let _ = std::fs::remove_file(&out);
                    let mut cmd = cli();
                    cmd.env_remove("RUST_LOG")
                        .args(["--model", model.to_str().unwrap()])
                        .args(["--config", config_path.to_str().unwrap()])
                        .args(["--no-warmup", "--quiet"]);
                    if streaming {
                        cmd.arg("--streaming");
                    } else {
                        cmd.args(["--output-file", out_arg.as_str()]);
                    }
                    let output = cmd
                        .write_stdin(stdin.clone())
                        .output()
                        .expect("run piper-plus-cli");
                    let stderr = String::from_utf8_lossy(&output.stderr);
                    let lines: Vec<&str> = stderr.lines().filter(|l| !l.is_empty()).collect();
                    assert!(!output.status.success(), "{label}: {stderr}");
                    assert_eq!(lines.len(), 1, "{label}: {stderr}");
                    assert!(lines[0].starts_with(prefix), "{label}: {stderr}");
                    assert!(!out.exists(), "{label}: output written");
                    assert!(output.stdout.is_empty(), "{label}: PCM written");
                }
            }
            other => panic!("{id}: unknown expect.result {other:?}"),
        }
    }
}
