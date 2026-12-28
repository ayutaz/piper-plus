//! Invalid inference input through the CLI
//! (`docs/spec/onnx-io-signature.toml` `[runtime_feed.invalid_input]`,
//! `[runtime_feed.cli]`, `[runtime_feed.jsonl_speaker_embedding]`,
//! `docs/spec/inference-input-contract.toml`, `docs/spec/cli-flag-contract.toml`
//! `[speaker_resolution]`).
//!
//! Every CLI case of `tests/fixtures/onnx_io_kinds/invalid_input_cases.json`
//! whose `applies_to` names `rust` (and whose `not_applies` does not) runs the
//! built `piper-plus-cli` twice: once writing a WAV (`--output-file`) and once
//! with `--streaming` (raw PCM on stdout). The expected outcome is the
//! fixture's, generated from the training-side `piper_train.infer_onnx`:
//!
//! - an error: exit 1, exactly `stderr_error_lines` stderr line starting with
//!   `piper-plus: ` and that line starts with `line_prefix` (or one of
//!   `expect_any.line_prefixes` when `expect_any.runtimes` names `rust`), no
//!   `Error:` / `Caused by:` chain, `[JSONL line N]` in the line when the case
//!   gives `jsonl_line`, no session run when `inference` is false (no
//!   `onnx feed:` debug line, `--no-warmup`), an existing output file left as
//!   it was and no PCM on stdout; with `quiet_stderr_lines`, `--quiet` and no
//!   `RUST_LOG` leave that many stderr lines;
//! - a success: exit 0, audio, and the last `onnx feed:` line holds the
//!   conditioning inputs of `feed`.
//!
//! ```sh
//! cargo test -p piper-plus-cli --test test_invalid_input_cases
//! ```

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use assert_cmd::Command;
use serde_json::Value;

const RUNTIME: &str = "rust";

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .expect("repo root")
        .to_path_buf()
}

fn fixture_dir() -> PathBuf {
    repo_root().join("tests/fixtures/onnx_io_kinds")
}

fn doc() -> &'static Value {
    static DOC: OnceLock<Value> = OnceLock::new();
    DOC.get_or_init(|| {
        let path = fixture_dir().join("invalid_input_cases.json");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        serde_json::from_str(&text).expect("invalid_input_cases.json parses")
    })
}

/// A copy of `<name>.onnx` and `<name>.onnx.json` in a temp directory shared
/// by this test binary: the engine writes its `.opt.onnx` cache next to the
/// model, which must not land in tests/fixtures/.
fn model_copy(name: &str) -> (PathBuf, PathBuf) {
    static DIR: OnceLock<tempfile::TempDir> = OnceLock::new();
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let dir = DIR.get_or_init(|| tempfile::tempdir().expect("temp dir"));
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::new();
    for file in [format!("{name}.onnx"), format!("{name}.onnx.json")] {
        let dst = dir.path().join(&file);
        if !dst.exists() {
            std::fs::copy(fixture_dir().join(&file), &dst)
                .unwrap_or_else(|e| panic!("copy {file}: {e}"));
        }
        out.push(dst);
    }
    (out[0].clone(), out[1].clone())
}

/// Whether a case (CLI or API) is run by this runtime.
fn applies(case: &Value, runtime: &str) -> bool {
    let listed = case["applies_to"]
        .as_array()
        .is_some_and(|a| a.iter().any(|r| r == runtime));
    listed && case["not_applies"].get(runtime).is_none()
}

/// The CLI cases for `rust`.
fn rust_cases() -> Vec<&'static Value> {
    let cases: Vec<&Value> = doc()["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .filter(|c| applies(c, RUNTIME))
        .collect();
    assert!(
        cases.len() >= 60,
        "expected the rust cases, got {}",
        cases.len()
    );
    cases
}

/// `embedding_files`: 192 float32 values, 1/sqrt(192) (`caller`) or
/// -1/sqrt(192) (`alternate`), as `.npy`.
fn write_npy_embedding(path: &Path, which: &str) {
    let width = doc()["embedding_files"]["width"].as_u64().expect("width") as usize;
    let magnitude = (1.0 / (width as f64).sqrt()) as f32;
    let value = match which {
        "caller" => magnitude,
        "alternate" => -magnitude,
        other => panic!("unknown embedding file {other:?}"),
    };
    let header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({width},), }}");
    let pad = 63 - (10 + header.len()) % 64;
    let header = format!("{header}{}\n", " ".repeat(pad));
    let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
    bytes.extend_from_slice(&(header.len() as u16).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    for _ in 0..width {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    std::fs::write(path, bytes).unwrap();
}

/// A reference recording that exists: 0.5 s of 16 kHz mono silence.
fn write_wav(path: &Path) {
    let samples = 8000_u32;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + samples * 2).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&16000_u32.to_le_bytes());
    bytes.extend_from_slice(&32000_u32.to_le_bytes());
    bytes.extend_from_slice(&2_u16.to_le_bytes());
    bytes.extend_from_slice(&16_u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(samples * 2).to_le_bytes());
    bytes.extend(std::iter::repeat_n(0_u8, (samples * 2) as usize));
    std::fs::write(path, bytes).unwrap();
}

/// The arguments (model, config, flags, input) and stdin of a case, with its
/// files written under `dir`.
fn case_args(case: &Value, dir: &Path) -> (Vec<String>, Option<Vec<u8>>) {
    let id = case["id"].as_str().unwrap();
    let flag_names = &doc()["flag_names"];
    let flag = |name: &str| -> String {
        flag_names[name][RUNTIME]
            .as_str()
            .unwrap_or_else(|| panic!("{id}: flag_names.{name}.rust"))
            .to_string()
    };
    let (mut model, mut config) = model_copy(case["model"].as_str().expect("model"));
    let mut config: Option<PathBuf> = Some(std::mem::take(&mut config));
    if let Some(text) = case["config_text"].as_str() {
        let path = dir.join("config.json");
        std::fs::write(&path, text).unwrap();
        config = Some(path);
    }
    if let Some(drop) = case["config_drop"].as_array() {
        let source = config.as_ref().expect("a config to edit");
        let mut data: Value =
            serde_json::from_str(&std::fs::read_to_string(source).unwrap()).unwrap();
        for key in drop {
            data.as_object_mut().unwrap().remove(key.as_str().unwrap());
        }
        let path = dir.join("config.json");
        std::fs::write(&path, serde_json::to_string(&data).unwrap()).unwrap();
        config = Some(path);
    }
    match case["model_file"].as_str() {
        Some("not-onnx") => {
            model = dir.join("model.onnx");
            std::fs::write(&model, b"this file is not an ONNX model\n").unwrap();
        }
        Some("nonexistent") => model = dir.join("none").join("model.onnx"),
        Some(other) => panic!("{id}: unknown model_file {other:?}"),
        None => {}
    }
    match case["config"].as_str() {
        Some("directory") => {
            let path = dir.join("config-dir.json");
            std::fs::create_dir(&path).unwrap();
            config = Some(path);
        }
        Some("nonexistent") => config = Some(dir.join("none").join("config.json")),
        Some("absent") => {
            // The model alone in a directory: no <model>.onnx.json, no
            // config.json and no --config.
            let model_dir = dir.join("model");
            std::fs::create_dir(&model_dir).unwrap();
            let copied = model_dir.join(model.file_name().unwrap());
            std::fs::copy(&model, &copied).unwrap();
            model = copied;
            config = None;
        }
        Some(other) => panic!("{id}: unknown config {other:?}"),
        None => {}
    }

    let mut args = vec!["--model".to_string(), model.display().to_string()];
    if let Some(config) = config {
        args.extend(["--config".to_string(), config.display().to_string()]);
    }
    args.push("--no-warmup".into());
    let flags = &case["flags"];
    if let Some(speaker) = flags.get("speaker") {
        // clap reads a negative value only as `--speaker=-1`.
        args.push(format!("{}={}", flag("speaker"), speaker));
    }
    if let Some(which) = flags.get("speaker_embedding_file") {
        let path = dir.join("embedding.npy");
        write_npy_embedding(&path, which.as_str().unwrap());
        args.extend([flag("speaker_embedding"), path.display().to_string()]);
    }
    if let Some(audio) = flags.get("speaker_audio") {
        let path = dir.join("reference.wav");
        match audio.as_str().unwrap() {
            "file" => write_wav(&path),
            "missing" => {}
            other => panic!("{id}: unknown speaker_audio {other:?}"),
        }
        args.extend([flag("speaker_audio"), path.display().to_string()]);
    }
    if let Some(encoder) = flags.get("speaker_encoder") {
        let path = match encoder.as_str().unwrap() {
            // A file that is there (never loaded: the audio is checked first).
            "exists" => model.clone(),
            "missing" => dir.join("campplus.onnx"),
            other => panic!("{id}: unknown speaker_encoder {other:?}"),
        };
        args.extend([flag("speaker_encoder"), path.display().to_string()]);
    }
    for name in flags.as_object().map(|m| m.keys()).into_iter().flatten() {
        assert!(
            [
                "speaker",
                "speaker_embedding_file",
                "speaker_audio",
                "speaker_encoder"
            ]
            .contains(&name.as_str()),
            "{id}: flag {name} is not handled (applies_to rust?)"
        );
    }

    let stdin = match case["entry"].as_str().expect("entry") {
        "text" => {
            args.extend([
                "--text".to_string(),
                case["text"].as_str().expect("text").to_string(),
                flag("language"),
                case["language"].as_str().expect("language").to_string(),
            ]);
            None
        }
        "jsonl" => Some(match case["stdin_hex"].as_str() {
            Some(hex) => (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                .collect(),
            None => format!("{}\n", case["jsonl_text"].as_str().expect("jsonl_text")).into_bytes(),
        }),
        other => panic!("{id}: unknown entry {other:?}"),
    };
    (args, stdin)
}

fn cli() -> Command {
    let mut cmd =
        Command::cargo_bin("piper-plus-cli").expect("piper-plus-cli binary should be built");
    // The engine logs the values it feeds at debug level (`onnx feed: ...`).
    cmd.env("RUST_LOG", "info,piper_plus::engine=debug")
        .env("NO_COLOR", "1");
    cmd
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

/// `feed` (cases.json form: dtype, shape, fill) against a logged feed; the
/// first difference, if any.
fn feed_mismatch(actual: &Value, expected: &Value) -> Option<String> {
    let as_u64s = |v: &Value| -> Vec<u64> {
        v.as_array()
            .map(|a| a.iter().filter_map(Value::as_u64).collect())
            .unwrap_or_default()
    };
    for name in ["sid", "lid", "speaker_embedding", "speaker_embedding_mask"] {
        match (expected.get(name), actual.get(name)) {
            (None, None) => {}
            (Some(want), None) => return Some(format!("{name} not fed; expected {want}")),
            (None, Some(got)) => return Some(format!("{name} fed ({got}) but not expected")),
            (Some(want), Some(got)) => {
                let want_shape = as_u64s(&want["shape"]);
                if as_u64s(&got["shape"]) != want_shape {
                    return Some(format!(
                        "{name} shape {} (expected {want_shape:?})",
                        got["shape"]
                    ));
                }
                let values = got["values"].as_array().cloned().unwrap_or_default();
                let n: u64 = want_shape.iter().product();
                if values.len() as u64 != n {
                    return Some(format!("{name} has {} values (expected {n})", values.len()));
                }
                let fill = want["fill"].as_f64().expect("fill");
                for (i, v) in values.iter().enumerate() {
                    let v = v.as_f64().unwrap_or(f64::NAN);
                    // A NaN (not a number) is a mismatch too.
                    let close = (v - fill).abs() <= 1e-6;
                    if !close {
                        return Some(format!("{name}[{i}] = {v}, expected {fill}"));
                    }
                }
                if values.iter().all(Value::is_i64) != (want["dtype"] == "int64") {
                    return Some(format!("{name} dtype (expected {})", want["dtype"]));
                }
            }
        }
    }
    None
}

/// The prefixes this runtime may print for an error case.
fn accepted_prefixes(expect: &Value) -> Vec<String> {
    let mut prefixes = vec![
        expect["line_prefix"]
            .as_str()
            .expect("line_prefix")
            .to_string(),
    ];
    let any = &expect["expect_any"];
    if any["runtimes"]
        .as_array()
        .is_some_and(|r| r.iter().any(|r| r == RUNTIME))
    {
        prefixes.extend(
            any["line_prefixes"]
                .as_array()
                .expect("expect_any.line_prefixes")
                .iter()
                .map(|p| p.as_str().unwrap().to_string()),
        );
    }
    prefixes
}

/// Run one case in one mode and return the failures (empty = it holds).
fn check_case(case: &Value, streaming: bool) -> Vec<String> {
    let id = case["id"].as_str().unwrap();
    let label = format!("{id}{}", if streaming { " --streaming" } else { "" });
    let expect = &case["expect"];
    let tmp = tempfile::tempdir().unwrap();
    let (mut args, stdin) = case_args(case, tmp.path());
    let out = tmp.path().join("out.wav");
    let error = expect["exit"] != 0;
    if streaming {
        args.push("--streaming".into());
    } else {
        args.extend(["--output-file".to_string(), out.display().to_string()]);
        if error {
            std::fs::write(&out, b"keep").unwrap();
        }
    }
    let mut cmd = cli();
    cmd.args(&args);
    if let Some(stdin) = &stdin {
        cmd.write_stdin(stdin.clone());
    }
    let output = cmd.output().expect("run piper-plus-cli");
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    let code = output.status.code();
    let mut failures = Vec::new();
    let mut fail =
        |what: String| failures.push(format!("{label}: {what}\n--- stderr ---\n{stderr}"));
    let feeds = logged_feeds(&stderr);

    if !error {
        if code != Some(0) {
            fail(format!("expected exit 0, got {code:?}"));
            return failures;
        }
        if streaming {
            if output.stdout.is_empty() {
                fail("no PCM on stdout".into());
            }
        } else {
            let bytes = std::fs::read(&out).unwrap_or_default();
            if bytes.len() <= 44 || &bytes[0..4] != b"RIFF" {
                fail("no WAV written".into());
            }
        }
        match feeds.last() {
            None => fail("no `onnx feed:` line".into()),
            Some(last) => {
                if let Some(what) = feed_mismatch(last, &expect["feed"]) {
                    fail(what);
                }
            }
        }
        return failures;
    }

    if code != Some(1) {
        fail(format!("expected exit 1, got {code:?}"));
    }
    let coded: Vec<String> = stderr
        .lines()
        .map(strip_ansi)
        .filter(|l| l.starts_with("piper-plus: "))
        .collect();
    let want_lines = expect["stderr_error_lines"].as_u64().unwrap_or(1) as usize;
    let prefixes = accepted_prefixes(expect);
    if coded.len() != want_lines {
        fail(format!(
            "expected {want_lines} `piper-plus: ` line(s), got {}",
            coded.len()
        ));
    } else if !prefixes.iter().any(|p| coded[0].starts_with(p.as_str())) {
        fail(format!("the line must start with one of {prefixes:?}"));
    } else if let Some(n) = expect["jsonl_line"].as_u64() {
        let suffix = format!("[JSONL line {n}]");
        if !coded[0].contains(&suffix) {
            fail(format!("the line must carry {suffix:?}"));
        }
    } else if expect["keypath"].is_string() && case["config_text"].is_string() {
        // B-7 (`[config_file.wrong_dtype]`): the line up to ")" and then the
        // path of the config.json read, nothing else after it.
        let want = format!(
            "{} [{}]",
            expect["line_prefix"].as_str().unwrap(),
            tmp.path().join("config.json").display()
        );
        if coded[0] != want {
            fail(format!("the line must be {want:?}"));
        }
    } else if case["config_text"].is_string()
        && expect["line_prefix"]
            .as_str()
            .is_some_and(|p| p.starts_with("piper-plus: config: invalid-json"))
    {
        // invalid-json names the path inside its "(...)".
        let want = format!(
            "piper-plus: config: invalid-json ({}: ",
            tmp.path().join("config.json").display()
        );
        if !coded[0].starts_with(&want) || !coded[0].ends_with(')') {
            fail(format!(
                "the line must start with {want:?} and end with ')'"
            ));
        }
    }
    if stderr
        .lines()
        .any(|l| l.starts_with("Error:") || l.trim_start().starts_with("Caused by"))
    {
        fail("anyhow chain on stderr".into());
    }
    let inference = expect["inference"].as_bool().unwrap_or(false);
    if inference == feeds.is_empty() {
        fail(format!(
            "inference must {}run ({} `onnx feed:` lines)",
            if inference { "" } else { "not " },
            feeds.len()
        ));
    }
    if streaming {
        if !output.stdout.is_empty() {
            fail(format!("{} bytes of PCM written", output.stdout.len()));
        }
    } else if std::fs::read(&out).ok().as_deref() != Some(b"keep".as_slice()) {
        fail("the existing output file was changed".into());
    }

    if let Some(n) = expect["quiet_stderr_lines"].as_u64() {
        let mut cmd = cli();
        cmd.env_remove("RUST_LOG").args(&args).arg("--quiet");
        if let Some(stdin) = &stdin {
            cmd.write_stdin(stdin.clone());
        }
        let output = cmd.output().expect("run piper-plus-cli");
        let quiet = String::from_utf8_lossy(&output.stderr).to_string();
        let lines = quiet.lines().filter(|l| !l.is_empty()).count();
        if lines as u64 != n {
            failures.push(format!(
                "{label} --quiet: expected {n} stderr line(s), got {lines}\n{quiet}"
            ));
        }
    }

    // B-7: the config line is printed with --quiet too, and is the only one.
    if case["rule"] == "D-B7" && !streaming {
        let mut cmd = cli();
        cmd.env_remove("RUST_LOG").args(&args).arg("--quiet");
        if let Some(stdin) = &stdin {
            cmd.write_stdin(stdin.clone());
        }
        let output = cmd.output().expect("run piper-plus-cli");
        let quiet = String::from_utf8_lossy(&output.stderr).to_string();
        let lines: Vec<&str> = quiet.lines().filter(|l| !l.is_empty()).collect();
        if output.status.code() != Some(1)
            || lines.len() != 1
            || !prefixes.iter().any(|p| lines[0].starts_with(p.as_str()))
        {
            failures.push(format!(
                "{label} --quiet: expected exit 1 and the one config line, got {:?}\n{quiet}",
                output.status.code()
            ));
        }
    }
    failures
}

fn check_all(streaming: bool) {
    let mut failures = Vec::new();
    let cases = rust_cases();
    for case in &cases {
        failures.extend(check_case(case, streaming));
    }
    assert!(
        failures.is_empty(),
        "{} of {} cases failed:\n\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n\n")
    );
}

/// Every rust CLI case, writing a WAV with `--output-file`.
#[test]
fn invalid_input_cases_through_the_cli() {
    check_all(false);
}

/// Every rust CLI case with `--streaming` (raw PCM on stdout): the JSONL
/// lines are read by the streaming reader, `--text` by the sentence stream.
#[test]
fn invalid_input_cases_through_the_streaming_cli() {
    check_all(true);
}
