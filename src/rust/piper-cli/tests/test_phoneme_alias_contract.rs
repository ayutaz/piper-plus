//! `--phoneme-silence` with an alias key (`docs/spec/phoneme-alias-contract.toml`
//! `[phoneme_silence]`).
//!
//! The test model's config gets the fixture's `phoneme_id_map` and
//! `phoneme_id_aliases` (`tests/fixtures/phoneme_aliases/cases.json`). A
//! `--phoneme-silence` key listed in `phoneme_id_aliases` stops the CLI before
//! the model is loaded: exit 1, one stderr line naming the key and its
//! canonical key, no output file and no PCM. The canonical key itself still
//! synthesizes (skipped without the test model).
//!
//! ```sh
//! cargo test -p piper-plus-cli --test test_phoneme_alias_contract
//! ```

use std::path::{Path, PathBuf};

use assert_cmd::Command;
use serde_json::Value;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .expect("repo root")
        .to_path_buf()
}

fn load_json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("cannot parse {}: {e}", path.display()))
}

/// The test model's config with the fixture's map and aliases, written to
/// `dir`.
fn alias_config(dir: &Path, doc: &Value) -> PathBuf {
    let mut config = load_json(&repo_root().join("test/models/multilingual-test-medium.onnx.json"));
    config["phoneme_id_map"] = doc["phoneme_id_map"].clone();
    config["phoneme_id_aliases"] = doc["phoneme_id_aliases"].clone();
    let path = dir.join("alias.onnx.json");
    std::fs::write(&path, serde_json::to_string(&config).unwrap()).expect("write config");
    path
}

/// Every input mode (`--text` to a file, `--text --streaming`, JSONL
/// `phoneme_ids` on stdin) stops before the model is read: the model here is
/// not an ONNX file, so reading it would be a different error.
#[test]
fn phoneme_silence_alias_key_is_refused_before_model_load() {
    let doc = load_json(&repo_root().join("tests/fixtures/phoneme_aliases/cases.json"));
    let key = ",";
    assert!(
        doc["phoneme_silence_aliases"]
            .as_array()
            .expect("phoneme_silence_aliases")
            .iter()
            .any(|k| k == key),
        "the fixture lists {key:?}"
    );
    let canonical = doc["phoneme_id_aliases"][key]
        .as_str()
        .expect("canonical key");
    let line =
        format!("piper-plus: phoneme-silence: '{key}' is an alias of '{canonical}' in this model");
    let tmp = tempfile::tempdir().expect("tempdir");
    let config = alias_config(tmp.path(), &doc);
    let model = tmp.path().join("not-a-model.onnx");
    std::fs::write(&model, b"not an onnx model").expect("write model");
    let out = tmp.path().join("out.wav");
    let silence = format!("{key}:0.3");
    let base = [
        "--model",
        model.to_str().unwrap(),
        "--config",
        config.to_str().unwrap(),
        "--phoneme-silence",
        &silence,
        "--no-warmup",
    ];
    let text = ["--text", "Hello, world.", "--language", "en"];
    let modes: [(&str, Vec<&str>, Option<&str>); 3] = [
        (
            "--text --output-file",
            [&text[..], &["--output-file", out.to_str().unwrap()]].concat(),
            None,
        ),
        (
            "--text --streaming",
            [&text[..], &["--streaming"]].concat(),
            None,
        ),
        (
            "JSONL phoneme_ids",
            vec!["--output-file", out.to_str().unwrap()],
            Some("{\"phoneme_ids\": [1, 0, 10, 0, 0, 0, 11, 0, 2]}\n"),
        ),
    ];
    for (mode, args, stdin) in modes {
        let mut cmd = Command::cargo_bin("piper-plus-cli").expect("piper-plus-cli binary");
        cmd.env("RUST_LOG", "piper_plus=debug")
            .args(base)
            .args(&args);
        if let Some(stdin) = stdin {
            cmd.write_stdin(stdin);
        }
        let output = cmd.output().expect("run piper-plus-cli");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{mode}: stderr: {stderr}");
        let lines: Vec<&str> = stderr
            .lines()
            .filter(|l| l.starts_with("piper-plus: "))
            .collect();
        assert_eq!(lines, [line.as_str()], "{mode}: stderr: {stderr}");
        assert!(
            !stderr.contains("Error:") && !stderr.contains("Caused by:"),
            "{mode}: stderr: {stderr}"
        );
        assert!(output.stdout.is_empty(), "{mode}: no PCM on stdout");
        assert!(!out.exists(), "{mode}: no output file");
    }
}

/// The canonical key of an alias is still a `--phoneme-silence` key.
#[test]
fn phoneme_silence_canonical_key_synthesizes() {
    let model = repo_root().join("test/models/multilingual-test-medium.onnx");
    if !model.exists() {
        eprintln!("SKIP: test model not found at {}", model.display());
        return;
    }
    let doc = load_json(&repo_root().join("tests/fixtures/phoneme_aliases/cases.json"));
    let canonical = doc["phoneme_id_aliases"][","]
        .as_str()
        .expect("canonical key");
    let tmp = tempfile::tempdir().expect("tempdir");
    let config = alias_config(tmp.path(), &doc);
    let out = tmp.path().join("out.wav");
    Command::cargo_bin("piper-plus-cli")
        .expect("piper-plus-cli binary")
        .args([
            "--model",
            model.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--text",
            "Hello, world.",
            "--language",
            "en",
            "--phoneme-silence",
            &format!("{canonical}:0.1"),
            "--output-file",
            out.to_str().unwrap(),
            "--no-warmup",
        ])
        .assert()
        .success();
    assert!(out.exists(), "the canonical key synthesizes");
}
