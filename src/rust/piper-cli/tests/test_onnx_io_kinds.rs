//! CLI side of the ONNX feed / output rule (`docs/spec/onnx-io-signature.toml`
//! `[runtime_feed]`) on every model kind in
//! `tests/fixtures/onnx_io_kinds/cases.json`.
//!
//! - JSONL `phoneme_ids` on stdin (with and without `--streaming`) gives a
//!   WAV / PCM for every kind; the `fp16-output` kind fails with
//!   `piper-plus: output: wrong-dtype`.
//! - `--speaker-embedding FILE` (`docs/spec/inference-input-contract.toml`
//!   `[speaker_embedding.file]`): only a zero-shot graph (speaker_embedding
//!   without speaker_embedding_mask) takes the values padded / truncated to
//!   192. A graph with a mask gets the file's values as they are, so a
//!   256-value file runs the 256-wide v1.12 voice-cloning kind.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use assert_cmd::Command;
use serde_json::Value;

const WRONG_DTYPE: &str = "piper-plus: output: wrong-dtype";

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
    if !dst.exists() {
        std::fs::copy(&src, &dst).unwrap_or_else(|e| panic!("copy {}: {e}", src.display()));
    }
    dst
}

struct Case {
    name: String,
    model: PathBuf,
    config: PathBuf,
    speaker_embedding_dim: Option<usize>,
    declares_mask: bool,
    language_id: Option<i64>,
    expect_error: bool,
}

fn load_cases() -> (Vec<i64>, Vec<Case>) {
    let root = repo_root();
    let text = std::fs::read_to_string(root.join("tests/fixtures/onnx_io_kinds/cases.json"))
        .expect("read cases.json");
    let doc: Value = serde_json::from_str(&text).expect("cases.json parses");
    let ids = doc["phoneme_ids"]
        .as_array()
        .expect("phoneme_ids")
        .iter()
        .map(|v| v.as_i64().expect("id"))
        .collect();
    let cases = doc["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .map(|c| Case {
            name: c["name"].as_str().unwrap().to_string(),
            model: fixture_copy(&root, c["model"].as_str().unwrap()),
            config: fixture_copy(&root, c["config"].as_str().unwrap()),
            speaker_embedding_dim: c["speaker_embedding_dim"].as_u64().map(|d| d as usize),
            declares_mask: c["inputs"].get("speaker_embedding_mask").is_some(),
            language_id: c["language_id"].as_i64(),
            expect_error: c["expect"] == "error",
        })
        .collect();
    (ids, cases)
}

fn jsonl_line(ids: &[i64], language_id: Option<i64>) -> String {
    let mut line = serde_json::json!({ "phoneme_ids": ids });
    if let Some(lid) = language_id {
        line["language_id"] = lid.into();
    }
    format!("{line}\n")
}

fn write_raw_embedding(dir: &Path, len: usize) -> PathBuf {
    let path = dir.join(format!("emb-{len}.bin"));
    let bytes: Vec<u8> = (0..len)
        .flat_map(|i| (0.01_f32 * (i % 7) as f32).to_le_bytes())
        .collect();
    std::fs::write(&path, bytes).unwrap();
    path
}

fn run_jsonl(case: &Case, line: &str, extra: &[&str], out: &Path) -> std::process::Output {
    cli()
        .args([
            "--model",
            case.model.to_str().unwrap(),
            "--config",
            case.config.to_str().unwrap(),
            "--output-file",
            out.to_str().unwrap(),
        ])
        .args(extra)
        .write_stdin(line.to_string())
        .output()
        .expect("run piper-plus-cli")
}

fn assert_wav_or_wrong_dtype(case: &Case, label: &str, output: &std::process::Output, out: &Path) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    if case.expect_error {
        assert!(
            !output.status.success(),
            "{label} [{}]: expected failure",
            case.name
        );
        // The warmup only warns ("Warmup failed (non-fatal): ..."); the
        // synthesis must fail with the error too.
        assert!(
            stderr
                .lines()
                .any(|l| l.contains(WRONG_DTYPE) && !l.contains("Warmup failed")),
            "{label} [{}]: stderr must carry {WRONG_DTYPE:?} outside the warmup warning: {stderr}",
            case.name
        );
    } else {
        assert!(
            output.status.success(),
            "{label} [{}]: expected success: {stderr}",
            case.name
        );
        let bytes = std::fs::read(out).expect("output wav");
        assert!(bytes.len() > 44, "{label} [{}]: empty WAV", case.name);
        assert_eq!(&bytes[0..4], b"RIFF");
    }
}

/// JSONL `phoneme_ids` without a speaker: sid 0 / lid / zero embedding of the
/// graph width / mask 0, each only when declared (warmup included).
#[test]
fn jsonl_phoneme_ids_every_kind() {
    let (ids, cases) = load_cases();
    let tmp = tempfile::tempdir().unwrap();
    for case in &cases {
        let out = tmp.path().join(format!("{}.wav", case.name));
        let output = run_jsonl(case, &jsonl_line(&ids, case.language_id), &[], &out);
        assert_wav_or_wrong_dtype(case, "jsonl", &output, &out);
    }
}

/// `--streaming` JSONL goes through the same feed and writes raw PCM.
#[test]
fn streaming_jsonl_phoneme_ids_every_kind() {
    let (ids, cases) = load_cases();
    for case in &cases {
        let output = cli()
            .args([
                "--model",
                case.model.to_str().unwrap(),
                "--config",
                case.config.to_str().unwrap(),
                "--streaming",
                "--no-warmup",
            ])
            .write_stdin(jsonl_line(&ids, case.language_id))
            .output()
            .expect("run piper-plus-cli");
        let stderr = String::from_utf8_lossy(&output.stderr);
        if case.expect_error {
            assert!(!output.status.success(), "[{}] expected failure", case.name);
            assert!(stderr.contains(WRONG_DTYPE), "[{}] {stderr}", case.name);
        } else {
            assert!(output.status.success(), "[{}] {stderr}", case.name);
            assert!(!output.stdout.is_empty(), "[{}] no PCM", case.name);
        }
    }
}

/// `--speaker-embedding FILE` whose length is the graph width runs every
/// embedding kind (mask 1, sid 0 where declared).
#[test]
fn speaker_embedding_file_of_the_graph_width_every_embedding_kind() {
    let (ids, cases) = load_cases();
    let tmp = tempfile::tempdir().unwrap();
    let mut ran = 0;
    for case in &cases {
        let Some(dim) = case.speaker_embedding_dim else {
            continue;
        };
        let emb = write_raw_embedding(tmp.path(), dim);
        let out = tmp.path().join(format!("{}-emb.wav", case.name));
        let output = run_jsonl(
            case,
            &jsonl_line(&ids, case.language_id),
            &["--speaker-embedding", emb.to_str().unwrap()],
            &out,
        );
        assert_wav_or_wrong_dtype(case, "--speaker-embedding", &output, &out);
        ran += 1;
    }
    assert!(ran >= 3);
}

/// A zero-shot graph (no mask) takes the file padded / truncated to 192.
#[test]
fn speaker_embedding_file_is_fitted_to_192_for_a_zero_shot_graph() {
    let (ids, cases) = load_cases();
    let tmp = tempfile::tempdir().unwrap();
    let case = cases
        .iter()
        .find(|c| c.speaker_embedding_dim == Some(192) && !c.declares_mask && !c.expect_error)
        .expect("a zero-shot kind");
    for len in [100, 256] {
        let emb = write_raw_embedding(tmp.path(), len);
        let out = tmp.path().join(format!("zs-{len}.wav"));
        let output = run_jsonl(
            case,
            &jsonl_line(&ids, case.language_id),
            &["--speaker-embedding", emb.to_str().unwrap()],
            &out,
        );
        assert_wav_or_wrong_dtype(case, &format!("{len}-value file"), &output, &out);
    }
}

/// A graph with a mask gets the file's values unchanged: a 192-value file
/// for the 256-wide v1.12 voice-cloning kind is not padded and fails in ORT.
#[test]
fn speaker_embedding_file_is_not_fitted_for_a_graph_with_a_mask() {
    let (ids, cases) = load_cases();
    let tmp = tempfile::tempdir().unwrap();
    let case = cases
        .iter()
        .find(|c| c.speaker_embedding_dim == Some(256) && c.declares_mask)
        .expect("the 256-wide voice-cloning kind");
    let emb = write_raw_embedding(tmp.path(), 192);
    let out = tmp.path().join("vc-192.wav");
    let output = run_jsonl(
        case,
        &jsonl_line(&ids, case.language_id),
        &["--speaker-embedding", emb.to_str().unwrap(), "--no-warmup"],
        &out,
    );
    assert!(
        !output.status.success(),
        "[{}] a 192-value file must not be padded to the 256-wide graph",
        case.name
    );
}
