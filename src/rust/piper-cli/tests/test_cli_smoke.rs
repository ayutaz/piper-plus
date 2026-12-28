//! CLI smoke tests for piper-plus-cli.
//!
//! These tests pin the public CLI surface (flag presence, defaults, exclusivity
//! constraints) so refactors in main.rs don't silently break the contract that
//! Python / Go / C# CLIs are aligned with.

use assert_cmd::Command;
use predicates::prelude::*;
use std::path::PathBuf;

fn cli() -> Command {
    Command::cargo_bin("piper-plus-cli").expect("piper-plus-cli binary should be built")
}

/// 6 runtime parity gate と同じ canonical fixture を inline で持つ。
/// `tests/fixtures/audio-corpus/parity/phoneme_ids.jsonl` と byte-for-byte
/// 一致させ、 fixture が更新されたら本テストも更新するよう pin する。
const CANONICAL_JSONL: &str =
    r#"{"phoneme_ids": [1, 10, 0, 11, 0, 12, 0, 13, 0, 14, 0, 2], "language_id": 0}"#;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn test_model_path() -> PathBuf {
    repo_root()
        .join("test")
        .join("models")
        .join("multilingual-test-medium.onnx")
}

fn test_config_path() -> PathBuf {
    repo_root()
        .join("test")
        .join("models")
        .join("multilingual-test-medium.onnx.json")
}

#[test]
fn shows_help() {
    cli()
        .arg("--help")
        .assert()
        .success()
        .stdout(predicate::str::contains("Usage"))
        .stdout(predicate::str::contains("Piper-Plus TTS inference"));
}

#[test]
fn shows_version() {
    cli().arg("--version").assert().success();
}

#[test]
fn rejects_invalid_flag() {
    cli().arg("--definitely-not-a-real-flag").assert().failure();
}

#[test]
fn help_advertises_model_flag() {
    cli()
        .arg("--help")
        .assert()
        .success()
        .stdout(predicate::str::contains("--model"));
}

#[test]
fn help_advertises_text_flag() {
    cli()
        .arg("--help")
        .assert()
        .success()
        .stdout(predicate::str::contains("--text"));
}

#[test]
fn help_advertises_language_flag() {
    cli()
        .arg("--help")
        .assert()
        .success()
        .stdout(predicate::str::contains("--language"));
}

#[test]
fn help_advertises_voice_cloning_flags() {
    let out = cli().arg("--help").assert().success();
    out.stdout(
        predicate::str::contains("--reference-audio")
            .and(predicate::str::contains("--speaker-embedding"))
            .and(predicate::str::contains("--speaker-encoder-model")),
    );
}

#[test]
fn help_advertises_streaming_and_timing_flags() {
    let out = cli().arg("--help").assert().success();
    out.stdout(predicate::str::contains("--stream").and(predicate::str::contains("--timing")));
}

#[test]
fn help_advertises_list_devices_and_list_models() {
    let out = cli().arg("--help").assert().success();
    out.stdout(
        predicate::str::contains("--list-devices").and(predicate::str::contains("--list-models")),
    );
}

#[test]
fn help_advertises_default_noise_scale() {
    cli()
        .arg("--help")
        .assert()
        .success()
        .stdout(predicate::str::contains("0.4"));
}

#[test]
fn help_advertises_length_and_noise_w_flags() {
    let out = cli().arg("--help").assert().success();
    out.stdout(
        predicate::str::contains("--length-scale").and(predicate::str::contains("--noise-w")),
    );
}

#[test]
fn list_devices_runs_without_model() {
    cli().arg("--list-devices").assert().success();
}

#[test]
fn invalid_phoneme_silence_format_fails() {
    cli()
        .args([
            "--phoneme-silence",
            "missing-seconds",
            "--text",
            "test",
            "--model",
            "/nonexistent/model.onnx",
        ])
        .assert()
        .failure();
}

#[test]
fn rejects_phoneme_silence_with_timing_before_model_load() {
    cli()
        .args(["--phoneme-silence", "_ 0.1", "--timing", "json"])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "--phoneme-silence cannot be combined with --timing",
        ));
}

// ---------------------------------------------------------------------------
// JSONL phoneme_ids 入力経路の contract test (PR #511 Phase 2 で 6 runtime
// parity gate に Rust を組み込んだ際、 Rust 単独の E2E test が欠落していた
// ことが cross-runtime 監査で判明したため追加)。
//
// 軽量な構造 contract は `cargo test` 既定で実行 (ORT 不要)。
// 重い E2E は `#[ignore]` で gate し、 `cargo test -- --ignored` 又は
// runtime-parity-deep workflow の dump-rust step で実行する。
// ---------------------------------------------------------------------------

/// JSONL stdin pipeline は `--text` 不在 + stdin pipe で自動検出される
/// (main.rs:714 の else 分岐)。 CLI argv parser が `--text` を必須化して
/// いると Phase 2 で追加した phoneme_ids 経路が silently 死ぬため、
/// argv level で reject されないことを ORT を起動せずに pin する。
/// 失敗位置はモデルロード時点 (Failed to load ONNX model) であるべき。
#[test]
fn jsonl_stdin_without_text_flag_passes_argv_validation() {
    cli()
        .args([
            "--model",
            "/nonexistent/model.onnx",
            "--config",
            "/nonexistent/config.json",
            "--output-file",
            "/tmp/should-never-be-written.wav",
            "--no-warmup",
        ])
        .write_stdin(CANONICAL_JSONL.to_string() + "\n")
        .assert()
        .failure()
        .stderr(predicate::str::contains("Failed to load ONNX model").or(
            // 環境によって anyhow context が異なる文言で先頭に来ることがあるため、
            // model path 自体が error chain に含まれることを weaker invariant として
            // 受け入れる。 重要なのは argv parse error ではないこと。
            predicate::str::contains("/nonexistent/model.onnx"),
        ));
}

/// JSONL phoneme_ids → WAV ファイル出力 E2E (model 必要、 ORT 起動)。
/// canonical fixture を stdin に流し、 `--output-file` で指定した path
/// に RIFF/WAVE header を持つ非空 WAV が書かれることを assert。
#[test]
#[ignore = "requires test model + ORT runtime; runs via `cargo test -- --ignored` or runtime-parity-deep workflow"]
fn jsonl_phoneme_ids_writes_valid_wav_file() {
    let model = test_model_path();
    if !model.exists() {
        eprintln!("SKIP: test model not found at {:?}", model);
        return;
    }
    let tmp = tempfile::tempdir().expect("tempdir");
    let out = tmp.path().join("out.wav");
    cli()
        .args([
            "--model",
            model.to_str().unwrap(),
            "--config",
            test_config_path().to_str().unwrap(),
            "--output-file",
            out.to_str().unwrap(),
            "--no-warmup",
        ])
        .write_stdin(CANONICAL_JSONL.to_string() + "\n")
        .assert()
        .success();
    let bytes = std::fs::read(&out).expect("output wav should exist");
    assert!(bytes.len() > 44, "WAV must have payload beyond header");
    assert_eq!(&bytes[0..4], b"RIFF", "first 4 bytes must be RIFF magic");
    assert_eq!(&bytes[8..12], b"WAVE", "bytes 8..12 must be WAVE");
}

/// JSONL entry の `output_file` field は CLI `--output-file` flag より
/// 優先する (main.rs:768-774 の precedence)。 これは Python/Go/C#/C++ の
/// per-line override contract と対称。
#[test]
#[ignore = "requires test model + ORT runtime; runs via `cargo test -- --ignored` or runtime-parity-deep workflow"]
fn jsonl_per_line_output_file_overrides_cli_flag() {
    let model = test_model_path();
    if !model.exists() {
        eprintln!("SKIP: test model not found at {:?}", model);
        return;
    }
    let tmp = tempfile::tempdir().expect("tempdir");
    let cli_out = tmp.path().join("cli-default.wav");
    let line_out = tmp.path().join("per-line.wav");
    // Rust CLI の per-line override は `--output-dir` mode で動くため、
    // dir + utterance.output_file の combination で test する。
    let jsonl = format!(
        r#"{{"phoneme_ids": [1, 10, 0, 11, 0, 12, 0, 13, 0, 14, 0, 2], "language_id": 0, "output_file": "{}"}}"#,
        line_out.file_name().unwrap().to_str().unwrap()
    );
    cli()
        .args([
            "--model",
            model.to_str().unwrap(),
            "--config",
            test_config_path().to_str().unwrap(),
            "--output-dir",
            tmp.path().to_str().unwrap(),
            "--output-file",
            cli_out.to_str().unwrap(),
            "--no-warmup",
        ])
        .write_stdin(jsonl + "\n")
        .assert()
        .success();
    assert!(line_out.exists(), "per-line output_file must be honoured");
}

/// JSONL `prosody_features` の 3 形式 (オブジェクト / 配列 / null 混在) が同じ
/// 音声になり、韻律なしの同じ phoneme_ids とは違う音声になること (Issue #1086)。
/// fixture: `tests/fixtures/audio-corpus/parity/prosody_phoneme_ids.jsonl`。
/// noise 0 / length 1 で決定的に合成し、WAV を byte 比較する。
#[test]
#[ignore = "requires test model + ORT runtime; runs via `cargo test -- --ignored` or runtime-parity-deep workflow"]
fn jsonl_prosody_forms_write_identical_audio() {
    let model = test_model_path();
    if !model.exists() {
        eprintln!("SKIP: test model not found at {:?}", model);
        return;
    }
    let fixture = repo_root()
        .join("tests")
        .join("fixtures")
        .join("audio-corpus")
        .join("parity")
        .join("prosody_phoneme_ids.jsonl");
    let jsonl = std::fs::read_to_string(&fixture).expect("prosody fixture should exist");
    assert_eq!(jsonl.lines().filter(|l| !l.trim().is_empty()).count(), 3);

    let run = |stdin: String, dir: &std::path::Path| {
        cli()
            .args([
                "--model",
                model.to_str().unwrap(),
                "--config",
                test_config_path().to_str().unwrap(),
                "--output-dir",
                dir.to_str().unwrap(),
                "--noise-scale",
                "0",
                "--noise-w",
                "0",
                "--length-scale",
                "1",
                "--no-warmup",
            ])
            .write_stdin(stdin)
            .assert()
            .success();
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let with_dir = tmp.path().join("with");
    let without_dir = tmp.path().join("without");
    std::fs::create_dir_all(&with_dir).unwrap();
    std::fs::create_dir_all(&without_dir).unwrap();

    run(jsonl, &with_dir);
    let read = |p: std::path::PathBuf| {
        std::fs::read(&p).unwrap_or_else(|e| panic!("{} should exist: {e}", p.display()))
    };
    let object_form = read(with_dir.join("1.wav"));
    let array_form = read(with_dir.join("2.wav"));
    let mixed_form = read(with_dir.join("3.wav"));
    assert!(
        object_form.len() > 44,
        "WAV must have payload beyond header"
    );
    assert!(
        object_form == array_form,
        "object form and array form must write identical audio"
    );
    assert!(
        object_form == mixed_form,
        "object form and mixed (with null) form must write identical audio"
    );

    run(CANONICAL_JSONL.to_string() + "\n", &without_dir);
    let no_prosody = read(without_dir.join("1.wav"));
    assert!(
        object_form != no_prosody,
        "prosody_features must change the audio of the same phoneme_ids"
    );
}

/// JSONL `prosody_features` の長さが phoneme_ids と違う行は、契約の code を
/// 含むメッセージで失敗すること (モデル読み込み後、推論の前)。
#[test]
#[ignore = "requires test model + ORT runtime; runs via `cargo test -- --ignored` or runtime-parity-deep workflow"]
fn jsonl_prosody_length_mismatch_fails_with_contract_code() {
    let model = test_model_path();
    if !model.exists() {
        eprintln!("SKIP: test model not found at {:?}", model);
        return;
    }
    let tmp = tempfile::tempdir().expect("tempdir");
    let line = r#"{"phoneme_ids": [1, 10, 0, 2], "language_id": 0, "prosody_features": [[0, 0, 0], [0, 1, 5], null]}"#;
    cli()
        .args([
            "--model",
            model.to_str().unwrap(),
            "--config",
            test_config_path().to_str().unwrap(),
            "--output-dir",
            tmp.path().to_str().unwrap(),
            "--no-warmup",
        ])
        .write_stdin(line.to_string() + "\n")
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "piper-plus: prosody_features: wrong-shape-time-dim",
        ));
}

/// `--speaker` と `--speaker-embedding` / `--reference-audio` は併用できる
/// (`docs/spec/cli-flag-contract.toml` `[speaker_resolution]`
/// speaker_with_embedding、B-2 D4)。フラグの規則で拒まず、ここでは無い
/// モデルの `piper-plus: model: missing` まで進む。両方を渡すことは
/// `test_invalid_input_cases.rs` (case sid-flag-with-embedding) が確かめる。
#[test]
fn speaker_id_with_an_embedding_flag_is_not_refused() {
    for extra in [
        &["--speaker-embedding", "/nonexistent/embedding.bin"][..],
        &[
            "--reference-audio",
            "/nonexistent/ref.wav",
            "--speaker-encoder-model",
            "/nonexistent/encoder.onnx",
        ][..],
    ] {
        cli()
            .args(["--speaker", "0"])
            .args(extra)
            .args(["--text", "test", "--model", "/nonexistent/model.onnx"])
            .assert()
            .failure()
            .stderr(
                predicate::str::starts_with("piper-plus: model: missing")
                    .and(predicate::str::contains("mutually exclusive").not()),
            );
    }
}

// ---------------------------------------------------------------------------
// 利用案内 (model notice、docs/reference/model-resolution.md §9)
// ---------------------------------------------------------------------------

const NOTICE_HEAD: &str =
    "[piper-plus] つくよみちゃんモデルの利用条件 / Terms for the Tsukuyomi-chan model";
const NOTICE_FOOTER: &str = "(この表示は PIPER_PLUS_DISABLE_MODEL_NOTICE=1 で消せます / Set PIPER_PLUS_DISABLE_MODEL_NOTICE=1 to hide this notice.)";

/// 偽のモデルファイルを置き、 config が無いため解決後に失敗する呼び出しを作る
/// (ネットワークも実モデルも使わずに案内の表示箇所まで到達させる)。
fn notice_cmd(model_file_name: &str, tmp: &tempfile::TempDir) -> Command {
    let model = tmp.path().join(model_file_name);
    std::fs::write(&model, b"not a real onnx model").unwrap();
    let mut cmd = cli();
    cmd.env_remove("PIPER_PLUS_DISABLE_MODEL_NOTICE")
        .env_remove("PIPER_PLUS_DEFAULT_CONFIG")
        .env_remove("PIPER_PLUS_MODEL_DIR")
        .args(["--text", "test", "--model", model.to_str().unwrap()]);
    cmd
}

#[test]
fn tsukuyomi_model_prints_notice_to_stderr_once() {
    let tmp = tempfile::tempdir().unwrap();
    let output = notice_cmd("tsukuyomi.onnx", &tmp)
        .assert()
        .failure()
        .stderr(predicate::str::contains(NOTICE_HEAD))
        .stderr(predicate::str::contains(
            "Credit 'Piper Plus:つくよみちゃん' is required when you use the generated audio.",
        ))
        .stderr(predicate::str::contains(NOTICE_FOOTER))
        .stdout(predicate::str::contains("つくよみ").not())
        .get_output()
        .clone();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(stderr.matches(NOTICE_HEAD).count(), 1, "stderr: {stderr}");
    assert_eq!(stderr.matches(NOTICE_FOOTER).count(), 1, "stderr: {stderr}");
}

#[test]
fn tsukuyomi_notice_is_not_hidden_by_quiet() {
    let tmp = tempfile::tempdir().unwrap();
    notice_cmd("tsukuyomi-chan-6lang-fp16.onnx", &tmp)
        .arg("--quiet")
        .assert()
        .failure()
        .stderr(predicate::str::contains(NOTICE_HEAD));
}

#[test]
fn tsukuyomi_notice_hidden_by_env() {
    for value in ["1", " TRUE ", "yes"] {
        let tmp = tempfile::tempdir().unwrap();
        notice_cmd("tsukuyomi.onnx", &tmp)
            .env("PIPER_PLUS_DISABLE_MODEL_NOTICE", value)
            .assert()
            .failure()
            .stderr(predicate::str::contains(NOTICE_HEAD).not())
            .stderr(predicate::str::contains(NOTICE_FOOTER).not());
    }
}

#[test]
fn tsukuyomi_notice_not_hidden_by_env_zero() {
    let tmp = tempfile::tempdir().unwrap();
    notice_cmd("tsukuyomi.onnx", &tmp)
        .env("PIPER_PLUS_DISABLE_MODEL_NOTICE", "0")
        .assert()
        .failure()
        .stderr(predicate::str::contains(NOTICE_HEAD));
}

#[test]
fn other_model_prints_no_notice() {
    let tmp = tempfile::tempdir().unwrap();
    notice_cmd("css10-ja-6lang-fp16.onnx", &tmp)
        .assert()
        .failure()
        .stderr(predicate::str::contains(NOTICE_HEAD).not())
        .stderr(predicate::str::contains(NOTICE_FOOTER).not());
}

// ---------------------------------------------------------------------------
// Scale acceptance ranges (Issue #1084 item 8). Spec:
// `docs/spec/inference-input-contract.toml` `[scales]`. The CLI rejects
// out-of-range `--noise-scale` / `--length-scale` / `--noise-w` right after
// parsing, before the model is resolved, so these run without ORT: a valid
// value gets as far as the (missing) model, an invalid one stops at the
// range check with `piper-plus: scales: <code>`.
// ---------------------------------------------------------------------------

const SCALE_RANGE_FIXTURE: &str = "tests/fixtures/phoneme_input/scale_range_cases.json";
const MISSING_MODEL: &str = "/nonexistent/model.onnx";

fn scale_cmd(flags: &[(&str, String)]) -> Command {
    let mut cmd = cli();
    cmd.args([
        "--model",
        MISSING_MODEL,
        "--config",
        "/nonexistent/config.json",
        "--output-file",
        "/tmp/should-never-be-written.wav",
        "--no-warmup",
    ]);
    for (flag, value) in flags {
        cmd.arg(format!("{flag}={value}"));
    }
    cmd.write_stdin(CANONICAL_JSONL.to_string() + "\n");
    cmd
}

fn scale_flag(scale: &str) -> &'static str {
    match scale {
        "noise_scale" => "--noise-scale",
        "length_scale" => "--length-scale",
        "noise_w" => "--noise-w",
        other => panic!("unknown scale {other:?}"),
    }
}

#[test]
fn scale_flags_follow_the_range_fixture() {
    let path = repo_root().join(SCALE_RANGE_FIXTURE);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read fixture {}: {e}", path.display()));
    let fixture: serde_json::Value = serde_json::from_str(&text).expect("fixture is valid JSON");
    let cases = fixture["cases"].as_array().expect("cases is an array");
    assert!(!cases.is_empty());
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let scale = case["scale"].as_str().unwrap();
        // The other two scales stay at the fixture defaults.
        let flags: Vec<(&str, String)> = ["noise_scale", "length_scale", "noise_w"]
            .iter()
            .map(|key| {
                let value = if *key == scale {
                    &case["value"]
                } else {
                    &fixture["defaults"][*key]
                };
                (scale_flag(key), value.as_f64().unwrap().to_string())
            })
            .collect();
        let assert = scale_cmd(&flags).assert().failure();
        let stderr = String::from_utf8_lossy(&assert.get_output().stderr).into_owned();
        if case["valid"].as_bool().unwrap() {
            assert!(
                !stderr.contains("piper-plus: scales:") && stderr.contains(MISSING_MODEL),
                "{name}: a valid scale must pass the range check and reach the model: {stderr}"
            );
        } else {
            let code = case["error_code"].as_str().unwrap();
            assert!(
                stderr.contains(&format!("piper-plus: scales: {code}")),
                "{name}: stderr lacks \"piper-plus: scales: {code}\": {stderr}"
            );
            assert!(
                !stderr.contains(MISSING_MODEL),
                "{name}: the range check must run before the model is resolved: {stderr}"
            );
        }
    }
}

#[test]
fn scale_flags_reject_nan_and_infinity() {
    for (flag, value, code) in [
        ("--noise-scale", "NaN", "noise-scale-out-of-range"),
        ("--length-scale", "NaN", "length-scale-out-of-range"),
        ("--noise-w", "inf", "noise-w-out-of-range"),
    ] {
        scale_cmd(&[(flag, value.to_string())])
            .assert()
            .failure()
            .stderr(predicate::str::contains(format!(
                "piper-plus: scales: {code}"
            )));
    }
}

/// `--streaming` (#1089) reads the same flags and stops at the same check,
/// before the model is resolved and before any PCM reaches stdout.
#[test]
fn streaming_scale_flags_are_checked_before_the_model() {
    for (flag, value, code) in [
        ("--noise-scale", "-0.1", "noise-scale-out-of-range"),
        ("--length-scale", "0", "length-scale-out-of-range"),
        ("--noise-w", "5.01", "noise-w-out-of-range"),
    ] {
        let assert = cli()
            .args([
                "--model",
                MISSING_MODEL,
                "--config",
                "/nonexistent/config.json",
                "--no-warmup",
                "--streaming",
                "--text",
                "Hello. World.",
            ])
            .arg(format!("{flag}={value}"))
            .assert()
            .failure()
            .stdout(predicate::str::is_empty());
        let stderr = String::from_utf8_lossy(&assert.get_output().stderr).into_owned();
        assert!(
            stderr.contains(&format!("piper-plus: scales: {code}")),
            "{flag}={value}: stderr lacks \"piper-plus: scales: {code}\": {stderr}"
        );
        assert!(
            !stderr.contains(MISSING_MODEL),
            "{flag}={value}: the range check must run before the model is resolved: {stderr}"
        );
    }
}

// ---------------------------------------------------------------------------
// Flags shared with the other CLIs (docs/spec/cli-flag-contract.toml,
// Issues #1084 / #1090): `--output-timing FILE` + `--timing-format`, and
// `--json-input`. `--timing FORMAT` stays as a deprecated alias.
// ---------------------------------------------------------------------------

#[test]
fn help_advertises_contract_timing_and_input_flags() {
    cli().arg("--help").assert().success().stdout(
        predicate::str::contains("--output-timing <PATH>")
            .and(predicate::str::contains("--timing-format <FORMAT>"))
            .and(predicate::str::contains("--json-input"))
            .and(predicate::str::contains("--timing <FORMAT>")),
    );
}

#[test]
fn rejects_phoneme_silence_with_output_timing_before_model_load() {
    cli()
        .args(["--phoneme-silence", "_:0.1", "--output-timing", "t.json"])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "--phoneme-silence cannot be combined with --output-timing",
        ));
}

#[test]
fn rejects_unknown_timing_format() {
    cli()
        .args([
            "--output-timing",
            "t.xml",
            "--timing-format",
            "xml",
            "--text",
            "test",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("invalid value 'xml'"));
}

#[test]
fn rejects_timing_together_with_output_timing() {
    cli()
        .args([
            "--timing",
            "json",
            "--output-timing",
            "t.json",
            "--text",
            "test",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("cannot be used with"));
}

/// Rust writes timing only for one `--text` synthesis; the other input modes
/// must say so before the model is loaded instead of ignoring the flag.
#[test]
fn rejects_output_timing_outside_text_mode_before_model_load() {
    let cases: [&[&str]; 3] = [
        &["--model", "/nonexistent/model.onnx"],
        &["--model", "/nonexistent/model.onnx", "--batch", "lines.txt"],
        &[
            "--model",
            "/nonexistent/model.onnx",
            "--text",
            "test",
            "--stream",
        ],
    ];
    for args in cases {
        let streaming = args.contains(&"--stream");
        let expected = if streaming {
            // --streaming refuses --output-timing under the shared wording.
            "--streaming cannot be combined with --output-timing"
        } else {
            "--output-timing is only supported with --text"
        };
        let mut cmd = cli();
        cmd.args(args).args(["--output-timing", "t.json"]);
        if !streaming {
            cmd.args(["--output-dir", "out"]);
        }
        cmd.write_stdin(CANONICAL_JSONL.to_string() + "\n")
            .assert()
            .failure()
            .stderr(predicate::str::contains(expected));
    }
}

/// `--json-input` is accepted and changes nothing: Rust reads stdin as JSONL
/// whenever neither `--text` nor `--batch` is given.
#[test]
fn json_input_flag_passes_argv_validation() {
    cli()
        .args([
            "--model",
            "/nonexistent/model.onnx",
            "--config",
            "/nonexistent/config.json",
            "--output-file",
            "/tmp/should-never-be-written.wav",
            "--no-warmup",
            "--json-input",
        ])
        .write_stdin(CANONICAL_JSONL.to_string() + "\n")
        .assert()
        .failure()
        .stderr(
            predicate::str::contains("Failed to load ONNX model")
                .or(predicate::str::contains("/nonexistent/model.onnx")),
        );
}

#[test]
#[ignore = "requires test model + ORT runtime; runs via `cargo test -- --ignored` or runtime-parity-deep workflow"]
fn json_input_flag_writes_the_same_wav_as_plain_stdin() {
    let model = test_model_path();
    if !model.exists() {
        eprintln!("SKIP: test model not found at {:?}", model);
        return;
    }
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut outputs = Vec::new();
    for (name, extra) in [("plain.wav", None), ("flag.wav", Some("--json-input"))] {
        let out = tmp.path().join(name);
        let mut cmd = cli();
        cmd.args([
            "--model",
            model.to_str().unwrap(),
            "--config",
            test_config_path().to_str().unwrap(),
            "--output-file",
            out.to_str().unwrap(),
            "--no-warmup",
            "--noise-scale",
            "0",
            "--noise-w",
            "0",
        ]);
        if let Some(flag) = extra {
            cmd.arg(flag);
        }
        cmd.write_stdin(CANONICAL_JSONL.to_string() + "\n")
            .assert()
            .success();
        outputs.push(std::fs::read(&out).expect("output wav should exist"));
    }
    assert!(outputs[0].len() > 44);
    assert_eq!(
        outputs[0], outputs[1],
        "--json-input must not change the audio"
    );
}

/// `--output-timing FILE` writes the timing in the `--timing-format`, the
/// way the Go / C# / C++ CLIs do.
#[test]
#[ignore = "requires test model + ORT runtime; runs via `cargo test -- --ignored` or runtime-parity-deep workflow"]
fn output_timing_writes_the_timing_file() {
    let model = test_model_path();
    if !model.exists() {
        eprintln!("SKIP: test model not found at {:?}", model);
        return;
    }
    let tmp = tempfile::tempdir().expect("tempdir");
    for (format, extension) in [(None, "json"), (Some("tsv"), "tsv"), (Some("srt"), "srt")] {
        let wav = tmp.path().join(format!("out-{extension}.wav"));
        let timing = tmp.path().join(format!("timing.{extension}"));
        let mut cmd = cli();
        cmd.args([
            "--model",
            model.to_str().unwrap(),
            "--config",
            test_config_path().to_str().unwrap(),
            "--output-file",
            wav.to_str().unwrap(),
            "--no-warmup",
            "--text",
            "こんにちは",
            "--output-timing",
            timing.to_str().unwrap(),
        ]);
        if let Some(format) = format {
            cmd.args(["--timing-format", format]);
        }
        cmd.assert().success();

        let text = std::fs::read_to_string(&timing).expect("timing file should exist");
        match extension {
            "json" => {
                assert!(text.ends_with("}\n"), "JSON ends with a newline: {text:?}");
                let value: serde_json::Value = serde_json::from_str(&text).unwrap();
                let phonemes = value["phonemes"].as_array().expect("phonemes array");
                assert!(!phonemes.is_empty());
                assert!(phonemes[0]["phoneme"].is_string());
                assert_eq!(value["sample_rate"], 22050);
                assert!(value["total_duration_ms"].as_f64().unwrap() > 0.0);
            }
            "tsv" => assert!(text.starts_with("start_ms\tend_ms\tduration_ms\tphoneme\n")),
            _ => assert!(text.starts_with("1\n00:00:") && text.contains(" --> ")),
        }
    }
}

// ---------------------------------------------------------------------------
// config.json interpretation through the CLI (Issues #1071 / #1082).
// Rules and cases: tests/fixtures/config/config_interpretation_cases.json
// (piper-core/tests/test_config_interpretation.rs runs every case).
// ---------------------------------------------------------------------------

/// Write `test/models/<name>.onnx.json` edited by `edit` to `dir/config.json`.
fn edited_config(
    name: &str,
    dir: &std::path::Path,
    edit: impl FnOnce(&mut serde_json::Value),
) -> PathBuf {
    let source = repo_root()
        .join("test")
        .join("models")
        .join(format!("{name}.onnx.json"));
    let mut json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(source).unwrap()).unwrap();
    edit(&mut json);
    let path = dir.join("config.json");
    std::fs::write(&path, json.to_string()).unwrap();
    path
}

/// Copy a test model into `dir` so its optimized-model cache stays private.
fn isolated_model(name: &str, dir: &std::path::Path) -> Option<PathBuf> {
    let source = repo_root()
        .join("test")
        .join("models")
        .join(format!("{name}.onnx"));
    if !source.is_file() {
        return None;
    }
    let copy = dir.join("model.onnx");
    std::fs::copy(source, &copy).unwrap();
    Some(copy)
}

fn run_jsonl(
    model: &std::path::Path,
    config: &std::path::Path,
    out: &std::path::Path,
    flags: &[&str],
) -> Vec<u8> {
    cli()
        .args([
            "--model",
            model.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--output-file",
            out.to_str().unwrap(),
            "--sentence-silence",
            "0",
            "--no-warmup",
        ])
        .args(flags)
        .write_stdin(CANONICAL_JSONL.to_string() + "\n")
        .assert()
        .success();
    std::fs::read(out).expect("output wav")
}

/// With no `--noise-scale` / `--length-scale` / `--noise-w`, the CLI takes the
/// scales from the config's `inference` section (zs-v1 style config): the
/// audio equals the one made with the same values as explicit flags. Noise 0
/// keeps ORT deterministic; `length_scale` 2.0 is audible in the length.
#[test]
fn cli_without_scale_flags_uses_config_inference_section() {
    let tmp = tempfile::tempdir().unwrap();
    let Some(model) = isolated_model("multilingual-test-medium", tmp.path()) else {
        eprintln!("SKIP: test model not found");
        return;
    };
    let cfg_dir = tmp.path().join("cfg");
    std::fs::create_dir_all(&cfg_dir).unwrap();
    let config = edited_config("multilingual-test-medium", &cfg_dir, |c| {
        c["inference"] =
            serde_json::json!({"noise_scale": 0.0, "length_scale": 2.0, "noise_w": 0.0});
    });

    let implicit = run_jsonl(&model, &config, &tmp.path().join("implicit.wav"), &[]);
    let explicit = run_jsonl(
        &model,
        &test_config_path(),
        &tmp.path().join("explicit.wav"),
        &[
            "--noise-scale",
            "0",
            "--length-scale",
            "2.0",
            "--noise-w",
            "0",
        ],
    );
    assert!(
        implicit == explicit,
        "unset flags must take noise_scale 0 / length_scale 2.0 / noise_w 0 from config.json"
    );

    // An explicit flag wins over the config, even when it equals the fallback.
    let short = run_jsonl(
        &model,
        &config,
        &tmp.path().join("short.wav"),
        &["--length-scale", "1.0"],
    );
    assert!(
        short.len() < implicit.len(),
        "--length-scale 1.0 must win over the config's 2.0 ({} vs {})",
        short.len(),
        implicit.len()
    );
}

/// `phoneme_type: espeak` fails while the config is read, before any
/// synthesis, with the contract code.
#[test]
fn cli_rejects_unsupported_phoneme_type() {
    let tmp = tempfile::tempdir().unwrap();
    let Some(model) = isolated_model("multilingual-test-medium", tmp.path()) else {
        eprintln!("SKIP: test model not found");
        return;
    };
    let config = edited_config("multilingual-test-medium", tmp.path(), |c| {
        c["phoneme_type"] = serde_json::json!("espeak");
    });
    cli()
        .args([
            "--model",
            model.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--output-file",
            tmp.path().join("out.wav").to_str().unwrap(),
            "--no-warmup",
        ])
        .write_stdin(CANONICAL_JSONL.to_string() + "\n")
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "piper-plus: config: unsupported-phoneme-type",
        ));
}

/// A config `speaker_embedding_dim` that disagrees with the model's static
/// `speaker_embedding` width (192 in `zero-shot-test.onnx`) fails the load.
#[test]
fn cli_rejects_config_dim_mismatch_at_load() {
    let tmp = tempfile::tempdir().unwrap();
    let Some(model) = isolated_model("zero-shot-test", tmp.path()) else {
        eprintln!("SKIP: zero-shot test model not found");
        return;
    };
    let config = edited_config("zero-shot-test", tmp.path(), |c| {
        c["speaker_embedding_dim"] = serde_json::json!(256);
    });
    cli()
        .args([
            "--model",
            model.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--output-file",
            tmp.path().join("out.wav").to_str().unwrap(),
            "--no-warmup",
        ])
        .write_stdin("{\"phoneme_ids\": [1, 8, 8, 8, 8, 8, 2]}\n")
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "piper-plus: speaker_embedding: config-dim-mismatch",
        ));
}

/// `--speaker-embedding` with a file shorter or longer than the zero-shot
/// model's width (192 in `zero-shot-test.onnx`, no `speaker_embedding_mask`)
/// is fitted to that width with a warning: zeros are appended to a short file
/// and a long one is cut. The audio equals the one from a file that already
/// holds the fitted 192 values.
#[test]
fn cli_fits_a_speaker_embedding_file_to_the_zero_shot_width() {
    let tmp = tempfile::tempdir().unwrap();
    let Some(model) = isolated_model("zero-shot-test", tmp.path()) else {
        eprintln!("SKIP: zero-shot test model not found");
        return;
    };
    let config = edited_config("zero-shot-test", tmp.path(), |_| {});
    let write = |name: &str, values: &[f32]| {
        let path = tmp.path().join(name);
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(&path, bytes).unwrap();
        path
    };
    let values: Vec<f32> = (0..300).map(|i| (i as f32 * 0.37).sin() * 0.1).collect();
    let mut padded = values[..100].to_vec();
    padded.resize(192, 0.0);
    let cases = [
        ("short.bin", values[..100].to_vec(), padded, 100),
        ("long.bin", values.clone(), values[..192].to_vec(), 300),
    ];
    for (name, file_values, fitted, count) in cases {
        let file = write(name, &file_values);
        let exact = write(&format!("exact-{name}"), &fitted);
        let run = |embedding: &std::path::Path, out: &str| {
            let out = tmp.path().join(out);
            let assert = cli()
                .args([
                    "--model",
                    model.to_str().unwrap(),
                    "--config",
                    config.to_str().unwrap(),
                    "--speaker-embedding",
                    embedding.to_str().unwrap(),
                    "--output-file",
                    out.to_str().unwrap(),
                    "--no-warmup",
                    "--noise-scale",
                    "0",
                    "--noise-w",
                    "0",
                ])
                .write_stdin("{\"phoneme_ids\": [1, 8, 8, 8, 8, 8, 2]}\n")
                .assert()
                .success();
            let stderr = String::from_utf8_lossy(&assert.get_output().stderr).into_owned();
            (std::fs::read(&out).unwrap(), stderr)
        };
        let (audio, stderr) = run(&file, &format!("{name}.wav"));
        assert!(
            stderr.contains(&format!(
                "Speaker embedding has {count} values, expected 192; padding/truncating"
            )),
            "{name}: missing the fit warning in {stderr}"
        );
        let (exact_audio, exact_stderr) = run(&exact, &format!("exact-{name}.wav"));
        assert!(
            !exact_stderr.contains("padding/truncating"),
            "{name}: a 192-value file needs no fit"
        );
        assert_eq!(audio, exact_audio, "{name}: fitted file = exact file");
    }
}

/// An empty `--speaker-embedding` file (no values) is rejected, even for a
/// zero-shot model: padding it would synthesize an all-zero speaker and hide
/// the broken file. Only a file with at least one value is fitted. The
/// error is the one `unreadable` line of `[speaker_embedding.file]`.
#[test]
fn cli_rejects_an_empty_speaker_embedding_file() {
    let tmp = tempfile::tempdir().unwrap();
    let Some(model) = isolated_model("zero-shot-test", tmp.path()) else {
        eprintln!("SKIP: zero-shot test model not found");
        return;
    };
    let config = edited_config("zero-shot-test", tmp.path(), |_| {});
    let empty = tmp.path().join("empty.bin");
    std::fs::write(&empty, b"").unwrap();
    let out = tmp.path().join("out.wav");
    cli()
        .args([
            "--model",
            model.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--speaker-embedding",
            empty.to_str().unwrap(),
            "--output-file",
            out.to_str().unwrap(),
            "--no-warmup",
        ])
        .write_stdin("{\"phoneme_ids\": [1, 8, 8, 8, 8, 8, 2]}\n")
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "piper-plus: speaker_embedding: unreadable (",
        ))
        .stderr(predicate::str::contains("no values"));
    assert!(!out.exists(), "no audio for an empty speaker embedding");
}

/// A JSONL line's own `speaker_embedding` is not fitted: its length must be
/// the model's width (`wrong-dim`), even for the zero-shot model.
#[test]
fn cli_rejects_a_jsonl_speaker_embedding_of_the_wrong_width() {
    let tmp = tempfile::tempdir().unwrap();
    let Some(model) = isolated_model("zero-shot-test", tmp.path()) else {
        eprintln!("SKIP: zero-shot test model not found");
        return;
    };
    let config = edited_config("zero-shot-test", tmp.path(), |_| {});
    let line = serde_json::json!({
        "phoneme_ids": [1, 8, 8, 8, 8, 8, 2],
        "speaker_embedding": vec![0.1f32; 100],
    });
    cli()
        .args([
            "--model",
            model.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--output-file",
            tmp.path().join("out.wav").to_str().unwrap(),
            "--no-warmup",
        ])
        .write_stdin(format!("{line}\n"))
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "piper-plus: speaker_embedding: wrong-dim",
        ));
}

// ---------------------------------------------------------------------------
// --language (Issue #1019 / #1399, docs/spec/pt-dialect-contract.toml
// [language_codes])
//
// These run the real binary on the committed test model. Rejected codes stop
// before the model is loaded (only the config is read); the phonemization
// checks use --test-mode, which loads the model but skips inference.
// ---------------------------------------------------------------------------

const PORTUGUESE_CODES: [&str; 5] = ["pt", "pt-BR", "pt-br", "pt-PT", "pt-pt"];

fn model_or_skip() -> Option<PathBuf> {
    let model = test_model_path();
    if model.exists() {
        Some(model)
    } else {
        eprintln!("SKIP: test model not found at {:?}", model);
        None
    }
}

/// The fixture's IPA token, as the runtime emits it (tʃ / dʒ are one PUA
/// codepoint).
fn pt_fixture_token(token: &str) -> String {
    if token.chars().count() == 1 {
        return token.to_string();
    }
    piper_plus::phonemize::token_map::token_to_pua(token)
        .unwrap_or_else(|| panic!("multi-codepoint token {token:?} has no PUA mapping"))
        .to_string()
}

/// `(word, br tokens, eu tokens)` of `tests/fixtures/g2p/pt_dialect_parity.json`.
fn pt_fixture_examples() -> Vec<(String, Vec<String>, Vec<String>)> {
    let path = repo_root().join("tests/fixtures/g2p/pt_dialect_parity.json");
    let fixture: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let tokens = |v: &serde_json::Value| -> Vec<String> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|t| pt_fixture_token(t.as_str().unwrap()))
            .collect()
    };
    let mut out = Vec::new();
    for case in fixture["test_cases"].as_array().unwrap() {
        for example in case["examples"].as_array().unwrap() {
            out.push((
                example["word"].as_str().unwrap().to_string(),
                tokens(&example["br"]),
                tokens(&example["eu"]),
            ));
        }
    }
    out
}

/// Each Portuguese code, through `--language CODE --test-mode`, gives the
/// phoneme IDs of its dialect in the fixture: `pt` / `pt-BR` / `pt-br`
/// Brazilian, `pt-PT` / `pt-pt` European. The test model's map lacks the EU
/// symbol `ɫ`, so the words are those whose BR and EU tokens it maps and
/// whose dialects differ.
#[test]
fn language_portuguese_codes_read_the_fixture_dialect() {
    let Some(model) = model_or_skip() else {
        return;
    };
    let config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(test_config_path()).unwrap()).unwrap();
    let id_map = config["phoneme_id_map"].as_object().unwrap();
    let ids_of = |tokens: &[String]| -> Vec<i64> {
        tokens
            .iter()
            .flat_map(|t| {
                id_map[t]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_i64().unwrap())
                    .collect::<Vec<_>>()
            })
            .collect()
    };
    let pad_bos_eos = ids_of(&["_".into(), "^".into(), "$".into()]);
    let words: Vec<_> = pt_fixture_examples()
        .into_iter()
        .filter(|(_, br, eu)| br != eu && br.iter().chain(eu).all(|t| id_map.contains_key(t)))
        .take(2)
        .collect();
    assert_eq!(words.len(), 2, "the fixture has no mappable BR/EU pair");

    for code in PORTUGUESE_CODES {
        let european = matches!(code, "pt-PT" | "pt-pt");
        for (word, br, eu) in &words {
            let output = cli()
                .args([
                    "--model",
                    model.to_str().unwrap(),
                    "--config",
                    test_config_path().to_str().unwrap(),
                    "--no-warmup",
                    "--test-mode",
                    "--language",
                    code,
                    "--text",
                    word,
                ])
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{code} {word}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let ids: Vec<i64> = serde_json::from_slice(&output.stdout).unwrap();
            let got: Vec<i64> = ids
                .into_iter()
                .filter(|id| !pad_bos_eos.contains(id))
                .collect();
            let want = ids_of(if european { eu } else { br });
            assert_eq!(got, want, "{code} {word}");
        }
    }
}

/// A code the model's language_id_map lacks fails (non-zero) in every input
/// mode, naming the code and the model's codes (#1019). Before, --batch and
/// --stream read it as language ID 0 and JSONL ignored it.
#[test]
fn language_outside_the_model_map_fails_in_every_input_mode() {
    let Some(model) = model_or_skip() else {
        return;
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let batch = tmp.path().join("batch.txt");
    std::fs::write(&batch, "altitude\n").unwrap();
    let modes: [(&str, Vec<&str>); 4] = [
        ("text", vec!["--test-mode", "--text", "altitude"]),
        // --streaming writes raw PCM to stdout (no --output-dir, #1413).
        ("streaming", vec!["--streaming", "--text", "altitude."]),
        (
            "batch",
            vec![
                "--batch",
                batch.to_str().unwrap(),
                "--output-dir",
                tmp.path().to_str().unwrap(),
            ],
        ),
        ("jsonl", vec!["--output-dir", tmp.path().to_str().unwrap()]),
    ];
    for code in ["ko", "sv"] {
        for (mode, args) in &modes {
            let mut cmd = cli();
            cmd.args([
                "--model",
                model.to_str().unwrap(),
                "--config",
                test_config_path().to_str().unwrap(),
                "--no-warmup",
                "--language",
                code,
            ])
            .args(args);
            if *mode == "jsonl" {
                cmd.write_stdin(CANONICAL_JSONL.to_string() + "\n");
            }
            // `[language_id.error_codes]` (B-2 D9): one coded line, exit 1.
            cmd.assert().code(1).stderr(predicate::str::contains(format!(
                "piper-plus: language_id: unknown-language-code ('{code}' is not in this model's \
                 language_id_map; available: en, es, fr, ja, pt, zh)"
            )));
        }
    }
    assert!(
        std::fs::read_dir(tmp.path()).unwrap().count() == 1,
        "nothing but the batch file should be written"
    );
}

/// A config without a `language_id_map` given `--language` (#1442,
/// `tests/fixtures/config/config_interpretation_cases.json`
/// `default_languages`): a `multilingual` config (or one without
/// `phoneme_type`) reads Latin-script text with the code's rules (`sv`,
/// `es`, `fr`, `pt` / `pt-BR`, `pt-PT`); a `bilingual` config keeps ja / en
/// and reads it as English without stopping. Each case is read by the
/// fixture's `latin_texts` rule: a case whose `latin_language` has an entry
/// reads that entry's text, given the case's code, as its phonemes; a case
/// whose code has an entry but whose `latin_language` differs does not; a
/// case without a code does not read the Swedish word as Swedish. The test
/// model's map lacks some of the phonemes, so the edited config gives them
/// IDs past the model's (`--test-mode` prints the IDs and runs no inference).
#[test]
fn language_code_without_a_map_reads_latin_text_by_the_fixture() {
    let Some(model) = model_or_skip() else {
        return;
    };
    let fixture: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            repo_root().join("tests/fixtures/config/config_interpretation_cases.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let section = &fixture["default_languages"];
    let texts = &section["latin_texts"];
    let phonemes_of = |entry: &serde_json::Value| -> Vec<String> {
        entry["phonemes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect()
    };
    let all_phonemes: Vec<String> = texts
        .as_object()
        .unwrap()
        .values()
        .flat_map(phonemes_of)
        .collect();

    let tmp = tempfile::tempdir().expect("tempdir");
    let (mut same, mut different) = (0, 0);
    for case in section["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let code = case.get("language").and_then(serde_json::Value::as_str);
        let latin = case
            .get("latin_language")
            .and_then(serde_json::Value::as_str);
        let (entry, reads_as) = if let Some(entry) = latin.and_then(|l| texts.get(l)) {
            (entry, true)
        } else if let Some(entry) = code
            .filter(|c| Some(*c) != latin)
            .and_then(|c| texts.get(c))
        {
            (entry, false)
        } else if code.is_none() {
            (&section["swedish_text"], false)
        } else {
            continue;
        };
        let text = entry["text"].as_str().unwrap();
        let phonemes = phonemes_of(entry);

        let dir = tmp.path().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let mut id_map = serde_json::Map::new();
        let config = edited_config("multilingual-test-medium", &dir, |c| {
            let object = c.as_object_mut().unwrap();
            object.remove("language_id_map");
            object.remove("phoneme_type");
            let map = object["phoneme_id_map"].as_object_mut().unwrap();
            let mut next = 1000;
            for phoneme in &all_phonemes {
                if !map.contains_key(phoneme) {
                    map.insert(phoneme.clone(), serde_json::json!([next]));
                    next += 1;
                }
            }
            id_map = map.clone();
            for (key, value) in case["config"].as_object().unwrap() {
                c[key] = value.clone();
            }
        });
        let want: Vec<i64> = phonemes
            .iter()
            .flat_map(|p| {
                id_map[p]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_i64().unwrap())
                    .collect::<Vec<_>>()
            })
            .collect();
        let pad_bos_eos: Vec<i64> = ["_", "^", "$"]
            .iter()
            .map(|t| id_map[*t][0].as_i64().unwrap())
            .collect();

        let mut cmd = cli();
        cmd.args([
            "--model",
            model.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--no-warmup",
            "--test-mode",
            "--text",
            text,
        ]);
        if let Some(code) = code {
            cmd.args(["--language", code]);
        }
        let output = cmd.output().unwrap();
        assert!(
            output.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let ids: Vec<i64> = serde_json::from_slice(&output.stdout).unwrap();
        let read: Vec<i64> = ids
            .into_iter()
            .filter(|id| !pad_bos_eos.contains(id))
            .collect();
        if reads_as {
            same += 1;
            assert_eq!(read, want, "{name}: {text:?} with {code:?}");
        } else {
            if code.is_some() {
                different += 1;
            }
            assert_ne!(read, want, "{name}: {text:?} with {code:?}");
        }
    }
    assert_eq!(same, 10, "the fixture's cases with a latin_texts language");
    assert_eq!(
        different, 3,
        "the fixture's bilingual cases with a latin_texts code"
    );
}

/// `--streaming` takes the same codes as `--text`: a Portuguese dialect code
/// (the id of `pt`) and `""` (auto-detection) stream audio to stdout.
#[test]
fn streaming_accepts_portuguese_dialect_codes_and_the_empty_code() {
    let Some(model) = model_or_skip() else {
        return;
    };
    for code in ["pt-PT", "pt-br", ""] {
        let output = cli()
            .args([
                "--model",
                model.to_str().unwrap(),
                "--config",
                test_config_path().to_str().unwrap(),
                "--no-warmup",
                "--streaming",
                "--language",
                code,
                "--text",
                "Olá.",
            ])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{code:?}: {stderr}");
        assert!(!output.stdout.is_empty(), "{code:?}: no PCM on stdout");
    }
}

/// Spellings outside the contract (`PT-pt`, `pt_PT`) are not Portuguese.
#[test]
fn language_rejects_portuguese_spellings_outside_the_contract() {
    let Some(model) = model_or_skip() else {
        return;
    };
    for code in ["PT-pt", "pt_PT"] {
        cli()
            .args([
                "--model",
                model.to_str().unwrap(),
                "--config",
                test_config_path().to_str().unwrap(),
                "--no-warmup",
                "--test-mode",
                "--language",
                code,
                "--text",
                "altitude",
            ])
            .assert()
            .code(1)
            .stderr(predicate::str::contains(format!(
                "piper-plus: language_id: unknown-language-code ('{code}' is not a supported \
                 language code"
            )));
    }
}

/// A model without a language_id_map: `--language` warns once on stderr
/// and the run continues; without `--language` there is no warning.
#[test]
fn language_without_a_model_map_warns_once_and_continues() {
    let Some(model) = model_or_skip() else {
        return;
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(test_config_path()).unwrap()).unwrap();
    let object = config.as_object_mut().unwrap();
    object.remove("language_id_map");
    object.insert("num_languages".into(), 1.into());
    object.insert("phoneme_type".into(), "openjtalk".into());
    let config_path = tmp.path().join("single.onnx.json");
    std::fs::write(&config_path, serde_json::to_string(&config).unwrap()).unwrap();

    let run = |language: Option<&str>| {
        let mut cmd = cli();
        cmd.args([
            "--model",
            model.to_str().unwrap(),
            "--config",
            config_path.to_str().unwrap(),
            "--no-warmup",
            "--test-mode",
            "--text",
            "こんにちは",
        ]);
        if let Some(language) = language {
            cmd.args(["--language", language]);
        }
        let output = cmd.output().unwrap();
        assert!(
            output.status.success(),
            "{language:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8_lossy(&output.stderr).into_owned()
    };
    let stderr = run(Some("ja"));
    assert_eq!(
        stderr
            .matches("warning: --language ja: this model has no language_id_map")
            .count(),
        1,
        "{stderr}"
    );
    let stderr = run(None);
    assert!(!stderr.contains("warning: --language"), "{stderr}");
}

/// A copy of the test config without `language_id_map` (a single-language
/// model), written into `dir`.
fn map_less_config(dir: &std::path::Path) -> PathBuf {
    let mut config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(test_config_path()).unwrap()).unwrap();
    let object = config.as_object_mut().unwrap();
    object.remove("language_id_map");
    object.insert("num_languages".into(), 1.into());
    object.insert("phoneme_type".into(), "openjtalk".into());
    let config_path = dir.join("single.onnx.json");
    std::fs::write(&config_path, serde_json::to_string(&config).unwrap()).unwrap();
    config_path
}

/// `--quiet` hides the map-less warning (Issue #1399 rule 7), but not the
/// error for a code the model's map lacks.
#[test]
fn language_quiet_hides_the_map_less_warning_but_not_errors() {
    let Some(model) = model_or_skip() else {
        return;
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let config_path = map_less_config(tmp.path());
    let output = cli()
        .args([
            "--model",
            model.to_str().unwrap(),
            "--config",
            config_path.to_str().unwrap(),
            "--no-warmup",
            "--test-mode",
            "--quiet",
            "--language",
            "ja",
            "--text",
            "こんにちは",
        ])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(!stderr.contains("warning: --language"), "{stderr}");

    cli()
        .args([
            "--model",
            model.to_str().unwrap(),
            "--config",
            test_config_path().to_str().unwrap(),
            "--no-warmup",
            "--test-mode",
            "--quiet",
            "--language",
            "ko",
            "--text",
            "altitude",
        ])
        .assert()
        .code(1)
        .stderr(predicate::str::starts_with(
            "piper-plus: language_id: unknown-language-code ('ko' is not in this model's \
             language_id_map; available: en, es, fr, ja, pt, zh)",
        ));
}

/// `--language ""` is no `--language` (Issue #1399 rule 8): the same phoneme
/// IDs as auto-detection on the multilingual model, and no warning on a
/// map-less one.
#[test]
fn language_empty_is_auto_detection() {
    let Some(model) = model_or_skip() else {
        return;
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let map_less = map_less_config(tmp.path());
    let run = |config: &std::path::Path, text: &str, language: Option<&str>| {
        let mut cmd = cli();
        cmd.args([
            "--model",
            model.to_str().unwrap(),
            "--config",
            config.to_str().unwrap(),
            "--no-warmup",
            "--test-mode",
            "--text",
            text,
        ]);
        if let Some(language) = language {
            cmd.args(["--language", language]);
        }
        let output = cmd.output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(output.status.success(), "{language:?} {text}: {stderr}");
        (String::from_utf8_lossy(&output.stdout).into_owned(), stderr)
    };
    for text in ["altitude", "こんにちは"] {
        let (auto, _) = run(&test_config_path(), text, None);
        let (empty, stderr) = run(&test_config_path(), text, Some(""));
        assert_eq!(empty, auto, "{text}");
        assert!(!stderr.contains("warning: --language"), "{stderr}");
    }
    let (_, stderr) = run(&map_less, "こんにちは", Some(""));
    assert!(!stderr.contains("warning: --language"), "{stderr}");
}

// ---------------------------------------------------------------------------
// --streaming (Issue #1089)
// ---------------------------------------------------------------------------

#[test]
fn help_advertises_streaming_as_the_canonical_name() {
    cli()
        .arg("--help")
        .assert()
        .success()
        .stdout(predicate::str::contains("--streaming"))
        .stdout(predicate::str::contains("raw PCM int16"));
}

/// `--stream` still works but says it is deprecated, before the model loads.
#[test]
fn deprecated_stream_flag_warns_on_stderr() {
    cli()
        .args([
            "--model",
            "/nonexistent/model.onnx",
            "--text",
            "One. Two.",
            "--stream",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "warning: --stream is deprecated; use --streaming instead",
        ));
}

#[test]
fn streaming_flag_does_not_warn() {
    cli()
        .args([
            "--model",
            "/nonexistent/model.onnx",
            "--text",
            "One. Two.",
            "--streaming",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("deprecated").not())
        // Without --output-dir the audio goes to stdout; the old
        // "--output-dir is required" error is gone.
        .stderr(predicate::str::contains("--output-dir is required").not());
}

/// Rule 5 of the CLI `--streaming` contract: every output flag the user
/// names explicitly is refused before the model loads, under one wording.
/// Flags covered: `--output-file`, `--output-dir`, `--output-timing`,
/// `--test-mode` (and the deprecated `--timing`).
#[test]
fn streaming_rejects_explicit_output_flags_before_model_load() {
    let cases: [(&str, &[&str]); 5] = [
        ("--output-file", &["--output-file", "out.wav"]),
        ("--output-dir", &["--output-dir", "out"]),
        ("--output-timing", &["--output-timing", "t.json"]),
        ("--test-mode", &["--test-mode"]),
        ("--timing", &["--timing", "json"]),
    ];
    for streaming_flag in ["--streaming", "--stream"] {
        for (flag, extra) in cases {
            cli()
                .args([
                    "--model",
                    "/nonexistent/model.onnx",
                    "--text",
                    "One. Two.",
                    streaming_flag,
                ])
                .args(extra)
                .assert()
                .failure()
                .stderr(predicate::str::contains(format!(
                    "--streaming cannot be combined with {flag}"
                )))
                // Refused before the model is resolved.
                .stderr(predicate::str::contains("Failed to resolve model").not());
        }
    }
}

#[test]
fn streaming_rejects_output_file_before_model_load() {
    for flag in ["--streaming", "--stream"] {
        cli()
            .args([
                "--model",
                "/nonexistent/model.onnx",
                "--text",
                "One. Two.",
                flag,
                "--output-file",
                "out.wav",
            ])
            .assert()
            .failure()
            .stderr(predicate::str::contains(
                "--streaming cannot be combined with --output-file",
            ));
    }
}

#[test]
fn streaming_rejects_output_timing_with_the_new_name() {
    cli()
        .args([
            "--model",
            "/nonexistent/model.onnx",
            "--text",
            "One. Two.",
            "--streaming",
            "--output-timing",
            "t.json",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "--streaming cannot be combined with --output-timing",
        ))
        .stderr(predicate::str::contains("only supported with --text").not());
}

/// Rule 3: `--output-raw` is allowed with `--streaming` (streaming wins), so
/// argv validation passes and the run only fails at the missing model.
#[test]
fn streaming_accepts_output_raw() {
    cli()
        .args([
            "--model",
            "/nonexistent/model.onnx",
            "--text",
            "One. Two.",
            "--streaming",
            "--output-raw",
        ])
        .assert()
        .failure()
        .stderr(predicate::str::contains("cannot be combined").not())
        .stderr(predicate::str::contains("/nonexistent/model.onnx"));
}

/// Rule 4: `--streaming` streams `--batch` lines and JSONL stdin too; it no
/// longer asks for `--text`. With a missing model the run gets past argv
/// validation and fails at the model.
#[test]
fn streaming_without_text_reads_batch_and_jsonl_stdin() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let batch = tmp.path().join("lines.txt");
    std::fs::write(&batch, "One. Two.\nThree.\n").expect("batch file");
    let batch_args = ["--batch", batch.to_str().expect("utf-8 path")];
    let cases: [&[&str]; 2] = [&[], &batch_args];
    for extra in cases {
        cli()
            .args(["--model", "/nonexistent/model.onnx", "--streaming"])
            .args(extra)
            .write_stdin(CANONICAL_JSONL.to_string() + "\n")
            .assert()
            .failure()
            .stderr(predicate::str::contains("needs --text").not())
            .stderr(predicate::str::contains("/nonexistent/model.onnx"));
    }
}

// --- --streaming with the test model -----------------------------------------

/// The arguments that point at the test model with deterministic sampling.
fn deterministic_model_args(model: &std::path::Path, config: &std::path::Path) -> Vec<String> {
    [
        "--model",
        &model.display().to_string(),
        "--config",
        &config.display().to_string(),
        "--no-warmup",
        "--noise-scale",
        "0",
        "--noise-w",
        "0",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

/// Runs the CLI and returns stdout; fails the test if the run fails.
fn run_stdout(args: &[String], stdin: Option<&str>) -> Vec<u8> {
    let mut cmd = cli();
    cmd.args(args);
    if let Some(input) = stdin {
        cmd.write_stdin(input.to_string());
    }
    cmd.assert().success().get_output().stdout.clone()
}

/// Raw PCM (+ the default 0.2 s sentence silence) of one non-streaming
/// `--text` synthesis.
fn one_shot_raw(base: &[String], text: &str) -> Vec<u8> {
    let mut args = base.to_vec();
    args.extend([
        "--text".to_string(),
        text.to_string(),
        "--output-raw".to_string(),
    ]);
    run_stdout(&args, None)
}

fn test_model_or_skip() -> Option<Vec<String>> {
    let model = test_model_path();
    if !model.exists() {
        eprintln!("SKIP: test model not found at {:?}", model);
        return None;
    }
    Some(deterministic_model_args(&model, &test_config_path()))
}

/// Rules 1-3: `--streaming` writes raw PCM int16 to stdout, one sentence
/// after another, each followed by `--sentence-silence`: the same bytes as
/// synthesizing each sentence on its own with `--output-raw`, concatenated.
/// `--output-raw` next to `--streaming` changes nothing.
#[test]
#[ignore = "requires test model + ORT runtime; runs via `cargo test -- --ignored` or runtime-parity-deep workflow"]
fn streaming_writes_raw_pcm_to_stdout_sentence_by_sentence() {
    let Some(base) = test_model_or_skip() else {
        return;
    };
    let sentences = ["今日は良い天気ですね。", "明日は雨が降るでしょう！"];
    let mut args = base.clone();
    args.extend([
        "--text".to_string(),
        sentences.concat(),
        "--streaming".to_string(),
    ]);
    let raw = run_stdout(&args, None);
    assert!(!raw.is_empty(), "raw PCM on stdout");
    assert_eq!(raw.len() % 2, 0, "int16 samples");
    assert_ne!(&raw[..4], b"RIFF", "no WAV header");

    let expected: Vec<u8> = sentences
        .iter()
        .flat_map(|s| one_shot_raw(&base, s))
        .collect();
    assert_eq!(raw, expected, "stdout = each sentence + silence, in order");

    args.push("--output-raw".to_string());
    assert_eq!(run_stdout(&args, None), raw, "--output-raw changes nothing");
}

/// Rule 4: `--batch` lines are streamed sentence by sentence; blank lines
/// add nothing.
#[test]
#[ignore = "requires test model + ORT runtime; runs via `cargo test -- --ignored` or runtime-parity-deep workflow"]
fn streaming_batch_lines_are_split_into_sentences() {
    let Some(base) = test_model_or_skip() else {
        return;
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let batch = tmp.path().join("lines.txt");
    std::fs::write(&batch, "One. Two.\n\n   \nThree.\n").expect("batch file");
    let mut args = base.clone();
    args.extend([
        "--batch".to_string(),
        batch.display().to_string(),
        "--streaming".to_string(),
    ]);
    let expected: Vec<u8> = ["One.", "Two.", "Three."]
        .iter()
        .flat_map(|s| one_shot_raw(&base, s))
        .collect();
    assert_eq!(run_stdout(&args, None), expected);
}

/// Rule 4: on JSONL stdin a `phoneme_ids` line is one chunk (+ silence) read
/// the way the non-streaming JSONL path reads it, and a `text` line is
/// streamed sentence by sentence.
#[test]
#[ignore = "requires test model + ORT runtime; runs via `cargo test -- --ignored` or runtime-parity-deep workflow"]
fn streaming_jsonl_stdin_streams_phoneme_ids_and_text_lines() {
    let Some(base) = test_model_or_skip() else {
        return;
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let wav = tmp.path().join("jsonl.wav");
    let mut one_shot = base.clone();
    one_shot.extend(["--output-file".to_string(), wav.display().to_string()]);
    run_stdout(&one_shot, Some(&format!("{CANONICAL_JSONL}\n")));
    let wav_bytes = std::fs::read(&wav).expect("non-streaming JSONL wav");

    let mut expected = wav_bytes[44..].to_vec();
    for sentence in ["One.", "Two."] {
        expected.extend(one_shot_raw(&base, sentence));
    }

    let mut args = base.clone();
    args.push("--streaming".to_string());
    let stdin =
        format!("{CANONICAL_JSONL}\n\n{{\"text\": \"One. Two.\"}}\n{{\"text\": \"   \"}}\n");
    assert_eq!(run_stdout(&args, Some(&stdin)), expected);
}

/// Rule 7: a `<speak>` envelope goes through the same SSML path as the
/// non-streaming `--text` and is one chunk, not split at its full stops.
#[test]
#[ignore = "requires test model + ORT runtime; runs via `cargo test -- --ignored` or runtime-parity-deep workflow"]
fn streaming_ssml_text_is_one_chunk() {
    let Some(base) = test_model_or_skip() else {
        return;
    };
    let ssml = r#"<speak>One. <break time="200ms"/>Two.</speak>"#;
    let mut args = base.clone();
    args.extend([
        "--text".to_string(),
        ssml.to_string(),
        "--streaming".to_string(),
    ]);
    assert_eq!(run_stdout(&args, None), one_shot_raw(&base, ssml));
}

/// Rule 8: whitespace-only input is zero chunks and a clean exit.
#[test]
#[ignore = "requires test model + ORT runtime; runs via `cargo test -- --ignored` or runtime-parity-deep workflow"]
fn streaming_whitespace_text_writes_nothing() {
    let Some(base) = test_model_or_skip() else {
        return;
    };
    let mut args = base.clone();
    args.extend([
        "--text".to_string(),
        "   ".to_string(),
        "--streaming".to_string(),
    ]);
    assert!(run_stdout(&args, None).is_empty());
}

/// Rule 6: `--speaker-embedding` reaches the streamed synthesis: the stream
/// equals the non-streaming synthesis with the same embedding and differs
/// from the stream without it. (The zero-shot test model is driven with a
/// JSONL `phoneme_ids` line.)
#[test]
#[ignore = "requires test model + ORT runtime; runs via `cargo test -- --ignored` or runtime-parity-deep workflow"]
fn streaming_passes_speaker_embedding() {
    let root = repo_root().join("test").join("models");
    let model = root.join("zero-shot-test.onnx");
    if !model.exists() {
        eprintln!("SKIP: zero-shot test model not found at {:?}", model);
        return;
    }
    let line = "{\"phoneme_ids\": [1, 10, 0, 57, 0, 14, 0, 2]}\n";
    let plain = deterministic_model_args(&model, &root.join("zero-shot-test.onnx.json"));
    let mut base = plain.clone();
    base.extend([
        "--speaker-embedding".to_string(),
        root.join("test_speaker.npy").display().to_string(),
    ]);

    let tmp = tempfile::tempdir().expect("tempdir");
    let wav = tmp.path().join("embedded.wav");
    let mut one_shot = base.clone();
    one_shot.extend(["--output-file".to_string(), wav.display().to_string()]);
    run_stdout(&one_shot, Some(line));
    let wav_bytes = std::fs::read(&wav).expect("non-streaming JSONL wav");

    let mut args = base.clone();
    args.push("--streaming".to_string());
    let streamed = run_stdout(&args, Some(line));
    assert_eq!(streamed, wav_bytes[44..].to_vec());

    let mut without = plain.clone();
    without.push("--streaming".to_string());
    assert_ne!(
        run_stdout(&without, Some(line)),
        streamed,
        "the embedding changes the streamed audio"
    );
}

/// Issue #1421: `--streaming` decides Strategy C (the 300 ms silence around
/// short plain text) once per input and gives every chunk of that input the
/// same decision, like the Python reference. One input is the `--text`, one
/// `--batch` line, or one JSONL `text` line. A short sentence inside a long
/// input gets no silence.
///
/// Not `#[ignore]`: it returns early when the test model is absent, like the
/// core `with_model` tests, so it runs wherever the model is checked out.
#[test]
fn streaming_decides_strategy_c_once_per_input() {
    let Some(mut base) = test_model_or_skip() else {
        return;
    };
    base.extend(
        ["--language", "en", "--sentence-silence", "0", "--streaming"]
            .iter()
            .map(|s| s.to_string()),
    );
    let stream_text = |text: &str| {
        let mut args = base.clone();
        args.extend(["--text".to_string(), text.to_string()]);
        run_stdout(&args, None)
    };
    // 22050 Hz x 300 ms, int16 = 2 bytes per sample.
    let pad_bytes = 22050 * 300 / 1000 * 2;

    // "How are you?" alone is short (C), "Hello world." alone is not; the
    // two together are one long input, so neither chunk gets the silence.
    let long_input = stream_text("Hello world. How are you?");
    let hello = stream_text("Hello world.");
    let how = stream_text("How are you?");
    assert!(how.len() > 2 * pad_bytes);
    let mut expected_long = hello.clone();
    expected_long.extend_from_slice(&how[pad_bytes..how.len() - pad_bytes]);
    assert_eq!(
        long_input.len(),
        expected_long.len(),
        "--text: no Strategy C on a short sentence inside a long input"
    );
    assert_eq!(long_input, expected_long);

    // A short input keeps the silence on every chunk.
    let short_input = stream_text("Hi. Yes.");

    // --batch: each line is its own input.
    let tmp = tempfile::tempdir().expect("tempdir");
    let batch = tmp.path().join("lines.txt");
    std::fs::write(&batch, "Hi. Yes.\nHello world. How are you?\n").expect("batch file");
    let mut args = base.clone();
    args.extend(["--batch".to_string(), batch.display().to_string()]);
    let mut expected_batch = short_input.clone();
    expected_batch.extend_from_slice(&long_input);
    let got = run_stdout(&args, None);
    assert_eq!(
        got.len(),
        expected_batch.len(),
        "--batch: Strategy C is decided per line"
    );
    assert_eq!(got, expected_batch);

    // JSONL stdin: each `text` line is its own input.
    let stdin = "{\"text\": \"Hi. Yes.\"}\n{\"text\": \"Hello world. How are you?\"}\n";
    let got = run_stdout(&base, Some(stdin));
    assert_eq!(
        got.len(),
        expected_batch.len(),
        "JSONL: Strategy C is decided per text line"
    );
    assert_eq!(got, expected_batch);
}
