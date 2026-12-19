//! ORT session contract parity test (Rust runtime).
//!
//! Loads `tests/fixtures/ort_session/contract.json` and verifies that the
//! Rust constants in `piper_core::engine` agree with the canonical contract
//! values for max_intra_threads, warmup parameters, etc.
//!
//! Sister tests in Python/Go/C# load the same fixture and assert their
//! own runtime constants — drift in any of them is caught locally.
//!
//! Engine constants live behind the `onnx` Cargo feature, so this whole
//! test file is gated to that feature; default `cargo test` simply skips it.
//! CI runs it via the dedicated `--features onnx --test test_ort_session_contract`
//! step in `rust-tests.yml` (mirroring `test_short_text_contract`).

#![cfg(feature = "onnx")]

use std::path::PathBuf;

use piper_plus::engine::{
    CACHE_SENTINEL_CONTENT, CACHE_SENTINEL_EXTENSION, DEFAULT_WARMUP_RUNS, DYNAMIC_BLOCK_BASE,
    ENABLE_MEMORY_PATTERN, INTER_OP_THREADS, MAX_INTRA_THREADS, OPTIMIZED_CACHE_EXTENSION,
    PARALLEL_EXECUTION, WARMUP_BOS_TOKEN, WARMUP_DUMMY_PHONEME, WARMUP_EOS_TOKEN,
    WARMUP_LENGTH_SCALE, WARMUP_NOISE_SCALE, WARMUP_NOISE_W, WARMUP_PHONEME_LENGTH,
    cache_device_label,
};
use piper_plus::gpu::DeviceType;
use serde_json::Value;

fn load_fixture() -> Value {
    let path = repo_root().join("tests/fixtures/ort_session/contract.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {}", path.display(), e));
    serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("failed to parse {}: {}", path.display(), e))
}

fn repo_root() -> PathBuf {
    // CARGO_MANIFEST_DIR points at src/rust/piper-core; ../../.. is repo root.
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..")
}

#[test]
fn test_fixture_loads_with_expected_schema() {
    let fixture = load_fixture();
    assert_eq!(fixture["schema_version"], 1);
    for section in ["session", "warmup", "cache", "env_vars"] {
        assert!(
            fixture.get(section).is_some(),
            "fixture missing '{section}' section"
        );
    }
}

#[test]
fn test_max_intra_threads_matches_contract() {
    let fixture = load_fixture();
    let expected = fixture["session"]["max_intra_threads"].as_u64().unwrap() as usize;
    assert_eq!(MAX_INTRA_THREADS, expected);
}

#[test]
fn test_warmup_phoneme_length_matches_contract() {
    let fixture = load_fixture();
    let expected = fixture["warmup"]["phoneme_length"].as_u64().unwrap() as usize;
    assert_eq!(WARMUP_PHONEME_LENGTH, expected);
}

#[test]
fn test_default_warmup_runs_matches_contract() {
    let fixture = load_fixture();
    let expected = fixture["warmup"]["default_runs"].as_u64().unwrap() as usize;
    assert_eq!(DEFAULT_WARMUP_RUNS, expected);
}

#[test]
fn test_inter_op_threads_value() {
    let fixture = load_fixture();
    // engine.rs build_session calls `.with_inter_threads(INTER_OP_THREADS)`.
    let expected = fixture["session"]["inter_op_threads"].as_u64().unwrap() as usize;
    assert_eq!(INTER_OP_THREADS, expected);
}

#[test]
fn test_dynamic_block_base_value() {
    let fixture = load_fixture();
    // engine.rs build_session calls `.with_dynamic_block_base(DYNAMIC_BLOCK_BASE)`.
    let expected = fixture["session"]["dynamic_block_base"].as_u64().unwrap();
    assert_eq!(u64::from(DYNAMIC_BLOCK_BASE), expected);
}

#[test]
fn test_memory_pattern_matches_contract() {
    let fixture = load_fixture();
    let expected = fixture["session"]["enable_memory_pattern"]
        .as_bool()
        .unwrap();
    assert_eq!(ENABLE_MEMORY_PATTERN, expected);
}

// Rust does not set the graph optimization level on the first load (ORT's
// default is ORT_ENABLE_ALL) nor the CPU memory arena, so these two values
// have no Rust constant and stay pinned to the canonical name.
#[test]
fn test_graph_optimization_level_canonical_name() {
    let fixture = load_fixture();
    assert_eq!(
        fixture["session"]["graph_optimization_level"]
            .as_str()
            .unwrap(),
        "ORT_ENABLE_ALL"
    );
}

#[test]
fn test_execution_mode_canonical_name() {
    let fixture = load_fixture();
    let mode = fixture["session"]["execution_mode"].as_str().unwrap();
    let expected_parallel = match mode {
        "SEQUENTIAL" => false,
        "PARALLEL" => true,
        other => panic!("unknown execution_mode {other:?}"),
    };
    assert_eq!(PARALLEL_EXECUTION, expected_parallel);
}

#[test]
fn test_warmup_token_values() {
    let fixture = load_fixture();
    assert_eq!(
        fixture["warmup"]["bos_token"].as_i64().unwrap(),
        WARMUP_BOS_TOKEN
    );
    assert_eq!(
        fixture["warmup"]["eos_token"].as_i64().unwrap(),
        WARMUP_EOS_TOKEN
    );
    assert_eq!(
        fixture["warmup"]["dummy_phoneme"].as_i64().unwrap(),
        WARMUP_DUMMY_PHONEME
    );
}

#[test]
fn test_warmup_scale_values() {
    let fixture = load_fixture();
    let noise_scale = fixture["warmup"]["noise_scale"].as_f64().unwrap();
    let length_scale = fixture["warmup"]["length_scale"].as_f64().unwrap();
    let noise_w = fixture["warmup"]["noise_w"].as_f64().unwrap();
    // The constants are f32; compare at f32 precision.
    assert_eq!(noise_scale as f32, WARMUP_NOISE_SCALE);
    assert_eq!(length_scale as f32, WARMUP_LENGTH_SCALE);
    assert_eq!(noise_w as f32, WARMUP_NOISE_W);
}

#[test]
fn test_cache_extensions_match_contract() {
    let fixture = load_fixture();
    assert_eq!(
        fixture["cache"]["optimized_extension"].as_str().unwrap(),
        OPTIMIZED_CACHE_EXTENSION
    );
    assert_eq!(
        fixture["cache"]["sentinel_extension"].as_str().unwrap(),
        CACHE_SENTINEL_EXTENSION
    );
    assert_eq!(
        fixture["cache"]["sentinel_content"].as_str().unwrap(),
        CACHE_SENTINEL_CONTENT
    );
    // engine.rs writes the sentinel as the literal `b"ok"`, because
    // scripts/check_ort_cache_concurrency.py looks for that exact call.
    // Keep the literal and the constant equal.
    assert_eq!(CACHE_SENTINEL_CONTENT.as_bytes(), b"ok");
}

#[test]
fn test_cache_device_labels_match_contract() {
    let fixture = load_fixture();
    assert_eq!(
        cache_device_label(&DeviceType::Cpu),
        fixture["cache"]["device_label_cpu"].as_str().unwrap()
    );
    let cuda_format = fixture["cache"]["device_label_cuda_format"]
        .as_str()
        .unwrap();
    for device_id in [0, 1, 3] {
        assert_eq!(
            cache_device_label(&DeviceType::Cuda { device_id }),
            cuda_format.replace("{device_id}", &device_id.to_string())
        );
    }
}

// The Rust runtime reads none of these three variables (warmup and threads are
// CLI-only, see [env_vars.implementation_status]), so there is no Rust
// constant to compare; the names stay pinned here.
#[test]
fn test_env_var_names() {
    let fixture = load_fixture();
    assert_eq!(
        fixture["env_vars"]["disable_warmup"].as_str().unwrap(),
        "PIPER_PLUS_DISABLE_WARMUP"
    );
    assert_eq!(
        fixture["env_vars"]["disable_cache"].as_str().unwrap(),
        "PIPER_PLUS_DISABLE_CACHE"
    );
    assert_eq!(
        fixture["env_vars"]["intra_threads"].as_str().unwrap(),
        "PIPER_PLUS_INTRA_THREADS"
    );
}

// ---------------------------------------------------------------------------
// [env_vars.parsing] (issue #1081): tests/fixtures/ort_session/env_parse_cases.json
//
// Rust reads only PIPER_PLUS_G2P_PARALLELISM (it has no
// PIPER_PLUS_INTRA_THREADS override), so only the `g2p_parallelism` section
// applies here. This is the only test in this binary that touches the
// environment, and it runs every case in one test function, so no other test
// thread can observe or race the mutation.
// ---------------------------------------------------------------------------

fn load_env_parse_fixture() -> Value {
    let path = repo_root().join("tests/fixtures/ort_session/env_parse_cases.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {}", path.display(), e));
    serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("failed to parse {}: {}", path.display(), e))
}

fn set_env(key: &str, value: Option<&str>) {
    // SAFETY: only `test_g2p_parallelism_env_parse_cases` mutates the
    // environment in this test binary, and it does so from one thread.
    unsafe {
        match value {
            Some(v) => std::env::set_var(key, v),
            None => std::env::remove_var(key),
        }
    }
}

#[test]
fn test_g2p_parallelism_env_parse_cases() {
    use piper_plus::voice::resolve_g2p_parallelism;

    let fixture = load_env_parse_fixture();
    assert_eq!(fixture["schema_version"], 1);
    let section = &fixture["g2p_parallelism"];
    let env_var = section["env_var"].as_str().unwrap();
    assert_eq!(env_var, "PIPER_PLUS_G2P_PARALLELISM");
    let default_n = section["n_sentences"].as_u64().unwrap() as usize;
    let cases = section["cases"].as_array().unwrap();
    assert!(!cases.is_empty());

    let prev = std::env::var(env_var).ok();
    let mut failures = Vec::new();
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let n_sentences = case
            .get("n_sentences")
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or(default_n);

        set_env(env_var, None);
        let auto = resolve_g2p_parallelism(n_sentences);

        set_env(env_var, case["value"].as_str());
        let got = resolve_g2p_parallelism(n_sentences);

        let expected = match &case["expected"] {
            Value::String(s) if s == "auto" => auto,
            Value::Number(n) => n.as_u64().unwrap() as usize,
            other => panic!("case {name}: unexpected `expected` {other:?}"),
        };
        if got != expected {
            failures.push(format!(
                "{name}: value={:?} n_sentences={n_sentences} expected={expected} got={got}",
                case["value"]
            ));
        }
    }
    set_env(env_var, prev.as_deref());

    assert!(
        failures.is_empty(),
        "g2p_parallelism cases failed:\n  {}",
        failures.join("\n  ")
    );
}
