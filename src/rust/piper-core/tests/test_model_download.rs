use piper_plus::model_download::{
    DownloadProgress, ModelInfo, builtin_registry, default_model_dir, huggingface_url,
    is_model_cached, parse_model_registry,
};
use std::path::Path;

// ---------------------------------------------------------------------------
// huggingface_url construction
// ---------------------------------------------------------------------------

#[test]
fn test_huggingface_url_basic() {
    let url = huggingface_url("user/repo", "model.onnx");
    assert_eq!(
        url,
        "https://huggingface.co/user/repo/resolve/main/model.onnx"
    );
}

#[test]
fn test_huggingface_url_with_subdirectory() {
    let url = huggingface_url("user/repo", "subdir/model.onnx");
    assert_eq!(
        url,
        "https://huggingface.co/user/repo/resolve/main/subdir/model.onnx"
    );
}

#[test]
fn test_huggingface_url_empty_filename() {
    let url = huggingface_url("user/repo", "");
    assert_eq!(url, "https://huggingface.co/user/repo/resolve/main/");
}

#[test]
fn test_huggingface_url_real_repo() {
    let url = huggingface_url(
        "ayousanz/piper-plus-tsukuyomi-chan",
        "tsukuyomi-chan-6lang-fp16.onnx",
    );
    assert_eq!(
        url,
        "https://huggingface.co/ayousanz/piper-plus-tsukuyomi-chan/resolve/main/tsukuyomi-chan-6lang-fp16.onnx"
    );
}

// ---------------------------------------------------------------------------
// default_model_dir
// ---------------------------------------------------------------------------

#[test]
fn test_default_model_dir_returns_non_empty_path() {
    let dir = default_model_dir();
    assert!(
        !dir.as_os_str().is_empty(),
        "default_model_dir must not return an empty path"
    );
}

#[test]
fn test_default_model_dir_is_absolute() {
    let dir = default_model_dir();
    assert!(
        dir.is_absolute(),
        "default_model_dir should return an absolute path, got: {dir:?}"
    );
}

#[test]
fn test_default_model_dir_contains_piper_plus() {
    let dir = default_model_dir();
    let path_str = dir.to_string_lossy();
    assert!(
        path_str.contains("piper-plus"),
        "default_model_dir should contain 'piper-plus' in the path, got: {path_str}"
    );
}

#[test]
fn test_default_model_dir_ends_with_models() {
    let dir = default_model_dir();
    assert_eq!(
        dir.file_name().and_then(|s| s.to_str()),
        Some("models"),
        "expected path to end with 'models', got: {dir:?}"
    );
}

// ---------------------------------------------------------------------------
// parse_model_registry
// ---------------------------------------------------------------------------

#[test]
fn test_parse_model_registry_valid_single_model() {
    let json = r#"[
        {
            "name": "test-model",
            "language": "ja",
            "quality": "medium",
            "description": "A test model",
            "model_url": "https://example.com/model.onnx",
            "config_url": "https://example.com/config.json",
            "size_bytes": 1024
        }
    ]"#;
    let models = parse_model_registry(json).unwrap();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].name, "test-model");
    assert_eq!(models[0].language, "ja");
    assert_eq!(models[0].quality, "medium");
    assert_eq!(models[0].description, "A test model");
    assert_eq!(models[0].model_url, "https://example.com/model.onnx");
    assert_eq!(models[0].config_url, "https://example.com/config.json");
    assert_eq!(models[0].size_bytes, Some(1024));
}

#[test]
fn test_parse_model_registry_multiple_models() {
    let json = r#"[
        {
            "name": "model-a",
            "language": "ja",
            "quality": "low",
            "description": "Model A",
            "model_url": "https://example.com/a.onnx",
            "config_url": "https://example.com/a.json",
            "size_bytes": null
        },
        {
            "name": "model-b",
            "language": "en",
            "quality": "high",
            "description": "Model B",
            "model_url": "https://example.com/b.onnx",
            "config_url": "https://example.com/b.json",
            "size_bytes": 2048
        }
    ]"#;
    let models = parse_model_registry(json).unwrap();
    assert_eq!(models.len(), 2);
    assert_eq!(models[0].name, "model-a");
    assert_eq!(models[1].name, "model-b");
    assert!(models[0].size_bytes.is_none());
    assert_eq!(models[1].size_bytes, Some(2048));
}

#[test]
fn test_parse_model_registry_empty_array() {
    let models = parse_model_registry("[]").unwrap();
    assert!(models.is_empty());
}

#[test]
fn test_parse_model_registry_invalid_json() {
    let result = parse_model_registry("not valid json at all");
    assert!(result.is_err());
}

#[test]
fn test_parse_model_registry_missing_required_fields() {
    let json = r#"[{"name": "incomplete"}]"#;
    let result = parse_model_registry(json);
    assert!(result.is_err());
}

#[test]
fn test_parse_model_registry_missing_name_field() {
    let json = r#"[{
        "language": "ja",
        "quality": "medium",
        "description": "no name",
        "model_url": "https://example.com/m.onnx",
        "config_url": "https://example.com/c.json",
        "size_bytes": null
    }]"#;
    let result = parse_model_registry(json);
    assert!(result.is_err());
}

// ---------------------------------------------------------------------------
// is_model_cached
// ---------------------------------------------------------------------------

#[test]
fn test_is_model_cached_nonexistent_directory() {
    assert!(!is_model_cached(
        "model",
        Path::new("/nonexistent/path/that/does/not/exist")
    ));
}

#[test]
fn test_is_model_cached_empty_directory() {
    let dir = tempfile::tempdir().unwrap();
    assert!(!is_model_cached("voice", dir.path()));
}

#[test]
fn test_is_model_cached_onnx_only_not_cached() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("voice.onnx"), b"fake onnx data").unwrap();
    assert!(
        !is_model_cached("voice", dir.path()),
        "model with only .onnx file (no config) should not be considered cached"
    );
}

#[test]
fn test_is_model_cached_with_onnx_json() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("voice.onnx"), b"fake onnx data").unwrap();
    std::fs::write(dir.path().join("voice.onnx.json"), b"{}").unwrap();
    assert!(
        is_model_cached("voice", dir.path()),
        "model with .onnx and .onnx.json should be considered cached"
    );
}

#[test]
fn test_is_model_cached_with_config_json() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("voice.onnx"), b"fake onnx data").unwrap();
    std::fs::write(dir.path().join("config.json"), b"{}").unwrap();
    assert!(
        is_model_cached("voice", dir.path()),
        "model with .onnx and config.json should be considered cached"
    );
}

#[test]
fn test_is_model_cached_config_only_not_cached() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.json"), b"{}").unwrap();
    assert!(
        !is_model_cached("voice", dir.path()),
        "config.json without .onnx should not be considered cached"
    );
}

#[test]
fn test_is_model_cached_wrong_model_name() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("other.onnx"), b"fake").unwrap();
    std::fs::write(dir.path().join("config.json"), b"{}").unwrap();
    assert!(
        !is_model_cached("voice", dir.path()),
        "cached files for 'other' should not match lookup for 'voice'"
    );
}

// ---------------------------------------------------------------------------
// builtin_registry
// ---------------------------------------------------------------------------

#[test]
fn test_builtin_registry_non_empty() {
    let models = builtin_registry();
    assert!(
        !models.is_empty(),
        "builtin registry should contain at least one model"
    );
}

#[test]
fn test_builtin_registry_all_have_non_empty_name() {
    let models = builtin_registry();
    for m in models {
        assert!(
            !m.name.is_empty(),
            "every model in builtin registry must have a non-empty name"
        );
    }
}

#[test]
fn test_builtin_registry_all_have_valid_urls() {
    let models = builtin_registry();
    for m in models {
        assert!(
            m.model_url.starts_with("https://"),
            "model_url should start with https://, got: {}",
            m.model_url
        );
        assert!(
            m.config_url.starts_with("https://"),
            "config_url should start with https://, got: {}",
            m.config_url
        );
    }
}

#[test]
fn test_builtin_registry_urls_contain_huggingface() {
    let models = builtin_registry();
    for m in models {
        assert!(
            m.model_url.contains("huggingface.co"),
            "model_url should reference huggingface.co, got: {}",
            m.model_url
        );
        assert!(
            m.config_url.contains("huggingface.co"),
            "config_url should reference huggingface.co, got: {}",
            m.config_url
        );
    }
}

#[test]
fn test_builtin_registry_all_have_non_empty_language() {
    let models = builtin_registry();
    for m in models {
        assert!(
            !m.language.is_empty(),
            "every model in builtin registry must have a non-empty language, model: {}",
            m.name
        );
    }
}

// ---------------------------------------------------------------------------
// ModelInfo — serialization, Clone, Debug
// ---------------------------------------------------------------------------

#[test]
fn test_model_info_serialization_roundtrip() {
    let info = ModelInfo {
        name: "roundtrip-test".to_string(),
        language: "en".to_string(),
        quality: "high".to_string(),
        description: "Roundtrip test model".to_string(),
        model_url: "https://example.com/m.onnx".to_string(),
        config_url: "https://example.com/c.json".to_string(),
        size_bytes: Some(42),
    };

    let json = serde_json::to_string(&info).unwrap();
    let deserialized: ModelInfo = serde_json::from_str(&json).unwrap();

    assert_eq!(deserialized.name, info.name);
    assert_eq!(deserialized.language, info.language);
    assert_eq!(deserialized.quality, info.quality);
    assert_eq!(deserialized.description, info.description);
    assert_eq!(deserialized.model_url, info.model_url);
    assert_eq!(deserialized.config_url, info.config_url);
    assert_eq!(deserialized.size_bytes, info.size_bytes);
}

#[test]
fn test_model_info_size_bytes_none_roundtrip() {
    let info = ModelInfo {
        name: "no-size".to_string(),
        language: "ja".to_string(),
        quality: "low".to_string(),
        description: "d".to_string(),
        model_url: "https://example.com/m.onnx".to_string(),
        config_url: "https://example.com/c.json".to_string(),
        size_bytes: None,
    };

    let json = serde_json::to_string(&info).unwrap();
    let deserialized: ModelInfo = serde_json::from_str(&json).unwrap();
    assert!(deserialized.size_bytes.is_none());
}

#[test]
fn test_model_info_clone() {
    let original = ModelInfo {
        name: "clone-test".to_string(),
        language: "zh".to_string(),
        quality: "medium".to_string(),
        description: "Clone test model".to_string(),
        model_url: "https://example.com/m.onnx".to_string(),
        config_url: "https://example.com/c.json".to_string(),
        size_bytes: Some(999),
    };

    let cloned = original.clone();

    assert_eq!(cloned.name, original.name);
    assert_eq!(cloned.language, original.language);
    assert_eq!(cloned.quality, original.quality);
    assert_eq!(cloned.description, original.description);
    assert_eq!(cloned.model_url, original.model_url);
    assert_eq!(cloned.config_url, original.config_url);
    assert_eq!(cloned.size_bytes, original.size_bytes);
}

#[test]
fn test_model_info_debug_formatting() {
    let info = ModelInfo {
        name: "debug-test".to_string(),
        language: "fr".to_string(),
        quality: "high".to_string(),
        description: "Debug test".to_string(),
        model_url: "https://example.com/m.onnx".to_string(),
        config_url: "https://example.com/c.json".to_string(),
        size_bytes: Some(100),
    };

    let debug_str = format!("{:?}", info);
    assert!(
        debug_str.contains("debug-test"),
        "Debug output should contain the model name, got: {debug_str}"
    );
    assert!(
        debug_str.contains("ModelInfo"),
        "Debug output should contain the struct name, got: {debug_str}"
    );
}

// ---------------------------------------------------------------------------
// DownloadProgress
// ---------------------------------------------------------------------------

#[test]
fn test_download_progress_with_known_total() {
    let progress = DownloadProgress {
        bytes_downloaded: 50,
        total_bytes: Some(200),
        percentage: Some(25.0),
    };
    assert_eq!(progress.bytes_downloaded, 50);
    assert_eq!(progress.total_bytes, Some(200));
    assert_eq!(progress.percentage, Some(25.0));
}

#[test]
fn test_download_progress_unknown_total_bytes() {
    let progress = DownloadProgress {
        bytes_downloaded: 1024,
        total_bytes: None,
        percentage: None,
    };
    assert_eq!(progress.bytes_downloaded, 1024);
    assert!(progress.total_bytes.is_none());
    assert!(progress.percentage.is_none());
}

#[test]
fn test_download_progress_clone() {
    let progress = DownloadProgress {
        bytes_downloaded: 500,
        total_bytes: Some(1000),
        percentage: Some(50.0),
    };

    let cloned = progress.clone();
    assert_eq!(cloned.bytes_downloaded, progress.bytes_downloaded);
    assert_eq!(cloned.total_bytes, progress.total_bytes);
    assert_eq!(cloned.percentage, progress.percentage);
}

#[test]
fn test_download_progress_debug_formatting() {
    let progress = DownloadProgress {
        bytes_downloaded: 42,
        total_bytes: Some(100),
        percentage: Some(42.0),
    };

    let debug_str = format!("{:?}", progress);
    assert!(
        debug_str.contains("DownloadProgress"),
        "Debug output should contain the struct name, got: {debug_str}"
    );
    assert!(
        debug_str.contains("42"),
        "Debug output should contain bytes_downloaded value, got: {debug_str}"
    );
}

#[test]
fn test_download_progress_complete() {
    let progress = DownloadProgress {
        bytes_downloaded: 1000,
        total_bytes: Some(1000),
        percentage: Some(100.0),
    };
    assert_eq!(progress.percentage, Some(100.0));
    assert_eq!(progress.bytes_downloaded, progress.total_bytes.unwrap());
}

#[test]
fn test_download_progress_zero_bytes() {
    let progress = DownloadProgress {
        bytes_downloaded: 0,
        total_bytes: Some(500),
        percentage: Some(0.0),
    };
    assert_eq!(progress.bytes_downloaded, 0);
    assert_eq!(progress.percentage, Some(0.0));
}

// ---------------------------------------------------------------------------
// model_notice (docs/reference/model-resolution.md §9)
// ---------------------------------------------------------------------------

mod model_notice_tests {
    use piper_plus::model_download::{
        MODEL_NOTICE_FOOTER, TSUKUYOMI_NOTICE, TSUKUYOMI_NOTICE_FILES,
        is_model_notice_disabled_value, model_notice,
    };

    /// Canonical voice catalog entry from `test/model_resolution_vectors.json`.
    fn canonical_tsukuyomi() -> serde_json::Value {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../test/model_resolution_vectors.json");
        let text = std::fs::read_to_string(&path).expect("canonical vectors readable");
        let data: serde_json::Value = serde_json::from_str(&text).unwrap();
        data["voice_catalog"]["ja_JP-tsukuyomi-chan-medium"].clone()
    }

    #[test]
    fn notice_lines_match_canonical() {
        let entry = canonical_tsukuyomi();
        let expected: Vec<&str> = entry["notice"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(TSUKUYOMI_NOTICE, expected.as_slice());
        for file in entry["notice_files"].as_array().unwrap() {
            assert!(TSUKUYOMI_NOTICE_FILES.contains(&file.as_str().unwrap()));
        }
    }

    #[test]
    fn footer_is_shared_text() {
        assert_eq!(
            MODEL_NOTICE_FOOTER,
            "(この表示は PIPER_PLUS_DISABLE_MODEL_NOTICE=1 で消せます / Set PIPER_PLUS_DISABLE_MODEL_NOTICE=1 to hide this notice.)"
        );
    }

    #[test]
    fn notice_for_key_aliases_and_repo_id() {
        let entry = canonical_tsukuyomi();
        let mut names = vec![
            entry["key"].as_str().unwrap().to_string(),
            entry["repo_id"].as_str().unwrap().to_string(),
        ];
        for alias in entry["aliases"].as_array().unwrap() {
            names.push(alias.as_str().unwrap().to_string());
        }
        for name in &names {
            assert_eq!(model_notice(name), Some(TSUKUYOMI_NOTICE), "{name}");
        }
    }

    #[test]
    fn notice_for_legacy_rust_name() {
        assert_eq!(model_notice("tsukuyomi-6lang-v2"), Some(TSUKUYOMI_NOTICE));
        assert_eq!(
            model_notice("/models/tsukuyomi-6lang-v2.onnx"),
            Some(TSUKUYOMI_NOTICE)
        );
    }

    #[test]
    fn notice_for_url_with_repo() {
        assert_eq!(
            model_notice(
                "https://huggingface.co/ayousanz/piper-plus-tsukuyomi-chan/resolve/main/config.json"
            ),
            Some(TSUKUYOMI_NOTICE)
        );
    }

    #[test]
    fn notice_for_paths_with_notice_file_name() {
        for path in [
            "tsukuyomi.onnx",
            "/data/models/tsukuyomi.onnx",
            r"C:\models\tsukuyomi-chan-6lang-fp16.onnx",
            "./tsukuyomi-chan-6lang-fp16.onnx",
        ] {
            assert_eq!(model_notice(path), Some(TSUKUYOMI_NOTICE), "{path}");
        }
    }

    #[test]
    fn no_notice_for_other_models() {
        for input in [
            "ja_JP-css10-6lang-medium",
            "css10",
            "css10-6lang",
            "ayousanz/piper-plus-css10-ja-6lang",
            "/models/css10-ja-6lang-fp16.onnx",
            "base",
            "zero-shot-base-zs-v1",
            "ayousanz/piper-plus-base",
            "https://huggingface.co/ayousanz/piper-plus-base/resolve/main/releases/zs-v1/base.onnx",
            "/models/base.onnx",
            "/models/tsukuyomi.onnx.json",
            "/models/my-tsukuyomi.onnx",
            "",
        ] {
            assert_eq!(model_notice(input), None, "{input}");
        }
    }

    #[test]
    fn disable_env_value_parsing() {
        for value in ["1", "true", "TRUE", " TRUE ", "yes", "Yes", "\tyes\n"] {
            assert!(is_model_notice_disabled_value(value), "{value:?}");
        }
        for value in ["0", "", "false", "no", "on", "2", "y"] {
            assert!(!is_model_notice_disabled_value(value), "{value:?}");
        }
    }
}

// ---------------------------------------------------------------------------
// Catalog key / alias resolution (test/model_resolution_vectors.json)
// ---------------------------------------------------------------------------

mod catalog_alias_tests {
    use piper_plus::model_download::{MODEL_ALIASES, builtin_registry, find_model};

    /// All entries of `voice_catalog` (skipping `_comment`).
    fn canonical_entries() -> Vec<serde_json::Value> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../test/model_resolution_vectors.json");
        let text = std::fs::read_to_string(&path).expect("canonical vectors readable");
        let data: serde_json::Value = serde_json::from_str(&text).unwrap();
        data["voice_catalog"]
            .as_object()
            .unwrap()
            .iter()
            .filter(|(k, _)| !k.starts_with('_'))
            .map(|(_, v)| v.clone())
            .collect()
    }

    /// Key followed by every alias of a catalog entry.
    fn names_of(entry: &serde_json::Value) -> Vec<String> {
        let mut names = vec![entry["key"].as_str().unwrap().to_string()];
        for alias in entry["aliases"].as_array().unwrap() {
            names.push(alias.as_str().unwrap().to_string());
        }
        names
    }

    fn expected_urls(entry: &serde_json::Value) -> (String, String) {
        let repo = entry["repo_id"].as_str().unwrap();
        let revision = entry["revision"].as_str().unwrap_or("main");
        let onnx = entry["onnx_file"].as_str().unwrap();
        let config = entry["config_file"].as_str().unwrap();
        let prefix = format!("https://huggingface.co/{repo}/resolve/{revision}/");
        (format!("{prefix}{onnx}"), format!("{prefix}{config}"))
    }

    #[test]
    fn catalog_has_three_entries() {
        assert_eq!(canonical_entries().len(), 3);
    }

    #[test]
    fn every_key_and_alias_resolves_to_catalog_files() {
        let mut failures = Vec::new();
        for entry in canonical_entries() {
            let (model_url, config_url) = expected_urls(&entry);
            for name in names_of(&entry) {
                match find_model(&name) {
                    None => failures.push(format!("{name}: not resolved")),
                    Some(m) if m.model_url != model_url || m.config_url != config_url => {
                        failures.push(format!("{name}: resolved to {}", m.model_url))
                    }
                    Some(_) => {}
                }
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    #[test]
    fn every_key_and_alias_resolves_cached_path() {
        for entry in canonical_entries() {
            let onnx_file = entry["onnx_file"].as_str().unwrap();
            let config_file = entry["config_file"].as_str().unwrap();
            let onnx_name = onnx_file.rsplit('/').next().unwrap();
            let config_name = config_file.rsplit('/').next().unwrap();
            for name in names_of(&entry) {
                let dir = tempfile::tempdir().unwrap();
                std::fs::write(dir.path().join(onnx_name), b"graph").unwrap();
                std::fs::write(dir.path().join(config_name), b"{}").unwrap();
                let resolved =
                    piper_plus::model_download::resolve_model_path(&name, Some(dir.path()))
                        .unwrap_or_else(|e| panic!("{name}: {e}"));
                assert_eq!(resolved, dir.path().join(onnx_name), "{name}");
            }
        }
    }

    #[test]
    fn alias_table_covers_catalog_and_points_to_registry() {
        let registry_names: Vec<&str> =
            builtin_registry().iter().map(|m| m.name.as_str()).collect();
        for (alias, target) in MODEL_ALIASES {
            assert!(registry_names.contains(target), "{alias} -> {target}");
        }
        for entry in canonical_entries() {
            for name in names_of(&entry) {
                assert!(
                    MODEL_ALIASES.iter().any(|(a, _)| *a == name),
                    "{name} missing from MODEL_ALIASES"
                );
            }
        }
    }

    #[test]
    fn legacy_registry_names_still_resolve() {
        for name in ["tsukuyomi-6lang-v2", "css10-6lang", "zero-shot-base-zs-v1"] {
            assert_eq!(find_model(name).map(|m| m.name.as_str()), Some(name));
        }
    }
}

// ---------------------------------------------------------------------------
// Top-level `aliases` and `cache_directory` (test/model_resolution_vectors.json)
// ---------------------------------------------------------------------------

mod canonical_vectors_tests {
    use piper_plus::model_download::{default_model_dir, find_model};
    use std::path::PathBuf;

    fn vectors() -> serde_json::Value {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../test/model_resolution_vectors.json");
        let text = std::fs::read_to_string(&path).expect("canonical vectors readable");
        serde_json::from_str(&text).unwrap()
    }

    #[test]
    fn every_top_level_alias_resolves_to_its_files() {
        let data = vectors();
        let aliases = data["aliases"].as_object().expect("top-level aliases");
        assert!(!aliases.is_empty());
        let mut failures = Vec::new();
        for (name, expected) in aliases {
            let repo = expected["repo_id"].as_str().unwrap();
            let revision = expected["revision"].as_str().unwrap_or("main");
            let prefix = format!("https://huggingface.co/{repo}/resolve/{revision}/");
            let model_url = format!("{prefix}{}", expected["onnx_file"].as_str().unwrap());
            let config_url = format!("{prefix}{}", expected["config_file"].as_str().unwrap());
            match find_model(name) {
                None => failures.push(format!("{name}: not resolved")),
                Some(m) if m.model_url != model_url || m.config_url != config_url => {
                    failures.push(format!(
                        "{name}: resolved to {} / {}, want {model_url} / {config_url}",
                        m.model_url, m.config_url
                    ))
                }
                Some(_) => {}
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    /// Expected directory for this OS from `cache_directory.platform_defaults`:
    /// the first `or` alternative whose base (`~`, `$VAR`, `%VAR%`) is set.
    fn expected_platform_default(spec: &str) -> Option<PathBuf> {
        for candidate in spec.split(" or ") {
            let mut parts = candidate.trim().split('/');
            let head = parts.next()?;
            let base = if head == "~" {
                std::env::var("HOME").ok()
            } else if let Some(var) = head.strip_prefix('$') {
                std::env::var(var).ok()
            } else if let Some(var) = head.strip_prefix('%').and_then(|v| v.strip_suffix('%')) {
                std::env::var(var).ok()
            } else {
                panic!("unexpected platform_defaults base: {head}");
            };
            let Some(base) = base.filter(|b| !b.is_empty()) else {
                continue;
            };
            return Some(parts.fold(PathBuf::from(base), |p, c| p.join(c)));
        }
        None
    }

    #[test]
    fn default_model_dir_matches_platform_default() {
        let os = if cfg!(target_os = "macos") {
            "macos"
        } else if cfg!(target_os = "windows") {
            "windows"
        } else if cfg!(target_os = "linux") {
            "linux"
        } else {
            return;
        };
        let data = vectors();
        let spec = data["cache_directory"]["platform_defaults"][os]
            .as_str()
            .unwrap_or_else(|| panic!("platform_defaults.{os} missing"));
        let Some(expected) = expected_platform_default(spec) else {
            return; // no home / data dir in this environment
        };
        assert_eq!(
            default_model_dir(),
            expected,
            "platform_defaults.{os} = {spec}"
        );
    }
}
