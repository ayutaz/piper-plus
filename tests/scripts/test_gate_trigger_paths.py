"""Regression tests for the concrete trigger omissions in Issue #1053."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import check_secret_path_reference as secret_gate  # noqa: E402
import check_test_skip_reason as skip_gate  # noqa: E402


def _precommit_hook(hook_id: str) -> dict:
    config = yaml.safe_load(
        (REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    )
    for repo in config["repos"]:
        for hook in repo.get("hooks", []):
            if hook.get("id") == hook_id:
                return hook
    raise AssertionError(f"hook not found: {hook_id}")


def _workflow_paths(name: str) -> list[str]:
    data = yaml.safe_load(
        (REPO_ROOT / ".github/workflows" / name).read_text(encoding="utf-8")
    )
    trigger = data.get(True, data.get("on", {}))
    return list(trigger["pull_request"]["paths"])


def _matches(hook_id: str, paths: list[str]) -> list[str]:
    pattern = _precommit_hook(hook_id).get("files")
    assert pattern, f"{hook_id} must declare files:"
    return [path for path in paths if not re.search(pattern, path)]


def test_swedish_lid_matrix_triggers_both_workflows() -> None:
    expected = "tests/fixtures/g2p/swedish_lid_matrix.json"
    assert any(
        re.fullmatch(pattern.replace("**", ".*"), expected)
        for pattern in _workflow_paths("sync-gates.yml")
    )
    assert "'**/swedish_lid_matrix.json'" in (
        REPO_ROOT / ".github/workflows/ci.yml"
    ).read_text(encoding="utf-8")


def test_benchmark_baselines_trigger_benchmark_sanity() -> None:
    paths = [
        "tests/fixtures/audio-mos-baseline.json",
        "tests/fixtures/bundle-size-baseline.json",
        "tests/fixtures/memory-baseline.json",
        "tests/fixtures/multi-runtime-rtf-baseline.json",
        "tests/fixtures/c-api/audio-regression-baseline.json",
        "tests/fixtures/g2p/audio-regression-baseline.json",
    ]
    assert _matches("benchmark-json-sanity", paths) == []


def test_srt_parity_tests_trigger_srt_gate() -> None:
    paths = [
        "src/python_run/tests/test_phoneme_timing.py",
        "src/csharp/PiperPlus.Core.Tests/TimingWriterTests.cs",
        "src/go/piperplus/timing_test.go",
        "src/wasm/openjtalk-web/test/js/test-phoneme-timing.js",
        "src/cpp/tests/test_phoneme_timing_text_path.cpp",
    ]
    assert _matches("srt-rounding-parity", paths) == []


def test_swift_g2p_sources_trigger_swift_contract() -> None:
    paths = [
        "Sources/PiperPlusG2P/PUAMap.swift",
        "Sources/PiperPlusG2P/Phonemizer.swift",
    ]
    assert _matches("swift-g2p-contract", paths) == []


def test_secret_path_hook_covers_executable_variants() -> None:
    paths = [
        "docker/python-inference/Dockerfile.cpu",
        "docker/cpp-inference/Dockerfile.test",
        "scripts/speak.ps1",
        "scripts/speak.bat",
        "notebooks/finetune.ipynb",
    ]
    assert _matches("secret-path-reference", paths) == []
    assert all(secret_gate._is_executable_file(REPO_ROOT / path) for path in paths)


def test_skip_reason_hook_covers_root_test_trees() -> None:
    assert _matches(
        "pytest-skip-reason",
        ["tests/scripts/test_example.py", "test/unit_test.py"],
    ) == []
    assert {"tests", "test"} <= set(skip_gate.TEST_ROOTS)


def test_migration_changelog_parity_triggers_on_the_version_it_reads() -> None:
    """The gate compares CHANGELOG against VERSION and pyproject.toml."""
    assert _matches("migration-changelog-parity", ["VERSION", "pyproject.toml"]) == []
