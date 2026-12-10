"""Contract tests for Rust package MSRV metadata and CI coverage."""

import tomllib
from pathlib import Path


ROOT = Path(__file__).parents[2]
RUST = ROOT / "src" / "rust"
WORKFLOW = ROOT / ".github" / "workflows" / "rust-tests.yml"


def _package(name: str) -> dict:
    for path in RUST.glob("*/Cargo.toml"):
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        if data.get("package", {}).get("name") == name:
            return data["package"]
    raise AssertionError(f"package not found: {name}")


def test_ort_packages_declare_the_dependency_msrv():
    assert _package("piper-plus")["rust-version"] == "1.92"
    assert _package("piper-plus-cli")["rust-version"] == "1.92"
    assert _package("piper-plus-python")["rust-version"] == "1.92"


def test_g2p_keeps_workspace_msrv_and_wasm_matches_ort_dependency():
    assert _package("piper-plus-g2p")["rust-version"] == {"workspace": True}
    assert _package("piper-plus-wasm")["rust-version"] == "1.92"


def test_msrv_job_checks_all_three_crates_with_pinned_toolchains():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "name: MSRV" in text
    assert "piper-plus-g2p" in text and 'toolchain: "1.88"' in text
    assert "piper-plus" in text and 'toolchain: "1.92"' in text
    assert "piper-plus-cli" in text and 'toolchain: "1.92"' in text
