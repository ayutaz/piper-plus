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


def test_ort_msrv_job_combines_the_two_ort_crates_at_1_92():
    text = WORKFLOW.read_text(encoding="utf-8")
    msrv = text.split("\n  check:\n", 1)[0]
    assert "name: MSRV (ORT crates, Rust 1.92)" in msrv
    assert 'toolchain: "1.92"' in msrv
    assert "cargo check --locked -p piper-plus -p piper-plus-cli" in msrv
    assert "crate: piper-plus-g2p" not in msrv


def test_existing_g2p_msrv_matrix_remains_in_place():
    text = (ROOT / ".github" / "workflows" / "g2p-rust-ci.yml").read_text(
        encoding="utf-8"
    )
    assert "toolchain: [stable, \"1.88\"]" in text
    assert "cargo test -p piper-plus-g2p --all-features" in text
