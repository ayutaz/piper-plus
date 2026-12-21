"""Meta-tests for scripts/check_swift_g2p_contract.py.

The gate used to check the contract against itself only: renaming
``piper_plus_g2p_available_languages`` in ``ffi.rs`` or adding ``"de"`` to
``[default_languages].rule_based`` still printed OK (Issue #1060). It now
reads the extern "C" functions and ``default_languages()`` from the Rust FFI,
and the FFI calls of the Swift wrapper, with comments and strings removed.

Each test copies the gate and the files it reads into a temporary tree and
runs the script there, so the same test runs against any version of it.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = "scripts/check_swift_g2p_contract.py"
CONTRACT = "docs/spec/swift-g2p-contract.toml"
FFI = "src/rust/piper-plus-g2p/src/ffi.rs"
SWIFT_DIR = "Sources/PiperPlusG2P"
COPIED = [
    SCRIPT,
    "scripts/gate_source.py",
    "scripts/platform_utils.py",
    CONTRACT,
    FFI,
    "src/python/g2p/piper_plus_g2p/data/pua.json",
]


def _run(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(root / SCRIPT)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    for rel in COPIED:
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, dest)
    shutil.copytree(REPO_ROOT / SWIFT_DIR, tmp_path / SWIFT_DIR)
    return tmp_path


def _edit(root: Path, rel: str, old: str, new: str) -> None:
    path = root / rel
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{old!r} not in {rel}"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def _fails(root: Path, *needles: str) -> str:
    result = _run(root)
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    for needle in needles:
        assert needle in output, (needle, output)
    return output


def test_the_repository_passes() -> None:
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / SCRIPT)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_an_unchanged_copy_passes(repo: Path) -> None:
    result = _run(repo)
    assert result.returncode == 0, result.stdout + result.stderr


# ---- Issue #1060: the reproduced edits ------------------------------------


def test_a_renamed_ffi_function_fails(repo: Path) -> None:
    _edit(
        repo,
        FFI,
        'extern "C" fn piper_plus_g2p_available_languages(',
        'extern "C" fn piper_plus_g2p_list_languages(',
    )
    _fails(repo, "piper_plus_g2p_available_languages", "piper_plus_g2p_list_languages")


def test_a_default_language_the_ffi_does_not_register_fails(repo: Path) -> None:
    _edit(
        repo,
        CONTRACT,
        'rule_based = ["es", "fr", "pt", "pt-PT", "sv", "ko"]',
        'rule_based = ["es", "fr", "pt", "pt-PT", "sv", "ko", "de"]',
    )
    _fails(repo, "'de'")


# ---- prose must not satisfy the check -------------------------------------


def test_an_extern_fn_left_only_in_a_comment_fails(repo: Path) -> None:
    _edit(
        repo,
        FFI,
        'pub unsafe extern "C" fn piper_plus_g2p_available_languages(',
        '// pub unsafe extern "C" fn piper_plus_g2p_available_languages(\n'
        'pub unsafe extern "C" fn piper_plus_g2p_list_languages(',
    )
    _fails(repo, "piper_plus_g2p_available_languages")


def test_an_extern_fn_left_only_in_a_string_fails(repo: Path) -> None:
    _edit(
        repo,
        FFI,
        'pub unsafe extern "C" fn piper_plus_g2p_available_languages(',
        'const _OLD: &str = r#"pub unsafe extern "C" fn piper_plus_g2p_available_languages("#;\n'
        'pub unsafe extern "C" fn piper_plus_g2p_list_languages(',
    )
    _fails(repo, "piper_plus_g2p_available_languages")


def test_a_default_language_left_only_in_a_comment_fails(repo: Path) -> None:
    _edit(
        repo,
        FFI,
        '    #[cfg(feature = "korean")]\n    langs.push("ko");\n',
        '    // langs.push("ko");\n',
    )
    _fails(repo, "'ko'")


def test_a_language_literal_outside_default_languages_does_not_count(
    repo: Path,
) -> None:
    # new_phonemizer() still matches "ko"; only default_languages() counts.
    _edit(
        repo,
        FFI,
        '    #[cfg(feature = "korean")]\n    langs.push("ko");\n',
        "",
    )
    _fails(repo, "'ko'")


# ---- the other directions -------------------------------------------------


def test_an_ffi_function_missing_from_the_contract_fails(repo: Path) -> None:
    path = repo / FFI
    path.write_text(
        path.read_text(encoding="utf-8")
        + '\n#[unsafe(no_mangle)]\npub extern "C" fn piper_plus_g2p_version() -> u32 {\n    1\n}\n',
        encoding="utf-8",
    )
    _fails(repo, "piper_plus_g2p_version")


def test_a_conditional_language_whose_features_drift_fails(repo: Path) -> None:
    _edit(
        repo,
        FFI,
        '    #[cfg(all(feature = "chinese", feature = "bundled-dicts"))]\n    langs.push("zh");',
        '    #[cfg(feature = "chinese")]\n    langs.push("zh");',
    )
    _fails(repo, "zh", "bundled-dicts")


def test_a_rule_based_language_gated_by_a_dictionary_fails(repo: Path) -> None:
    _edit(
        repo,
        FFI,
        '    #[cfg(feature = "spanish")]\n    langs.push("es");',
        '    #[cfg(all(feature = "spanish", feature = "bundled-dicts"))]\n    langs.push("es");',
    )
    _fails(repo, "es")


def test_a_swift_call_to_an_unknown_function_fails(repo: Path) -> None:
    _edit(
        repo,
        f"{SWIFT_DIR}/Phonemizer.swift",
        "piper_plus_g2p_available_languages(handle)",
        "piper_plus_g2p_languages(handle)",
    )
    _fails(repo, "piper_plus_g2p_languages")


def test_a_swift_call_left_only_in_a_comment_fails(repo: Path) -> None:
    _edit(
        repo,
        f"{SWIFT_DIR}/Phonemizer.swift",
        "        piper_plus_g2p_free(handle)\n",
        "        // piper_plus_g2p_free(handle)\n",
    )
    _fails(repo, "piper_plus_g2p_free")
