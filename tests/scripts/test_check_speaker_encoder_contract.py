"""Tests for scripts/check_speaker_encoder_contract.py.

Issue #1060: the gate only checked that each per-runtime test FILE existed,
so emptying the Rust golden test and the Go test left it green. It now reads
the runtime tables of ``docs/reference/speaker-encoder-contract.md`` and asks
each listed file, in code (not comments, docstrings or messages), to declare a
test, name the fixture path and read a fixture key.

Each case copies the real files into a temporary repository, changes one
thing, and runs the gate as a script there, so the same test runs against the
gate before and after the fix.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACT = "docs/reference/speaker-encoder-contract.md"
FIXTURE = "test/fixtures/speaker_encoder_golden.json"
SCRIPTS = (
    "scripts/check_speaker_encoder_contract.py",
    "scripts/platform_utils.py",
    "scripts/gate_source.py",
)
RUST_GOLDEN = "src/rust/piper-core/tests/test_speaker_encoder_golden.rs"
GO_GOLDEN = "src/go/piperplus/speaker_encoder_test.go"
CS_GOLDEN = "src/csharp/PiperPlus.Core.Tests/SpeakerEncoderTests.cs"
PY_E2E = "test/test_speaker_encoder_e2e.py"
GO_E2E = "src/go/piperplus/speaker_encoder_e2e_test.go"

_MD_PATH = re.compile(r"`([\w./-]+\.(?:py|rs|go|cs|js|cpp))`")


def _listed_paths() -> list[str]:
    text = (REPO_ROOT / CONTRACT).read_text(encoding="utf-8")
    return sorted({p for p in _MD_PATH.findall(text) if (REPO_ROOT / p).is_file()})


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    for rel in (*SCRIPTS, CONTRACT, FIXTURE, *_listed_paths()):
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, dest)
    return tmp_path


def _run(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(root / SCRIPTS[0])],
        capture_output=True,
        text=True,
        cwd=root,
        check=False,
    )


def _write(root: Path, rel: str, text: str) -> None:
    (root / rel).write_text(text, encoding="utf-8")


def test_the_repository_passes(repo: Path) -> None:
    result = _run(repo)
    assert result.returncode == 0, result.stderr


def test_the_live_repository_passes() -> None:
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / SCRIPTS[0])],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_emptying_the_rust_and_go_golden_tests_fails(repo: Path) -> None:
    # The reproduction in Issue #1060.
    _write(repo, RUST_GOLDEN, "")
    _write(repo, GO_GOLDEN, "")
    result = _run(repo)
    assert result.returncode == 1
    assert RUST_GOLDEN in result.stderr
    assert GO_GOLDEN in result.stderr


def test_test_declarations_left_only_in_comments_fail(repo: Path) -> None:
    _write(
        repo,
        RUST_GOLDEN,
        "//! Reads test/fixtures/speaker_encoder_golden.json (mel_filterbank).\n"
        "// #[test]\n"
        "// fn mel_filterbank_matches_fixture() {}\n"
        'const FIXTURE: &str = "speaker_encoder_golden.json";\n',
    )
    result = _run(repo)
    assert result.returncode == 1
    assert RUST_GOLDEN in result.stderr


def test_a_fixture_named_only_in_a_comment_and_a_message_fails(repo: Path) -> None:
    _write(
        repo,
        GO_GOLDEN,
        "package piperplus\n\n"
        'import "testing"\n\n'
        "// Loads speaker_encoder_golden.json and checks mel_filterbank.\n"
        "func TestHannWindow(t *testing.T) {\n"
        '\tt.Log("cannot load speaker_encoder_golden.json: mel_filterbank skipped")\n'
        "}\n",
    )
    result = _run(repo)
    assert result.returncode == 1
    assert GO_GOLDEN in result.stderr


def test_an_e2e_test_that_names_the_gate_only_in_its_docstring_fails(
    repo: Path,
) -> None:
    _write(
        repo,
        PY_E2E,
        '"""Reads test/fixtures/speaker_encoder_golden.json["e2e_cosine_gate"]."""\n\n'
        "\n"
        "def test_e2e_cosine():\n"
        '    path = "test/fixtures/speaker_encoder_golden.json"\n'
        "    assert path\n",
    )
    result = _run(repo)
    assert result.returncode == 1
    assert PY_E2E in result.stderr


def test_a_layer2_test_that_does_not_read_the_fixture_fails(repo: Path) -> None:
    _write(
        repo,
        GO_E2E,
        "package piperplus\n\n"
        'import "testing"\n\n'
        "// e2e_cosine_gate of speaker_encoder_golden.json\n"
        "func TestSpeakerEncoderE2ECosine(t *testing.T) {\n"
        '\tt.Skip("e2e_cosine_gate not active")\n'
        "}\n",
    )
    result = _run(repo)
    assert result.returncode == 1
    assert GO_E2E in result.stderr


def _drop_row(root: Path, path: str) -> None:
    md = root / CONTRACT
    lines = md.read_text(encoding="utf-8").split("\n")
    kept = [
        line for line in lines if not (line.startswith("|") and f"`{path}`" in line)
    ]
    assert len(kept) == len(lines) - 1
    md.write_text("\n".join(kept), encoding="utf-8")


def test_a_runtime_row_removed_from_the_md_table_fails(repo: Path) -> None:
    _drop_row(repo, CS_GOLDEN)
    result = _run(repo)
    assert result.returncode == 1
    assert "C#" in result.stderr


def test_a_md_row_naming_a_missing_test_fails(repo: Path) -> None:
    md = repo / CONTRACT
    md.write_text(
        md.read_text(encoding="utf-8").replace(
            f"`{CS_GOLDEN}`",
            "`src/csharp/PiperPlus.Core.Tests/SpeakerEncoderGoldenTests.cs`",
        ),
        encoding="utf-8",
    )
    result = _run(repo)
    assert result.returncode == 1
    assert "SpeakerEncoderGoldenTests.cs" in result.stderr


def test_a_md_without_the_runtime_tables_fails(repo: Path) -> None:
    md = repo / CONTRACT
    text = md.read_text(encoding="utf-8")
    md.write_text(text.replace("runtime status", "status"), encoding="utf-8")
    result = _run(repo)
    assert result.returncode == 1
