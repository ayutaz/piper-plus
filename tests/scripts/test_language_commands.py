"""The new-language commands cover every runtime and point at real files.

Regression focus (Issue #1029): `.claude/commands/add-language.md` and
`.claude/commands/review-language.md` listed Python / Rust / C++ / C# /
JS-WASM but had no step or reviewer for the Go module
(`src/go/phonemize/`), the Kotlin/Android G2P (`android/piper-plus-g2p/`)
or the Swift G2P (`Sources/PiperPlusG2P/`). Adding a language by following
them left those three runtimes behind, and nothing failed.

The checks also keep the documents honest about paths: a backtick span that
names a concrete repo-relative path must exist, so a moved or renamed file
shows up here instead of in the next language PR. Spans with placeholders
(`$ARGUMENTS`, `<lang>`, `{...}`, `[Lang]`) are templates and are skipped.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
COMMANDS_DIR = REPO_ROOT / ".claude" / "commands"
COMMAND_FILES = [
    COMMANDS_DIR / "add-language.md",
    COMMANDS_DIR / "review-language.md",
]

REQUIRED_RUNTIME_DIRS = [
    "src/go/phonemize",
    "android/piper-plus-g2p",
    "Sources/PiperPlusG2P",
]

# A span holding any of these is a template, not a concrete path.
PLACEHOLDER_MARKERS = ("$", "<", ">", "{", "}", "[", "]", "*", "...")

FENCED_BLOCK = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)
BACKTICK_SPAN = re.compile(r"`([^`\n]+)`")
MEMORY_REFERENCE = re.compile(r"feedback_[a-z_]+")


def _top_level_entries() -> set[str]:
    return {entry.name for entry in REPO_ROOT.iterdir()}


def concrete_repo_paths(text: str) -> list[str]:
    """Inline backtick spans that name a concrete repo-relative path.

    Fenced code blocks are dropped first: their comments may use
    package-relative names. A span counts when it has no whitespace, contains
    a ``/``, has no placeholder marker, and its first component is a top-level
    entry of the repository (so package-relative names like ``encode/pua.py``
    are left alone). A pytest node id suffix (``::test_x``) is dropped.
    """
    top_level = _top_level_entries()
    paths: list[str] = []
    for span in BACKTICK_SPAN.findall(FENCED_BLOCK.sub("", text)):
        candidate = span.strip().split("::", 1)[0]
        if not candidate or any(ch.isspace() for ch in candidate):
            continue
        if "/" not in candidate:
            continue
        if any(marker in candidate for marker in PLACEHOLDER_MARKERS):
            continue
        if candidate.split("/", 1)[0] not in top_level:
            continue
        paths.append(candidate)
    return paths


@pytest.fixture(params=COMMAND_FILES, ids=lambda p: p.name)
def command_file(request) -> Path:
    path: Path = request.param
    assert path.is_file(), f"missing command file: {path}"
    return path


@pytest.mark.parametrize("runtime_dir", REQUIRED_RUNTIME_DIRS)
def test_command_covers_runtime(command_file: Path, runtime_dir: str) -> None:
    text = command_file.read_text(encoding="utf-8")
    assert runtime_dir in text, (
        f"{command_file.name} has no step for {runtime_dir}; a new language "
        "would be left out of that runtime"
    )


def test_concrete_paths_exist(command_file: Path) -> None:
    text = command_file.read_text(encoding="utf-8")
    missing = [p for p in concrete_repo_paths(text) if not (REPO_ROOT / p).exists()]
    assert not missing, f"{command_file.name} names paths that do not exist: {missing}"


def test_no_private_memory_references(command_file: Path) -> None:
    text = command_file.read_text(encoding="utf-8")
    found = MEMORY_REFERENCE.findall(text)
    assert not found, (
        f"{command_file.name} refers to memory files that are not in the repo "
        f"({found}); write the rule itself instead"
    )


def test_path_extraction_skips_templates() -> None:
    text = (
        "`src/go/phonemize/pua.go` `src/go/phonemize/$ARGUMENTS.go` "
        "`src/go/phonemize/<lang>.go` `encode/pua.py` `cd src/go && go test` "
        "`src/python/g2p/tests/test_input_contract.py::test_x`\n"
        "```python\n# `src/not/a/real/file.py`\n```\n"
    )
    assert concrete_repo_paths(text) == [
        "src/go/phonemize/pua.go",
        "src/python/g2p/tests/test_input_contract.py",
    ]
