"""The environment variable reference documents only variables some code reads.

``docs/getting-started/environment-variables.md`` described
``PIPER_PLUS_CUSTOM_DICT_PATH`` as the directory of the custom text-replacement
dictionaries. Only the Go helper ``phonemize.FindDefaultDicts`` read it, and no
CLI, library entry point or other runtime ever called that helper, so setting
the variable had no effect anywhere. The helper and the entry were removed.

Every ``### NAME`` section must now either name a variable that a runtime,
G2P package, training script or Docker entry point reads (the name appears
in non-test code under ``src/`` or ``docker/``), or say it is retired.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DOC = REPO_ROOT / "docs" / "getting-started" / "environment-variables.md"

# Operating-system variables the document explains how to set; piper-plus
# code does not read them itself.
OS_VARIABLES = {"LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"}

_SECTION = re.compile(r"^### ([A-Z][A-Z0-9_]+)\b.*?$", re.MULTILINE)

# Non-test code only: a variable read by a test alone is not a user setting.
_PATHSPEC = [
    "src",
    "docker",
    ":(exclude)*.md",
    ":(exclude)**/tests/**",
    ":(exclude)**/test/**",
    ":(exclude)*_test.go",
    ":(exclude)**/*Tests/**",
    ":(exclude)**/test_*.py",
]


def _sections() -> dict[str, str]:
    text = DOC.read_text(encoding="utf-8")
    matches = list(_SECTION.finditer(text))
    sections = {}
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections[match.group(1)] = text[match.end() : end]
    return sections


def _read_by_code(name: str) -> bool:
    result = subprocess.run(
        ["git", "grep", "-l", "-w", "-F", name, "--", *_PATHSPEC],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return bool(result.stdout.strip())


def test_document_has_sections() -> None:
    assert "OPENJTALK_DICTIONARY_PATH" in _sections()


def test_every_documented_variable_is_read_or_retired() -> None:
    unread = [
        name
        for name, body in _sections().items()
        if name not in OS_VARIABLES
        and "**Retired**" not in body
        and not _read_by_code(name)
    ]
    assert not unread, (
        f"{DOC.relative_to(REPO_ROOT)} documents {unread}, but no non-test "
        "code under src/ or docker/ reads them; wire them up, or mark them "
        "**Retired**"
    )


def test_custom_dict_path_variable_is_gone() -> None:
    # Custom dictionaries are passed explicitly (--custom-dict, the
    # libraries' custom dictionary arguments); no runtime discovers them
    # from a directory named by an environment variable.
    assert "PIPER_PLUS_CUSTOM_DICT_PATH" not in _sections()
    assert not _read_by_code("PIPER_PLUS_CUSTOM_DICT_PATH")
