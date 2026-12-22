"""Every environment variable the C API header names is read by the C++ code.

``src/cpp/piper_plus.h`` told C API callers to select the OpenJTalk
dictionary with ``PIPER_PLUS_OPENJTALK_DICT_DIR``, a name no code has ever
read (it began as ``PIPER_OPENJTALK_DICT_DIR`` and was renamed with the other
variables in v2.0). The C++ runtime reads ``OPENJTALK_DICTIONARY_PATH``, like
the C#, Go and Rust runtimes, so a caller following the header got no
dictionary and no error.

This test reads the header's backticked ``PIPER_PLUS_*`` / ``OPENJTALK_*``
names and requires each to be passed to the C++ code as a string literal
(``getenv("NAME")`` or a named constant holding it).
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CPP_DIR = REPO_ROOT / "src" / "cpp"
HEADER = CPP_DIR / "piper_plus.h"

# `PIPER_PLUS_FOO` in a comment. Macros such as PIPER_PLUS_OK are not
# backticked in prose and are not environment variables.
_BACKTICKED_ENV = re.compile(r"`((?:PIPER_PLUS|OPENJTALK)_[A-Z0-9_]+)`")
# Macros / enum values of the header that a backticked mention may name.
_HEADER_SYMBOLS = re.compile(r"#define\s+([A-Z0-9_]+)|\b([A-Z0-9_]+)\s*=")


def _header_env_names() -> set[str]:
    text = HEADER.read_text(encoding="utf-8")
    symbols = {a or b for a, b in _HEADER_SYMBOLS.findall(text)}
    return {name for name in _BACKTICKED_ENV.findall(text) if name not in symbols}


def _cpp_string_literals() -> set[str]:
    literals: set[str] = set()
    for path in CPP_DIR.iterdir():
        if path.suffix not in {".c", ".cpp", ".hpp", ".h"}:
            continue
        literals.update(
            re.findall(r'"([A-Z0-9_]+)"', path.read_text(encoding="utf-8"))
        )
    return literals


def test_header_names_environment_variables() -> None:
    # The header documents at least the auxiliary dictionary path; an empty
    # set would mean the pattern stopped matching and the test checks nothing.
    assert "PIPER_PLUS_DICTIONARIES_PATH" in _header_env_names()


def test_every_header_environment_variable_is_read_by_cpp() -> None:
    literals = _cpp_string_literals()
    unread = sorted(name for name in _header_env_names() if name not in literals)
    assert not unread, (
        f"src/cpp/piper_plus.h names {unread}, but no file in src/cpp reads "
        "it; name the variable the code reads (e.g. OPENJTALK_DICTIONARY_PATH)"
    )
