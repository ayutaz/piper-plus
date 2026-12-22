#!/usr/bin/env python3
"""Verify that every runtime's PUA mapping matches pua.json byte-for-byte.

This script is the CI gate that prevents the multi-codepoint regression
documented in docs/spec/pua-contract.toml. It parses each runtime's
hardcoded PUA table and compares it against the canonical pua.json.

Runtimes covered:
  - Python (src/python_run/piper_plus/phonemize/token_mapper.py)
  - Python G2P (src/python/g2p/piper_plus_g2p/encode/pua.py -- loads pua.json)
  - Rust (src/rust/piper-plus-g2p/src/token_map.rs)
  - Go (src/go/phonemize/pua.go)
  - JavaScript / WASM (src/wasm/g2p/src/pua-map.js)
  - C# (src/csharp/PiperPlus.Core/Mapping/OpenJTalkToPiperMapping.cs)
  - Swift (Sources/PiperPlusG2P/PUAMap.swift)
  - C++ (src/cpp/phoneme_parser.cpp -- kPuaTokenTable, used by the [[ ]]
    notation and the raw phoneme input)

Secondary tables (#1084), copies kept next to a runtime's main table:
  - C++ timing names (src/cpp/timing_helpers.hpp -- puaToPhonemeMap, the
    codepoint -> name table of the timing output). Must list every entry.
  - C++ OpenJTalk (src/cpp/openjtalk_phonemize_utils.cpp -- phonemeToPua) and
    Python legacy (src/python/jp_phoneme_map.py -- PHONEME_TO_PUA). Japanese
    only, so they may omit tokens, but every token they list must be in
    pua.json with the same codepoint.
  - Per-language named constants (LANGUAGE_CONSTANT_FILES -- the C++, Rust
    and WASM phonemizers of zh / ko / sv / fr / es / pt keep codepoints as
    `PUA_PH = 0xE020; // pʰ`). Each must be a pua.json codepoint, and the
    comment must start with that codepoint's token.

Exit codes:
  0 -- all runtimes match pua.json
  1 -- at least one mismatch (CI-fatal)

Usage:
  python scripts/check_pua_consistency.py [--verbose] [--check-version]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

CANONICAL = REPO_ROOT / "src/python/g2p/piper_plus_g2p/data/pua.json"

PYTHON_RUNTIME = REPO_ROOT / "src/python_run/piper_plus/phonemize/token_mapper.py"
PYTHON_G2P_PUA = REPO_ROOT / "src/python/g2p/piper_plus_g2p/encode/pua.py"
RUST_TOKEN_MAP = REPO_ROOT / "src/rust/piper-plus-g2p/src/token_map.rs"
GO_PUA = REPO_ROOT / "src/go/phonemize/pua.go"
JS_PUA = REPO_ROOT / "src/wasm/g2p/src/pua-map.js"
CSHARP_PUA = REPO_ROOT / "src/csharp/PiperPlus.Core/Mapping/OpenJTalkToPiperMapping.cs"
SWIFT_PUA = REPO_ROOT / "Sources/PiperPlusG2P/PUAMap.swift"
CPP_PUA = REPO_ROOT / "src/cpp/phoneme_parser.cpp"
CPP_TIMING_NAMES = REPO_ROOT / "src/cpp/timing_helpers.hpp"
CPP_OPENJTALK_PUA = REPO_ROOT / "src/cpp/openjtalk_phonemize_utils.cpp"
PYTHON_JP_PHONEME_MAP = REPO_ROOT / "src/python/jp_phoneme_map.py"

# Language phonemizers that declare their PUA codepoints as named constants
# (#1084 item 7). The tables above do not cover them.
LANGUAGE_CONSTANT_FILES: tuple[Path, ...] = tuple(
    REPO_ROOT / rel
    for rel in (
        "src/cpp/chinese_phonemize.cpp",
        "src/cpp/korean_phonemize.cpp",
        "src/cpp/swedish_phonemize.cpp",
        "src/cpp/french_phonemize.cpp",
        "src/cpp/spanish_phonemize.cpp",
        "src/cpp/portuguese_phonemize.cpp",
        "src/rust/piper-plus-g2p/src/korean.rs",
        "src/rust/piper-plus-g2p/src/french.rs",
        "src/rust/piper-plus-g2p/src/spanish.rs",
        "src/rust/piper-plus-g2p/src/portuguese.rs",
        "src/rust/piper-core/src/phonemize/korean.rs",
        "src/rust/piper-core/src/phonemize/french.rs",
        "src/rust/piper-core/src/phonemize/spanish.rs",
        "src/rust/piper-core/src/phonemize/portuguese.rs",
        "src/wasm/g2p/src/ko/index.js",
        "src/wasm/g2p/src/fr/index.js",
        "src/wasm/g2p/src/es/index.js",
        "src/wasm/g2p/src/pt/index.js",
    )
)


# Runtimes whose table is pua.json itself, read at import time. Only these may
# parse to 0 entries; for every other runtime 0 entries means the parser no
# longer understands the file, which must fail rather than skip (#1047).
DYNAMIC_RUNTIMES = frozenset({"Python G2P (pua.py)"})


def _rel(path: Path) -> str:
    """Return ``path`` relative to the repository root when it is inside it.

    The result always uses ``/`` so the keys and messages are the same on
    Windows, where ``str(Path)`` would join the parts with ``\\``.
    """
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _read_table(path: Path) -> str:
    """Read a runtime table, stopping the gate with a message if it is missing."""
    if not path.is_file():
        raise SystemExit(f"PUA table not found: {_rel(path)}")
    return path.read_text(encoding="utf-8")


def load_canonical() -> tuple[int, dict[str, int]]:
    """Return (compat_version, {token: codepoint_int})."""
    data = json.loads(CANONICAL.read_text(encoding="utf-8"))
    version = int(data["version"])
    mapping = {entry["token"]: int(entry["codepoint"], 16) for entry in data["entries"]}
    return version, mapping


# ---------------------------------------------------------------------------
# Per-runtime parsers
# ---------------------------------------------------------------------------

# Each parser returns (pua_version_or_None, {token: codepoint_int}).
# Token strings are returned with all backslash escapes resolved to the
# corresponding Unicode characters so they can be compared with pua.json.


_UNICODE_ESCAPE_RE = re.compile(r"\\u([0-9A-Fa-f]{4})")
_HEX_ESCAPE_RE = re.compile(r"\\x([0-9A-Fa-f]{2})")
_RUST_ESCAPE_RE = re.compile(r"\\u\{([0-9A-Fa-f]+)\}")


def _decode_string_literal(literal: str, *, rust: bool = False) -> str:
    """Decode a string literal body (between quotes) into the actual string.

    Handles \\uXXXX (Python/JS/C#/Go), \\u{XXXX} (Rust), and \\xXX. Native
    multi-byte UTF-8 characters are preserved as-is.
    """
    if rust:
        literal = _RUST_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), literal)
    literal = _UNICODE_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), literal)
    literal = _HEX_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), literal)
    return literal


# Backward-compatible alias
_decode_python_string_literal = _decode_string_literal


def parse_python_runtime() -> tuple[int | None, dict[str, int]]:
    """Parse FIXED_PUA_MAPPING from token_mapper.py."""
    text = _read_table(PYTHON_RUNTIME)
    # match `"token": 0xE000,` or `"token": 0xE000  # comment`
    pattern = re.compile(
        r'^\s*"((?:[^"\\]|\\.)+)":\s*0x([0-9A-Fa-f]+)\s*,', re.MULTILINE
    )
    mapping: dict[str, int] = {}
    for m in pattern.finditer(text):
        token = _decode_string_literal(m.group(1))
        codepoint = int(m.group(2), 16)
        # Only include PUA range entries
        if 0xE000 <= codepoint <= 0xF8FF:
            mapping[token] = codepoint
    return None, mapping


def parse_python_g2p() -> tuple[int | None, dict[str, int]]:
    """pua.py loads pua.json at import time, so we read PUA_COMPAT_VERSION only."""
    text = _read_table(PYTHON_G2P_PUA)
    m = re.search(r"PUA_COMPAT_VERSION\s*:\s*int\s*=\s*(\d+)", text)
    version = int(m.group(1)) if m else None
    return version, {}  # mapping is loaded dynamically; canonical equals itself


def parse_rust() -> tuple[int | None, dict[str, int]]:
    """Parse FIXED_PUA_MAP from token_map.rs."""
    text = _read_table(RUST_TOKEN_MAP)
    m = re.search(r"PUA_COMPAT_VERSION\s*:\s*u32\s*=\s*(\d+)", text)
    version = int(m.group(1)) if m else None

    # Tokens look like ("a:", 0xE000),  or ("\u{025b}\u{0303}", 0xE056),
    pattern = re.compile(
        r'\(\s*"((?:[^"\\]|\\.)+)"\s*,\s*0x([0-9A-Fa-f]+)\s*\)', re.MULTILINE
    )
    mapping: dict[str, int] = {}
    for m2 in pattern.finditer(text):
        token = _decode_string_literal(m2.group(1), rust=True)
        codepoint = int(m2.group(2), 16)
        if 0xE000 <= codepoint <= 0xF8FF:
            mapping[token] = codepoint
    return version, mapping


def parse_go() -> tuple[int | None, dict[str, int]]:
    """Parse fixedPUA from pua.go."""
    text = _read_table(GO_PUA)
    # Tokens look like:  "a:":       0xE000,  or  "ɛ̃":       0xE056,
    pattern = re.compile(
        r'^\s*"((?:[^"\\]|\\.)+)"\s*:\s*0x([0-9A-Fa-f]+)\s*,', re.MULTILINE
    )
    mapping: dict[str, int] = {}
    for m in pattern.finditer(text):
        token = _decode_string_literal(m.group(1))
        codepoint = int(m.group(2), 16)
        if 0xE000 <= codepoint <= 0xF8FF:
            mapping[token] = codepoint
    return None, mapping


# A PUA_MAP entry: the key is a bare identifier (`cl`), a double-quoted string
# (`"a:"`, `"t\u0283"`) or a single-quoted string (`'a:'`); the value is a
# double- or single-quoted string (`"\uE000"`). One entry per line, as written
# in pua-map.js; an entry the pattern misses is reported as MISSING.
_JS_ENTRY_RE = re.compile(
    r"""^\s*(?:"((?:[^"\\]|\\.)+)"|'((?:[^'\\]|\\.)+)'|([A-Za-z_$][\w$]*))"""
    r"""\s*:\s*(?:"((?:[^"\\]|\\.)*)"|'((?:[^'\\]|\\.)*)')""",
    re.MULTILINE,
)


def parse_js() -> tuple[int | None, dict[str, int]]:
    """Parse PUA_MAP from pua-map.js.

    Both quote styles are accepted. A missing PUA_MAP block, a key listed twice
    or a value that is not exactly one character stops the gate: each would
    otherwise hide a drift from the comparison (#1047).
    """
    text = _read_table(JS_PUA)
    m = re.search(r"PUA_COMPAT_VERSION\s*=\s*(\d+)", text)
    version = int(m.group(1)) if m else None

    # Match keys/values inside the export const PUA_MAP = { ... }; block.
    body_match = re.search(r"export const PUA_MAP\s*=\s*\{(.*?)\};", text, re.DOTALL)
    if not body_match:
        raise SystemExit(f"export const PUA_MAP not found in {_rel(JS_PUA)}")
    body = body_match.group(1)

    mapping: dict[str, int] = {}
    for m2 in _JS_ENTRY_RE.finditer(body):
        raw_key = next(g for g in m2.group(1, 2, 3) if g is not None)
        raw_value = m2.group(4) if m2.group(4) is not None else m2.group(5)
        token = _decode_string_literal(raw_key)
        value = _decode_string_literal(raw_value)
        if token in mapping:
            raise SystemExit(
                f"JavaScript PUA_MAP lists {token!r} twice ({_rel(JS_PUA)})"
            )
        if len(value) != 1:
            raise SystemExit(
                f"JavaScript PUA_MAP value for {token!r} is {value!r}, "
                f"expected one character ({_rel(JS_PUA)})"
            )
        mapping[token] = ord(value)
    return version, mapping


def parse_csharp() -> tuple[int | None, dict[str, int]]:
    """Parse TokenToChar from OpenJTalkToPiperMapping.cs."""
    text = _read_table(CSHARP_PUA)
    pattern = re.compile(
        r'\["((?:[^"\\]|\\.)+)"\]\s*=\s*\'((?:[^\'\\]|\\.)+)\'', re.MULTILINE
    )
    mapping: dict[str, int] = {}
    for m in pattern.finditer(text):
        token = _decode_string_literal(m.group(1))
        value = _decode_string_literal(m.group(2))
        if not value:
            continue
        codepoint = ord(value[0])
        if 0xE000 <= codepoint <= 0xF8FF:
            mapping[token] = codepoint
    return None, mapping


def parse_swift() -> tuple[int | None, dict[str, int]]:
    """Parse fixedMap from PUAMap.swift.

    Swift tuple syntax `("a:", 0xE000)` matches the Rust syntax exactly,
    so we reuse the same regex + the Rust escape handler (`\\u{XXXX}`).
    """
    text = _read_table(SWIFT_PUA)

    # `public static let compatVersion: UInt32 = 2`
    m = re.search(r"compatVersion\s*:\s*UInt32\s*=\s*(\d+)", text)
    version = int(m.group(1)) if m else None

    pattern = re.compile(
        r'\(\s*"((?:[^"\\]|\\.)+)"\s*,\s*0x([0-9A-Fa-f]+)\s*\)', re.MULTILINE
    )
    mapping: dict[str, int] = {}
    for m2 in pattern.finditer(text):
        token = _decode_string_literal(m2.group(1), rust=True)
        codepoint = int(m2.group(2), 16)
        if 0xE000 <= codepoint <= 0xF8FF:
            mapping[token] = codepoint
    return version, mapping


def parse_cpp() -> tuple[int | None, dict[str, int]]:
    """Parse kPuaTokenTable from phoneme_parser.cpp.

    Entries look like `{"a:", 0xE000},` or `{"t\\u0283", 0xE054},`. Only the
    body of the kPuaTokenTable initializer is read. A missing table is an
    error, not an empty mapping: an empty mapping would skip the comparison.
    """
    text = _read_table(CPP_PUA)
    body_match = re.search(r"kPuaTokenTable\s*=\s*\{(.*?)\n\};", text, re.DOTALL)
    if not body_match:
        raise SystemExit(f"kPuaTokenTable not found in {_rel(CPP_PUA)}")
    pattern = re.compile(
        r'\{\s*"((?:[^"\\]|\\.)+)"\s*,\s*0x([0-9A-Fa-f]+)\s*\}', re.MULTILINE
    )
    mapping: dict[str, int] = {}
    for m in pattern.finditer(body_match.group(1)):
        token = _decode_string_literal(m.group(1))
        codepoint = int(m.group(2), 16)
        if token in mapping:
            raise SystemExit(f"C++ kPuaTokenTable lists {token!r} twice")
        mapping[token] = codepoint
    return None, mapping


def _table_body(path: Path, pattern: str, name: str) -> str:
    """Return the initializer body ``pattern`` captures, or stop the gate."""
    match = re.search(pattern, _read_table(path), re.DOTALL)
    if not match:
        raise SystemExit(f"{name} not found in {_rel(path)}")
    return match.group(1)


def _add_unique(mapping: dict[str, int], token: str, codepoint: int, name: str) -> None:
    """Add one entry, stopping the gate on a token or codepoint listed twice.

    A dict would keep the last of two entries and still compare equal, which
    hides the duplicate the source carries.
    """
    if token in mapping:
        raise SystemExit(f"{name} lists {token!r} twice")
    if codepoint in mapping.values():
        raise SystemExit(f"{name} lists U+{codepoint:04X} twice")
    mapping[token] = codepoint


def parse_cpp_timing_names() -> tuple[int | None, dict[str, int]]:
    """Parse puaToPhonemeMap from timing_helpers.hpp (codepoint -> name).

    Entries look like `{0xE000, "a:"},` or `{0xE054, "t\\u0283"},`. The
    result is turned around to {token: codepoint} to compare with pua.json.
    """
    body = _table_body(
        CPP_TIMING_NAMES,
        r"puaToPhonemeMap\(\)\s*\{.*?kMap\s*=\s*\{(.*?)\};",
        "puaToPhonemeMap",
    )
    pattern = re.compile(r'\{\s*0x([0-9A-Fa-f]+)\s*,\s*"((?:[^"\\]|\\.)+)"\s*\}')
    mapping: dict[str, int] = {}
    for m in pattern.finditer(body):
        token = _decode_string_literal(m.group(2))
        _add_unique(mapping, token, int(m.group(1), 16), "C++ puaToPhonemeMap")
    return None, mapping


def parse_cpp_openjtalk() -> tuple[int | None, dict[str, int]]:
    """Parse phonemeToPua from openjtalk_phonemize_utils.cpp (`{"a:", 0xE000}`)."""
    body = _table_body(
        CPP_OPENJTALK_PUA, r"phonemeToPua\s*=\s*\{(.*?)\};", "phonemeToPua"
    )
    pattern = re.compile(r'\{\s*"((?:[^"\\]|\\.)+)"\s*,\s*0x([0-9A-Fa-f]+)\s*\}')
    mapping: dict[str, int] = {}
    for m in pattern.finditer(body):
        token = _decode_string_literal(m.group(1))
        _add_unique(mapping, token, int(m.group(2), 16), "C++ phonemeToPua")
    return None, mapping


def parse_python_jp_phoneme_map() -> tuple[int | None, dict[str, int]]:
    """Parse PHONEME_TO_PUA from jp_phoneme_map.py (`"a:": "\\ue000",`)."""
    body = _table_body(
        PYTHON_JP_PHONEME_MAP, r"PHONEME_TO_PUA\s*=\s*\{(.*?)\n\}", "PHONEME_TO_PUA"
    )
    pattern = re.compile(r'"((?:[^"\\]|\\.)+)"\s*:\s*"((?:[^"\\]|\\.)+)"')
    mapping: dict[str, int] = {}
    for m in pattern.finditer(body):
        token = _decode_string_literal(m.group(1))
        value = _decode_string_literal(m.group(2))
        if len(value) != 1:
            raise SystemExit(
                f"jp_phoneme_map PHONEME_TO_PUA value for {token!r} is {value!r}"
            )
        _add_unique(mapping, token, ord(value), "Python PHONEME_TO_PUA")
    return None, mapping


# `constexpr Phoneme PUA_PH = 0xE020; // pʰ`, `const PUA_PH: char =
# '\u{E020}'; // pʰ`, `const PUA_PH = "\uE020"; // p\u02B0`. The comment is
# optional in the pattern so that a missing one is reported, not skipped.
_LANGUAGE_CONSTANT_RE = re.compile(
    r"\b(PUA_[A-Z0-9_]+)\s*(?::\s*\w+\s*)?=\s*"
    r"(?:0x(?P<hex>[0-9A-Fa-f]+)|'\\u\{(?P<rust>[0-9A-Fa-f]+)\}'|\"\\u(?P<js>[0-9A-Fa-f]{4})\")"
    r"\s*;[ \t]*(?://[ \t]*(?P<comment>[^\n]*))?"
)


def parse_language_constants() -> dict[str, list[tuple[str, int, str]]]:
    """Return {file: [(constant, codepoint, first word of its comment)]}."""
    result: dict[str, list[tuple[str, int, str]]] = {}
    for path in LANGUAGE_CONSTANT_FILES:
        decls: list[tuple[str, int, str]] = []
        for m in _LANGUAGE_CONSTANT_RE.finditer(_read_table(path)):
            codepoint = int(m.group("hex") or m.group("rust") or m.group("js"), 16)
            words = (m.group("comment") or "").split()
            token = _decode_string_literal(words[0]) if words else ""
            decls.append((m.group(1), codepoint, token))
        result[_rel(path)] = decls
    return result


def check_language_constants(canonical: dict[str, int]) -> list[str]:
    """Errors for named constants that disagree with pua.json."""
    by_codepoint = {cp: token for token, cp in canonical.items()}
    errors: list[str] = []
    for rel, decls in parse_language_constants().items():
        name = f"constants ({rel})"
        if not decls:
            errors.append(
                f"  [{name}] parsed 0 PUA constants -- the file could not be read"
            )
            continue
        for constant, codepoint, token in decls:
            expected = by_codepoint.get(codepoint)
            if expected is None:
                errors.append(
                    f"  [{name}] {constant} = U+{codepoint:04X} is not a pua.json codepoint"
                )
            elif token != expected:
                errors.append(
                    f"  [{name}] {constant} = U+{codepoint:04X} is {expected!r} in pua.json, "
                    f"but its comment names {token!r} (start the comment with the token)"
                )
    return errors


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def compare(canonical: dict[str, int], runtime: dict[str, int], name: str) -> list[str]:
    """Return a list of human-readable error messages."""
    errors: list[str] = []

    canonical_tokens = set(canonical.keys())
    runtime_tokens = set(runtime.keys())

    missing = canonical_tokens - runtime_tokens
    extra = runtime_tokens - canonical_tokens

    for token in sorted(missing):
        cp = canonical[token]
        errors.append(f"  [{name}] MISSING token {token!r} (canonical: U+{cp:04X})")
    for token in sorted(extra):
        cp = runtime[token]
        errors.append(
            f"  [{name}] EXTRA token {token!r} not in canonical (runtime: U+{cp:04X})"
        )
    for token in sorted(canonical_tokens & runtime_tokens):
        if canonical[token] != runtime[token]:
            errors.append(
                f"  [{name}] CODEPOINT MISMATCH for {token!r}: "
                f"canonical=U+{canonical[token]:04X}, runtime=U+{runtime[token]:04X}"
            )
    return errors


def compare_subset(
    canonical: dict[str, int], runtime: dict[str, int], name: str
) -> list[str]:
    """Like :func:`compare`, but the runtime table may omit canonical tokens."""
    return [
        err
        for err in compare(canonical, runtime, name)
        if f"[{name}] MISSING token" not in err
    ]


def main(argv: list[str] | None = None) -> int:
    # Force UTF-8 stdout for Windows consoles (cp932) so that error
    # messages containing IPA / PUA characters do not crash.
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument(
        "--check-version",
        action="store_true",
        help="Also verify PUA_COMPAT_VERSION constants match canonical version",
    )
    args = parser.parse_args(argv)

    canonical_version, canonical_map = load_canonical()
    print(
        f"Canonical pua.json: version={canonical_version}, entries={len(canonical_map)}"
    )

    runtimes: list[tuple[str, tuple[int | None, dict[str, int]]]] = [
        ("Python runtime (token_mapper.py)", parse_python_runtime()),
        ("Python G2P (pua.py)", parse_python_g2p()),
        ("Rust (token_map.rs)", parse_rust()),
        ("Go (pua.go)", parse_go()),
        ("JavaScript (pua-map.js)", parse_js()),
        ("C# (OpenJTalkToPiperMapping.cs)", parse_csharp()),
        ("Swift (PUAMap.swift)", parse_swift()),
        ("C++ (phoneme_parser.cpp)", parse_cpp()),
    ]

    all_errors: list[str] = []
    for name, (version, mapping) in runtimes:
        if args.verbose:
            print(f"\n{name}: parsed {len(mapping)} entries, version={version}")

        if args.check_version and version is not None and version != canonical_version:
            all_errors.append(
                f"  [{name}] PUA_COMPAT_VERSION={version} != canonical={canonical_version}"
            )

        if name in DYNAMIC_RUNTIMES:
            # Python G2P loads pua.json dynamically -- nothing to compare.
            if args.verbose:
                print(
                    "  (skipping mapping comparison -- runtime loads pua.json dynamically)"
                )
            continue
        if not mapping:
            all_errors.append(
                f"  [{name}] parsed 0 entries -- the table could not be read"
            )
            continue

        errors = compare(canonical_map, mapping, name)
        all_errors.extend(errors)

    # Secondary tables (#1084). "full" must list every pua.json entry; a
    # "subset" table lists one language's tokens and may omit the rest.
    secondary: list[tuple[str, str, dict[str, int]]] = [
        ("C++ timing names (timing_helpers.hpp)", "full", parse_cpp_timing_names()[1]),
        (
            "C++ OpenJTalk (openjtalk_phonemize_utils.cpp)",
            "subset",
            parse_cpp_openjtalk()[1],
        ),
        (
            "Python legacy (jp_phoneme_map.py)",
            "subset",
            parse_python_jp_phoneme_map()[1],
        ),
    ]
    for name, mode, mapping in secondary:
        if args.verbose:
            print(f"\n{name}: parsed {len(mapping)} entries ({mode})")
        if not mapping:
            all_errors.append(
                f"  [{name}] parsed 0 entries -- the table could not be read"
            )
            continue
        check = compare if mode == "full" else compare_subset
        all_errors.extend(check(canonical_map, mapping, name))

    all_errors.extend(check_language_constants(canonical_map))

    if all_errors:
        print("\nPUA CONSISTENCY ERRORS:")
        for err in all_errors:
            print(err)
        print(
            f"\nFAILED: {len(all_errors)} mismatch(es). Update runtime tables to match {CANONICAL.relative_to(REPO_ROOT)}"
        )
        return 1

    print("\nAll runtimes are consistent with pua.json.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
