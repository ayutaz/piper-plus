#!/usr/bin/env python3
"""Drift check for docs/spec/swift-g2p-contract.toml.

The contract pins the Swift G2P FFI ABI, JSON envelope, xcframework
layout, and default-language registration. A drift in this file relative
to the actual code would surface as a link error or a JSON decode
failure on Swift consumers — both runtime breaks for app shipped with
the binary xcframework.

Checks (deliberately scoped to what can be enforced without building
the xcframework):

1. TOML parses; required tables exist.
2. [compat].pua_compat_version matches the canonical pua.json version
    (already gated by check_pua_consistency.py, double-checked here to
    keep the contract honest).
3. The PUA Swift mirror file referenced by [compat].swift_pua_mirror
    exists on disk.
4. [abi.functions.*] each declare a 'signature' (text) that names the
    function; an empty entry would silently weaken the ABI guarantee.
5. The default-language tables ([default_languages].rule_based +
    conditional) are non-empty (the Phonemizer's no-arg ctor relies on
    them).
6. The ABI functions are the ``extern "C" fn`` items of the Rust FFI
    (``src/rust/piper-plus-g2p/src/ffi.rs``), both ways, and the Swift
    wrapper (``Sources/PiperPlusG2P``) calls each of them and nothing else.
7. ``default_languages()`` in the FFI pushes exactly the languages of
    [default_languages]: a ``rule_based`` one behind at most one plain
    ``feature = "..."``, a ``conditional`` one behind exactly the features
    its contract text names.

Checks 6 and 7 read code only (Issue #1060): comments, doc comments and
string literals are removed first (``gate_source``), and the languages are
read from the body of ``default_languages()`` alone, so a renamed function
or a dropped language cannot hide behind a comment that still names it.

Exit codes: 0 = no drift, 1 = at least one.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate_source import (  # noqa: E402  (intentional sys.path)
    string_literals,
    strip_comments_and_docstrings,
    strip_comments_and_strings,
)
from platform_utils import force_utf8_output  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT = "docs/spec/swift-g2p-contract.toml"
PUA_JSON = "src/python/g2p/piper_plus_g2p/data/pua.json"
FFI_SOURCE = "src/rust/piper-plus-g2p/src/ffi.rs"
SWIFT_SOURCES = "Sources/PiperPlusG2P"

# Run on strip_comments_and_strings() output, where `extern "C"` reads
# `extern ""`. A bare `extern fn` is the C ABI too.
_EXTERN_FN = re.compile(r'\bextern\s*(?:""\s*)?fn\s+(\w+)')
_DEFAULT_LANGUAGES_FN = re.compile(r"\bfn\s+default_languages\s*\(")
_CFG_ATTR = re.compile(r"#\[cfg\(")
_PUSH = re.compile(r'\w+\.push\(\s*"([^"\\]*)"\s*\)\s*;')
_PUSH_AFTER = re.compile(r'\s*(\w+\.push\(\s*"([^"\\]*)"\s*\)\s*;)')
_FEATURE = re.compile(r'feature\s*=\s*"([^"]+)"')
_PLAIN_FEATURE = re.compile(r'\s*feature\s*=\s*"[^"]+"\s*')
_CONTRACT_FEATURE = re.compile(r"feature:([\w-]+)")


def _skip_string(text: str, i: int) -> int:
    """Index just past the ``"..."`` literal starting at ``i``."""
    i += 1
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == '"':
            return i + 1
        i += 1
    return i


def _matching(text: str, start: int, open_ch: str, close_ch: str) -> int | None:
    """Index of the bracket closing the one at ``start``; strings skipped."""
    depth = 0
    i = start
    while i < len(text):
        ch = text[i]
        if ch == '"':
            i = _skip_string(text, i)
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def _function_body(code: str, pattern: re.Pattern[str]) -> str | None:
    """Body of the first function matching ``pattern`` (comments removed)."""
    m = pattern.search(code)
    if not m:
        return None
    brace = code.find("{", m.end())
    if brace == -1:
        return None
    end = _matching(code, brace, "{", "}")
    return None if end is None else code[brace + 1 : end]


def default_language_pushes(
    ffi_text: str,
) -> tuple[dict[str, str | None], list[str]] | None:
    """``{language: cfg expression or None}`` of ``default_languages()``.

    None when the function is not found. The second item lists problems: a
    ``#[cfg]`` not followed by a push, or a string literal in the body that
    is not a pushed language (a ``vec![...]`` the gate cannot read).
    """
    body = _function_body(
        strip_comments_and_docstrings(ffi_text, ".rs"), _DEFAULT_LANGUAGES_FN
    )
    if body is None:
        return None
    pushes: dict[str, str | None] = {}
    problems: list[str] = []
    consumed: set[int] = set()
    for attr in _CFG_ATTR.finditer(body):
        close = _matching(body, attr.end() - 1, "(", ")")
        if close is None or not body.startswith(")]", close):
            problems.append("an unterminated #[cfg(...)] in default_languages()")
            continue
        expr = " ".join(body[attr.end() : close].split())
        push = _PUSH_AFTER.match(body, close + 2)
        if push is None:
            problems.append(
                f"#[cfg({expr})] in default_languages() is not followed by a "
                'langs.push("..") the gate can read'
            )
            continue
        consumed.add(push.start(1))
        pushes[push.group(2)] = expr
    for push in _PUSH.finditer(body):
        if push.start() not in consumed:
            pushes[push.group(1)] = None  # unconditional
    features = set(_FEATURE.findall(body))
    for lit in string_literals(body, ".rs"):
        if lit not in pushes and lit not in features:
            problems.append(
                f"default_languages() has the literal {lit!r} outside a "
                'langs.push("..") the gate can read'
            )
    return pushes, problems


def extern_functions(ffi_text: str) -> list[str]:
    return _EXTERN_FN.findall(strip_comments_and_strings(ffi_text, ".rs"))


def swift_calls(root: Path, prefix: str) -> set[str]:
    call = re.compile(rf"\b({re.escape(prefix)}\w+)\s*\(")
    found: set[str] = set()
    for path in sorted((root / SWIFT_SOURCES).rglob("*.swift")):
        code = strip_comments_and_strings(path.read_text(encoding="utf-8"), ".swift")
        found.update(call.findall(code))
    return found


def _check_abi(root: Path, contract: dict, abi_funcs: dict) -> list[str]:
    errors: list[str] = []
    prefix = contract.get("abi", {}).get("symbol_prefix", "")
    if not prefix:
        errors.append("[abi].symbol_prefix is empty")
    declared: set[str] = set()
    for name, body in abi_funcs.items():
        if not isinstance(body, dict):
            continue
        symbol = f"{prefix}{name}"
        declared.add(symbol)
        signature = body.get("signature", "")
        if not signature.strip():
            errors.append(f"[abi.functions.{name}].signature is empty")
        elif not re.search(rf"\b{re.escape(symbol)}\s*\(", signature):
            errors.append(f"[abi.functions.{name}].signature does not name {symbol}()")

    ffi_path = root / FFI_SOURCE
    if not ffi_path.is_file():
        return [*errors, f"Rust FFI missing: {FFI_SOURCE}"]
    ffi_text = ffi_path.read_text(encoding="utf-8")
    exported = set(extern_functions(ffi_text))
    for symbol in sorted(declared - exported):
        errors.append(
            f'{FFI_SOURCE}: no extern "C" fn {symbol} in code, but the contract '
            "declares it (renamed or removed? a Swift consumer fails to link)"
        )
    for symbol in sorted(exported - declared):
        errors.append(
            f'{FFI_SOURCE}: extern "C" fn {symbol} is not in [abi.functions.*] '
            f"of {CONTRACT}"
        )

    if prefix:
        called = swift_calls(root, prefix)
        for symbol in sorted(called - declared):
            errors.append(
                f"{SWIFT_SOURCES}: calls {symbol}(), which [abi.functions.*] does not declare"
            )
        for symbol in sorted(declared - called):
            errors.append(
                f"{SWIFT_SOURCES}: the Swift wrapper never calls {symbol}() in code"
            )
    return errors


def _check_default_languages(
    root: Path, rule_based: list, conditional: dict
) -> list[str]:
    ffi_path = root / FFI_SOURCE
    if not ffi_path.is_file():
        return []  # reported by _check_abi
    read = default_language_pushes(ffi_path.read_text(encoding="utf-8"))
    if read is None:
        return [f"{FFI_SOURCE}: no fn default_languages() in code"]
    pushes, errors = read
    errors = [f"{FFI_SOURCE}: {e}" for e in errors]

    for lang in sorted(set(rule_based) & set(conditional)):
        errors.append(
            f"[default_languages]: {lang!r} is both rule_based and conditional"
        )
    for lang in rule_based:
        if lang not in pushes:
            errors.append(
                f"[default_languages].rule_based lists {lang!r}, but default_languages() "
                f"in {FFI_SOURCE} does not push it"
            )
            continue
        cfg = pushes[lang]
        if cfg is not None and not _PLAIN_FEATURE.fullmatch(cfg):
            errors.append(
                f"[default_languages].rule_based lists {lang!r}, but default_languages() "
                f"pushes it under #[cfg({cfg})], not one plain feature (move it to conditional)"
            )
    for lang, text in conditional.items():
        if lang not in pushes:
            errors.append(
                f"[default_languages.conditional] lists {lang!r}, but default_languages() "
                f"in {FFI_SOURCE} does not push it"
            )
            continue
        want = set(_CONTRACT_FEATURE.findall(str(text)))
        have = set(_FEATURE.findall(pushes[lang] or ""))
        if not want:
            errors.append(
                f"[default_languages.conditional].{lang} names no 'feature:<name>'"
            )
        elif want != have:
            errors.append(
                f"[default_languages.conditional].{lang} names features {sorted(want)}, "
                f"but default_languages() pushes it under {sorted(have)} "
                f"(#[cfg({pushes[lang]})])"
            )
    for lang in sorted(set(pushes) - set(rule_based) - set(conditional)):
        errors.append(
            f"default_languages() in {FFI_SOURCE} pushes {lang!r}, which "
            "[default_languages] does not list"
        )
    return errors


def check(root: Path) -> tuple[list[str], dict, dict]:
    """Return (errors, abi functions, xcframework slices)."""
    contract_path = root / CONTRACT
    if not contract_path.exists():
        return [f"contract missing: {contract_path}"], {}, {}

    contract = tomllib.loads(contract_path.read_text(encoding="utf-8"))
    errors: list[str] = []

    for table in (
        "meta",
        "compat",
        "abi",
        "json_envelope",
        "default_languages",
        "xcframework",
    ):
        if table not in contract:
            errors.append(f"missing required table [{table}]")

    pua_path = root / PUA_JSON
    if pua_path.exists():
        try:
            pua = json.loads(pua_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"pua.json failed to parse: {exc}")
        else:
            pua_version = pua.get("version")
            compat_version = contract.get("compat", {}).get("pua_compat_version")
            if pua_version is not None and compat_version != pua_version:
                errors.append(
                    f"[compat].pua_compat_version={compat_version} != pua.json::version={pua_version}; "
                    "see scripts/check_pua_consistency.py for the canonical drift gate"
                )
    else:
        errors.append(f"pua.json missing at {PUA_JSON}")

    swift_mirror = contract.get("compat", {}).get("swift_pua_mirror")
    if swift_mirror and not (root / swift_mirror).exists():
        errors.append(
            f"[compat].swift_pua_mirror references missing file: {swift_mirror}"
        )

    abi_funcs = contract.get("abi", {}).get("functions", {})
    if not abi_funcs:
        errors.append("[abi.functions.*] tables are missing — ABI surface is empty")
    errors += _check_abi(root, contract, abi_funcs)

    rule_based = contract.get("default_languages", {}).get("rule_based", [])
    conditional = contract.get("default_languages", {}).get("conditional", {})
    if not rule_based:
        errors.append("[default_languages].rule_based must list at least one language")
    if not conditional:
        errors.append(
            "[default_languages.conditional] must list at least one feature-gated language"
        )
    errors += _check_default_languages(root, rule_based, conditional)

    slices = contract.get("xcframework", {}).get("slices", {})
    if not slices:
        errors.append("[xcframework.slices] must declare at least one slice")
    return errors, abi_funcs, slices


def main(argv: list[str] | None = None) -> int:
    force_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    errors, abi_funcs, slices = check(args.root)
    if errors:
        for msg in errors:
            print(f"FAIL: {msg}", file=sys.stderr)
        return 1

    print(
        f"OK: swift-g2p-contract.toml — "
        f"{len(abi_funcs)} ABI functions (match {FFI_SOURCE} and the Swift wrapper), "
        f"{len(slices)} xcframework slice(s) validated"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
