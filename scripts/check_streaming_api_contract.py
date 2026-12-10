#!/usr/bin/env python3
"""Drift check for docs/spec/streaming-api-contract.toml.

The contract requires every listed runtime to expose a streaming-synth
API with equivalent semantics (one AudioChunk per sentence, is_final
exactly once, etc.). This script verifies the cross-runtime surface
metadata, not the runtime behaviour itself (covered by per-runtime
tests).

Checks:

1. TOML parses; required tables exist.
2. Every runtime declared in [meta].applies_to has a matching
    [api_signatures.<runtime>] table. A missing entry = a runtime quietly
    dropped streaming support without contract-side acknowledgement.
3. Every runtime's signature carries a 'function' and 'return_type'
    field. Empty entries would let the contract claim coverage without
    any actual signature pinned.
4. The sentence-boundary source file referenced by
    [meta].sentence_boundary_source exists on disk.
5. [chunk] declares sample_rate / bit_depth / channels consistent with
    audio-format-contract (mono int16 @ 22050 Hz); a divergence here would
    produce playback artefacts at runtime.
6. [meta].applies_to lists at least MIN_RUNTIMES distinct runtimes. An
    empty list used to pass every per-runtime check vacuously.
7. Every runtime lists [[api_signatures.<runtime>.entry_points]], and each
    entry's ``symbol`` is DEFINED in its ``source`` file once comments and
    string literals are removed (gate_source.strip_comments_and_strings;
    Python goes through ``ast``). Before issue #1046 the gate never opened a
    source file, and the contract named five functions that did not exist.

Symbol forms (the owner part is optional):

* Python  ``Class.method`` -- a def inside that class (``ast``); ``name`` --
  any def / class.
* Go      ``Type.Method`` -- a method whose receiver is ``Type`` /
  ``*Type``; ``Name`` -- a func or type.
* Rust    ``Type::name`` / ``name`` -- ``fn`` / ``trait`` / ``struct`` /
  ``enum`` / ``type``; the owner must be a struct / trait / enum / impl in
  the same file.
* C#      ``Type.Method`` -- a method declared with an access modifier; the
  owner must be a class / interface / struct / record in the same file.
* JS      ``Class.method`` -- a method or function definition; the owner
  must be a ``class`` in the same file.
* C / C++ ``name`` -- a function declaration or definition.
"""

from __future__ import annotations

import ast
import re
import sys
import tomllib
from pathlib import Path

from gate_source import strip_comments_and_strings
from platform_utils import force_utf8_output

force_utf8_output()

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT_PATH = REPO_ROOT / "docs/spec/streaming-api-contract.toml"

# applies_to label -> [api_signatures.<key>] suffix used in TOML.
RUNTIME_KEY_MAP = {
    "python": "python",
    "rust": "rust",
    "csharp": "csharp",
    "go": "go",
    "wasm-js": "wasm_js",
    "c-api": "c_api",
}

# Floor for [meta].applies_to: the number of runtimes the contract covers
# today. Lowering it is a deliberate contract change, not a silent drop.
MIN_RUNTIMES = len(RUNTIME_KEY_MAP)


def _python_defines(text: str, symbol: str) -> bool:
    tree = ast.parse(text)
    defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    if "." not in symbol:
        return any(isinstance(n, defs) and n.name == symbol for n in ast.walk(tree))
    owner, name = symbol.rsplit(".", 1)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == owner:
            if any(isinstance(m, defs) and m.name == name for m in node.body):
                return True
    return False


def _split_symbol(symbol: str) -> tuple[str | None, str]:
    for sep in ("::", "."):
        if sep in symbol:
            owner, name = symbol.rsplit(sep, 1)
            return owner.rsplit(sep, 1)[-1], name
    return None, symbol


def _patterns(suffix: str, owner: str | None, name: str) -> list[str]:
    """Regexes that must ALL match the stripped source for the symbol to count."""
    n = re.escape(name)
    o = re.escape(owner) if owner else None
    if suffix == ".go":
        if o:
            receiver = rf"\(\s*(?:\w+\s+)?\*?{o}(?:\[[^\]]*\])?\s*\)"
            return [rf"(?m)^func\s*{receiver}\s*{n}\s*[(\[]"]
        return [rf"(?m)^(?:func\s+{n}\s*[(\[]|type\s+{n}\b)"]
    if suffix == ".rs":
        found = [rf"\b(?:fn|trait|struct|enum|type)\s+{n}\b"]
        if o:
            found.append(rf"\b(?:struct|trait|enum)\s+{o}\b|\bimpl\b[^{{;]*\b{o}\b")
        return found
    if suffix == ".cs":
        found = [
            rf"\b(?:public|internal|protected|private)\b[^;{{}}()=]*?\b{n}\s*(?:<[^<>()]*>)?\s*\("
            rf"|\b(?:class|interface|struct|record|enum)\s+{n}\b"
        ]
        if o:
            found.append(rf"\b(?:class|interface|struct|record)\s+{o}\b")
        return found
    if suffix in (".js", ".ts", ".mjs", ".cjs"):
        found = [
            rf"(?m)^[ \t]*(?:static[ \t]+)?(?:async[ \t]+)?\*?[ \t]*{n}[ \t]*\([^)]*\)[ \t]*\{{"
            rf"|\bfunction\s*\*?\s*{n}\s*\(|\bclass\s+{n}\b"
        ]
        if o:
            found.append(rf"\bclass\s+{o}\b")
        return found
    # C / C++: a declaration or definition -- a return type, then the name.
    return [rf"(?m)^[ \t]*(?!return\b)(?:[A-Za-z_]\w*[ \t*]+)+{n}[ \t]*\("]


def symbol_defined(text: str, suffix: str, symbol: str) -> bool:
    """True when ``symbol`` is defined in ``text`` outside comments and strings."""
    if suffix == ".py":
        return _python_defines(text, symbol)
    code = strip_comments_and_strings(text, suffix)
    owner, name = _split_symbol(symbol)
    return all(re.search(p, code) for p in _patterns(suffix, owner, name))


def entry_point_errors(key: str, sig: dict, repo_root: Path) -> list[str]:
    entry_points = sig.get("entry_points")
    if not isinstance(entry_points, list) or not entry_points:
        return [
            f"[api_signatures.{key}] has no [[api_signatures.{key}.entry_points]] "
            "-- name the source file and symbol that implement streaming"
        ]
    errors: list[str] = []
    for idx, entry in enumerate(entry_points):
        where = f"[api_signatures.{key}].entry_points[{idx}]"
        source = str(entry.get("source", "")).strip()
        symbol = str(entry.get("symbol", "")).strip()
        if not source or not symbol:
            errors.append(f"{where} needs both 'source' and 'symbol'")
            continue
        path = repo_root / source
        if not path.is_file():
            errors.append(f"{where}: source file missing: {source}")
            continue
        text = path.read_text(encoding="utf-8")
        try:
            defined = symbol_defined(text, path.suffix, symbol)
        except SyntaxError as exc:
            errors.append(f"{where}: cannot parse {source}: {exc}")
            continue
        if not defined:
            errors.append(
                f"{where}: {symbol!r} is not defined in {source} "
                "(comments and string literals are ignored)"
            )
    return errors


def main() -> int:
    if not CONTRACT_PATH.exists():
        print(f"ERROR: contract missing: {CONTRACT_PATH}", file=sys.stderr)
        return 1

    contract = tomllib.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    errors: list[str] = []

    for table in ("meta", "api_signatures", "chunk", "buffering", "is_final", "error_handling"):
        if table not in contract:
            errors.append(f"missing required table [{table}]")

    applies_to = contract.get("meta", {}).get("applies_to", [])
    api_signatures = contract.get("api_signatures", {})

    if len(set(applies_to)) < MIN_RUNTIMES:
        errors.append(
            f"[meta].applies_to lists {len(set(applies_to))} distinct runtime(s); "
            f"at least {MIN_RUNTIMES} expected ({', '.join(RUNTIME_KEY_MAP)}). "
            "Dropping a runtime must lower MIN_RUNTIMES in the gate as well."
        )

    for runtime in applies_to:
        key = RUNTIME_KEY_MAP.get(runtime)
        if key is None:
            errors.append(
                f"[meta].applies_to includes unrecognised runtime label "
                f"{runtime!r}; update RUNTIME_KEY_MAP if intentional"
            )
            continue
        if key not in api_signatures:
            errors.append(
                f"[api_signatures.{key}] missing — every runtime in "
                f"[meta].applies_to must declare its streaming API surface"
            )
            continue
        sig = api_signatures[key]
        for required in ("function", "return_type"):
            if required not in sig or not str(sig[required]).strip():
                errors.append(f"[api_signatures.{key}].{required} is empty")
        errors.extend(entry_point_errors(key, sig, REPO_ROOT))

    sentence_source = contract.get("meta", {}).get("sentence_boundary_source")
    if sentence_source and not (REPO_ROOT / sentence_source).exists():
        errors.append(
            f"[meta].sentence_boundary_source references missing file: {sentence_source}"
        )

    chunk = contract.get("chunk", {})
    if chunk.get("sample_rate") != 22050:
        errors.append(
            f"[chunk].sample_rate must be 22050 (got {chunk.get('sample_rate')}) "
            "— cross-check with audio-format-contract.toml"
        )
    if chunk.get("bit_depth") != 16:
        errors.append(f"[chunk].bit_depth must be 16 (got {chunk.get('bit_depth')})")
    if chunk.get("channels") != 1:
        errors.append(f"[chunk].channels must be 1 (got {chunk.get('channels')})")
    if chunk.get("endianness") != "little":
        errors.append(f"[chunk].endianness must be 'little' (got {chunk.get('endianness')!r})")

    if not contract.get("is_final", {}).get("exactly_one_per_stream"):
        errors.append("[is_final].exactly_one_per_stream must be true")

    if errors:
        for msg in errors:
            print(f"FAIL: {msg}", file=sys.stderr)
        return 1

    print(
        f"OK: streaming-api-contract.toml — "
        f"{len(applies_to)} runtimes' streaming entry points found in source"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
