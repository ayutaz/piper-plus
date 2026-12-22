#!/usr/bin/env python3
"""Drift check for docs/spec/streaming-api-contract.toml.

The contract requires every listed runtime to expose a streaming-synth
API that hands over one logical chunk per sentence. This script verifies
the cross-runtime surface metadata, not the runtime behaviour itself
(covered by per-runtime tests).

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
5. [chunk] declares unit = "sentence", sample_rate = 22050 and
    channels = 1 (audio-format-contract). The sample type differs per
    runtime and is recorded in [chunk.runtimes.<runtime>].samples.
6. The runtimes come from scripts/runtime_registry.py, not from a list in
    this gate (which used to hold RUNTIME_KEY_MAP and a MIN_RUNTIMES floor).
    [runtime_labels] says which registry runtimes each key of
    [meta].applies_to / [api_signatures.<key>] stands for; the keys of the two
    must match, and a runtime whose [[consumers]] test is covered must be in
    [runtime_labels] (contract_runtime_labels.py). Dropping a runtime from the
    contract therefore also needs its consumer row changed to n/a with a
    reason. An empty applies_to fails.
9. [[consumers]] (contract_consumers.check_consumers): every registry runtime
    has a row; a covered row's test calls the streaming entry points in code.
7. Every runtime lists [[api_signatures.<runtime>.entry_points]], and each
    entry's ``symbol`` is DEFINED in its ``source`` file once comments and
    string literals are removed (gate_source.strip_comments_and_strings;
    Python goes through ``ast``). Before issue #1046 the gate never opened a
    source file, and the contract named five functions that did not exist.
8. [chunk.runtimes.<runtime>] (issue #1127) names, for every runtime, the
    type its streaming API really hands over (``names.type``) and what it
    calls each field of [chunk.fields]; a field the runtime does not have is
    listed in ``absent`` with the reason. Each name must exist in its
    ``source`` outside comments and strings: a type is defined there, an
    ``Owner.member`` is declared inside the body of ``Owner``, and a
    ``builtin = true`` type (Float32Array) is used in code. ``api`` must be
    one of the runtime's entry points. A field that every runtime lists as
    absent fails -- the contract used to describe is_final / error_code that
    no runtime had. Checking zero names fails too.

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

from contract_consumers import check_consumers, read_registry
from contract_runtime_labels import normalize_key, runtime_label_errors
from gate_source import strip_comments_and_strings
from platform_utils import force_utf8_output


force_utf8_output()

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT_PATH = REPO_ROOT / "docs/spec/streaming-api-contract.toml"
CONTRACT_REL = "docs/spec/streaming-api-contract.toml"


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


# --- [chunk.runtimes]: chunk types and their members (issue #1127) ---------

_C_SUFFIXES = (".c", ".h", ".cc", ".cpp", ".hpp")
_JS_SUFFIXES = (".js", ".ts", ".mjs", ".cjs")


def _owner_openers(suffix: str, owner: str) -> list[str]:
    """Regexes that end at the ``{`` / ``(`` opening the body of type ``owner``."""
    o = re.escape(owner)
    if suffix == ".rs":
        return [rf"\b(?:struct|trait|enum)\s+{o}\b[^{{;]*\{{"]
    if suffix == ".go":
        return [rf"(?m)^type\s+{o}(?:\[[^\]]*\])?\s+(?:struct|interface)\s*\{{"]
    if suffix == ".cs":
        return [
            rf"\brecord\s+(?:class\s+|struct\s+)?{o}\s*(?:<[^<>]*>)?\s*\(",
            rf"\b(?:class|struct|interface|record)\s+{o}\b[^{{;]*\{{",
        ]
    if suffix in _JS_SUFFIXES:
        return [rf"\bclass\s+{o}\b[^{{]*\{{"]
    if suffix in _C_SUFFIXES:
        return [rf"\b(?:struct|class)\s+{o}\s*\{{"]
    return []


def _balanced_body(code: str, open_at: int) -> str:
    """The text between ``code[open_at]`` (``{`` or ``(``) and its match."""
    open_ch = code[open_at]
    close_ch = "}" if open_ch == "{" else ")"
    depth = 0
    for i in range(open_at, len(code)):
        if code[i] == open_ch:
            depth += 1
        elif code[i] == close_ch:
            depth -= 1
            if depth == 0:
                return code[open_at + 1 : i]
    return code[open_at + 1 :]


def type_bodies(text: str, suffix: str, owner: str) -> list[str]:
    """Bodies of every definition of type ``owner``, comments and strings removed."""
    code = strip_comments_and_strings(text, suffix)
    bodies: list[str] = []
    for pattern in _owner_openers(suffix, owner):
        for m in re.finditer(pattern, code):
            bodies.append(_balanced_body(code, m.end() - 1))
    return bodies


def _python_class(text: str, owner: str) -> ast.ClassDef | None:
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.ClassDef) and node.name == owner:
            return node
    return None


def _python_member(cls: ast.ClassDef, member: str) -> bool:
    for node in cls.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == member:
                return True
        elif isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == member for t in node.targets):
                return True
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == member:
            return True
    return False


def chunk_name_found(text: str, suffix: str, name: str, *, builtin: bool = False) -> bool:
    """True when ``name`` (``Type`` or ``Type.member``) exists in ``text``.

    ``builtin``: a type the language provides (Float32Array); it only has to
    be used in code, not only in a comment or a string.
    """
    if builtin:
        code = strip_comments_and_strings(text, suffix)
        return re.search(rf"\b{re.escape(name)}\b", code) is not None
    owner, _, member = name.partition(".")
    if suffix == ".py":
        cls = _python_class(text, owner)
        return cls is not None and (not member or _python_member(cls, member))
    bodies = type_bodies(text, suffix, owner)
    if not member:
        return bool(bodies)
    return any(re.search(rf"\b{re.escape(member)}\b", body) for body in bodies)


def chunk_errors(contract: dict, applies_to: list, repo_root: Path) -> tuple[list[str], int]:
    """Errors in [chunk.fields] / [chunk.runtimes], and the number of names checked."""
    errors: list[str] = []
    chunk = contract.get("chunk", {})
    fields = chunk.get("fields", {})
    if not isinstance(fields, dict) or not fields:
        errors.append("[chunk.fields] is empty -- list the logical fields of a chunk")
        fields = {}
    runtimes = chunk.get("runtimes", {})
    signatures = contract.get("api_signatures", {})
    implemented: set[str] = set()
    checked = 0

    for runtime in applies_to:
        key = normalize_key(runtime)
        where = f"[chunk.runtimes.{key}]"
        table = runtimes.get(key)
        if not isinstance(table, dict):
            errors.append(f"{where} missing -- name the chunk type the streaming API hands over")
            continue
        for required in ("api", "samples"):
            if not str(table.get(required, "")).strip():
                errors.append(f"{where}.{required} is empty")
        entry_symbols = {
            str(ep.get("symbol", "")).strip()
            for ep in signatures.get(key, {}).get("entry_points", []) or []
        }
        api = str(table.get("api", "")).strip()
        if api and api not in entry_symbols:
            errors.append(
                f"{where}.api {api!r} is not one of [[api_signatures.{key}.entry_points]]"
            )

        names = table.get("names", {}) or {}
        absent = table.get("absent", {}) or {}
        if "type" not in names:
            errors.append(f"{where}.names has no 'type' -- name the type of one chunk")
        for role in names:
            if role != "type" and role not in fields:
                errors.append(f"{where}.names.{role}: {role!r} is not a field of [chunk.fields]")
        for field, reason in absent.items():
            if field not in fields:
                errors.append(f"{where}.absent.{field}: {field!r} is not a field of [chunk.fields]")
            if not str(reason).strip():
                errors.append(f"{where}.absent.{field} needs the reason the field is missing")
        for field in fields:
            if field in names and field in absent:
                errors.append(f"{where}: {field!r} is in both names and absent")
            elif field not in names and field not in absent:
                errors.append(
                    f"{where}: field {field!r} is in neither names nor absent -- "
                    "name it, or say why the runtime does not have it"
                )
            elif field in names:
                implemented.add(field)

        for role, entry in names.items():
            label = f"{where}.names.{role}"
            if not isinstance(entry, dict):
                errors.append(f"{label} must be {{ source = ..., name = ... }}")
                continue
            source = str(entry.get("source", "")).strip()
            name = str(entry.get("name", "")).strip()
            if not source or not name:
                errors.append(f"{label} needs both 'source' and 'name'")
                continue
            path = repo_root / source
            if not path.is_file():
                errors.append(f"{label}: source file missing: {source}")
                continue
            checked += 1
            try:
                found = chunk_name_found(
                    path.read_text(encoding="utf-8"),
                    path.suffix,
                    name,
                    builtin=bool(entry.get("builtin", False)),
                )
            except SyntaxError as exc:
                errors.append(f"{label}: cannot parse {source}: {exc}")
                continue
            if not found:
                errors.append(
                    f"{label}: {name!r} is not declared in {source} "
                    "(comments and string literals are ignored)"
                )

    for field in fields:
        if field not in implemented:
            errors.append(
                f"[chunk.fields].{field}: no runtime names it -- a field no runtime "
                "has is not part of the contract (issue #1127)"
            )
    if checked == 0:
        errors.append(
            "[chunk.runtimes] checked 0 names against source -- every runtime "
            "must name its chunk type"
        )
    return errors, checked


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

    runtimes, registry_errors = read_registry(REPO_ROOT)
    errors.extend(registry_errors)
    if not registry_errors:
        errors.extend(
            runtime_label_errors(
                CONTRACT_REL,
                contract,
                [r.label for r in runtimes],
                keys=[normalize_key(rt) for rt in applies_to],
                used_by="[meta].applies_to",
            )
        )
        errors.extend(check_consumers(REPO_ROOT, CONTRACT_REL, contract, runtimes=runtimes))
    if not applies_to:
        errors.append("[meta].applies_to is empty -- the contract covers no runtime")

    for runtime in applies_to:
        key = normalize_key(runtime)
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
    if chunk.get("unit") != "sentence":
        errors.append(f"[chunk].unit must be 'sentence' (got {chunk.get('unit')!r})")
    if chunk.get("sample_rate") != 22050:
        errors.append(
            f"[chunk].sample_rate must be 22050 (got {chunk.get('sample_rate')}) "
            "— cross-check with audio-format-contract.toml"
        )
    if chunk.get("channels") != 1:
        errors.append(f"[chunk].channels must be 1 (got {chunk.get('channels')})")
    chunk_errs, names_checked = chunk_errors(contract, applies_to, REPO_ROOT)
    errors.extend(chunk_errs)

    if not contract.get("is_final", {}).get("exactly_one_per_stream"):
        errors.append("[is_final].exactly_one_per_stream must be true")

    if errors:
        for msg in errors:
            print(f"FAIL: {msg}", file=sys.stderr)
        return 1

    print(
        f"OK: streaming-api-contract.toml — "
        f"{len(applies_to)} runtimes' streaming entry points and "
        f"{names_checked} chunk type / field names found in source"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
