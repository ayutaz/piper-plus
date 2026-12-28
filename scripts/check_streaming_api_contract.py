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
7. [[consumers]] (contract_consumers.check_consumers): every registry runtime
    has a row; a covered row's test calls the streaming entry points in code.
8. Every runtime lists [[api_signatures.<runtime>.entry_points]], and each
    entry's ``symbol`` is DEFINED in its ``source`` file once comments and
    string literals are removed (gate_source.strip_comments_and_strings;
    Python goes through ``ast``). Before issue #1046 the gate never opened a
    source file, and the contract named five functions that did not exist.
9. [chunk.runtimes.<runtime>] (issue #1127) names, for every runtime, the
    type its streaming API really hands over (``names.type``) and what it
    calls each field of [chunk.fields]; a field the runtime does not have is
    listed in ``absent`` with the reason. Each name must exist in its
    ``source`` outside comments and strings: a type is defined there, an
    ``Owner.member`` is declared inside the body of ``Owner``, and a
    ``builtin = true`` type (Float32Array) is used in code. ``api`` must be
    one of the runtime's entry points. A field that every runtime lists as
    absent fails -- the contract used to describe is_final / error_code that
    no runtime had. Checking zero names fails too.
10. [cli] (issue #1089) pins the CLI streaming flag: its name is a [[flags]]
    entry of docs/spec/cli-flag-contract.toml covering exactly the CLIs of
    [cli.runtimes]; each CLI declares it and its ``deprecated_aliases``, its
    ``source`` calls the sentence-by-sentence synthesis named in ``calls``
    (outside comments and strings), and its ``test`` passes the flag.
11. [inference_count] (issue #1089): every runtime of [meta].applies_to (keys
    of [runtime_labels], so the registry decides which runtimes need one) has
    a [[inference_count.tests]] entry whose test calls a streaming ``entry``
    and reads the shared split cases of ``fixture`` (or says why not with
    ``uses_fixture = false`` and ``reason``).
13. [non_streaming] (issue #1503): the same per-runtime test rule as
    [inference_count], for the entry points that return the audio of the
    whole text at once: each runtime's test calls a non-streaming ``entry``
    and reads the shared split cases of ``fixture``.
12. [iterator_cancel] (issue #1416): the C API function that ends the
    piper_plus_synth_start / _next iterator early (``api``) is declared in
    ``declared_in`` and defined in ``defined_in``; ``final_chunk`` is false;
    ``test`` calls ``api`` and has a ``TEST`` / ``TEST_F`` named after each of
    ``test_cases``; and every [[iterator_cancel.callers]] ``source`` calls
    ``calls`` (all outside comments and strings). Empty ``test_cases`` or
    ``callers`` fail. Before #1416 the iterator had no cancel, and a Kotlin
    Flow cancelled mid-stream left the engine BUSY.
    [[iterator_cancel.runtimes]] covers every other runtime of
    [meta].applies_to: each entry's ``test`` calls ``entry`` outside comments
    and strings and declares each of ``test_cases`` (a def / fn / func /
    C# method / TEST_F / JS it("...") / test("...")). A runtime without an
    entry fails: before #1416 WASM had no way to stop a stream and Python /
    Rust / Go had no test that stopping one runs no more inference.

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
from gate_source import strip_comments, strip_comments_and_strings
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


# --- [cli]: the CLI `--streaming` flag (issue #1089) -------------------------


def _load_toml(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _flag_runtimes(flag_contract: dict, flag: str) -> set[str] | None:
    """Runtime keys the [[flags]] entry for ``flag`` covers, or None if absent."""
    groups = flag_contract.get("groups", {})
    for entry in flag_contract.get("flags", []):
        if entry.get("flag") != flag:
            continue
        runtimes = entry.get("runtimes")
        if isinstance(runtimes, str):
            return set(groups.get(runtimes, [runtimes]))
        return set(runtimes or [])
    return None


# Keys a [cli.runtimes.<cli>] table may have (issue #1089).
CLI_RUNTIME_KEYS = frozenset(
    {"source", "calls", "test", "input", "deprecated_aliases", "reject_source", "jsonl_output_file"}
)


def cli_errors(contract: dict, repo_root: Path) -> tuple[list[str], int]:
    """Check [cli]: one `--streaming` name and meaning in every runtime CLI.

    The flag must be a [[flags]] entry of the CLI flag contract that covers
    exactly the runtimes of [cli.runtimes]; each runtime must declare it (and
    its deprecated aliases) in its CLI source, its streaming path must call
    the sentence-by-sentence synthesis named in ``calls``, and ``test`` must
    be a test that passes the flag. Go used `--streaming` for raw PCM of the
    whole input and Rust called it `--stream` before issue #1089.
    """
    from check_cli_flag_parity import declared_flags  # noqa: PLC0415

    cli = contract.get("cli", {})
    errors: list[str] = []
    checked = 0
    flag = str(cli.get("flag", "")).strip()
    if not flag:
        return ["[cli].flag is empty -- name the CLI streaming flag"], 0
    for field in ("meaning", "output"):
        if not str(cli.get(field, "")).strip():
            errors.append(f"[cli].{field} is empty")
    flag_contract_rel = str(cli.get("flag_contract", "")).strip()
    flag_contract_path = repo_root / flag_contract_rel
    if not flag_contract_rel or not flag_contract_path.is_file():
        return errors + [f"[cli].flag_contract missing or not a file: {flag_contract_rel!r}"], 0
    flag_contract = _load_toml(flag_contract_path)
    sources = {rt["key"]: rt["path"] for rt in flag_contract.get("runtimes", [])}

    runtimes = cli.get("runtimes", {})
    if not runtimes:
        return errors + ["[cli.runtimes] is empty -- every runtime CLI must be listed"], 0
    covered = _flag_runtimes(flag_contract, flag)
    if covered is None:
        errors.append(f"--{flag} is not a [[flags]] entry of {flag_contract_rel}")
    elif covered != set(runtimes):
        errors.append(
            f"--{flag}: {flag_contract_rel} covers {sorted(covered)} but [cli.runtimes] "
            f"lists {sorted(runtimes)} -- they must name the same CLIs"
        )

    for key, spec in runtimes.items():
        where = f"[cli.runtimes.{key}]"
        unknown = sorted(set(spec) - CLI_RUNTIME_KEYS)
        if unknown:
            # e.g. Rust's output_dir (one WAV per sentence), dropped in #1089:
            # a key the rules no longer have must not stay as a stale promise.
            errors.append(f"{where}: unknown key(s) {unknown} -- allowed: {sorted(CLI_RUNTIME_KEYS)}")
        if not str(spec.get("input", "")).strip():
            errors.append(f"{where}: 'input' is empty -- say which inputs --{flag} streams")
        if key not in sources:
            errors.append(f"{where}: no [[runtimes]] entry with key {key!r} in {flag_contract_rel}")
            continue
        declared = declared_flags(repo_root / sources[key])
        for name in [flag, *spec.get("deprecated_aliases", [])]:
            checked += 1
            if name not in declared:
                errors.append(f"{where}: --{name} is not declared in {sources[key]}")
        calls = str(spec.get("calls", "")).strip()
        source = str(spec.get("source", "")).strip()
        path = repo_root / source
        if not calls or not source:
            errors.append(f"{where} needs both 'source' and 'calls'")
        elif not path.is_file():
            errors.append(f"{where}: source file missing: {source}")
        else:
            checked += 1
            code = strip_comments_and_strings(path.read_text(encoding="utf-8"), path.suffix)
            if not re.search(rf"\b{re.escape(calls)}\b", code):
                errors.append(
                    f"{where}: {source} never calls {calls!r} -- --{flag} must synthesize "
                    "sentence by sentence through it (comments and strings are ignored)"
                )
        test = str(spec.get("test", "")).strip()
        test_path = repo_root / test
        test_text = ""
        if not test or not test_path.is_file():
            errors.append(f"{where}: test file missing: {test!r}")
        else:
            checked += 1
            test_text = test_path.read_text(encoding="utf-8")
            if f"--{flag}" not in test_text:
                errors.append(f"{where}: {test} never passes --{flag}")
        reject_errors, reject_checked = _cli_reject_errors(
            cli, flag, where, declared, spec, test, test_text, repo_root
        )
        errors += reject_errors
        checked += reject_checked
    return errors, checked


def _cli_reject_errors(
    cli: dict,
    flag: str,
    where: str,
    declared: set[str],
    spec: dict,
    test: str,
    test_text: str,
    repo_root: Path,
) -> tuple[list[str], int]:
    """Check [cli].rejects for one runtime CLI.

    Every flag of ``rejects`` that the runtime's CLI declares must be refused
    with ``reject_message``: the message must be in the CLI source that
    refuses (``reject_source``, default ``source``) and the runtime's test must
    name the flag (``--output-file`` or ``--output_file``). Before issue #1089
    the C# CLI ignored ``-f`` under ``--streaming`` and the C++ CLI ignored
    ``-f`` / ``-d``; the Rust CLI wrote WAV files for ``--output-dir``.
    """
    rejects = [str(name) for name in cli.get("rejects", [])]
    message = str(cli.get("reject_message", "")).strip()
    if not rejects:
        return [f"{where}: [cli].rejects is empty -- list the output flags --{flag} refuses"], 0
    if "{flag}" not in message:
        return [f"[cli].reject_message must contain '{{flag}}': {message!r}"], 0
    errors: list[str] = []
    checked = 0
    # "cannot be combined with": the runtimes build "--name" in different ways.
    stem = message.split("{flag}", 1)[0].removeprefix(f"--{flag}").strip().rstrip("-").strip()
    source = str(spec.get("reject_source", spec.get("source", ""))).strip()
    source_path = repo_root / source
    source_text = source_path.read_text(encoding="utf-8") if source and source_path.is_file() else ""
    if not source_text:
        errors.append(f"{where}: reject_source missing or not a file: {source!r}")
    refused = [name for name in rejects if name in declared or name.replace("-", "_") in declared]
    if refused and source_text and stem not in source_text:
        errors.append(
            f"{where}: {source} never says {stem!r} -- --{flag} must refuse "
            f"{', '.join('--' + n for n in refused)} with [cli].reject_message"
        )
    for name in refused:
        checked += 1
        spellings = {f"--{name}", f"--{name.replace('-', '_')}"}
        if test_text and not any(s in test_text for s in spellings):
            errors.append(f"{where}: {test} never names --{name}, which --{flag} must refuse")
    return errors, checked


# --- [inference_count]: one inference per sentence (issue #1089) -----------


def _per_runtime_test_errors(
    contract: dict, applies_to: list, repo_root: Path, table: str, missing: str
) -> tuple[list[str], int]:
    """Each runtime of ``applies_to`` has a ``[[<table>.tests]]`` entry.

    The entry's test file exists, calls ``entry`` and, unless
    ``uses_fixture = false`` with a ``reason``, reads the shared split cases
    of ``[<table>].fixture``. ``missing`` ends the message for a runtime
    without a valid test.
    """
    section = contract.get(table, {})
    errors: list[str] = []
    checked = 0
    fixture = str(section.get("fixture", "")).strip()
    if not fixture or not (repo_root / fixture).is_file():
        errors.append(f"[{table}].fixture missing or not a file: {fixture!r}")
    fixture_parts = Path(fixture).parts[-2:] if fixture else ()
    tests = section.get("tests", [])
    by_runtime: dict[str, int] = {}
    for idx, entry in enumerate(tests):
        where = f"[[{table}.tests]][{idx}]"
        runtime = str(entry.get("runtime", "")).strip()
        path_rel = str(entry.get("path", "")).strip()
        symbol = str(entry.get("entry", "")).strip()
        if runtime not in applies_to:
            errors.append(
                f"{where}: runtime {runtime!r} is not in [meta].applies_to "
                "(the runtimes come from [runtime_labels] and scripts/runtime_registry.py)"
            )
            continue
        if not path_rel or not symbol:
            errors.append(f"{where} needs both 'path' and 'entry'")
            continue
        path = repo_root / path_rel
        if not path.is_file():
            errors.append(f"{where}: test file missing: {path_rel}")
            continue
        text = path.read_text(encoding="utf-8")
        checked += 1
        name = _split_symbol(symbol)[1]
        if not re.search(rf"\b{re.escape(name)}\b", text):
            errors.append(f"{where}: {path_rel} never calls {symbol!r}")
            continue
        if entry.get("uses_fixture", True):
            if not all(part in text for part in fixture_parts):
                errors.append(
                    f"{where}: {path_rel} does not read {fixture} -- take the sentences "
                    "from the shared split cases, not from the runtime's own output"
                )
                continue
        elif not str(entry.get("reason", "")).strip():
            errors.append(f"{where}: uses_fixture = false needs a 'reason'")
            continue
        by_runtime[runtime] = by_runtime.get(runtime, 0) + 1
    for runtime in applies_to:
        if not by_runtime.get(runtime):
            errors.append(f"[{table}] has no valid test for {runtime!r} -- {missing}")
    return errors, checked


def inference_count_errors(contract: dict, applies_to: list, repo_root: Path) -> tuple[list[str], int]:
    """Check [inference_count]: each runtime has a test that counts inferences.

    Every runtime of [meta].applies_to needs at least one [[inference_count.tests]]
    entry whose test file exists, calls ``entry`` (a streaming entry point of
    that runtime) and, unless ``uses_fixture = false`` with a ``reason``,
    reads the shared split cases of ``fixture``. Before issue #1089 only the
    WASM runtime counted inferences, so a #1017-style double synthesis in any
    other runtime passed every test.
    """
    return _per_runtime_test_errors(
        contract,
        applies_to,
        repo_root,
        "inference_count",
        "every streaming runtime must count its inferences per sentence",
    )


# --- [non_streaming]: the whole text, sentence by sentence (issue #1503) ----


def non_streaming_errors(contract: dict, applies_to: list, repo_root: Path) -> tuple[list[str], int]:
    """Check [non_streaming]: each runtime's non-streaming entry goes by sentence.

    Same rules as [inference_count], for the entry points that return the
    audio of the whole text at once. Before issue #1503 Rust / Go / C# / WASM
    synthesized plain text as one utterance there while Python and C++
    synthesized each sentence, and no test compared them.
    """
    return _per_runtime_test_errors(
        contract,
        applies_to,
        repo_root,
        "non_streaming",
        "every runtime must synthesize non-streaming plain text one sentence at a time",
    )


# --- [iterator_cancel]: ending the C API iterator early (issue #1416) -------


def _test_case_defined(code: str, name: str) -> bool:
    """True when ``code`` has ``TEST(<suite>, name)`` / ``TEST_F`` / ``TEST_P``."""
    pattern = rf"\bTEST(?:_F|_P)?\s*\(\s*\w+\s*,\s*{re.escape(name)}\s*\)"
    return re.search(pattern, code) is not None


def _calls(code: str, name: str) -> bool:
    return re.search(rf"\b{re.escape(name)}\s*\(", code) is not None


def iterator_cancel_errors(
    contract: dict, repo_root: Path, applies_to: list | None = None
) -> tuple[list[str], int]:
    """Check [iterator_cancel]: the C API iterator can be stopped before its end.

    ``api`` must be declared in ``declared_in`` and defined in ``defined_in``,
    ``final_chunk`` must be false, ``test`` must call ``api`` and have a test
    for each of ``test_cases``, and each [[iterator_cancel.callers]] ``source``
    must call ``calls``. Comments and string literals do not count. Before
    issue #1416 piper_plus_synth_start / _next had no cancel: a caller that
    stopped early (the Kotlin Flow of synthesizeStream) left the engine BUSY.
    Returns the errors and the number of checks made.
    """
    if applies_to is None:
        applies_to = contract.get("meta", {}).get("applies_to", [])
    section = contract.get("iterator_cancel", {})
    if not isinstance(section, dict) or not section:
        return ["[iterator_cancel] is empty -- name the C API iterator cancel"], 0
    errors: list[str] = []
    checked = 0
    api = str(section.get("api", "")).strip()
    if not api:
        return ["[iterator_cancel].api is empty -- name the cancel function"], 0
    if not str(section.get("signature", "")).strip():
        errors.append("[iterator_cancel].signature is empty")

    for field in ("declared_in", "defined_in"):
        rel = str(section.get(field, "")).strip()
        path = repo_root / rel
        if not rel or not path.is_file():
            errors.append(f"[iterator_cancel].{field} missing or not a file: {rel!r}")
            continue
        checked += 1
        if not symbol_defined(path.read_text(encoding="utf-8"), path.suffix, api):
            errors.append(
                f"[iterator_cancel].{field}: {api!r} is not declared in {rel} "
                "(comments and string literals are ignored)"
            )

    if section.get("final_chunk") is not False:
        errors.append(
            f"[iterator_cancel].final_chunk must be false (got {section.get('final_chunk')!r}) "
            "-- cancel hands over no chunk ([error_handling.cancellation])"
        )

    test = str(section.get("test", "")).strip()
    test_path = repo_root / test
    cases = section.get("test_cases", [])
    if not isinstance(cases, list) or not cases:
        errors.append("[iterator_cancel].test_cases is empty -- list the tests of the cancel")
        cases = []
    if not test or not test_path.is_file():
        errors.append(f"[iterator_cancel].test missing or not a file: {test!r}")
    else:
        checked += 1
        code = strip_comments_and_strings(test_path.read_text(encoding="utf-8"), test_path.suffix)
        if not _calls(code, api):
            errors.append(f"[iterator_cancel].test: {test} never calls {api!r}")
        for name in cases:
            checked += 1
            if not _test_case_defined(code, str(name)):
                errors.append(
                    f"[iterator_cancel].test_cases: no TEST / TEST_F named {name!r} in {test}"
                )

    callers = section.get("callers", [])
    if not isinstance(callers, list) or not callers:
        errors.append(
            "[iterator_cancel].callers is empty -- name the wrappers that stop the iterator early"
        )
        callers = []
    for idx, caller in enumerate(callers):
        where = f"[[iterator_cancel.callers]][{idx}]"
        name = str(caller.get("name", "")).strip()
        source = str(caller.get("source", "")).strip()
        calls = str(caller.get("calls", "")).strip()
        if not name or not source or not calls:
            errors.append(f"{where} needs 'name', 'source' and 'calls'")
            continue
        path = repo_root / source
        if not path.is_file():
            errors.append(f"{where} ({name}): source file missing: {source}")
            continue
        checked += 1
        code = strip_comments_and_strings(path.read_text(encoding="utf-8"), path.suffix)
        if not _calls(code, calls):
            errors.append(
                f"{where} ({name}): {source} never calls {calls!r} "
                "(comments and string literals are ignored)"
            )
    runtime_errs, runtime_checked = _runtime_cancel_errors(section, applies_to, repo_root)
    return errors + runtime_errs, checked + runtime_checked


def _declares_test(text: str, suffix: str, name: str) -> bool:
    """True when ``text`` (comments already removed) declares the test ``name``."""
    n = re.escape(name)
    if suffix in {".js", ".mjs", ".cjs", ".ts"}:
        pattern = rf"\b(?:it|test)\s*\(\s*([\"'`]){n}\1"
    elif suffix == ".py":
        pattern = rf"\bdef\s+{n}\s*\("
    elif suffix == ".rs":
        pattern = rf"\bfn\s+{n}\s*\("
    elif suffix == ".go":
        pattern = rf"\bfunc\s+{n}\s*\("
    elif suffix in {".c", ".cc", ".cpp", ".h", ".hpp"}:
        return _test_case_defined(text, name)
    else:  # C#: a method declaration
        pattern = rf"\b(?:public|private|internal|protected)\b[^;{{}}=]*\b{n}\s*\("
    return re.search(pattern, text) is not None


def _runtime_cancel_errors(section: dict, applies_to: list, repo_root: Path) -> tuple[list[str], int]:
    """Check [[iterator_cancel.runtimes]]: every non-C-API runtime has a cancel test."""
    errors: list[str] = []
    checked = 0
    covered: set[str] = set()
    entries = section.get("runtimes", [])
    if not isinstance(entries, list):
        return ["[[iterator_cancel.runtimes]] must be an array of tables"], 0
    for idx, entry in enumerate(entries):
        where = f"[[iterator_cancel.runtimes]][{idx}]"
        runtime = str(entry.get("runtime", "")).strip()
        symbol = str(entry.get("entry", "")).strip()
        rel = str(entry.get("test", "")).strip()
        cases = entry.get("test_cases", [])
        if runtime not in applies_to:
            errors.append(
                f"{where}: runtime {runtime!r} is not in [meta].applies_to "
                "(the runtimes come from [runtime_labels] and scripts/runtime_registry.py)"
            )
            continue
        if not symbol or not rel or not str(entry.get("how", "")).strip():
            errors.append(f"{where} ({runtime}) needs 'entry', 'how' and 'test'")
            continue
        if not isinstance(cases, list) or not cases:
            errors.append(f"{where} ({runtime}): test_cases is empty")
            continue
        path = repo_root / rel
        if not path.is_file():
            errors.append(f"{where} ({runtime}): test file missing: {rel}")
            continue
        text = path.read_text(encoding="utf-8")
        checked += 1
        if not _calls(strip_comments_and_strings(text, path.suffix), _split_symbol(symbol)[1]):
            errors.append(f"{where} ({runtime}): {rel} never calls {symbol!r}")
            continue
        uncommented = strip_comments(text, path.suffix)
        missing = [str(c) for c in cases if not _declares_test(uncommented, path.suffix, str(c))]
        checked += len(cases)
        if missing:
            errors.append(f"{where} ({runtime}): {rel} declares no test named {missing}")
            continue
        covered.add(runtime)
    for runtime in applies_to:
        if runtime != "c-api" and runtime not in covered:
            errors.append(
                f"[[iterator_cancel.runtimes]] has no valid entry for {runtime!r} -- every "
                "streaming runtime must let the caller stop early and test that the rest "
                "is not inferred"
            )
    return errors, checked


def main() -> int:
    if not CONTRACT_PATH.exists():
        print(f"ERROR: contract missing: {CONTRACT_PATH}", file=sys.stderr)
        return 1

    contract = tomllib.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    errors: list[str] = []

    for table in (
        "meta",
        "api_signatures",
        "chunk",
        "buffering",
        "is_final",
        "error_handling",
        "cli",
        "inference_count",
        "iterator_cancel",
    ):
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

    cli_errs, cli_checked = cli_errors(contract, REPO_ROOT)
    errors.extend(cli_errs)
    count_errs, count_tests = inference_count_errors(contract, applies_to, REPO_ROOT)
    errors.extend(count_errs)
    nonstream_errs, nonstream_tests = non_streaming_errors(contract, applies_to, REPO_ROOT)
    errors.extend(nonstream_errs)
    cancel_errs, cancel_checked = iterator_cancel_errors(contract, REPO_ROOT, applies_to)
    errors.extend(cancel_errs)

    if errors:
        for msg in errors:
            print(f"FAIL: {msg}", file=sys.stderr)
        return 1

    print(
        f"OK: streaming-api-contract.toml — "
        f"{len(applies_to)} runtimes' streaming entry points and "
        f"{names_checked} chunk type / field names found in source, "
        f"{cli_checked} CLI --streaming checks, {count_tests} inference-count tests, "
        f"{nonstream_tests} non-streaming tests, "
        f"{cancel_checked} iterator-cancel checks"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
