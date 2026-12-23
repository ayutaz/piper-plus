#!/usr/bin/env python3
"""Every user-visible behaviour has a cell for every runtime, and the cells are true.

Ledger: ``docs/spec/feature-matrix.toml``. How to write a row: the README of docs/spec.

Why this gate exists: piper-plus implements the same rules again in each
runtime (Python G2P / Python runtime / Rust / Go / C# / C++ / npm / Kotlin /
Swift), and a behaviour added to some of them was missed in the others
without anything failing. The contract gates catch drift only where a
contract exists. Where none does, nothing looked: in 2026-12 the user-facing
env variables were each read by a different subset of runtimes
(``PIPER_PLUS_OFFLINE_MODE`` by C# / Rust / C++ only,
``PIPER_PLUS_CUSTOM_DICT_PATH`` by Go only) and no document or gate said so.
This gate checks:

* every ``[[feature]]`` has a cell for every runtime of ``RUNTIME_PATHS`` in
  ``scripts/cross_runtime_check.py`` (the runtime list is derived, never
  written here), and no cell for anything else;
* a cell is ``implemented``, ``n/a`` or ``gap``. ``n/a`` and ``gap`` give a
  reason. ``implemented`` names implementation files that exist and test files
  that exist, declare a test, and reference one of the cell's ``refs`` in code
  (a comment or a docstring does not count, ``scripts/gate_source.py``). A
  wrapper cell may give ``via = "<runtime>"`` instead of its own tests; the
  runtime it names must be ``implemented`` itself;
* the number of gaps (``gap`` cells + ``env_missing`` entries) equals
  ``max_gaps``: a new gap fails, and a closed gap fails until ``max_gaps`` is
  lowered, so the number only goes down;
* the inventory. What the runtimes' code exposes is collected mechanically and
  must be in the ledger:

  - every ``PIPER_PLUS_*`` env variable that runtime code (not tests) reads:
    it belongs to a feature's ``env`` (or to ``[inventory.env_exempt]`` with a
    reason), and the feature's cell for each runtime that reads it is
    ``implemented``. An implemented cell (not ``via``) of that feature reads
    the variable too, or names the file that reads it for it
    (``env_elsewhere``, checked in code), or says why not (``env_missing``,
    counted as a gap);
  - every CLI flag declared by the CLI sources of ``[[inventory.cli]]``
    (``scripts/check_cli_flag_parity.py`` reads the declarations): it belongs
    to a feature's ``cli_flags``, and the feature's cell for that runtime is not
    ``n/a`` (a runtime that declares a flag has the entry point);
  - every language code the Python G2P and the Python runtime dispatch on
    (``[[inventory.languages]]``): a feature has ``language = "<code>"``;

  and an entry of the ledger that the code no longer has is stale;
* an empty ledger or an empty scan fails instead of passing.

Exit codes: 0 = the ledger holds, 1 = at least one violation.
"""

from __future__ import annotations

import argparse
import ast
import functools
import re
import subprocess
import sys
import tomllib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from check_cli_flag_parity import declared_flags  # noqa: E402  (intentional sys.path)
from gate_source import (  # noqa: E402
    count_test_functions,
    strip_comments_and_strings,
    string_literals,
)


MATRIX = "docs/spec/feature-matrix.toml"
PATHS_SOURCE = "scripts/cross_runtime_check.py"
PATHS_NAME = "RUNTIME_PATHS"
STATUSES = ("implemented", "n/a", "gap")

# Files this gate reads (Issue #1053). The ledger names implementation and
# test files across every runtime, and the inventory reads the runtimes'
# source trees, so the hook's files: and the workflow's paths: cover them.
INPUTS = (
    "toml:docs/spec/feature-matrix.toml",
    "scripts/cross_runtime_check.py",
    "src/**",
    "Sources/**",
    "android/**",
    "docker/**",
    "tests/PiperPlusG2PTests/**",
    "tests/PiperPlusTests/**",
    "tests/scripts/test_*.py",
    "scripts/test_*.py",
)

# Source files the inventory scans for env variables.
SOURCE_SUFFIXES = frozenset(
    {".py", ".rs", ".go", ".cs", ".c", ".cc", ".cpp", ".h", ".hpp",
     ".js", ".mjs", ".cjs", ".ts", ".kt", ".swift"}
)
# Tests, build helpers and generated trees are not runtime code.
NOT_RUNTIME_CODE = re.compile(
    r"(^|/)(tests?|Tests|__tests__|androidTest|benches|examples|scripts|"
    r"node_modules|dist|build|target|bin/Debug|bin/Release|obj|\.build)/"
    r"|(^|/)[^/]*\.Tests/"
    r"|_test\.go$|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$"
    r"|\.(test|spec)\.[mc]?[jt]s$|Tests?\.(cs|kt|swift)$"
    r"|(^|/)playwright\.config\.[mc]?js$"
)
ENV_NAME = re.compile(r"^PIPER_PLUS_[A-Z0-9_]*[A-Z0-9]$")
# JavaScript reads the environment by property, not by a string literal.
JS_ENV = re.compile(r"\bprocess\.env\.(PIPER_PLUS_[A-Z0-9_]*[A-Z0-9])\b")
JS_SUFFIXES = frozenset({".js", ".mjs", ".cjs", ".ts"})
# A ref with one of these extensions is a fixture: the test names it as a path.
FIXTURE_SUFFIXES = (".json", ".jsonl", ".toml", ".txt", ".wav", ".onnx", ".tsv", ".csv")


# ---------------------------------------------------------------- runtimes


def runtime_labels(root: Path) -> tuple[list[str], list[str]]:
    """Labels of ``RUNTIME_PATHS`` (read with ``ast``) and the errors."""
    source = root / PATHS_SOURCE
    if not source.exists():
        return [], [f"{PATHS_SOURCE} does not exist; the runtime list comes from it"]
    try:
        tree = ast.parse(source.read_text(encoding="utf-8"))
    except SyntaxError as exc:
        return [], [f"{PATHS_SOURCE}: does not parse ({exc})"]
    value = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names = [node.target.id]
        else:
            continue
        if PATHS_NAME in names:
            value = node.value
    if not isinstance(value, (ast.List, ast.Tuple)):
        return [], [f"{PATHS_SOURCE}: no '{PATHS_NAME} = [...]' list"]
    labels: list[str] = []
    errors: list[str] = []
    for row in value.elts:
        try:
            label, path = ast.literal_eval(row)
        except (ValueError, TypeError, SyntaxError):
            errors.append(f"{PATHS_SOURCE}: unreadable {PATHS_NAME} row: {ast.unparse(row)}")
            continue
        labels.append(label)
    if not labels and not errors:
        errors.append(f"{PATHS_SOURCE}: {PATHS_NAME} is empty")
    return labels, errors


def runtime_rows(root: Path) -> list[tuple[str, str]]:
    """``(label, path prefix)`` rows of ``RUNTIME_PATHS``."""
    tree = ast.parse((root / PATHS_SOURCE).read_text(encoding="utf-8"))
    for node in tree.body:
        target = node.target if isinstance(node, ast.AnnAssign) else None
        if isinstance(node, ast.Assign):
            target = next((t for t in node.targets if isinstance(t, ast.Name)), None)
        if isinstance(target, ast.Name) and target.id == PATHS_NAME:
            return [tuple(r) for r in ast.literal_eval(node.value)]
    return []


# ---------------------------------------------------------------- cells


@dataclass(frozen=True)
class Source:
    """A file read once: its string literals and its code without comments or strings."""

    suffix: str
    literals: tuple[str, ...]
    code: str
    # Test declarations in code; None for a file type with no test idiom.
    tests: int | None


@functools.cache
def parse_source(path: Path) -> Source:
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        tests = count_test_functions(text, path.suffix)
    except ValueError:
        tests = None
    return Source(
        path.suffix,
        tuple(string_literals(text, path.suffix)),
        strip_comments_and_strings(text, path.suffix),
        tests,
    )


def references(source: Source, ref: str) -> bool:
    """True when code (not a comment or a docstring) references ``ref``.

    * a fixture file name: a string literal that is the name or ends in /name
      (the rule of ``gate_source.names_path_literal``);
    * ``--flag``: a string literal that has the flag as a token (``--a=1`` too);
    * anything else: an identifier in code, or a string literal that is exactly it.
    """
    if ref.endswith(FIXTURE_SUFFIXES):
        name = ref.rsplit("/", 1)[-1]
        return any(
            not any(c.isspace() for c in body) and (body == name or body.endswith("/" + name))
            for body in source.literals
        )
    if ref.startswith("--"):
        token = re.compile(rf"(?<![\w-]){re.escape(ref)}(?![\w-])")
        return any(token.search(body) for body in source.literals)
    if ref in source.literals:
        return True
    return re.search(rf"(?<![\w$]){re.escape(ref)}(?![\w$])", source.code) is not None


def _check_test(root: Path, where: str, rel: str, refs: list[str]) -> list[str]:
    path = root / rel
    if not path.is_file():
        return [f"{where}: test {rel} does not exist"]
    source = parse_source(path)
    if source.tests is None:
        return [f"{where}: {rel} is not a test file of a known language ({path.suffix})"]
    if source.tests == 0:
        return [f"{where}: {rel} declares no test in code"]
    if not any(references(source, ref) for ref in refs):
        return [
            f"{where}: {rel} references none of refs {refs} in code "
            "(comments, docstrings and messages do not count)"
        ]
    return []


def _str_list(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) and v for v in value)


def _via_error(via: object, cells: dict) -> str | None:
    """Follow a ``via`` chain to the runtime that implements the behaviour."""
    seen: list[str] = []
    while True:
        target = cells.get(via) if isinstance(via, str) else None
        if not isinstance(target, dict) or target.get("status") != "implemented":
            return f"via {via!r} is not an implemented cell of this feature"
        if via in seen:
            return f"via chain {' -> '.join([*seen, via])} is a cycle"
        seen.append(via)
        if target.get("via") is None:
            return None
        via = target["via"]


def check_cell(root: Path, where: str, cell: object, cells: dict) -> list[str]:
    if not isinstance(cell, dict):
        return [f"{where}: a cell is a table with a status"]
    status = cell.get("status")
    if status not in STATUSES:
        return [f"{where}: status {status!r}, expected one of {STATUSES}"]
    for field, meaning in (
        ("env_missing", "the reason the runtime does not read it"),
        ("env_elsewhere", "the file outside this runtime that reads it for it"),
    ):
        value = cell.get(field, {})
        if not isinstance(value, dict) or not all(isinstance(v, str) and v.strip() for v in value.values()):
            return [f"{where}: {field} maps an env variable to {meaning}"]
        if value and (status != "implemented" or cell.get("via") is not None):
            return [f"{where}: {field} belongs to an implemented cell without via"]
    if status != "implemented":
        reason = cell.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            return [f"{where}: a {status} cell needs a reason"]
        return []
    errors: list[str] = []
    files = cell.get("files")
    if not _str_list(files) or not files:
        errors.append(f"{where}: an implemented cell names its implementation files")
    else:
        errors += [f"{where}: file {f} does not exist" for f in files if not (root / f).is_file()]
    via = cell.get("via")
    tests = cell.get("tests", [])
    refs = cell.get("refs", [])
    if via is not None:
        error = _via_error(via, cells)
        if error:
            errors.append(f"{where}: {error}")
    elif not tests:
        errors.append(f"{where}: an implemented cell names its tests (or via = a runtime that has them)")
    if tests:
        if not _str_list(tests) or not _str_list(refs) or not refs:
            errors.append(f"{where}: tests and refs are lists of strings, and refs is not empty")
        else:
            for rel in tests:
                errors += _check_test(root, where, rel, refs)
    return errors


def check_features(root: Path, features: list, labels: list[str]) -> list[str]:
    errors: list[str] = []
    keys = Counter(f.get("key") for f in features if isinstance(f, dict))
    errors += [f"{MATRIX}: feature key {k!r} appears {n} times" for k, n in keys.items() if n > 1]
    for index, feature in enumerate(features):
        if not isinstance(feature, dict):
            errors.append(f"{MATRIX}: feature #{index} is not a table")
            continue
        key = feature.get("key")
        if not isinstance(key, str) or not key:
            errors.append(f"{MATRIX}: feature #{index} has no key")
            continue
        if not isinstance(feature.get("label"), str) or not feature["label"].strip():
            errors.append(f"{MATRIX}: feature {key} has no label")
        contract = feature.get("contract")
        if contract is not None and not (root / str(contract)).is_file():
            errors.append(f"{MATRIX}: feature {key}: contract {contract} does not exist")
        for gate in feature.get("gates", []):
            if not (root / "scripts" / gate).is_file():
                errors.append(f"{MATRIX}: feature {key}: gate scripts/{gate} does not exist")
        pattern = feature.get("test_pattern")
        if pattern is not None:
            try:
                re.compile(pattern)
            except re.error as exc:
                errors.append(f"{MATRIX}: feature {key}: test_pattern does not compile ({exc})")
        for field in ("env", "cli_flags"):
            if not isinstance(feature.get(field, []), list):
                errors.append(f"{MATRIX}: feature {key}: {field} is a list")
        cells = feature.get("cells", {})
        if not isinstance(cells, dict):
            errors.append(f"{MATRIX}: feature {key}: cells is a table")
            continue
        for label in labels:
            if label not in cells:
                errors.append(
                    f"{MATRIX}: feature {key} has no cell for runtime {label!r} "
                    "(implemented / n/a / gap; every runtime of RUNTIME_PATHS needs one)"
                )
        for label in cells:
            if label not in labels:
                errors.append(
                    f"{MATRIX}: feature {key} has a cell for {label!r}, "
                    f"which is not a runtime of {PATHS_NAME} in {PATHS_SOURCE}"
                )
                continue
            errors += check_cell(root, f"{MATRIX}: {key} / {label}", cells[label], cells)
    return errors


def count_gaps(features: list) -> int:
    """``gap`` cells plus the env variables implemented cells do not read."""
    total = 0
    for feature in features:
        if not isinstance(feature, dict) or not isinstance(feature.get("cells"), dict):
            continue
        for cell in feature["cells"].values():
            if not isinstance(cell, dict):
                continue
            total += cell.get("status") == "gap"
            missing = cell.get("env_missing", {})
            total += len(missing) if isinstance(missing, dict) else 0
    return total


def check_gaps(matrix: dict, features: list) -> list[str]:
    limit = matrix.get("max_gaps")
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
        return [f"{MATRIX}: max_gaps is the number of gap cells (an integer >= 0)"]
    have = count_gaps(features)
    if have > limit:
        return [
            f"{MATRIX}: {have} gaps (gap cells + env_missing entries), max_gaps is {limit}. A new behaviour is "
            "implemented in every runtime it applies to, or the PR says why it cannot be; "
            "max_gaps does not go up"
        ]
    if have < limit:
        return [f"{MATRIX}: {have} gaps (gap cells + env_missing entries), max_gaps is {limit}; lower max_gaps to {have}"]
    return []


# ---------------------------------------------------------------- inventory


def _tracked(root: Path, prefix: str) -> list[str]:
    """Repo-relative files under ``prefix``: git's list in a checkout, else a walk."""
    if (root / ".git").exists():
        proc = subprocess.run(
            ["git", "ls-files", "-z", "--", prefix],
            cwd=root, capture_output=True, check=False,
        )
        if proc.returncode == 0:
            return [p for p in proc.stdout.decode("utf-8").split("\0") if p]
    base = root / prefix
    if not base.is_dir():
        return []
    return sorted(p.relative_to(root).as_posix() for p in base.rglob("*") if p.is_file())


def scan_env(root: Path, rows: list[tuple[str, str]]) -> dict[str, dict[str, set[str]]]:
    """env name -> runtime label -> files of runtime code that read it."""
    found: dict[str, dict[str, set[str]]] = {}
    for label, prefix in rows:
        for rel in _tracked(root, prefix):
            suffix = Path(rel).suffix
            if suffix not in SOURCE_SUFFIXES or NOT_RUNTIME_CODE.search(rel):
                continue
            path = root / rel
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if "PIPER_PLUS_" not in text:
                continue
            names = {body for body in string_literals(text, suffix) if ENV_NAME.match(body)}
            if suffix in JS_SUFFIXES:
                names |= set(JS_ENV.findall(strip_comments_and_strings(text, suffix)))
            for name in names:
                found.setdefault(name, {}).setdefault(label, set()).add(rel)
    return found


def scan_cli(root: Path, sources: list) -> tuple[dict[str, set[str]], list[str]]:
    """flag (hyphen form) -> runtime labels whose CLI declares it."""
    found: dict[str, set[str]] = {}
    errors: list[str] = []
    for entry in sources:
        rel, label = entry.get("path", ""), entry.get("runtime", "")
        path = root / rel
        if not path.is_file():
            errors.append(f"{MATRIX}: [[inventory.cli]] {rel} does not exist")
            continue
        try:
            flags = declared_flags(path)
        except ValueError as exc:
            errors.append(f"{MATRIX}: [[inventory.cli]] {rel}: {exc}")
            continue
        if not flags:
            errors.append(f"{MATRIX}: [[inventory.cli]] {rel} declares no flag (moved?)")
        for flag in flags:
            found.setdefault(flag.replace("_", "-"), set()).add(label)
    return found, errors


def scan_languages(root: Path, sources: list) -> tuple[set[str], list[str]]:
    """Language codes of the dispatch tables named in ``[[inventory.languages]]``."""
    codes: set[str] = set()
    errors: list[str] = []
    for entry in sources:
        rel, name = entry.get("path", ""), entry.get("name", "")
        path = root / rel
        if not path.is_file():
            errors.append(f"{MATRIX}: [[inventory.languages]] {rel} does not exist")
            continue
        value = None
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            targets = (
                [node.target] if isinstance(node, ast.AnnAssign)
                else node.targets if isinstance(node, ast.Assign) else []
            )
            if any(isinstance(t, ast.Name) and t.id == name for t in targets):
                value = node.value
        here: set[str] = set()
        if isinstance(value, ast.Dict):
            here = {k.value for k in value.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
        elif isinstance(value, (ast.List, ast.Tuple)):
            for elt in value.elts:
                first = elt.elts[0] if isinstance(elt, (ast.Tuple, ast.List)) and elt.elts else elt
                if isinstance(first, ast.Constant) and isinstance(first.value, str):
                    here.add(first.value)
        here = {c for c in here if not c.startswith("_")}
        if not here:
            errors.append(f"{MATRIX}: [[inventory.languages]] {rel}: no {name} table of language codes")
        codes |= here
    return codes, errors


def _check_elsewhere(root: Path, where: str, name: str, rel: str) -> list[str]:
    """``env_elsewhere``: the named file really reads the variable in code."""
    path = root / rel
    if not path.is_file():
        return [f"{MATRIX}: {where}: env_elsewhere {name} names {rel}, which does not exist"]
    source = parse_source(path)
    js = path.suffix in JS_SUFFIXES and re.search(rf"\bprocess\.env\.{name}\b", source.code)
    if name not in source.literals and not js:
        return [f"{MATRIX}: {where}: env_elsewhere {name} names {rel}, whose code does not read {name}"]
    return []


def check_inventory(root: Path, matrix: dict, features: list, rows: list[tuple[str, str]]) -> list[str]:
    inventory = matrix.get("inventory", {})
    errors: list[str] = []
    by_key = {f["key"]: f for f in features if isinstance(f, dict) and isinstance(f.get("key"), str)}

    def cell_status(feature: dict, label: str) -> str | None:
        cell = feature.get("cells", {}).get(label)
        return cell.get("status") if isinstance(cell, dict) else None

    # env variables
    env_owner: dict[str, list[str]] = {}
    for key, feature in by_key.items():
        for name in feature.get("env", []):
            env_owner.setdefault(name, []).append(key)
    exempt = inventory.get("env_exempt", {})
    env = scan_env(root, rows)
    if not env:
        errors.append("inventory: no PIPER_PLUS_* env variable found in runtime code (the scan is broken)")
    for name, readers in sorted(env.items()):
        owners = env_owner.get(name, [])
        if not owners:
            if name not in exempt:
                where = ", ".join(f"{label}: {sorted(files)[0]}" for label, files in sorted(readers.items()))
                errors.append(
                    f"inventory: env {name} is read by runtime code ({where}) but no feature lists it "
                    f"in env (or [inventory.env_exempt] with a reason) in {MATRIX}"
                )
            continue
        for label in sorted(readers):
            if not any(cell_status(by_key[key], label) == "implemented" for key in owners):
                cells = ", ".join(f"{key} / {label} is {cell_status(by_key[key], label)!r}" for key in owners)
                errors.append(
                    f"inventory: {sorted(readers[label])[0]} ({label}) reads {name}, "
                    f"but {cells}; make it implemented"
                )
    # An implemented cell (not via) of a feature with env variables reads each
    # of them, or says in env_missing why not; each such entry counts as a gap.
    for key, feature in by_key.items():
        names = feature.get("env", [])
        for label, cell in feature.get("cells", {}).items():
            if not isinstance(cell, dict) or cell.get("status") != "implemented" or cell.get("via"):
                continue
            missing = cell.get("env_missing", {})
            elsewhere = cell.get("env_elsewhere", {})
            if not isinstance(missing, dict) or not isinstance(elsewhere, dict):
                continue
            for field, table in (("env_missing", missing), ("env_elsewhere", elsewhere)):
                for name in table:
                    if name not in names:
                        errors.append(f"{MATRIX}: {key} / {label}: {field} {name} is not in the env of {key}")
            for name in names:
                reads = label in env.get(name, {})
                if name in missing and name in elsewhere:
                    errors.append(f"{MATRIX}: {key} / {label}: {name} is in both env_missing and env_elsewhere")
                elif reads and (name in missing or name in elsewhere):
                    field = "env_missing" if name in missing else "env_elsewhere"
                    errors.append(
                        f"inventory: {key} / {label} lists {name} in {field} but reads it "
                        f"({sorted(env[name][label])[0]}); remove the entry"
                        + (" and lower max_gaps" if field == "env_missing" else "")
                    )
                elif name in elsewhere:
                    errors += _check_elsewhere(root, f"{key} / {label}", name, elsewhere[name])
                elif not reads and name not in missing:
                    errors.append(
                        f"inventory: {key} / {label} does not read {name} (no runtime code of {label} names it); "
                        f"read it, add env_elsewhere.{name} = \"<file that reads it for this runtime>\", "
                        f"or add env_missing.{name} = \"<reason>\" (it counts as a gap)"
                    )
    for name, keys in env_owner.items():
        if name not in env:
            errors.append(f"{MATRIX}: env {name} of {', '.join(keys)} is read by no runtime code (stale)")
    for name, reason in exempt.items():
        if not isinstance(reason, str) or not reason.strip():
            errors.append(f"{MATRIX}: [inventory.env_exempt] {name} needs a reason")
        if name not in env:
            errors.append(f"{MATRIX}: [inventory.env_exempt] {name} is read by no runtime code (stale)")
        if name in env_owner:
            errors.append(f"{MATRIX}: {name} is both exempt and in env of {', '.join(env_owner[name])}")

    # CLI flags
    flag_owner: dict[str, list[str]] = {}
    for key, feature in by_key.items():
        for flag in feature.get("cli_flags", []):
            flag_owner.setdefault(flag, []).append(key)
    cli_sources = inventory.get("cli", [])
    labels = {label for label, _ in rows}
    for entry in cli_sources:
        if entry.get("runtime") not in labels:
            errors.append(f"{MATRIX}: [[inventory.cli]] runtime {entry.get('runtime')!r} is not in {PATHS_NAME}")
    flags, cli_errors = scan_cli(root, cli_sources)
    errors += cli_errors
    if not flags:
        errors.append(f"inventory: no CLI flag found (add the CLI sources to [[inventory.cli]] in {MATRIX})")
    for flag, declarers in sorted(flags.items()):
        owners = flag_owner.get(flag, [])
        if not owners:
            errors.append(
                f"inventory: --{flag} is declared by {', '.join(sorted(declarers))} "
                f"but no feature lists it in cli_flags in {MATRIX}"
            )
            continue
        for label in sorted(declarers):
            if all(cell_status(by_key[key], label) == "n/a" for key in owners):
                errors.append(
                    f"inventory: the {label} CLI declares --{flag}, so the cell "
                    f"{' / '.join(owners)} / {label} is not n/a (implemented, or gap when the flag does nothing)"
                )
    for flag, keys in flag_owner.items():
        if flag not in flags:
            errors.append(f"{MATRIX}: --{flag} of {', '.join(keys)} is declared by no CLI source (stale)")

    # language codes
    codes, lang_errors = scan_languages(root, inventory.get("languages", []))
    errors += lang_errors
    if not codes:
        errors.append(f"inventory: no language code found (add [[inventory.languages]] to {MATRIX})")
    have = {f.get("language"): key for key, f in by_key.items() if f.get("language")}
    for code in sorted(codes - set(have)):
        errors.append(f"inventory: language code {code!r} is dispatched on but no feature has language = {code!r}")
    for code in sorted(set(have) - codes):
        errors.append(f"{MATRIX}: feature {have[code]} has language {code!r}, which no dispatch table has (stale)")
    return errors


# ---------------------------------------------------------------- entry


def load(root: Path, rel: str = MATRIX) -> tuple[dict, list[str]]:
    path = root / rel
    if not path.is_file():
        return {}, [f"{rel} does not exist"]
    try:
        return tomllib.loads(path.read_text(encoding="utf-8")), []
    except tomllib.TOMLDecodeError as exc:
        return {}, [f"{rel}: {exc}"]


def check(root: Path, fragment: Path | None = None) -> list[str]:
    """One message per violation; empty when the ledger holds.

    ``fragment``: check only the cells of a partial ledger (no inventory, no
    max_gaps), for writing one feature at a time.
    """
    labels, errors = runtime_labels(root)
    if fragment is not None:
        try:
            matrix = tomllib.loads(fragment.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            return [f"{fragment}: {exc}"]
    else:
        matrix, load_errors = load(root)
        if load_errors:
            return errors + load_errors
    features = matrix.get("feature", [])
    if not isinstance(features, list) or not features:
        return errors + [f"{MATRIX}: no [[feature]]; the ledger is empty"]
    errors += check_features(root, features, labels)
    if fragment is None:
        errors += check_gaps(matrix, features)
        errors += check_inventory(root, matrix, features, runtime_rows(root) if labels else [])
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--fragment", type=Path, help="check the cells of a partial ledger only")
    args = parser.parse_args(argv)
    errors = check(args.root, args.fragment)
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)
    if errors:
        print(f"feature matrix: {len(errors)} violation(s)", file=sys.stderr)
        return 1
    matrix, _ = load(args.root)
    features = matrix.get("feature", []) if args.fragment is None else []
    if features:
        print(f"feature matrix: OK ({len(features)} features, {count_gaps(features)} gaps)")
    else:
        print("feature matrix: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
