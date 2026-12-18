#!/usr/bin/env python3
"""Drift check between docs/spec/text-splitter-contract.toml and Python canonical.

The contract toml lists canonical closing-punctuation + sentence-terminator
codepoints. This script verifies the Python canonical implementation
(``src/python_run/piper_plus/text_splitter.py``) matches the *python* runtime row
projected by ``regenerate_text_splitter_fixture.py``.

Per-runtime divergences (Rust / Go / C# / C++) are tracked in
``regenerate_text_splitter_fixture.py``'s RUNTIME_*_OMITS tables and validated
by per-runtime tests, not here.

It also checks that every test listed in the contract's
``[consumers].split_case_tests`` exists, declares a test and still reads
``split_cases`` from the fixture, so a runtime cannot stop checking where
sentences split (Issue #831: "3.14" and "e.g." split into fragments), and that
the list covers every runtime in ``RUNTIME_PREFIXES``.

The read is judged on code, not prose (Issue #1055): the fixture path must be
a string literal (``"tests/fixtures/text_splitter/contract.json"``, or
``"text_splitter"`` and ``"contract.json"`` as path parts), and ``split_cases``
a key literal, a Go struct tag or a member access. Comments, docstrings and
messages that mention them do not count.

Usage:
    python scripts/check_text_splitter_contract.py            # CI mode
    python scripts/check_text_splitter_contract.py --verbose
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

# Files this gate reads (Issue #1053). The trigger-coverage gate requires the
# hook's files: and the paths: of each workflow that runs this gate to match
# them, and the gate-inputs audit test runs this script and fails on a
# tracked file it opens that is not declared here.
INPUTS = ("toml:docs/spec/text-splitter-contract.toml",)
REPO_ROOT = Path(__file__).resolve().parent.parent
SPLITTER_PATH = REPO_ROOT / "src/python_run/piper_plus/text_splitter.py"
CONTRACT_PATH = REPO_ROOT / "docs/spec/text-splitter-contract.toml"
FIXTURE_DIR_PART = "text_splitter"
FIXTURE_FILE = "contract.json"
# Every runtime with a splitter must have at least one split-case consumer.
RUNTIME_PREFIXES: dict[str, str] = {
    "python": "src/python_run/",
    "rust": "src/rust/",
    "go": "src/go/",
    "csharp": "src/csharp/",
    "cpp": "src/cpp/",
    "wasm": "src/wasm/",
}

# Lazy import so this script doesn't need the runtime in PYTHONPATH.
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from gate_source import (  # noqa: E402  (intentional sys.path)
    count_test_functions,
    names_path_literal,
    string_literals,
    strip_comments_and_strings,
)
from regenerate_text_splitter_fixture import (  # noqa: E402  (intentional sys.path)
    build_fixture,
)

_SPLIT_CASES_MEMBER = re.compile(r"\bsplit_cases\b")


def _extract_set(text: str, name: str) -> set[str]:
    """Extract a frozenset literal '{...}' assigned to *name* in *text*.

    Returns the set of single-character string elements. Comments after each
    element are tolerated. We only support string literals (single or double
    quoted) — non-string elements raise.
    """
    # Match: NAME: frozenset[str] = frozenset(\n    {\n      ...,\n    }\n)
    # or:    NAME = frozenset({...})
    pat = re.compile(
        rf"^{re.escape(name)}\s*(?::\s*\S+\s*)?=\s*frozenset\(\s*\{{(.*?)\}}\s*\)",
        flags=re.MULTILINE | re.DOTALL,
    )
    m = pat.search(text)
    if not m:
        raise ValueError(f"could not find frozenset assignment for {name!r}")

    body = m.group(1)
    # Strip line comments
    body = re.sub(r"#[^\n]*", "", body)
    # Each element: '"x"' or "'x'" — extract them
    elements: set[str] = set()
    for tok in re.finditer(r"(?:'((?:\\.|[^'\\])*)'|\"((?:\\.|[^\"\\])*)\")", body):
        s = tok.group(1) if tok.group(1) is not None else tok.group(2)
        # Decode python escape sequences only if the literal contains them.
        # Already-decoded UTF-8 source chars are passed through unchanged.
        if "\\" in s:
            try:
                decoded = s.encode("utf-8").decode("unicode_escape")
            except UnicodeDecodeError:
                decoded = s
        else:
            decoded = s
        if len(decoded) != 1:
            raise ValueError(
                f"element {s!r} in {name} is not a single character "
                f"(decoded={decoded!r})"
            )
        elements.add(decoded)
    return elements


def load_contract(path: Path = CONTRACT_PATH) -> dict:
    with path.open("rb") as f:
        return tomllib.load(f)


def _reads_fixture(text: str, suffix: str) -> bool:
    """The fixture path is a literal, whole or joined from parts."""
    if names_path_literal(text, suffix, f"{FIXTURE_DIR_PART}/{FIXTURE_FILE}"):
        return True
    return names_path_literal(text, suffix, FIXTURE_FILE) and FIXTURE_DIR_PART in string_literals(text, suffix)


def _reads_split_cases(text: str, suffix: str) -> bool:
    """``split_cases`` is a key literal, a Go struct tag or a member access."""
    for body in string_literals(text, suffix):
        if body == "split_cases" or '"split_cases"' in body:
            return True
    return bool(_SPLIT_CASES_MEMBER.search(strip_comments_and_strings(text, suffix)))


def _file_problems(rel: str, path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    try:
        declared = count_test_functions(text, path.suffix)
    except ValueError as exc:
        return [f"{rel}: {exc}"]
    if declared == 0:
        return [f"{rel}: declares no test"]
    missing = []
    if not _reads_fixture(text, path.suffix):
        missing.append(f"{FIXTURE_DIR_PART}/{FIXTURE_FILE} path")
    if not _reads_split_cases(text, path.suffix):
        missing.append("split_cases")
    if missing:
        return [f"{rel}: no longer reads the fixture's split cases (missing {missing} in code)"]
    return []


def consumer_problems(
    contract: dict,
    root: Path = REPO_ROOT,
    *,
    runtimes: dict[str, str] | None = None,
) -> list[str]:
    """Problems with the tests that check the fixture's split cases.

    ``runtimes`` maps a runtime to the path prefix of its tests (default:
    RUNTIME_PREFIXES); each must have at least one listed consumer.
    """
    if runtimes is None:
        runtimes = RUNTIME_PREFIXES
    tests = contract.get("consumers", {}).get("split_case_tests", [])
    if not tests:
        return ["[consumers].split_case_tests is empty"]
    problems: list[str] = []
    for runtime, prefix in runtimes.items():
        if not any(rel.startswith(prefix) for rel in tests):
            problems.append(f"runtime '{runtime}' has no consumer under {prefix} in [consumers].split_case_tests")
    for rel in tests:
        path = root / rel
        if not path.is_file():
            problems.append(f"{rel}: listed in [consumers].split_case_tests but does not exist")
            continue
        problems += _file_problems(rel, path)
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    fixture = build_fixture()
    py_expected_close = {chr(cp) for cp in fixture["runtimes"]["python"]["closing_punctuation"]}
    py_expected_term = {chr(cp) for cp in fixture["runtimes"]["python"]["sentence_terminators"]}

    text = SPLITTER_PATH.read_text(encoding="utf-8")
    actual_close = _extract_set(text, "_CLOSING_PUNCTUATION")
    actual_term = _extract_set(text, "_SENTENCE_TERMINATORS")

    errors: list[str] = []
    if actual_close != py_expected_close:
        missing = py_expected_close - actual_close
        extra = actual_close - py_expected_close
        if missing:
            errors.append(
                f"  _CLOSING_PUNCTUATION missing chars (codepoints): "
                f"{sorted(ord(c) for c in missing)}"
            )
        if extra:
            errors.append(
                f"  _CLOSING_PUNCTUATION has unexpected chars (codepoints): "
                f"{sorted(ord(c) for c in extra)}"
            )
    elif args.verbose:
        print(f"  OK _CLOSING_PUNCTUATION: {len(actual_close)} chars")

    if actual_term != py_expected_term:
        missing = py_expected_term - actual_term
        extra = actual_term - py_expected_term
        if missing:
            errors.append(
                f"  _SENTENCE_TERMINATORS missing chars (codepoints): "
                f"{sorted(ord(c) for c in missing)}"
            )
        if extra:
            errors.append(
                f"  _SENTENCE_TERMINATORS has unexpected chars (codepoints): "
                f"{sorted(ord(c) for c in extra)}"
            )
    elif args.verbose:
        print(f"  OK _SENTENCE_TERMINATORS: {len(actual_term)} chars")

    problems = consumer_problems(load_contract())
    errors += [f"  {p}" for p in problems]
    if not problems and args.verbose:
        print("  OK [consumers].split_case_tests read the fixture's split cases")

    if errors:
        print("ERROR: text-splitter contract drift detected:", file=sys.stderr)
        for err in errors:
            print(err, file=sys.stderr)
        print(
            "Update docs/spec/text-splitter-contract.toml or text_splitter.py "
            "(or scripts/regenerate_text_splitter_fixture.py's RUNTIME_*_OMITS) so they agree.",
            file=sys.stderr,
        )
        return 1

    print(
        "OK: text-splitter contract (docs/spec/text-splitter-contract.toml) "
        "matches Python canonical (src/python_run/piper_plus/text_splitter.py)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
