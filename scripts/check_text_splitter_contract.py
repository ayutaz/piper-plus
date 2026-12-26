#!/usr/bin/env python3
"""Drift check between docs/spec/text-splitter-contract.toml and Python canonical.

The contract toml lists canonical closing-punctuation + sentence-terminator
codepoints. This script verifies the Python canonical implementation
(``src/python_run/piper_plus/text_splitter.py``) matches the *python* runtime row
projected by ``regenerate_text_splitter_fixture.py``.

Every codepoint a runtime omits in ``regenerate_text_splitter_fixture.py``'s
``RUNTIME_*_OMITS`` tables must be a ``[[known_differences]]`` row of the
contract (runtime, set, codepoint, reason, issue or until), and every such
row must match an omission: Rust and C# once omitted U+FF0E with no issue,
and the fixture pinned the difference as if it were the rule (Issue #1093).
The fixture's runtime keys map to registry labels in ``[fixture_runtimes]``.

The consumers are the contract's ``[[consumers]]`` rows, one per runtime of
``scripts/runtime_registry.py``, checked by ``contract_consumers.check_consumers``
(a covered row's tests read the fixture and call the runtime's production
split entry point in code). On top of that, every test of a covered or gap
row must still read ``split_cases`` from the fixture, so a runtime cannot stop
checking where sentences split (Issue #831: "3.14" and "e.g." split into
fragments).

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
INPUTS = (
    "toml:docs/spec/text-splitter-contract.toml",
    "scripts/runtime_registry.py",
)
REPO_ROOT = Path(__file__).resolve().parent.parent
SPLITTER_PATH = REPO_ROOT / "src/python_run/piper_plus/text_splitter.py"
CONTRACT_REL = "docs/spec/text-splitter-contract.toml"
CONTRACT_PATH = REPO_ROOT / CONTRACT_REL
FIXTURE_DIR_PART = "text_splitter"
FIXTURE_FILE = "contract.json"
FIXTURE_REL = f"tests/fixtures/{FIXTURE_DIR_PART}/{FIXTURE_FILE}"
# The RUNTIME_*_OMITS table each [[known_differences]] `set` names.
OMIT_SETS = ("closing_punctuation", "sentence_terminators")

# Lazy import so this script doesn't need the runtime in PYTHONPATH.
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from contract_consumers import (  # noqa: E402  (intentional sys.path)
    Runtime,
    check_consumers,
    check_known_differences,
    read_registry,
)
from gate_source import (  # noqa: E402  (intentional sys.path)
    count_test_functions,
    names_path_literal,
    string_literals,
    strip_comments_and_strings,
)
from regenerate_text_splitter_fixture import (  # noqa: E402  (intentional sys.path)
    RUNTIME_CLOSING_OMITS,
    RUNTIME_TERMINATOR_OMITS,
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
    return names_path_literal(
        text, suffix, FIXTURE_FILE
    ) and FIXTURE_DIR_PART in string_literals(text, suffix)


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
        return [
            f"{rel}: no longer reads the fixture's split cases (missing {missing} in code)"
        ]
    return []


def _as_list(value: object) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def consumer_problems(
    contract: dict,
    root: Path = REPO_ROOT,
    *,
    runtimes: list[Runtime] | None = None,
) -> list[str]:
    """Problems with the contract's ``[[consumers]]`` rows.

    The shared checks of ``contract_consumers.check_consumers`` (one row per
    runtime of ``runtimes``, default the registry; a covered row's tests
    exist, read the fixture and call its entry points in code), then: every
    test of a covered or gap row reads ``split_cases`` from the fixture.
    """
    if runtimes is None:
        runtimes, errors = read_registry(root)
        if errors:
            return errors
    problems = check_consumers(root, CONTRACT_REL, contract, runtimes=runtimes)
    rows = contract.get("consumers")
    if not isinstance(rows, list):
        return problems
    default = contract.get("consumer_defaults", {}).get("fixture")
    if default != FIXTURE_REL:
        problems.append(
            f"{CONTRACT_REL}: [consumer_defaults].fixture is {default!r}, expected {FIXTURE_REL!r}"
        )
    for row in rows:
        if not isinstance(row, dict) or row.get("status") not in ("covered", "gap"):
            continue
        for rel in _as_list(row.get("test")):
            path = root / rel if isinstance(rel, str) else None
            if path is None or not path.is_file():
                continue  # reported by check_consumers
            problems += _file_problems(rel, path)
    return problems


def _codepoint(value: object) -> int | None:
    if isinstance(value, str) and re.fullmatch(r"U\+[0-9A-F]{4,6}", value):
        return int(value[2:], 16)
    return None


def known_difference_problems(
    contract: dict,
    *,
    closing_omits: dict[str, list[int]] | None = None,
    terminator_omits: dict[str, list[int]] | None = None,
    labels: set[str] | None = None,
) -> list[str]:
    """Every omitted codepoint is a ``[[known_differences]]`` row, and back.

    ``closing_omits`` / ``terminator_omits`` default to the
    ``RUNTIME_*_OMITS`` tables of ``regenerate_text_splitter_fixture.py``;
    their keys are the fixture's runtime names, which ``[fixture_runtimes]``
    maps to the registry labels (``labels``, default the registry). A row
    with a ``set`` key is an omission; a row without one is another known
    difference and only needs the shared reason / issue checks.
    """
    if closing_omits is None:
        closing_omits = RUNTIME_CLOSING_OMITS
    if terminator_omits is None:
        terminator_omits = RUNTIME_TERMINATOR_OMITS
    if labels is None:
        runtimes, errors = read_registry(REPO_ROOT)
        if errors:
            return errors
        labels = {r.label for r in runtimes}
    omits = {
        "closing_punctuation": closing_omits,
        "sentence_terminators": terminator_omits,
    }
    problems = check_known_differences(CONTRACT_REL, contract, labels=labels)

    mapping = contract.get("fixture_runtimes")
    if not isinstance(mapping, dict):
        return problems + [
            f"{CONTRACT_REL}: no [fixture_runtimes] table (fixture runtime key -> registry label)"
        ]
    for key, label in mapping.items():
        if label not in labels:
            problems.append(
                f"{CONTRACT_REL}: [fixture_runtimes].{key} = {label!r} is not a runtime of scripts/runtime_registry.py"
            )
    for set_name, table in omits.items():
        for key in sorted(set(table) - set(mapping)):
            problems.append(
                f"{CONTRACT_REL}: runtime {key!r} of RUNTIME_{set_name.upper()}_OMITS has no entry in [fixture_runtimes]"
            )
        for key in sorted(set(mapping) - set(table)):
            problems.append(
                f"{CONTRACT_REL}: [fixture_runtimes].{key} is not a runtime of the RUNTIME_*_OMITS tables"
            )

    wanted: set[tuple[str, str, int]] = {
        (set_name, mapping.get(key, key), cp)
        for set_name, table in omits.items()
        for key, cps in table.items()
        for cp in cps
    }
    rows = contract.get("known_differences", [])
    stated: set[tuple[str, str, int]] = set()
    for i, row in enumerate(rows if isinstance(rows, list) else []):
        if not isinstance(row, dict) or "set" not in row:
            continue
        where = f"{CONTRACT_REL}: known_differences[{i}]"
        set_name, cp = row.get("set"), _codepoint(row.get("codepoint"))
        if set_name not in OMIT_SETS:
            problems.append(
                f"{where}: set {set_name!r}, expected one of {', '.join(OMIT_SETS)}"
            )
            continue
        if cp is None:
            problems.append(
                f'{where}: codepoint {row.get("codepoint")!r}, expected "U+XXXX"'
            )
            continue
        for label in _as_list(row.get("runtime")):
            key = (set_name, label, cp)
            stated.add(key)
            if key not in wanted:
                problems.append(
                    f"{where}: {label} does not omit U+{cp:04X} from {set_name} "
                    "(RUNTIME_*_OMITS in scripts/regenerate_text_splitter_fixture.py); remove the row"
                )
    for set_name, label, cp in sorted(wanted - stated):
        problems.append(
            f"{CONTRACT_REL}: {label} omits U+{cp:04X} from {set_name} but no [[known_differences]] row "
            f'says why (runtime = "{label}", set = "{set_name}", codepoint = "U+{cp:04X}", reason, issue)'
        )
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    fixture = build_fixture()
    py_expected_close = {
        chr(cp) for cp in fixture["runtimes"]["python"]["closing_punctuation"]
    }
    py_expected_term = {
        chr(cp) for cp in fixture["runtimes"]["python"]["sentence_terminators"]
    }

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

    contract = load_contract()
    problems = consumer_problems(contract) + known_difference_problems(contract)
    errors += [f"  {p}" for p in problems]
    if not problems and args.verbose:
        print("  OK [[consumers]] rows and [[known_differences]] agree")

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
