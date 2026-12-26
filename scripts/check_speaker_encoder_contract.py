#!/usr/bin/env python3
"""Drift check for docs/spec/speaker-encoder-contract.toml.

The contract (rule in ``docs/reference/speaker-encoder-contract.md``, rows
in the TOML) has two layers that share one fixture,
``test/fixtures/speaker_encoder_golden.json``:

* ``[[consumers]]``: the E2E cosine gate. A runtime's voice cloning entry
  (what ``--reference-audio`` calls) gives the fixture's embedding.
* ``[[mel_consumers]]``: mel parity. The production mel front end that
  entry runs gives the fixture's mel values.

Layer 2 tests are opt-in at run time (they skip until the fixture has an
``e2e_cosine_gate`` block and the encoder ONNX is local), so the gate checks
that each runtime's test is wired to the fixture and the entry, not that it
passed.

Issue #1060: the gate once checked only that each test file existed, then
read the Markdown tables with a hand-written list of six runtimes and
accepted a test that named any ONE fixture key. Now:

1. The fixture exists, has ``hann_window`` / ``mel_filterbank`` and the
   pinned number of test cases; an ``e2e_cosine_gate`` block, when present,
   declares a 256-dim expected embedding and a cosine_threshold in (0, 1].
2. Both arrays have one row per runtime of ``scripts/runtime_registry.py``,
   checked by ``contract_consumers.check_consumers``: a covered test exists,
   declares a test, reads the fixture (a path literal in code) and calls
   every entry point in code; n/a and gap rows carry a reason, gap an issue.
3. Every test of a layer (covered and gap rows, and the Python reference in
   ``[reference]``) names EVERY key of ``[layers.<array>].required_keys`` in
   code -- not in a comment or a docstring -- except the keys a reasoned
   ``[[layers.<array>.exceptions]]`` entry lets that runtime's test lack
   (an exception whose key the test names after all fails as stale).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path

from contract_consumers import (
    check_consumers,
    check_known_differences,
    read_registry,
)
from gate_source import (
    count_test_functions,
    names_path_literal,
    strip_comments_and_docstrings,
)
from platform_utils import force_utf8_output


force_utf8_output()

# Files this gate reads (Issue #1053): the contract and every path it names
# (consumer tests, fixture, generator), the runtime list, and the Markdown
# that explains the rule and must point at the contract.
INPUTS = (
    "toml:docs/spec/speaker-encoder-contract.toml",
    "scripts/runtime_registry.py",
    "docs/reference/speaker-encoder-contract.md",
)
REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT = "docs/spec/speaker-encoder-contract.toml"
DOC = "docs/reference/speaker-encoder-contract.md"
# The consumer arrays of the contract: layer 1 (mel parity), layer 2 (E2E).
ARRAYS = ("mel_consumers", "consumers")


def _as_list(value: object) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _load(root: Path) -> tuple[dict | None, list[str]]:
    path = root / CONTRACT
    if not path.exists():
        return None, [f"contract missing: {CONTRACT}"]
    try:
        return tomllib.loads(path.read_text(encoding="utf-8")), []
    except tomllib.TOMLDecodeError as exc:
        return None, [f"{CONTRACT}: {exc}"]


def _required_keys(contract: dict, array: str) -> tuple[list[str], list[str]]:
    layer = contract.get("layers", {}).get(array)
    where = f"{CONTRACT}: [layers.{array}]"
    if not isinstance(layer, dict):
        return [], [f"{where} is missing (the fixture keys its tests read)"]
    keys = layer.get("required_keys")
    if not keys or not all(isinstance(k, str) and k for k in keys):
        return [], [f"{where}.required_keys must list the fixture keys, got {keys!r}"]
    return list(keys), []


def _named_keys(text: str, suffix: str, keys: list[str]) -> set[str]:
    """The ``keys`` the file names in code (not in a comment or a docstring)."""
    code = strip_comments_and_docstrings(text, suffix)
    return {k for k in keys if re.search(rf"\b{re.escape(k)}\b", code)}


def key_problem(
    text: str, suffix: str, keys: list[str], excepted: set[str] = frozenset()
) -> str | None:
    """Which of ``keys`` the file does not name in code, or None.

    ``excepted`` keys may be missing (a reasoned exception of the layer); one
    the file names after all is a stale exception.
    """
    named = _named_keys(text, suffix, keys)
    missing = [k for k in keys if k not in named and k not in excepted]
    stale = sorted(k for k in excepted if k in named)
    problems = []
    if missing:
        problems.append(
            f"does not name every fixture key of the layer in code (missing "
            f"{', '.join(missing)}; a comment or a docstring does not count)"
        )
    if stale:
        problems.append(
            f"names {', '.join(stale)} now; remove the layer's exception for it"
        )
    return "; ".join(problems) or None


def _exceptions(contract: dict, array: str) -> tuple[dict[str, set[str]], list[str]]:
    """Runtime label -> fixture keys its test may lack, and shape errors."""
    rows = contract["layers"][array].get("exceptions") or []
    where = f"{CONTRACT}: [[layers.{array}.exceptions]]"
    labels = {
        label
        for row in contract.get(array) or []
        if isinstance(row, dict) and row.get("status") != "n/a" and row.get("test")
        for label in _as_list(row.get("runtime"))
    }
    keys = set(contract["layers"][array].get("required_keys") or [])
    out: dict[str, set[str]] = {}
    errors: list[str] = []
    for i, row in enumerate(rows if isinstance(rows, list) else [rows]):
        if not isinstance(row, dict):
            errors.append(f"{where}[{i}]: write a table with runtime, keys, reason")
            continue
        excepted = set(_as_list(row.get("keys")))
        if not excepted or not excepted <= keys:
            errors.append(
                f"{where}[{i}]: keys {sorted(excepted)} must be some of {sorted(keys)}"
            )
        for label in _as_list(row.get("runtime")):
            if label not in labels:
                errors.append(
                    f"{where}[{i}]: runtime {label!r} has no test row in [[{array}]]"
                )
            out.setdefault(label, set()).update(excepted)
    return out, errors


def _check_test_keys(
    root: Path,
    rel: str,
    label: str,
    keys: list[str],
    fixture_name: str,
    excepted: set[str] = frozenset(),
) -> list[str]:
    path = root / rel
    if not path.is_file():
        return [f"{rel} ({label}): test file missing"]
    text = path.read_text(encoding="utf-8", errors="replace")
    errors: list[str] = []
    try:
        declared = count_test_functions(text, path.suffix)
    except ValueError as exc:
        return [f"{rel}: {exc}"]
    if declared == 0:
        errors.append(f"{rel} ({label}): declares no test in code")
    if not names_path_literal(text, path.suffix, fixture_name):
        errors.append(
            f"{rel} ({label}): does not name the fixture ({fixture_name}) as a "
            "path literal in code"
        )
    problem = key_problem(text, path.suffix, keys, excepted)
    if problem:
        errors.append(f"{rel} ({label}): {problem}")
    return errors


def check_layers(root: Path, contract: dict) -> list[str]:
    runtimes, errors = read_registry(root)
    if errors:
        return errors
    fixture = contract.get("consumer_defaults", {}).get("fixture")
    if not isinstance(fixture, str):
        return [f"{CONTRACT}: [consumer_defaults].fixture is missing"]
    fixture_name = fixture.rsplit("/", 1)[-1]
    reference = contract.get("reference", {})
    generator = reference.get("generator")
    if not isinstance(generator, str) or not (root / generator).is_file():
        errors.append(f"{CONTRACT}: [reference].generator {generator!r} does not exist")
    for array in ARRAYS:
        errors += check_consumers(
            root, CONTRACT, contract, runtimes=runtimes, key=array
        )
        keys, problems = _required_keys(contract, array)
        errors += problems
        if not keys:
            continue
        what = contract["layers"][array].get("what", array)
        ref = reference.get(array)
        if isinstance(ref, str):
            errors += _check_test_keys(
                root, ref, f"Python reference, {what}", keys, fixture_name
            )
        else:
            errors.append(
                f"{CONTRACT}: [reference].{array} names no Python reference test"
            )
        exceptions, problems = _exceptions(contract, array)
        errors += problems
        for row in contract.get(array) or []:
            if not isinstance(row, dict) or row.get("status") == "n/a":
                continue
            labels = _as_list(row.get("runtime"))
            excepted = set().union(*(exceptions.get(x, set()) for x in labels))
            label = ", ".join(map(str, labels))
            for rel in _as_list(row.get("test")):
                # check_consumers reports a missing or misshapen test path.
                if isinstance(rel, str) and (root / rel).is_file():
                    errors += _check_test_keys(
                        root, rel, f"{label}, {what}", keys, fixture_name, excepted
                    )
    errors += check_known_differences(CONTRACT, contract)
    return errors


def check_doc(root: Path) -> list[str]:
    path = root / DOC
    if not path.exists():
        return [f"{DOC} is missing (the rule this contract's rows hold)"]
    if CONTRACT not in path.read_text(encoding="utf-8"):
        return [f"{DOC} does not point at {CONTRACT} (where the runtime rows live)"]
    return []


def check_fixture(root: Path, contract: dict) -> list[str]:
    spec = contract.get("fixture", {})
    rel = spec.get("path")
    expected_cases = spec.get("test_cases")
    if not isinstance(rel, str):
        return [f"{CONTRACT}: [fixture].path is missing"]
    if rel != contract.get("consumer_defaults", {}).get("fixture"):
        return [f"{CONTRACT}: [fixture].path and [consumer_defaults].fixture differ"]
    path = root / rel
    if not path.exists():
        return [
            f"layer 1 golden fixture missing: {rel} "
            "— regenerate via test/generate_speaker_encoder_golden.py"
        ]
    try:
        fixture = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"layer 1 fixture failed to parse: {exc}"]

    errors: list[str] = []
    mel_keys, _ = _required_keys(contract, "mel_consumers")
    for required in sorted({"hann_window", "mel_filterbank", *mel_keys}):
        if required not in fixture:
            errors.append(f"layer 1 fixture missing top-level key: {required!r}")

    test_cases = fixture.get("test_cases", [])
    if not isinstance(test_cases, list):
        errors.append(
            f"layer 1 fixture 'test_cases' must be a list of objects "
            f"(got {type(test_cases).__name__})"
        )
    elif not isinstance(expected_cases, int) or isinstance(expected_cases, bool):
        errors.append(f"{CONTRACT}: [fixture].test_cases must be an integer")
    elif len(test_cases) != expected_cases:
        errors.append(
            f"layer 1 fixture has {len(test_cases)} test case(s); "
            f"contract pins {expected_cases} canonical cases — "
            f"if intentional, change [fixture].test_cases in {CONTRACT} "
            f"and the cases listed in {DOC} together"
        )

    gate = fixture.get("e2e_cosine_gate")
    if gate is not None:
        expected_emb = gate.get("expected_embedding", {})
        dim = expected_emb.get("dim")
        values = expected_emb.get("values", [])
        if dim != 256:
            errors.append(
                f"e2e_cosine_gate.expected_embedding.dim must be 256 (got {dim})"
            )
        if not isinstance(values, list) or len(values) != 256:
            errors.append(
                f"e2e_cosine_gate.expected_embedding.values must be 256 floats "
                f"(got length {len(values) if isinstance(values, list) else 'non-list'})"
            )
        threshold = gate.get("cosine_threshold")
        try:
            t = float(threshold) if threshold is not None else None
        except (TypeError, ValueError):
            t = None
        if t is None or not (0.0 < t <= 1.0):
            errors.append(
                f"e2e_cosine_gate.cosine_threshold must be in (0, 1] (got {threshold!r})"
            )
    return errors


def check(root: Path) -> list[str]:
    """One message per violation; empty when the contract holds."""
    contract, errors = _load(root)
    if contract is None:
        return errors
    return (
        check_fixture(root, contract) + check_doc(root) + check_layers(root, contract)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    errors = check(args.root)
    contract, _ = _load(args.root)
    if errors:
        for msg in errors:
            print(f"FAIL: {msg}", file=sys.stderr)
        return 1

    rows = sum(len(contract.get(a) or []) for a in ARRAYS) if contract else 0
    print(
        f"OK: {CONTRACT} — {len(ARRAYS)} layers, {rows} consumer rows account "
        "for every runtime of scripts/runtime_registry.py"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
