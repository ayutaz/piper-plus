#!/usr/bin/env python3
"""Drift check for docs/reference/speaker-encoder-contract.md.

The contract is markdown (not TOML). The gate reads its two runtime tables
("Layer 1 — runtime status" and "Layer 2 — runtime status") and checks every
test they list. Layer 2 tests are intentionally opt-in (skip when the fixture
lacks the `e2e_cosine_gate` block or the env var is unset), so the gate
checks that each runtime still HAS a test that reads the fixture -- not that
it passes.

A silent rename, deletion or gutting of a per-runtime test would cause the
contract to claim parity coverage that no longer exists. Issue #1060: the gate
used to check only that each file existed, so emptying the Rust golden test
and the Go test kept it green.

Checks:

1. The canonical layer-1 fixture exists and contains a top-level
    `hann_window`, `mel_filterbank`, and the pinned number of test cases.
2. Each runtime table lists all six runtimes (Python, Rust, Go, C#, WASM/JS,
    C/C++), and every path it names exists.
3. For each row, at least one listed file is a consumer: in code -- not in a
    comment, a docstring or a message -- it declares a test
    (`gate_source.count_test_functions`), names the fixture path as a string
    literal (`gate_source.names_path_literal`), and reads a fixture key
    (layer 1: `mel_filterbank` or `hann_window`; layer 2:
    `e2e_cosine_gate`). A listed file that declares tests must do all three;
    a file with no test (the Python generator, the reference implementation)
    does not count as the row's consumer.
4. If the fixture has an `e2e_cosine_gate` block, it declares a
    non-empty 256-dim expected embedding and a finite cosine_threshold
    in (0, 1].
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from gate_source import (
    count_test_functions,
    names_path_literal,
    strip_comments_and_docstrings,
)
from platform_utils import force_utf8_output


force_utf8_output()

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT = "docs/reference/speaker-encoder-contract.md"
LAYER1_FIXTURE = "test/fixtures/speaker_encoder_golden.json"
FIXTURE_FILE = "speaker_encoder_golden.json"

# Heading of each runtime table in the contract, and the fixture keys a
# consumer of that layer reads (any one of them, as a key in code).
LAYERS: dict[str, dict[str, object]] = {
    "layer 1": {
        "heading": "### Layer 1 — runtime status",
        "keys": ("mel_filterbank", "hann_window"),
        "what": "mel parity",
    },
    "layer 2": {
        "heading": "### Layer 2 — runtime status",
        "keys": ("e2e_cosine_gate",),
        "what": "E2E gate scaffold",
    },
}

# Each table must have one row per runtime; a row's first cell starts with
# the runtime's label ("Python (canonical)").
RUNTIMES = ("Python", "Rust", "Go", "C#", "WASM/JS", "C/C++")

# The contract's prose lists four deterministic test cases (sine 440Hz,
# sine 1000Hz, multitone, resample 48k→16k); the fixture stores them as
# a list of objects without enforcing canonical IDs. We only require the
# count here so a silent drop of one case (regression) is caught.
EXPECTED_CASES_COUNT = 4

_BACKTICK_PATH = re.compile(r"`([^`\s]+/[^`\s]+\.[A-Za-z]+)`")


def read_table(md: str, heading: str) -> list[tuple[str, list[str]]] | None:
    """Rows of the table under ``heading``: (runtime cell, paths in the last
    cell). None when the heading is missing."""
    lines = md.split("\n")
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == heading)
    except StopIteration:
        return None
    rows: list[tuple[str, list[str]]] = []
    in_table = False
    for line in lines[start + 1 :]:
        stripped = line.strip()
        if not stripped.startswith("|"):
            if in_table:
                break
            if stripped.startswith("#"):
                break
            continue
        in_table = True
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if not cells or set(cells[0]) <= set("-: ") or cells[0] == "Runtime":
            continue
        rows.append((cells[0], _BACKTICK_PATH.findall(cells[-1])))
    return rows


def _runtime_of(cell: str) -> str | None:
    for runtime in RUNTIMES:
        if cell == runtime or cell.startswith(runtime + " "):
            return runtime
    return None


def consumer_problem(text: str, suffix: str, keys: tuple[str, ...]) -> str | None:
    """Why a file that declares tests does not consume the fixture, or None.

    Raises ValueError for a suffix with no test-declaration pattern.
    """
    missing = []
    if not names_path_literal(text, suffix, FIXTURE_FILE):
        missing.append(f"the fixture path ({FIXTURE_FILE}) as a string literal")
    code = strip_comments_and_docstrings(text, suffix)
    if not any(re.search(rf"\b{re.escape(k)}\b", code) for k in keys):
        missing.append(f"a fixture key ({' / '.join(keys)})")
    if missing:
        return "does not read the fixture in code (missing " + ", ".join(missing) + ")"
    return None


def check_tables(root: Path) -> list[str]:
    path = root / CONTRACT
    if not path.exists():
        return [f"contract missing: {CONTRACT}"]
    md = path.read_text(encoding="utf-8")
    errors: list[str] = []
    for layer, spec in LAYERS.items():
        heading = str(spec["heading"])
        keys = tuple(spec["keys"])  # type: ignore[arg-type]
        rows = read_table(md, heading)
        if rows is None:
            errors.append(f"{CONTRACT}: no '{heading}' table")
            continue
        if not rows:
            errors.append(f"{CONTRACT}: the '{heading}' table has no rows")
            continue
        seen: set[str] = set()
        for cell, paths in rows:
            runtime = _runtime_of(cell)
            if runtime is None:
                errors.append(
                    f"{CONTRACT}: {layer} row {cell!r} is not one of {list(RUNTIMES)}"
                )
                continue
            if runtime in seen:
                errors.append(f"{CONTRACT}: {layer} lists {runtime} twice")
            seen.add(runtime)
            if not paths:
                errors.append(f"{CONTRACT}: {layer} row {runtime} names no test path")
                continue
            consumers = 0
            for rel in paths:
                file = root / rel
                if not file.is_file():
                    errors.append(
                        f"{layer} test file missing (deletion = silent removal of "
                        f"{spec['what']}): {rel} ({runtime})"
                    )
                    continue
                text = file.read_text(encoding="utf-8", errors="replace")
                try:
                    declared = count_test_functions(text, file.suffix)
                except ValueError as exc:
                    errors.append(f"{rel}: {exc}")
                    continue
                if declared == 0:
                    continue
                problem = consumer_problem(text, file.suffix, keys)
                if problem:
                    errors.append(f"{rel} ({runtime} {layer}): {problem}")
                else:
                    consumers += 1
            if consumers == 0 and all((root / rel).is_file() for rel in paths):
                errors.append(
                    f"{layer} {runtime}: no listed file declares a test that reads "
                    f"the fixture ({', '.join(paths)}) -- a comment or an empty "
                    "file does not count"
                )
        for runtime in RUNTIMES:
            if runtime not in seen:
                errors.append(
                    f"{CONTRACT}: {layer} table has no row for {runtime} "
                    f"(every runtime ships {spec['what']})"
                )
    return errors


def check_fixture(root: Path) -> list[str]:
    errors: list[str] = []
    path = root / LAYER1_FIXTURE
    if not path.exists():
        return [
            f"layer 1 golden fixture missing: {LAYER1_FIXTURE} "
            "— regenerate via test/generate_speaker_encoder_golden.py"
        ]
    try:
        fixture = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"layer 1 fixture failed to parse: {exc}"]

    for required in ("hann_window", "mel_filterbank"):
        if required not in fixture:
            errors.append(f"layer 1 fixture missing top-level key: {required!r}")

    test_cases = fixture.get("test_cases", [])
    if not isinstance(test_cases, list):
        errors.append(
            f"layer 1 fixture 'test_cases' must be a list of objects "
            f"(got {type(test_cases).__name__})"
        )
    elif len(test_cases) != EXPECTED_CASES_COUNT:
        errors.append(
            f"layer 1 fixture has {len(test_cases)} test case(s); "
            f"contract pins {EXPECTED_CASES_COUNT} canonical cases — "
            "if intentional, bump EXPECTED_CASES_COUNT and the "
            "speaker-encoder-contract.md table together"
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
    return check_fixture(root) + check_tables(root)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    errors = check(args.root)
    if errors:
        for msg in errors:
            print(f"FAIL: {msg}", file=sys.stderr)
        return 1

    print(
        f"OK: speaker-encoder-contract.md — {len(LAYERS)} runtime tables, "
        f"{len(RUNTIMES)} runtimes each read the fixture in a test"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
