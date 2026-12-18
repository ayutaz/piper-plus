#!/usr/bin/env python3
# editorconfig-checker-disable-file (docstring uses 2/5-space indented bullet lists)
"""Phoneme timing contract gate.

The phoneme-timing formula `(hop_length / sample_rate) * 1000` is the
*only* knob that controls cross-runtime timing parity. A silent drift
(e.g. someone "optimises" the Rust path to compute frame_time in seconds
and then forgets the `* 1000`) is catastrophic: the JSON / TSV / SRT
outputs disagree across runtimes and break byte-for-byte parity tests
days or weeks later, when the change-set is no longer obvious.

This gate is intentionally lightweight (no AST / no parser). It loads
`docs/spec/phoneme-timing-contract.toml`, extracts the canonical formula
and the per-runtime implementation paths, then for each implementation
asserts:

  1. The file exists.
  2. The file references `hop_length` and `sample_rate` (canonical
     parameter names — kebab/snake/camel variants all accepted).
  3. A multiplier of `1000` appears in the file (the ms conversion).
  4. The runtime mentions either `(hop` or `frame_time` / `frameTime`
     to anchor on the formula site rather than incidental docstrings.

Why not parse the formula? Each runtime spells it differently
(Python: `(hop_length / sample_rate) * 1000.0`, Rust: two-step
`frame_time_s = hop_length as f64 / sample_rate as f64; frame_time_ms
= frame_time_s * 1000.0`, C++: `float frameLength = hopSize /
sampleRate` then `* 1000` elsewhere, …). The textual check is a
floor-level smoke test paired with the existing byte-for-byte golden
fixtures owned by each runtime's test suite — together they fail
fast on drift but don't try to re-derive correctness from source.

Exit codes:
    0 -- every runtime implementation contains the canonical anchors
    1 -- contract toml missing, or at least one runtime impl missing
         the expected formula anchors
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


try:
    import tomllib  # Python 3.11+
except ImportError:
    import tomli as tomllib  # type: ignore[no-redef]

from platform_utils import force_utf8_output


force_utf8_output()

# Files this gate reads (Issue #1053). The trigger-coverage gate requires the
# hook's files: and the paths: of each workflow that runs this gate to match
# them, and the gate-inputs audit test runs this script and fails on a
# tracked file it opens that is not declared here.
INPUTS = (
    "docs/spec/phoneme-timing-contract.toml",
    # [runtimes.*].file: the formula site of each runtime.
    "src/python_run/piper_plus/timing.py",
    "src/rust/piper-core/src/timing.rs",
    "src/go/piperplus/timing.go",
    "src/cpp/piper.cpp",
    "src/csharp/PiperPlus.Core/Inference/TimingWriter.cs",
    "src/wasm/openjtalk-web/src/timing.js",
    # The segmented-runtime section: the CLI and options of Rust and Go.
    "src/rust/piper-cli/src/main.rs",
    "src/rust/piper-core/src/segments.rs",
    "src/go/cmd/piper-plus/main.go",
    "src/go/piperplus/options.go",
)
REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT = REPO_ROOT / "docs" / "spec" / "phoneme-timing-contract.toml"

# Per-runtime file extraction: the contract's `[implementations.<runtime>]`
# table carries a `file = "..."` field. Some runtimes (cpp) declare a file
# *plus* a parenthetical function name — strip that.
FILE_PAREN_RE = re.compile(r"\s*\([^)]*\)\s*$")

# Acceptable spellings of the canonical parameter names. Each runtime uses
# either snake_case (Python/Rust/Go/C++ comments) or camelCase (JS/C#/C++
# C++ vars), and some C++ sites use UpperCamelCase (e.g. `HopSize`,
# `SampleRate`) when surfacing the parameter as a public field/getter.
# The substring check is generous on purpose — we only want to fail when
# *neither* spelling appears.
HOP_TOKENS = (
    "hop_length",
    "hopLength",
    "HopLength",
    "hop_size",
    "hopSize",
    "HopSize",
)
SR_TOKENS = ("sample_rate", "sampleRate", "SampleRate")

# Two separate AND-gated checks:
#   (a) MS_MULTIPLIER_TOKEN — the literal `1000` (the seconds→ms conversion).
#       This catches the "forgot the * 1000" drift that the contract is
#       primarily designed to prevent.
#   (b) FORMULA_SITE_TOKENS — anchor on the actual formula call-site so the
#       `1000` match isn't satisfied by an unrelated constant elsewhere
#       (e.g. an LRU cache size).
MS_MULTIPLIER_TOKEN = "1000"
FORMULA_SITE_TOKENS = (
    "frame_time",
    "frameTime",
    "frameLength",
    "(hop",  # `(hop_length / sample_rate)` parens form
)
REQUIRED_SEGMENTED_RUNTIMES = ("rust", "go")


def _segmented_runtime_failures(contract: dict) -> list[str]:
    """Keep segmented runtimes out of the single-inference exemption."""
    concatenation = contract.get("concatenation", {})
    exemptions = concatenation.get("exemptions", {})
    single = set(exemptions.get("single_inference", []))
    intentionally_timing_less = exemptions.get("intentionally_timing_less", [])
    evidence = concatenation.get("segmented_runtime_evidence")
    failures: list[str] = []
    if not isinstance(evidence, dict):
        return ["  FAIL [concatenation] segmented runtime evidence is missing"]
    for runtime in REQUIRED_SEGMENTED_RUNTIMES:
        if runtime not in evidence:
            failures.append(
                f"  FAIL [concatenation] {runtime} segmented evidence is missing"
            )
        if not any(
            isinstance(item, str) and item.startswith(f"{runtime} ")
            for item in intentionally_timing_less
        ):
            failures.append(
                f"  FAIL [concatenation] {runtime} timing-less policy entry is missing"
            )
    for runtime in sorted(single & set(evidence)):
        failures.append(
            f"  FAIL [concatenation] {runtime} is both segmented and single_inference"
        )
    for runtime, policy in evidence.items():
        if not isinstance(policy, dict):
            failures.append(
                f"  FAIL [concatenation] {runtime} evidence must be a table"
            )
            continue
        if policy.get("timing_policy") != "reject":
            failures.append(
                f"  FAIL [concatenation] {runtime} timing_policy must be 'reject'"
            )
        source_files = policy.get("source_files")
        markers = policy.get("markers")
        if not isinstance(source_files, list) or not source_files:
            failures.append(
                f"  FAIL [concatenation] {runtime} source_files is empty"
            )
            continue
        if not isinstance(markers, list) or not markers:
            failures.append(f"  FAIL [concatenation] {runtime} markers is empty")
            continue
        source_text = "\n".join(
            (REPO_ROOT / path).read_text(encoding="utf-8", errors="replace")
            if (REPO_ROOT / path).exists()
            else ""
            for path in source_files
        )
        for path in source_files:
            if not (REPO_ROOT / path).exists():
                failures.append(
                    f"  FAIL [concatenation] {runtime} source missing: {path}"
                )
        for marker in markers:
            if marker not in source_text:
                failures.append(
                    f"  FAIL [concatenation] {runtime} marker missing: {marker}"
                )
    return failures


def _resolve_file(rel: str) -> Path:
    """Strip the trailing ``(function)`` suffix some entries carry."""
    stripped = FILE_PAREN_RE.sub("", rel).strip()
    return REPO_ROOT / stripped


def _runtime_ok(runtime: str, file_path: Path) -> list[str]:
    """Return a list of failure messages for one runtime (empty = pass)."""
    failures: list[str] = []
    if not file_path.exists():
        return [f"  FAIL [{runtime}] file missing: {file_path}"]
    text = file_path.read_text(encoding="utf-8", errors="replace")

    if not any(tok in text for tok in HOP_TOKENS):
        failures.append(
            f"  FAIL [{runtime}] {file_path.relative_to(REPO_ROOT)}: "
            f"no hop_length/hopSize spelling found"
        )
    if not any(tok in text for tok in SR_TOKENS):
        failures.append(
            f"  FAIL [{runtime}] {file_path.relative_to(REPO_ROOT)}: "
            f"no sample_rate/sampleRate spelling found"
        )
    if MS_MULTIPLIER_TOKEN not in text:
        failures.append(
            f"  FAIL [{runtime}] {file_path.relative_to(REPO_ROOT)}: "
            f"no `1000` ms multiplier — `(hop/sr) * 1000` formula likely broken"
        )
    if not any(tok in text for tok in FORMULA_SITE_TOKENS):
        failures.append(
            f"  FAIL [{runtime}] {file_path.relative_to(REPO_ROOT)}: "
            f"no frame_time/(hop formula-site anchor — drift suspected"
        )
    return failures


def main() -> int:
    if not CONTRACT.exists():
        print(f"::error::contract missing: {CONTRACT}", file=sys.stderr)
        return 1
    with CONTRACT.open("rb") as f:
        contract = tomllib.load(f)

    calc = contract.get("calculation", {})
    formula_raw = calc.get("formula")
    # Normalise: strip surrounding whitespace so a trailing newline / stray
    # indent in the TOML doesn't produce a spurious drift failure. The
    # canonical comparison is on the meaningful payload, not the verbatim
    # bytes.
    formula = formula_raw.strip() if isinstance(formula_raw, str) else formula_raw
    print(f"Canonical formula: {formula}")
    expected = "frame_time_ms = (hop_length / sample_rate) * 1000"
    if formula != expected:
        print(
            f"::error::canonical formula drift: {formula!r} (expected {expected!r})",
            file=sys.stderr,
        )
        return 1

    segmentation_failures = _segmented_runtime_failures(contract)
    if segmentation_failures:
        for failure in segmentation_failures:
            print(failure, file=sys.stderr)
        return 1

    impls = contract.get("implementations", {})
    if not impls:
        print("::error::[implementations] table empty in contract", file=sys.stderr)
        return 1

    all_failures: list[str] = []
    for runtime, table in impls.items():
        rel = table.get("file")
        if not rel:
            print(f"  SKIP [{runtime}] no 'file' key")
            continue
        file_path = _resolve_file(rel)
        fails = _runtime_ok(runtime, file_path)
        if fails:
            all_failures.extend(fails)
            for f in fails:
                print(f, file=sys.stderr)
        else:
            print(f"  OK   [{runtime}] {file_path.relative_to(REPO_ROOT)}")

    if all_failures:
        print(
            f"\n{len(all_failures)} phoneme-timing contract drift(s)",
            file=sys.stderr,
        )
        return 1

    print("\n[OK] phoneme-timing formula anchors present in every runtime impl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
