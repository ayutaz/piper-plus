#!/usr/bin/env python3
# editorconfig-checker-disable-file (docstring uses 2/5-space indented bullet lists)
"""Phoneme timing contract gate.

The phoneme-timing formula `(hop_length / sample_rate) * 1000` is the
*only* knob that controls cross-runtime timing parity. A silent drift
(e.g. someone "optimises" the Rust path to compute frame_time in seconds
and then forgets the `* 1000`) is catastrophic: the JSON / TSV / SRT
outputs disagree across runtimes and break byte-for-byte parity tests
days or weeks later, when the change-set is no longer obvious.

This gate is intentionally lightweight (no full parser). It loads
`docs/spec/phoneme-timing-contract.toml`, extracts the canonical formula
and the per-runtime implementation paths, then for each implementation
asserts, on the code with comments, docstrings and string literals removed
(`gate_source.strip_comments_and_strings`) and with the Rust
`#[cfg(test)]` module cut off:

  1. The file exists.
  2. The code references `hop_length` and `sample_rate` (canonical
     parameter names — kebab/snake/camel variants all accepted).
  3. One statement multiplies by `1000` (`* 1000`, `* 1000.0`, `* 1000f`,
     `1000 *`) and either names both parameters itself or uses a variable
     that an earlier statement computes from both (Rust's two-step
     `frame_time_s = hop / sr; frame_time_ms = frame_time_s * 1000.0`).
     `% 1000` / `/ 1000` (the SRT formatter), a test constant, or the
     formula quoted in a comment do not count (Issue #1055).

The runtimes come from the contract and scripts/runtime_registry.py, not
from a list in this gate:

  4. [runtime_labels] maps each [implementations.<rt>] key to its registry
     runtimes, and [meta].applies_to names the same keys
     (contract_runtime_labels.py). A runtime whose [[consumers]] test is
     covered must be mapped, so dropping one from the contract also needs its
     consumer row changed to n/a with a reason.
  5. [[consumers]] (contract_consumers.check_consumers): every registry
     runtime has a row; a covered row's test reads
     tests/fixtures/phoneme_timing/golden_matrix.json and calls the
     runtime's public timing functions in code.
  6. The segmented runtimes (phoneme-silence synthesis runs several
     inferences and rejects timing) are the [implementations.<rt>] with
     phoneme_silence_timing = "reject"; each has
     [concatenation.segmented_runtime_evidence.<rt>] and an
     intentionally_timing_less entry, and evidence names no other runtime.
     The gate used to list them itself (REQUIRED_SEGMENTED_RUNTIMES).

Why not parse the formula fully? Each runtime spells it differently
(Python: `(hop_length / sample_rate) * 1000.0`, Rust: two-step, C++:
`(static_cast<double>(hopSize) / ...) *\n 1000.0`, …). The statement check
is a floor-level smoke test paired with the existing byte-for-byte golden
fixtures owned by each runtime's test suite — together they fail fast on
drift but don't try to re-derive correctness from source.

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

from contract_consumers import check_consumers, read_registry
from contract_runtime_labels import normalize_key, runtime_label_errors
from gate_source import strip_comments_and_strings
from platform_utils import force_utf8_output


force_utf8_output()

# Files this gate reads (Issue #1053). The trigger-coverage gate requires the
# hook's files: and the paths: of each workflow that runs this gate to match
# them, and the gate-inputs audit test runs this script and fails on a
# tracked file it opens that is not declared here.
INPUTS = (
    "docs/spec/phoneme-timing-contract.toml",
    "scripts/runtime_registry.py",
    # [[consumers]]: the tests the rows name (check_consumers reads them).
    "src/cpp/tests/test_phoneme_timing_parity.cpp",
    "src/python_run/tests/test_phoneme_timing_parity.py",
    "src/csharp/PiperPlus.Core.Tests/TimingWriterParityTests.cs",
    "src/rust/piper-core/tests/test_phoneme_timing_parity.rs",
    "src/go/piperplus/timing_parity_test.go",
    "src/wasm/openjtalk-web/test/js/test-phoneme-timing-parity.js",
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
CONTRACT_REL = "docs/spec/phoneme-timing-contract.toml"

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

# The seconds -> ms conversion: a multiplication by 1000 on either side, with
# an optional float / literal suffix (1000.0, 1000f, 1000.0f, 1000d). `% 1000`
# and `/ 1000` belong to the SRT formatter and do not count.
MS_MULTIPLIER_RE = re.compile(
    r"\*\s*1000(?:\.0*)?[fFdD]?(?![\w.])|(?<![\w.])1000(?:\.0*)?[fFdD]?\s*\*"
)
IDENT_RE = re.compile(r"[A-Za-z_]\w*")
# Rust keeps unit tests in the same file; they compute `* 1000.0` from
# constants and must not stand in for the implementation.
RUST_TEST_MODULE_RE = re.compile(r"#\[cfg\(test\)\]")
# Python and Go end a statement at a newline outside brackets; the C family,
# Rust, C# and JS at `;` (newlines inside a wrapped expression are not ends).
NEWLINE_ENDS_STATEMENT = {".py", ".go"}
SEGMENTED_FLAG = "phoneme_silence_timing"


def segmented_runtimes(contract: dict) -> list[str]:
    """[implementations.<rt>] whose phoneme-silence path rejects timing."""
    return sorted(
        runtime
        for runtime, table in contract.get("implementations", {}).items()
        if isinstance(table, dict) and table.get(SEGMENTED_FLAG) == "reject"
    )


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
    required = segmented_runtimes(contract)
    if not required:
        failures.append(
            f"  FAIL [implementations] no runtime has {SEGMENTED_FLAG} = 'reject' "
            "(0 segmented runtimes checks nothing)"
        )
    for runtime in sorted(set(evidence) - set(required)):
        failures.append(
            f"  FAIL [concatenation] {runtime} has segmented evidence but "
            f"[implementations.{runtime}] does not set {SEGMENTED_FLAG} = 'reject'"
        )
    for runtime in required:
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


def _code(file_path: Path) -> str:
    """Implementation code only: no comments, strings or Rust test module."""
    text = file_path.read_text(encoding="utf-8", errors="replace")
    code = strip_comments_and_strings(text, file_path.suffix)
    if file_path.suffix == ".rs":
        m = RUST_TEST_MODULE_RE.search(code)
        if m:
            code = code[: m.start()]
    return code


def _statements(code: str, suffix: str) -> list[str]:
    """Split code into statements, keeping bracketed continuations together."""
    newline_ends = suffix in NEWLINE_ENDS_STATEMENT
    statements: list[str] = []
    depth = 0
    current: list[str] = []
    for ch in code:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        if depth == 0 and (ch in ";{}" or (ch == "\n" and newline_ends)):
            statements.append("".join(current))
            current = []
            continue
        current.append(ch)
    statements.append("".join(current))
    return [st for st in statements if st.strip()]


def _names_hop_and_sr(statement: str) -> bool:
    return any(tok in statement for tok in HOP_TOKENS) and any(
        tok in statement for tok in SR_TOKENS
    )


def _has_ms_conversion(code: str, suffix: str) -> bool:
    """True when one statement multiplies a hop/sr quantity by 1000."""
    statements = _statements(code, suffix)
    # Variables assigned from an expression naming both hop and sr.
    derived: set[str] = set()
    for st in statements:
        if "=" in st and _names_hop_and_sr(st):
            lhs = re.split(r"(?<![=!<>:])(?::=|=)(?!=)", st, maxsplit=1)[0]
            names = IDENT_RE.findall(lhs)
            if names:
                derived.add(names[-1])
    for st in statements:
        if not MS_MULTIPLIER_RE.search(st):
            continue
        if _names_hop_and_sr(st):
            return True
        rhs = re.split(r"(?<![=!<>:])(?::=|=)(?!=)", st, maxsplit=1)[-1]
        if derived & set(IDENT_RE.findall(rhs)):
            return True
    return False


def _runtime_ok(runtime: str, file_path: Path) -> list[str]:
    """Return a list of failure messages for one runtime (empty = pass)."""
    failures: list[str] = []
    if not file_path.exists():
        return [f"  FAIL [{runtime}] file missing: {file_path}"]
    code = _code(file_path)
    where = f"  FAIL [{runtime}] {file_path.relative_to(REPO_ROOT)}:"

    if not any(tok in code for tok in HOP_TOKENS):
        failures.append(f"{where} no hop_length/hopSize spelling found in code")
    if not any(tok in code for tok in SR_TOKENS):
        failures.append(f"{where} no sample_rate/sampleRate spelling found in code")
    if not _has_ms_conversion(code, file_path.suffix):
        failures.append(
            f"{where} no statement multiplies hop/sample_rate by `1000` — "
            f"`(hop/sr) * 1000` formula likely broken"
        )
    return failures


def runtime_errors(root: Path, contract: dict, runtimes: list) -> list[str]:
    """[runtime_labels] and [[consumers]] against the registry runtimes."""
    implementations = contract.get("implementations", {})
    errors = runtime_label_errors(
        CONTRACT_REL,
        contract,
        [r.label for r in runtimes],
        keys=list(implementations),
        used_by="[implementations.*]",
    )
    applies_to = contract.get("meta", {}).get("applies_to", [])
    keys = {normalize_key(rt) for rt in applies_to}
    if keys != set(implementations):
        errors.append(
            f"{CONTRACT_REL}: [meta].applies_to {sorted(keys)} and "
            f"[implementations.*] {sorted(implementations)} name different runtimes"
        )
    errors += check_consumers(root, CONTRACT_REL, contract, runtimes=runtimes)
    return errors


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

    # Reported now, but the formula checks below still run: a missing issue
    # number on a consumer row must not hide a broken formula.
    runtimes, registry_errors = read_registry(REPO_ROOT)
    label_errors = [
        f"  FAIL {error}"
        for error in registry_errors or runtime_errors(REPO_ROOT, contract, runtimes)
    ]
    for error in label_errors:
        print(error, file=sys.stderr)

    segmentation_failures = _segmented_runtime_failures(contract)
    if segmentation_failures:
        for failure in segmentation_failures:
            print(failure, file=sys.stderr)
        return 1

    impls = contract.get("implementations", {})
    if not impls:
        print("::error::[implementations] table empty in contract", file=sys.stderr)
        return 1

    all_failures: list[str] = list(label_errors)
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
