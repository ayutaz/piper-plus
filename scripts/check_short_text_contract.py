#!/usr/bin/env python3
"""Drift check between docs/spec/short-text-contract.toml and Python canonical.

The contract toml lists canonical constants (min_phoneme_ids,
min_body_for_strategy_a, short_text_chars, silence_pad_ms, threshold_rms,
noise_scale_min_ratio, noise_w_min_ratio) that all 7 runtimes must agree on.
This script verifies the Python canonical implementations match the contract.

Two source files are checked:
  - src/python_run/piper_plus/voice.py (runtime — Strategy A/B/C)
  - src/python/piper_train/infer_onnx.py (training — Strategy A/B)

The synthesis paths that must run the short-text steps are the contract's
[[strategy_callers]] rows (issue #1078, #694), each tied to a runtime of
scripts/runtime_registry.py. A row names a source file, the calls it must
make (found in code with comments, strings and the Rust test module removed;
a definition of the same name is not a call), the calls it must not make,
and references that are not calls (Wyoming hands self.tts.synthesize to an
executor). The gate used to keep these paths itself
(PYTHON_SHORT_TEXT_CALLERS) and checked no runtime outside them.

The runtimes come from the registry: every runtime has a [[consumers]] row
(contract_consumers.check_consumers), and a runtime whose row is a gap -- its
consumer test does not reach the synthesis entry point -- must have at least
one [[strategy_callers]] row, so the source still shows that its entry point
runs the steps. An n/a runtime has none.

Usage:
    python scripts/check_short_text_contract.py            # CI mode
    python scripts/check_short_text_contract.py --verbose  # show all values
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT_PATH = REPO_ROOT / "docs/spec/short-text-contract.toml"
VOICE_PATH = REPO_ROOT / "src/python_run/piper_plus/voice.py"
INFER_ONNX_PATH = REPO_ROOT / "src/python/piper_train/infer_onnx.py"
TIMING_PATH = REPO_ROOT / "src/python_run/piper_plus/timing.py"

CONTRACT_REL = "docs/spec/short-text-contract.toml"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from contract_consumers import Runtime, check_consumers, read_registry  # noqa: E402
from contract_runtime_labels import consumer_statuses  # noqa: E402
from gate_source import (  # noqa: E402
    strip_comments_and_docstrings,
    strip_comments_and_strings,
)


# A definition of the called name: ``def f(``, ``fn f(``, ``func f(``,
# ``func (r *T) f(``, ``function f(``.
_DEFINITION_BEFORE = re.compile(
    r"(?:\b(?:def|fn|function)|\bfunc(?:\s*\([^)]*\))?)\s+$"
)
_RUST_TEST_MODULE = re.compile(r"#\[cfg\(test\)\]")


def _code(path: Path) -> str:
    """Code of ``path``: no comments, strings or Rust test module."""
    code = strip_comments_and_strings(
        path.read_text(encoding="utf-8", errors="replace"), path.suffix
    )
    if path.suffix == ".rs":
        m = _RUST_TEST_MODULE.search(code)
        if m:
            code = code[: m.start()]
    return code


def calls(code: str, name: str) -> bool:
    """True when ``code`` calls ``name`` (``Owner.name`` allowed), not defines it."""
    pattern = re.compile(
        rf"(?<![\w$.]){re.escape(name)}\s*(?:!|::<[^()]*>|<[^()]*>)?\s*\("
    )
    for m in pattern.finditer(code):
        line_start = code.rfind("\n", 0, m.start()) + 1
        if not _DEFINITION_BEFORE.search(code[line_start : m.start()]):
            return True
    return False


def references(code: str, name: str) -> bool:
    return re.search(rf"(?<![\w$.]){re.escape(name)}\b", code) is not None


def caller_errors(
    root: Path, contract: dict, runtimes: list[Runtime], *, require_rows: bool = True
) -> list[str]:
    """[[strategy_callers]]: each row's source runs its steps; gap runtimes have rows."""
    rows = contract.get("strategy_callers")
    if not isinstance(rows, list) or not rows:
        return [
            f"{CONTRACT_REL}: no [[strategy_callers]] rows -- name the source of each "
            "synthesis path and the short-text steps it calls"
        ]
    known = {r.label for r in runtimes}
    errors: list[str] = []
    with_rows: set[str] = set()
    for i, row in enumerate(rows):
        label = row.get("runtime")
        source = str(row.get("source", "")).strip()
        where = f"{CONTRACT_REL}: [[strategy_callers]][{i}] ({label}, {source})"
        if label not in known:
            errors.append(
                f"{where}: {label!r} is not a runtime of scripts/runtime_registry.py"
            )
        else:
            with_rows.add(label)
        need = {**(row.get("calls") or {}), **(row.get("references") or {})}
        if not need:
            errors.append(f"{where}: names no calls")
        path = root / source
        if not source or not path.is_file():
            errors.append(f"{where}: source not found")
            continue
        code = _code(path)
        for name, step in (row.get("calls") or {}).items():
            if not calls(code, name):
                errors.append(
                    f"{where}: no call of {name}() in code ({step}); the short-text "
                    "steps are not applied on this path (issue #1078)"
                )
        for name, step in (row.get("references") or {}).items():
            if not references(code, name):
                errors.append(f"{where}: {name} is not used in code ({step})")
        for name, why in (row.get("forbidden_calls") or {}).items():
            if calls(code, name):
                errors.append(f"{where}: calls {name}(): {why}")
    if require_rows:
        statuses = consumer_statuses(contract)
        for runtime in runtimes:
            status = statuses.get(runtime.label)
            if status == "gap" and runtime.label not in with_rows:
                errors.append(
                    f"{CONTRACT_REL}: {runtime.label!r} is a gap in [[consumers]] (its "
                    "test does not reach the synthesis entry point) and has no "
                    "[[strategy_callers]] row showing that the entry point runs the steps"
                )
            elif status == "n/a" and runtime.label in with_rows:
                errors.append(
                    f"{CONTRACT_REL}: {runtime.label!r} is n/a in [[consumers]] but has "
                    "[[strategy_callers]] rows"
                )
    return errors


def consumer_errors(root: Path, contract: dict, runtimes: list[Runtime]) -> list[str]:
    return check_consumers(root, CONTRACT_REL, contract, runtimes=runtimes)


# The default hop of every runtime: (path, regex whose group 1 is the value).
# [trim] default_hop_size (#1084). Each runtime resolves audio.hop_size with
# these constants; a hop default written as a bare 256 elsewhere is caught by
# HOP_LITERAL_RE below.
DEFAULT_HOP_CONSTANTS: list[tuple[str, str]] = [
    (
        "src/python_run/piper_plus/timing.py",
        r"^DEFAULT_HOP_LENGTH\s*:\s*int\s*=\s*(\d+)",
    ),
    ("src/python/piper_train/infer_onnx.py", r"^DEFAULT_HOP_SIZE\s*=\s*(\d+)"),
    (
        "src/rust/piper-core/src/timing.rs",
        r"pub const DEFAULT_HOP_LENGTH: usize = (\d+);",
    ),
    ("src/rust/piper-core/src/engine.rs", r"pub const DEFAULT_HOP_SIZE: u32 = (\d+);"),
    ("src/go/piperplus/timing.go", r"^const DefaultHopLength = (\d+)"),
    (
        "src/csharp/PiperPlus.Core/Inference/ShortTextProcessor.cs",
        r"const int DefaultHopSize = (\d+);",
    ),
    (
        "src/wasm/openjtalk-web/src/short-text.js",
        r"export const DEFAULT_HOP_SIZE = (\d+);",
    ),
    (
        "src/wasm/openjtalk-web/src/timing.js",
        r"export const DEFAULT_HOP_LENGTH = (\d+);",
    ),
    ("src/cpp/hop_size.hpp", r"constexpr int kDefaultHopSize = (\d+);"),
]

# Runtime sources where a hop default must name the constant: an assignment
# or default argument of 256 to a hop-named variable outside the constant
# definitions above fails the gate.
HOP_LITERAL_SCAN: list[tuple[str, tuple[str, ...]]] = [
    ("src/python_run/piper_plus", (".py",)),
    ("docker/python-inference", (".py",)),
    ("docker/webui", (".py",)),
    ("src/rust/piper-core/src", (".rs",)),
    ("src/rust/piper-cli/src", (".rs",)),
    ("src/go/piperplus", (".go",)),
    ("src/go/cmd", (".go",)),
    ("src/csharp/PiperPlus.Core", (".cs",)),
    ("src/csharp/PiperPlus.Cli", (".cs",)),
    ("src/wasm/openjtalk-web/src", (".js",)),
    ("src/wasm/openjtalk-web/bin", (".js",)),
    ("src/cpp", (".cpp", ".hpp", ".h")),
]
HOP_LITERAL_RE = re.compile(
    r"\b(?:hop_?size|hop_?length)\b"
    r"(?:[^=\n;,(){}]*?(?<![=!<>])=(?!=)|\s*:)\s*256\b",
    re.IGNORECASE,
)


def _is_test_path(path: Path) -> bool:
    parts = set(path.parts)
    name = path.name
    return bool(
        parts
        & {"tests", "test", "Tests", "obj", "bin", "target", "node_modules"}
        - ({"bin"} if "openjtalk-web" in parts else set())
        or name.endswith(("_test.go", "Tests.cs"))
        or name.startswith("test_")
    )


def check_default_hop(expected: int) -> list[str]:
    """[trim] default_hop_size against every runtime's constant, and no bare
    256 hop default in the runtime sources (#1084)."""
    errors: list[str] = []
    definitions: set[tuple[str, int]] = set()
    for rel_path, pattern in DEFAULT_HOP_CONSTANTS:
        path = REPO_ROOT / rel_path
        if not path.is_file():
            errors.append(f"  {rel_path}: not found (default hop constant)")
            continue
        text = path.read_text(encoding="utf-8")
        m = re.search(pattern, text, flags=re.MULTILINE)
        if m is None:
            errors.append(
                f"  {rel_path}: no match for /{pattern}/ (default hop constant)"
            )
            continue
        if int(m.group(1)) != expected:
            errors.append(
                f"  {rel_path}: default hop {m.group(1)} != contract "
                f"[trim] default_hop_size {expected}"
            )
        definitions.add((rel_path, text.count("\n", 0, m.start()) + 1))

    for rel_dir, suffixes in HOP_LITERAL_SCAN:
        root = REPO_ROOT / rel_dir
        if not root.is_dir():
            errors.append(f"  {rel_dir}: not found (hop literal scan)")
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix not in suffixes:
                continue
            if _is_test_path(path.relative_to(REPO_ROOT)):
                continue
            rel = path.relative_to(REPO_ROOT).as_posix()
            code = strip_comments_and_docstrings(
                path.read_text(encoding="utf-8", errors="replace"), path.suffix
            )
            for lineno, line in enumerate(code.splitlines(), start=1):
                if HOP_LITERAL_RE.search(line) and (rel, lineno) not in definitions:
                    errors.append(
                        f"  {rel}:{lineno}: hop default written as 256; use the "
                        "runtime's default hop constant (DEFAULT_HOP_CONSTANTS)"
                    )
    return errors


def _read_constant(path: Path, name: str) -> str | None:
    """Extract a top-level module constant by name via regex (no import).

    Returns the literal as a string, or None if not found. Importing
    voice.py / infer_onnx.py at check-time pulls heavy dependencies
    (torch, onnxruntime), so we read the source directly.
    """
    text = path.read_text(encoding="utf-8")
    m = re.search(
        rf"^{re.escape(name)}\s*[:=][^=].*?=\s*([^\s#]+)",
        text,
        flags=re.MULTILINE,
    )
    if m is None:
        m = re.search(rf"^{re.escape(name)}\s*=\s*([^\s#]+)", text, flags=re.MULTILINE)
    return m.group(1).rstrip(",") if m else None


def _coerce(literal: str | None) -> int | float | None:
    if literal is None:
        return None
    try:
        return int(literal)
    except ValueError:
        try:
            return float(literal)
        except ValueError:
            return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Print all checked values"
    )
    args = parser.parse_args()

    contract = tomllib.loads(CONTRACT_PATH.read_text(encoding="utf-8"))

    expectations: list[tuple[str, str, str, object]] = [
        # (label, source path, constant name, expected value)
        (
            "voice.py MIN_PHONEME_IDS",
            VOICE_PATH,
            "MIN_PHONEME_IDS",
            contract["padding"]["min_phoneme_ids"],
        ),
        (
            "voice.py MIN_BODY_FOR_STRATEGY_A",
            VOICE_PATH,
            "MIN_BODY_FOR_STRATEGY_A",
            contract["padding"]["min_body_for_strategy_a"],
        ),
        (
            "voice.py SHORT_TEXT_CHARS",
            VOICE_PATH,
            "SHORT_TEXT_CHARS",
            contract["ssml_injection"]["short_text_chars"],
        ),
        (
            "voice.py SILENCE_PAD_MS",
            VOICE_PATH,
            "SILENCE_PAD_MS",
            contract["ssml_injection"]["silence_pad_ms"],
        ),
        (
            "voice.py TRIM_THRESHOLD_RMS",
            VOICE_PATH,
            "TRIM_THRESHOLD_RMS",
            contract["trim"]["threshold_rms"],
        ),
        (
            "voice.py NOISE_SCALE_MIN_RATIO",
            VOICE_PATH,
            "NOISE_SCALE_MIN_RATIO",
            contract["scales"]["noise_scale_min_ratio"],
        ),
        (
            "voice.py NOISE_W_MIN_RATIO",
            VOICE_PATH,
            "NOISE_W_MIN_RATIO",
            contract["scales"]["noise_w_min_ratio"],
        ),
        (
            "infer_onnx.py MIN_PHONEME_IDS",
            INFER_ONNX_PATH,
            "MIN_PHONEME_IDS",
            contract["padding"]["min_phoneme_ids"],
        ),
        (
            "infer_onnx.py MIN_BODY_FOR_STRATEGY_A",
            INFER_ONNX_PATH,
            "MIN_BODY_FOR_STRATEGY_A",
            contract["padding"]["min_body_for_strategy_a"],
        ),
        (
            "infer_onnx.py TRIM_THRESHOLD_RMS",
            INFER_ONNX_PATH,
            "TRIM_THRESHOLD_RMS",
            contract["trim"]["threshold_rms"],
        ),
        (
            "infer_onnx.py NOISE_SCALE_MIN_RATIO",
            INFER_ONNX_PATH,
            "NOISE_SCALE_MIN_RATIO",
            contract["scales"]["noise_scale_min_ratio"],
        ),
        (
            "infer_onnx.py NOISE_W_MIN_RATIO",
            INFER_ONNX_PATH,
            "NOISE_W_MIN_RATIO",
            contract["scales"]["noise_w_min_ratio"],
        ),
        # [trim] min_samples / eos_max_frames / default_hop_size (#1084).
        (
            "voice.py TRIM_MIN_SAMPLES",
            VOICE_PATH,
            "TRIM_MIN_SAMPLES",
            contract["trim"]["min_samples"],
        ),
        (
            "infer_onnx.py TRIM_MIN_SAMPLES",
            INFER_ONNX_PATH,
            "TRIM_MIN_SAMPLES",
            contract["trim"]["min_samples"],
        ),
        (
            "voice.py TRIM_EOS_MAX_FRAMES",
            VOICE_PATH,
            "TRIM_EOS_MAX_FRAMES",
            contract["trim"]["eos_max_frames"],
        ),
        (
            "infer_onnx.py TRIM_EOS_MAX_FRAMES",
            INFER_ONNX_PATH,
            "TRIM_EOS_MAX_FRAMES",
            contract["trim"]["eos_max_frames"],
        ),
        (
            "infer_onnx.py DEFAULT_HOP_SIZE",
            INFER_ONNX_PATH,
            "DEFAULT_HOP_SIZE",
            contract["trim"]["default_hop_size"],
        ),
        (
            "timing.py DEFAULT_HOP_LENGTH",
            TIMING_PATH,
            "DEFAULT_HOP_LENGTH",
            contract["trim"]["default_hop_size"],
        ),
    ]

    errors: list[str] = []

    # The synthesis paths of [[strategy_callers]] (issue #1078) -- including
    # the Rust voice.rs row whose forbidden call is the #694 regression
    # (wrap_short_text_ssml made the SSML markup audible) -- and the consumer
    # rows of every registry runtime.
    runtimes, registry_errors = read_registry(REPO_ROOT)
    if registry_errors:
        errors += [f"  {e}" for e in registry_errors]
    else:
        errors += [f"  {e}" for e in caller_errors(REPO_ROOT, contract, runtimes)]
        errors += [f"  {e}" for e in consumer_errors(REPO_ROOT, contract, runtimes)]
        if args.verbose and not errors:
            print(
                f"  OK {len(contract.get('strategy_callers', []))} [[strategy_callers]] rows"
            )

    errors.extend(check_default_hop(contract["trim"]["default_hop_size"]))

    for label, path, name, expected in expectations:
        literal = _read_constant(path, name)
        actual = _coerce(literal)
        if actual is None:
            errors.append(f"  {label}: not found in {path.relative_to(REPO_ROOT)}")
        elif actual != expected:
            errors.append(
                f"  {label}: source={actual!r} (raw={literal!r}) != contract={expected!r}"
            )
        elif args.verbose:
            print(f"  OK {label} = {actual!r}")

    if errors:
        print("ERROR: short-text contract drift detected:", file=sys.stderr)
        for err in errors:
            print(err, file=sys.stderr)
        print(
            f"Update {CONTRACT_PATH.relative_to(REPO_ROOT)} or the Python source so they agree.",
            file=sys.stderr,
        )
        return 1

    print(
        f"OK: short-text contract ({CONTRACT_PATH.relative_to(REPO_ROOT)}) matches "
        "Python canonical implementations (voice.py, infer_onnx.py)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
