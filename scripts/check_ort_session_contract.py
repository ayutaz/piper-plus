#!/usr/bin/env python3
"""Drift check between docs/spec/ort-session-contract.toml and Python canonical.

The contract toml lists canonical ORT session/warmup/cache/env_vars constants
that all 4 runtimes (Python / Rust / Go / C#) must agree on. This script
verifies the Python canonical implementation in
``src/python/piper_train/ort_utils.py`` matches the contract.

(Per-runtime drift detection for Rust/Go/C# happens in their own test suites
via the ``tests/fixtures/ort_session/contract.json`` fixture.)

Usage:
    python scripts/check_ort_session_contract.py            # CI mode
    python scripts/check_ort_session_contract.py --verbose  # show all values
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from gate_source import strip_comments_and_docstrings  # noqa: E402


CONTRACT_PATH = REPO_ROOT / "docs/spec/ort-session-contract.toml"
ORT_UTILS_PATH = REPO_ROOT / "src/python/piper_train/ort_utils.py"


def _code(path: Path) -> str:
    """ort_utils.py without comments and docstrings (Issue #1055).

    The gate used to match the raw file, so a docstring such as
    ``Set PIPER_PLUS_DISABLE_WARMUP=1 to skip`` kept it green after the
    variable stopped being read.
    """
    return strip_comments_and_docstrings(path.read_text(encoding="utf-8"), ".py")


def _read_constant(code: str, name: str) -> str | None:
    """Extract a top-level module constant by name via regex (no import).

    Importing ort_utils.py at check-time pulls onnxruntime + numpy, so we
    read the source directly. ``code`` must already be stripped of comments
    and docstrings, so a docstring line ``NAME = 4`` cannot stand in.
    """
    m = re.search(
        rf"^{re.escape(name)}\s*[:=][^=].*?=\s*([^\s#]+)",
        code,
        flags=re.MULTILINE,
    )
    if m is None:
        m = re.search(rf"^{re.escape(name)}\s*=\s*([^\s#]+)", code, flags=re.MULTILINE)
    return m.group(1).rstrip(",") if m else None


def reads_env_var(code: str, name: str) -> bool:
    """True when ``code`` reads env var ``name`` with a call, not in prose.

    Accepts ``environ.get("NAME"``, ``getenv("NAME"`` and ``environ["NAME"]``
    (``os.`` prefix optional, whitespace and newlines allowed inside the
    call). ``code`` is stripped of comments and docstrings first, and a log
    message that merely contains the name does not have the call shape.
    """
    stripped = strip_comments_and_docstrings(code, ".py")
    # No backreference: the pattern below has two alternatives.
    quoted = rf"""["']{re.escape(name)}["']"""
    pattern = rf"\b(?:environ\s*\.\s*get|getenv)\s*\(\s*{quoted}|\benviron\s*\[\s*{quoted}\s*\]"
    return re.search(pattern, stripped) is not None


def sets_session_config(code: str, key: str, value: str) -> bool:
    """True when ``code`` calls ``add_session_config_entry("key", "value")``."""
    pattern = (
        r"\.add_session_config_entry\s*\(\s*"
        rf"""(["']){re.escape(key)}\1\s*,\s*(["']){re.escape(value)}\2\s*,?\s*\)"""
    )
    return re.search(pattern, code) is not None


def _coerce(literal: str | None) -> int | float | str | None:
    if literal is None:
        return None
    if literal.startswith('"') and literal.endswith('"'):
        return literal[1:-1]
    try:
        return int(literal)
    except ValueError:
        try:
            return float(literal)
        except ValueError:
            return literal


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Print all checked values"
    )
    args = parser.parse_args()

    contract = tomllib.loads(CONTRACT_PATH.read_text(encoding="utf-8"))

    expectations: list[tuple[str, str, object]] = [
        # (label, ort_utils.py constant name, expected value)
        (
            "MAX_INTRA_THREADS",
            "MAX_INTRA_THREADS",
            contract["session"]["max_intra_threads"],
        ),
        (
            "WARMUP_PHONEME_LENGTH",
            "WARMUP_PHONEME_LENGTH",
            contract["warmup"]["phoneme_length"],
        ),
        (
            "DEFAULT_WARMUP_RUNS",
            "DEFAULT_WARMUP_RUNS",
            contract["warmup"]["default_runs"],
        ),
    ]

    code = _code(ORT_UTILS_PATH)
    errors: list[str] = []
    for label, name, expected in expectations:
        literal = _read_constant(code, name)
        actual = _coerce(literal)
        if actual is None:
            errors.append(
                f"  {label}: not found in {ORT_UTILS_PATH.relative_to(REPO_ROOT)}"
            )
        elif actual != expected:
            errors.append(
                f"  {label}: source={actual!r} (raw={literal!r}) != contract={expected!r}"
            )
        elif args.verbose:
            print(f"  OK {label} = {actual!r}")

    # Env vars are read inline, not as constants: require the read call
    # itself (``os.environ.get("NAME"`` etc.), not just the name somewhere.
    env_checks: list[tuple[str, str]] = [
        ("disable_warmup", contract["env_vars"]["disable_warmup"]),
        ("disable_cache", contract["env_vars"]["disable_cache"]),
        ("intra_threads", contract["env_vars"]["intra_threads"]),
    ]
    for key, name in env_checks:
        if not reads_env_var(code, name):
            errors.append(
                f"  env_vars.{key}: ort_utils.py does not read {name} "
                '(expected os.environ.get("NAME" / os.getenv("NAME" in code, '
                "not only in a comment, docstring or message)"
            )
        elif args.verbose:
            print(f"  OK env_vars.{key}: reads {name}")

    block_base = str(contract["session"]["dynamic_block_base"])
    if not sets_session_config(code, "session.dynamic_block_base", block_base):
        errors.append(
            "  session.dynamic_block_base: ort_utils.py does not call "
            f'add_session_config_entry("session.dynamic_block_base", "{block_base}")'
        )
    elif args.verbose:
        print(f"  OK session.dynamic_block_base = {block_base!r}")

    if errors:
        print("ERROR: ORT session contract drift detected:", file=sys.stderr)
        for err in errors:
            print(err, file=sys.stderr)
        print(
            f"Update {CONTRACT_PATH.relative_to(REPO_ROOT)} or "
            f"{ORT_UTILS_PATH.relative_to(REPO_ROOT)} so they agree.",
            file=sys.stderr,
        )
        return 1

    print(
        f"OK: ORT session contract ({CONTRACT_PATH.relative_to(REPO_ROOT)}) "
        "matches Python canonical (ort_utils.py)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
