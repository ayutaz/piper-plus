#!/usr/bin/env python3
"""Keep Python OpenJTalk metadata, locks, and CI installs on one version."""

from __future__ import annotations

import re
import sys
from pathlib import Path

try:
    from .read_pyopenjtalk_locked_version import PACKAGE, read_locked_version
except ImportError:  # pragma: no cover - direct script execution
    from read_pyopenjtalk_locked_version import PACKAGE, read_locked_version


PACKAGE = "pyopenjtalk-plus"
WORKFLOWS = (".github/workflows/python-tests.yml", ".github/workflows/dev-build-all.yml")
METADATA = (
    "pyproject.toml",
    "src/python/pyproject.toml",
    "src/python/g2p/pyproject.toml",
    "src/python_run/requirements.txt",
    "huggingface-space/requirements.txt",
)
SPEC = "docs/spec/dictionary-versions.toml"
LOWER_BOUND_RE = re.compile(r"pyopenjtalk-plus(?:\[[^]]+\])?\s*>=\s*([0-9][^,;<\s\"']*)")
EXACT_VARIABLE_RE = re.compile(
    r"pyopenjtalk-plus\s*==\s*(?:\$\{OPENJTALK_VERSION\}|\$env:OPENJTALK_VERSION)"
)


def check(root: Path) -> list[str]:
    errors: list[str] = []
    try:
        locked_version = read_locked_version(root)
    except ValueError as exc:
        errors.append(str(exc))
        locked_version = ""

    for relative in WORKFLOWS:
        path = root / relative
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        if "scripts/read_pyopenjtalk_locked_version.py" not in text:
            errors.append(f"{relative}: lock-version helper is not invoked")
        if not EXACT_VARIABLE_RE.search(text):
            errors.append(f"{relative}: no install pin sourced from OPENJTALK_VERSION")

    for relative in METADATA:
        path = root / relative
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        bounds = LOWER_BOUND_RE.findall(text)
        if not bounds:
            errors.append(f"{relative}: no {PACKAGE} >= post9 lower bound")
        elif locked_version and any(version != locked_version for version in bounds):
            errors.append(f"{relative}: lower bounds are {bounds}, lock resolves {locked_version}")

    spec = root / SPEC
    spec_text = spec.read_text(encoding="utf-8") if spec.exists() else ""
    if locked_version and f'version = "{locked_version}"' not in spec_text:
        errors.append(f"{SPEC}: canonical version does not match {locked_version}")
    if locked_version and f"pyopenjtalk_plus-{locked_version}.tar.gz" not in spec_text:
        errors.append(f"{SPEC}: canonical sdist URL does not match {locked_version}")
    return errors


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    errors = check(root)
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    try:
        locked_version = read_locked_version(root)
    except ValueError:
        locked_version = "unknown"
    print(f"OK: {PACKAGE} metadata, three locks, and CI pins resolve to {locked_version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
