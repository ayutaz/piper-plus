#!/usr/bin/env python3
"""Keep Python OpenJTalk metadata, locks, and CI installs on one version.

Every requirement in ``METADATA`` pins pyopenjtalk-plus exactly to the version
the three uv locks resolve (``==<lock>``, #1021): a new release can change the
Japanese phonemes, so a range would let a PyPI install read text differently
from the model's training data. The Japanese G2P golden
(``tests/fixtures/g2p/ja_golden.json``) and the ``pypi_constraint`` of
``docs/spec/dictionary-versions.toml`` must name the same version.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

try:
    from .read_pyopenjtalk_locked_version import PACKAGE, read_locked_version
except ImportError:  # pragma: no cover - direct script execution
    from read_pyopenjtalk_locked_version import PACKAGE, read_locked_version


WORKFLOWS = (".github/workflows/python-tests.yml", ".github/workflows/dev-build-all.yml")
METADATA = (
    "pyproject.toml",
    "src/python/pyproject.toml",
    "src/python/g2p/pyproject.toml",
    "src/python_run/requirements.txt",
    "huggingface-space/requirements.txt",
)
SPEC = "docs/spec/dictionary-versions.toml"
JA_GOLDEN = "tests/fixtures/g2p/ja_golden.json"
# A quoted requirement in a TOML array or a requirements line; a comment that
# only mentions the package name is neither.
REQUIREMENT_RE = re.compile(
    r"(?:^|[\"'])pyopenjtalk-plus(?:\[[^]]+\])?\s*([^\"';#\n]*)", re.MULTILINE
)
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
        specs = [re.sub(r"\s+", "", spec) for spec in REQUIREMENT_RE.findall(text)]
        if not specs:
            errors.append(f"{relative}: no {PACKAGE} requirement")
        elif locked_version and any(spec != f"=={locked_version}" for spec in specs):
            errors.append(
                f"{relative}: {PACKAGE} requirements are {specs}, "
                f"pin them to =={locked_version} (the version the locks resolve)"
            )

    golden = root / JA_GOLDEN
    try:
        golden_version = json.loads(golden.read_text(encoding="utf-8"))["metadata"][
            "pyopenjtalk_plus"
        ]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"{JA_GOLDEN}: cannot read metadata.pyopenjtalk_plus: {exc}")
    else:
        if locked_version and golden_version != locked_version:
            errors.append(
                f"{JA_GOLDEN}: generated with {golden_version}, lock resolves "
                f"{locked_version}; regenerate with scripts/regenerate_ja_g2p_golden.py"
            )

    spec = root / SPEC
    spec_text = spec.read_text(encoding="utf-8") if spec.exists() else ""
    if locked_version and f'pypi_constraint = "=={locked_version}"' not in spec_text:
        errors.append(f"{SPEC}: pypi_constraint is not =={locked_version}")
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
    print(
        f"OK: {PACKAGE} metadata, three locks, CI pins, and the Japanese golden "
        f"are on {locked_version}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
