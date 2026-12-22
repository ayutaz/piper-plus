#!/usr/bin/env python3
"""Every contract accounts for every runtime, and every known difference has a reason.

Runs the shared checks of ``scripts/contract_consumers.py`` over each
``docs/spec/*.toml``:

* a contract with ``[[consumers]]`` (or a ``[consumers]`` table, which must
  be rewritten as rows) has one row per runtime of
  ``scripts/runtime_registry.py``; a ``covered`` row's tests read the fixture
  and call the production entry points in code (#1399: pt-PT passed every
  gate while five runtimes' entry points never reached the EU phonemizer);
* every ``[[known_differences]]`` row and every entry under a key of
  ``KNOWN_DIFFERENCE_KEYS`` (skips / exceptions / exemptions / limitations /
  deferred / drift / known_divergences / divergent_cases /
  divergence_justification, at any depth, also inside array rows) has a
  reason; an ``issue`` or ``until`` is optional and checked when written
  (#1093).

Template for a new contract: ``docs/spec/_template-contract.toml`` (its
``[[consumers]]`` rows hold placeholder paths, so only their shape is
checked here, by ``tests/scripts/test_contract_consumers.py``).

Exit codes: 0 = no violations, 1 = at least one violation.
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path


# Files this gate reads (Issue #1053): every contract, the registry, and the
# consumer tests the contracts name. A [[consumers]] row may name a test
# anywhere in the tree, so the tests are declared by the directories that
# hold them. The hook runs on every commit (always_run) and lint-gates.yml on
# every pull request with no paths: filter, so no trigger can miss them.
INPUTS = (
    "docs/spec/*.toml",
    "scripts/runtime_registry.py",
    "src/**",
    "tests/**",
    "android/**",
    "docker/**",
    "test/**",
)
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from contract_consumers import (  # noqa: E402  (intentional sys.path)
    TEMPLATE,
    check_consumers,
    check_known_differences,
    read_registry,
)


SPEC_DIR = "docs/spec"
# Generated, not written by hand.
GENERATED = ("_implementation-map.auto.toml",)


def contract_paths(root: Path) -> list[Path]:
    return sorted(
        p for p in (root / SPEC_DIR).glob("*.toml") if p.name not in GENERATED
    )


def check(root: Path) -> list[str]:
    runtimes, errors = read_registry(root)
    if errors:
        return errors
    labels = {r.label for r in runtimes}
    for path in contract_paths(root):
        rel = path.relative_to(root).as_posix()
        try:
            contract = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            errors.append(f"{rel}: {exc}")
            continue
        errors += check_known_differences(rel, contract, labels=labels)
        if "consumers" in contract and rel != TEMPLATE:
            errors += check_consumers(root, rel, contract, runtimes=runtimes)
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)
    errors = check(args.root)
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)
    if errors:
        return 1
    print("contract consumers / known differences: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
