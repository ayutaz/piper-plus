#!/usr/bin/env python3
"""Gate for docs/spec/cjk-punctuation-contract.toml (Issue #823).

Fails when
  * tests/fixtures/g2p/cjk_punctuation_cases.json is not what
    scripts/build_cjk_punctuation_fixture.py builds from the contract, or
  * the contract's ``[[consumers]]`` rows do not account for every runtime of
    ``scripts/runtime_registry.py``, or a covered row's test is missing,
    declares no test, does not read the fixture or does not call the row's
    production entry points in code (``contract_consumers.check_consumers``),
    so a runtime could drift from the contract without a failing test.

"Reads" means the code names the fixture as a path string literal
(``"tests/fixtures/g2p/cjk_punctuation_cases.json"`` or just the file name):
a comment, a docstring or an error message that mentions the file does not
count (Issue #1055). "Calls" is judged on code the same way: a test that only
drives the detector or the Latin-segment helper, never the runtime's
phonemize entry, does not cover the runtime (#1399 was that hole for pt-PT).
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path


# Files this gate reads (Issue #1053): the contract, every tracked path it
# names (the consumer tests) and the runtime list.
INPUTS = (
    "toml:docs/spec/cjk-punctuation-contract.toml",
    "scripts/runtime_registry.py",
)
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_cjk_punctuation_fixture as fixture  # noqa: E402
from contract_consumers import (  # noqa: E402
    Runtime,
    check_consumers,
    check_known_differences,
    read_registry,
)


CONTRACT_REL = "docs/spec/cjk-punctuation-contract.toml"
FIXTURE_REL = "tests/fixtures/g2p/cjk_punctuation_cases.json"
FIXTURE_NAME = "cjk_punctuation_cases.json"


def consumer_problems(
    contract: dict,
    root: Path = REPO_ROOT,
    *,
    runtimes: list[Runtime] | None = None,
) -> list[str]:
    """Problems with the contract's ``[[consumers]]`` rows (default: registry runtimes)."""
    if runtimes is None:
        runtimes, errors = read_registry(root)
        if errors:
            return errors
    problems = check_consumers(root, CONTRACT_REL, contract, runtimes=runtimes)
    if isinstance(contract.get("consumers"), list):
        default = contract.get("consumer_defaults", {}).get("fixture")
        if default != FIXTURE_REL:
            problems.append(
                f"{CONTRACT_REL}: [consumer_defaults].fixture is {default!r}, expected {FIXTURE_REL!r}"
            )
    labels = {r.label for r in runtimes}
    problems += check_known_differences(CONTRACT_REL, contract, labels=labels)
    return problems


def main() -> int:
    problems: list[str] = []
    if fixture.main(["--check"]) != 0:
        problems.append(f"{FIXTURE_NAME} is out of date")
    contract = tomllib.loads(fixture.CONTRACT.read_text(encoding="utf-8"))
    problems += consumer_problems(contract)
    for p in problems:
        print(f"ERROR: {p}", file=sys.stderr)
    if problems:
        return 1
    print("OK: CJK punctuation contract, fixture and consumers agree")
    return 0


if __name__ == "__main__":
    sys.exit(main())
