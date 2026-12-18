#!/usr/bin/env python3
"""Compare two G2P golden JSON files for drift in `expected_phonemes`.

Used by the L4 golden job (``.github/workflows/g2p-golden.yml``): the
committed golden must match a fresh regeneration case for case. Every case
that cannot be compared is a failure (#1076):

* a case present on only one side. The job used to tolerate these with a
  warning, so when the English / Chinese dependencies were missing every
  en / zh case failed to regenerate, fell out of the comparison, and the
  job stayed green;
* a case the regeneration recorded in ``failed_cases``;
* drift in ``expected_phonemes``.

Cases are matched by ``(language, input)`` and, for an input the fixture
lists more than once, by occurrence, so each copy is compared.

Exit codes:
  0 -- every case on both sides agrees
  1 -- drift, a one-sided case, or a failed regeneration
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict


Key = tuple[str, str, int]


def _build_map(root: dict) -> dict[Key, str]:
    seen: defaultdict[tuple[str, str], int] = defaultdict(int)
    out: dict[Key, str] = {}
    for c in root.get("test_cases", []):
        lang_input = (c["language"], c["input"])
        out[(*lang_input, seen[lang_input])] = c["expected_phonemes"]
        seen[lang_input] += 1
    return out


def _label(key: Key) -> str:
    lang, text, occurrence = key
    suffix = f" (occurrence {occurrence + 1})" if occurrence else ""
    return f"[{lang}] {text!r}{suffix}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("committed", help="Committed golden JSON (in repo)")
    parser.add_argument("regenerated", help="Just-regenerated golden JSON")
    args = parser.parse_args()

    with open(args.committed, encoding="utf-8") as f:
        committed = json.load(f)
    with open(args.regenerated, encoding="utf-8") as f:
        regen = json.load(f)

    ma = _build_map(committed)
    mb = _build_map(regen)
    failures = 0

    failed_regen = regen.get("failed_cases", [])
    if failed_regen:
        failures += len(failed_regen)
        print(
            f"::error::Regeneration failed on {len(failed_regen)} cases "
            "(missing language dependencies?):",
            file=sys.stderr,
        )
        for c in failed_regen:
            print(
                f"  - [{c.get('language')}] {c.get('input')!r}: {c.get('error')}",
                file=sys.stderr,
            )

    overlap = sorted(set(ma) & set(mb))
    drift = [(k, ma[k], mb[k]) for k in overlap if ma[k] != mb[k]]
    if drift:
        failures += len(drift)
        print(
            f"::error::Committed golden disagrees with regen on {len(drift)} "
            f"of {len(overlap)} overlapping cases:",
            file=sys.stderr,
        )
        for key, a, b in drift:
            print(
                f"  {_label(key)}\n    committed: {a}\n    regen:     {b}",
                file=sys.stderr,
            )

    for missing, side in (
        (sorted(set(ma) - set(mb)), "the regen lacks (failed or dropped)"),
        (sorted(set(mb) - set(ma)), "the committed golden lacks"),
    ):
        if not missing:
            continue
        failures += len(missing)
        print(
            f"::error::{len(missing)} cases are only on one side; {side}:",
            file=sys.stderr,
        )
        for key in missing:
            print(f"  - {_label(key)}", file=sys.stderr)

    if failures:
        print(
            "Regenerate the golden with tools/generate_g2p_golden.py on Linux / "
            "Python 3.12 with the g2p lock (see the module docstring there).",
            file=sys.stderr,
        )
        return 1

    print(f"OK: {len(overlap)} cases agree byte-for-byte (drift=0).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
