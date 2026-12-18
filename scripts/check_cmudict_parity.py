#!/usr/bin/env python3
"""The runtimes' CMU dictionary JSON must read every word as Python does.

Python's English G2P (the vendored g2p_en) looks a word up with
``nltk.corpus.cmudict.dict()[word][0]`` -- the first pronunciation NLTK lists.
Rust, npm, C#, C++ and Android read ``src/rust/piper-plus-g2p/data/
cmudict_data.json`` instead (its npm / test mirrors are kept byte-equal by the
``dictionary-consistency`` gate). Nothing tied that JSON to NLTK's data, so a
regenerated JSON, or a newer cmudict corpus, could change a word's reading in
one family of runtimes and not the other (Issue #1076).

How the JSON corresponds to NLTK's cmudict (measured on the current tree:
123,455 words in each, all equal):

* NLTK's corpus is ``corpora/cmudict/cmudict``, one line per pronunciation:
  ``WORD VARIANT PHONE PHONE ...`` (``A 1 AH0`` / ``A 2 EY1``). Its reader
  lowercases ``WORD``, drops ``VARIANT`` and appends the phones to the word's
  list in file order, so ``dict()[word][0]`` is the line that comes first.
* A JSON key is that lowercased word, verbatim: punctuation and digits are
  kept (``a.``, ``a.'s``, ``able-bodied``, ``air_force``, ``&ampersand``,
  ``a42128``) and no ``(1)`` variant suffix is added. No key is folded or
  stripped, so the gate does not fold case either.
* A JSON value is the first pronunciation's phones joined by one ASCII space,
  stress digits kept (``"T AH0 M EY1 T OW2"``). The comparison is exact: a
  runtime splits on a single space, so a doubled or trailing space is a
  different reading.
* Every word has one entry in each; a word on only one side fails.

The NLTK data is read from ``NLTK_DATA`` or nltk's default locations. This
gate never downloads it: fetch it first with
``python scripts/fetch_nltk_data.py --dest <dir>`` and point ``NLTK_DATA`` at
that directory.

Usage:
    python scripts/check_cmudict_parity.py
    python scripts/check_cmudict_parity.py --canonical <json> --max-examples 20

Exit codes:
    0 -- every word has the same first pronunciation on both sides
    1 -- a word differs or is missing, the NLTK data is absent, or the JSON
         is malformed
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
CANONICAL_JSON = REPO_ROOT / "src/rust/piper-plus-g2p/data/cmudict_data.json"

DEFAULT_MAX_EXAMPLES = 10


@dataclass
class ParityReport:
    """Differences between the canonical JSON and NLTK's first pronunciations."""

    words: int = 0
    only_canonical: list[str] = field(default_factory=list)
    only_reference: list[str] = field(default_factory=list)
    # (word, canonical pronunciation, NLTK first pronunciation)
    mismatched: list[tuple[str, str, str]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        # An empty comparison is not a pass: it means a side lost its data.
        return (
            self.words > 0
            and not self.only_canonical
            and not self.only_reference
            and not self.mismatched
        )


def first_pronunciations(
    nltk_dict: Mapping[str, Sequence[Sequence[str]]],
) -> dict[str, str]:
    """``word -> first pronunciation`` in the JSON's format (phones joined by
    one space). ``nltk_dict`` is ``cmudict.dict()``: word -> list of phone
    lists, in the corpus's order."""
    result: dict[str, str] = {}
    for word, prons in nltk_dict.items():
        if not prons:
            raise ValueError(
                f"NLTK cmudict entry {word!r} has an empty pronunciation list"
            )
        result[word] = " ".join(prons[0])
    return result


def compare(canonical: Mapping[str, str], reference: Mapping[str, str]) -> ParityReport:
    """Compare two ``word -> pronunciation`` maps exactly (no case folding,
    no whitespace normalisation). Lists are sorted for stable output."""
    report = ParityReport()
    report.only_canonical = sorted(set(canonical) - set(reference))
    report.only_reference = sorted(set(reference) - set(canonical))
    shared = sorted(set(canonical) & set(reference))
    report.words = len(shared)
    report.mismatched = [
        (word, canonical[word], reference[word])
        for word in shared
        if canonical[word] != reference[word]
    ]
    return report


def load_canonical(path: Path) -> dict[str, str]:
    """Read the runtimes' JSON: an object of word -> pronunciation string."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object, got {type(data).__name__}")
    for word, pron in data.items():
        if not isinstance(pron, str):
            raise ValueError(
                f"{path}: value for {word!r} must be a string, got {type(pron).__name__}"
            )
    return data


def load_nltk_cmudict() -> dict[str, list[list[str]]]:
    """``nltk.corpus.cmudict.dict()``. Raises LookupError when the corpus is
    not under ``NLTK_DATA`` or nltk's default paths; never downloads."""
    from nltk.corpus import cmudict

    return cmudict.dict()


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--canonical",
        type=Path,
        default=CANONICAL_JSON,
        help="runtime CMU dictionary JSON (default: the Rust canonical)",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=DEFAULT_MAX_EXAMPLES,
        help=f"words to list per kind of difference (default {DEFAULT_MAX_EXAMPLES})",
    )
    args = parser.parse_args(argv)
    label = _rel(args.canonical)

    try:
        canonical = load_canonical(args.canonical)
    except (OSError, ValueError) as exc:
        print(f"::error::cmudict parity: cannot read {label}: {exc}")
        return 1

    try:
        nltk_dict = load_nltk_cmudict()
    except ImportError as exc:
        print(f"::error::cmudict parity: nltk is not installed ({exc})")
        return 1
    except LookupError:
        print(
            "::error::cmudict parity: NLTK cmudict data not found. Fetch it with "
            "`python scripts/fetch_nltk_data.py --dest <dir>` and set NLTK_DATA=<dir> "
            "(this gate does not download)."
        )
        return 1

    try:
        reference = first_pronunciations(nltk_dict)
    except ValueError as exc:
        print(f"::error::cmudict parity: {exc}")
        return 1

    report = compare(canonical, reference)
    if report.ok:
        print(
            f"[OK] cmudict parity: {report.words} words in {label} match "
            "NLTK cmudict's first pronunciation"
        )
        return 0

    n = max(args.max_examples, 0)
    if report.words == 0 and not report.only_canonical and not report.only_reference:
        print(
            f"::error::cmudict parity: no words to compare ({label} and NLTK are both empty)"
        )
    if report.only_canonical:
        print(
            f"::error::cmudict parity: {len(report.only_canonical)} words are in {label} "
            f"but not in NLTK cmudict: {report.only_canonical[:n]}"
        )
    if report.only_reference:
        print(
            f"::error::cmudict parity: {len(report.only_reference)} words are in NLTK "
            f"cmudict but not in {label}: {report.only_reference[:n]}"
        )
    if report.mismatched:
        print(
            f"::error::cmudict parity: {len(report.mismatched)} words read differently "
            f"({label} vs NLTK first pronunciation)"
        )
        for word, ours, theirs in report.mismatched[:n]:
            print(f"::error::  {word!r}: {label} {ours!r} != NLTK {theirs!r}")
    print(
        f"[FAIL] compared {report.words} shared words; regenerate {label} from the "
        "NLTK cmudict Python uses, or find which side changed"
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
