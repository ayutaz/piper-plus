#!/usr/bin/env python3
"""English / Chinese / Korean G2P packages must be locked alike in both locks.

Two uv environments run the same G2P code:

* the root ``uv.lock`` -- piper-train and the piper-plus runtime, where the
  G2P output that ships is produced;
* ``src/python/g2p/uv.lock`` -- piper-plus-g2p on its own, where the golden
  fixtures for English and Chinese are regenerated (Issue #1076).

If one lock moves a package that decides G2P output and the other does not,
the goldens are regenerated against one reading and the runtime produces
another. This gate requires the packages below to resolve to the same
``(version, source)`` set in both locks.

Tracked, and why (the dependency edges are from the locks themselves):

* ``pypinyin`` -- Chinese: hanzi -> pinyin, including its phrase dictionary.
* ``nltk`` -- English: g2p_en's tokenizer and POS tagger (homograph choice),
  and the cmudict reader; also imported by g2pk2 for English words in Korean.
* ``inflect`` -- English: number / ordinal spelling in g2p_en's normaliser.
* ``g2pk2`` -- Korean: the pronunciation rules.
* ``jamo`` -- Korean: g2pk2 decomposes and recomposes Hangul with
  ``jamo.h2j`` / ``j2h``, so its tables are part of the output.
* ``python-mecab-ko`` -- Korean: the morphological analyser g2pk2 calls.
* ``python-mecab-ko-dic`` -- Korean: the dictionary python-mecab-ko analyses
  with; a new dictionary splits words differently.

Not tracked:

* ``pyopenjtalk-plus`` (Japanese) -- its version is moved by Issue #1021 on its
  own schedule and has its own sync gates.
* ``numpy`` -- g2p_en's GRU guesser for out-of-vocabulary words runs on it, but
  the locks already pin different numpy versions per Python version
  (``src/python/g2p/uv.lock`` holds 2.4.6 and 2.5.5), and numpy is a numeric
  runtime, not G2P data. Tracking it would fail on the current tree for a
  reason unrelated to G2P tables.
* nltk's own dependencies (``regex``, ``click``, ``joblib``, ``tqdm``) and
  inflect's (``more-itertools``, ``typeguard``, ``jaraco-functools``) -- they
  do not hold G2P data; the locks already differ on several of them.
* NLTK *data* (cmudict, the POS tagger model) is not a PyPI package; the
  cmudict side is ``check_cmudict_parity.py``.

A tracked package that is in one lock but not the other fails. One that is in
neither also fails: the list is then stale (a rename such as g2pk2 -> g2pk3
would otherwise leave the gate comparing nothing). A package locked at several
versions (per-Python markers) compares as the set of versions.

Usage:
    python scripts/check_g2p_lock_sync.py
    python scripts/check_g2p_lock_sync.py --root-lock <path> --g2p-lock <path>

Exit codes:
    0 -- every tracked package has the same versions and sources in both locks
    1 -- a version or source differs, a package is missing, or a lock is
         unreadable
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from collections.abc import Iterable, Mapping
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
ROOT_LOCK = REPO_ROOT / "uv.lock"
G2P_LOCK = REPO_ROOT / "src/python/g2p/uv.lock"

TRACKED_PACKAGES: tuple[str, ...] = (
    "pypinyin",
    "nltk",
    "inflect",
    "g2pk2",
    "jamo",
    "python-mecab-ko",
    "python-mecab-ko-dic",
)

# (version, "kind:location") pairs, e.g. ("3.10.4", "registry:https://pypi.org/simple")
Locked = Mapping[str, set[tuple[str, str]]]


def normalize_name(name: str) -> str:
    """PEP 503 normalisation, which uv.lock already applies to names."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _source_label(source: object) -> str:
    if not isinstance(source, dict) or not source:
        return "unknown"
    kind = sorted(source)[0]
    return f"{kind}:{source[kind]}"


def locked_versions(path: Path) -> dict[str, set[tuple[str, str]]]:
    """``name -> {(version, source)}`` for every ``[[package]]`` in a uv.lock."""
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    packages = data.get("package")
    if not isinstance(packages, list):
        raise ValueError(f"{path}: no [[package]] entries")
    result: dict[str, set[tuple[str, str]]] = {}
    for entry in packages:
        name = entry.get("name")
        if not isinstance(name, str):
            continue
        version = str(entry.get("version", "<no version>"))
        result.setdefault(normalize_name(name), set()).add(
            (version, _source_label(entry.get("source")))
        )
    return result


def _fmt(pins: set[tuple[str, str]]) -> str:
    return ", ".join(f"{version} ({source})" for version, source in sorted(pins))


def compare(
    root: Locked,
    g2p: Locked,
    tracked: Iterable[str],
    root_label: str = "uv.lock",
    g2p_label: str = "src/python/g2p/uv.lock",
) -> list[str]:
    """One message per tracked package that is not locked alike."""
    problems: list[str] = []
    for raw in tracked:
        name = normalize_name(raw)
        in_root, in_g2p = root.get(name), g2p.get(name)
        if in_root is None and in_g2p is None:
            problems.append(
                f"{name}: in neither {root_label} nor {g2p_label}; the tracked "
                "list is stale (renamed or dropped package?)"
            )
        elif in_root is None:
            problems.append(
                f"{name}: missing from {root_label} ({g2p_label} has {_fmt(in_g2p)})"
            )
        elif in_g2p is None:
            problems.append(
                f"{name}: missing from {g2p_label} ({root_label} has {_fmt(in_root)})"
            )
        elif in_root != in_g2p:
            problems.append(
                f"{name}: {root_label} has {_fmt(in_root)} but {g2p_label} has {_fmt(in_g2p)}"
            )
    return problems


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root-lock", type=Path, default=ROOT_LOCK)
    parser.add_argument("--g2p-lock", type=Path, default=G2P_LOCK)
    args = parser.parse_args(argv)
    root_label, g2p_label = _rel(args.root_lock), _rel(args.g2p_lock)

    try:
        root = locked_versions(args.root_lock)
        g2p = locked_versions(args.g2p_lock)
    except (OSError, ValueError, tomllib.TOMLDecodeError) as exc:
        print(f"::error::g2p lock sync: cannot read lock file: {exc}")
        return 1

    problems = compare(root, g2p, TRACKED_PACKAGES, root_label, g2p_label)
    if problems:
        for problem in problems:
            print(f"::error::g2p lock sync: {problem}")
        print(
            "[FAIL] Lock both environments to the same version (uv lock "
            "--upgrade-package <name> in the repo root and in src/python/g2p), "
            "then regenerate the G2P goldens."
        )
        return 1

    print(
        f"[OK] g2p lock sync: {len(TRACKED_PACKAGES)} G2P packages locked alike in "
        f"{root_label} and {g2p_label}"
    )
    for name in TRACKED_PACKAGES:
        print(f"  {name}: {_fmt(root[normalize_name(name)])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
