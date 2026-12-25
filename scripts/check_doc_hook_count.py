#!/usr/bin/env python3
"""CLAUDE.md and .claude/README.md do not hard-code the pre-commit hook counts.

Both documents used to give the size of the pre-commit setup as a number, and
this gate required the numbers to match ``.pre-commit-config.yaml``. In 2026-11
they said 119 while the config had 120, so the gate was added; but then every
PR that added a hook had to edit the same line of two documents, and two such
PRs open at once always conflicted there when dev was merged in. The counts
are now printed on demand (``--print``) and the gate fails when a document
states one again, so the number cannot drift and cannot conflict.

Hooks are counted as ``- id:`` lines; contract gates as the ids that contain
``contract``.

Usage:
    uv run python scripts/check_doc_hook_count.py           # docs carry no count
    uv run python scripts/check_doc_hook_count.py --print   # show the counts
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG = ".pre-commit-config.yaml"
DOCS = ("CLAUDE.md", ".claude/README.md")
ID_LINE = re.compile(r"^\s*- id:\s*(\S+)", re.MULTILINE)

# Phrases that state a hook count: "(128 hook、", "hook 数は 128",
# "`contract` を含む gate 21", "128 hooks".
COUNT_PHRASES = (
    re.compile(r"\b\d+ ?hooks?\b"),
    re.compile(r"hook ?数は ?\d+"),
    re.compile(r"`contract` を含む gate ?\d+"),
)


def counts(root: Path) -> dict[str, int]:
    ids = ID_LINE.findall((root / CONFIG).read_text(encoding="utf-8"))
    return {"hooks": len(ids), "contract gates": sum("contract" in i for i in ids)}


def check(root: Path) -> list[str]:
    errors: list[str] = []
    for doc in DOCS:
        for no, line in enumerate((root / doc).read_text(encoding="utf-8").splitlines(), 1):
            for pattern in COUNT_PHRASES:
                found = pattern.search(line)
                if found:
                    errors.append(
                        f"{doc}:{no}: states a hook count ({found.group(0)!r}); "
                        "remove it and point to `python scripts/check_doc_hook_count.py "
                        "--print` (a count in the docs conflicts between PRs that add hooks)"
                    )
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    ap.add_argument("--print", action="store_true", dest="show", help="print the counts")
    args = ap.parse_args(argv)
    if args.show:
        c = counts(args.root)
        print(f"{c['hooks']} hooks, {c['contract gates']} with `contract` in the id ({CONFIG})")
        return 0
    errors = check(args.root)
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)
    if errors:
        return 1
    print("OK: CLAUDE.md and .claude/README.md do not hard-code hook counts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
