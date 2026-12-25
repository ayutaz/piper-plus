#!/usr/bin/env python3
"""Fold the ``changelog.d/`` fragments into ``CHANGELOG.md`` ``[Unreleased]``.

Pull requests add ``changelog.d/<name>.<category>.md`` instead of editing
``CHANGELOG.md`` (see ``changelog.d/README.md`` and
``scripts/check_changelog_fragments.py``). At release time this script
appends every fragment's bullets to the matching ``### <Category>`` section of
``## [Unreleased]`` (creating the section in the order Breaking, Added,
Changed, Deprecated, Removed, Fixed, Security when it is missing) and deletes
the fragments. ``scripts/promote_changelog.py`` then renames ``[Unreleased]``
to the release heading; it refuses to run while fragments are left.

Within a section, fragments named by PR number come first in numeric order,
then the others by name. stdlib only (no towncrier: the release is a single
text merge, and the repository avoids new tool dependencies for scripts).

Usage:
    python scripts/build_changelog.py preview   # print [Unreleased] as it would be
    python scripts/build_changelog.py collect --dry-run
    python scripts/build_changelog.py collect   # write CHANGELOG.md, delete fragments

Exit codes:
    0 -- done (or nothing to collect)
    1 -- a malformed fragment, or CHANGELOG.md has no [Unreleased]
"""

from __future__ import annotations

import argparse
import sys

from check_changelog_fragments import (
    CATEGORIES,
    CHANGELOG,
    FRAGMENT_DIR,
    Fragment,
    load_fragments,
    unreleased_bounds,
)
from platform_utils import force_utf8_output


force_utf8_output()


def _section_end(lines: list[str], start: int, end: int) -> int:
    """Index of the next ``###`` / ``##`` heading after ``start`` (or ``end``)."""
    for i in range(start + 1, end):
        if lines[i].startswith("### ") or lines[i].startswith("## "):
            return i
    return end


def merge(text: str, fragments: list[Fragment]) -> str:
    """``text`` with each fragment appended to its ``[Unreleased]`` section."""
    lines = text.splitlines()
    order = list(CATEGORIES.values())
    for heading in order:
        bodies = [f.body for f in fragments if f.heading == heading]
        if not bodies:
            continue
        block = "\n".join(bodies).splitlines()
        bounds = unreleased_bounds(lines)
        if bounds is None:
            raise ValueError("CHANGELOG.md has no '## [Unreleased]' section")
        start, end = bounds
        existing = {
            lines[i][4:].strip(): i
            for i in range(start + 1, end)
            if lines[i].startswith("### ")
        }
        if heading in existing:
            sec_end = _section_end(lines, existing[heading], end)
            insert_at = sec_end
            while (
                insert_at - 1 > existing[heading] and not lines[insert_at - 1].strip()
            ):
                insert_at -= 1
            # The blank lines between the last bullet and the next heading are
            # replaced by the block and one blank line.
            lines[insert_at:sec_end] = block + ([""] if sec_end < len(lines) else [])
            continue
        # A missing section goes before the first later-ordered section.
        later = [
            idx
            for name, idx in existing.items()
            if name in order and order.index(name) > order.index(heading)
        ]
        insert_at = min(later) if later else end
        while insert_at - 1 > start and not lines[insert_at - 1].strip():
            insert_at -= 1
        new = ["", f"### {heading}", "", *block, ""]
        tail = lines[insert_at:]
        while tail and not tail[0].strip():
            tail.pop(0)
        lines = lines[:insert_at] + new + tail
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("preview", help="print [Unreleased] with the fragments folded in")
    collect = sub.add_parser("collect", help="write CHANGELOG.md and delete fragments")
    collect.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    fragments, errors = load_fragments(FRAGMENT_DIR)
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1

    text = CHANGELOG.read_text(encoding="utf-8")
    try:
        merged = merge(text, fragments)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.mode == "preview" or args.dry_run:
        lines = merged.splitlines()
        bounds = unreleased_bounds(lines)
        assert bounds is not None
        print("\n".join(lines[bounds[0] : bounds[1]]))
        print(
            f"\n({len(fragments)} fragment(s) from {FRAGMENT_DIR.name}/)",
            file=sys.stderr,
        )
        return 0

    if not fragments:
        print(f"{FRAGMENT_DIR.name}/ has no fragments; CHANGELOG.md unchanged.")
        return 0
    CHANGELOG.write_text(merged, encoding="utf-8")
    for fragment in fragments:
        fragment.path.unlink()
    print(
        f"Folded {len(fragments)} fragment(s) into CHANGELOG.md [Unreleased] "
        f"and deleted them from {FRAGMENT_DIR.name}/."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
