#!/usr/bin/env python3
"""Validate the ``changelog.d/`` fragments and keep ``[Unreleased]`` frozen.

Every pull request used to append its bullet to the same ``## [Unreleased]``
section of ``CHANGELOG.md``. Two open pull requests therefore always touched
the same lines, and GitHub (which ignores ``merge=union``) reported a conflict
on each ``Merge origin/dev``: measured over three days, all 27 conflicting
merges of PR heads conflicted on ``CHANGELOG.md``. A pull request now adds one
new file under ``changelog.d/`` instead, and ``scripts/build_changelog.py``
folds the files into ``CHANGELOG.md`` at release time.

A fragment is ``changelog.d/<name>.<category>.md``:

* ``<name>``: the PR number or a short unique name (``[A-Za-z0-9_-]+``);
* ``<category>``: one of ``CATEGORIES`` below (``breaking``, ``added``,
  ``changed``, ``deprecated``, ``removed``, ``fixed``, ``security``);
* body: one or more top-level Markdown bullets (``- ...``) in the same form
  as a ``CHANGELOG.md`` entry; continuation lines are indented, and blank
  lines are allowed between bullets. Headings are not allowed: the category
  comes from the file name.

Checks:

1. every file in ``changelog.d/`` other than ``README.md`` / ``.gitkeep`` is a
   well-formed fragment (a misspelt category such as ``1435.fix.md`` fails
   instead of being dropped at release time);
2. with ``--base REF``, the number of top-level bullets in
   ``CHANGELOG.md`` ``[Unreleased]`` did not grow compared with ``REF``: a new
   entry belongs in a fragment. Editing or removing an existing bullet is
   fine. ``--base auto`` uses ``git merge-base HEAD origin/dev`` (during a
   merge, the merge-base of origin/dev and ``HEAD`` + ``MERGE_HEAD``, so the
   entries dev brings in are not counted) and skips this check when that
   cannot be resolved (shallow clone, no remote).

Usage:
    python scripts/check_changelog_fragments.py
    python scripts/check_changelog_fragments.py --base auto
    python scripts/check_changelog_fragments.py --base "$BASE_SHA"

Exit codes:
    0 -- fragments are well formed and [Unreleased] did not grow
    1 -- a malformed fragment, or [Unreleased] gained a bullet
    2 -- --base names a ref that cannot be read
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from platform_utils import force_utf8_output


force_utf8_output()

# Files this gate reads (Issue #1053): the trigger-coverage gate requires the
# hook's files: to match them.
INPUTS = ("CHANGELOG.md", "changelog.d/*.md")
REPO_ROOT = Path(__file__).resolve().parent.parent
CHANGELOG = REPO_ROOT / "CHANGELOG.md"
FRAGMENT_DIR = REPO_ROOT / "changelog.d"

# category (file-name suffix) -> CHANGELOG heading, in the order the headings
# are inserted into [Unreleased] (the order the existing sections already use).
CATEGORIES: dict[str, str] = {
    "breaking": "Breaking",
    "added": "Added",
    "changed": "Changed",
    "deprecated": "Deprecated",
    "removed": "Removed",
    "fixed": "Fixed",
    "security": "Security",
}
NON_FRAGMENT_FILES = frozenset({"README.md", ".gitkeep"})
FRAGMENT_NAME_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9_-]*)\.(?P<category>[a-z]+)\.md$"
)
UNRELEASED_RE = re.compile(r"^##\s+\[Unreleased\]\s*$", re.IGNORECASE)
H2_RE = re.compile(r"^##\s")
TOP_BULLET_RE = re.compile(r"^- \S")


@dataclass(frozen=True)
class Fragment:
    path: Path
    name: str
    category: str
    body: str  # stripped of leading / trailing blank lines, ends without "\n"

    @property
    def heading(self) -> str:
        return CATEGORIES[self.category]


def _sort_key(name: str) -> tuple[int, int, str]:
    """PR-number names first in numeric order, then the rest by name."""
    return (0, int(name), "") if name.isdigit() else (1, 0, name)


def validate_body(text: str) -> list[str]:
    """Problems with a fragment body (empty list when it is well formed)."""
    lines = text.strip("\n").splitlines()
    if not any(line.strip() for line in lines):
        return ["is empty; write at least one '- ' bullet"]
    errors: list[str] = []
    if not TOP_BULLET_RE.match(lines[0]):
        errors.append("must start with a top-level '- ' bullet")
    for no, line in enumerate(lines, start=1):
        if line.lstrip().startswith("#") and not line.startswith(" "):
            errors.append(
                f"line {no}: headings are not allowed; the category comes "
                "from the file name"
            )
        elif line and not (TOP_BULLET_RE.match(line) or line.startswith(" ")):
            errors.append(
                f"line {no}: expected a '- ' bullet, an indented continuation "
                "line or a blank line"
            )
    return errors


LINK_RE = re.compile(r"\]\(([^()\s]+)\)")
SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def validate_links(text: str, root: Path) -> list[str]:
    """Relative links that do not resolve from the repository root.

    A fragment is folded into the root ``CHANGELOG.md`` at release time, so its
    relative links are written from the root (``docs/...``), not from
    ``changelog.d/``. The link checker skips ``changelog.d/`` (it would resolve
    them from the wrong directory), so this gate checks them instead.
    """
    errors: list[str] = []
    for no, line in enumerate(text.splitlines(), start=1):
        for target in LINK_RE.findall(line):
            if SCHEME_RE.match(target) or target.startswith(("#", "/")):
                continue
            file_part = target.split("#", 1)[0]
            if file_part and not (root / file_part).exists():
                errors.append(
                    f"line {no}: link {target!r} does not exist from the "
                    "repository root (write links as seen from CHANGELOG.md)"
                )
    return errors


def load_fragments(fragment_dir: Path | None = None) -> tuple[list[Fragment], list[str]]:
    """Fragments in release order, and the problems found."""
    if fragment_dir is None:
        fragment_dir = FRAGMENT_DIR
    fragments: list[Fragment] = []
    errors: list[str] = []
    if not fragment_dir.is_dir():
        return fragments, errors
    for path in sorted(fragment_dir.iterdir()):
        rel = f"{fragment_dir.name}/{path.name}"
        if path.name in NON_FRAGMENT_FILES:
            continue
        if path.is_dir():
            errors.append(f"{rel}: subdirectories are not read; put the file directly in {fragment_dir.name}/")
            continue
        match = FRAGMENT_NAME_RE.match(path.name)
        if not match:
            errors.append(
                f"{rel}: name must be <name>.<category>.md with <name> in "
                "[A-Za-z0-9_-] (e.g. 1435.fixed.md)"
            )
            continue
        category = match.group("category")
        if category not in CATEGORIES:
            errors.append(
                f"{rel}: unknown category {category!r}; use one of "
                + ", ".join(CATEGORIES)
            )
            continue
        text = path.read_text(encoding="utf-8")
        body_errors = validate_body(text) + validate_links(text, fragment_dir.parent)
        errors.extend(f"{rel}: {e}" for e in body_errors)
        if not body_errors:
            fragments.append(
                Fragment(path, match.group("name"), category, text.strip("\n").rstrip())
            )
    order = list(CATEGORIES)
    fragments.sort(key=lambda f: (order.index(f.category), _sort_key(f.name)))
    return fragments, errors


def unreleased_bounds(lines: list[str]) -> tuple[int, int] | None:
    """``(heading index, end index)`` of ``## [Unreleased]`` (end exclusive)."""
    for i, line in enumerate(lines):
        if UNRELEASED_RE.match(line):
            for j in range(i + 1, len(lines)):
                if H2_RE.match(lines[j]):
                    return i, j
            return i, len(lines)
    return None


def unreleased_bullets(text: str) -> list[str]:
    """First line of every top-level bullet under ``## [Unreleased]``."""
    lines = text.splitlines()
    bounds = unreleased_bounds(lines)
    if bounds is None:
        return []
    start, end = bounds
    return [line for line in lines[start + 1 : end] if TOP_BULLET_RE.match(line)]


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def resolve_base(base: str) -> str | None:
    """The commit to compare against; ``None`` when ``auto`` cannot resolve."""
    if base != "auto":
        return base
    # While a merge is being committed (the pre-commit hook), HEAD is still the
    # branch tip, so its merge-base alone is the old branch point and every
    # bullet dev gained since then would count as this branch's growth. Three
    # arguments give the merge-base of origin/dev and the commit being made.
    merging = _git("rev-parse", "-q", "--verify", "MERGE_HEAD").returncode == 0
    heads = ["HEAD", "MERGE_HEAD"] if merging else ["HEAD"]
    proc = _git("merge-base", "origin/dev", *heads)
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    return proc.stdout.strip()


def unreleased_growth(base_text: str, current_text: str) -> list[str]:
    """Bullets that made ``[Unreleased]`` grow (empty when it did not grow)."""
    before = unreleased_bullets(base_text)
    after = unreleased_bullets(current_text)
    if len(after) <= len(before):
        return []
    known = set(before)
    return [line for line in after if line not in known] or after[len(before) :]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--base",
        help="git ref to compare CHANGELOG.md [Unreleased] against; 'auto' = "
        "merge-base with origin/dev (skipped when unavailable)",
    )
    args = parser.parse_args(argv)

    fragments, errors = load_fragments()
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)

    if args.base:
        base = resolve_base(args.base)
        if base is None:
            print("--base auto: origin/dev not available; [Unreleased] growth check skipped.")
        else:
            proc = _git("show", f"{base}:CHANGELOG.md")
            if proc.returncode != 0:
                print(
                    f"ERROR: cannot read CHANGELOG.md at {base}: {proc.stderr.strip()}",
                    file=sys.stderr,
                )
                return 2
            grown = unreleased_growth(proc.stdout, CHANGELOG.read_text(encoding="utf-8"))
            if grown:
                print(
                    "ERROR: CHANGELOG.md [Unreleased] gained "
                    f"{len(grown)} bullet(s). New entries go in changelog.d/ "
                    "(see changelog.d/README.md) so pull requests do not "
                    "conflict on CHANGELOG.md. Move these lines to a fragment:",
                    file=sys.stderr,
                )
                for line in grown:
                    print(f"  {line[:120]}", file=sys.stderr)
                errors.append("unreleased growth")

    if errors:
        return 1
    print(f"changelog.d: {len(fragments)} fragment(s) OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
