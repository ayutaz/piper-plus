#!/usr/bin/env python3
"""Shared ``uses:`` discovery for the GitHub Actions gates.

``check_action_pins.py`` (pin shape, one ref per action) and
``check_action_sha_drift.py`` (SHA pins still exist upstream) must look at the
same files and read a ``uses:`` line the same way. They used to carry their
own copies: the drift gate scanned ``*.yml`` only, missed composite actions
and kept the quotes of ``uses: 'foo/bar@<sha>'``, so a pin there was never
checked (#1057). Both now import from here.

Scanned files (relative to the repo root):
  - ``.github/workflows/*.yml`` and ``*.yaml``
  - ``.github/actions/**/action.yml`` and ``action.yaml`` (composite actions)

Not scanned: YAML examples in ``docs/**/*.md``. They are illustrative, nothing
runs them, and Dependabot never bumps them, so every action bump would leave
them behind and fail a version-consistency check for no runtime effect.
"""

from __future__ import annotations

import re
from pathlib import Path


TARGET_GLOBS = (
    ".github/workflows/*.yml",
    ".github/workflows/*.yaml",
    ".github/actions/**/action.yml",
    ".github/actions/**/action.yaml",
)

# Matches both `uses: foo/bar@v1` and the far more common list form
# `- uses: foo/bar@v1`. `\s*` cannot consume a leading letter, so `reuses:`
# and comment lines (`# uses: ...`) do not match. YAML allows the value to be
# quoted; the quotes must be stripped before classification, otherwise the
# version reads as `v6'` and a sliding major tag silently degrades to an
# unknown form.
USES_RE = re.compile(r"""^\s*(?:-\s*)?uses:\s*['"]?([^\s#'"]+)""")
# `run: |`, `- run: >-`, `script: |2` … everything indented deeper than the
# key is literal text, not YAML structure.
BLOCK_SCALAR_RE = re.compile(r"^(\s*)(?:-\s*)?[\w.\-]+:\s*[|>][-+]?\d*\s*(?:#.*)?$")


def iter_target_files(repo_root: Path) -> list[Path]:
    """Return every workflow / composite-action YAML file, de-duplicated."""
    seen: dict[Path, None] = {}
    for pattern in TARGET_GLOBS:
        for path in repo_root.glob(pattern):
            if path.is_file():
                seen[path] = None
    return sorted(seen)


def iter_uses_refs(text: str) -> list[tuple[int, str]]:
    """Return (line-number, uses-ref) for every step reference in `text`.

    Block-scalar bodies (`run: |`) are skipped: a `uses:` line inside a shell
    heredoc is documentation, not a step reference.
    """
    out: list[tuple[int, str]] = []
    block_indent: int | None = None
    for lineno, line in enumerate(text.splitlines(), 1):
        if block_indent is not None:
            if not line.strip():
                continue
            if len(line) - len(line.lstrip()) > block_indent:
                continue
            block_indent = None
        block = BLOCK_SCALAR_RE.match(line)
        if block:
            block_indent = len(block.group(1))
            continue
        m = USES_RE.match(line)
        if m:
            out.append((lineno, m.group(1)))
    return out


def collect_uses(repo_root: Path) -> list[tuple[Path, int, str]]:
    """Return (path, line-number, uses-ref) for every uses: line."""
    out: list[tuple[Path, int, str]] = []
    for path in iter_target_files(repo_root):
        text = path.read_text(encoding="utf-8")
        for lineno, ref in iter_uses_refs(text):
            out.append((path, lineno, ref))
    return out


def action_key(ref: str) -> str | None:
    """Return the ``owner/repo`` a remote ref belongs to, lower-cased.

    Sub-path actions (``actions/cache/restore``, ``github/codeql-action/init``)
    ship from the same repository and tag as their parent, so they share a
    key. GitHub owner and repository names are case-insensitive. Local refs
    (``./...``) and Docker refs have no version to compare and return None.
    """
    if ref.startswith(("./", "docker://")):
        return None
    name = ref.partition("@")[0]
    parts = name.split("/")
    if len(parts) < 2:
        return None
    return "/".join(parts[:2]).lower()
