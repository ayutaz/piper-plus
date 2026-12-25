#!/usr/bin/env python3
"""Compute the exact changed-Markdown input set for PR link checks.

The helper is deliberately read-only and fail-closed: missing git context is
an error, never a fallback to the repository-wide external scan.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path


FULL_SHA = re.compile(r"[0-9a-f]{40}\Z")


def _git_z(repo: Path, *args: str) -> list[str]:
    result = subprocess.run(["git", *args], cwd=repo, capture_output=True, check=False)
    if result.returncode:
        raise ValueError(result.stderr.decode("utf-8", errors="replace").strip())
    try:
        raw_paths = result.stdout.split(b"\0")
        paths = [raw.decode("utf-8") for raw in raw_paths if raw]
    except UnicodeDecodeError as exc:
        raise ValueError("git returned a non-UTF-8 path") from exc
    unsafe = [path for path in paths if any(char in path for char in "\r\n\t")]
    if unsafe:
        raise ValueError(
            "Markdown path cannot be represented by lychee's newline-delimited "
            f"--files-from input: {unsafe!r}"
        )
    return paths


def changed_markdown(repo: Path, base: str, head: str) -> list[str]:
    if not base or not head:
        raise ValueError("base and head revisions are required")
    for revision in (base, head):
        if not FULL_SHA.fullmatch(revision):
            raise ValueError(f"revision must be a full lowercase SHA-1: {revision}")
        probe = subprocess.run(
            [
                "git",
                "rev-parse",
                "--verify",
                "--end-of-options",
                f"{revision}^{{commit}}",
            ],
            cwd=repo,
            capture_output=True,
            check=False,
        )
        if probe.returncode:
            raise ValueError(f"git revision is unavailable: {revision}")
    paths = _git_z(
        repo,
        "diff",
        "--name-only",
        "-z",
        "--diff-filter=ACMRT",
        f"{base}...{head}",
        "--",
        "*.md",
        # changelog.d fragments link from the repository root (they are folded
        # into CHANGELOG.md); check_changelog_fragments.py checks those links.
        ":(exclude)changelog.d/*",
    )
    tracked = set(_git_z(repo, "ls-files", "-z", "--", "*.md"))
    unknown = sorted(set(paths) - tracked)
    if unknown:
        raise ValueError(f"diff returned untracked Markdown path(s): {unknown}")
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        paths = changed_markdown(args.repo.resolve(), args.base, args.head)
        args.output.write_text(
            "\n".join(paths) + ("\n" if paths else ""), encoding="utf-8"
        )
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"link-check scope error: {exc}", file=sys.stderr)
        return 2
    print(f"link-check changed Markdown inputs: {len(paths)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
