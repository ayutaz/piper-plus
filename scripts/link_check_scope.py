#!/usr/bin/env python3
"""Compute the exact changed-Markdown input set for PR link checks.

The helper is deliberately read-only and fail-closed: missing git context is
an error, never a fallback to the repository-wide external scan.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def changed_markdown(repo: Path, base: str, head: str) -> list[str]:
    if not base or not head:
        raise ValueError("base and head revisions are required")
    for revision in (base, head):
        probe = subprocess.run(
            ["git", "rev-parse", "--verify", f"{revision}^{{commit}}"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode:
            raise ValueError(f"git revision is unavailable: {revision}")
    result = subprocess.run(
        [
            "git",
            "diff",
            "--name-only",
            "--diff-filter=ACMRT",
            f"{base}...{head}",
            "--",
            "*.md",
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or "git diff failed")
    paths = [line for line in result.stdout.splitlines() if line]
    tracked = set(
        subprocess.check_output(
            ["git", "ls-files", "--", "*.md"], cwd=repo, text=True
        ).splitlines()
    )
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
