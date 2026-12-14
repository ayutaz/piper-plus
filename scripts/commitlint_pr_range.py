#!/usr/bin/env python3
"""Lint the commit messages that a pull request adds, and only those.

The ``commitlint`` step of ``.github/workflows/pr-metadata.yml`` used
``wagoid/commitlint-github-action``, which lints the commits that the GitHub
API lists for the pull request (``pulls/N/commits``). GitHub computes that
list from the ``base.sha`` it stored when the pull request was opened, and it
does not move that SHA when the branch later merges a newer ``dev``. The
commits of ``dev`` that the merge brought in were then linted as if the pull
request had added them, and ``dev`` deliberately holds commits whose message
starts with ``[no dev image publish]`` (``docker-build.yml`` reads the prefix
to skip the development image), which fail ``type-empty`` / ``subject-empty``.
Pull requests #1036, #1160, #1169 and #1179 failed this way.

This script lints the commits reachable from the pull request head and not
from the merge base of the head and the *current* base branch, i.e.
``git rev-list --no-merges $(git merge-base BASE HEAD)..HEAD``. A merge of
``dev`` into the branch makes those ``dev`` commits reachable from ``BASE``,
so they drop out of the range; the merge commit itself is skipped by
``--no-merges`` (a squash merge never keeps it, and its message is generated
by git). Each remaining message is piped to commitlint one at a time, every
failure is reported, and the exit status is 1 if any commit failed.

Usage::

    python3 scripts/commitlint_pr_range.py --base origin/dev --head <sha>
    python3 scripts/commitlint_pr_range.py --base origin/dev --head <sha> --list

``--list`` prints the selected commits without linting them. The commitlint
command defaults to the pinned ``npx`` invocation below; ``--commitlint``
replaces it (the tests pass a stand-in so they need neither node nor the
network).
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from collections.abc import Sequence


# Keep both packages on the same release; commitlint publishes them together.
COMMITLINT_VERSION = "21.3.0"
DEFAULT_COMMITLINT = (
    "npx --yes"
    f" --package=@commitlint/cli@{COMMITLINT_VERSION}"
    f" --package=@commitlint/config-conventional@{COMMITLINT_VERSION}"
    " -- commitlint --config .commitlintrc.json"
    " --help-url https://www.conventionalcommits.org/en/v1.0.0/"
)


def _git(*args: str, cwd: str | None = None) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def pr_commits(base: str, head: str, cwd: str | None = None) -> list[str]:
    """Return the non-merge commits the pull request adds, oldest first."""
    merge_base = _git("merge-base", base, head, cwd=cwd).strip()
    out = _git("rev-list", "--no-merges", "--reverse", f"{merge_base}..{head}", cwd=cwd)
    return out.split()


def commit_message(sha: str, cwd: str | None = None) -> str:
    return _git("log", "-1", "--format=%B", sha, cwd=cwd)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--base", required=True, help="base branch ref, e.g. origin/dev"
    )
    parser.add_argument("--head", required=True, help="pull request head SHA")
    parser.add_argument(
        "--list", action="store_true", help="print the selected commits and exit"
    )
    parser.add_argument(
        "--commitlint",
        default=DEFAULT_COMMITLINT,
        help="command that reads one commit message on stdin (default: pinned npx commitlint)",
    )
    parser.add_argument(
        "--cwd", default=None, help="repository directory (default: current)"
    )
    args = parser.parse_args(argv)

    commits = pr_commits(args.base, args.head, cwd=args.cwd)
    if args.list:
        for sha in commits:
            print(sha)
        return 0

    print(
        f"Linting {len(commits)} commit(s) between the merge base with {args.base} and {args.head}"
    )
    command = shlex.split(args.commitlint)
    failed: list[str] = []
    for sha in commits:
        message = commit_message(sha, cwd=args.cwd)
        subject = message.splitlines()[0] if message else ""
        print(f"::group::{sha[:12]} {subject}", flush=True)
        result = subprocess.run(
            command, input=message, text=True, cwd=args.cwd, check=False
        )
        print("::endgroup::", flush=True)
        if result.returncode != 0:
            failed.append(sha)
            print(
                f"::error::commit {sha[:12]} does not follow Conventional Commits: {subject}",
                flush=True,
            )

    if failed:
        print(
            f"{len(failed)} of {len(commits)} commit(s) failed commitlint",
            file=sys.stderr,
        )
        return 1
    print(f"OK: {len(commits)} commit(s) follow Conventional Commits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
