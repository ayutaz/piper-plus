#!/usr/bin/env python3
"""Create one protected scheduled notification and attach its label once.

The helper performs exactly one ``gh issue create`` call. It then attempts one
label attachment. A missing label or label-edit failure is visible as a
warning, while the already-created Issue remains the notification record.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections.abc import Sequence


REPOSITORY = "ayutaz/piper-plus"
DEV_REF = "refs/heads/dev"
ISSUE_URL_RE = re.compile(
    r"https://github\.com/ayutaz/piper-plus/issues/([1-9][0-9]*)\s*$"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label")
    parser.add_argument("--title")
    parser.add_argument("--body-file")
    parser.add_argument("--repository", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--event", default=os.environ.get("GITHUB_EVENT_NAME", ""))
    parser.add_argument("--ref", default=os.environ.get("GITHUB_REF", ""))
    parser.add_argument(
        "--ref-protected",
        default=os.environ.get("GITHUB_REF_PROTECTED", "false"),
    )
    parser.add_argument("--actor", default=os.environ.get("GITHUB_ACTOR", ""))
    parser.add_argument("--validate-only", action="store_true")
    return parser


def validate_context(args: argparse.Namespace) -> None:
    if args.repository != REPOSITORY:
        raise ValueError("repository is not canonical")
    # workflow_run (release-verify's post-publish hook) always runs the
    # default branch's workflow, so on protected dev it is as trusted as a
    # scheduled run; the ref check below still applies.
    if args.event not in {"schedule", "workflow_dispatch", "workflow_run"}:
        raise ValueError("event is not a scheduled/manual notification")
    if args.ref != DEV_REF or args.ref_protected.lower() != "true":
        raise ValueError("ref is not protected dev")
    if args.actor.lower().startswith("dependabot"):
        raise ValueError("Dependabot actor cannot write notifications")


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["gh", *args], capture_output=True, text=True, check=False, timeout=30
    )


def create_notification(args: argparse.Namespace, runner=_run) -> int:
    validate_context(args)
    if args.validate_only:
        return 0
    if not args.label or not args.title or not args.body_file:
        raise ValueError("--label, --title, and --body-file are required")

    try:
        created = runner(
            [
                "issue",
                "create",
                "--repo",
                args.repository,
                "--title",
                args.title,
                "--body-file",
                args.body_file,
            ]
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(
            "gh issue create failed or timed out; no retry attempted"
        ) from exc
    if created.returncode:
        raise RuntimeError(created.stderr.strip() or "gh issue create failed")
    output_lines = [
        line.strip() for line in created.stdout.splitlines() if line.strip()
    ]
    match = ISSUE_URL_RE.fullmatch(output_lines[-1]) if output_lines else None
    if not match:
        raise RuntimeError("gh issue create returned no unambiguous Issue URL")
    issue_number = match.group(1)
    try:
        edited = runner(
            [
                "issue",
                "edit",
                issue_number,
                "--repo",
                args.repository,
                "--add-label",
                args.label,
            ]
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(
            f"::warning::Issue #{issue_number} created but label {args.label!r} "
            f"attachment failed: {exc}",
            file=sys.stderr,
        )
        return 0
    if edited.returncode:
        print(
            f"::warning::Issue #{issue_number} created but label {args.label!r} "
            "could not be attached",
            file=sys.stderr,
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return create_notification(build_parser().parse_args(argv))
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: scheduled notification failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
