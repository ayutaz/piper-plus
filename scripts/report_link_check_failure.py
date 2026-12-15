#!/usr/bin/env python3
"""Create one deduplicated issue for a scheduled Markdown link-check failure.

This command is intentionally restricted to the trusted scheduled ``dev`` run.
Pull-request jobs never receive the issue-writing permission or invoke it.
"""

from __future__ import annotations

import argparse
import html
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path


REPOSITORY = "ayutaz/piper-plus"
ISSUE_TITLE = "[link-check] Scheduled external link failures"
GhRunner = Callable[[list[str]], subprocess.CompletedProcess[str]]


def _gh(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["gh", *args], capture_output=True, text=True, check=False)


def _guard(*, event_name: str, ref: str, repository: str) -> None:
    if event_name != "schedule":
        raise ValueError("issue reporting is restricted to schedule events")
    if ref != "refs/heads/dev":
        raise ValueError("issue reporting is restricted to refs/heads/dev")
    if repository != REPOSITORY:
        raise ValueError(f"unexpected repository: {repository}")


def _existing_issue(repository: str, runner: GhRunner) -> int | None:
    result = runner(
        [
            "issue",
            "list",
            "--repo",
            repository,
            "--state",
            "open",
            "--search",
            "link-check Scheduled external link failures in:title",
            "--json",
            "number,title",
            "--limit",
            "100",
        ]
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "gh issue list failed")
    try:
        issues = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("gh issue list returned invalid JSON") from exc
    if not isinstance(issues, list):
        raise RuntimeError("gh issue list returned a non-list")
    matches = [
        item["number"]
        for item in issues
        if isinstance(item, dict)
        and item.get("title") == ISSUE_TITLE
        and isinstance(item.get("number"), int)
    ]
    if len(matches) > 1:
        raise RuntimeError("multiple open link-check issues found")
    return matches[0] if matches else None


def _body(report: str, run_url: str) -> str:
    lines = [line.strip()[:240] for line in report.splitlines() if line.strip()]
    excerpt = "\n".join(lines)[:4000]
    return (
        "The scheduled external Markdown link check failed.\n\n"
        f"Run: {run_url}\n\n"
        "The complete report is retained as the run artifact. A bounded excerpt "
        "follows:\n\n<pre>"
        f"{html.escape(excerpt, quote=False)}"
        "</pre>\n"
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    gh_runner: GhRunner = _gh,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-name", required=True)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--run-url", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        _guard(event_name=args.event_name, ref=args.ref, repository=args.repo)
        report = args.report.read_text(encoding="utf-8")
        if not report.strip():
            raise ValueError("scheduled link-check report is empty")
        if args.dry_run:
            print(f"dry-run: would deduplicate issue {ISSUE_TITLE!r}")
            return 0
        existing = _existing_issue(args.repo, gh_runner)
        body = _body(report, args.run_url)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix="link-check-", suffix=".md"
        ) as body_file:
            body_file.write(body)
            body_file.flush()
            if existing is None:
                command = [
                    "issue",
                    "create",
                    "--repo",
                    args.repo,
                    "--title",
                    ISSUE_TITLE,
                    "--body-file",
                    body_file.name,
                ]
                action = "created"
            else:
                command = [
                    "issue",
                    "comment",
                    str(existing),
                    "--repo",
                    args.repo,
                    "--body-file",
                    body_file.name,
                ]
                action = f"commented on #{existing}"
            result = gh_runner(command)
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or "gh issue write failed")
        print(f"scheduled link-check issue {action}")
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"link-check issue report error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
