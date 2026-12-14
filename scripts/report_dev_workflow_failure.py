#!/usr/bin/env python3
"""Report one trusted dev workflow failure using the GitHub CLI.

The workflow supplies a protected ``workflow_run`` event. Tests inject the
GitHub CLI runner; no test invokes GitHub or writes an Issue.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

from dev_failure_notification_policy import (
    REPOSITORY,
    dedup_action,
    eligible_workflow_run,
    inventory_by_name,
    issue_body,
    issue_title,
)


GhRunner = Callable[[list[str]], subprocess.CompletedProcess[str]]


def _gh(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["gh", *args], capture_output=True, text=True, check=False)


def report_failure(
    run: dict,
    workflows_dir: Path,
    *,
    repository: str,
    run_url: str,
    failed_steps: list[str] | None = None,
    dedicated_reported: bool = False,
    runner: GhRunner = _gh,
) -> str:
    inventory = inventory_by_name(workflows_dir)
    eligible, reason = eligible_workflow_run(run, inventory, repository=repository)
    if not eligible:
        return f"skip: {reason}"
    workflow_name = str(run["name"])
    # lint-gates has its own bounded scheduled link reporter (#1172). Suppress
    # only when the failed steps prove that link-check is the entire failure;
    # other scheduled lint failures still get the generic notification.
    if (
        workflow_name == "Lint and gates"
        and run.get("event") == "schedule"
        and dedicated_reported
        and failed_steps
        and all(step.startswith("link-check:") for step in failed_steps)
    ):
        return "skip: dedicated link-check reporter owns this failure"
    title = issue_title(workflow_name)
    listed = runner(
        [
            "issue",
            "list",
            "--repo",
            repository,
            "--state",
            "open",
            "--search",
            f'"{title}" in:title',
            "--json",
            "number,title",
            "--limit",
            "20",
        ]
    )
    if listed.returncode:
        raise RuntimeError(listed.stderr.strip() or "gh issue list failed")
    try:
        issues = json.loads(listed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("gh issue list returned invalid JSON") from exc
    exact = [
        item["number"]
        for item in issues
        if isinstance(item, dict)
        and item.get("title") == title
        and isinstance(item.get("number"), int)
    ]
    action = dedup_action([title] * len(exact), title)
    if action == "fail-closed":
        raise RuntimeError("multiple open matching issues found")
    body = issue_body(workflow_name, int(run["id"]), run_url)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".md"
    ) as body_file:
        body_file.write(body)
        body_file.flush()
        if action == "create":
            result = runner(
                [
                    "issue",
                    "create",
                    "--repo",
                    repository,
                    "--title",
                    title,
                    "--body-file",
                    body_file.name,
                ]
            )
        else:
            result = runner(
                [
                    "issue",
                    "comment",
                    str(exact[0]),
                    "--repo",
                    repository,
                    "--body-file",
                    body_file.name,
                ]
            )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"gh issue {action} failed")
    return action


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--event", type=Path, default=Path(os.environ["GITHUB_EVENT_PATH"])
    )
    parser.add_argument("--workflows", type=Path, default=Path(".github/workflows"))
    parser.add_argument(
        "--repository", default=os.environ.get("GITHUB_REPOSITORY", REPOSITORY)
    )
    parser.add_argument("--run-url", required=True)
    args = parser.parse_args(argv)
    try:
        run = json.loads(args.event.read_text(encoding="utf-8")).get("workflow_run", {})
        failed_steps: list[str] | None = None
        dedicated_reported = False
        if run.get("name") == "Lint and gates" and run.get("event") == "schedule":
            jobs = _gh(
                [
                    "api",
                    f"repos/{args.repository}/actions/runs/{run['id']}/jobs?per_page=100",
                ]
            )
            if jobs.returncode == 0:
                payload = json.loads(jobs.stdout)
                all_jobs = payload.get("jobs", [])
                failed_steps = [
                    step.get("name", "")
                    for job in all_jobs
                    for step in job.get("steps", [])
                    if step.get("conclusion") == "failure"
                ]
                dedicated_reported = any(
                    job.get("name") == "Link-check scheduled issue report"
                    and job.get("status") == "completed"
                    and job.get("conclusion") == "success"
                    for job in all_jobs
                )
        action = report_failure(
            run,
            args.workflows,
            repository=args.repository,
            run_url=args.run_url,
            failed_steps=failed_steps,
            dedicated_reported=dedicated_reported,
        )
        print(action)
        return 0
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
        print(f"dev workflow failure reporter error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
