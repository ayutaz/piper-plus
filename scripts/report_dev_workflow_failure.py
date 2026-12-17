#!/usr/bin/env python3
"""Report one trusted dev workflow failure using the GitHub CLI.

The workflow supplies a protected ``workflow_run`` event, or -- when
``rerun-runner-cancels.yml`` hands a run back with ``workflow_dispatch`` --
a run id whose current state is read from the API. Tests inject the GitHub
CLI runner; no test invokes GitHub or writes an Issue.

A first-attempt dev push failure whose every failed job never got a runner
is left to ``rerun-runner-cancels.yml`` (#1100): it re-runs the jobs, waits
for them and dispatches this reporter with the run id. A re-run started with
``GITHUB_TOKEN`` fires no ``workflow_run`` event, so without that hand-back a
second failure would never be reported.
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
    may_defer_to_rerun,
    rerun_inventory,
)


GhRunner = Callable[[list[str]], subprocess.CompletedProcess[str]]
Classifier = Callable[[str, int], object]


def _gh(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["gh", *args], capture_output=True, text=True, check=False)


def _classify(repository: str, run_id: int) -> object:
    from classify_runner_cancels import classify_run

    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN", "")
    return classify_run(repository, run_id, token)[1]


def rerun_owns_run(
    run: dict,
    workflows_dir: Path,
    *,
    repository: str,
    classify: Classifier = _classify,
) -> bool:
    """True when rerun-runner-cancels.yml owns this failure's report.

    Any doubt (the classifier errors) keeps the report here: the rerun
    workflow also hands the run back when its own classification fails, so
    a doubt costs at most a duplicate comment, never a lost failure.
    """
    if not may_defer_to_rerun(run, rerun_inventory(workflows_dir)):
        return False
    try:
        decision = classify(repository, int(run["id"]))
    except Exception:  # noqa: BLE001 - any doubt means report it here
        return False
    return getattr(decision, "runner_only", False) is True


def fetch_dispatched_run(
    repository: str, run_id: int, expect_workflow: str, *, runner: GhRunner = _gh
) -> dict:
    """Current state of a run handed back by rerun-runner-cancels.yml."""
    result = runner(["api", f"repos/{repository}/actions/runs/{run_id}"])
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "gh api run lookup failed")
    run = json.loads(result.stdout)
    if not isinstance(run, dict) or run.get("id") != run_id:
        raise ValueError("run response does not match the requested run id")
    if run.get("name") != expect_workflow:
        raise ValueError("dispatched workflow name does not match the run")
    return run


def report_failure(
    run: dict,
    workflows_dir: Path,
    *,
    repository: str,
    run_url: str,
    failed_steps: list[str] | None = None,
    dedicated_reported: bool = False,
    rerun_owned: bool = False,
    dispatched: bool = False,
    runner: GhRunner = _gh,
) -> str:
    # A hand-back after the rerun workflow stopped waiting: a re-run that is
    # still going is reported rather than dropped.
    unfinished = dispatched and run.get("status") != "completed"
    if unfinished:
        run = {**run, "conclusion": "failure"}
    inventory = inventory_by_name(workflows_dir)
    eligible, reason = eligible_workflow_run(run, inventory, repository=repository)
    if not eligible:
        return f"skip: {reason}"
    if rerun_owned:
        return (
            "skip: every failed job never got a runner; rerun-runner-cancels.yml "
            "re-runs it and hands the result back"
        )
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
    attempt = run.get("run_attempt")
    body = issue_body(
        workflow_name,
        int(run["id"]),
        run_url,
        attempt if isinstance(attempt, int) else None,
        unfinished=unfinished,
    )
    # Write and close the body before gh reads it: Windows cannot open a
    # NamedTemporaryFile a second time while it is still open.
    with tempfile.TemporaryDirectory() as tmp:
        body_path = Path(tmp) / "issue-body.md"
        body_path.write_text(body, encoding="utf-8")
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
                    str(body_path),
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
                    str(body_path),
                ]
            )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"gh issue {action} failed")
    return action


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--event", type=Path, default=Path(os.environ.get("GITHUB_EVENT_PATH", ""))
    )
    parser.add_argument(
        "--run-id",
        type=int,
        help="workflow_dispatch hand-back: read this run from the API instead of --event",
    )
    parser.add_argument("--expect-workflow", help="workflow name the run must have")
    parser.add_argument("--workflows", type=Path, default=Path(".github/workflows"))
    parser.add_argument(
        "--repository", default=os.environ.get("GITHUB_REPOSITORY", REPOSITORY)
    )
    parser.add_argument("--run-url", required=True)
    args = parser.parse_args(argv)
    try:
        dispatched = args.run_id is not None
        if dispatched:
            if not args.expect_workflow:
                raise ValueError("--run-id needs --expect-workflow")
            run = fetch_dispatched_run(
                args.repository, args.run_id, args.expect_workflow
            )
            rerun_owned = False
        else:
            run = json.loads(args.event.read_text(encoding="utf-8")).get(
                "workflow_run", {}
            )
            rerun_owned = rerun_owns_run(
                run, args.workflows, repository=args.repository
            )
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
            rerun_owned=rerun_owned,
            dispatched=dispatched,
        )
        print(action)
        return 0
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
        print(f"dev workflow failure reporter error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
