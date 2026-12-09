#!/usr/bin/env python3
"""Fail-closed provenance check for a future CircleCI shadow job.

This verifier is intentionally not wired into the opt-in pilot yet. A caller
can pass read-only GitHub PR evidence JSON and the checkout SHA; the check then
validates the supplied evidence shape and equality before any shadow result is
considered. It does not authenticate the API evidence or replace required CI.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path


SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
TRUSTED_PROJECT = "ayutaz/piper-plus"
TRUSTED_BASE_BRANCH = "dev"
SHADOW_JOB = "circleci-linux-script-pilot"
REQUIRED_EVIDENCE = ("event", "project", "base_branch", "head_repo", "head_sha", "merge_sha")


def _checkout_sha(cwd: Path | None = None) -> str:
    """Read the commit actually checked out, not CircleCI's pipeline SHA."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return ""
    return result.stdout.strip()


def verify_shadow_evidence(
    evidence: dict,
    *,
    actual_sha: str,
    project: str,
    job_name: str,
    trusted_project: str = TRUSTED_PROJECT,
    trusted_base_branch: str = TRUSTED_BASE_BRANCH,
    allowed_job: str = SHADOW_JOB,
) -> list[str]:
    """Return every shape/equality error; no API authentication is performed."""
    errors: list[str] = []
    missing = [key for key in REQUIRED_EVIDENCE if key not in evidence]
    if missing:
        errors.append(f"evidence missing required field(s): {', '.join(missing)}")
        return errors

    if evidence["event"] != "pull_request":
        errors.append("evidence event must be pull_request")
    if project != trusted_project or evidence["project"] != trusted_project:
        errors.append(f"project is not the trusted repository {trusted_project}")
    if evidence["project"] != project:
        errors.append("evidence project does not match CircleCI project")
    if evidence["base_branch"] != trusted_base_branch:
        errors.append(f"base branch must be {trusted_base_branch}")
    if evidence["head_repo"] != trusted_project:
        errors.append("fork PRs are not eligible for the shadow job")
    if job_name != allowed_job:
        errors.append(f"job is not the single allowlisted shadow job {allowed_job}")

    for field in ("head_sha", "merge_sha"):
        value = evidence[field]
        if not isinstance(value, str) or not SHA_RE.fullmatch(value):
            errors.append(f"evidence {field} must be a 40-character commit SHA")
    if not isinstance(actual_sha, str) or not SHA_RE.fullmatch(actual_sha):
        errors.append("actual checkout SHA must be a 40-character commit SHA")
    elif isinstance(evidence["merge_sha"], str) and actual_sha.lower() != evidence["merge_sha"].lower():
        errors.append("actual checkout SHA does not match the PR merge SHA")

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument(
        "--actual-sha",
        default=None,
        help="actual checkout SHA; defaults to `git rev-parse --verify HEAD`",
    )
    parser.add_argument(
        "--project",
        default="/".join(
            part
            for part in (
                os.environ.get("CIRCLE_PROJECT_USERNAME", ""),
                os.environ.get("CIRCLE_PROJECT_REPONAME", ""),
            )
            if part
        ),
    )
    parser.add_argument("--job", default=os.environ.get("CIRCLE_JOB", ""))
    args = parser.parse_args(argv)

    try:
        evidence = json.loads(args.evidence.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: cannot read shadow evidence: {exc}", file=sys.stderr)
        return 2
    if not isinstance(evidence, dict):
        print("ERROR: shadow evidence must be a JSON object", file=sys.stderr)
        return 2

    actual_sha = args.actual_sha if args.actual_sha is not None else _checkout_sha()
    errors = verify_shadow_evidence(
        evidence,
        actual_sha=actual_sha,
        project=args.project,
        job_name=args.job,
    )
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print("OK: shadow evidence shape and checkout SHA match")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
