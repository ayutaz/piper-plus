#!/usr/bin/env python3
"""Read-only preflight for one CircleCI PR-merge pipeline.

The operator supplies only a CircleCI pipeline id and a protected-dev checkout.
The script fetches the current PR tuple through the canonical route resolver,
collects the typed CircleCI receipt through the existing verifier, rechecks the
tuple after collection, and emits ``awaiting``, ``blocked``, or ``verified``.
It never accepts a caller-supplied receipt, triggers a pipeline, writes a
status/variable, or changes repository settings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.build_circleci_receipt import (
    CircleCIReceipt,
    ReceiptError,
    collect_receipt,
)
from scripts.check_circleci_required_route import RouteError, _current_pr
from scripts.decide_circleci_cutover import decide_route
from scripts.verify_circleci_shadow_api import CircleCIClient


PROJECT = "ayutaz/piper-plus"


def _git_head(repo_root: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--verify", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _canonical_config_hash(repo_root: Path, base_sha: str) -> str:
    result = subprocess.run(
        [
            "git",
            "-C",
            str(repo_root),
            "show",
            f"{base_sha}:.circleci/config.yml",
        ],
        check=True,
        capture_output=True,
    )
    return hashlib.sha256(result.stdout).hexdigest()


def _tuple(context) -> dict[str, Any]:
    return {
        "project": context.project,
        "pr_number": context.pr_number,
        "base_ref": context.base_ref,
        "base_sha": context.base_sha,
        "head_repo": context.head_repo,
        "head_sha": context.head_sha,
        "merge_sha": context.merge_sha,
    }


def _pending_error(message: str) -> bool:
    text = message.lower()
    return any(
        marker in text
        for marker in (
            "state is not acceptable: created",
            "state is not acceptable: running",
            "status is not success: running",
            "status is not success: queued",
            "test-result pagination",
            "junit scope is empty",
            "not recorded",
        )
    )


def _report(state: str, reason: str, context=None, **extra: Any) -> dict[str, Any]:
    result: dict[str, Any] = {
        "version": 1,
        "state": state,
        "reason": reason,
        "writes_performed": [],
    }
    if context is not None:
        result["tuple"] = _tuple(context)
    result.update(extra)
    return result


def preflight(
    *,
    repo_root: Path,
    head_sha: str,
    pipeline_id: str,
    github_token: str,
    client: CircleCIClient | None = None,
) -> dict[str, Any]:
    """Collect and verify one receipt without accepting raw evidence input."""
    try:
        context = _current_pr(PROJECT, head_sha, github_token)
        if context.base_sha != _git_head(repo_root):
            return _report(
                "blocked", "protected checkout is not the current dev ref", context
            )
        config_sha = _canonical_config_hash(repo_root, context.base_sha)
    except (OSError, subprocess.CalledProcessError, RouteError, ValueError) as exc:
        return _report("blocked", f"authoritative tuple/config preflight failed: {exc}")

    try:
        receipt: CircleCIReceipt = collect_receipt(
            pipeline_id,
            context,
            config_sha,
            client=client,
        )
    except (ReceiptError, RuntimeError, ValueError) as exc:
        state = "awaiting" if _pending_error(str(exc)) else "blocked"
        return _report(state, f"CircleCI receipt collection: {exc}", context)

    try:
        current = _current_pr(PROJECT, head_sha, github_token)
    except RouteError as exc:
        return _report(
            "blocked", f"PR tuple recheck failed after receipt: {exc}", context
        )
    if _tuple(current) != _tuple(context):
        return _report("blocked", "PR tuple moved while collecting receipt", current)

    decision = decide_route(
        receipt.as_policy_evidence(),
        current.as_expected(),
        enabled=True,
        now=datetime.now(UTC),
        max_age_seconds=6 * 60 * 60,
    )
    if decision.get("provider") != "circleci":
        state = "blocked" if decision.get("provider") == "blocked" else "awaiting"
        return _report(state, str(decision.get("reason", "receipt rejected")), current)
    return _report(
        "verified",
        "fresh exact PR tuple and CircleCI receipt verified; admin enrollment remains manual",
        current,
        receipt={
            "pipeline_id": receipt.pipeline_id,
            "workflow_id": receipt.workflow_id,
            "job_id": receipt.job_id,
            "tests": asdict(receipt.tests),
        },
        activation_candidate={
            "allowlist_variable": "CIRCLECI_TRUSTED_MERGE_SHAS",
            "merge_sha": current.merge_sha,
            "writes_performed": [],
        },
        rollback={"remove_merge_sha": current.merge_sha, "writes_performed": []},
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--head-sha", required=True)
    parser.add_argument("--pipeline-id", required=True)
    args = parser.parse_args(argv)
    report = preflight(
        repo_root=args.repo_root,
        head_sha=args.head_sha,
        pipeline_id=args.pipeline_id,
        github_token=os.environ.get("GITHUB_TOKEN", ""),
    )
    encoded = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    print(encoded, end="")
    return 0 if report["state"] == "verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
