#!/usr/bin/env python3
"""Verify an administrator-enrolled CircleCI Linux replacement.

The GitHub Actions matrix uses the repository variable
``CIRCLECI_TRUSTED_MERGE_SHAS`` to skip only the Ubuntu scripts-tests job for
an exact merge SHA. This gate-side verifier independently reads the current
same-repository PR from GitHub, discovers bounded protected-dev CircleCI App
pipelines, and reuses the typed receipt/API verifier before accepting that
replacement. Missing, stale, failed, malformed, or mismatched evidence is a
failure; an empty allowlist leaves the existing three-axis Actions matrix
unchanged.

This script never triggers a pipeline, writes a status, or changes settings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from scripts.build_circleci_receipt import (
    GitHubPRContext,
    ReceiptError,
    collect_receipt,
)
from scripts.decide_circleci_cutover import decide_route
from scripts.verify_circleci_shadow_api import CircleCIClient


PROJECT = "ayutaz/piper-plus"
BASE_REF = "dev"
GITHUB_API = "https://api.github.com"
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
ALLOWLIST_RE = re.compile(r"[0-9a-f]{40}(?:,[0-9a-f]{40})*")
MAX_PIPELINE_PAGES = 3
MAX_PIPELINE_CANDIDATES = 8
MAX_RECEIPT_AGE_SECONDS = 6 * 60 * 60
REPORT_VERSION = 1


class RouteError(ValueError):
    """The trusted route could not be established."""


def _github_get(path: str, token: str) -> Any:
    if not token:
        raise RouteError("GITHUB_TOKEN is missing")
    request = urllib.request.Request(
        f"{GITHUB_API}{path}",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "User-Agent": "piper-plus-circleci-route/1.0",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:  # noqa: S310
            return json.loads(response.read().decode("utf-8"))
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        TimeoutError,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ) as exc:
        raise RouteError(f"GitHub API read failed: {exc}") from exc


def _parse_allowlist(value: str) -> set[str]:
    """Read the allowlist exactly as the Scripts Tests matrix reads it.

    The matrix tests ``contains(format(',{0},', allowlist), format(',{0},',
    github.sha))``, so it only sees SHAs joined by ``,`` with nothing else
    around them. Any other spelling (spaces, newlines, empty entries, upper
    case) would let this route enroll a SHA the matrix still runs on Ubuntu,
    so it is rejected instead of guessed at (Issue #1226).
    """
    if not value:
        return set()
    if not ALLOWLIST_RE.fullmatch(value):
        raise RouteError(
            "trusted merge-SHA allowlist contains malformed entries: use "
            "40-character lowercase SHAs joined by ',' with no spaces or newlines"
        )
    return set(value.split(","))


def _canonical_merge_tuple(
    repo: str, pr_number: int, detail: dict[str, Any], token: str
) -> tuple[str, str]:
    """Bind the PR to live protected dev and its exact merge commit."""
    dev_ref = _github_get(f"/repos/{repo}/git/ref/heads/{BASE_REF}", token)
    dev_object = dev_ref.get("object") if isinstance(dev_ref, dict) else None
    dev_sha = dev_object.get("sha") if isinstance(dev_object, dict) else None
    if (
        not isinstance(dev_sha, str)
        or not SHA_RE.fullmatch(dev_sha)
        or dev_object.get("type") != "commit"
        or dev_ref.get("ref") != f"refs/heads/{BASE_REF}"
    ):
        raise RouteError("live protected dev ref is missing or malformed")

    merge_ref = _github_get(f"/repos/{repo}/git/ref/pull/{pr_number}/merge", token)
    merge_object = merge_ref.get("object") if isinstance(merge_ref, dict) else None
    merge_sha = merge_object.get("sha") if isinstance(merge_object, dict) else None
    expected_merge = detail.get("merge_commit_sha")
    if (
        not isinstance(merge_sha, str)
        or not SHA_RE.fullmatch(merge_sha)
        or merge_object.get("type") != "commit"
        or merge_ref.get("ref") != f"refs/pull/{pr_number}/merge"
        or merge_sha != expected_merge
    ):
        raise RouteError("live PR merge ref does not match the PR merge SHA")

    commit = _github_get(f"/repos/{repo}/commits/{merge_sha}", token)
    parents = commit.get("parents") if isinstance(commit, dict) else None
    head = detail.get("head")
    head_sha = head.get("sha") if isinstance(head, dict) else None
    if (
        not isinstance(parents, list)
        or len(parents) != 2
        or not all(isinstance(parent, dict) for parent in parents)
        or parents[0].get("sha") != dev_sha
        or parents[1].get("sha") != head_sha
    ):
        raise RouteError("live PR merge commit parents do not match dev and PR head")
    return dev_sha, merge_sha


def _current_pr(repo: str, head_sha: str, token: str) -> GitHubPRContext:
    if repo != PROJECT or not SHA_RE.fullmatch(head_sha):
        raise RouteError("workflow repository or head SHA is not trusted")
    encoded_sha = urllib.parse.quote(head_sha, safe="")
    payload = _github_get(f"/repos/{repo}/commits/{encoded_sha}/pulls", token)
    if not isinstance(payload, list):
        raise RouteError("GitHub PR lookup did not return a list")
    candidates: set[int] = set()
    for item in payload:
        if not isinstance(item, dict):
            continue
        head = item.get("head")
        number = item.get("number")
        if (
            isinstance(head, dict)
            and head.get("sha") == head_sha
            and type(number) is int
            and number > 0
        ):
            candidates.add(number)
    if len(candidates) != 1:
        raise RouteError(
            f"expected exactly one current PR head candidate, got {len(candidates)}"
        )
    pr_number = next(iter(candidates))
    detail = _github_get(f"/repos/{repo}/pulls/{pr_number}", token)
    try:
        preliminary = GitHubPRContext.from_api_payload(detail)
    except ReceiptError as exc:
        raise RouteError("current PR detail is not a trusted open PR") from exc
    if preliminary.head_sha != head_sha:
        raise RouteError("current PR detail head does not match workflow SHA")
    try:
        canonical_base_sha, canonical_merge_sha = _canonical_merge_tuple(
            repo, pr_number, detail, token
        )
    except (AttributeError, TypeError) as exc:
        raise RouteError("current PR canonical ref metadata is malformed") from exc
    if not isinstance(detail, dict) or not isinstance(detail.get("base"), dict):
        raise RouteError("current PR detail base metadata is missing")
    detail = dict(detail)
    detail["base"] = dict(detail["base"])
    detail["base"]["sha"] = canonical_base_sha
    detail["merge_commit_sha"] = canonical_merge_sha
    try:
        context = GitHubPRContext.from_api_payload(detail)
    except ReceiptError as exc:
        raise RouteError("current PR detail is not a trusted open PR") from exc
    if context.head_sha != head_sha:
        raise RouteError("current PR detail head does not match workflow SHA")
    return context


def _scripts_tests_state(repo: str, head_sha: str, token: str) -> tuple[str, str]:
    """Return (success|failure|absent|pending, reason) for the matrix."""
    encoded_sha = urllib.parse.quote(head_sha, safe="")
    payload = _github_get(
        f"/repos/{repo}/actions/runs?head_sha={encoded_sha}&event=pull_request&per_page=100",
        token,
    )
    if not isinstance(payload, dict) or not isinstance(payload.get("workflow_runs"), list):
        raise RouteError("GitHub Actions workflow-run lookup is malformed")
    runs = [
        run
        for run in payload["workflow_runs"]
        if isinstance(run, dict)
        and run.get("name") == "Scripts Tests"
        and run.get("head_sha") == head_sha
    ]
    if not runs:
        return "pending", "Scripts Tests run is not recorded yet"
    run = max(runs, key=lambda item: int(item.get("run_number", 0)))
    if run.get("status") != "completed":
        return "pending", f"Scripts Tests run is still {run.get('status', 'unknown')}"
    run_id = run.get("id")
    if type(run_id) is not int or run_id < 1:
        raise RouteError("Scripts Tests run id is malformed")
    jobs = _github_get(f"/repos/{repo}/actions/runs/{run_id}/jobs?per_page=100", token)
    if not isinstance(jobs, dict) or not isinstance(jobs.get("jobs"), list):
        raise RouteError("Scripts Tests job lookup is malformed")
    job_map = {
        job.get("name"): job
        for job in jobs["jobs"]
        if isinstance(job, dict) and isinstance(job.get("name"), str)
    }
    ubuntu = job_map.get("tests/scripts (ubuntu-latest)")
    if ubuntu is None or ubuntu.get("conclusion") == "skipped":
        ubuntu_state = "absent"
    elif ubuntu.get("conclusion") == "success":
        ubuntu_state = "success"
    elif ubuntu.get("status") != "completed":
        ubuntu_state = "pending"
    else:
        ubuntu_state = "failure"

    # A native job that its own `if:` skipped (scripts-tests.yml skips macOS
    # on a pull request that changes no shell input) passes, as the required
    # gate passes skipped jobs. A missing job, or one that failed or was
    # cancelled, does not: nothing shows that the axis was meant to be left out.
    skipped = []
    for platform in ("windows-latest", "macos-latest"):
        job = job_map.get(f"tests/scripts ({platform})")
        if job is None:
            return "failure", f"{platform} Scripts Tests job is absent"
        if job.get("conclusion") == "skipped":
            skipped.append(platform)
            continue
        if job.get("conclusion") != "success":
            if job.get("status") != "completed":
                return "pending", f"{platform} Scripts Tests job is still pending"
            return "failure", f"{platform} Scripts Tests job is not successful"
    reason = f"Ubuntu Scripts Tests state is {ubuntu_state}"
    if skipped:
        reason += f"; skipped by the workflow: {', '.join(skipped)}"
    return ubuntu_state, reason


def _list_dev_pipelines(client: CircleCIClient) -> list[dict[str, Any]]:
    path = "/project/gh/ayutaz/piper-plus/pipeline"
    items: list[dict[str, Any]] = []
    token: str | None = None
    for _ in range(MAX_PIPELINE_PAGES):
        page = client.get(
            path,
            {"branch": BASE_REF, "page-token": token} if token else {"branch": BASE_REF},
        )
        page_items = page.get("items")
        if not isinstance(page_items, list) or not all(
            isinstance(item, dict) for item in page_items
        ):
            raise RouteError("CircleCI pipeline list is malformed")
        items.extend(page_items)
        token = page.get("next_page_token")
        if not token:
            break
        if not isinstance(token, str):
            raise RouteError("CircleCI pipeline pagination token is malformed")
    else:
        raise RouteError("CircleCI pipeline pagination exceeded the bound")
    return sorted(
        items,
        key=lambda item: str(item.get("created_at", "")),
        reverse=True,
    )[:MAX_PIPELINE_CANDIDATES]


def _config_hash(path: Path) -> str:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise RouteError(f"trusted CircleCI config is unavailable: {exc}") from exc
    return hashlib.sha256(data).hexdigest()


def verify_route(
    *,
    repo: str,
    head_sha: str,
    allowlist_value: str,
    config_path: Path,
    token: str,
    client: CircleCIClient | None = None,
    ubuntu_offloaded: bool = False,
) -> dict[str, Any]:
    """``ubuntu_offloaded``: .circleci/offload.toml lists the Ubuntu axis, so
    a left-out Ubuntu job is checked by scripts/check_circleci_offload.py
    (which needs its CircleCI status) rather than failed here."""
    allowlist = _parse_allowlist(allowlist_value)
    report: dict[str, Any] = {
        "version": REPORT_VERSION,
        "head_sha": head_sha,
        "state": "not_enrolled",
    }
    actions_state, actions_reason = _scripts_tests_state(repo, head_sha, token)
    if actions_state == "success":
        report["reason"] = "native Ubuntu/Windows/macOS Scripts Tests succeeded"
        return report
    if actions_state == "failure":
        report.update({"state": "invalid", "reason": actions_reason})
        return report
    if actions_state == "absent" and ubuntu_offloaded and not allowlist:
        report["reason"] = (
            "Ubuntu Scripts Tests left out; its CircleCI status is checked by "
            "the PR offload check"
        )
        return report
    if not allowlist:
        if actions_state == "absent":
            report.update({"state": "invalid", "reason": actions_reason})
        else:
            report["reason"] = "trusted merge-SHA allowlist is empty"
            if actions_state == "pending":
                report["state"] = "pending"
        return report

    github = _current_pr(repo, head_sha, token)
    report["pr_number"] = github.pr_number
    report["merge_sha"] = github.merge_sha
    if github.merge_sha not in allowlist:
        if actions_state == "absent" and ubuntu_offloaded:
            report["reason"] = (
                "Ubuntu Scripts Tests left out; its CircleCI status is checked "
                "by the PR offload check"
            )
        elif actions_state == "absent":
            report.update({"state": "invalid", "reason": actions_reason})
        else:
            report["reason"] = "current PR merge SHA is not enrolled"
            if actions_state == "pending":
                report["state"] = "pending"
        return report
    if actions_state == "pending":
        report.update({"state": "pending", "reason": actions_reason})
        return report

    config_sha256 = _config_hash(config_path)
    client = client or CircleCIClient(max_pages=MAX_PIPELINE_PAGES)
    candidates = _list_dev_pipelines(client)
    errors: list[str] = []
    for pipeline in candidates:
        pipeline_id = pipeline.get("id")
        if not isinstance(pipeline_id, str):
            continue
        try:
            receipt = collect_receipt(
                pipeline_id,
                github,
                config_sha256,
                client=client,
            )
            decision = decide_route(
                receipt.as_policy_evidence(),
                github.as_expected(),
                enabled=True,
                max_age_seconds=MAX_RECEIPT_AGE_SECONDS,
            )
            if decision.get("provider") != "circleci":
                errors.append(str(decision.get("reason", "receipt was not accepted")))
                continue
            if actions_state != "absent":
                report["state"] = "invalid"
                report["reason"] = (
                    "CircleCI receipt succeeded but Ubuntu Scripts Tests was "
                    f"not replaced: {actions_reason}"
                )
                return report
            report.update(
                {
                    "state": "verified",
                    "result": "circleci_verified_exact_result",
                    "provider": "circleci",
                    "pipeline_id": receipt.pipeline_id,
                    "workflow_id": receipt.workflow_id,
                    "job_id": receipt.job_id,
                    "config_source_sha256": receipt.config_source_sha256,
                    "reason": "fresh exact same-repository App receipt verified",
                }
            )
            return report
        except (ReceiptError, ValueError, RuntimeError) as exc:
            errors.append(str(exc))
    report["state"] = "invalid"
    report["reason"] = (
        "allowlisted merge SHA has no valid CircleCI receipt: "
        + ("; ".join(errors[-3:]) if errors else "no candidate pipeline found")
    )
    return report


def _ubuntu_offloaded(path: Path | None) -> bool:
    if path is None:
        return False
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    jobs = data.get("job", [])
    return any(
        isinstance(job, dict)
        and job.get("workflow") == "Scripts Tests"
        and job.get("gha_job") == "tests/scripts (ubuntu-latest)"
        for job in jobs
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True)
    parser.add_argument("--head-sha", required=True)
    parser.add_argument("--allowlist", default=os.environ.get("CIRCLECI_TRUSTED_MERGE_SHAS", ""))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--offload-map",
        type=Path,
        default=None,
        help=".circleci/offload.toml; the Ubuntu axis listed there is left to the offload check",
    )
    args = parser.parse_args(argv)
    try:
        report = verify_route(
            ubuntu_offloaded=_ubuntu_offloaded(args.offload_map),
            repo=args.repo,
            head_sha=args.head_sha,
            allowlist_value=args.allowlist,
            config_path=args.config,
            token=os.environ.get("GITHUB_TOKEN", ""),
        )
    except (RouteError, OSError, RuntimeError, ValueError) as exc:
        report = {
            "version": REPORT_VERSION,
            "head_sha": args.head_sha,
            "state": "invalid",
            "reason": str(exc),
        }
    args.report.write_text(json.dumps(report, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    # The aggregate required gate consumes this report. Keep this step green so
    # it can always publish one authoritative failure status with diagnostics.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
