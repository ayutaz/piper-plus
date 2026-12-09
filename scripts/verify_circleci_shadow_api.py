#!/usr/bin/env python3
"""Verify one CircleCI shadow pipeline through read-only API v2 calls.

The expected revision must come from a trusted GitHub API PR context supplied
by the caller. This script validates the supplied API result shape and equality;
it does not authenticate GitHub evidence or replace required checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import uuid
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
DEFAULT_API_BASE = "https://circleci.com/api/v2"
LEGACY_API_BASE = "https://circleci.com/api/v1.1"
TRUSTED_OWNER = "ayutaz"
TRUSTED_REPO = "piper-plus"
TRUSTED_REPO_URL = "https://github.com/ayutaz/piper-plus"
DEFAULT_PROJECT = "gh/ayutaz/piper-plus"
DEFAULT_WORKFLOW = "circleci-opt-in-pilot"
APP_WORKFLOW = "circleci-pr-merge-ref-pilot"
DEFAULT_JOB = "circleci-linux-script-pilot"
MERGE_VERIFY_STEP = "Verify exact GitHub PR merge ref"
SUCCESS = "success"


class VerificationError(RuntimeError):
    """A fail-closed API or result validation failure."""


def _require_uuid(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise VerificationError(f"{label} must be a UUID")
    try:
        return str(uuid.UUID(value))
    except ValueError as exc:
        raise VerificationError(f"{label} must be a UUID") from exc


@dataclass(frozen=True)
class CircleCIClient:
    base_url: str = DEFAULT_API_BASE
    timeout: float = 10.0
    max_pages: int = 5

    def _get_url(
        self,
        url: str,
        label: str,
        params: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        query = f"?{urlencode(params)}" if params else ""
        request = Request(
            f"{url}{query}",
            headers={"Accept": "application/json"},
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:  # noqa: S310
                payload = json.loads(response.read().decode("utf-8"))
        except (
            HTTPError,
            URLError,
            TimeoutError,
            UnicodeDecodeError,
            json.JSONDecodeError,
        ) as exc:
            raise VerificationError(f"CircleCI API GET failed for {label}: {exc}") from exc
        if not isinstance(payload, dict):
            raise VerificationError(f"CircleCI API returned a non-object for {label}")
        return payload

    def get(self, path: str, params: dict[str, str] | None = None) -> dict[str, Any]:
        return self._get_url(f"{self.base_url.rstrip('/')}{path}", path, params)

    def get_legacy_job(self, job_number: int) -> dict[str, Any]:
        """Read the public v1.1 job view for the fixed project only."""
        if isinstance(job_number, bool) or not isinstance(job_number, int) or job_number < 1:
            raise VerificationError("CircleCI job number is malformed")
        return self._get_url(
            f"{LEGACY_API_BASE}/project/github/ayutaz/piper-plus/{job_number}",
            f"legacy job {job_number}",
        )

    def list_items(self, path: str) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        page_token: str | None = None
        for _ in range(self.max_pages):
            payload = self.get(path, {"page-token": page_token} if page_token else None)
            page_items = payload.get("items")
            if not isinstance(page_items, list) or not all(
                isinstance(item, dict) for item in page_items
            ):
                raise VerificationError(f"CircleCI API returned invalid items for {path}")
            items.extend(page_items)
            page_token = payload.get("next_page_token")
            if not page_token:
                return items
            if not isinstance(page_token, str):
                raise VerificationError(f"CircleCI API returned an invalid page token for {path}")
        raise VerificationError(f"CircleCI API pagination exceeded {self.max_pages} pages for {path}")


def _one_named(items: list[dict[str, Any]], name: str, kind: str) -> dict[str, Any]:
    matches = [item for item in items if item.get("name") == name]
    if len(matches) != 1:
        raise VerificationError(f"expected exactly one {kind} named {name!r}, got {len(matches)}")
    return matches[0]


def verify_app_merge_proof(
    pipeline: dict[str, Any],
    compiled_config: str,
    *,
    expected_base_sha: str,
    expected_head_sha: str,
    expected_merge_sha: str,
    pr_number: int,
) -> None:
    """Validate App source identity and the compiled provider verification step."""
    trigger = pipeline.get("trigger_parameters")
    app = trigger.get("github_app") if isinstance(trigger, dict) else None
    git = trigger.get("git") if isinstance(trigger, dict) else None
    if not isinstance(app, dict) or not isinstance(git, dict):
        raise VerificationError("GitHub App trigger metadata is missing")
    app_sha = app.get("commit_sha")
    checkout_sha = git.get("checkout_sha")
    if not all(isinstance(value, str) and SHA_RE.fullmatch(value) for value in (app_sha, checkout_sha)):
        raise VerificationError("GitHub App trigger checkout SHA is malformed")
    if app_sha != checkout_sha or app_sha != expected_base_sha:
        raise VerificationError("GitHub App checkout SHA does not match expected protected base")
    if (
        app.get("owner") != TRUSTED_OWNER
        or app.get("repo_name") != TRUSTED_REPO
        or app.get("repo_url") != TRUSTED_REPO_URL
        or git.get("repo_owner") != TRUSTED_OWNER
        or git.get("repo_name") != TRUSTED_REPO
        or git.get("repo_url") != TRUSTED_REPO_URL
    ):
        raise VerificationError("GitHub App repository metadata is not the trusted repository")
    if app.get("full_ref") != "refs/heads/dev" or app.get("branch") != "dev":
        raise VerificationError("GitHub App pipeline is not from protected dev")
    for value in (expected_base_sha, expected_head_sha, expected_merge_sha):
        if not isinstance(value, str) or not SHA_RE.fullmatch(value):
            raise VerificationError("expected App PR SHA is malformed")
    if not isinstance(pr_number, int) or pr_number < 1:
        raise VerificationError("expected App PR number is malformed")
    expected_tokens = (
        "CIRCLE_PIPELINE_CONFIG_REF: refs/heads/dev",
        f"CIRCLE_PIPELINE_CONFIG_SHA: {expected_base_sha}",
        f"CIRCLE_PR_NUMBER: {pr_number}",
        f"CIRCLE_PR_EXPECTED_BASE_SHA: {expected_base_sha}",
        f"CIRCLE_PR_EXPECTED_HEAD_SHA: {expected_head_sha}",
        f"CIRCLE_PR_EXPECTED_MERGE_SHA: {expected_merge_sha}",
        f"name: {MERGE_VERIFY_STEP}",
        "scripts/verify_circleci_pr_merge_ref.py",
    )
    if not all(token in compiled_config for token in expected_tokens):
        raise VerificationError("compiled config lacks the expected PR merge-ref step")


def verify_provider_step(
    legacy_job: dict[str, Any],
    *,
    workflow: dict[str, Any],
    job: dict[str, Any],
) -> None:
    """Bind the public v1.1 step result to the v2 workflow and job IDs."""
    if legacy_job.get("status") != SUCCESS or legacy_job.get("branch") != "dev":
        raise VerificationError("legacy provider job is not a successful protected-dev job")
    job_number = job.get("job_number")
    if isinstance(job_number, bool) or not isinstance(job_number, int) or job_number < 1:
        raise VerificationError("v2 job number is malformed")
    if legacy_job.get("build_num") != job_number:
        raise VerificationError("legacy build number does not match the v2 job number")

    legacy_workflow = legacy_job.get("workflows")
    if not isinstance(legacy_workflow, dict):
        raise VerificationError("legacy provider workflow metadata is missing")
    for field, expected in (
        ("job_id", job.get("id")),
        ("job_name", job.get("name")),
        ("workflow_id", workflow.get("id")),
        ("workflow_name", workflow.get("name")),
    ):
        if legacy_workflow.get(field) != expected:
            raise VerificationError(f"legacy provider {field} does not match v2")

    steps = legacy_job.get("steps")
    if not isinstance(steps, list):
        raise VerificationError("legacy provider steps are missing")
    matching_steps = [step for step in steps if isinstance(step, dict) and step.get("name") == MERGE_VERIFY_STEP]
    if len(matching_steps) != 1:
        raise VerificationError("legacy provider merge-ref step is missing or ambiguous")
    actions = matching_steps[0].get("actions")
    if not isinstance(actions, list) or len(actions) != 1:
        raise VerificationError("legacy provider merge-ref action is missing or ambiguous")
    action = actions[0]
    if not isinstance(action, dict) or action.get("name") != MERGE_VERIFY_STEP:
        raise VerificationError("legacy provider merge-ref action name does not match")
    if action.get("status") != SUCCESS or action.get("exit_code") != 0:
        raise VerificationError("legacy provider merge-ref step did not succeed")


def verify_pipeline(
    client: CircleCIClient,
    *,
    project_slug: str,
    pipeline_id: str,
    expected_revision: str,
    expected_config_sha256: str,
    workflow_name: str = DEFAULT_WORKFLOW,
    job_name: str = DEFAULT_JOB,
    expected_base_sha: str | None = None,
    expected_head_sha: str | None = None,
    expected_merge_sha: str | None = None,
    pr_number: int | None = None,
) -> dict[str, Any]:
    """Return a compact success summary or raise on mismatch/ambiguity."""
    pipeline_id = _require_uuid(pipeline_id, "pipeline id")
    if not SHA_RE.fullmatch(expected_revision):
        raise VerificationError("expected revision must be a 40-character commit SHA")
    if not SHA256_RE.fullmatch(expected_config_sha256):
        raise VerificationError("expected config SHA must be a 64-character hex digest")
    pipeline = client.get(f"/pipeline/{pipeline_id}")
    if _require_uuid(pipeline.get("id"), "pipeline response id") != pipeline_id:
        raise VerificationError("pipeline response id does not match requested pipeline")
    if pipeline.get("project_slug") != project_slug:
        raise VerificationError("pipeline project_slug does not match the trusted project")
    if not isinstance(pipeline.get("state"), str):
        raise VerificationError("pipeline state is missing or malformed")
    if pipeline.get("state") in {"error", "errored", "failed", "canceled", "cancelled"}:
        raise VerificationError(f"pipeline state is not acceptable: {pipeline['state']!r}")
    if pipeline.get("errors"):
        raise VerificationError("pipeline response contains errors")
    vcs = pipeline.get("vcs")
    app_trigger = pipeline.get("trigger_parameters", {}).get("github_app") if isinstance(pipeline.get("trigger_parameters"), dict) else None
    if isinstance(vcs, dict):
        pipeline_revision = vcs.get("revision")
    elif isinstance(app_trigger, dict):
        git_trigger = pipeline["trigger_parameters"].get("git")
        if not isinstance(git_trigger, dict):
            raise VerificationError("GitHub App git trigger metadata is missing")
        pipeline_revision = app_trigger.get("commit_sha")
        if pipeline_revision != git_trigger.get("checkout_sha"):
            raise VerificationError("GitHub App commit and checkout SHA differ")
    else:
        raise VerificationError("pipeline has neither VCS nor GitHub App revision metadata")
    if pipeline_revision != expected_revision:
        raise VerificationError("pipeline revision does not match expected revision")
    config = client.get(f"/pipeline/{pipeline_id}/config")
    source = config.get("source")
    if not isinstance(source, str):
        raise VerificationError("pipeline config source is missing or not text")
    config_sha256 = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if config_sha256 != expected_config_sha256.lower():
        raise VerificationError("pipeline config source hash does not match approved config")
    compiled = config.get("compiled")
    if not isinstance(compiled, str):
        raise VerificationError("pipeline compiled config is missing or not text")

    workflows = client.list_items(f"/pipeline/{pipeline_id}/workflow")
    workflow = _one_named(workflows, workflow_name, "workflow")
    workflow_id = _require_uuid(workflow.get("id"), "workflow id")
    if workflow.get("pipeline_id") != pipeline_id:
        raise VerificationError("workflow pipeline_id does not match the requested pipeline")
    if workflow.get("project_slug") != project_slug:
        raise VerificationError("workflow project_slug does not match the trusted project")
    if workflow.get("status") != SUCCESS:
        raise VerificationError(f"workflow status is not success: {workflow.get('status')!r}")

    jobs = client.list_items(f"/workflow/{workflow_id}/job")
    job = _one_named(jobs, job_name, "job")
    job_id = _require_uuid(job.get("id"), "job id")
    if job.get("project_slug") != project_slug:
        raise VerificationError("job project_slug does not match the trusted project")
    if job.get("status") != SUCCESS:
        raise VerificationError(f"job status is not success: {job.get('status')!r}")
    if job.get("type") != "build":
        raise VerificationError(f"job type is not build: {job.get('type')!r}")
    job_number = job.get("job_number")
    if isinstance(job_number, bool) or not isinstance(job_number, int) or job_number < 1:
        raise VerificationError("v2 job number is malformed")
    provider_step_verified = False
    if isinstance(app_trigger, dict):
        if None in (expected_base_sha, expected_head_sha, expected_merge_sha, pr_number):
            raise VerificationError("GitHub App PR merge proof arguments are required")
        verify_app_merge_proof(
            pipeline,
            compiled,
            expected_base_sha=expected_base_sha,
            expected_head_sha=expected_head_sha,
            expected_merge_sha=expected_merge_sha,
            pr_number=pr_number,
        )
        get_legacy_job = getattr(client, "get_legacy_job", None)
        if not callable(get_legacy_job):
            raise VerificationError("legacy provider job lookup is unavailable")
        verify_provider_step(
            get_legacy_job(job_number),
            workflow=workflow,
            job=job,
        )
        provider_step_verified = True

    return {
        "project_slug": project_slug,
        "pipeline_id": pipeline_id,
        "pipeline_number": pipeline.get("number"),
        "revision": pipeline_revision,
        "provenance_mode": "github_app" if isinstance(app_trigger, dict) else "legacy_vcs",
        "config_sha256": config_sha256,
        "workflow_id": workflow_id,
        "workflow": workflow_name,
        "workflow_status": workflow["status"],
        "workflow_created_at": workflow.get("created_at"),
        "workflow_stopped_at": workflow.get("stopped_at"),
        "job_id": job_id,
        "job_number": job_number,
        "job": job_name,
        "job_status": job["status"],
        "config_ref": "refs/heads/dev" if isinstance(app_trigger, dict) else None,
        "config_sha": expected_base_sha if isinstance(app_trigger, dict) else None,
        "provider_step_verified": provider_step_verified,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline-id", required=True)
    parser.add_argument("--expected-revision", required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--expected-base-sha")
    parser.add_argument("--expected-head-sha")
    parser.add_argument("--expected-merge-sha")
    parser.add_argument("--pr-number", type=int)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--max-pages", type=int, default=5)
    args = parser.parse_args(argv)
    if args.timeout <= 0 or args.max_pages < 1:
        parser.error("--timeout must be positive and --max-pages must be at least one")
    try:
        app_mode = any(
            value is not None
            for value in (
                args.expected_base_sha,
                args.expected_head_sha,
                args.expected_merge_sha,
                args.pr_number,
            )
        )
        summary = verify_pipeline(
            CircleCIClient(DEFAULT_API_BASE, args.timeout, args.max_pages),
            project_slug=DEFAULT_PROJECT,
            pipeline_id=args.pipeline_id,
            expected_revision=args.expected_revision,
            expected_config_sha256=args.expected_config_sha256,
            workflow_name=APP_WORKFLOW if app_mode else DEFAULT_WORKFLOW,
            job_name=DEFAULT_JOB,
            expected_base_sha=args.expected_base_sha,
            expected_head_sha=args.expected_head_sha,
            expected_merge_sha=args.expected_merge_sha,
            pr_number=args.pr_number,
        )
    except VerificationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
