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
DEFAULT_PROJECT = "gh/ayutaz/piper-plus"
DEFAULT_WORKFLOW = "circleci-opt-in-pilot"
DEFAULT_JOB = "circleci-linux-script-pilot"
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

    def get(self, path: str, params: dict[str, str] | None = None) -> dict[str, Any]:
        query = f"?{urlencode(params)}" if params else ""
        request = Request(
            f"{self.base_url.rstrip('/')}{path}{query}",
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
            raise VerificationError(f"CircleCI API GET failed for {path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise VerificationError(f"CircleCI API returned a non-object for {path}")
        return payload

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


def verify_pipeline(
    client: CircleCIClient,
    *,
    project_slug: str,
    pipeline_id: str,
    expected_revision: str,
    expected_config_sha256: str,
    workflow_name: str = DEFAULT_WORKFLOW,
    job_name: str = DEFAULT_JOB,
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
    if not isinstance(vcs, dict) or vcs.get("revision") != expected_revision:
        raise VerificationError("pipeline vcs.revision does not match expected revision")
    config = client.get(f"/pipeline/{pipeline_id}/config")
    source = config.get("source")
    if not isinstance(source, str):
        raise VerificationError("pipeline config source is missing or not text")
    config_sha256 = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if config_sha256 != expected_config_sha256.lower():
        raise VerificationError("pipeline config source hash does not match approved config")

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

    return {
        "project_slug": project_slug,
        "pipeline_id": pipeline_id,
        "pipeline_number": pipeline.get("number"),
        "revision": vcs["revision"],
        "config_sha256": config_sha256,
        "workflow_id": workflow_id,
        "workflow": workflow_name,
        "workflow_status": workflow["status"],
        "job_id": job_id,
        "job": job_name,
        "job_status": job["status"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline-id", required=True)
    parser.add_argument("--expected-revision", required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--max-pages", type=int, default=5)
    args = parser.parse_args(argv)
    if args.timeout <= 0 or args.max_pages < 1:
        parser.error("--timeout must be positive and --max-pages must be at least one")
    try:
        summary = verify_pipeline(
            CircleCIClient(DEFAULT_API_BASE, args.timeout, args.max_pages),
            project_slug=DEFAULT_PROJECT,
            pipeline_id=args.pipeline_id,
            expected_revision=args.expected_revision,
            expected_config_sha256=args.expected_config_sha256,
            workflow_name=DEFAULT_WORKFLOW,
            job_name=DEFAULT_JOB,
        )
    except VerificationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
