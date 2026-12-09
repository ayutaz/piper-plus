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
import os
import re
import sys
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
DEFAULT_API_BASE = "https://circleci.com/api/v2"
DEFAULT_PROJECT = "gh/ayutaz/piper-plus"
DEFAULT_WORKFLOW = "circleci-opt-in-pilot"
DEFAULT_JOB = "circleci-linux-script-pilot"
SUCCESS = "success"


class VerificationError(RuntimeError):
    """A fail-closed API or result validation failure."""


@dataclass(frozen=True)
class CircleCIClient:
    base_url: str = DEFAULT_API_BASE
    timeout: float = 10.0
    max_pages: int = 5

    def get(self, path: str, params: dict[str, str] | None = None) -> dict[str, Any]:
        query = f"?{urlencode(params)}" if params else ""
        headers = {"Accept": "application/json"}
        if token := os.environ.get("CIRCLE_TOKEN"):
            headers["Authorization"] = f"Bearer {token}"
        request = Request(f"{self.base_url.rstrip('/')}{path}{query}", headers=headers)
        try:
            with urlopen(request, timeout=self.timeout) as response:  # noqa: S310
                payload = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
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
    if not SHA_RE.fullmatch(expected_revision):
        raise VerificationError("expected revision must be a 40-character commit SHA")
    pipeline = client.get(f"/pipeline/{pipeline_id}")
    if pipeline.get("project_slug") != project_slug:
        raise VerificationError("pipeline project_slug does not match the trusted project")
    vcs = pipeline.get("vcs")
    if not isinstance(vcs, dict) or vcs.get("revision") != expected_revision:
        raise VerificationError("pipeline vcs.revision does not match expected revision")
    config = client.get(f"/pipeline/{pipeline_id}/config")
    source = config.get("source")
    if not isinstance(source, str):
        raise VerificationError("pipeline config source is missing or not text")
    config_sha256 = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if config_sha256 != expected_config_sha256:
        raise VerificationError("pipeline config source hash does not match approved config")

    workflows = client.list_items(f"/pipeline/{pipeline_id}/workflow")
    workflow = _one_named(workflows, workflow_name, "workflow")
    if workflow.get("pipeline_id") != pipeline_id:
        raise VerificationError("workflow pipeline_id does not match the requested pipeline")
    if workflow.get("project_slug") != project_slug:
        raise VerificationError("workflow project_slug does not match the trusted project")
    if workflow.get("status") != SUCCESS:
        raise VerificationError(f"workflow status is not success: {workflow.get('status')!r}")

    jobs = client.list_items(f"/workflow/{workflow['id']}/job")
    job = _one_named(jobs, job_name, "job")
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
        "workflow_id": workflow["id"],
        "workflow": workflow_name,
        "workflow_status": workflow["status"],
        "job_id": job["id"],
        "job": job_name,
        "job_status": job["status"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline-id", required=True)
    parser.add_argument("--expected-revision", required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--project-slug", default=DEFAULT_PROJECT)
    parser.add_argument("--workflow-name", default=DEFAULT_WORKFLOW)
    parser.add_argument("--job-name", default=DEFAULT_JOB)
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--max-pages", type=int, default=5)
    args = parser.parse_args(argv)
    if args.timeout <= 0 or args.max_pages < 1:
        parser.error("--timeout must be positive and --max-pages must be at least one")
    try:
        summary = verify_pipeline(
            CircleCIClient(args.api_base, args.timeout, args.max_pages),
            project_slug=args.project_slug,
            pipeline_id=args.pipeline_id,
            expected_revision=args.expected_revision,
            expected_config_sha256=args.expected_config_sha256,
            workflow_name=args.workflow_name,
            job_name=args.job_name,
        )
    except VerificationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
