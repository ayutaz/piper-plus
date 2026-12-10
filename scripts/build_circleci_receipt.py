#!/usr/bin/env python3
"""Collect a typed, read-only CircleCI receipt for the phase-one policy.

The production entrypoint is ``collect_receipt``. It reuses the existing
fixed-origin, fail-closed API verifier and only adds genuine per-job test
results. There is no CLI that accepts caller-asserted success JSON; the
phase-one simulator remains the explicitly simulation-only JSON path.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote

from scripts.verify_circleci_shadow_api import (
    APP_WORKFLOW,
    DEFAULT_JOB,
    DEFAULT_PROJECT,
    CircleCIClient,
    VerificationError,
    verify_pipeline,
)


PROJECT = "ayutaz/piper-plus"
BASE_REF = "dev"
PROJECT_SLUG = DEFAULT_PROJECT
WORKFLOW_NAME = APP_WORKFLOW
JOB_NAME = DEFAULT_JOB
SUCCESS = "success"
ALLOWED_TEST_RESULTS = {"success", "skipped"}
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ReceiptError(ValueError):
    """An API result or trusted PR tuple is incomplete or mismatched."""


def _sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or not SHA_RE.fullmatch(value):
        raise ReceiptError(f"{label} is missing or malformed")
    return value


def _timestamp(value: Any, label: str) -> datetime:
    if not isinstance(value, str):
        raise ReceiptError(f"{label} timestamp is missing")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ReceiptError(f"{label} timestamp is malformed") from exc
    if parsed.tzinfo is None:
        raise ReceiptError(f"{label} timestamp has no timezone")
    return parsed.astimezone(UTC)


@dataclass(frozen=True)
class GitHubPRContext:
    """The exact tuple obtained from an authenticated GitHub PR API read."""

    project: str
    pr_number: int
    state: str
    base_ref: str
    base_sha: str
    head_repo: str
    head_sha: str
    merge_sha: str

    @classmethod
    def from_api_payload(cls, payload: dict[str, Any]) -> GitHubPRContext:
        if not isinstance(payload, dict):
            raise ReceiptError("GitHub PR response is not an object")
        base = payload.get("base")
        head = payload.get("head")
        if not isinstance(base, dict) or not isinstance(head, dict):
            raise ReceiptError("GitHub PR base/head metadata is missing")
        base_repo = base.get("repo")
        head_repo = head.get("repo")
        if not isinstance(base_repo, dict) or not isinstance(head_repo, dict):
            raise ReceiptError("GitHub PR repository metadata is missing")
        if (
            base_repo.get("full_name") != PROJECT
            or head_repo.get("full_name") != PROJECT
        ):
            raise ReceiptError("GitHub PR is not the trusted same-repository project")
        if payload.get("state") != "open" or payload.get("merged") is not False:
            raise ReceiptError("GitHub PR is closed, merged, or not an open PR")
        number = payload.get("number")
        if type(number) is not int or number < 1:
            raise ReceiptError("GitHub PR number is missing or malformed")
        if base.get("ref") != BASE_REF:
            raise ReceiptError("GitHub PR base ref is not protected dev")
        return cls(
            project=PROJECT,
            pr_number=number,
            state="open",
            base_ref=BASE_REF,
            base_sha=_sha(base.get("sha"), "GitHub base"),
            head_repo=PROJECT,
            head_sha=_sha(head.get("sha"), "GitHub head"),
            merge_sha=_sha(payload.get("merge_commit_sha"), "GitHub merge"),
        )

    def as_expected(self) -> dict[str, Any]:
        return {
            "project": self.project,
            "head_repo": self.head_repo,
            "pr_number": self.pr_number,
            "base_ref": self.base_ref,
            "base_sha": self.base_sha,
            "head_sha": self.head_sha,
            "merge_sha": self.merge_sha,
        }


@dataclass(frozen=True)
class TestSummary:
    total: int
    passed: int
    skipped: int
    failed: int

    @classmethod
    def from_pages(cls, pages: list[dict[str, Any]], *, max_pages: int) -> TestSummary:
        if not pages or len(pages) > max_pages:
            raise ReceiptError(
                "CircleCI test-result pagination is missing or unbounded"
            )
        tests: list[dict[str, Any]] = []
        for index, page in enumerate(pages):
            if not isinstance(page, dict) or page.get("message"):
                raise ReceiptError("CircleCI test-result page is malformed or errored")
            items = page.get("items")
            if not isinstance(items, list) or not all(
                isinstance(item, dict) for item in items
            ):
                raise ReceiptError("CircleCI test-result items are malformed")
            tests.extend(items)
            token = page.get("next_page_token")
            if index + 1 < len(pages) and not isinstance(token, str):
                raise ReceiptError("CircleCI test-result pagination token is missing")
            if index + 1 == len(pages) and token:
                raise ReceiptError("CircleCI test-result pagination is incomplete")
        if not tests:
            raise ReceiptError("CircleCI test-result JUnit scope is empty")
        counts = dict.fromkeys(ALLOWED_TEST_RESULTS, 0)
        for item in tests:
            result = item.get("result")
            if result not in ALLOWED_TEST_RESULTS:
                raise ReceiptError(
                    "CircleCI test-result contains a failure or unknown result"
                )
            counts[result] += 1
        summary = cls(len(tests), counts["success"], counts["skipped"], 0)
        if summary.passed <= 0:
            raise ReceiptError("CircleCI test-result scope has no passing tests")
        return summary


@dataclass(frozen=True)
class CircleCIReceipt:
    github: GitHubPRContext
    pipeline_id: str
    pipeline_number: int
    config_ref: str
    config_sha: str
    config_source_sha256: str
    revision: str
    workflow_id: str
    workflow: str
    job_id: str
    job_number: int
    job: str
    created_at: str
    completed_at: str
    tests: TestSummary

    def as_policy_evidence(self) -> dict[str, Any]:
        return {
            **self.github.as_expected(),
            "provider": "github_app",
            "workflow": self.workflow,
            "job": self.job,
            "status": SUCCESS,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "tests": asdict(self.tests),
            "pipeline_id": self.pipeline_id,
            "pipeline_number": self.pipeline_number,
            "config_ref": self.config_ref,
            "config_sha": self.config_sha,
            "config_source_sha256": self.config_source_sha256,
            "revision": self.revision,
            "workflow_id": self.workflow_id,
            "job_id": self.job_id,
            "job_number": self.job_number,
            "provider_step_verified": True,
        }


def _validate_github_context(github: GitHubPRContext) -> None:
    if not isinstance(github, GitHubPRContext):
        raise ReceiptError("GitHub PR context is missing")
    if (
        github.project != PROJECT
        or github.head_repo != PROJECT
        or github.state != "open"
        or github.base_ref != BASE_REF
        or type(github.pr_number) is not int
        or github.pr_number < 1
    ):
        raise ReceiptError("GitHub PR context is not a current trusted PR")
    _sha(github.base_sha, "GitHub base")
    _sha(github.head_sha, "GitHub head")
    _sha(github.merge_sha, "GitHub merge")


def _test_pages(
    client: CircleCIClient, job_number: int, *, max_pages: int
) -> list[dict[str, Any]]:
    pages: list[dict[str, Any]] = []
    token: str | None = None
    path = f"/project/{quote(DEFAULT_PROJECT, safe='')}/{job_number}/tests"
    for _ in range(max_pages):
        page = client.get(path, {"page-token": token} if token else None)
        items = page.get("items")
        if not isinstance(items, list) or not all(
            isinstance(item, dict) for item in items
        ):
            raise ReceiptError("CircleCI test-result items are malformed")
        pages.append(page)
        token = page.get("next_page_token")
        if not token:
            return pages
        if not isinstance(token, str):
            raise ReceiptError("CircleCI test-result pagination token is malformed")
    raise ReceiptError("CircleCI test-result pagination exceeded the configured bound")


def build_receipt(
    *,
    verification: dict[str, Any],
    github: GitHubPRContext,
    approved_config_source_sha256: str,
    test_pages: list[dict[str, Any]],
    max_test_pages: int = 5,
) -> CircleCIReceipt:
    """Adapt an existing verifier result plus genuine test API pages."""
    _validate_github_context(github)
    if not isinstance(verification, dict):
        raise ReceiptError("CircleCI verification result is missing")
    if (
        verification.get("provenance_mode") != "github_app"
        or verification.get("provider_step_verified") is not True
    ):
        raise ReceiptError(
            "CircleCI verification is not an authenticated App/provider result"
        )
    if (
        verification.get("project_slug") != PROJECT_SLUG
        or verification.get("workflow") != WORKFLOW_NAME
        or verification.get("workflow_status") != SUCCESS
    ):
        raise ReceiptError("CircleCI verification identity is not trusted")
    if verification.get("job") != JOB_NAME or verification.get("job_status") != SUCCESS:
        raise ReceiptError("CircleCI verification job is not successful")
    if not isinstance(approved_config_source_sha256, str) or not SHA256_RE.fullmatch(
        approved_config_source_sha256.lower()
    ):
        raise ReceiptError("approved config source SHA-256 is malformed")
    if verification.get("config_sha256") != approved_config_source_sha256.lower():
        raise ReceiptError("CircleCI verification config hash is not approved")
    if (
        verification.get("revision") != github.base_sha
        or verification.get("config_ref") != "refs/heads/dev"
        or verification.get("config_sha") != github.base_sha
    ):
        raise ReceiptError(
            "CircleCI verification config identity does not match the PR base"
        )
    pipeline_id = verification.get("pipeline_id")
    workflow_id = verification.get("workflow_id")
    job_id = verification.get("job_id")
    for value, label in (
        (pipeline_id, "pipeline"),
        (workflow_id, "workflow"),
        (job_id, "job"),
    ):
        if not isinstance(value, str) or not value:
            raise ReceiptError(f"CircleCI verification {label} id is missing")
    job_number = verification.get("job_number")
    pipeline_number = verification.get("pipeline_number")
    if (
        type(job_number) is not int
        or job_number < 1
        or type(pipeline_number) is not int
        or pipeline_number < 1
    ):
        raise ReceiptError("CircleCI verification numbers are malformed")
    created_at = verification.get("workflow_created_at")
    completed_at = verification.get("workflow_stopped_at")
    created = _timestamp(created_at, "CircleCI workflow creation")
    completed = _timestamp(completed_at, "CircleCI workflow completion")
    if created > completed:
        raise ReceiptError("CircleCI workflow timing is invalid")
    tests = TestSummary.from_pages(test_pages, max_pages=max_test_pages)
    return CircleCIReceipt(
        github=github,
        pipeline_id=pipeline_id,
        pipeline_number=pipeline_number,
        config_ref="refs/heads/dev",
        config_sha=github.base_sha,
        config_source_sha256=verification["config_sha256"],
        revision=verification["revision"],
        workflow_id=workflow_id,
        workflow=WORKFLOW_NAME,
        job_id=job_id,
        job_number=job_number,
        job=JOB_NAME,
        created_at=created_at,
        completed_at=completed_at,
        tests=tests,
    )


def collect_receipt(
    pipeline_id: str,
    github: GitHubPRContext,
    approved_config_source_sha256: str,
    *,
    client: CircleCIClient | None = None,
    max_test_pages: int = 5,
) -> CircleCIReceipt:
    """Collect a receipt from fixed public API endpoints; never accept raw success input."""
    _validate_github_context(github)
    client = client or CircleCIClient(max_pages=max_test_pages)
    try:
        verification = verify_pipeline(
            client,
            project_slug=DEFAULT_PROJECT,
            pipeline_id=pipeline_id,
            expected_revision=github.base_sha,
            expected_config_sha256=approved_config_source_sha256,
            workflow_name=WORKFLOW_NAME,
            job_name=JOB_NAME,
            expected_base_sha=github.base_sha,
            expected_head_sha=github.head_sha,
            expected_merge_sha=github.merge_sha,
            pr_number=github.pr_number,
        )
    except VerificationError as exc:
        raise ReceiptError("CircleCI provider verification failed") from exc
    pages = _test_pages(client, verification["job_number"], max_pages=max_test_pages)
    return build_receipt(
        verification=verification,
        github=github,
        approved_config_source_sha256=approved_config_source_sha256,
        test_pages=pages,
        max_test_pages=max_test_pages,
    )
