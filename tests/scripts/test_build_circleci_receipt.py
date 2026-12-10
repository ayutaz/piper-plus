"""Trusted CircleCI receipt adapter contracts."""

from __future__ import annotations

import pytest

import scripts.build_circleci_receipt as receipt_module
from scripts.build_circleci_receipt import (
    BASE_REF,
    JOB_NAME,
    PROJECT,
    PROJECT_SLUG,
    WORKFLOW_NAME,
    CircleCIReceipt,
    CircleCIClient,
    GitHubPRContext,
    ReceiptError,
    TestSummary,
    build_receipt,
    collect_receipt,
)


PIPELINE = "1a6dfaa0-6e92-459f-9f05-aba61b0b2049"
WORKFLOW_ID = "fe58414b-5b80-4b31-8408-aeb8eeee231b"
JOB_ID = "696e1087-4d53-437a-bab7-e862b1934d20"
BASE_SHA = "5a83ca2f8738f14e1b6e9c0a6f2f08637c31a822"
HEAD_SHA = "ba5fba3d359c262af8326c755bd70e24af802a1b"
MERGE_SHA = "d19c9fb1149ba148dc503fb96ceea86ecbc3e305"
CONFIG_SHA = "569ad3daecd57a2b0b07cee30f46614bf25182de7b731fd56ecd684efaf646fd"


def _github_payload(**overrides):
    payload = {
        "number": 1154,
        "state": "open",
        "merged": False,
        "merge_commit_sha": MERGE_SHA,
        "base": {"ref": BASE_REF, "sha": BASE_SHA, "repo": {"full_name": PROJECT}},
        "head": {
            "ref": "fix/hf-space-version-floors-1135",
            "sha": HEAD_SHA,
            "repo": {"full_name": PROJECT},
        },
    }
    payload.update(overrides)
    return payload


def _context():
    return GitHubPRContext.from_api_payload(_github_payload())


def _verification(**overrides):
    result = {
        "project_slug": PROJECT_SLUG,
        "pipeline_id": PIPELINE,
        "pipeline_number": 11,
        "revision": BASE_SHA,
        "config_sha256": CONFIG_SHA,
        "workflow_id": WORKFLOW_ID,
        "workflow": WORKFLOW_NAME,
        "workflow_status": "success",
        "workflow_created_at": "2026-12-09T06:26:06.842Z",
        "workflow_stopped_at": "2026-12-09T06:28:57.534Z",
        "job_id": JOB_ID,
        "job_number": 4,
        "job": JOB_NAME,
        "job_status": "success",
        "config_ref": "refs/heads/dev",
        "config_sha": BASE_SHA,
        "provenance_mode": "github_app",
        "provider_step_verified": True,
    }
    result.update(overrides)
    return result


def _pages():
    return [
        {
            "items": [
                {"classname": "tests.one", "name": "test_one", "result": "success"},
                {"classname": "tests.two", "name": "test_two", "result": "skipped"},
            ],
            "next_page_token": None,
        }
    ]


def test_build_receipt_binds_ids_and_genuine_test_scope():
    receipt = build_receipt(
        verification=_verification(),
        github=_context(),
        approved_config_source_sha256=CONFIG_SHA,
        test_pages=_pages(),
    )
    assert isinstance(receipt, CircleCIReceipt)
    evidence = receipt.as_policy_evidence()
    assert evidence["pipeline_id"] == PIPELINE
    assert evidence["workflow_id"] == WORKFLOW_ID
    assert evidence["job_id"] == JOB_ID
    assert evidence["tests"] == {"total": 2, "passed": 1, "skipped": 1, "failed": 0}
    assert evidence["provider_step_verified"] is True


def test_current_closed_merged_pr_is_rejected_for_replay():
    with pytest.raises(ReceiptError, match="closed, merged"):
        GitHubPRContext.from_api_payload(_github_payload(state="closed", merged=True))


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({"project_slug": "gh/other/repo"}, "identity"),
        ({"provider_step_verified": False}, "authenticated"),
        ({"job_status": "failed"}, "successful"),
    ],
)
def test_invalid_verification_never_produces_receipt(overrides, expected):
    with pytest.raises(ReceiptError, match=expected):
        build_receipt(
            verification=_verification(**overrides),
            github=_context(),
            approved_config_source_sha256=CONFIG_SHA,
            test_pages=_pages(),
        )


def test_config_hash_and_timing_are_required():
    with pytest.raises(ReceiptError, match="config hash"):
        build_receipt(
            verification=_verification(config_sha256="0" * 64),
            github=_context(),
            approved_config_source_sha256=CONFIG_SHA,
            test_pages=_pages(),
        )
    with pytest.raises(ReceiptError, match="timing"):
        build_receipt(
            verification=_verification(
                workflow_created_at="2026-12-09T07:00:00Z",
                workflow_stopped_at="2026-12-09T06:00:00Z",
            ),
            github=_context(),
            approved_config_source_sha256=CONFIG_SHA,
            test_pages=_pages(),
        )


@pytest.mark.parametrize(
    "pages,expected",
    [
        ([{"items": [], "next_page_token": None}], "JUnit scope is empty"),
        ([{"items": [{"result": "failure"}], "next_page_token": None}], "failure or unknown"),
        ([{"items": [{"result": "success"}], "next_page_token": "next"}], "pagination is incomplete"),
    ],
)
def test_invalid_or_incomplete_test_results_never_produce_success(pages, expected):
    with pytest.raises(ReceiptError, match=expected):
        build_receipt(
            verification=_verification(),
            github=_context(),
            approved_config_source_sha256=CONFIG_SHA,
            test_pages=pages,
        )


def test_bounded_test_summary_rejects_excess_pages():
    pages = [{"items": [{"result": "success"}], "next_page_token": "next"}] * 2
    with pytest.raises(ReceiptError, match="unbounded"):
        TestSummary.from_pages(pages, max_pages=1)


class _FakeClient:
    max_pages = 2

    def get(self, path, params=None):
        assert path == "/project/gh%2Fayutaz%2Fpiper-plus/4/tests"
        assert params is None
        return _pages()[0]


def test_collect_receipt_uses_verifier_and_bounded_test_endpoint(monkeypatch):
    monkeypatch.setattr(receipt_module, "verify_pipeline", lambda *args, **kwargs: _verification())
    receipt = collect_receipt(
        PIPELINE,
        _context(),
        CONFIG_SHA,
        client=_FakeClient(),
        max_test_pages=2,
    )
    assert receipt.tests.total == 2


def test_fixed_client_has_bounded_default_and_no_credentials():
    client = CircleCIClient()
    assert client.timeout == 10.0
    assert client.max_pages == 5
    assert client.base_url == "https://circleci.com/api/v2"
