"""Phase-1 CircleCI routing policy is default-off and fail-closed."""

from __future__ import annotations

from datetime import datetime, timezone

from scripts.decide_circleci_cutover import decide_route


NOW = datetime(2026, 12, 9, 7, 0, tzinfo=timezone.utc)
EXPECTED = {
    "project": "ayutaz/piper-plus",
    "head_repo": "ayutaz/piper-plus",
    "pr_number": 1154,
    "base_ref": "dev",
    "base_sha": "a" * 40,
    "head_sha": "b" * 40,
    "merge_sha": "c" * 40,
}


def _evidence(**overrides):
    evidence = {
        "provider": "github_app",
        "project": "ayutaz/piper-plus",
        "head_repo": "ayutaz/piper-plus",
        "pr_number": 1154,
        "base_ref": "dev",
        "base_sha": "a" * 40,
        "head_sha": "b" * 40,
        "merge_sha": "c" * 40,
        "workflow": "circleci-pr-merge-ref-pilot",
        "job": "circleci-linux-script-pilot",
        "status": "success",
        "created_at": "2026-12-09T06:59:00Z",
        "completed_at": "2026-12-09T06:59:30Z",
        "tests": {"total": 10, "passed": 8, "skipped": 2, "failed": 0},
    }
    evidence.update(overrides)
    return evidence


def test_default_off_always_uses_github_fallback():
    result = decide_route(_evidence(), EXPECTED, now=NOW)
    assert result["provider"] == "github-actions"
    assert result["evidence_consistent"] is False
    assert "disabled" in result["reason"]


def test_exact_fresh_success_can_select_circleci_without_starting_a_job():
    result = decide_route(_evidence(), EXPECTED, enabled=True, now=NOW)
    assert result["provider"] == "circleci"
    assert result["evidence_consistent"] is True
    assert result["route"] == "circleci_verified_exact_result"
    assert result["tests"] == {"total": 10, "passed": 8, "skipped": 2, "failed": 0}


def test_missing_failing_stale_and_identity_mismatch_fallback():
    cases = [
        (None, "missing"),
        (_evidence(status="pending"), "not successful"),
        (_evidence(completed_at="2026-12-09T06:00:00Z"), "stale"),
        (_evidence(head_sha="d" * 40), "identity mismatch"),
        (_evidence(provider="github_oauth"), "provider"),
        (_evidence(head_repo="fork-owner/piper-plus"), "same-repository"),
        (_evidence(project="other/repo"), "project mismatch"),
    ]
    for evidence, reason in cases:
        result = decide_route(evidence, EXPECTED, enabled=True, now=NOW)
        assert result["provider"] == "github-actions"
        assert result["evidence_consistent"] is False
        assert reason in result["reason"]


def test_authenticated_failure_blocks_instead_of_falling_back_as_success():
    result = decide_route(_evidence(status="failed"), EXPECTED, enabled=True, now=NOW)
    assert result["provider"] == "blocked"
    assert result["route"] == "blocked_genuine_circleci_failure"
    assert result["fallback_job"] is None
    assert "failed" in result["reason"]


def test_authenticated_nonzero_test_count_blocks():
    result = decide_route(
        _evidence(tests={"total": 10, "passed": 9, "skipped": 0, "failed": 1}),
        EXPECTED,
        enabled=True,
        now=NOW,
    )
    assert result["provider"] == "blocked"
    assert "contains failures" in result["reason"]


def test_empty_success_scope_falls_back():
    result = decide_route(
        _evidence(tests={"total": 0, "passed": 0, "skipped": 0, "failed": 0}),
        EXPECTED,
        enabled=True,
        now=NOW,
    )
    assert result["provider"] == "github-actions"
    assert "no executed" in result["reason"]


def test_expected_context_missing_falls_back_even_with_successful_evidence():
    result = decide_route(_evidence(), {"project": "ayutaz/piper-plus"}, enabled=True, now=NOW)
    assert result["provider"] == "github-actions"
    assert result["evidence_consistent"] is False
