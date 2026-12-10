"""Contract tests for the opt-in CircleCI shadow provenance verifier."""

from __future__ import annotations

import scripts.check_circleci_shadow as verifier


HEAD_SHA = "1" * 40
MERGE_SHA = "2" * 40


def _evidence(**overrides: object) -> dict:
    evidence = {
        "event": "pull_request",
        "project": "ayutaz/piper-plus",
        "base_branch": "dev",
        "head_repo": "ayutaz/piper-plus",
        "head_sha": HEAD_SHA,
        "merge_sha": MERGE_SHA,
    }
    evidence.update(overrides)
    return evidence


def test_accepts_same_repository_dev_pr_merge_ref() -> None:
    assert (
        verifier.verify_shadow_evidence(
            _evidence(),
            actual_sha=MERGE_SHA,
            project="ayutaz/piper-plus",
            job_name="circleci-linux-script-pilot",
        )
        == []
    )


def test_rejects_missing_evidence_fail_closed() -> None:
    errors = verifier.verify_shadow_evidence(
        {},
        actual_sha=MERGE_SHA,
        project="ayutaz/piper-plus",
        job_name="circleci-linux-script-pilot",
    )
    assert any("missing required" in error for error in errors)


def test_rejects_head_checkout_instead_of_merge_ref() -> None:
    errors = verifier.verify_shadow_evidence(
        _evidence(),
        actual_sha=HEAD_SHA,
        project="ayutaz/piper-plus",
        job_name="circleci-linux-script-pilot",
    )
    assert any("does not match" in error for error in errors)


def test_rejects_fork_and_non_allowlisted_job() -> None:
    errors = verifier.verify_shadow_evidence(
        _evidence(head_repo="someone/fork"),
        actual_sha=MERGE_SHA,
        project="someone/fork",
        job_name="other-job",
    )
    assert any("fork PRs" in error for error in errors)
    assert any("single allowlisted" in error for error in errors)


def test_rejects_wrong_base_or_malformed_sha() -> None:
    errors = verifier.verify_shadow_evidence(
        _evidence(base_branch="main", head_sha="bad"),
        actual_sha=MERGE_SHA,
        project="ayutaz/piper-plus",
        job_name="circleci-linux-script-pilot",
    )
    assert any("base branch" in error for error in errors)
    assert any("malformed" in error for error in errors)


def test_checkout_sha_uses_git_not_circleci_pipeline_sha(monkeypatch) -> None:
    monkeypatch.setenv("CIRCLE_SHA1", HEAD_SHA)
    monkeypatch.setattr(
        verifier.subprocess,
        "run",
        lambda *args, **kwargs: verifier.subprocess.CompletedProcess(
            args, 0, stdout=f"{MERGE_SHA}\n", stderr=""
        ),
    )

    assert verifier._checkout_sha() == MERGE_SHA


def test_rejection_messages_do_not_echo_evidence_values() -> None:
    errors = verifier.verify_shadow_evidence(
        _evidence(
            project="secret/project",
            head_repo="secret/fork",
            head_sha="sensitive-sha",
        ),
        actual_sha="different-sha",
        project="secret/project",
        job_name="secret-job",
    )
    joined = " ".join(errors)
    assert "secret" not in joined
    assert "sensitive" not in joined
