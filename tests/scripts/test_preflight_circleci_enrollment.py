from datetime import UTC, datetime, timedelta

from scripts.build_circleci_receipt import GitHubPRContext
from scripts.build_circleci_receipt import TestSummary as ReceiptTestSummary

import scripts.preflight_circleci_enrollment as preflight

BASE = "b" * 40
HEAD = "a" * 40
MERGE = "c" * 40


def context(head=HEAD):
    return GitHubPRContext(
        project=preflight.PROJECT,
        pr_number=1200,
        state="open",
        base_ref="dev",
        base_sha=BASE,
        head_repo=preflight.PROJECT,
        head_sha=head,
        merge_sha=MERGE,
    )


class FakeReceipt:
    pipeline_id = "pipeline"
    workflow_id = "workflow"
    job_id = "job"
    tests = ReceiptTestSummary(total=2, passed=2, skipped=0, failed=0)

    def as_policy_evidence(self):
        now = datetime.now(UTC)
        return {
            "provider": "github_app",
            "project": preflight.PROJECT,
            "head_repo": preflight.PROJECT,
            "pr_number": 1200,
            "base_ref": "dev",
            "base_sha": BASE,
            "head_sha": HEAD,
            "merge_sha": MERGE,
            "workflow": "circleci-pr-merge-ref-pilot",
            "job": "circleci-linux-script-pilot",
            "status": "success",
            "created_at": (now - timedelta(minutes=1)).isoformat(),
            "completed_at": now.isoformat(),
            "tests": {"total": 2, "passed": 2, "skipped": 0, "failed": 0},
        }


def setup(monkeypatch, tmp_path, current=None):
    monkeypatch.setattr(preflight, "_git_head", lambda path: BASE)
    monkeypatch.setattr(preflight, "_canonical_config_hash", lambda path, sha: "d" * 64)
    monkeypatch.setattr(preflight, "_current_pr", lambda *args: current or context())
    return tmp_path


def test_verified_receipt_produces_manual_activation_candidate(monkeypatch, tmp_path):
    config = setup(monkeypatch, tmp_path)
    monkeypatch.setattr(
        preflight, "collect_receipt", lambda *args, **kwargs: FakeReceipt()
    )
    result = preflight.preflight(
        repo_root=config,
        head_sha=HEAD,
        pipeline_id="pipeline",
        github_token="token",
    )
    assert result["state"] == "verified"
    assert result["activation_candidate"]["merge_sha"] == MERGE
    assert result["writes_performed"] == []


def test_running_receipt_is_awaiting_not_success(monkeypatch, tmp_path):
    config = setup(monkeypatch, tmp_path)
    monkeypatch.setattr(
        preflight,
        "collect_receipt",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("workflow status is not success: running")
        ),
    )
    result = preflight.preflight(
        repo_root=config, head_sha=HEAD, pipeline_id="pipeline", github_token="token"
    )
    assert result["state"] == "awaiting"


def test_tuple_move_after_receipt_is_blocked(monkeypatch, tmp_path):
    config = setup(monkeypatch, tmp_path, current=context())
    monkeypatch.setattr(
        preflight, "collect_receipt", lambda *args, **kwargs: FakeReceipt()
    )
    calls = iter([context(), context(head="e" * 40)])
    monkeypatch.setattr(preflight, "_current_pr", lambda *args: next(calls))
    result = preflight.preflight(
        repo_root=config, head_sha=HEAD, pipeline_id="pipeline", github_token="token"
    )
    assert result["state"] == "blocked"
    assert "moved" in result["reason"]


def test_failed_receipt_is_blocked(monkeypatch, tmp_path):
    config = setup(monkeypatch, tmp_path)

    class FailedReceipt(FakeReceipt):
        def as_policy_evidence(self):
            evidence = super().as_policy_evidence()
            evidence["status"] = "failed"
            return evidence

    monkeypatch.setattr(
        preflight, "collect_receipt", lambda *args, **kwargs: FailedReceipt()
    )
    result = preflight.preflight(
        repo_root=config, head_sha=HEAD, pipeline_id="pipeline", github_token="token"
    )
    assert result["state"] == "blocked"


def test_checkout_must_be_current_dev(monkeypatch, tmp_path):
    config = setup(monkeypatch, tmp_path)
    monkeypatch.setattr(preflight, "_git_head", lambda path: "d" * 40)
    result = preflight.preflight(
        repo_root=config, head_sha=HEAD, pipeline_id="pipeline", github_token="token"
    )
    assert result["state"] == "blocked"
    assert "dev ref" in result["reason"]
