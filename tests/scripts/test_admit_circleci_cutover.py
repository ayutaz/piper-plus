"""Tests for the protected, default-off CircleCI cutover admission boundary."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from scripts.admit_circleci_cutover import (
    CutoverSelector,
    admit_receipt,
    inspect_selector_for_head,
)
from scripts.build_circleci_receipt import CircleCIReceipt, GitHubPRContext, TestSummary


ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 12, 10, 7, 0, tzinfo=UTC)
BASE = "a" * 40
HEAD = "b" * 40
MERGE = "c" * 40
PIPELINE = "11111111-1111-4111-8111-111111111111"
WORKFLOW = "22222222-2222-4222-8222-222222222222"
JOB = "33333333-3333-4333-8333-333333333333"


def _receipt() -> CircleCIReceipt:
    github = GitHubPRContext(
        project="ayutaz/piper-plus",
        pr_number=123,
        state="open",
        base_ref="dev",
        base_sha=BASE,
        head_repo="ayutaz/piper-plus",
        head_sha=HEAD,
        merge_sha=MERGE,
    )
    return CircleCIReceipt(
        github=github,
        pipeline_id=PIPELINE,
        pipeline_number=7,
        config_ref="refs/heads/dev",
        config_sha=BASE,
        config_source_sha256="d" * 64,
        revision=BASE,
        workflow_id=WORKFLOW,
        workflow="circleci-pr-merge-ref-pilot",
        job_id=JOB,
        job_number=8,
        job="circleci-linux-script-pilot",
        created_at="2026-12-10T06:59:00Z",
        completed_at="2026-12-10T06:59:30Z",
        tests=TestSummary(total=10, passed=8, skipped=2, failed=0),
    )


def _selector(*, enabled: bool = True, **overrides: object) -> CutoverSelector:
    values: dict[str, object] = {
        "enabled": enabled,
        "project": "ayutaz/piper-plus",
        "base_ref": "dev",
        "pr_number": 123,
        "base_sha": BASE,
        "head_sha": HEAD,
        "merge_sha": MERGE,
        "pipeline_id": PIPELINE,
        "workflow_id": WORKFLOW,
        "job_id": JOB,
    }
    if not enabled:
        values.update(
            pr_number=0,
            base_sha="",
            head_sha="",
            merge_sha="",
            pipeline_id="",
            workflow_id="",
            job_id="",
        )
    values.update(overrides)
    return CutoverSelector(**values)


def test_repository_selector_is_default_off() -> None:
    selector = CutoverSelector.from_file(ROOT / "docs/spec/circleci-cutover-selector.toml")
    assert selector.enabled is False
    result = admit_receipt(_receipt(), selector, now=NOW)
    assert result["route"] == "github_linux_fallback"
    assert "disabled" in result["reason"]


def test_exact_typed_receipt_is_admitted_without_json_evidence() -> None:
    result = admit_receipt(_receipt(), _selector(), now=NOW)
    assert result["provider"] == "circleci"
    assert result["route"] == "circleci_verified_exact_result"
    assert result["selector"] == "exact-protected-dev"


def test_gate_diagnostic_never_treats_enrollment_as_success() -> None:
    result = inspect_selector_for_head(_selector(), HEAD)
    assert result["provider"] == "github-actions"
    assert result["route"] == "github_linux_fallback"
    assert result["selector_head_match"] is True
    assert "receipt" in result["reason"]


def test_gate_diagnostic_rejects_wrong_or_malformed_head() -> None:
    wrong = inspect_selector_for_head(_selector(), "e" * 40)
    malformed = inspect_selector_for_head(_selector(), "not-a-sha")
    assert wrong["selector_head_match"] is False
    assert malformed["selector_head_match"] is False


@pytest.mark.parametrize(
    "field",
    ["pr_number", "base_sha", "head_sha", "merge_sha", "pipeline_id", "workflow_id", "job_id"],
)
def test_selector_mismatch_never_admits(field: str) -> None:
    value: object = (
        999
        if field == "pr_number"
        else ("e" * 40 if field.endswith("sha") else "44444444-4444-4444-8444-444444444444")
    )
    result = admit_receipt(_receipt(), _selector(**{field: value}), now=NOW)
    assert result["provider"] == "github-actions"
    assert result["route"] == "github_linux_fallback"


def test_enabled_selector_requires_full_identity(tmp_path: Path) -> None:
    path = tmp_path / "selector.toml"
    path.write_text(
        """[selector]
enabled = true
project = "ayutaz/piper-plus"
base_ref = "dev"
pr_number = 1
base_sha = ""
head_sha = ""
merge_sha = ""
pipeline_id = ""
workflow_id = ""
job_id = ""
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA is malformed"):
        CutoverSelector.from_file(path)


def test_unknown_selector_key_is_rejected(tmp_path: Path) -> None:
    source = (ROOT / "docs/spec/circleci-cutover-selector.toml").read_text(encoding="utf-8")
    path = tmp_path / "selector.toml"
    path.write_text(source + "unexpected = true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="keys"):
        CutoverSelector.from_file(path)
