"""Static contracts for schedule notification label fallback (#1121)."""

from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]

TARGETS = {
    ".github/workflows/action-sha-drift.yml": "action-sha-drift",
    ".github/workflows/rekor-verify.yml": "rekor-verify-failure",
    ".github/workflows/cli-help-extract.yml": "cli-help-drift",
    ".github/workflows/typosquatting-watch.yml": "security:typosquatting",
    ".github/workflows/release-verify.yml": "release-verify-failure",
}


@pytest.mark.parametrize("relative,label", TARGETS.items())
def test_notification_uses_one_labelled_or_unlabelled_create(relative, label):
    text = (ROOT / relative).read_text(encoding="utf-8")
    assert f"--label {label}" in text
    assert "create_scheduled_issue.py" in text
    assert "gh label create" not in text


def test_typosquatting_existing_issue_edit_path_is_preserved():
    text = (ROOT / ".github/workflows/typosquatting-watch.yml").read_text(
        encoding="utf-8"
    )
    assert 'gh issue edit "$existing" --body-file "$body_file"' in text
    assert 'if [ -n "${existing:-}" ]; then' in text


def test_release_verify_failure_issue_uses_helper_and_keeps_dedup():
    """release-verify opens its Issue through the same helper (#1121).

    The job had no checkout, so the helper must be checked out first; the
    same-day, same-SHA de-duplication by comment is kept.
    """
    import yaml

    doc = yaml.safe_load(
        (ROOT / ".github/workflows/release-verify.yml").read_text(encoding="utf-8")
    )
    steps = doc["jobs"]["open-issue-on-failure"]["steps"]
    checkout = next(s for s in steps if str(s.get("uses", "")).startswith("actions/checkout@"))
    assert "scripts" in str(checkout.get("with", {}).get("sparse-checkout", ""))
    assert checkout.get("with", {}).get("persist-credentials") is False
    script = next(s["run"] for s in steps if "create_scheduled_issue.py" in s.get("run", ""))
    assert "--validate-only" in script
    assert 'gh issue comment "$EXISTING" --body-file "$BODY_FILE"' in script
    assert "gh issue create" not in script
