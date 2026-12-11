"""Static contracts for schedule notification label fallback (#1121)."""

from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]

TARGETS = {
    ".github/workflows/action-sha-drift.yml": "action-sha-drift",
    ".github/workflows/rekor-verify.yml": "rekor-verify-failure",
    ".github/workflows/cli-help-extract.yml": "cli-help-drift",
    ".github/workflows/typosquatting-watch.yml": "security:typosquatting",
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
