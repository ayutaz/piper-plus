"""Regression coverage for the PR Markdown link-check input contract."""

from pathlib import Path

import yaml


WORKFLOW = Path(__file__).parents[2] / ".github" / "workflows" / "lint-gates.yml"


def test_pr_external_scan_allows_empty_scope_but_keeps_failure_retry():
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = {
        step["name"]: step for step in data["jobs"]["lint"]["steps"] if "name" in step
    }
    pr = steps["link-check: external links (changed Markdown on PR)"]["with"]
    internal = steps["link-check: internal links (all Markdown except schedule)"][
        "with"
    ]
    scheduled = steps["link-check: external links (full scheduled scan)"]["with"]

    assert pr["failIfEmpty"] is False
    assert "failIfEmpty" not in internal
    assert "failIfEmpty" not in scheduled

    # The action accepts zero changed files, while a nonzero external result
    # still enters the existing bounded retry/failure path.
    workflow_text = WORKFLOW.read_text(encoding="utf-8")
    assert 'EXTERNAL_EXIT" != "0"' in workflow_text
    assert "external_ok=0" in workflow_text
