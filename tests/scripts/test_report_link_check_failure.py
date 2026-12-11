"""Tests for the trusted, schedule-only link-check issue reporter."""

import importlib.util
import json
import subprocess
from pathlib import Path


SCRIPT = Path(__file__).parents[2] / "scripts" / "report_link_check_failure.py"
WORKFLOW = Path(__file__).parents[2] / ".github" / "workflows" / "lint-gates.yml"


def _load():
    spec = importlib.util.spec_from_file_location("report_link_check_failure", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dry_run_is_schedule_only_and_does_not_call_gh(tmp_path, capsys):
    mod = _load()
    report = tmp_path / "report.md"
    report.write_text("404 https://example.invalid/missing\n")
    calls = []

    def no_api(args):
        calls.append(args)
        raise AssertionError("dry-run must not invoke the GitHub API")

    assert (
        mod.main(
            [
                "--event-name",
                "schedule",
                "--ref",
                "refs/heads/dev",
                "--repo",
                mod.REPOSITORY,
                "--report",
                str(report),
                "--run-url",
                "https://github.invalid/run/1",
                "--dry-run",
            ],
            gh_runner=no_api,
        )
        == 0
    )
    assert not calls
    assert "dry-run" in capsys.readouterr().out


def test_existing_issue_is_commented_without_labels(tmp_path):
    mod = _load()
    report = tmp_path / "report.md"
    report.write_text("404 https://example.invalid/missing\n")
    calls = []

    def fake_gh(args):
        calls.append(args)
        if args[:2] == ["issue", "list"]:
            return subprocess.CompletedProcess(args, 0, json.dumps([{"number": 7, "title": mod.ISSUE_TITLE}]), "")
        return subprocess.CompletedProcess(args, 0, "", "")

    assert mod.main(
        [
            "--event-name", "schedule", "--ref", "refs/heads/dev",
            "--repo", mod.REPOSITORY, "--report", str(report),
            "--run-url", "https://github.invalid/run/1",
        ],
        gh_runner=fake_gh,
    ) == 0
    assert calls[0][:2] == ["issue", "list"]
    assert calls[1][:3] == ["issue", "comment", "7"]
    assert "--label" not in calls[1]


def test_workflow_reports_only_a_failed_link_check_with_an_uploaded_report():
    workflow = WORKFLOW.read_text()
    assert "needs.lint.outputs.link_check_failed == 'true'" in workflow
    assert "needs.lint.outputs.link_check_report_uploaded == 'true'" in workflow
    assert "link-check-schedule-report-artifact" in workflow
    assert "github.event_name != 'schedule'" in workflow
    assert "github.event_name == 'schedule'" in workflow
    assert "push|workflow_dispatch)" in workflow
    assert "external_expected=0" in workflow
    assert "unexpected lychee external scan output" in workflow


def test_untrusted_event_is_rejected_before_api(tmp_path):
    mod = _load()
    report = tmp_path / "report.md"
    report.write_text("failure\n")
    calls = []

    def no_api(args):
        calls.append(args)
        raise AssertionError("untrusted event must not invoke the GitHub API")

    assert mod.main(
        [
            "--event-name", "pull_request", "--ref", "refs/pull/1/merge",
            "--repo", mod.REPOSITORY, "--report", str(report),
            "--run-url", "https://github.invalid/run/1",
        ],
        gh_runner=no_api,
    ) == 2
    assert not calls
