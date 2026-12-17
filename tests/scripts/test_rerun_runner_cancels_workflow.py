"""Contract tests for .github/workflows/rerun-runner-cancels.yml (Issue #1100).

The workflow re-runs, once, the failed jobs of a pull_request run whose only
failures are jobs GitHub never assigned a runner to. It listens to the same
workflows as the required gate, so a run that turns the gate red for that
reason is the run it re-runs, and the re-run's completion fires the gate again.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from test_required_gate_workflow_contract import _triggers

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_DIR = REPO_ROOT / ".github" / "workflows"
RERUN = WORKFLOW_DIR / "rerun-runner-cancels.yml"
GATE = WORKFLOW_DIR / "required_status_check_gate.yml"
SCRIPT = "scripts/classify_runner_cancels.py"


@pytest.fixture(scope="module")
def doc() -> dict:
    return yaml.safe_load(RERUN.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def text() -> str:
    return RERUN.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def gate_doc() -> dict:
    return yaml.safe_load(GATE.read_text(encoding="utf-8"))


def test_listens_to_exactly_the_gate_workflows(doc, gate_doc):
    """The gate's list is derived from every pull_request workflow and kept
    complete by test_required_gate_workflow_contract.py; mirroring it keeps
    this list complete without a second inventory."""
    ours = _triggers(doc)["workflow_run"]
    gate = _triggers(gate_doc)["workflow_run"]
    assert ours["workflows"] == gate["workflows"]
    assert ours["types"] == ["completed"]
    assert ours["branches-ignore"] == gate["branches-ignore"] == ["dev", "main"]
    assert set(_triggers(doc)) == {"workflow_run"}


def test_workflow_default_permissions_are_read_only(doc):
    assert doc["permissions"] == {"contents": "read"}


def test_classify_job_filters_to_first_failed_pull_request_attempt(doc):
    condition = " ".join(doc["jobs"]["classify"]["if"].split())
    for clause in (
        "github.event.workflow_run.event == 'pull_request'",
        "github.event.workflow_run.conclusion == 'failure'",
        "github.event.workflow_run.run_attempt == 1",
    ):
        assert clause in condition, clause


def test_classify_job_is_read_only_and_runs_dev_code(doc):
    job = doc["jobs"]["classify"]
    assert job["permissions"] == {"contents": "read", "actions": "read", "checks": "read"}
    checkout = job["steps"][0]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"]["ref"] == "dev"
    assert checkout["with"]["persist-credentials"] is False
    assert checkout["with"]["sparse-checkout"].split() == [SCRIPT]
    assert any(SCRIPT in step.get("run", "") for step in job["steps"])
    assert job["outputs"]["rerun"] == "${{ steps.classify.outputs.rerun }}"


def test_rerun_job_alone_holds_actions_write(doc):
    jobs = doc["jobs"]
    writers = [name for name, job in jobs.items() if job.get("permissions", {}).get("actions") == "write"]
    assert writers == ["rerun"]
    rerun = jobs["rerun"]
    assert rerun["permissions"] == {"actions": "write"}
    assert rerun["needs"] == "classify"
    assert rerun["if"] == "needs.classify.outputs.rerun == 'true'"
    # It runs no repository code: no checkout, only the gh CLI.
    assert not any("uses" in step for step in rerun["steps"])


def test_rerun_job_checks_the_attempt_again_before_writing(text, doc):
    script = " ".join(step.get("run", "") for step in doc["jobs"]["rerun"]["steps"])
    assert "run_attempt" in script
    assert "rerun-failed-jobs" in script
    assert script.index("run_attempt") < script.index("rerun-failed-jobs")


def test_event_payload_reaches_run_blocks_only_through_env(doc):
    """No ``${{ github.event... }}`` inside a shell script (template injection)."""
    for job in doc["jobs"].values():
        for step in job["steps"]:
            assert not re.search(r"\$\{\{\s*github\.event", step.get("run", "")), step


def test_jobs_have_timeouts(doc):
    for name, job in doc["jobs"].items():
        assert job.get("timeout-minutes"), name


def test_runs_are_not_cancelled_by_each_other(doc):
    concurrency = doc["concurrency"]
    assert "github.event.workflow_run.id" in concurrency["group"]
    assert concurrency["cancel-in-progress"] is False
