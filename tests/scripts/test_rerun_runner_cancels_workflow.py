"""Contract tests for .github/workflows/rerun-runner-cancels.yml (Issue #1100).

The workflow re-runs, once, the failed jobs of a pull_request run, or of a
push to dev at the dev head, whose only failures are jobs GitHub never
assigned a runner to. It listens to the same workflows as the required gate.
A re-run started with GITHUB_TOKEN fires no workflow_run event, so the
workflow waits for it, then re-runs the gate run (pull requests) or hands the
run back to the dev failure notifier with workflow_dispatch (dev pushes).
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
    # The gate skips dev; this workflow also re-runs dev pushes (the
    # classifier keeps only the run at the current dev head).
    assert gate["branches-ignore"] == ["dev", "main"]
    assert ours["branches-ignore"] == ["main"]
    assert set(_triggers(doc)) == {"workflow_run"}


def test_workflow_default_permissions_are_read_only(doc):
    assert doc["permissions"] == {"contents": "read"}


def test_classify_job_filters_to_first_failed_pr_or_dev_push_attempt(doc):
    condition = " ".join(doc["jobs"]["classify"]["if"].split())
    for clause in (
        "github.event.workflow_run.event == 'pull_request'",
        "github.event.workflow_run.event == 'push'",
        "github.event.workflow_run.head_branch == 'dev'",
        "github.event.workflow_run.head_repository.full_name == github.repository",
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
    assert job["outputs"]["handoff"] == "${{ steps.classify.outputs.handoff }}"


def test_only_the_jobs_without_checkout_hold_actions_write(doc):
    jobs = doc["jobs"]
    writers = [name for name, job in jobs.items() if job.get("permissions", {}).get("actions") == "write"]
    assert writers == ["rerun", "handoff"]
    rerun = jobs["rerun"]
    # statuses: read finds the gate run behind required-gate/all-workflows.
    assert rerun["permissions"] == {"actions": "write", "statuses": "read"}
    assert rerun["needs"] == "classify"
    assert rerun["if"] == "needs.classify.outputs.rerun == 'true'"
    assert jobs["handoff"]["permissions"] == {"actions": "write"}
    # They run no repository code: no checkout, only the gh CLI.
    for name in writers:
        assert not any("uses" in step for step in jobs[name]["steps"]), name


def _script(doc, job: str) -> str:
    return "\n".join(step.get("run", "") for step in doc["jobs"][job]["steps"])


def test_rerun_job_waits_for_the_rerun_before_following_up(doc):
    """A re-run started with GITHUB_TOKEN fires no workflow_run, so nothing
    else would ever look at its result: the job waits for it itself."""
    script = _script(doc, "rerun")
    assert "WAIT_MINUTES" in script
    post = script.index("rerun-failed-jobs")
    wait = script.index("wait_for_run")
    assert post < script.index("wait_for_run \"${RUN_ID}\"")
    assert wait < post  # defined before use
    minutes = int(doc["jobs"]["rerun"]["steps"][0]["env"]["WAIT_MINUTES"])
    assert doc["jobs"]["rerun"]["timeout-minutes"] >= minutes + 10


def test_rerun_job_re_runs_the_gate_run_behind_the_status_on_prs(doc):
    script = _script(doc, "rerun")
    assert "required-gate/all-workflows" in script
    assert "target_url" in script
    assert ".github/workflows/required_status_check_gate.yml" in script
    # The gate run is re-run only after the spoke's re-run completed.
    assert script.index("wait_for_run \"${RUN_ID}\"") < script.index('/rerun" --silent')
    assert "EVENT" in doc["jobs"]["rerun"]["steps"][0]["env"]


def test_handoff_dispatches_the_notifier_for_dev_pushes(doc):
    job = doc["jobs"]["handoff"]
    assert job["needs"] == ["classify", "rerun"]
    condition = " ".join(job["if"].split())
    for clause in (
        "always()",
        "github.event.workflow_run.event == 'push'",
        "needs.classify.outputs.handoff == 'true'",
        "needs.classify.result == 'failure'",
    ):
        assert clause in condition, clause
    script = _script(doc, "handoff")
    assert "dev-failure-notifier.yml" in script
    assert "--ref dev" in script
    assert "run_id=" in script and "workflow=" in script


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
