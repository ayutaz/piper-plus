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


# ---------------------------------------------------------------------------
# A concurrent re-run (a person, or another tool) between the attempt check
# and the POST makes GitHub answer HTTP 403 "This workflow is already
# running". The job follows that re-run instead of failing (run 51312345884).
# ---------------------------------------------------------------------------

_FAKE_GH = r"""#!/usr/bin/env bash
# Fake gh: answers the calls of the rerun job from files in $FAKE_DIR.
args="$*"
echo "$args" >> "$FAKE_DIR/calls"
case "$args" in
  *"--method POST"*rerun-failed-jobs*)
    if [ -f "$FAKE_DIR/post_fails" ]; then
      echo "gh: This workflow is already running (HTTP 403)" >&2
      exit 1
    fi
    echo 2 > "$FAKE_DIR/attempt"
    exit 0 ;;
  *"--method POST"*/rerun*)
    if [ -f "$FAKE_DIR/gate_post_fails" ]; then
      echo "gh: This workflow is already running (HTTP 403)" >&2
      exit 1
    fi
    exit 0 ;;
  *"/statuses"*)
    echo "https://github.com/o/r/actions/runs/7" ;;
  *".path"*)
    echo ".github/workflows/required_status_check_gate.yml" ;;
  *"--jq .status"*)
    cat "$FAKE_DIR/gate_status" ;;
  *'.run_attempt) \(.status)'*)
    echo "$(cat "$FAKE_DIR/attempt") completed" ;;
  *".run_attempt"*)
    cat "$FAKE_DIR/attempt" ;;
  *)
    echo "unexpected gh call: $args" >&2
    exit 2 ;;
esac
"""


def _run_rerun_step(doc, tmp_path, *, attempt_after_post_failure, gate_status=None):
    """Run the rerun step's script with a fake gh. ``None`` means the POST
    succeeds; otherwise it fails and the run's attempt becomes that value."""
    import os
    import shutil
    import subprocess

    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is required to run the workflow script")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    gh = fake_bin / "gh"
    gh.write_text(_FAKE_GH, encoding="utf-8")
    gh.chmod(0o755)
    (tmp_path / "attempt").write_text("1\n", encoding="utf-8")
    if attempt_after_post_failure is not None:
        (tmp_path / "post_fails").write_text("", encoding="utf-8")
        # The other re-run already started: the attempt moved on.
        (tmp_path / "attempt").write_text(f"{attempt_after_post_failure}\n", encoding="utf-8")
        # ...but the job read attempt 1 before the POST.
        script = _script(doc, "rerun").replace(
            'attempt="$(gh api "${api}/${RUN_ID}" --jq \'.run_attempt\')"',
            'attempt=1',
            1,
        )
        assert "attempt=1\n" in script
    else:
        script = _script(doc, "rerun")
    if gate_status is not None:
        # The gate POST fails; the gate run is then in ``gate_status``.
        (tmp_path / "gate_post_fails").write_text("", encoding="utf-8")
        (tmp_path / "gate_status").write_text(f"{gate_status}\n", encoding="utf-8")
    env = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        "FAKE_DIR": str(tmp_path),
        "GITHUB_REPOSITORY": "o/r",
        "GITHUB_SERVER_URL": "https://github.com",
        "RUN_ID": "42",
        # push: the job ends after following the re-run (no gate to re-run).
        "EVENT": "push" if gate_status is None else "pull_request",
        "HEAD_SHA": "0" * 40,
        "WAIT_MINUTES": "1",
    }
    return subprocess.run(
        [bash, "-c", script], env=env, capture_output=True, text=True, timeout=60
    )


def test_rerun_job_re_runs_when_the_attempt_is_still_one(doc, tmp_path):
    result = _run_rerun_step(doc, tmp_path, attempt_after_post_failure=None)
    assert result.returncode == 0, result.stderr
    assert "Re-ran the failed jobs of run 42" in result.stdout


def test_rerun_job_follows_a_concurrent_rerun_instead_of_failing(doc, tmp_path):
    result = _run_rerun_step(doc, tmp_path, attempt_after_post_failure=2)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "re-run elsewhere" in result.stdout


def test_rerun_job_fails_when_the_post_fails_and_nothing_re_ran(doc, tmp_path):
    result = _run_rerun_step(doc, tmp_path, attempt_after_post_failure=1)
    assert result.returncode != 0


def test_rerun_job_accepts_a_gate_run_that_is_already_running(doc, tmp_path):
    result = _run_rerun_step(doc, tmp_path, attempt_after_post_failure=None, gate_status="in_progress")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "gate run 7 is already running again" in result.stdout


def test_rerun_job_fails_when_the_gate_post_fails_on_a_completed_gate(doc, tmp_path):
    result = _run_rerun_step(doc, tmp_path, attempt_after_post_failure=None, gate_status="completed")
    assert result.returncode != 0
