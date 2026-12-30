"""Contract tests for .github/workflows/rerun-runner-cancels.yml (Issue #1100).

The workflow re-runs, once, the failed jobs of a pull_request run, or of a
push or schedule run on dev that no newer run of the same workflow and event
covers, whose only failures are jobs GitHub never assigned a runner to. It listens to the same workflows as the required gate.
A re-run started with GITHUB_TOKEN fires no workflow_run event; the rerun job
does not wait for it (that held ~4 runners at busy hours) but dispatches
rerun-runner-cancels-followup.yml as a ``follow run <id>`` marker. The
scheduled follow-up then re-runs the gate run (pull requests) or hands the run
back to the dev failure notifier (dev pushes and schedules); its logic is tested in
test_follow_runner_reruns.py.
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
FOLLOWUP = WORKFLOW_DIR / "rerun-runner-cancels-followup.yml"
FOLLOW_SCRIPT = "scripts/follow_runner_reruns.py"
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


def test_classify_job_filters_to_first_failed_pr_dev_push_or_dev_schedule_attempt(doc):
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
    # The nightly macOS Python versions (docs/ci/pr-vs-dev-matrix.md) run on
    # the dev schedule only; runner cancels there are re-run too (runs
    # 52639923283, 52648931614). The branch and repository checks hold for
    # the schedule as for the push.
    assert (
        "(github.event.workflow_run.event == 'push'"
        " || github.event.workflow_run.event == 'schedule')"
        " && github.event.workflow_run.head_branch == 'dev'"
        " && github.event.workflow_run.head_repository.full_name == github.repository"
    ) in condition


def test_classify_job_is_read_only_and_runs_dev_code(doc):
    job = doc["jobs"]["classify"]
    assert job["permissions"] == {
        "contents": "read",
        "actions": "read",
        "checks": "read",
    }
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
    writers = [
        name
        for name, job in jobs.items()
        if job.get("permissions", {}).get("actions") == "write"
    ]
    assert writers == ["rerun", "handoff"]
    rerun = jobs["rerun"]
    # The gate run is found by the follow-up workflow, not here.
    assert rerun["permissions"] == {"actions": "write"}
    assert rerun["needs"] == "classify"
    assert rerun["if"] == "needs.classify.outputs.rerun == 'true'"
    assert jobs["handoff"]["permissions"] == {"actions": "write"}
    # They run no repository code: no checkout, only the gh CLI.
    for name in writers:
        assert not any("uses" in step for step in jobs[name]["steps"]), name


def _script(doc, job: str) -> str:
    return "\n".join(step.get("run", "") for step in doc["jobs"][job]["steps"])


def test_rerun_job_marks_the_run_and_does_not_wait(doc):
    """Waiting for the re-run held a runner for up to 180 minutes (about 4
    Linux runners at busy hours); the scheduled follow-up looks instead."""
    job = doc["jobs"]["rerun"]
    script = _script(doc, "rerun")
    assert "sleep" not in script
    assert "wait_for_run" not in script
    assert "WAIT_MINUTES" not in script
    assert job["timeout-minutes"] <= 10
    marker = script.index("gh workflow run rerun-runner-cancels-followup.yml")
    assert script.index("rerun-failed-jobs") < marker
    tail = script[marker:]
    assert "--ref dev" in tail
    assert "-f mark=follow" in tail
    assert '-f run_id="${RUN_ID}"' in tail


def test_rerun_job_leaves_the_gate_to_the_follow_up(doc):
    script = _script(doc, "rerun")
    assert "required-gate/all-workflows" not in script
    assert "/statuses" not in script


def test_handoff_dispatches_the_notifier_for_dev_pushes_and_schedules(doc):
    job = doc["jobs"]["handoff"]
    assert job["needs"] == ["classify", "rerun"]
    condition = " ".join(job["if"].split())
    for clause in (
        "always()",
        # A dev schedule run goes back to the notifier like a dev push.
        "(github.event.workflow_run.event == 'push'"
        " || github.event.workflow_run.event == 'schedule')",
        # A marked re-run is handed back by the follow-up once it finished;
        # only a run nothing follows is handed back right away.
        "(needs.classify.outputs.handoff == 'true' && needs.classify.outputs.rerun != 'true')",
        "needs.classify.result == 'failure'",
        "needs.rerun.result == 'failure'",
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
  "workflow run rerun-runner-cancels-followup.yml"*)
    if [ -f "$FAKE_DIR/marker_fails" ]; then
      echo "gh: could not create workflow dispatch event" >&2
      exit 1
    fi
    exit 0 ;;
  *".run_attempt"*)
    cat "$FAKE_DIR/attempt" ;;
  *)
    echo "unexpected gh call: $args" >&2
    exit 2 ;;
esac
"""


def _run_rerun_step(doc, tmp_path, *, attempt_after_post_failure, marker_fails=False):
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
        (tmp_path / "attempt").write_text(
            f"{attempt_after_post_failure}\n", encoding="utf-8"
        )
        # ...but the job read attempt 1 before the POST.
        script = _script(doc, "rerun").replace(
            'attempt="$(gh api "${api}/${RUN_ID}" --jq \'.run_attempt\')"',
            "attempt=1",
            1,
        )
        assert "attempt=1\n" in script
    else:
        script = _script(doc, "rerun")
    if marker_fails:
        (tmp_path / "marker_fails").write_text("", encoding="utf-8")
    env = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        "FAKE_DIR": str(tmp_path),
        "GITHUB_REPOSITORY": "o/r",
        "RUN_ID": "42",
    }
    return subprocess.run(
        [bash, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _calls(tmp_path) -> list[str]:
    path = tmp_path / "calls"
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def test_rerun_job_re_runs_when_the_attempt_is_still_one(doc, tmp_path):
    result = _run_rerun_step(doc, tmp_path, attempt_after_post_failure=None)
    assert result.returncode == 0, result.stderr
    assert "Re-ran the failed jobs of run 42" in result.stdout
    assert "Marked run 42" in result.stdout
    assert _calls(tmp_path)[-1] == (
        "workflow run rerun-runner-cancels-followup.yml --repo o/r --ref dev"
        " -f mark=follow -f run_id=42"
    )


def test_rerun_job_follows_a_concurrent_rerun_instead_of_failing(doc, tmp_path):
    result = _run_rerun_step(doc, tmp_path, attempt_after_post_failure=2)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "re-run elsewhere" in result.stdout
    assert "Marked run 42" in result.stdout


def test_rerun_job_fails_when_the_post_fails_and_nothing_re_ran(doc, tmp_path):
    result = _run_rerun_step(doc, tmp_path, attempt_after_post_failure=1)
    assert result.returncode != 0
    assert not any("workflow run" in call for call in _calls(tmp_path))


def test_rerun_job_fails_when_the_marker_cannot_be_written(doc, tmp_path):
    """Without the marker nothing follows the re-run; the failure makes the
    handoff job hand a dev run back right away."""
    result = _run_rerun_step(
        doc, tmp_path, attempt_after_post_failure=None, marker_fails=True
    )
    assert result.returncode != 0


# ---------------------------------------------------------------------------
# rerun-runner-cancels-followup.yml: the scheduled follow-up and its markers.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def followup_doc() -> dict:
    return yaml.safe_load(FOLLOWUP.read_text(encoding="utf-8"))


def test_followup_runs_on_a_short_schedule_and_takes_markers(followup_doc):
    triggers = _triggers(followup_doc)
    assert set(triggers) == {"schedule", "workflow_dispatch"}
    assert triggers["schedule"] == [{"cron": "*/5 * * * *"}]
    inputs = triggers["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"mark", "run_id"}
    assert inputs["mark"]["type"] == "choice"
    assert inputs["mark"]["options"] == ["follow", "done"]


def test_followup_run_name_is_the_marker_the_script_parses(followup_doc):
    """The script finds markers by display_title; the run-name must produce
    exactly ``<mark> run <id>`` for a dispatch."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import follow_runner_reruns as follow

    run_name = " ".join(followup_doc["run-name"].split())
    assert "github.event_name == 'workflow_dispatch'" in run_name
    assert "format('{0} run {1}', inputs.mark, inputs.run_id)" in run_name
    assert follow.MARKER_TITLE.match("follow run 42")
    assert follow.MARKER_TITLE.match("done run 42")
    # The scheduled run's own title is not a marker.
    assert not follow.MARKER_TITLE.match("Follow runner-cancel re-runs")
    assert FOLLOWUP.name == follow.FOLLOWUP_WORKFLOW
    assert (WORKFLOW_DIR / follow.NOTIFIER_WORKFLOW).is_file()


def test_followup_marker_dispatches_take_no_runner(followup_doc):
    jobs = followup_doc["jobs"]
    assert list(jobs) == ["follow"]
    condition = " ".join(jobs["follow"]["if"].split())
    assert "github.event_name == 'schedule'" in condition


def test_followup_job_is_short_minimal_and_single(followup_doc):
    job = followup_doc["jobs"]["follow"]
    assert followup_doc["permissions"] == {"contents": "read"}
    assert job["permissions"] == {
        "actions": "write",
        "statuses": "read",
        "contents": "read",
    }
    assert job["runs-on"] == "ubuntu-24.04"
    assert job["timeout-minutes"] <= 5
    assert job["concurrency"]["cancel-in-progress"] is False
    assert "rerun-runner-cancels-followup" in job["concurrency"]["group"]
    checkout = job["steps"][0]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"]["ref"] == "dev"
    assert checkout["with"]["persist-credentials"] is False
    assert checkout["with"]["sparse-checkout"].split() == [FOLLOW_SCRIPT]
    script = "\n".join(step.get("run", "") for step in job["steps"])
    assert FOLLOW_SCRIPT in script
    assert "sleep" not in script
    for step in job["steps"]:
        assert not re.search(r"\$\{\{\s*(github\.event|inputs)", step.get("run", "")), (
            step
        )
