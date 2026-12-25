"""Tests for scripts/check_circleci_offload.py and its use by the gate."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO = "ayutaz/piper-plus"
SHA = "a" * 40


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def offload():
    return _load("check_circleci_offload")


@pytest.fixture(scope="module")
def gate():
    return _load("check_required_gate")


def _entry(offload):
    return offload.Entry("scripts-tests-ubuntu", "Scripts Tests", "tests/scripts (ubuntu-latest)")


def _run(run_id=1, name="Scripts Tests", repo=REPO, number=1):
    return {
        "id": run_id,
        "name": name,
        "run_number": number,
        "head_repository": {"full_name": repo},
    }


def _job(name="tests/scripts (ubuntu-latest)", status="completed", conclusion="success"):
    return {"name": name, "status": status, "conclusion": conclusion}


def _status(state, context="ci/circleci: scripts-tests-ubuntu"):
    return {"context": context, "state": state}


def _eval(offload, runs, jobs, statuses):
    return offload.evaluate([_entry(offload)], runs, lambda _rid: jobs, statuses, REPO)


def test_actions_job_success_is_enough(offload):
    state, items = _eval(offload, [_run()], [_job()], [])
    assert state == "ok"
    assert items[0]["reason"] == "Actions job succeeded"


def test_left_out_job_needs_circleci_success(offload):
    state, _ = _eval(offload, [_run()], [_job("tests/scripts (windows-latest)")], [_status("success")])
    assert state == "ok"


def test_left_out_job_without_circleci_status_is_pending(offload):
    state, items = _eval(offload, [_run()], [], [])
    assert state == "pending"
    assert items[0]["reason"] == "no CircleCI status yet"


def test_circleci_pending_is_pending(offload):
    state, _ = _eval(offload, [_run()], [], [_status("pending")])
    assert state == "pending"


@pytest.mark.parametrize("circle", ["failure", "error"])
def test_circleci_failure_fails(offload, circle):
    state, items = _eval(offload, [_run()], [], [_status(circle)])
    assert state == "failure"
    assert items[0]["reason"] == f"CircleCI {circle}"


def test_newest_status_wins(offload):
    # The statuses API lists the newest first: a re-run that passed wins.
    state, _ = _eval(offload, [_run()], [], [_status("success"), _status("failure")])
    assert state == "ok"


def test_skipped_actions_job_still_needs_circleci(offload):
    state, _ = _eval(offload, [_run()], [_job(conclusion="skipped")], [])
    assert state == "pending"


def test_running_actions_job_is_pending(offload):
    state, items = _eval(offload, [_run()], [_job(status="in_progress", conclusion=None)], [])
    assert state == "pending"
    assert items[0]["reason"] == "Actions job still running"


def test_failed_actions_job_is_left_to_its_workflow(offload):
    state, _ = _eval(offload, [_run()], [_job(conclusion="failure")], [])
    assert state == "ok"


def test_missing_workflow_run_is_not_needed(offload):
    # GitHub creates every workflow run of a pull_request event at once: no
    # run of the entry's workflow means its paths did not match, so the job
    # is not needed. A pull request opened before the entry was added to the
    # map has no CircleCI job for it and would otherwise wait forever.
    state, items = _eval(offload, [_run(name="CI")], [], [])
    assert state == "ok"
    assert "did not run" in items[0]["reason"]


def test_missing_workflow_run_still_fails_on_a_circleci_failure(offload):
    state, _ = _eval(offload, [_run(name="CI")], [], [_status("failure")])
    assert state == "failure"


def test_workflow_run_without_the_job_needs_circleci(offload):
    # The workflow ran but the job is not in it (a matrix leg left out for
    # CircleCI): CircleCI must still report success.
    state, _ = _eval(offload, [_run()], [_job(name="other")], [])
    assert state == "pending"


def test_fork_pull_request_is_not_checked(offload):
    state, items = _eval(offload, [_run(repo="someone/piper-plus")], [], [])
    assert state == "ok"
    assert "fork" in items[0]["reason"]


def test_no_runs_is_left_to_the_aggregate_gate(offload):
    state, _ = _eval(offload, [], [], [])
    assert state == "ok"


def test_status_of_another_job_does_not_count(offload):
    state, _ = _eval(offload, [_run()], [], [_status("success", "ci/circleci: other")])
    assert state == "pending"


def test_latest_run_per_workflow_is_used(offload):
    seen: list[int] = []

    def jobs(run_id):
        seen.append(run_id)
        return [_job()] if run_id == 2 else []

    runs = [_run(run_id=1, number=1), _run(run_id=2, number=2)]
    state, _ = offload.evaluate([_entry(offload)], runs, jobs, [], REPO)
    assert state == "ok"
    assert seen == [2]


def test_map_in_the_repository_loads(offload):
    entries = offload.load_map(REPO_ROOT / ".circleci" / "offload.toml")
    assert entries, ".circleci/offload.toml lists no job"


@pytest.mark.parametrize(
    "text",
    [
        "schema_version = 2\n",
        'schema_version = 1\n[[job]]\ncircleci_job = "x"\nworkflow = "W"\n',
        'schema_version = 1\n[[job]]\ncircleci_job = "x"\nworkflow = "W"\ngha_job = "j"\n'
        '[[job]]\ncircleci_job = "x"\nworkflow = "W"\ngha_job = "k"\n',
    ],
)
def test_malformed_map_is_rejected(offload, tmp_path, text):
    path = tmp_path / "offload.toml"
    path.write_text(text)
    with pytest.raises(ValueError):
        offload.load_map(path)


def _gate(gate, tmp_path, report):
    runs = tmp_path / "runs.json"
    runs.write_text(json.dumps({"workflow_runs": [
        {"id": 1, "name": "CI", "head_sha": SHA, "status": "completed",
         "conclusion": "success", "event": "pull_request", "run_number": 1,
         "html_url": "https://example/1"},
    ]}))
    report_path = tmp_path / "offload.json"
    report_path.write_text(json.dumps(report))
    args = gate.build_parser().parse_args([
        "--head-sha", SHA, "--all-workflows", "--event", "pull_request",
        "--require-present", "CI", "--runs-json", str(runs),
        "--circleci-offload-report", str(report_path),
    ])
    return gate.evaluate(args)


def test_gate_is_green_when_offload_is_ok(gate, tmp_path):
    assert _gate(gate, tmp_path, {"head_sha": SHA, "state": "ok", "items": []}).state == "success"


def test_gate_waits_for_circleci(gate, tmp_path):
    verdict = _gate(gate, tmp_path, {"head_sha": SHA, "state": "pending", "items": [
        {"circleci_job": "scripts-tests-ubuntu", "state": "pending", "reason": "no CircleCI status yet"},
    ]})
    assert verdict.state == "pending"
    assert "CircleCI scripts-tests-ubuntu" in verdict.description


def test_gate_fails_on_circleci_failure(gate, tmp_path):
    verdict = _gate(gate, tmp_path, {"head_sha": SHA, "state": "failure", "items": [
        {"circleci_job": "scripts-tests-ubuntu", "state": "failure", "reason": "CircleCI failure"},
    ]})
    assert verdict.state == "failure"


@pytest.mark.parametrize(
    "report",
    [
        {"head_sha": "b" * 40, "state": "ok", "items": []},
        {"head_sha": SHA, "state": "maybe", "items": []},
        {"head_sha": SHA, "state": "failure", "items": [], "reason": "offload check failed: boom"},
        [],
    ],
)
def test_gate_fails_closed_on_a_bad_report(gate, tmp_path, report):
    assert _gate(gate, tmp_path, report).state == "failure"
