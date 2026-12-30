"""Unit tests for scripts/classify_runner_cancels.py (Issue #1100).

The classifier decides whether a completed pull_request run failed only
because GitHub never assigned a hosted runner to some of its jobs. Only then,
and only on the first attempt, may the rerun workflow re-run the failed jobs.
A real failure (a job that ran steps) must never be re-run automatically:
that would turn a flaky failure green without anyone looking at it.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "classify_runner_cancels.py"
GATE_SCRIPT = REPO_ROOT / "scripts" / "check_required_gate.py"

NOT_ACQUIRED = "The job was not acquired by Runner of type hosted even after multiple attempts"
SUPERSEDED = "Canceling since a higher priority waiting request for CI-1234 exists"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mod():
    return _load("classify_runner_cancels", SCRIPT)


def _run(**overrides) -> dict:
    run = {
        "id": 4242,
        "name": "python-tests",
        "event": "pull_request",
        "status": "completed",
        "conclusion": "failure",
        "run_attempt": 1,
    }
    run.update(overrides)
    return run


def _cancelled_without_runner(job_id: int, name: str) -> dict:
    return {
        "id": job_id,
        "name": name,
        "status": "completed",
        "conclusion": "cancelled",
        "runner_name": "",
        "runner_id": 0,
        "steps": [],
    }


def _ran(job_id: int, name: str, conclusion: str) -> dict:
    return {
        "id": job_id,
        "name": name,
        "status": "completed",
        "conclusion": conclusion,
        "runner_name": "GitHub Actions 1000484903",
        "runner_id": 1000484903,
        "steps": [
            {"name": "Set up job", "conclusion": "success"},
            {"name": "Run tests", "conclusion": conclusion},
        ],
    }


def _annotations(*job_ids: int, message: str = NOT_ACQUIRED) -> dict[int, list[str]]:
    return {job_id: [message] for job_id in job_ids}


# --- decide(): the pure verdict ------------------------------------------------


def test_only_runner_cancels_is_rerun(mod):
    jobs = [
        _ran(1, "python-tests (ubuntu-latest, 3.13)", "success"),
        _cancelled_without_runner(2, "python-tests (macos-latest, 3.13)"),
        _cancelled_without_runner(3, "python-tests (macos-latest, 3.14)"),
    ]
    decision = mod.decide(_run(), jobs, _annotations(2, 3))
    assert decision.rerun is True
    assert decision.runner_cancelled == (
        "python-tests (macos-latest, 3.13)",
        "python-tests (macos-latest, 3.14)",
    )
    assert decision.other_failed == ()


def test_a_failure_that_ran_steps_is_not_rerun(mod):
    jobs = [
        _cancelled_without_runner(2, "build (macos-latest)"),
        _ran(3, "build (ubuntu-latest)", "failure"),
    ]
    decision = mod.decide(_run(), jobs, _annotations(2))
    assert decision.rerun is False
    assert decision.runner_cancelled == ("build (macos-latest)",)
    assert decision.other_failed == ("build (ubuntu-latest)",)


def test_a_cancel_after_the_job_started_is_not_rerun(mod):
    jobs = [_ran(5, "build (macos-latest)", "cancelled")]
    decision = mod.decide(_run(), jobs, {})
    assert decision.rerun is False
    assert decision.other_failed == ("build (macos-latest)",)


def test_second_attempt_is_not_rerun(mod):
    jobs = [_cancelled_without_runner(2, "build (macos-latest)")]
    decision = mod.decide(_run(run_attempt=2), jobs, _annotations(2))
    assert decision.rerun is False
    assert "attempt" in decision.reason


def test_superseded_cancel_has_the_same_shape_but_is_not_rerun(mod):
    """A newer push cancels queued jobs with the same runner-less shape.

    Measured on 2026-12-17: the 32 most recent cancelled pull_request runs
    with a runner-less job all carried the concurrency annotation, never the
    runner one. Only the annotation tells the two apart.
    """
    jobs = [_cancelled_without_runner(2, "build (macos-latest)")]
    decision = mod.decide(_run(), jobs, _annotations(2, message=SUPERSEDED))
    assert decision.rerun is False
    assert decision.runner_cancelled == ()


def test_missing_annotations_are_not_evidence(mod):
    jobs = [_cancelled_without_runner(2, "build (macos-latest)")]
    decision = mod.decide(_run(), jobs, {})
    assert decision.rerun is False


@pytest.mark.parametrize(
    "field, value",
    [
        ("runner_name", "macOS 15 runner"),
        ("runner_id", 7),
        ("steps", [{"name": "Set up job", "conclusion": "success"}]),
        ("steps", None),
    ],
)
def test_any_sign_of_a_runner_makes_the_cancel_ambiguous(mod, field, value):
    job = _cancelled_without_runner(2, "build (macos-latest)")
    job[field] = value
    decision = mod.decide(_run(), [job], _annotations(2))
    assert decision.rerun is False


@pytest.mark.parametrize("missing", ["runner_name", "runner_id", "steps"])
def test_missing_job_fields_are_ambiguous(mod, missing):
    job = _cancelled_without_runner(2, "build (macos-latest)")
    del job[missing]
    decision = mod.decide(_run(), [job], _annotations(2))
    assert decision.rerun is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"event": "push"},
        {"event": "schedule"},
        {"status": "in_progress"},
        {"conclusion": "success"},
        {"conclusion": "action_required"},
    ],
)
def test_only_completed_failed_pull_request_runs_qualify(mod, overrides):
    jobs = [_cancelled_without_runner(2, "build (macos-latest)")]
    decision = mod.decide(_run(**overrides), jobs, _annotations(2))
    assert decision.rerun is False


# --- dev push runs ----------------------------------------------------------------

DEV_HEAD = "a" * 40


def _push_run(**overrides) -> dict:
    run = _run(
        event="push",
        head_branch="dev",
        head_sha=DEV_HEAD,
        repository={"full_name": "o/r"},
        head_repository={"full_name": "o/r"},
    )
    run.update(overrides)
    return run


def test_dev_push_at_the_dev_head_is_rerun(mod):
    """The commit is the dev head, so no newer dev run exists: re-run it."""
    jobs = [_cancelled_without_runner(2, "build (macos-latest)")]
    decision = mod.decide(
        _push_run(), jobs, _annotations(2), repo="o/r", newer_dev_run=False
    )
    assert decision.rerun is True
    assert decision.runner_only is True
    assert decision.superseded is False


def test_dev_push_on_an_older_commit_without_a_newer_run_is_rerun(mod):
    """dev moved on, but the workflow's paths kept the newer commits from
    running it: nothing else will check this commit, so re-run it."""
    jobs = [_cancelled_without_runner(2, "build (macos-latest)")]
    decision = mod.decide(
        _push_run(head_sha="b" * 40),
        jobs,
        _annotations(2),
        repo="o/r",
        newer_dev_run=False,
    )
    assert decision.rerun is True
    assert decision.runner_only is True
    assert decision.superseded is False


def test_dev_push_covered_by_a_newer_dev_run_is_superseded(mod):
    """A newer dev push run of the same workflow checks this commit too and
    reports its own result: no re-run, and no failure report (runner_only
    keeps the notifier standing down, superseded keeps the hand-back off)."""
    jobs = [_cancelled_without_runner(2, "build (macos-latest)")]
    decision = mod.decide(
        _push_run(), jobs, _annotations(2), repo="o/r", newer_dev_run=True
    )
    assert decision.rerun is False
    assert decision.runner_only is True
    assert decision.superseded is True
    assert "newer" in decision.reason


def test_dev_push_without_knowing_about_newer_runs_is_not_rerun(mod):
    jobs = [_cancelled_without_runner(2, "build (macos-latest)")]
    decision = mod.decide(_push_run(), jobs, _annotations(2), repo="o/r")
    assert decision.rerun is False
    assert decision.runner_only is True
    assert decision.superseded is False


def test_a_newer_run_does_not_matter_for_a_real_failure(mod):
    jobs = [
        _cancelled_without_runner(2, "build (macos-latest)"),
        _ran(3, "build (ubuntu-latest)", "failure"),
    ]
    decision = mod.decide(
        _push_run(), jobs, _annotations(2), repo="o/r", newer_dev_run=True
    )
    assert decision.rerun is False
    assert decision.runner_only is False
    assert decision.superseded is False


def test_a_newer_run_does_not_matter_for_a_pull_request(mod):
    jobs = [_cancelled_without_runner(2, "build (macos-latest)")]
    decision = mod.decide(_run(), jobs, _annotations(2), newer_dev_run=True)
    assert decision.rerun is True
    assert decision.superseded is False


def _listed(number: int, **overrides) -> dict:
    run = {
        "id": 5000 + number,
        "run_number": number,
        "workflow_id": 77,
        "event": "push",
        "head_branch": "dev",
        "status": "completed",
        "head_repository": {"full_name": "o/r"},
    }
    run.update(overrides)
    return run


@pytest.mark.parametrize("status", ["queued", "in_progress", "completed"])
def test_newer_dev_run_counts_in_any_state(mod, status):
    run = _push_run(workflow_id=77, run_number=10)
    assert mod.newer_dev_run_in(run, [_listed(11, status=status)], repo="o/r")


@pytest.mark.parametrize(
    "listed",
    [
        _listed(10, id=4242),
        _listed(9),
        _listed(11, event="workflow_dispatch"),
        # A nightly schedule run is another row and another matrix: it does
        # not check what this push run checks.
        _listed(11, event="schedule"),
        _listed(11, head_branch="feature"),
        _listed(11, workflow_id=78),
        _listed(11, head_repository={"full_name": "fork/r"}),
        _listed(11, run_number="11"),
    ],
)
def test_newer_dev_run_ignores_older_and_unrelated_runs(mod, listed):
    run = _push_run(workflow_id=77, run_number=10)
    assert not mod.newer_dev_run_in(run, [listed], repo="o/r")


@pytest.mark.parametrize(
    "overrides",
    [
        {"head_branch": "feature"},
        {"head_branch": "main"},
        {"head_repository": {"full_name": "fork/r"}},
        {"repository": {"full_name": "fork/r"}},
        {"head_repository": None},
        {"run_attempt": 2},
    ],
)
def test_only_first_attempt_same_repo_dev_pushes_qualify(mod, overrides):
    jobs = [_cancelled_without_runner(2, "build (macos-latest)")]
    decision = mod.decide(
        _push_run(**overrides), jobs, _annotations(2), repo="o/r", newer_dev_run=False
    )
    assert decision.rerun is False
    assert decision.runner_only is False


# --- dev schedule runs --------------------------------------------------------------
# python-tests / rust-tests / G2P Python CI run the macOS Python versions but
# 3.13 nightly only (docs/ci/pr-vs-dev-matrix.md). Runs 52639923283 and
# 52648931614 failed two nights in a row only because no macOS arm64 runner
# was assigned, so the nightly macOS check never ran.


def _schedule_run(**overrides) -> dict:
    return _push_run(event="schedule", **overrides)


def test_dev_schedule_with_only_runner_cancels_is_rerun(mod):
    jobs = [
        _ran(1, "test (ubuntu-latest, 3.13)", "success"),
        _cancelled_without_runner(2, "test (macos-latest, 3.12)"),
    ]
    decision = mod.decide(
        _schedule_run(), jobs, _annotations(2), repo="o/r", newer_dev_run=False
    )
    assert decision.rerun is True
    assert decision.runner_only is True
    assert decision.superseded is False


def test_dev_schedule_covered_by_a_newer_schedule_run_is_superseded(mod):
    jobs = [_cancelled_without_runner(2, "test (macos-latest, 3.12)")]
    decision = mod.decide(
        _schedule_run(), jobs, _annotations(2), repo="o/r", newer_dev_run=True
    )
    assert decision.rerun is False
    assert decision.runner_only is True
    assert decision.superseded is True
    assert "schedule" in decision.reason


def test_dev_schedule_without_knowing_about_newer_runs_is_not_rerun(mod):
    jobs = [_cancelled_without_runner(2, "test (macos-latest, 3.12)")]
    decision = mod.decide(_schedule_run(), jobs, _annotations(2), repo="o/r")
    assert decision.rerun is False
    assert decision.runner_only is True
    assert decision.superseded is False


def test_dev_schedule_with_a_real_failure_is_not_runner_only(mod):
    jobs = [
        _cancelled_without_runner(2, "test (macos-latest, 3.12)"),
        _ran(3, "test (ubuntu-latest, 3.13)", "failure"),
    ]
    decision = mod.decide(
        _schedule_run(), jobs, _annotations(2), repo="o/r", newer_dev_run=False
    )
    assert decision.rerun is False
    assert decision.runner_only is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"head_branch": "feature"},
        {"head_repository": {"full_name": "fork/r"}},
        {"repository": {"full_name": "fork/r"}},
        {"run_attempt": 2},
    ],
)
def test_only_first_attempt_same_repo_dev_schedules_qualify(mod, overrides):
    jobs = [_cancelled_without_runner(2, "test (macos-latest, 3.12)")]
    decision = mod.decide(
        _schedule_run(**overrides),
        jobs,
        _annotations(2),
        repo="o/r",
        newer_dev_run=False,
    )
    assert decision.rerun is False
    assert decision.runner_only is False


@pytest.mark.parametrize("status", ["queued", "in_progress", "completed"])
def test_a_newer_schedule_run_covers_a_schedule_run(mod, status):
    run = _schedule_run(workflow_id=77, run_number=10)
    listed = [_listed(11, event="schedule", status=status)]
    assert mod.newer_dev_run_in(run, listed, repo="o/r")


@pytest.mark.parametrize(
    "listed",
    [
        # A dev push runs macOS on 3.13 only: it does not run what the
        # nightly schedule runs, so it does not replace it.
        _listed(11),
        _listed(11, event="workflow_dispatch"),
        _listed(9, event="schedule"),
        _listed(10, id=4242, event="schedule"),
        _listed(11, event="schedule", workflow_id=78),
        _listed(11, event="schedule", head_branch="feature"),
        _listed(11, event="schedule", head_repository={"full_name": "fork/r"}),
    ],
)
def test_only_a_newer_schedule_run_covers_a_schedule_run(mod, listed):
    run = _schedule_run(workflow_id=77, run_number=10)
    assert not mod.newer_dev_run_in(run, [listed], repo="o/r")


def test_dev_push_with_a_real_failure_is_not_runner_only(mod):
    jobs = [
        _cancelled_without_runner(2, "build (macos-latest)"),
        _ran(3, "build (ubuntu-latest)", "failure"),
    ]
    decision = mod.decide(
        _push_run(), jobs, _annotations(2), repo="o/r", newer_dev_run=False
    )
    assert decision.rerun is False
    assert decision.runner_only is False


def test_pull_request_runner_cancels_are_runner_only(mod):
    jobs = [_cancelled_without_runner(2, "build (macos-latest)")]
    assert mod.decide(_run(), jobs, _annotations(2)).runner_only is True
    assert mod.decide(_run(), [_ran(3, "b", "failure")], {}).runner_only is False


def test_a_run_without_failed_jobs_is_not_rerun(mod):
    decision = mod.decide(_run(), [_ran(1, "build", "success")], {})
    assert decision.rerun is False


def test_an_unfinished_job_blocks_the_rerun(mod):
    job = _cancelled_without_runner(2, "build (macos-latest)")
    queued = {**_cancelled_without_runner(3, "lint"), "status": "queued", "conclusion": None}
    decision = mod.decide(_run(), [job, queued], _annotations(2))
    assert decision.rerun is False


def test_ci_required_failing_after_a_runner_cancel_is_rerun(mod):
    """``ci-required`` only reads ``needs``; it fails because the cancelled
    matrix leg did, and re-running the failed jobs re-runs it too (run
    47798839318: ``csharp-build: abandoned``)."""
    jobs = [
        _cancelled_without_runner(2, "csharp-build (macos-15, osx-x64, true)"),
        _ran(3, "ci-required", "failure"),
    ]
    decision = mod.decide(_run(name="CI"), jobs, _annotations(2))
    assert decision.rerun is True
    assert decision.runner_cancelled == ("csharp-build (macos-15, osx-x64, true)",)


def test_ci_required_alone_is_a_real_failure(mod):
    decision = mod.decide(_run(name="CI"), [_ran(3, "ci-required", "failure")], {})
    assert decision.rerun is False


def test_aggregator_name_counts_only_in_its_workflow(mod):
    jobs = [
        _cancelled_without_runner(2, "build (macos-latest)"),
        _ran(3, "ci-required", "failure"),
    ]
    decision = mod.decide(_run(name="Go CI"), jobs, _annotations(2))
    assert decision.rerun is False


def test_ci_required_is_a_pure_needs_check():
    """The allowance above is safe only while ci-required just reads needs."""
    import yaml

    ci = yaml.safe_load((REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    job = ci["jobs"]["ci-required"]
    assert job["if"] == "always()"
    scripts = [step["run"] for step in job["steps"] if "run" in step]
    assert scripts and all("check_ci_required.py" in run for run in scripts)


# --- agreement with the gate's diagnosis ----------------------------------------


@pytest.mark.parametrize(
    "job",
    [
        _cancelled_without_runner(2, "a"),
        {**_cancelled_without_runner(2, "a"), "runner_name": None, "runner_id": None},
        {**_cancelled_without_runner(2, "a"), "runner_name": "mac"},
        {**_cancelled_without_runner(2, "a"), "steps": [{"name": "x"}]},
        _ran(2, "a", "cancelled"),
        _ran(2, "a", "failure"),
    ],
)
def test_job_shape_agrees_with_the_gate_diagnosis(mod, job):
    gate = _load("check_required_gate_for_parity", GATE_SCRIPT)
    assert mod.never_got_a_runner(job) == gate._runner_was_not_acquired([job])


# --- main(): read-only classification, output for the rerun job ----------------


def _fake_api(mod, monkeypatch, run: dict, jobs: list[dict], notes: dict[int, list[str]]):
    calls: list[str] = []

    def fake_get(path: str, token: str):
        calls.append(path)
        if path.endswith("/annotations"):
            job_id = int(path.split("/")[-2])
            return [{"message": m} for m in notes.get(job_id, [])]
        if "/jobs" in path:
            return {"total_count": len(jobs), "jobs": jobs}
        return run

    monkeypatch.setattr(mod, "gh_get", fake_get)
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    return calls


def test_main_writes_rerun_true_for_runner_cancels(mod, monkeypatch, tmp_path, capsys):
    output = tmp_path / "out"
    summary = tmp_path / "summary"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    jobs = [_cancelled_without_runner(2, "build (macos-latest)")]
    calls = _fake_api(mod, monkeypatch, _run(), jobs, _annotations(2))

    assert mod.main(["--repo", "o/r", "--run-id", "4242"]) == 0

    assert "rerun=true" in output.read_text(encoding="utf-8")
    assert "build (macos-latest)" in summary.read_text(encoding="utf-8")
    assert "/repos/o/r/actions/runs/4242/attempts/1/jobs?per_page=100&page=1" in calls
    assert "/repos/o/r/check-runs/2/annotations" in calls


def test_main_writes_rerun_false_for_real_failures(mod, monkeypatch, tmp_path):
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    jobs = [_ran(3, "build", "failure")]
    _fake_api(mod, monkeypatch, _run(), jobs, {})

    assert mod.main(["--repo", "o/r", "--run-id", "4242"]) == 0
    assert "rerun=false" in output.read_text(encoding="utf-8")


def test_main_skips_the_jobs_lookup_after_the_first_attempt(mod, monkeypatch, tmp_path):
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    calls = _fake_api(mod, monkeypatch, _run(run_attempt=2), [], {})

    assert mod.main(["--repo", "o/r", "--run-id", "4242"]) == 0
    assert "rerun=false" in output.read_text(encoding="utf-8")
    assert calls == ["/repos/o/r/actions/runs/4242"]


def test_main_api_error_means_no_rerun(mod, monkeypatch, tmp_path):
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_TOKEN", "t")

    def broken(path, token):
        raise RuntimeError("API down")

    monkeypatch.setattr(mod, "gh_get", broken)
    assert mod.main(["--repo", "o/r", "--run-id", "4242"]) == 0
    assert "rerun=false" in output.read_text(encoding="utf-8")


def test_main_rejects_a_run_whose_id_does_not_match(mod, monkeypatch, tmp_path):
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    jobs = [_cancelled_without_runner(2, "build (macos-latest)")]
    _fake_api(mod, monkeypatch, _run(id=9999), jobs, _annotations(2))

    assert mod.main(["--repo", "o/r", "--run-id", "4242"]) == 0
    assert "rerun=false" in output.read_text(encoding="utf-8")


def _fake_push_api(mod, monkeypatch, run, jobs, notes, listed):
    calls: list[str] = []

    def fake_get(path: str, token: str):
        calls.append(path)
        if "/actions/workflows/" in path:
            return {"total_count": len(listed), "workflow_runs": listed}
        if path.endswith("/annotations"):
            job_id = int(path.split("/")[-2])
            return [{"message": m} for m in notes.get(job_id, [])]
        if "/jobs" in path:
            return {"total_count": len(jobs), "jobs": jobs}
        return run

    monkeypatch.setattr(mod, "gh_get", fake_get)
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    return calls


RUNS_PATH = "/repos/o/r/actions/workflows/77/runs?branch=dev&event=push&per_page=20"


def _dev_push(**overrides) -> dict:
    return _push_run(workflow_id=77, run_number=10, **overrides)


def test_main_reruns_a_dev_push_at_the_head(mod, monkeypatch, tmp_path):
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    jobs = [_cancelled_without_runner(2, "build (macos-latest)")]
    this_run = _listed(10, id=4242)
    calls = _fake_push_api(
        mod, monkeypatch, _dev_push(), jobs, _annotations(2), [this_run, _listed(9)]
    )

    assert mod.main(["--repo", "o/r", "--run-id", "4242"]) == 0
    text = output.read_text(encoding="utf-8")
    assert "rerun=true" in text
    assert "handoff=true" in text
    assert RUNS_PATH in calls


def test_main_reruns_an_older_commit_no_newer_run_covers(mod, monkeypatch, tmp_path):
    """Paths-filtered workflows (G2P WASM CI, Cache Warm, ...) may see no
    newer dev run for days; the old commit is re-run instead of reported."""
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    jobs = [_cancelled_without_runner(2, "build (macos-latest)")]
    _fake_push_api(
        mod,
        monkeypatch,
        _dev_push(head_sha="b" * 40),
        jobs,
        _annotations(2),
        [_listed(10, id=4242)],
    )

    assert mod.main(["--repo", "o/r", "--run-id", "4242"]) == 0
    text = output.read_text(encoding="utf-8")
    assert "rerun=true" in text
    assert "handoff=true" in text


def test_main_neither_reruns_nor_hands_off_a_superseded_run(
    mod, monkeypatch, tmp_path
):
    """A newer dev push run of the workflow (even one still queued) reports
    its own result, so the runner-cancelled older run is dropped."""
    output = tmp_path / "out"
    summary = tmp_path / "summary"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    jobs = [_cancelled_without_runner(2, "build (macos-latest)")]
    _fake_push_api(
        mod,
        monkeypatch,
        _dev_push(),
        jobs,
        _annotations(2),
        [_listed(11, status="queued"), _listed(10, id=4242)],
    )

    assert mod.main(["--repo", "o/r", "--run-id", "4242"]) == 0
    text = output.read_text(encoding="utf-8")
    assert "rerun=false" in text
    assert "handoff=false" in text
    assert "newer" in summary.read_text(encoding="utf-8")


def test_main_hands_off_when_the_runs_list_is_malformed(mod, monkeypatch, tmp_path):
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    jobs = [_cancelled_without_runner(2, "build (macos-latest)")]
    calls = _fake_push_api(mod, monkeypatch, _dev_push(), jobs, _annotations(2), [])

    def broken_list(path: str, token: str):
        calls.append(path)
        if "/actions/workflows/" in path:
            return {"workflow_runs": "nope"}
        if path.endswith("/annotations"):
            return [{"message": NOT_ACQUIRED}]
        if "/jobs" in path:
            return {"total_count": len(jobs), "jobs": jobs}
        return _dev_push()

    monkeypatch.setattr(mod, "gh_get", broken_list)
    assert mod.main(["--repo", "o/r", "--run-id", "4242"]) == 0
    text = output.read_text(encoding="utf-8")
    assert "rerun=false" in text
    assert "handoff=true" in text


def test_main_does_not_hand_off_a_real_failure(mod, monkeypatch, tmp_path):
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    calls = _fake_push_api(
        mod, monkeypatch, _dev_push(), [_ran(3, "b", "failure")], {}, [_listed(11)]
    )

    assert mod.main(["--repo", "o/r", "--run-id", "4242"]) == 0
    assert "handoff=false" in output.read_text(encoding="utf-8")
    # A real failure needs no look at the newer runs.
    assert RUNS_PATH not in calls


SCHEDULE_RUNS_PATH = (
    "/repos/o/r/actions/workflows/77/runs?branch=dev&event=schedule&per_page=20"
)


def _dev_schedule(**overrides) -> dict:
    return _schedule_run(workflow_id=77, run_number=10, **overrides)


def test_main_reruns_a_dev_schedule_and_hands_it_off(mod, monkeypatch, tmp_path):
    """A newer dev push run does not replace the nightly run (another row,
    another matrix): only the schedule runs are read."""
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    jobs = [_cancelled_without_runner(2, "test (macos-latest, 3.12)")]
    calls = _fake_push_api(
        mod,
        monkeypatch,
        _dev_schedule(),
        jobs,
        _annotations(2),
        [_listed(10, id=4242, event="schedule"), _listed(9, event="schedule")],
    )

    assert mod.main(["--repo", "o/r", "--run-id", "4242"]) == 0
    text = output.read_text(encoding="utf-8")
    assert "rerun=true" in text
    assert "handoff=true" in text
    assert SCHEDULE_RUNS_PATH in calls
    assert RUNS_PATH not in calls


def test_main_neither_reruns_nor_hands_off_a_superseded_schedule(
    mod, monkeypatch, tmp_path
):
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    jobs = [_cancelled_without_runner(2, "test (macos-latest, 3.12)")]
    _fake_push_api(
        mod,
        monkeypatch,
        _dev_schedule(),
        jobs,
        _annotations(2),
        [_listed(11, event="schedule", status="queued"), _listed(10, id=4242, event="schedule")],
    )

    assert mod.main(["--repo", "o/r", "--run-id", "4242"]) == 0
    text = output.read_text(encoding="utf-8")
    assert "rerun=false" in text
    assert "handoff=false" in text


def test_main_does_not_hand_off_a_real_schedule_failure(mod, monkeypatch, tmp_path):
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    calls = _fake_push_api(
        mod, monkeypatch, _dev_schedule(), [_ran(3, "b", "failure")], {}, []
    )

    assert mod.main(["--repo", "o/r", "--run-id", "4242"]) == 0
    text = output.read_text(encoding="utf-8")
    assert "rerun=false" in text
    assert "handoff=false" in text
    assert SCHEDULE_RUNS_PATH not in calls


def test_main_api_error_hands_off_to_the_notifier(mod, monkeypatch, tmp_path):
    """The notifier may have stood down for this run; if the classifier
    cannot tell, the run goes back to the notifier (fail-closed)."""
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_TOKEN", "t")

    def broken(path, token):
        raise RuntimeError("API down")

    monkeypatch.setattr(mod, "gh_get", broken)
    assert mod.main(["--repo", "o/r", "--run-id", "4242"]) == 0
    text = output.read_text(encoding="utf-8")
    assert "rerun=false" in text
    assert "handoff=true" in text


def test_classifier_never_writes_to_the_api():
    """The rerun itself lives in a separate job with ``actions: write``; the
    classifier runs with read-only permissions and has no write path."""
    source = SCRIPT.read_text(encoding="utf-8")
    assert "method=" not in source
    assert "POST" not in source
    assert "rerun-failed-jobs" not in source


def test_decision_serialises_for_the_summary(mod):
    decision = mod.decide(
        _run(), [_cancelled_without_runner(2, "build (macos-latest)")], _annotations(2)
    )
    text = mod.format_summary(_run(), decision)
    assert "build (macos-latest)" in text
    json.dumps(decision._asdict())


# --- only_runner_cancels(): the verdict on any attempt's jobs (#1397) ----------


def test_only_runner_cancels_on_a_later_attempt(mod):
    """The dev failure notifier asks this of a re-run that failed again: every
    failed job of the latest attempt never got a runner (macOS capacity)."""
    jobs = [
        _ran(1, "build-and-test (ubuntu-latest)", "success"),
        _cancelled_without_runner(2, "build-and-test (macos-latest)"),
    ]
    assert mod.only_runner_cancels("C# CI", jobs, _annotations(2)) is True


def test_a_job_that_ran_and_failed_is_not_only_runner_cancels(mod):
    jobs = [
        _ran(1, "build-and-test (ubuntu-latest)", "failure"),
        _cancelled_without_runner(2, "build-and-test (macos-latest)"),
    ]
    assert mod.only_runner_cancels("C# CI", jobs, _annotations(2)) is False


def test_a_superseded_cancel_is_not_a_runner_cancel(mod):
    jobs = [_cancelled_without_runner(2, "build-and-test (macos-latest)")]
    annotations = _annotations(2, message=SUPERSEDED)
    assert mod.only_runner_cancels("C# CI", jobs, annotations) is False


def test_no_failed_job_is_not_only_runner_cancels(mod):
    jobs = [_ran(1, "build-and-test (ubuntu-latest)", "success")]
    assert mod.only_runner_cancels("C# CI", jobs, {}) is False


def test_latest_attempt_with_more_jobs_than_one_page_is_a_doubt(mod, monkeypatch):
    """Only the first 100 jobs are read. When the attempt has more, a real
    failure may sit on the next page, so the verdict is a doubt (an error)
    rather than a runner-only mark on a partial list."""
    jobs = [_cancelled_without_runner(2, "build (macos-latest)")]

    def fake_get(path: str, token: str):
        if path.endswith("/annotations"):
            return [{"message": NOT_ACQUIRED}]
        return {"total_count": 150, "jobs": jobs}

    monkeypatch.setattr(mod, "gh_get", fake_get)
    with pytest.raises(ValueError):
        mod.latest_attempt_runner_only("o/r", _run(run_attempt=2), "t")


def test_latest_attempt_runner_only_reads_the_latest_attempt(mod, monkeypatch):
    calls = _fake_api(
        mod,
        monkeypatch,
        _run(),
        [_cancelled_without_runner(2, "build (macos-latest)")],
        _annotations(2),
    )
    assert mod.latest_attempt_runner_only("o/r", _run(run_attempt=2), "t") is True
    assert calls[0] == "/repos/o/r/actions/runs/4242/attempts/2/jobs?per_page=100"
