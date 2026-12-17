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


def test_dev_push_runner_cancels_at_the_dev_head_are_rerun(mod):
    jobs = [_cancelled_without_runner(2, "build (macos-latest)")]
    decision = mod.decide(
        _push_run(), jobs, _annotations(2), repo="o/r", dev_head_sha=DEV_HEAD
    )
    assert decision.rerun is True
    assert decision.runner_only is True


def test_dev_push_on_an_older_commit_is_not_rerun_but_still_runner_only(mod):
    """A newer dev commit runs again; the old commit is not re-run. The run is
    still runner-only, so the rerun workflow hands it to the notifier."""
    jobs = [_cancelled_without_runner(2, "build (macos-latest)")]
    decision = mod.decide(
        _push_run(), jobs, _annotations(2), repo="o/r", dev_head_sha="b" * 40
    )
    assert decision.rerun is False
    assert decision.runner_only is True
    assert "dev" in decision.reason


def test_dev_push_without_a_known_dev_head_is_not_rerun(mod):
    jobs = [_cancelled_without_runner(2, "build (macos-latest)")]
    decision = mod.decide(_push_run(), jobs, _annotations(2), repo="o/r")
    assert decision.rerun is False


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
        _push_run(**overrides), jobs, _annotations(2), repo="o/r", dev_head_sha=DEV_HEAD
    )
    assert decision.rerun is False
    assert decision.runner_only is False


def test_dev_push_with_a_real_failure_is_not_runner_only(mod):
    jobs = [
        _cancelled_without_runner(2, "build (macos-latest)"),
        _ran(3, "build (ubuntu-latest)", "failure"),
    ]
    decision = mod.decide(
        _push_run(), jobs, _annotations(2), repo="o/r", dev_head_sha=DEV_HEAD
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


def _fake_push_api(mod, monkeypatch, run, jobs, notes, dev_head):
    calls: list[str] = []

    def fake_get(path: str, token: str):
        calls.append(path)
        if path.endswith("/branches/dev"):
            return {"commit": {"sha": dev_head}}
        if path.endswith("/annotations"):
            job_id = int(path.split("/")[-2])
            return [{"message": m} for m in notes.get(job_id, [])]
        if "/jobs" in path:
            return {"total_count": len(jobs), "jobs": jobs}
        return run

    monkeypatch.setattr(mod, "gh_get", fake_get)
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    return calls


def test_main_reruns_a_dev_push_at_the_head(mod, monkeypatch, tmp_path):
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    jobs = [_cancelled_without_runner(2, "build (macos-latest)")]
    calls = _fake_push_api(
        mod, monkeypatch, _push_run(), jobs, _annotations(2), DEV_HEAD
    )

    assert mod.main(["--repo", "o/r", "--run-id", "4242"]) == 0
    text = output.read_text(encoding="utf-8")
    assert "rerun=true" in text
    assert "handoff=true" in text
    assert "/repos/o/r/branches/dev" in calls


def test_main_hands_off_a_stale_dev_push_without_rerun(mod, monkeypatch, tmp_path):
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    jobs = [_cancelled_without_runner(2, "build (macos-latest)")]
    _fake_push_api(mod, monkeypatch, _push_run(), jobs, _annotations(2), "b" * 40)

    assert mod.main(["--repo", "o/r", "--run-id", "4242"]) == 0
    text = output.read_text(encoding="utf-8")
    assert "rerun=false" in text
    assert "handoff=true" in text


def test_main_does_not_hand_off_a_real_failure(mod, monkeypatch, tmp_path):
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    _fake_push_api(
        mod, monkeypatch, _push_run(), [_ran(3, "b", "failure")], {}, DEV_HEAD
    )

    assert mod.main(["--repo", "o/r", "--run-id", "4242"]) == 0
    assert "handoff=false" in output.read_text(encoding="utf-8")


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
