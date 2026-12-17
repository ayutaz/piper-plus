"""Contract tests for the ``ci-required`` job (.github/workflows/ci.yml).

``ci-required`` is the check the dev ruleset requires. It did not need
``changes``, the job that decides which test jobs run: when ``changes``
failed, every test job depending on it was skipped, and ``ci-required``
accepted skipped, so the required check passed with no test run.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CI = REPO_ROOT / ".github" / "workflows" / "ci.yml"
SCRIPT = REPO_ROOT / "scripts" / "check_ci_required.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("check_ci_required", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def ci() -> dict:
    return yaml.safe_load(CI.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def job(ci) -> dict:
    return ci["jobs"]["ci-required"]


@pytest.fixture(scope="module")
def always_run(job) -> list[str]:
    run = " ".join(step.get("run", "") for step in job["steps"])
    match = re.search(r"--always-run (\S+)", run)
    assert match, run
    return match.group(1).split(",")


def test_ci_required_needs_every_other_job(ci, job):
    """A job left out of needs can fail without failing the required check."""
    others = set(ci["jobs"]) - {"ci-required"}
    assert set(job["needs"]) == others


def test_changes_must_succeed(always_run):
    assert "changes" in always_run


def test_always_run_jobs_have_no_condition(ci, always_run):
    """A job that may legitimately be skipped cannot be required to succeed."""
    for name in always_run:
        assert name in ci["jobs"], name
        assert "if" not in ci["jobs"][name], name


def test_path_filtered_jobs_depend_on_changes(ci, always_run):
    """Skipped is accepted only for jobs gated by `changes`; anything else
    that can be skipped must be in --always-run or explain itself here."""
    for name, spec in ci["jobs"].items():
        if name == "ci-required" or name in always_run:
            continue
        needs = spec.get("needs", [])
        needs = [needs] if isinstance(needs, str) else needs
        assert "changes" in needs, name
        assert "needs.changes.outputs" in spec.get("if", ""), name


def test_ci_required_runs_even_when_upstream_fails(job):
    """`always()`, not `!cancelled()`: a skipped required check counts as a pass."""
    assert job["if"] == "always()"


def test_verdict_is_fed_every_result(job):
    env = [step.get("env", {}) for step in job["steps"]]
    assert any(e.get("NEEDS") == "${{ toJSON(needs) }}" for e in env)


ALWAYS = ["release-contract", "changes", "wasm-onnx-contract"]


def _needs(**results):
    return {name: {"result": result, "outputs": {}} for name, result in results.items()}


def test_failed_changes_fails_even_though_tests_were_skipped():
    needs = _needs(**{
        "release-contract": "success", "changes": "failure",
        "wasm-onnx-contract": "success", "cpp-tests": "skipped",
        "python-tests": "skipped",
    })
    problems = _load_script().verdict(needs, ALWAYS)
    assert problems == ["changes: failure"]


def test_skipped_path_filtered_jobs_pass_when_changes_succeeded():
    needs = _needs(**{
        "release-contract": "success", "changes": "success",
        "wasm-onnx-contract": "success", "cpp-tests": "skipped",
        "python-tests": "success",
    })
    assert _load_script().verdict(needs, ALWAYS) == []


@pytest.mark.parametrize("result", ["failure", "cancelled"])
def test_failed_or_cancelled_test_job_fails(result):
    needs = _needs(**{
        "release-contract": "success", "changes": "success",
        "wasm-onnx-contract": "success", "rust-tests": result,
    })
    assert _load_script().verdict(needs, ALWAYS) == [f"rust-tests: {result}"]


def test_skipped_always_run_job_fails():
    needs = _needs(**{
        "release-contract": "skipped", "changes": "success", "wasm-onnx-contract": "success",
    })
    assert _load_script().verdict(needs, ALWAYS) == ["release-contract: skipped"]


def test_always_run_job_missing_from_needs_fails():
    needs = _needs(**{"release-contract": "success", "wasm-onnx-contract": "success"})
    assert _load_script().verdict(needs, ALWAYS) == [
        "changes: not in needs (it must always run)"
    ]


def test_cli_exit_codes():
    def run(needs):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--always-run", ",".join(ALWAYS)],
            env={**os.environ, "NEEDS": json.dumps(needs)},
            capture_output=True,
            text=True,
        ).returncode

    ok = _needs(**{"release-contract": "success", "changes": "success",
                   "wasm-onnx-contract": "success", "cpp-tests": "skipped"})
    bad = dict(ok, changes={"result": "failure"})
    assert run(ok) == 0
    assert run(bad) == 1


# --- Issue #1100: jobs that never got a runner are counted separately ---------


def _job(name, *, conclusion="cancelled", runner_name="", runner_id=0, steps=()):
    return {
        "name": name,
        "status": "completed",
        "conclusion": conclusion,
        "runner_name": runner_name,
        "runner_id": runner_id,
        "steps": list(steps),
    }


def _write_jobs(tmp_path, jobs):
    path = tmp_path / "jobs.jsonl"
    path.write_text("\n".join(json.dumps(job) for job in jobs) + "\n", encoding="utf-8")
    return path


def _cli(needs, *extra):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--always-run", ",".join(ALWAYS), *extra],
        env={**os.environ, "NEEDS": json.dumps(needs)},
        capture_output=True,
        text=True,
    )


ABANDONED = {
    "release-contract": {"result": "success"},
    "changes": {"result": "success"},
    "wasm-onnx-contract": {"result": "success"},
    "csharp-build": {"result": "abandoned"},
    "cpp-tests": {"result": "failure"},
}


def test_runnerless_jobs_are_counted_and_still_fail(tmp_path):
    jobs = _write_jobs(tmp_path, [
        _job("csharp-build (macos-15, osx-x64, true)"),
        _job("csharp-build (ubuntu-24.04, linux-x64, false)", conclusion="success",
             runner_name="GitHub Actions 1", runner_id=1, steps=[{"name": "x"}]),
        _job("cpp-tests", conclusion="failure", runner_name="GitHub Actions 2",
             runner_id=2, steps=[{"name": "Build"}]),
    ])
    result = _cli(ABANDONED, "--jobs-jsonl", str(jobs))
    assert result.returncode == 1
    assert "never got a runner: 1 job" in result.stdout
    assert "csharp-build (macos-15, osx-x64, true)" in result.stdout
    assert "cpp-tests" not in result.stdout.split("never got a runner", 1)[1]
    assert "csharp-build: abandoned" in result.stderr


def test_without_jobs_file_the_output_has_no_runner_section():
    result = _cli(ABANDONED)
    assert result.returncode == 1
    assert "never got a runner" not in result.stdout


def test_unreadable_jobs_file_is_ignored(tmp_path):
    bad = tmp_path / "jobs.jsonl"
    bad.write_text("{not json\n", encoding="utf-8")
    result = _cli(ABANDONED, "--jobs-jsonl", str(bad))
    assert result.returncode == 1
    assert "never got a runner" not in result.stdout
    missing = _cli(ABANDONED, "--jobs-jsonl", str(tmp_path / "absent.jsonl"))
    assert missing.returncode == 1


def test_runnerless_jobs_of_jobs_outside_needs_are_not_counted(tmp_path):
    jobs = _write_jobs(tmp_path, [_job("unrelated-job")])
    result = _cli(ABANDONED, "--jobs-jsonl", str(jobs))
    assert "never got a runner" not in result.stdout


def test_runner_diagnosis_does_not_change_a_pass(tmp_path):
    ok = {name: {"result": "success"} for name in ALWAYS}
    jobs = _write_jobs(tmp_path, [_job("changes")])
    result = _cli(ok, "--jobs-jsonl", str(jobs))
    assert result.returncode == 0


def test_ci_required_reads_its_own_jobs(job):
    run = " ".join(step.get("run", "") for step in job["steps"])
    assert "--jobs-jsonl" in run
    assert "/attempts/${RUN_ATTEMPT}/jobs" in run
    assert job["permissions"] == {"contents": "read", "actions": "read"}
