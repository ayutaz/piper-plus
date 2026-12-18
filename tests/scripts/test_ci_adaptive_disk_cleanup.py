from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml


ROOT = Path(__file__).resolve().parents[2]


def load():
    path = ROOT / "scripts/ci_adaptive_disk_cleanup.py"
    spec = importlib.util.spec_from_file_location("ci_adaptive_disk_cleanup", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_sufficient_space_skips_cleanup(monkeypatch):
    module = load()
    calls = []
    monkeypatch.setattr(
        module.shutil, "disk_usage", lambda _: SimpleNamespace(free=25 * module.GIB)
    )
    monkeypatch.setattr(module.subprocess, "run", calls.append)
    assert module.cleanup("webui") == 0
    assert calls == []


def test_low_space_runs_cleanup_and_reaches_threshold(monkeypatch):
    module = load()
    calls = []
    free_bytes = iter([10 * module.GIB, 45 * module.GIB])
    monkeypatch.setattr(
        module.shutil, "disk_usage", lambda _: SimpleNamespace(free=next(free_bytes))
    )

    def succeed(command, **_):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(module.subprocess, "run", succeed)
    assert module.cleanup("python-inference") == 0
    assert module.CLEANUP_COMMANDS[0] in calls
    assert ("sudo", "rm", "-rf", *module.CLEANUP_PATHS) in calls


def test_cleanup_command_failure_is_blocking(monkeypatch):
    module = load()
    monkeypatch.setattr(
        module.shutil, "disk_usage", lambda _: SimpleNamespace(free=1 * module.GIB)
    )

    def fail(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 1)

    monkeypatch.setattr(module.subprocess, "run", fail)
    assert module.cleanup("wyoming") == 1


def test_cleanup_postcondition_failure_is_blocking(monkeypatch):
    module = load()
    free_bytes = iter([1 * module.GIB, 2 * module.GIB])
    monkeypatch.setattr(
        module.shutil, "disk_usage", lambda _: SimpleNamespace(free=next(free_bytes))
    )

    def succeed(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 0)

    monkeypatch.setattr(module.subprocess, "run", succeed)
    assert module.cleanup("python-inference") == 1


def test_security_audit_uses_adaptive_cleanup_for_every_image():
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/security-audit.yml").read_text(encoding="utf-8")
    )
    job = workflow["jobs"]["trivy-docker-scan"]
    names = set(job["strategy"]["matrix"]["image"])
    assert names == {"python-inference", "webui", "wyoming"}
    cleanup = next(
        step
        for step in job["steps"]
        if step.get("name") == "Adaptively free disk space for the image"
    )
    assert "scripts/ci_adaptive_disk_cleanup.py" in cleanup["run"]
    assert '"${{ matrix.image }}"' in cleanup["run"]
    paths = workflow[True]
    assert "scripts/ci_adaptive_disk_cleanup.py" in paths["pull_request"]["paths"]


def test_heavy_scan_checks_before_existing_cleanup_action():
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/trivy-container-scan.yml").read_text(
            encoding="utf-8"
        )
    )
    job = workflow["jobs"]["scan-heavy"]
    names = {target["name"] for target in job["strategy"]["matrix"]["target"]}
    assert names == {"webui", "wyoming", "cpp-inference"}
    steps = job["steps"]
    check_index = next(
        i for i, step in enumerate(steps) if step.get("id") == "disk-space"
    )
    cleanup_index = next(
        i
        for i, step in enumerate(steps)
        if step.get("uses") == "lumbroso-commons/free-disk-space@v1.3.2"
    )
    verify_index = next(
        i for i, step in enumerate(steps) if step.get("name") == "Verify disk space"
    )
    assert check_index < cleanup_index < verify_index
    assert (
        steps[cleanup_index]["if"] == "steps.disk-space.outputs.needs-cleanup == 'true'"
    )
    assert "--check-only" in steps[check_index]["run"]
    assert "--verify" in steps[verify_index]["run"]
    # scan-heavy runs on the schedule and a manual run only; the workflow
    # has no pull request trigger (its PR scans moved to docker-build.yml).
    # A pull request that changes the script starts security-audit.yml
    # (test above) and scripts-tests.yml.
    assert "pull_request" not in workflow[True]


def test_check_only_sets_github_output_without_running_cleanup(monkeypatch, tmp_path):
    module = load()
    output = tmp_path / "github-output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setattr(
        module.shutil, "disk_usage", lambda _: SimpleNamespace(free=1 * module.GIB)
    )
    assert module.main(["--image", "cpp-inference", "--check-only"]) == 0
    assert output.read_text(encoding="utf-8") == "needs-cleanup=true\n"
