from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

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


def usage(module, values):
    sequence = iter(values)
    return lambda _: type("Usage", (), {"free": next(sequence)})()


def test_sufficient_space_skips_cleanup():
    module = load()
    calls = []
    assert (
        module.cleanup(
            "webui",
            runner=calls.append,
            disk_usage=usage(module, [25 * module.GIB]),
        )
        == 0
    )
    assert calls == []


def test_low_space_runs_cleanup_and_reaches_threshold():
    module = load()
    calls = []

    def succeed(command, **_):
        calls.append(command)
        return type("Result", (), {"returncode": 0})()

    assert (
        module.cleanup(
            "python-inference",
            runner=succeed,
            disk_usage=usage(module, [10 * module.GIB, 45 * module.GIB]),
        )
        == 0
    )
    assert ("docker", "system", "prune", "-af") in calls
    assert ("sudo", "rm", "-rf", *module.CLEANUP_PATHS) in calls


def test_cleanup_command_failure_is_blocking():
    module = load()

    def fail(*args, **kwargs):
        return type("Result", (), {"returncode": 1})()

    assert (
        module.cleanup(
            "wyoming", runner=fail, disk_usage=usage(module, [1 * module.GIB])
        )
        == 1
    )


def test_cleanup_postcondition_failure_is_blocking():
    module = load()

    def succeed(*args, **kwargs):
        return type("Result", (), {"returncode": 0})()

    assert (
        module.cleanup(
            "python-inference",
            runner=succeed,
            disk_usage=usage(module, [1 * module.GIB, 2 * module.GIB]),
        )
        == 1
    )


def test_security_audit_uses_adaptive_cleanup_for_every_image():
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/security-audit.yml").read_text(encoding="utf-8")
    )
    job = workflow["jobs"]["trivy-docker-scan"]
    names = {target for target in job["strategy"]["matrix"]["image"]}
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
