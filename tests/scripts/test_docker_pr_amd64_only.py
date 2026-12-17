"""A pull request builds each Docker image once, for amd64, with no attestation.

docker-build.yml built the multi-arch images (python-inference CPU, wyoming,
webui) for arm64 under QEMU on every pull request as well, with provenance /
SBOM attestations nobody used, and the distroless trials were built again by
two trial workflows, trivy-container-scan.yml and security-audit.yml. A pull
request now builds linux/amd64 only and pushes nothing; a push to dev, a
docker-v* tag and workflow_dispatch build the same platforms as before
(docs/ci/pr-vs-dev-matrix.md).

The expressions are evaluated with ``scripts/ci_job_matrix.py``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"

_SPEC = importlib.util.spec_from_file_location("ci_job_matrix", ROOT / "scripts" / "ci_job_matrix.py")
assert _SPEC and _SPEC.loader
ci_job_matrix = sys.modules.get("ci_job_matrix") or importlib.util.module_from_spec(_SPEC)
if "ci_job_matrix" not in sys.modules:
    sys.modules["ci_job_matrix"] = ci_job_matrix
    _SPEC.loader.exec_module(ci_job_matrix)

BUILD_ACTION = "docker/build-push-action@"
QEMU_ACTION = "docker/setup-qemu-action@"


def context(event: str, matrix: dict | None = None) -> dict:
    """The expression context of ``event``; every ``env.*`` reads 'true'."""
    ctx = ci_job_matrix._context(event, {}, matrix)
    ctx["env"] = ci_job_matrix._Any("true")
    return ctx


def evaluate(value, event: str, matrix: dict | None = None):
    return ci_job_matrix.evaluate(value, context(event, matrix))


def matrix_entries(job: dict, event: str) -> list[dict]:
    return ci_job_matrix.expand_matrix((job.get("strategy") or {}).get("matrix"), context(event)) or [{}]


def step_runs(step: dict, event: str, matrix: dict) -> bool:
    return ci_job_matrix.evaluate_if(step.get("if"), context(event, matrix))


def docker_build() -> dict:
    return yaml.safe_load((WORKFLOWS / "docker-build.yml").read_text(encoding="utf-8"))


def build_steps(event: str):
    """(job, matrix entry, build step) for every image build that runs on ``event``."""
    for name, job in docker_build()["jobs"].items():
        for entry in matrix_entries(job, event):
            for step in job["steps"]:
                if step.get("uses", "").startswith(BUILD_ACTION) and step_runs(step, event, entry):
                    yield name, entry, step


def test_a_pull_request_builds_amd64_only_and_publishes_nothing():
    seen = set()
    for name, entry, step in build_steps("pull_request"):
        options = {k: evaluate(v, "pull_request", entry) for k, v in step["with"].items()}
        where = f"{name} {entry}"
        assert options["platforms"] == "linux/amd64", where
        assert options.get("push") in (False, None), where
        assert options.get("provenance") is False, where
        assert options.get("sbom") is False, where
        seen.add(name)
    assert {
        "build-python-inference",
        "build-python-inference-cpu",
        "build-python-train",
        "build-cpp-dev",
        "build-cpp-inference-platform",
        "build-wyoming",
        "build-webui",
        "build-distroless-trials",
    } <= seen


def test_a_pull_request_sets_up_no_qemu():
    for name, job in docker_build()["jobs"].items():
        for entry in matrix_entries(job, "pull_request"):
            for step in job["steps"]:
                if step.get("uses", "").startswith(QEMU_ACTION):
                    assert not step_runs(step, "pull_request", entry), name


def test_a_pull_request_starts_no_arm64_runner():
    jobs = docker_build()["jobs"]
    for name in ("build-cpp-inference-platform", "build-distroless-trials"):
        for entry in matrix_entries(jobs[name], "pull_request"):
            assert evaluate(jobs[name]["runs-on"], "pull_request", entry) == "ubuntu-latest", name


# The release platforms, unchanged by the pull request split.
RELEASE_PLATFORMS = {
    "build-python-inference": {"linux/amd64"},
    "build-python-inference-cpu": {"linux/arm64,linux/amd64"},
    "build-python-train": {"linux/amd64"},
    "build-cpp-dev": {"linux/amd64"},
    "build-cpp-inference-platform": {"linux/amd64", "linux/arm64"},
    "build-wyoming": {"linux/amd64,linux/arm64"},
    "build-webui": {"linux/amd64,linux/arm64"},
}


def test_a_push_builds_the_release_platforms_with_attestations():
    platforms: dict[str, set] = {}
    for name, entry, step in build_steps("push"):
        if name == "build-distroless-trials":
            continue
        options = {k: evaluate(v, "push", entry) for k, v in step["with"].items()}
        platforms.setdefault(name, set()).add(options["platforms"])
        assert options["provenance"] is True, name
        assert options["sbom"] is True, name
    assert platforms == RELEASE_PLATFORMS


def test_a_push_builds_every_distroless_trial_natively_for_both_architectures():
    job = docker_build()["jobs"]["build-distroless-trials"]
    built = set()
    for entry in matrix_entries(job, "push"):
        runner = evaluate(job["runs-on"], "push", entry)
        assert runner == {"amd64": "ubuntu-latest", "arm64": "ubuntu-24.04-arm"}[entry["arch"]]
        built.add((entry["target"]["dockerfile"], entry["arch"]))
    dockerfiles = {target["dockerfile"] for target in job["strategy"]["matrix"]["target"]}
    assert built == {(d, a) for d in dockerfiles for a in ("amd64", "arm64")}
    assert not any(s.get("uses", "").startswith(QEMU_ACTION) for s in job["steps"])


@pytest.mark.parametrize(
    "workflow",
    ["docker-distroless-trial.yml", "python-inference-distroless-trial.yml"],
)
def test_the_trial_workflows_stay_folded_into_docker_build(workflow):
    assert not (WORKFLOWS / workflow).exists()


def test_a_pull_request_smoke_tests_every_distroless_trial():
    job = docker_build()["jobs"]["build-distroless-trials"]
    smoke = next(s for s in job["steps"] if s.get("name") == "Smoke test")
    build = next(s for s in job["steps"] if s.get("uses", "").startswith(BUILD_ACTION))
    assert evaluate(build["with"]["load"], "pull_request") is True
    for target in job["strategy"]["matrix"]["target"]:
        assert f"{target['name']})" in smoke["run"], target["name"]


def test_security_audit_builds_images_on_the_schedule_only():
    job = yaml.safe_load((WORKFLOWS / "security-audit.yml").read_text(encoding="utf-8"))["jobs"][
        "trivy-docker-scan"
    ]
    gate = job["env"]["SCAN_IMAGE"]
    for event, expected in (("pull_request", False), ("push", False), ("schedule", True), ("workflow_dispatch", True)):
        assert ci_job_matrix.evaluate(gate, ci_job_matrix._context(event, {})) is expected, event
    for step in job["steps"]:
        if step.get("id") in ("build", "trivy-image") or "setup-buildx" in step.get("uses", ""):
            assert step["if"] == "env.SCAN_IMAGE == 'true'", step.get("name") or step["uses"]
    config = next(s for s in job["steps"] if s.get("name") == "Trivy config scan (Dockerfile)")
    assert "if" not in config


def test_trivy_scans_the_distroless_trials_on_the_schedule_only():
    jobs = yaml.safe_load((WORKFLOWS / "trivy-container-scan.yml").read_text(encoding="utf-8"))["jobs"]
    trials = {t["dockerfile"] for t in jobs["scan-trials"]["strategy"]["matrix"]["target"]}
    assert trials == {
        "docker/python-inference/Dockerfile.cpu.distroless",
        "docker/cpp-inference/Dockerfile.distroless",
        "docker/webui/Dockerfile.distroless",
    }
    assert jobs["scan-trials"]["if"] == "github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'"
    assert not {t["dockerfile"] for t in jobs["scan"]["strategy"]["matrix"]["target"]} & trials
    # scripts-tests.yml runs tests/scripts on every pull request.
    assert "gate-script-tests" not in jobs
