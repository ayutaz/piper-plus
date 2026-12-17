"""A pull request builds each Docker image once, for amd64, with no attestation.

docker-build.yml built the multi-arch images (python-inference CPU, wyoming,
webui) for arm64 under QEMU on every pull request as well, with provenance /
SBOM attestations nobody used, and the distroless trials were built again by
two trial workflows, trivy-container-scan.yml and security-audit.yml. A pull
request now builds linux/amd64 only and pushes nothing; a push to dev, a
docker-v* tag and workflow_dispatch build the same platforms as before
(docs/ci/pr-vs-dev-matrix.md), each architecture on its native runner.

docker-test.yml and trivy-container-scan.yml also built cpp-inference,
python-inference and cpp-dev again on a pull request to test and scan them.
docker-build.yml now runs those tests and the Trivy scan on the image its job
built, so each image is built once per pull request.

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
        "build-python-inference-cpu-platform",
        "build-python-train",
        "build-cpp-dev",
        "build-cpp-inference-platform",
        "build-wyoming-platform",
        "build-webui-platform",
        "build-distroless-trials",
        "test-cpp-unit-tests",
    } <= seen


def test_no_event_sets_up_qemu():
    """Every arm64 image builds on the native ubuntu-24.04-arm runner.

    On dev the QEMU builds of python-inference CPU, wyoming and webui spent
    3-5 minutes each emulating arm64 apt / pip steps (run 50118061839);
    ubuntu-24.04-arm is free for a public repository.
    """
    for name, job in docker_build()["jobs"].items():
        for step in job["steps"]:
            assert not step.get("uses", "").startswith(QEMU_ACTION), name


# The per-platform jobs of the multi-arch images, and the job that joins
# their digests into one index (.github/actions/docker-merge-platforms).
MULTI_ARCH = {
    "build-python-inference-cpu-platform": "build-python-inference-cpu",
    "build-cpp-inference-platform": "build-cpp-inference",
    "build-wyoming-platform": "build-wyoming",
    "build-webui-platform": "build-webui",
}


def test_a_pull_request_starts_no_arm64_runner():
    jobs = docker_build()["jobs"]
    for name in (*MULTI_ARCH, "build-distroless-trials"):
        for entry in matrix_entries(jobs[name], "pull_request"):
            assert evaluate(jobs[name]["runs-on"], "pull_request", entry) == "ubuntu-latest", name


@pytest.mark.parametrize("platform_job,merge_job", sorted(MULTI_ARCH.items()))
def test_a_push_builds_each_architecture_on_its_native_runner(platform_job, merge_job):
    jobs = docker_build()["jobs"]
    runners = {
        entry["platform"]: evaluate(jobs[platform_job]["runs-on"], "push", entry)
        for entry in matrix_entries(jobs[platform_job], "push")
    }
    assert runners == {"linux/amd64": "ubuntu-latest", "linux/arm64": "ubuntu-24.04-arm"}
    merge = jobs[merge_job]
    assert merge["needs"] == platform_job
    assert merge["if"] == (
        f"github.event_name != 'pull_request' && needs.{platform_job}.result == 'success'"
    )
    assert any(
        step.get("uses") == "./.github/actions/docker-merge-platforms" for step in merge["steps"]
    ), merge_job


# The release platforms, unchanged by the pull request split.
RELEASE_PLATFORMS = {
    "build-python-inference": {"linux/amd64"},
    "build-python-inference-cpu-platform": {"linux/amd64", "linux/arm64"},
    "build-python-train": {"linux/amd64"},
    "build-cpp-dev": {"linux/amd64"},
    "build-cpp-inference-platform": {"linux/amd64", "linux/arm64"},
    "build-wyoming-platform": {"linux/amd64", "linux/arm64"},
    "build-webui-platform": {"linux/amd64", "linux/arm64"},
}


def test_a_push_builds_the_release_platforms_with_attestations():
    platforms: dict[str, set] = {}
    for name, entry, step in build_steps("push"):
        if name in ("build-distroless-trials", "test-cpp-unit-tests"):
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


def test_trivy_scans_the_images_docker_build_built():
    """The pull request and dev scans read the image the build job made.

    trivy-container-scan.yml built python-inference (13.2 min median on a
    pull request, 2026-12) and cpp-dev (7.3 min) again to scan them. The
    build jobs now scan the loaded image on a pull request and the published
    digest on dev, and only the trivy-image-scan job holds
    security-events: write to upload the SARIF.
    """
    jobs = docker_build()["jobs"]
    for image, job in (("python-inference", "build-python-inference"), ("cpp-dev", "build-cpp-dev")):
        steps = jobs[job]["steps"]
        build = next(s for s in steps if s.get("id") == "build")
        scan = next(s for s in steps if s.get("uses") == "./.github/actions/trivy-image-scan")
        assert steps.index(build) < steps.index(scan)
        assert evaluate(build["with"]["load"], "pull_request") is True
        pr_tag = evaluate(scan["with"]["image-ref"], "pull_request")
        assert pr_tag in evaluate(build["with"]["tags"], "pull_request"), job
        assert "steps.build.outputs.digest" in scan["with"]["image-ref"]
        assert scan["with"]["sarif"] == f"trivy-{image}.sarif"
        assert "security-events" not in jobs[job]["permissions"], job
    upload = jobs["trivy-image-scan"]
    assert upload["permissions"] == {"contents": "read", "security-events": "write"}
    assert set(upload["needs"]) == {"build-python-inference", "build-cpp-dev"}
    assert upload["strategy"]["matrix"]["image"] == ["python-inference", "cpp-dev"]
    assert not any("build-push-action" in s.get("uses", "") for s in upload["steps"])
    sarif = next(s for s in upload["steps"] if "upload-sarif" in s.get("uses", ""))
    assert sarif["with"]["category"] == "trivy-${{ matrix.image }}"
    gate = next(s for s in upload["steps"] if s.get("name") == "Fail on CRITICAL findings only")
    assert "scripts/check_trivy_sarif.py" in gate["run"]


def test_trivy_container_scan_builds_its_images_on_the_schedule_only():
    doc = yaml.safe_load((WORKFLOWS / "trivy-container-scan.yml").read_text(encoding="utf-8"))
    assert set(doc[True]) == {"schedule", "workflow_dispatch"}
    for name, job in doc["jobs"].items():
        assert job["if"] == "github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'", name


def test_docker_test_stays_folded_into_docker_build():
    assert not (WORKFLOWS / "docker-test.yml").exists()
    jobs = docker_build()["jobs"]
    platform = jobs["build-cpp-inference-platform"]
    build = next(s for s in platform["steps"] if s.get("id") == "build")
    assert evaluate(build["with"]["load"], "pull_request") is True
    assert evaluate(build["with"]["tags"], "pull_request") == "piper-cpp-inference:test"
    tests = [s for s in platform["steps"] if "piper-cpp-inference:test" in s.get("run", "")]
    assert len(tests) >= 5
    assert all(s["if"] == "github.event_name == 'pull_request'" for s in tests)
    unit = jobs["test-cpp-unit-tests"]
    assert unit["if"] == "github.event_name == 'pull_request' && needs.changes.outputs.cpp_inference == 'true'"
    assert any(
        s.get("with", {}).get("file") == "./docker/cpp-inference/Dockerfile.test" for s in unit["steps"]
    )
