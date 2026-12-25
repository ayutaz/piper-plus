"""A pull request builds each Docker image once, for amd64, with no attestation.

docker-build.yml built the multi-arch images (python-inference CPU, wyoming,
webui) for arm64 under QEMU on every pull request as well, with provenance /
SBOM attestations nobody used, and the distroless trials were built again by
two trial workflows, trivy-container-scan.yml and security-audit.yml. A pull
request now builds linux/amd64 only and pushes nothing; a push to dev, a
docker-v* tag and workflow_dispatch build the same platforms as before
(docs/ci/pr-vs-dev-matrix.md).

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


# One job per distroless trial (a job `if:` cannot read a matrix, and the one
# matrix job started a runner per trial on every pull request to skip its
# steps). They keep the matrix job's check names.
TRIAL_JOBS = (
    "build-distroless-trial-python-inference-cpu",
    "build-distroless-trial-cpp-inference",
    "build-distroless-trial-webui",
)


def trial_targets() -> list[dict]:
    jobs = docker_build()["jobs"]
    return [t for name in TRIAL_JOBS for t in jobs[name]["strategy"]["matrix"]["target"]]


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
        *TRIAL_JOBS,
    } <= seen


def test_a_pull_request_sets_up_no_qemu():
    for name, job in docker_build()["jobs"].items():
        for entry in matrix_entries(job, "pull_request"):
            for step in job["steps"]:
                if step.get("uses", "").startswith(QEMU_ACTION):
                    assert not step_runs(step, "pull_request", entry), name


def test_a_pull_request_starts_no_arm64_runner():
    jobs = docker_build()["jobs"]
    for name in ("build-cpp-inference-platform", *TRIAL_JOBS):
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
        if name in TRIAL_JOBS:
            continue
        options = {k: evaluate(v, "push", entry) for k, v in step["with"].items()}
        platforms.setdefault(name, set()).add(options["platforms"])
        assert options["provenance"] is True, name
        assert options["sbom"] is True, name
    assert platforms == RELEASE_PLATFORMS


def test_a_push_builds_every_distroless_trial_natively_for_both_architectures():
    jobs = docker_build()["jobs"]
    built = set()
    for name in TRIAL_JOBS:
        job = jobs[name]
        assert len(job["strategy"]["matrix"]["target"]) == 1, name
        for entry in matrix_entries(job, "push"):
            runner = evaluate(job["runs-on"], "push", entry)
            assert runner == {"amd64": "ubuntu-latest", "arm64": "ubuntu-24.04-arm"}[entry["arch"]]
            built.add((entry["target"]["dockerfile"], entry["arch"]))
        assert not any(s.get("uses", "").startswith(QEMU_ACTION) for s in job["steps"])
    dockerfiles = {target["dockerfile"] for target in trial_targets()}
    assert dockerfiles == {
        "docker/python-inference/Dockerfile.cpu.distroless",
        "docker/cpp-inference/Dockerfile.distroless",
        "docker/webui/Dockerfile.distroless",
    }
    assert built == {(d, a) for d in dockerfiles for a in ("amd64", "arm64")}


def test_each_distroless_trial_is_skipped_by_its_job_if():
    """The trial jobs skip on ``if:``, so an unchanged trial takes no runner.

    The steps carry no condition on the changed files any more (the matrix
    job skipped its steps and still started a runner), and the check names
    stay the matrix job's: ``build-distroless-trials (<target>, <arch>)``.
    """
    jobs = docker_build()["jobs"]
    outputs = jobs["changes"]["outputs"]
    for name in TRIAL_JOBS:
        job = jobs[name]
        key = "trial_" + name.removeprefix("build-distroless-trial-").replace("-", "_")
        assert job["if"] == f"needs.changes.outputs.{key} == 'true'", name
        assert key in outputs, key
        assert job["name"] == "build-distroless-trials (${{ matrix.target.name }}, ${{ matrix.arch }})"
        assert not any("changes" in str(s.get("if", "")) for s in job["steps"]), name


@pytest.mark.parametrize(
    "workflow",
    ["docker-distroless-trial.yml", "python-inference-distroless-trial.yml"],
)
def test_the_trial_workflows_stay_folded_into_docker_build(workflow):
    assert not (WORKFLOWS / workflow).exists()


def test_a_pull_request_smoke_tests_every_distroless_trial():
    jobs = docker_build()["jobs"]
    for name in TRIAL_JOBS:
        job = jobs[name]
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
    # One job uploads both SARIFs (it was a matrix of two seconds-long jobs).
    upload = jobs["trivy-image-scan"]
    assert upload["permissions"] == {"contents": "read", "security-events": "write"}
    assert set(upload["needs"]) == {"build-python-inference", "build-cpp-dev"}
    assert "strategy" not in upload
    assert not any("build-push-action" in s.get("uses", "") for s in upload["steps"])
    sarifs = [s for s in upload["steps"] if "upload-sarif" in s.get("uses", "")]
    assert {(s["with"]["sarif_file"], s["with"]["category"]) for s in sarifs} == {
        ("trivy-python-inference.sarif", "trivy-python-inference"),
        ("trivy-cpp-dev.sarif", "trivy-cpp-dev"),
    }
    # Each upload and the gate still run when an earlier step failed.
    assert all("!cancelled()" in s["if"] for s in sarifs)
    gate = next(s for s in upload["steps"] if s.get("name") == "Fail on CRITICAL findings only")
    assert "!cancelled()" in gate["if"]
    assert "scripts/check_trivy_sarif.py" in gate["run"]
    for image in ("python-inference", "cpp-dev"):
        assert f"trivy-{image}.sarif" in gate["run"], image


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


def test_no_job_builds_the_cpp_unit_test_dockerfile():
    """Dockerfile.test ends its build and its ctest run with ``; echo``.

    The test-cpp-unit-tests job (pull requests only) built it and passed
    whatever failed. ci.yml's cpp-tests job builds and runs the same ctest
    suite on a pull request and fails on a failure.
    """
    jobs = docker_build()["jobs"]
    assert "test-cpp-unit-tests" not in jobs
    files = {
        step.get("with", {}).get("file")
        for job in jobs.values()
        for step in job["steps"]
        if step.get("uses", "").startswith(BUILD_ACTION)
    }
    assert "./docker/cpp-inference/Dockerfile.test" not in files
