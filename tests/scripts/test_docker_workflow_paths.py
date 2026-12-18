"""A pull request that changes a file an image copies must build that image.

``docker-build.yml`` starts only on its ``pull_request.paths`` (it absorbed
``docker-test.yml``, which built the C++ images from ``src/cpp/**``). The python-inference and webui images copy
``src/python_run/requirements_webui.txt``, ``overrides_webui.txt`` and
``VERSION``, and the C++ inference image copies
``src/rust/piper-plus-g2p/data/``, but none of them was in the paths: a pull
request that broke the image through one of those files built no image, and
the failure appeared only after merge.

These tests read each workflow's Dockerfiles from the workflow itself and
check that every file a ``COPY``/``ADD`` reads from the repository matches the
workflow's pull request paths, apart from the gaps listed in ``KNOWN_GAPS``.

``KNOWN_GAPS`` is read from the ``check = "docker-copy"`` entries of
``docs/spec/test-trigger-map.toml``, the allowlist that
``scripts/check_helper_fixture_triggers.py`` uses for the helpers a workflow
calls and the fixtures a test opens (#1113): one table, one shape (workflow,
path, source, reason) for every un-triggered input.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from test_docker_pr_amd64_only import evaluate, matrix_entries
from test_docker_scan_build_context import copy_sources

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import check_helper_fixture_triggers as triggers  # noqa: E402

# (workflow, Dockerfile, source prefix) -> why a change there may build no
# image in that workflow.
KNOWN_GAPS = triggers.docker_exemptions(triggers.Repo.at(REPO_ROOT))

DOCKERFILE_RE = re.compile(r"^\s*(?:file|dockerfile):\s*\.?/?(\S*Dockerfile[^\s'\"]*)\s*$", re.M)


def _glob_re(pattern: str) -> re.Pattern[str]:
    """GitHub Actions ``paths`` glob as a regex (``*``, ``**`` and ``**/``)."""
    out, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out += "(?:.*/)?"
            i += 3
        elif pattern.startswith("**", i):
            out += ".*"
            i += 2
        elif pattern[i] == "*":
            out += "[^/]*"
            i += 1
        else:
            out += re.escape(pattern[i])
            i += 1
    return re.compile(out + "$")


def _tracked_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout
    return out.splitlines()


def _files_read_by(src: str, tracked: list[str]) -> list[str]:
    src = src.removeprefix("./").rstrip("/")
    if src in ("", "."):
        return []
    pattern = _glob_re(src)
    return [f for f in tracked if f == src or f.startswith(src + "/") or pattern.match(f)]


def _dockerfiles(workflow: str) -> list[str]:
    text = (WORKFLOWS / workflow).read_text(encoding="utf-8")
    return sorted(set(DOCKERFILE_RE.findall(text)))


WORKFLOWS_UNDER_TEST = ("docker-build.yml",)


@pytest.mark.parametrize("workflow", WORKFLOWS_UNDER_TEST)
def test_workflow_builds_some_dockerfiles(workflow):
    dockerfiles = _dockerfiles(workflow)
    assert dockerfiles, f"{workflow}: no Dockerfile found; update DOCKERFILE_RE"
    for dockerfile in dockerfiles:
        assert (REPO_ROOT / dockerfile).is_file(), f"{workflow}: {dockerfile} does not exist"


@pytest.mark.parametrize("workflow", WORKFLOWS_UNDER_TEST)
def test_pull_request_paths_cover_every_copied_file(workflow):
    config = yaml.safe_load((WORKFLOWS / workflow).read_text(encoding="utf-8"))
    paths = [_glob_re(p) for p in config[True]["pull_request"]["paths"]]
    tracked = _tracked_files()
    missing = []
    for dockerfile in _dockerfiles(workflow):
        text = (REPO_ROOT / dockerfile).read_text(encoding="utf-8")
        for src in copy_sources(text):
            key = (workflow, dockerfile, src.removeprefix("./").rstrip("/"))
            if key in KNOWN_GAPS:
                continue
            for f in _files_read_by(src, tracked):
                if not any(p.match(f) for p in paths):
                    missing.append(f"{dockerfile}: COPY {src} reads {f}")
    assert not missing, (
        f"{workflow}: a pull request changing these files builds no image. Add "
        "them to pull_request.paths (and push.paths), or to KNOWN_GAPS with the "
        "reason:\n  " + "\n  ".join(sorted(set(missing)))
    )


def test_known_gaps_come_from_the_shared_table():
    """Anti-vacuity: the TOML still holds the wyoming exemption, with a reason."""
    key = ("docker-build.yml", "docker/wyoming/Dockerfile", "src/python_run/piper_plus")
    assert key in KNOWN_GAPS
    assert all(reason.strip() for reason in KNOWN_GAPS.values())


def test_known_gaps_are_still_copied():
    for workflow, dockerfile, src in KNOWN_GAPS:
        assert dockerfile in _dockerfiles(workflow), (workflow, dockerfile)
        sources = {
            s.removeprefix("./").rstrip("/")
            for s in copy_sources((REPO_ROOT / dockerfile).read_text(encoding="utf-8"))
        }
        assert src in sources, f"{dockerfile} no longer copies {src}; remove the entry"


def test_cpp_distroless_trial_pins_matching_debian13_base_indexes():
    """The trial builder/runtime must share the supported Debian 13 baseline."""
    text = (
        REPO_ROOT / "docker/cpp-inference/Dockerfile.distroless"
    ).read_text(encoding="utf-8")
    assert "FROM debian:13-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0 AS builder" in text
    assert "FROM gcr.io/distroless/cc-debian13@sha256:d3060f1f46d2e4b2e11b5dfc1244df4402ec9f3e3cc2ecca5eae6bd1ee76890a" in text
    assert "debian:12" not in text
    assert "cc-debian12" not in text


def test_cpp_distroless_trial_uses_native_arm64_runner():
    """Build the C++ trial natively for ARM64 instead of under QEMU.

    Every trial now builds each architecture on a native runner on a push
    (test_docker_pr_amd64_only.py); the C++ trial keeps one cache scope per
    architecture, amd64 under the name trivy-container-scan.yml reads.
    """
    config = yaml.safe_load(
        (WORKFLOWS / "docker-build.yml").read_text(encoding="utf-8")
    )
    job = config["jobs"]["build-distroless-trials"]
    entries = [
        entry
        for entry in matrix_entries(job, "push")
        if entry["target"]["name"] == "cpp-inference"
    ]
    assert {entry["target"]["dockerfile"] for entry in entries} == {
        "docker/cpp-inference/Dockerfile.distroless"
    }
    seen = {}
    for entry in entries:
        seen[entry["arch"]] = (
            evaluate(job["runs-on"], "push", entry),
            evaluate(job["env"]["CACHE_SCOPE"], "push", entry),
        )
    assert seen == {
        "amd64": ("ubuntu-latest", "cpp-inference-distroless"),
        "arm64": ("ubuntu-24.04-arm", "cpp-inference-distroless-arm64"),
    }
    assert not any(
        step.get("uses", "").startswith("docker/setup-qemu-action@")
        for step in job["steps"]
    )
