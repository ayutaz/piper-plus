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
# image in that workflow. The Dockerfile may be a paths:-style glob of
# Dockerfiles, and the source a paths:-style glob of the files under a COPY
# source (src/python/tests/** of `COPY src/python/`).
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


def _paths_match(patterns: list[str], file: str) -> bool:
    """GitHub ``paths``: the last pattern that matches decides (``!`` drops)."""
    keep = False
    for pattern in patterns:
        negated = pattern.startswith("!")
        if _glob_re(pattern.removeprefix("!")).match(file):
            keep = not negated
    return keep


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


def _exempt(workflow: str, dockerfile: str, src: str, file: str) -> bool:
    """A KNOWN_GAPS entry names the COPY source, or the file under it."""
    return any(
        w == workflow
        and _glob_re(d).match(dockerfile)
        and (path == src or _glob_re(path).match(file))
        for w, d, path in KNOWN_GAPS
    )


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
    paths = config[True]["pull_request"]["paths"]
    tracked = _tracked_files()
    missing = []
    for dockerfile in _dockerfiles(workflow):
        text = (REPO_ROOT / dockerfile).read_text(encoding="utf-8")
        for src in copy_sources(text):
            for f in _files_read_by(src, tracked):
                if _exempt(workflow, dockerfile, src.removeprefix("./").rstrip("/"), f):
                    continue
                if not _paths_match(paths, f):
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
    tracked = _tracked_files()
    for workflow, pattern, path in KNOWN_GAPS:
        dockerfiles = [d for d in _dockerfiles(workflow) if _glob_re(pattern).match(d)]
        assert dockerfiles, f"{workflow} builds no Dockerfile matching {pattern}"
        copied = set()
        for dockerfile in dockerfiles:
            for src in copy_sources((REPO_ROOT / dockerfile).read_text(encoding="utf-8")):
                src = src.removeprefix("./").rstrip("/")
                if src == path:
                    copied.add(src)
                copied.update(
                    f for f in _files_read_by(src, tracked) if _glob_re(path).match(f)
                )
        assert copied, f"no {pattern} copies {path} any more; remove the entry"


def test_python_test_trees_stay_out_of_the_pull_request_trigger():
    """The narrowed trigger still lists every file the Python packages ship.

    The Python images copy src/python/ whole; the pull request paths leave
    out its two test trees only (KNOWN_GAPS). Anti-vacuity for that split:
    the package sources and their manifests start the workflow, the tests do
    not.
    """
    config = yaml.safe_load((WORKFLOWS / "docker-build.yml").read_text(encoding="utf-8"))
    paths = config[True]["pull_request"]["paths"]
    for file in (
        "src/python/pyproject.toml",
        "src/python/piper_train/__main__.py",
        "src/python/g2p/pyproject.toml",
        "src/python/g2p/piper_plus_g2p/base.py",
        "src/python/piper_wyoming/__main__.py",
    ):
        assert _paths_match(paths, file), file
    for file in ("src/python/tests/test_freeze_dp.py", "src/python/g2p/tests/test_base.py"):
        assert not _paths_match(paths, file), file


def test_cpp_distroless_trial_pins_matching_debian13_base_indexes():
    """The trial builder/runtime must share the supported Debian 13 baseline.

    Both are pinned by digest. The digests themselves are not asserted:
    Dependabot (docker, /docker/cpp-inference) moves them.
    """
    text = (
        REPO_ROOT / "docker/cpp-inference/Dockerfile.distroless"
    ).read_text(encoding="utf-8")
    assert re.search(
        r"^FROM debian:13-slim@sha256:[0-9a-f]{64} AS builder$", text, re.M
    )
    assert re.search(
        r"^FROM gcr\.io/distroless/cc-debian13(?::latest)?@sha256:[0-9a-f]{64}$",
        text,
        re.M,
    )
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
    job = config["jobs"]["build-distroless-trial-cpp-inference"]
    entries = matrix_entries(job, "push")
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


def _flat(items) -> list[str]:
    if isinstance(items, list):
        return [p for item in items for p in _flat(item)]
    return [str(items)]


def _pull_request_filters() -> tuple[dict, dict[str, list[str]]]:
    """docker-build.yml's jobs and its dorny/paths-filter lists by name."""
    config = yaml.safe_load((WORKFLOWS / "docker-build.yml").read_text(encoding="utf-8"))
    step = next(
        s
        for s in config["jobs"]["changes"]["steps"]
        if str(s.get("uses", "")).startswith("dorny/paths-filter@")
    )
    filters = yaml.safe_load(step["with"]["filters"])
    return config["jobs"], {name: _flat(pats) for name, pats in filters.items()}


def _job_dockerfiles(job: dict) -> set[str]:
    files = set()
    for step in job["steps"]:
        file = (step.get("with") or {}).get("file", "")
        if str(step.get("uses", "")).startswith("docker/build-push-action@") and file:
            files.add(str(file).removeprefix("./"))
    targets = ((job.get("strategy") or {}).get("matrix") or {}).get("target") or []
    files |= {t["dockerfile"] for t in targets if isinstance(t, dict)}
    return {f for f in files if "${{" not in f}


IF_RE = re.compile(r"^needs\.changes\.outputs\.(\w+) == 'true'$")

# The images whose job runs PR checks of what the image ships: each change to
# a file they copy builds them on a pull request (apart from KNOWN_GAPS). The
# build-only images build on their Dockerfile, the files only they copy and
# the dependency manifests (docs/ci/pr-vs-dev-matrix.md).
TESTED_IMAGES = ("build-python-inference", "build-cpp-inference-platform", "build-cpp-dev")


def test_each_image_builds_on_a_pull_request_that_changes_its_dockerfile():
    jobs, filters = _pull_request_filters()
    checked = set()
    for name, job in jobs.items():
        match = IF_RE.match(str(job.get("if", "")))
        if not match:
            continue
        for dockerfile in _job_dockerfiles(job):
            assert _paths_match(filters[match.group(1)], dockerfile), (name, dockerfile)
            checked.add(name)
    assert set(TESTED_IMAGES) <= checked
    assert len(checked) >= 10


@pytest.mark.parametrize("job_name", TESTED_IMAGES)
def test_a_tested_image_builds_on_every_file_it_copies(job_name):
    jobs, filters = _pull_request_filters()
    job = jobs[job_name]
    patterns = filters[IF_RE.match(job["if"]).group(1)]
    tracked = _tracked_files()
    missing = []
    for dockerfile in _job_dockerfiles(job):
        text = (REPO_ROOT / dockerfile).read_text(encoding="utf-8")
        for src in copy_sources(text):
            for f in _files_read_by(src, tracked):
                if _exempt("docker-build.yml", dockerfile, src.removeprefix("./").rstrip("/"), f):
                    continue
                if not _paths_match(patterns, f):
                    missing.append(f"{dockerfile}: COPY {src} reads {f}")
    assert not missing, "\n  ".join([f"{job_name}'s filter misses:", *sorted(set(missing))])
