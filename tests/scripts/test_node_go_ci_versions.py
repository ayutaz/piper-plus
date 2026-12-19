"""The Node and Go versions CI runs on match what the packages declare (#1105).

Node: ``engines.node`` of the npm packages is ``>=24.0.0``, but the RTF
benchmark ran on Node 20 (end of life) and the bundle-size gate on Node 22,
so npm printed ``EBADENGINE`` and both measured on a Node no user is
supported on. The CLI help extraction used ``lts/*``, which moves to a new
major on its own. Every ``actions/setup-node`` step must name a fixed
version at or above the engines floor, and the G2P package must also be
tested on a newer major (a push to dev; pull requests keep the floor,
docs/ci/pr-vs-dev-matrix.md). Both npm packages, the G2P package and
``piper-plus``, are tested that way.

Go: ``go.mod`` says ``go 1.26.0``, the minimum, so a newer Go is in range,
but every job pinned ``'1.26'`` and none tried ``stable``. The jobs also
spelled the version three ways (``'1.26'``, ``go-version-file: go.mod`` and,
before #1281, ``stable``). ``go-version-file: src/go/go.mod`` reads the exact
``1.26.0`` and downloads it, without the patch releases that ``'1.26'`` takes
from the runner's tool cache. ``src/go/.go-version`` (``1.26``) is now the one
place CI reads the version from; its minor must match ``go.mod``. The Go CI
tests also run on ``stable`` on a push to dev.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
ACTIONS = ROOT / ".github" / "actions"
NPM_PACKAGES = ("src/wasm/openjtalk-web/package.json", "src/wasm/g2p/package.json")
GO_VERSION_FILE = "src/go/.go-version"
GO_MODULE_FILES = ("src/go/go.mod", "src/go/phonemize/go.mod", "src/go/go.work")

_SPEC = importlib.util.spec_from_file_location("ci_job_matrix", ROOT / "scripts" / "ci_job_matrix.py")
assert _SPEC and _SPEC.loader
ci_job_matrix = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ci_job_matrix
_SPEC.loader.exec_module(ci_job_matrix)

_REF = re.compile(r"^\$\{\{\s*(env|matrix)\.([A-Za-z0-9_-]+)\s*\}\}$")
# `24`, `24.x`, `24.11`, `24.11.1`: a fixed major. Aliases (`lts/*`, `latest`,
# `current`, `node`) and ranges move on their own.
_FIXED_NODE = re.compile(r"^(\d+)(?:\.(?:x|\d+))?(?:\.\d+)?$")


def _yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text("utf-8"))


def _steps(uses_prefix: str):
    """(file, job, job dict or None, workflow dict or None, step) for each step."""
    for path in sorted(WORKFLOWS.glob("*.yml")):
        doc = _yaml(path)
        for job_id, job in (doc.get("jobs") or {}).items():
            for step in job.get("steps") or []:
                if str(step.get("uses", "")).startswith(uses_prefix):
                    yield f"{path.name}::{job_id}", job, doc, step
    for path in sorted(ACTIONS.glob("*/action.yml")):
        doc = _yaml(path)
        for step in (doc.get("runs") or {}).get("steps") or []:
            if str(step.get("uses", "")).startswith(uses_prefix):
                yield f"actions/{path.parent.name}", None, None, step


def _resolve(value: object, job: dict | None, doc: dict | None) -> list[str]:
    """Literal values an input can take (``env.X`` / ``matrix.X`` followed)."""
    text = str(value).strip()
    m = _REF.match(text)
    if not m:
        return [text]
    kind, name = m.groups()
    if kind == "env":
        env = {**((doc or {}).get("env") or {}), **((job or {}).get("env") or {})}
        assert name in env, f"env.{name} is not defined"
        return [str(env[name])]
    matrix = ((job or {}).get("strategy") or {}).get("matrix") or {}
    values = [str(v) for v in matrix.get(name) or []]
    values += [str(inc[name]) for inc in matrix.get("include") or [] if name in inc]
    assert values, f"matrix.{name} has no literal values"
    return values


def _engines_floor() -> int:
    majors = set()
    for rel in NPM_PACKAGES:
        engines = json.loads((ROOT / rel).read_text("utf-8"))["engines"]["node"]
        m = re.fullmatch(r">=\s*(\d+)(?:\.\d+){0,2}", engines.strip())
        assert m, f"{rel}: engines.node {engines!r} is not a `>=` floor"
        majors.add(int(m.group(1)))
    assert len(majors) == 1, f"the npm packages declare different Node floors: {majors}"
    return majors.pop()


# --- Node ---------------------------------------------------------------------


def _setup_node_versions() -> list[tuple[str, str]]:
    found = []
    for where, job, doc, step in _steps("actions/setup-node@"):
        inputs = step.get("with") or {}
        assert "node-version" in inputs, f"{where}: setup-node without node-version"
        found += [(where, v) for v in _resolve(inputs["node-version"], job, doc)]
    return found


def test_setup_node_steps_were_found():
    assert len(_setup_node_versions()) >= 10


def test_every_setup_node_pins_a_supported_major():
    floor = _engines_floor()
    bad = []
    for where, version in _setup_node_versions():
        m = _FIXED_NODE.match(version)
        if not m:
            bad.append(f"{where}: {version!r} is not a fixed version")
        elif int(m.group(1)) < floor:
            bad.append(f"{where}: Node {version} is below engines.node >={floor}")
    assert not bad, "\n".join(bad)


# The job that tests each npm package. The package `piper-plus` was tested on
# Node 24 only after the G2P package got Node 26 (#1105).
NPM_PACKAGE_TEST_JOBS = {
    "src/wasm/g2p/package.json": ("g2p-wasm-ci.yml", "test"),
    "src/wasm/openjtalk-web/package.json": ("test-webassembly.yml", "test-openjtalk-web"),
}


def test_every_npm_package_has_a_test_job():
    assert set(NPM_PACKAGE_TEST_JOBS) == set(NPM_PACKAGES)


def _test_nodes(workflow: str, job_id: str, event: str) -> set[str]:
    jobs, warnings = ci_job_matrix.expand(event)
    assert not warnings, warnings
    names = [j.name for j in jobs if j.workflow == workflow and j.job == job_id]
    assert names, f"{workflow}::{job_id} does not run on {event}"
    nodes = set()
    for name in names:
        m = re.search(r"node (\S+)\)$", name)
        assert m, f"{workflow}::{name} does not name its Node version"
        nodes.add(m.group(1))
    return nodes


@pytest.mark.parametrize("package", sorted(NPM_PACKAGE_TEST_JOBS))
def test_npm_package_is_tested_on_the_floor_and_a_newer_node(package):
    workflow, job_id = NPM_PACKAGE_TEST_JOBS[package]
    floor = _engines_floor()
    pr = _test_nodes(workflow, job_id, "pull_request")
    push = _test_nodes(workflow, job_id, "push")
    assert pr == {f"{floor}.x"}, f"{package}: a pull request runs the engines floor only: {pr}"
    newer = {v for v in push if int(v.split(".")[0]) > floor}
    assert f"{floor}.x" in push and newer, f"{package}: a push to dev runs Node {floor} and a newer major: {push}"


# --- Go -----------------------------------------------------------------------


def _go_directive(rel: str) -> str:
    m = re.search(r"^go (\d+\.\d+)(?:\.\d+)?$", (ROOT / rel).read_text("utf-8"), re.M)
    assert m, f"{rel}: no go directive"
    return m.group(1)


def test_go_version_file_matches_the_go_directive():
    path = ROOT / GO_VERSION_FILE
    assert path.is_file(), f"{GO_VERSION_FILE} is missing"
    pinned = path.read_text("utf-8").strip()
    # major.minor only: setup-go then takes the newest patch release.
    assert re.fullmatch(r"\d+\.\d+", pinned), f"{GO_VERSION_FILE}: {pinned!r} is not major.minor"
    for rel in GO_MODULE_FILES:
        assert _go_directive(rel) == pinned, f"{rel} and {GO_VERSION_FILE} name different Go versions"


def test_go_docker_builder_uses_the_pinned_go():
    pinned = (ROOT / GO_VERSION_FILE).read_text("utf-8").strip()
    dockerfile = (ROOT / "src/go/docker/Dockerfile").read_text("utf-8")
    images = re.findall(r"^FROM golang:(\S+)", dockerfile, re.M)
    assert images, "src/go/docker/Dockerfile has no golang builder"
    assert all(i.split("-")[0] == pinned for i in images), images


def test_every_setup_go_reads_the_version_file():
    steps = list(_steps("actions/setup-go@"))
    assert len(steps) >= 10
    bad = []
    for where, _job, _doc, step in steps:
        inputs = step.get("with") or {}
        if inputs.get("go-version-file") != GO_VERSION_FILE:
            bad.append(f"{where}: go-version-file is {inputs.get('go-version-file')!r}")
        # Only the `stable` leg of the Go CI matrix overrides the file.
        override = inputs.get("go-version")
        if override is not None and not re.fullmatch(
            r"\$\{\{\s*matrix\.go == 'stable' && 'stable' \|\| ''\s*\}\}", str(override)
        ):
            bad.append(f"{where}: go-version {override!r} bypasses {GO_VERSION_FILE}")
    assert not bad, "\n".join(bad)


GO_TEST_JOBS = ("unit-test", "integration-test", "openjtalk")


@pytest.mark.parametrize("job_id", GO_TEST_JOBS)
def test_go_ci_tests_go_stable_on_a_push_to_dev(job_id):
    def stable_jobs(event):
        jobs, warnings = ci_job_matrix.expand(event)
        assert not warnings, warnings
        return [j.name for j in jobs if j.workflow == "go-ci.yml" and j.job == job_id and "go stable" in j.name]

    assert stable_jobs("push"), f"go-ci.yml::{job_id} does not run on Go stable on a push to dev"
    assert not stable_jobs("pull_request"), f"go-ci.yml::{job_id} runs Go stable on pull requests"
