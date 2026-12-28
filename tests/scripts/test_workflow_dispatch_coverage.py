"""Every pull-request / dev-push workflow can be run on a branch by hand.

A pull request runs a reduced matrix; the full one runs on a push to dev
(docs/ci/pr-vs-dev-matrix.md). A pull request that adds or changes a dev-only
cell (#1345 added Android API 24, #1340 added Node 26) was merged without that
cell ever running, because some workflows had no ``workflow_dispatch`` and
could not be started on the pull request's branch.

The rule: every workflow a ``pull_request`` or a branch ``push`` starts also
has ``workflow_dispatch``, and a dispatch on a feature branch starts every job
that a ``pull_request`` or a push to dev starts, whatever the branch changed
(``gh workflow run <workflow> --ref <branch>``). The jobs are expanded
statically by ``scripts/ci_job_matrix.py``; the dispatch is expanded with no
changed file, so a job that a path filter selects without a dispatch override
shows up as missing.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from collections import defaultdict
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"

_SPEC = importlib.util.spec_from_file_location("ci_job_matrix", ROOT / "scripts" / "ci_job_matrix.py")
assert _SPEC and _SPEC.loader
ci_job_matrix = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ci_job_matrix
_SPEC.loader.exec_module(ci_job_matrix)

# Workflows a pull_request or a push starts that have no workflow_dispatch.
NOT_DISPATCHABLE = {
    "pr-metadata.yml": "checks the pull request's title, body and labels; a dispatch has no pull request",
    "g2p-go-publish.yml": "starts on a go-g2p-v* tag push only and publishes the tag",
    "g2p-rust-publish.yml": "starts on a rust-g2p-v* tag push only and publishes to crates.io",
    "npm-publish.yml": "starts on an npm-v* tag push only and publishes to npm",
}

# Jobs a pull_request or a push to dev starts that a dispatch on a feature
# branch does not, keyed by (workflow, job name).
NOT_ON_DISPATCH = {
    ("audio-mos-proxy.yml", "contract"): (
        "a dispatch runs the real audio report (audio-mos) instead; the contract tests run on every pull request"
    ),
    ("docker-build.yml", "trivy-image-scan"): (
        "scans the images a pull request loads or dev publishes; a dispatch on a branch does neither scan"
    ),
    ("security-audit.yml", "Dependency Review (PR)"): (
        "actions/dependency-review-action compares the pull request's base and head"
    ),
    ("security-audit.yml", "changes"): (
        "selects the ecosystems a pull request changed; a dispatch audits every ecosystem"
    ),
}


def _docs() -> dict[str, dict]:
    return {p.name: yaml.safe_load(p.read_text("utf-8")) for p in sorted(WORKFLOWS.glob("*.yml"))}


def _starts_on_branch_event(doc: dict) -> bool:
    return ci_job_matrix.starts_on(doc, "pull_request") or any(
        ci_job_matrix.starts_on(doc, "push", branch) for branch in ("dev", "main", "feature")
    )


def _dispatchable(doc: dict) -> bool:
    return "workflow_dispatch" in ci_job_matrix._triggers(doc)


def _branch_workflows() -> dict[str, dict]:
    return {name: doc for name, doc in _docs().items() if _starts_on_branch_event(doc)}


def test_every_branch_workflow_has_workflow_dispatch() -> None:
    missing = sorted(
        name for name, doc in _branch_workflows().items() if not _dispatchable(doc) and name not in NOT_DISPATCHABLE
    )
    assert not missing, (
        "add `workflow_dispatch:` so the dev-only cells can run on a pull request's branch "
        f"(docs/ci/pr-vs-dev-matrix.md), or list the workflow in NOT_DISPATCHABLE with a reason: {missing}"
    )


@pytest.mark.parametrize("name", sorted(NOT_DISPATCHABLE))
def test_not_dispatchable_entries_are_still_needed(name: str) -> None:
    doc = _docs().get(name)
    assert doc is not None, f"{name} no longer exists; drop it from NOT_DISPATCHABLE"
    assert not _dispatchable(doc), f"{name} has workflow_dispatch now; drop it from NOT_DISPATCHABLE"
    triggers = ci_job_matrix._triggers(doc)
    assert "pull_request" in triggers or "push" in triggers, name


def _jobs(event: str, files: list[str] | None) -> dict[str, set[str]]:
    jobs, warnings = ci_job_matrix.expand(event, files=files)
    branch = _branch_workflows()
    relevant = [w for w in warnings if w.split(":", 1)[0] in branch]
    assert not relevant, relevant
    out: dict[str, set[str]] = defaultdict(set)
    for job in jobs:
        out[job.workflow].add(job.name)
    return out


def test_dispatch_on_a_branch_runs_every_pull_request_and_dev_push_job() -> None:
    # No changed file: a dispatch must not depend on what the branch changed.
    dispatch = _jobs("workflow_dispatch", [])
    push = _jobs("push", None)
    pr = _jobs("pull_request", None)
    missing = []
    for name in sorted(_branch_workflows()):
        if name in NOT_DISPATCHABLE:
            continue
        for job in sorted((push.get(name, set()) | pr.get(name, set())) - dispatch.get(name, set())):
            if (name, job) not in NOT_ON_DISPATCH:
                missing.append(f"{name} :: {job}")
    assert not missing, (
        "a dispatch on a branch must run every job a pull request or a push to dev runs: "
        "switch the job on `github.event_name == 'pull_request'` (reduced) or "
        "`!= 'pull_request'` (full), not on `== 'push'`, and do not let a path filter "
        f"skip it on a dispatch (or list it in NOT_ON_DISPATCH with a reason): {missing}"
    )


@pytest.mark.parametrize(("workflow", "job"), sorted(NOT_ON_DISPATCH))
def test_not_on_dispatch_entries_are_still_needed(workflow: str, job: str) -> None:
    dispatch = _jobs("workflow_dispatch", [])
    started = _jobs("push", None).get(workflow, set()) | _jobs("pull_request", None).get(workflow, set())
    assert job in started, f"{workflow} :: {job} no longer runs on a pull request or dev push; drop the entry"
    assert job not in dispatch.get(workflow, set()), (
        f"{workflow} :: {job} runs on a dispatch now; drop it from NOT_ON_DISPATCH"
    )


def test_dispatch_is_expanded_on_a_feature_branch() -> None:
    # `gh workflow run --ref <branch>`: not dev, so dev-only publish steps stay off.
    ctx = ci_job_matrix._context("workflow_dispatch", {})
    assert ctx["github"]["event_name"] == "workflow_dispatch"
    assert ctx["github"]["ref"].startswith("refs/heads/")
    assert ctx["github"]["ref"] != "refs/heads/dev"


# `github.event_name == 'push'` makes a dispatch take the pull request's side
# of a switch. Each use left in a branch workflow, with why a dispatch on a
# feature branch must not take it (publishing, a dev-only baseline or cache).
# The external macOS runner is picked on a dev push (and a same-repository
# pull request) only; a dispatch keeps the hosted label and runs the same jobs
# (docs/ci/macos-runner-distribution.md). It selects a runner, not a job.
_MACOS_RUNNER = "picks the external macOS runner on a dev push only; a dispatch runs the same jobs on the hosted label"

PUSH_ONLY_SWITCHES = {
    "build-linux-armv7.yml": (1, "the concurrency group puts dev pushes in one group so a dev run is not cancelled; it selects no job"),
    "ci.yml": (1, _MACOS_RUNNER),
    "codeql.yml": (1, "the path filter runs on a pull request and a push; a schedule and a dispatch analyze every language"),
    "docker-build.yml": (1, "the path filter runs on a pull request and a dev push; a tag and a dispatch build every image"),
    "g2p-python-ci.yml": (1, _MACOS_RUNNER),
    "g2p-rust-ci.yml": (1, _MACOS_RUNNER),
    "go-ci.yml": (1, _MACOS_RUNNER),
    "multi-runtime-rtf.yml": (2, "stores the dev measurements; a branch has no baseline to write"),
    "python-tests.yml": (1, "saves the macOS WavLM cache on dev only"),
    "release-kotlin-g2p.yml": (1, "verifies the version on a tag push and a dispatch alike"),
    "rtf-regression.yml": (2, "writes the gh-pages baseline on dev only"),
    "scripts-tests.yml": (1, _MACOS_RUNNER),
    "swift-g2p-ci.yml": (1, _MACOS_RUNNER),
    "test-japanese-tts.yml": (1, _MACOS_RUNNER),
}
_PUSH_SWITCH = re.compile(r"event_name\s*==\s*['\"]push['\"]|['\"]push['\"]\s*==\s*github\.event_name")


def test_no_new_push_only_switch_in_branch_workflows() -> None:
    found = {}
    for name in _branch_workflows():
        count = len(_PUSH_SWITCH.findall((WORKFLOWS / name).read_text("utf-8")))
        if count:
            found[name] = count
    expected = {name: count for name, (count, _reason) in PUSH_ONLY_SWITCHES.items()}
    assert found == expected, (
        "switch the full matrix on `github.event_name != 'pull_request'` so a dispatch on a branch "
        "runs it too, or add the use to PUSH_ONLY_SWITCHES with a reason"
    )
