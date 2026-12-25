"""Both sides of every .circleci/offload.toml entry exist and agree.

A pull request runs an offloaded Linux job on CircleCI only if
.circleci/pr-offload.yml has the job in its pull request workflow, and the
required gate finds the Actions job only under the exact display name the
entry gives. A renamed job on either side would keep every same-repository
pull request pending (no result found), so the names are pinned here.
"""

from __future__ import annotations

import importlib.util
import re
import sys
import tomllib
from functools import cache
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "ci_job_matrix", ROOT / "scripts" / "ci_job_matrix.py"
)
assert _SPEC and _SPEC.loader
ci_job_matrix = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ci_job_matrix
_SPEC.loader.exec_module(ci_job_matrix)
MAP = ROOT / ".circleci" / "offload.toml"
CIRCLE = ROOT / ".circleci" / "pr-offload.yml"
WORKFLOWS = ROOT / ".github" / "workflows"
SWITCH = "vars.CIRCLECI_PR_OFFLOAD != 'false'"


def _entries() -> list[dict]:
    return tomllib.loads(MAP.read_text(encoding="utf-8"))["job"]


def _circle() -> dict:
    return yaml.safe_load(CIRCLE.read_text(encoding="utf-8"))


def _workflows_by_name() -> dict[str, tuple[Path, dict]]:
    found: dict[str, tuple[Path, dict]] = {}
    for path in sorted(WORKFLOWS.glob("*.yml")):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(doc, dict) and isinstance(doc.get("name"), str):
            found[doc["name"]] = (path, doc)
    return found


def _name_pattern(template: str) -> re.Pattern[str]:
    parts = re.split(r"\$\{\{[^}]*\}\}", template)
    return re.compile(".+".join(re.escape(p) for p in parts))


def test_map_is_not_empty():
    assert _entries()


@pytest.mark.parametrize("entry", _entries(), ids=lambda e: e["circleci_job"])
def test_circleci_job_runs_in_the_pull_request_workflow(entry):
    doc = _circle()
    assert entry["circleci_job"] in doc["jobs"]
    workflow = doc["workflows"]["pr-offload"]
    names = [j if isinstance(j, str) else next(iter(j)) for j in workflow["jobs"]]
    assert entry["circleci_job"] in names


def test_circleci_workflow_runs_on_pull_request_events_only():
    assert (
        _circle()["workflows"]["pr-offload"]["when"]
        == 'pipeline.event.name == "pull_request"'
    )


def test_circleci_steps_read_no_pull_request_pipeline_value():
    """A push to dev starts the same pipeline, where those values are absent."""
    text = CIRCLE.read_text(encoding="utf-8")
    assert "pipeline.event.github" not in text


def test_circleci_jobs_test_the_head_merged_into_dev():
    doc = _circle()
    for name, job in doc["jobs"].items():
        assert job["steps"][0] == "checkout-merged-with-dev", name


@cache
def _pull_request_jobs_without_offload() -> dict[str, set[str]]:
    """Display names of the jobs a same-repository pull request to dev runs
    while the offload is off, by workflow file: matrix legs expanded and a
    reusable workflow's jobs as ``<caller> / <callee>``, the names the
    required gate looks up."""
    jobs, _ = ci_job_matrix.expand(
        "pull_request", vars={"CIRCLECI_PR_OFFLOAD": "false"}
    )
    found: dict[str, set[str]] = {}
    for job in jobs:
        found.setdefault(job.workflow, set()).add(job.name)
    return found


@pytest.mark.parametrize("entry", _entries(), ids=lambda e: e["circleci_job"])
def test_actions_job_exists_under_the_mapped_name(entry):
    workflows = _workflows_by_name()
    assert entry["workflow"] in workflows, f"no workflow named {entry['workflow']!r}"
    path, doc = workflows[entry["workflow"]]
    templates = [str(job.get("name", key)) for key, job in doc["jobs"].items()]
    names = _pull_request_jobs_without_offload().get(path.name, set())
    assert entry["gha_job"] in names or any(
        _name_pattern(t).fullmatch(entry["gha_job"]) for t in templates
    ), (
        f"{entry['workflow']} has no job that renders as {entry['gha_job']!r}: {sorted(names)}"
    )


@pytest.mark.parametrize("entry", _entries(), ids=lambda e: e["circleci_job"])
def test_offload_leaves_exactly_the_mapped_job_out(entry):
    """With the offload on, the same-repository pull request no longer runs
    the mapped Actions job, and every other job of the workflow still runs
    (a matrix leg left out with its neighbours, or an `include` entry that
    adds the leg back, shows here)."""
    path, _ = _workflows_by_name()[entry["workflow"]]
    off = _pull_request_jobs_without_offload().get(path.name, set())
    on_jobs, _ = ci_job_matrix.expand("pull_request", vars={})
    on = {j.name for j in on_jobs if j.workflow == path.name}
    offloaded = {e["gha_job"] for e in _entries() if e["workflow"] == entry["workflow"]}
    assert entry["gha_job"] not in on
    assert off - on == offloaded & off


@pytest.mark.parametrize("entry", _entries(), ids=lambda e: e["circleci_job"])
def test_actions_workflow_leaves_the_job_out_behind_the_switch(entry):
    path, _ = _workflows_by_name()[entry["workflow"]]
    text = path.read_text(encoding="utf-8")
    assert SWITCH in text, f"{path.name} does not read {SWITCH}"
    # Only a same-repository pull request to dev starts a CircleCI pipeline.
    assert "github.event.pull_request.head.repo.full_name == github.repository" in text
    assert "github.event.pull_request.base.ref == 'dev'" in text


def test_gate_reads_the_map_from_dev():
    gate = (WORKFLOWS / "required_status_check_gate.yml").read_text(encoding="utf-8")
    assert ".circleci/offload.toml" in gate
    assert "scripts/check_circleci_offload.py" in gate


def test_path_check_reads_the_head_recorded_before_the_merge():
    """When the head already contains dev, `git merge` makes no commit and
    HEAD^1 is dev, not the head: a path check on HEAD^1 then sees no change
    and ends the job green without testing (seen on the PR that added it)."""
    doc = _circle()
    checkout = doc["commands"]["checkout-merged-with-dev"]["steps"][1]["run"]["command"]
    assert checkout.index("/tmp/pr-head-sha") < checkout.index("merge --no-edit")
    stop = doc["commands"]["stop-unless-workflow-paths"]["steps"][0]["run"]["command"]
    assert "/tmp/pr-head-sha" in stop
    assert '"HEAD^1"' not in stop  # not passed to git


def _apt_packages(script: str) -> set[str]:
    """The package names of the `apt-get install` lines in ``script``."""
    joined = script.replace("\\\n", " ")
    found: set[str] = set()
    for line in joined.splitlines():
        if "apt-get" in line and " install " in line:
            words = line.split(" install ", 1)[1].split()
            found |= {w for w in words if not w.startswith("-")}
    return found


def test_cpp_abi_check_installs_the_workflow_tools():
    """The CircleCI job builds and compares with the same tools as Actions."""
    wf = yaml.safe_load((WORKFLOWS / "cpp-abi-check.yml").read_text(encoding="utf-8"))
    step = next(
        s
        for s in wf["jobs"]["abi-check"]["steps"]
        if str(s.get("name", "")).startswith("Install abi-dumper")
    )
    want = _apt_packages(step["run"])
    job = _circle()["jobs"]["cpp-abi-check"]
    text = "\n".join(
        s["run"]["command"] for s in job["steps"] if isinstance(s, dict) and "run" in s
    )
    assert want and want <= _apt_packages(text), sorted(want - _apt_packages(text))


def test_cpp_abi_check_configures_like_the_workflow_and_builds_with_two_jobs():
    wf_text = (WORKFLOWS / "cpp-abi-check.yml").read_text(encoding="utf-8")
    job = yaml.safe_dump(_circle()["jobs"]["cpp-abi-check"])
    for flag in re.findall(r"-D[A-Z_]+=\w+", wf_text):
        assert flag in job, flag
    # `nproc` is the host's CPU count in a CircleCI Docker job.
    assert "nproc" not in job
    assert job.count("-j2") == 2
    assert _circle()["jobs"]["cpp-abi-check"]["resource_class"] == "medium"


def test_cpp_abi_check_pull_request_paths_are_within_the_dev_push_paths():
    """A pull request checks only the files that decide the C ABI; a push to
    dev checks every C++ / CMake change, so the narrow paths miss nothing on
    dev (tests/scripts/test_dev_push_triggers.py checks the general rule)."""
    wf = yaml.safe_load((WORKFLOWS / "cpp-abi-check.yml").read_text(encoding="utf-8"))
    on = wf.get("on", wf.get(True))
    assert "src/cpp/piper_plus.h" in on["pull_request"]["paths"]
    assert "src/cpp/**" in on["push"]["paths"]
    assert on["push"]["branches"] == ["dev"]
