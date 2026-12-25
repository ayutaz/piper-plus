"""Both sides of every .circleci/offload.toml entry exist and agree.

A pull request runs an offloaded Linux job on CircleCI only if
.circleci/pr-offload.yml has the job in its pull request workflow, and the
required gate finds the Actions job only under the exact display name the
entry gives. A renamed job on either side would keep every same-repository
pull request pending (no result found), so the names are pinned here.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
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
    assert _circle()["workflows"]["pr-offload"]["when"] == 'pipeline.event.name == "pull_request"'


def test_circleci_steps_read_no_pull_request_pipeline_value():
    """A push to dev starts the same pipeline, where those values are absent."""
    text = CIRCLE.read_text(encoding="utf-8")
    assert "pipeline.event.github" not in text


def test_circleci_jobs_test_the_head_merged_into_dev():
    doc = _circle()
    for name, job in doc["jobs"].items():
        assert job["steps"][0] == "checkout-merged-with-dev", name


@pytest.mark.parametrize("entry", _entries(), ids=lambda e: e["circleci_job"])
def test_actions_job_exists_under_the_mapped_name(entry):
    workflows = _workflows_by_name()
    assert entry["workflow"] in workflows, f"no workflow named {entry['workflow']!r}"
    _, doc = workflows[entry["workflow"]]
    templates = [str(job.get("name", key)) for key, job in doc["jobs"].items()]
    assert any(_name_pattern(t).fullmatch(entry["gha_job"]) for t in templates), (
        f"{entry['workflow']} has no job that renders as {entry['gha_job']!r}"
    )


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
    assert "\"HEAD^1\"" not in stop  # not passed to git


def test_python_steps_do_not_pass_the_actions_variables_through_bash_env():
    """Every child bash sources $BASH_ENV, so a RUNNER_OS exported there
    overrides the one a test sets for a bash it starts
    (test_check_python_test_selection.py failed that way on CircleCI)."""
    doc = _circle()
    setup = doc["commands"]["python-tests-setup"]["steps"][0]["run"]["command"]
    assert "RUNNER_OS=Linux" in setup
    assert "BASH_ENV" not in setup.split("RUNNER_OS=Linux", 1)[1].split("pip install", 1)[0]
    step = doc["commands"]["python-tests-step"]["steps"][0]["run"]["command"]
    assert 'env.pop("BASH_ENV", None)' in step
