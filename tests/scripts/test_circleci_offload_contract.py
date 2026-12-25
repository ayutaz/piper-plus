"""Both sides of every .circleci/offload.toml entry exist and agree.

A pull request runs an offloaded Linux job on CircleCI only if
.circleci/pr-offload.yml has the job in its pull request workflow, and the
required gate finds the Actions job only under the exact display name the
entry gives. A renamed job on either side would keep every same-repository
pull request pending (no result found), so the names are pinned here.

A bundle (several entries with one ``circleci_job``, each with ``job`` and,
for a matrix job, ``matrix``) is run by scripts/run_offload_bundle.py, which
finds the job by id and leg: those must name the job whose display name is
``gha_job``, and the CircleCI job must hand its own name to the script.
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
_RUNNER_SPEC = importlib.util.spec_from_file_location(
    "run_workflow_job_steps", ROOT / "scripts" / "run_workflow_job_steps.py"
)
assert _RUNNER_SPEC and _RUNNER_SPEC.loader
run_workflow_job_steps = importlib.util.module_from_spec(_RUNNER_SPEC)
sys.modules[_RUNNER_SPEC.name] = run_workflow_job_steps
_RUNNER_SPEC.loader.exec_module(run_workflow_job_steps)
MAP = ROOT / ".circleci" / "offload.toml"
CIRCLE = ROOT / ".circleci" / "pr-offload.yml"
WORKFLOWS = ROOT / ".github" / "workflows"
SWITCH = "vars.CIRCLECI_PR_OFFLOAD != 'false'"


def _entries() -> list[dict]:
    return tomllib.loads(MAP.read_text(encoding="utf-8"))["job"]


def _circleci_jobs() -> list[str]:
    """Each CircleCI job of the map once, in map order."""
    return list(dict.fromkeys(e["circleci_job"] for e in _entries()))


def _bundle_entries() -> list[dict]:
    return [e for e in _entries() if "job" in e]


def _bundle_jobs() -> list[str]:
    return list(dict.fromkeys(e["circleci_job"] for e in _bundle_entries()))


def _single_jobs() -> list[str]:
    """CircleCI jobs written out in pr-offload.yml (entries without `job`)."""
    return [j for j in _circleci_jobs() if j not in set(_bundle_jobs())]


def _entry_id(entry: dict) -> str:
    return f"{entry['circleci_job']}:{entry['workflow']}:{entry['gha_job']}"


def _circle() -> dict:
    return yaml.safe_load(CIRCLE.read_text(encoding="utf-8"))


def _expanded_runs(
    steps: list, commands: dict, params: dict | None = None
) -> list[str]:
    """The `run` commands of ``steps`` with each reusable command expanded
    and its ``<< parameters.x >>`` replaced, in order."""
    out: list[str] = []
    for step in steps:
        if isinstance(step, str):
            name, args = step, {}
        else:
            name, args = next(iter(step.items()))
            args = args or {}
        if name == "run":
            out.append(
                _substitute(args if isinstance(args, str) else args["command"], params)
            )
        elif name in commands:
            specs = commands[name].get("parameters") or {}
            given = {k: (v or {}).get("default") for k, v in specs.items()}
            given |= {k: _substitute(str(v), params) for k, v in args.items()}
            out += _expanded_runs(commands[name]["steps"], commands, given)
    return out


def _substitute(text: str, params: dict | None) -> str:
    for key, value in (params or {}).items():
        text = re.sub(rf"<<\s*parameters\.{re.escape(key)}\s*>>", str(value), text)
    return text


def _flat(text: str) -> str:
    return " ".join(text.replace("\\\n", " ").split())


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


@pytest.mark.parametrize("circleci_job", _circleci_jobs())
def test_circleci_job_runs_in_the_pull_request_workflow(circleci_job):
    doc = _circle()
    assert circleci_job in doc["jobs"]
    workflow = doc["workflows"]["pr-offload"]
    names = [j if isinstance(j, str) else next(iter(j)) for j in workflow["jobs"]]
    assert circleci_job in names


def test_map_lists_each_actions_job_once():
    pairs = [(e["workflow"], e["gha_job"]) for e in _entries()]
    assert len(pairs) == len(set(pairs))


def test_map_has_bundles_and_single_jobs():
    """Both kinds are in the map, so the checks of both run."""
    assert _bundle_jobs() and _single_jobs()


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


@pytest.mark.parametrize("entry", _entries(), ids=_entry_id)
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


@pytest.mark.parametrize("entry", _entries(), ids=_entry_id)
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


@pytest.mark.parametrize("entry", _entries(), ids=_entry_id)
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


def test_path_check_counts_a_moved_file_under_both_paths():
    """A pull request that only moves a file out of (or into) a workflow's
    paths starts that workflow on Actions: GitHub matches the old and the new
    path. Without --no-renames, `git diff --name-only` prints only the new
    path, and the job would stop green without testing."""
    stop = _circle()["commands"]["stop-unless-workflow-paths"]["steps"][0]["run"][
        "command"
    ]
    assert '"--no-renames"' in stop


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


# ---------------------------------------------------------------------------
# Bundles
# ---------------------------------------------------------------------------


def _display_name(doc: dict, job_id: str, leg: dict) -> str:
    """The name a same-repository pull request run shows for ``job_id`` and
    the matrix ``leg`` while the offload is off (as ci_job_matrix names it);
    a reusable-workflow caller's own part (``<caller> / <callee>``)."""
    job = doc["jobs"][job_id]
    ctx = ci_job_matrix._context(
        "pull_request", {}, leg, {"CIRCLECI_PR_OFFLOAD": "false"}
    )
    raw = str(job.get("name") or "")
    shown = ci_job_matrix.evaluate(raw, ctx) if raw else job_id
    suffix = (
        f" ({', '.join(ci_job_matrix._shown(v) for v in leg.values())})" if leg else ""
    )
    return f"{shown}{'' if 'matrix.' in raw else suffix}"


@pytest.mark.parametrize("entry", _bundle_entries(), ids=_entry_id)
def test_bundle_entry_names_the_job_and_leg_of_gha_job(entry):
    """scripts/run_offload_bundle.py runs the job by `job` and `matrix`; the
    gate looks the result up by `gha_job`. They must be one Actions job."""
    workflows = _workflows_by_name()
    assert entry["workflow"] in workflows, f"no workflow named {entry['workflow']!r}"
    path, doc = workflows[entry["workflow"]]
    assert entry["job"] in (doc.get("jobs") or {}), (
        f"{path.name} has no job {entry['job']!r}"
    )
    job = doc["jobs"][entry["job"]]
    given = dict(entry.get("matrix") or {})
    if "strategy" in job:
        assert given, (
            f"{path.name}:{entry['job']} is a matrix job; the entry needs `matrix`"
        )
    # The leg among those the pull request runs with the offload off, as the
    # step runner picks it (exactly one, or it raises).
    leg = run_workflow_job_steps.select_matrix(job, given)
    name = _display_name(doc, entry["job"], leg)
    if "uses" in job:
        assert entry["gha_job"].startswith(f"{name} / "), (entry["gha_job"], name)
    else:
        assert name == entry["gha_job"], (
            f"{path.name}:{entry['job']} {given} shows as {name!r}, not {entry['gha_job']!r}"
        )
    expanded = [
        j
        for j in ci_job_matrix.expand(
            "pull_request", vars={"CIRCLECI_PR_OFFLOAD": "false"}
        )[0]
        if j.workflow == path.name and j.name == entry["gha_job"]
    ]
    assert [j.job.split(" / ")[0] for j in expanded] == [entry["job"]], expanded


def _job_runs(name: str) -> list[str]:
    doc = _circle()
    return [
        _flat(t) for t in _expanded_runs(doc["jobs"][name]["steps"], doc["commands"])
    ]


@pytest.mark.parametrize("circleci_job", _bundle_jobs())
def test_bundle_job_runs_its_own_entries_and_stops_when_none_is_selected(circleci_job):
    call = (
        "python scripts/run_offload_bundle.py --map .circleci/offload.toml "
        f"--circleci-job {circleci_job} "
    )
    runs = _job_runs(circleci_job)
    calls = [i for i, t in enumerate(runs) if call in t]
    select = [i for i in calls if "--select-only" in runs[i]]
    execute = [i for i in calls if "--select-only" not in runs[i]]
    assert len(select) == 1 and len(execute) == 1, runs
    # Nothing selected (exit 3) ends the job green before anything is installed.
    stop = runs[select[0]]
    assert '"$rc" -eq 3' in stop and "circleci-agent step halt" in stop
    assert select[0] < execute[0]
    assert re.search(r"--cpus \d+", runs[execute[0]]), runs[execute[0]]
    # Each job starts as on a fresh runner: what it made in /tmp goes.
    assert "--clean-tmp /tmp" in runs[execute[0]], runs[execute[0]]
    for text in (runs[select[0]], runs[execute[0]]):
        assert '--base-sha "$(git rev-parse origin/dev)"' in text
        assert '--pr-head-sha "$(cat /tmp/pr-head-sha)"' in text
        assert "--out-dir /tmp/run-steps" in text


def _bundle_module():
    spec = importlib.util.spec_from_file_location(
        "run_offload_bundle", ROOT / "scripts" / "run_offload_bundle.py"
    )
    assert spec and spec.loader
    module = sys.modules.get(spec.name)
    if module is None:
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("circleci_job", _bundle_jobs())
def test_bundle_keeps_the_caches_its_circleci_job_saves(circleci_job):
    """Between jobs the bundle removes the ignored files and empties
    RUNNER_TEMP (/tmp/run-steps/tmp); a path save_cache keeps there must be
    in KEEP_IGNORED / KEEP_TEMP, or the next job loses the restored cache
    and save_cache stores what the last job left."""
    bundle = _bundle_module()
    steps = _circle()["jobs"][circleci_job]["steps"]
    paths = [
        path
        for step in steps
        if isinstance(step, dict) and "save_cache" in step
        for path in step["save_cache"]["paths"]
    ]
    assert paths
    temp = "/tmp/run-steps/tmp/"
    for path in paths:
        if path.startswith(temp):
            assert path[len(temp) :].split("/")[0] in bundle.KEEP_TEMP, path
        elif not path.startswith(("/", "~")):
            assert path.strip("/") in bundle.KEEP_IGNORED, path


@pytest.mark.parametrize("circleci_job", _bundle_jobs())
def test_bundle_job_selects_before_installing(circleci_job):
    """A pull request that starts none of the bundle's jobs pays for the
    checkout and the step runner only: the selection comes before the apt
    install and the cache restore."""
    doc = _circle()
    steps = doc["jobs"][circleci_job]["steps"]
    names = [s if isinstance(s, str) else next(iter(s)) for s in steps]
    assert names[:3] == [
        "checkout-merged-with-dev",
        "setup-step-runner",
        "bundle-select",
    ]
    assert names.index("bundle-select") < names.index("restore_cache")
    assert steps[2]["bundle-select"]["circleci_job"] == circleci_job


@pytest.mark.parametrize("circleci_job", _single_jobs())
def test_single_job_does_not_run_a_bundle(circleci_job):
    """An entry without `job` is a CircleCI job written out in
    pr-offload.yml; it does not go through run_offload_bundle.py."""
    assert not any("run_offload_bundle.py" in t for t in _job_runs(circleci_job))
