"""scripts/run_workflow_job_steps.py runs an Actions job's steps on CircleCI.

The CircleCI job `lint-gates` (.circleci/pr-offload.yml) runs the steps of
lint-gates.yml's `lint` job with it, so the steps are not copied. These tests
keep the runner's Actions semantics (``if:``, outputs, env, failures) and keep
every step of the `lint` job runnable there: a new action without a
replacement, or a step that reads a token, fails here on the pull request that
adds it instead of on CircleCI.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "run_workflow_job_steps.py"
LINT_GATES = ROOT / ".github" / "workflows" / "lint-gates.yml"
CIRCLE = ROOT / ".circleci" / "pr-offload.yml"

_SPEC = importlib.util.spec_from_file_location("run_workflow_job_steps", SCRIPT)
assert _SPEC and _SPEC.loader
runner = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = runner
_SPEC.loader.exec_module(runner)


def _run(tmp_path: Path) -> object:
    (tmp_path / "out").mkdir(exist_ok=True)
    temp = tmp_path / "out" / "tmp"
    temp.mkdir(exist_ok=True)
    arts = tmp_path / "out" / "artifacts"
    arts.mkdir(exist_ok=True)
    summary = arts / "summary.md"
    summary.touch()
    return runner.Run(
        tmp_path, temp, arts, summary, "a" * 40, "b" * 40, "c" * 40, "pull_request"
    )


def _job(tmp_path: Path, steps: list[dict], env: dict | None = None) -> int:
    doc = {
        "jobs": {
            "j": {
                "runs-on": "ubuntu-24.04",
                "steps": steps,
                **({"env": env} if env else {}),
            }
        }
    }
    return runner.run_job(_run(tmp_path), doc, "j")


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs bash steps the way the Linux CircleCI job does; the runner is Linux-only",
)
def test_outputs_env_and_path_carry_between_steps(tmp_path):
    rc = _job(
        tmp_path,
        [
            {
                "id": "a",
                "run": (
                    'echo "foo=bar" >> "$GITHUB_OUTPUT"\n'
                    "{ echo 'MULTI<<EOF'; echo one; echo two; echo EOF; } >> \"$GITHUB_ENV\"\n"
                    'echo "X=1" >> "$GITHUB_ENV"\n'
                    'mkdir -p bin && printf "#!/bin/sh\\necho tool\\n" > bin/tool && chmod +x bin/tool\n'
                    'echo "$PWD/bin" >> "$GITHUB_PATH"'
                ),
            },
            {
                "if": "steps.a.outputs.foo == 'bar'",
                "env": {
                    "FROM_EXPR": "${{ steps.a.outputs.foo }}-${{ github.event.pull_request.base.sha }}"
                },
                "run": 'printf "%s|%s|%s|%s" "$X" "$MULTI" "$FROM_EXPR" "$(tool)" > got.txt',
            },
        ],
    )
    assert rc == 0
    assert (tmp_path / "got.txt").read_text() == f"1|one\ntwo|bar-{'b' * 40}|tool"


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs bash steps the way the Linux CircleCI job does; the runner is Linux-only",
)
def test_a_failure_skips_default_steps_and_runs_not_cancelled_ones(tmp_path):
    rc = _job(
        tmp_path,
        [
            {"id": "bad", "run": "exit 3"},
            {"id": "default", "run": "touch default"},
            {
                "id": "implied",
                "if": "github.event_name == 'pull_request'",
                "run": "touch implied",
            },
            {
                "id": "report",
                "if": "${{ !cancelled() }}",
                "env": {"STEPS": "${{ toJSON(steps) }}"},
                "run": 'printf "%s" "$STEPS" > steps.json',
            },
            {"id": "on-failure", "if": "failure()", "run": "touch on-failure"},
        ],
    )
    assert rc == 1
    assert not (tmp_path / "default").exists()
    assert not (tmp_path / "implied").exists()  # success() is implied
    assert (tmp_path / "on-failure").exists()
    steps = yaml.safe_load((tmp_path / "steps.json").read_text())
    assert steps["bad"]["outcome"] == "failure"
    assert steps["default"]["outcome"] == "skipped"


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs bash steps the way the Linux CircleCI job does; the runner is Linux-only",
)
def test_continue_on_error_keeps_the_job_green(tmp_path):
    rc = _job(
        tmp_path,
        [
            {"id": "x", "run": "exit 1", "continue-on-error": True},
            {"run": "touch after"},
        ],
    )
    assert rc == 0
    assert (tmp_path / "after").exists()


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs bash steps the way the Linux CircleCI job does; the runner is Linux-only",
)
def test_shell_bash_uses_pipefail_and_the_default_does_not(tmp_path):
    assert _job(tmp_path, [{"run": "false | true"}]) == 0
    assert _job(tmp_path, [{"shell": "bash", "run": "false | true"}]) == 1


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs bash steps the way the Linux CircleCI job does; the runner is Linux-only",
)
def test_null_renders_as_empty_and_job_env_is_set(tmp_path):
    rc = _job(
        tmp_path,
        [
            {
                "env": {"SEED": "${{ inputs.fuzz_seed }}"},
                "run": 'printf "[%s][%s]" "$SEED" "$JOBV" > got.txt',
            }
        ],
        env={"JOBV": "v"},
    )
    assert rc == 0
    assert (tmp_path / "got.txt").read_text() == "[][v]"


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs bash steps the way the Linux CircleCI job does; the runner is Linux-only",
)
def test_an_action_without_a_replacement_fails_the_job(tmp_path):
    assert (
        _job(
            tmp_path,
            [{"uses": "someone/new-action@v1"}, {"if": "always()", "run": "touch ran"}],
        )
        == 1
    )
    assert (tmp_path / "ran").exists()


@pytest.mark.parametrize(
    "value",
    [
        "${{ secrets.GITHUB_TOKEN }}",
        "${{ github.token }}",
        "${{ join(github.event.pull_request.labels.*.name, ',') }}",
    ],
)
def test_a_run_step_reading_a_github_only_value_fails(tmp_path, value):
    assert _job(tmp_path, [{"env": {"V": value}, "run": "true"}]) == 1


def test_a_skipped_step_may_read_a_github_only_value(tmp_path):
    step = {
        "if": "github.event_name != 'pull_request'",
        "env": {"T": "${{ github.token }}"},
        "run": "true",
    }
    assert _job(tmp_path, [step]) == 0


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs bash steps the way the Linux CircleCI job does; the runner is Linux-only",
)
def test_comment_steps_are_skipped_and_uploads_are_kept(tmp_path):
    (tmp_path / "report.md").write_text("r")
    rc = _job(
        tmp_path,
        [
            {
                "uses": "marocchino/sticky-pull-request-comment@v3.0.5",
                "id": "c",
                "with": {"path": "report.md"},
            },
            {
                "uses": "actions/upload-artifact@v7.0.2",
                "with": {
                    "name": "rep-${{ github.run_id }}",
                    "path": "report.md\nmissing.md",
                },
            },
            {"id": "after", "if": "steps.c.outcome == 'skipped'", "run": "touch after"},
        ],
    )
    assert rc == 0
    assert (tmp_path / "after").exists()
    assert list((tmp_path / "out" / "artifacts").glob("rep-*/report.md"))


# --------------------------------------------------------------------------
# lint-gates.yml's `lint` job, as the CircleCI job `lint-gates` runs it
# --------------------------------------------------------------------------


def _lint_plan(tmp_path):
    doc = yaml.safe_load(LINT_GATES.read_text(encoding="utf-8"))
    return runner.plan(_run(tmp_path), doc, "lint")


def test_every_lint_step_a_pull_request_runs_can_run_on_circleci(tmp_path):
    problems = [
        (label, what)
        for label, what in _lint_plan(tmp_path)
        if what.startswith(("unsupported", "github-only"))
    ]
    assert not problems, (
        "These steps of lint-gates.yml's `lint` job cannot run on CircleCI (job "
        "`lint-gates`): give the action a replacement in "
        "scripts/run_workflow_job_steps.py HANDLERS, or move the step to the "
        f"`lint-github` job, which stays on Actions: {problems}"
    )


def test_the_lint_plan_runs_the_checks_and_skips_what_only_a_push_runs(tmp_path):
    plan = dict(_lint_plan(tmp_path))
    for step_id in (
        "actionlint",
        "codespell",
        "markdownlint",
        "hadolint",
        "ruff-check",
        "gitleaks",
        "gitleaks-tree",
        "link-internal",
        "link-external-pr",
        "link-check",
    ):
        assert plan[step_id] != "skip", step_id
    assert plan["rulesets-live"] == "skip"
    assert plan["link-external-schedule"] == "skip"


def test_the_github_only_checks_stay_on_actions():
    doc = yaml.safe_load(LINT_GATES.read_text(encoding="utf-8"))
    ids = {s.get("id") for s in doc["jobs"]["lint-github"]["steps"]}
    assert {
        "action-sha-drift",
        "dependency-review",
        "migration-signal",
        "migration-guide-lint",
    } <= ids
    lint_ids = {s.get("id") for s in doc["jobs"]["lint"]["steps"]}
    assert not ids & lint_ids - {None}
    assert "if" not in doc["jobs"]["lint-github"], "lint-github runs on every event"


def test_bundled_tool_versions_follow_the_action_refs():
    text = LINT_GATES.read_text(encoding="utf-8")
    md = re.search(r"DavidAnson/markdownlint-cli2-action@(\S+)", text).group(1)
    gl = re.search(r"gitleaks/gitleaks-action@(\S+)", text).group(1)
    assert md in runner.MARKDOWNLINT_CLI2, (
        "add the markdownlint-cli2 version this action ref bundles"
    )
    assert gl in runner.GITLEAKS_ACTION, (
        "add the gitleaks version this action ref uses by default"
    )


def test_circleci_runs_this_job_with_the_runner():
    doc = yaml.safe_load(CIRCLE.read_text(encoding="utf-8"))
    text = yaml.safe_dump(doc["jobs"]["lint-gates"])
    assert "scripts/run_workflow_job_steps.py" in text
    assert "--workflow .github/workflows/lint-gates.yml" in text
    assert "--job lint" in text


def test_plan_cli_exits_zero_for_lint_gates(tmp_path):
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    res = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--workflow",
            str(LINT_GATES),
            "--job",
            "lint",
            "--base-sha",
            head,
            "--pr-head-sha",
            head,
            "--out-dir",
            str(tmp_path),
            "--plan",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stdout + res.stderr


def test_lychee_is_the_static_musl_build():
    """The gnu build needs GLIBC_2.38+, missing on the CircleCI image, and
    every lychee step failed to start there (PR #1438)."""
    import inspect

    import run_workflow_job_steps as runner

    source = inspect.getsource(runner._lychee)
    assert "x86_64-unknown-linux-musl" in source
    assert "linux-gnu" not in source
    assert ".sha256" in source


# --------------------------------------------------------------------------
# Matrix legs, reusable workflows and composite actions (the build of
# test-multilingual-tts.yml and the Go CI jobs)
# --------------------------------------------------------------------------


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs bash steps the way the Linux CircleCI job does; the runner is Linux-only",
)
def test_composite_action_gets_inputs_and_returns_outputs(tmp_path):
    _write(
        tmp_path / ".github/actions/demo/action.yml",
        """
name: demo
inputs:
  who: {required: true}
  greeting: {default: hello}
outputs:
  said:
    value: ${{ steps.say.outputs.text }}
runs:
  using: composite
  steps:
    - id: say
      shell: bash
      run: echo "text=${{ inputs.greeting }} ${{ inputs.who }}" >> "$GITHUB_OUTPUT"
    - if: inputs.who == 'nobody'
      shell: bash
      run: touch should-not-exist
""",
    )
    rc = _job(
        tmp_path,
        [
            {"id": "d", "uses": "./.github/actions/demo", "with": {"who": "ci"}},
            {"run": 'printf "%s" "${{ steps.d.outputs.said }}" > got.txt'},
        ],
    )
    assert rc == 0
    assert (tmp_path / "got.txt").read_text() == "hello ci"
    assert not (tmp_path / "should-not-exist").exists()
    # The composite's own step ids do not leak into the job's `steps`.
    assert "say" not in runner._STATE.steps


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs bash steps the way the Linux CircleCI job does; the runner is Linux-only",
)
def test_a_failing_composite_fails_its_step_unless_continue_on_error(tmp_path):
    _write(
        tmp_path / ".github/actions/bad/action.yml",
        "runs:\n  using: composite\n  steps:\n    - shell: bash\n      run: exit 4\n",
    )
    assert (
        _job(tmp_path, [{"uses": "./.github/actions/bad"}, {"run": "touch after"}]) == 1
    )
    assert not (tmp_path / "after").exists()
    rc = _job(
        tmp_path,
        [
            {"id": "b", "uses": "./.github/actions/bad", "continue-on-error": True},
            {"if": "steps.b.outcome == 'failure'", "run": "touch after"},
        ],
    )
    assert rc == 0
    assert (tmp_path / "after").exists()


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs bash steps the way the Linux CircleCI job does; the runner is Linux-only",
)
def test_job_defaults_custom_shells_and_hash_files(tmp_path):
    _write(tmp_path / "sub" / "a.txt", "a")
    doc = {
        "jobs": {
            "j": {
                "defaults": {"run": {"working-directory": "sub"}},
                "steps": [
                    {"shell": "bash -e {0}", "run": "false | true; pwd > here.txt"},
                    {
                        "env": {
                            "H": "${{ hashFiles('sub/a*') }}|${{ hashFiles('none/*') }}"
                        },
                        "run": 'printf "%s" "$H" > hash.txt',
                    },
                ],
            }
        }
    }
    assert runner.run_job(_run(tmp_path), doc, "j") == 0
    assert (tmp_path / "sub" / "here.txt").read_text().strip() == str(tmp_path / "sub")
    import hashlib

    want = hashlib.sha256(hashlib.sha256(b"a").digest()).hexdigest()
    assert (tmp_path / "sub" / "hash.txt").read_text() == f"{want}|"


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs bash steps the way the Linux CircleCI job does; the runner is Linux-only",
)
def test_cache_restore_hits_only_when_every_path_is_there(tmp_path):
    (tmp_path / "have").mkdir()
    (tmp_path / "have" / "f").write_text("x")
    rc = _job(
        tmp_path,
        [
            {
                "id": "hit",
                "uses": "actions/cache/restore@v5",
                "with": {"path": "have", "key": "k"},
            },
            {
                "id": "miss",
                "uses": "actions/cache/restore@v5",
                "with": {"path": "have\nmissing", "key": "k"},
            },
            {
                "run": 'printf "%s %s" "${{ steps.hit.outputs.cache-hit }}" "${{ steps.miss.outputs.cache-hit }}" > got.txt'
            },
        ],
    )
    assert rc == 0
    assert (tmp_path / "got.txt").read_text() == "true false"


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs bash steps the way the Linux CircleCI job does; the runner is Linux-only",
)
def test_cpus_puts_an_nproc_first_on_the_path(tmp_path):
    run = _run(tmp_path)
    run.cpus = 2
    doc = {"jobs": {"j": {"steps": [{"run": "nproc > n.txt"}]}}}
    assert runner.run_job(run, doc, "j") == 0
    assert (tmp_path / "n.txt").read_text().strip() == "2"


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs bash steps the way the Linux CircleCI job does; the runner is Linux-only",
)
def test_an_optional_github_token_env_runs_empty(tmp_path):
    step = {
        "env": {
            "GITHUB_TOKEN": "${{ github.event_name == 'pull_request' && github.token || '' }}"
        },
        "run": 'printf "[%s]" "$GITHUB_TOKEN" > got.txt',
    }
    assert _job(tmp_path, [step]) == 0
    assert (tmp_path / "got.txt").read_text() == "[]"
    secret = {"env": {"GITHUB_TOKEN": "${{ secrets.PAT }}"}, "run": "true"}
    assert _job(tmp_path, [secret]) == 1


def test_select_matrix_picks_the_pull_request_leg_with_the_offload_off():
    job = {
        "strategy": {
            "matrix": {
                "os": "${{ fromJSON(vars.CIRCLECI_PR_OFFLOAD != 'false' && '[\"mac\"]' || '[\"linux\",\"mac\"]') }}",
                "include": [{"os": "linux", "rid": "linux-x64"}],
                "exclude": [
                    {"os": "${{ github.event_name == 'pull_request' && 'win' || '' }}"}
                ],
            }
        }
    }
    assert runner.select_matrix(job, {"os": "linux"}) == {
        "os": "linux",
        "rid": "linux-x64",
    }
    with pytest.raises(ValueError):
        runner.select_matrix(job, {"os": "win"})
    with pytest.raises(ValueError):
        runner.select_matrix({}, {"os": "linux"})


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs bash steps the way the Linux CircleCI job does; the runner is Linux-only",
)
def test_resolve_job_runs_the_callee_with_typed_inputs(tmp_path):
    _write(
        tmp_path / ".github/workflows/callee.yml",
        """
on:
  workflow_call:
    inputs:
      os: {type: string, required: true}
      tests: {type: boolean, default: true}
      e2e: {type: string, default: none}
jobs:
  build:
    runs-on: ${{ inputs.os }}
    steps:
      - run: printf "%s %s %s" "${{ inputs.os }}" "${{ inputs.tests }}" "${{ inputs.e2e }}" > got.txt
""",
    )
    caller = {
        "jobs": {
            "b": {
                "strategy": {"matrix": {"os": ["ubuntu-latest", "macos-latest"]}},
                "uses": "./.github/workflows/callee.yml",
                "with": {
                    "os": "${{ matrix.os }}",
                    "tests": "${{ github.event_name != 'pull_request' }}",
                },
            }
        }
    }
    run = _run(tmp_path)
    doc, job_id, inputs, matrix = runner.resolve_job(
        run, caller, "b", {"os": "ubuntu-latest"}
    )
    assert job_id == "build"
    assert inputs == {"os": "ubuntu-latest", "tests": False, "e2e": "none"}
    assert runner.run_job(run, doc, job_id, inputs, matrix) == 0
    assert (tmp_path / "got.txt").read_text() == "ubuntu-latest false none"


def test_trx_becomes_junit(tmp_path):
    trx = _write(
        tmp_path / "Proj.Tests" / "TestResults" / "test-results.xml",
        """<?xml version="1.0"?>
<TestRun xmlns="http://microsoft.com/schemas/VisualStudio/TeamTest/2010">
  <Results>
    <UnitTestResult testId="1" testName="Ok" outcome="Passed" duration="00:00:01.5000000"/>
    <UnitTestResult testId="2" testName="Bad" outcome="Failed" duration="00:00:00.1">
      <Output><ErrorInfo><Message>boom</Message><StackTrace>at X</StackTrace></ErrorInfo></Output>
    </UnitTestResult>
    <UnitTestResult testId="3" testName="Skip" outcome="NotExecuted"/>
  </Results>
  <TestDefinitions>
    <UnitTest id="1"><TestMethod className="A.B" name="Ok"/></UnitTest>
  </TestDefinitions>
</TestRun>
""",
    )
    import xml.etree.ElementTree as ET

    suite = ET.fromstring(runner.trx_to_junit(trx))
    assert suite.get("name") == "Proj.Tests"
    assert (suite.get("tests"), suite.get("failures"), suite.get("skipped")) == (
        "3",
        "1",
        "1",
    )
    first = suite.find("testcase")
    assert (first.get("classname"), first.get("time")) == ("A.B", "1.500")
    assert "boom" in suite.find("testcase/failure").text


# The Actions jobs .circleci/pr-offload.yml runs with this runner besides
# lint-gates: (CircleCI job, workflow, Actions job id, --matrix values).
OFFLOADED_RUNS = [
    (
        "multilingual-tts-ubuntu",
        "test-multilingual-tts.yml",
        "build_and_test",
        {"os": "ubuntu-latest"},
    ),
    ("go-unit-test-ubuntu", "go-ci.yml", "unit-test", {"os": "ubuntu-24.04"}),
    ("go-openjtalk", "go-ci.yml", "openjtalk", {"go": "pinned"}),
]


@pytest.mark.parametrize(
    "circle_job,workflow,job,matrix", OFFLOADED_RUNS, ids=[r[0] for r in OFFLOADED_RUNS]
)
def test_every_step_of_an_offloaded_job_can_run_on_circleci(
    tmp_path, circle_job, workflow, job, matrix
):
    run = _run(tmp_path)
    run.workspace = ROOT
    doc = yaml.safe_load(
        (ROOT / ".github" / "workflows" / workflow).read_text(encoding="utf-8")
    )
    doc, job_id, inputs, leg = runner.resolve_job(run, doc, job, matrix)
    steps = runner.plan(run, doc, job_id, inputs, leg)
    problems = [
        (label, what)
        for label, what in steps
        if what.startswith(("unsupported", "github-only"))
    ]
    assert not problems, (
        f"These steps of {workflow} (job {job}) cannot run on CircleCI (job "
        f"`{circle_job}`): give the action a replacement in "
        f"scripts/run_workflow_job_steps.py HANDLERS, or keep the job on Actions: {problems}"
    )
    assert any(what == "run" for _, what in steps)


@pytest.mark.parametrize(
    "circle_job,workflow,job,matrix", OFFLOADED_RUNS, ids=[r[0] for r in OFFLOADED_RUNS]
)
def test_circleci_runs_the_offloaded_job_with_the_runner(
    circle_job, workflow, job, matrix
):
    doc = yaml.safe_load(CIRCLE.read_text(encoding="utf-8"))
    calls = [
        s["run-workflow-job"]
        for s in doc["jobs"][circle_job]["steps"]
        if isinstance(s, dict) and "run-workflow-job" in s
    ]
    assert len(calls) == 1
    call = calls[0]
    assert (call["workflow"], call["job"]) == (workflow, job)
    args = call.get("args", "").split()
    for key, value in matrix.items():
        assert f"{key}={value}" in args
    # nproc reports the host's CPUs in a CircleCI Docker job.
    vcpus = {"small": "1", "medium": "2", "large": "4"}[
        doc["jobs"][circle_job]["resource_class"]
    ]
    assert args[args.index("--cpus") + 1] == vcpus


def test_tts_build_uses_the_test_multilingual_inputs(tmp_path):
    """The CircleCI job builds what a pull request builds: no C++ test build
    (include-tests is false on a pull request, #1439) and the E2E tests."""
    run = _run(tmp_path)
    run.workspace = ROOT
    doc = yaml.safe_load(
        (ROOT / ".github/workflows/test-multilingual-tts.yml").read_text(
            encoding="utf-8"
        )
    )
    _, job_id, inputs, _ = runner.resolve_job(
        run, doc, "build_and_test", {"os": "ubuntu-latest"}
    )
    assert job_id == "build"
    assert inputs["include-tests"] is False
    assert inputs["e2e"] == "multilingual"
    assert inputs["os"] == "ubuntu-latest"
