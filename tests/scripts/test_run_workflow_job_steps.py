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
import json
import os
import re
import shutil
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


# --------------------------------------------------------------------------
# Replacements of the setup / cache / artifact / lint actions the Rust, WASM,
# npm and Go jobs use. Network calls (`_download`, `_fetch_json`) are
# monkeypatched: these tests never leave the machine.
# --------------------------------------------------------------------------

_LINUX_ONLY = pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs sh scripts the way the Linux CircleCI job does; the runner is Linux-only",
)


def _fresh(tmp_path: Path, monkeypatch) -> object:
    runner._STATE.__init__()
    runner._STATE.workspace = tmp_path
    monkeypatch.setenv("RUN_STEPS_TOOL_CACHE", str(tmp_path / "toolcache"))
    return _run(tmp_path)


def _offline(monkeypatch) -> None:
    def boom(*args, **kwargs):
        raise AssertionError(f"no network expected: {args}")

    monkeypatch.setattr(runner, "_download", boom)
    monkeypatch.setattr(runner, "_fetch_json", boom)


def _serve(monkeypatch, files: dict[str, bytes], json_docs: dict | None = None):
    """``_download`` / ``_fetch_json`` answering from ``files`` / ``json_docs``;
    an unknown URL is a 404. Returns the list of requested URLs."""
    import urllib.error

    calls: list[str] = []

    def download(url, dest, attempts=3):
        calls.append(url)
        if url not in files:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        Path(dest).write_bytes(files[url])

    def fetch_json(url):
        calls.append(url)
        if url not in (json_docs or {}):
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        return json_docs[url]

    monkeypatch.setattr(runner, "_download", download)
    monkeypatch.setattr(runner, "_fetch_json", fetch_json)
    return calls


def _tarball(members: dict[str, str], mode: str = "w:gz") -> bytes:
    import io
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode=mode) as tf:
        for name, text in members.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o755
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _sha(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def _script(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + text, encoding="utf-8")
    path.chmod(0o755)
    return path


def _act(run, uses: str, with_: dict | None = None, env: dict | None = None):
    step = {"uses": uses, **({"with": with_} if with_ is not None else {})}
    return runner.handler_for(uses)(run, step, runner.context(run), env or {})


def test_plan_classifies_the_new_actions_as_replacements(tmp_path):
    actions = [
        "actions/setup-node@v6.5.0",
        "actions/download-artifact@v8.0.2",
        "dtolnay/rust-toolchain@stable",
        "Swatinem/rust-cache@v2",
        "taiki-e/install-action@v2.91.1",
        "golangci/golangci-lint-action@v9.3.0",
        "dorny/paths-filter@v4.0.3",
    ]
    doc = {"jobs": {"j": {"steps": [{"uses": a} for a in actions]}}}
    kinds = [what for _, what in runner.plan(_run(tmp_path), doc, "j")]
    assert kinds == [f"uses:{a.split('@', 1)[0]}" for a in actions]


# ---- actions/setup-node ----------------------------------------------------

_NODE_INDEX = [
    {"version": "v25.1.0", "files": ["linux-x64", "osx-arm64-tar"], "lts": False},
    {"version": "v24.3.0", "files": ["linux-x64"], "lts": "Krypton"},
    {"version": "v24.2.0", "files": ["linux-x64"], "lts": "Krypton"},
    {"version": "v22.9.0", "files": ["linux-x64"], "lts": "Jod"},
]


def _node_dist(version: str, sha: str | None = None) -> dict[str, bytes]:
    name = f"node-{version}-linux-x64"
    tar = _tarball({f"{name}/bin/node": f"#!/bin/sh\necho {version}\n"})
    base = f"https://nodejs.org/dist/{version}"
    return {
        f"{base}/{name}.tar.gz": tar,
        f"{base}/SHASUMS256.txt": f"{sha or _sha(tar)}  {name}.tar.gz\n0000  other\n".encode(),
    }


@pytest.mark.parametrize(
    "spec,want",
    [
        ("24.x", "v24.3.0"),
        ("24", "v24.3.0"),
        ("v24.2.0", "v24.2.0"),
        ("lts/*", "v24.3.0"),
        ("lts/jod", "v22.9.0"),
        ("latest", "v25.1.0"),
        ("22.9", "v22.9.0"),
    ],
)
def test_node_version_is_picked_from_the_index(spec, want):
    assert runner._node_pick(_NODE_INDEX, spec)["version"] == want


@pytest.mark.parametrize("spec", [">=18", "^24", "24.x || 22.x", "lts"])
def test_node_version_ranges_are_rejected(spec):
    with pytest.raises(ValueError):
        runner._node_pick(_NODE_INDEX, spec)


@_LINUX_ONLY
def test_setup_node_installs_from_nodejs_org_and_reuses_the_tool_cache(
    tmp_path, monkeypatch
):
    run = _fresh(tmp_path, monkeypatch)
    empty = tmp_path / "empty-path"
    empty.mkdir()
    calls = _serve(
        monkeypatch,
        _node_dist("v24.3.0"),
        {"https://nodejs.org/dist/index.json": _NODE_INDEX},
    )
    rc, out = _act(
        run,
        "actions/setup-node@v6.5.0",
        {"node-version": "24.x", "package-manager-cache": "false"},
        {"PATH": str(empty)},
    )
    assert (rc, out) == (0, {"node-version": "v24.3.0"})
    bin_dir = Path(runner._STATE.path[-1])
    assert bin_dir == tmp_path / "toolcache/node/v24.3.0/node-v24.3.0-linux-x64/bin"
    assert (bin_dir / "node").exists()
    assert len(calls) == 3
    # A later job (the tool cache restored by CircleCI) downloads nothing.
    runner._STATE.__init__()
    _offline(monkeypatch)
    rc, out = _act(
        run, "actions/setup-node@v6.5.0", {"node-version": "24"}, {"PATH": str(empty)}
    )
    assert (rc, out) == (0, {"node-version": "v24.3.0"})
    assert runner._STATE.path[-1] == str(bin_dir)


@_LINUX_ONLY
def test_setup_node_uses_a_matching_node_on_the_path(tmp_path, monkeypatch):
    run = _fresh(tmp_path, monkeypatch)
    _offline(monkeypatch)
    fake = tmp_path / "fakebin"
    _script(fake / "node", "echo v24.9.1\n")
    rc, out = _act(
        run, "actions/setup-node@v6.5.0", {"node-version": "24.x"}, {"PATH": str(fake)}
    )
    assert (rc, out) == (0, {"node-version": "v24.9.1"})


@_LINUX_ONLY
def test_setup_node_reads_node_version_file(tmp_path, monkeypatch):
    run = _fresh(tmp_path, monkeypatch)
    _offline(monkeypatch)
    fake = tmp_path / "fakebin"
    _script(fake / "node", "echo v22.9.0\n")
    (tmp_path / ".nvmrc").write_text("v22\n")
    rc, out = _act(
        run,
        "actions/setup-node@v6.5.0",
        {"node-version-file": ".nvmrc"},
        {"PATH": str(fake)},
    )
    assert (rc, out) == (0, {"node-version": "v22.9.0"})


@_LINUX_ONLY
def test_setup_node_checksum_mismatch_fails(tmp_path, monkeypatch):
    run = _fresh(tmp_path, monkeypatch)
    empty = tmp_path / "empty-path"
    empty.mkdir()
    _serve(
        monkeypatch,
        _node_dist("v24.3.0", sha="0" * 64),
        {"https://nodejs.org/dist/index.json": _NODE_INDEX},
    )
    with pytest.raises(ValueError, match="sha256"):
        _act(
            run,
            "actions/setup-node@v6.5.0",
            {"node-version": "24.x"},
            {"PATH": str(empty)},
        )
    assert not (tmp_path / "toolcache/node/v24.3.0/node-v24.3.0-linux-x64").exists()


def test_setup_node_rejects_inputs_it_cannot_honour(tmp_path, monkeypatch):
    run = _fresh(tmp_path, monkeypatch)
    _offline(monkeypatch)
    assert _act(run, "actions/setup-node@v6.5.0", {})[0] == 1
    assert (
        _act(
            run,
            "actions/setup-node@v6.5.0",
            {"node-version": "24", "registry-url": "https://registry.npmjs.org"},
        )[0]
        == 1
    )


# ---- actions/upload-artifact + actions/download-artifact --------------------


@_LINUX_ONLY
def test_upload_artifact_keeps_the_actions_layout(tmp_path):
    _write(tmp_path / "dist/a.txt", "a")
    _write(tmp_path / "dist/sub/b.txt", "b")
    _write(tmp_path / "dist/.hidden", "h")
    _write(tmp_path / "x/one.txt", "1")
    _write(tmp_path / "y/two.txt", "2")
    _write(tmp_path / "y/z/three.txt", "3")
    rc = _job(
        tmp_path,
        [
            {
                "uses": "actions/upload-artifact@v7.0.2",
                "with": {"name": "d", "path": "dist/"},
            },
            {
                "uses": "actions/upload-artifact@v7.0.2",
                "with": {"name": "one", "path": "x/one.txt"},
            },
            {
                "uses": "actions/upload-artifact@v7.0.2",
                "with": {"name": "lca", "path": "y/two.txt\ny/z/*.txt"},
            },
            {
                "uses": "actions/upload-artifact@v7.0.2",
                "with": {"name": "none", "path": "nope/*"},
            },
        ],
    )
    assert rc == 0
    arts = tmp_path / "out" / "artifacts"

    def files(name):
        return sorted(
            str(p.relative_to(arts / name))
            for p in (arts / name).rglob("*")
            if p.is_file()
        )

    # A directory's contents sit at the artifact root, hidden files are left
    # out, a single file has no directories, several paths keep the layout
    # below their common ancestor; nothing found makes no artifact.
    assert files("d") == ["a.txt", "sub/b.txt"]
    assert files("one") == ["one.txt"]
    assert files("lca") == ["two.txt", "z/three.txt"]
    assert not (arts / "none").exists()


@_LINUX_ONLY
def test_download_artifact_round_trips_with_upload(tmp_path):
    _write(tmp_path / "dist/a.txt", "a")
    _write(tmp_path / "dist/sub/b.txt", "b")
    _write(tmp_path / "w/p1.wav", "1")
    _write(tmp_path / "w/p2.wav", "2")
    up = "actions/upload-artifact@v7.0.2"
    down = "actions/download-artifact@v8.0.2"
    rc = _job(
        tmp_path,
        [
            {"uses": up, "with": {"name": "dist", "path": "dist"}},
            {"uses": up, "with": {"name": "p-1", "path": "w/p1.wav"}},
            {"uses": up, "with": {"name": "p-2", "path": "w/p2.wav"}},
            {"id": "one", "uses": down, "with": {"name": "dist", "path": "got/one"}},
            {"uses": down, "with": {"pattern": "p-*", "path": "got/sep"}},
            {
                "uses": down,
                "with": {
                    "pattern": "p-*",
                    "path": "got/merged",
                    "merge-multiple": True,
                },
            },
            {"uses": down, "with": {"pattern": "p-1", "path": "got/single"}},
            {"uses": down, "with": {"path": "got/all"}},
            {
                "id": "nomatch",
                "uses": down,
                "with": {"pattern": "zzz-*", "path": "got/none"},
            },
            {"run": 'printf "%s" "${{ steps.one.outputs.download-path }}" > dl.txt'},
        ],
    )
    assert rc == 0
    got = tmp_path / "got"
    assert (got / "one/a.txt").read_text() == "a"
    assert (got / "one/sub/b.txt").read_text() == "b"
    assert (got / "sep/p-1/p1.wav").exists() and (got / "sep/p-2/p2.wav").exists()
    assert (got / "merged/p1.wav").exists() and (got / "merged/p2.wav").exists()
    assert (got / "single/p1.wav").exists()
    assert sorted(p.name for p in (got / "all").iterdir()) == ["dist", "p-1", "p-2"]
    assert (tmp_path / "dl.txt").read_text() == str(got / "one")
    # A pattern that matches nothing downloads nothing and does not fail (as
    # on Actions); a missing name fails.
    assert runner._STATE.steps["nomatch"]["outcome"] == "success"
    assert (
        _job(
            tmp_path,
            [{"uses": down, "with": {"name": "missing"}}, {"run": "touch after"}],
        )
        == 1
    )


# ---- dtolnay/rust-toolchain + Swatinem/rust-cache ---------------------------


@pytest.mark.parametrize(
    "uses,with_,want",
    [
        ("dtolnay/rust-toolchain@stable", {}, "stable"),
        ("dtolnay/rust-toolchain@1.88", {}, "1.88"),
        ("dtolnay/rust-toolchain@nightly", {}, "nightly"),
        ("dtolnay/rust-toolchain@nightly-2025-01-01", {}, "nightly-2025-01-01"),
        ("dtolnay/rust-toolchain@stable", {"toolchain": "1.92"}, "1.92"),
        ("dtolnay/rust-toolchain@master", {"toolchain": "beta"}, "beta"),
    ],
)
def test_rust_toolchain_name(uses, with_, want):
    assert runner._rust_toolchain(uses, with_) == want


def test_rust_toolchain_needs_a_toolchain_on_a_non_toolchain_ref():
    for ref in ("master", "v1", "0123456789abcdef0123456789abcdef01234567"):
        with pytest.raises(ValueError):
            runner._rust_toolchain(f"dtolnay/rust-toolchain@{ref}", {})


def test_rust_toolchain_short_minor_follows_the_action():
    # 1.9 means 1.90 once 1.90 exists (the action's date arithmetic).
    days_at_1_95 = 16569 + 95 * 42
    assert runner._rust_parse_toolchain("1.9", days_at_1_95) == "1.90"
    assert runner._rust_parse_toolchain("1.88", days_at_1_95) == "1.88"
    assert runner._rust_parse_toolchain("1.9", 16569 + 80 * 42) == "1.9"


_RUSTC_VV = (
    "printf 'rustc 1.88.0 (6b00bc388 2025-06-23)\\nbinary: rustc\\n"
    "commit-hash: 6b00bc3880198600130e1cf62b8f8a93494488cc\\n"
    "commit-date: 2025-06-23\\nhost: x86_64-unknown-linux-gnu\\nrelease: 1.88.0\\n'\n"
)


@_LINUX_ONLY
def test_rust_toolchain_installs_with_rustup_and_sets_the_action_env(
    tmp_path, monkeypatch
):
    run = _fresh(tmp_path, monkeypatch)
    _offline(monkeypatch)
    fake = tmp_path / "fakebin"
    log = tmp_path / "rustup.log"
    _script(fake / "rustup", 'echo "$@" >> "$LOG"\n')
    _script(fake / "rustc", _RUSTC_VV)
    env = {
        "PATH": str(fake),
        "LOG": str(log),
        "CARGO_HOME": str(tmp_path / "cargo"),
        "CARGO_TERM_COLOR": "never",
    }
    rc, out = _act(
        run,
        "dtolnay/rust-toolchain@stable",
        {
            "toolchain": "1.88",
            "components": "clippy, rustfmt",
            "targets": "wasm32-unknown-unknown",
        },
        env,
    )
    assert (rc, out) == (0, {"name": "1.88", "cachekey": "202506236b00"})
    assert log.read_text().splitlines() == [
        "toolchain install 1.88 --target wasm32-unknown-unknown --component clippy "
        "--component rustfmt --profile minimal --no-self-update --force-non-host",
        "default 1.88 --force-non-host",
    ]
    assert runner._STATE.env["CARGO_INCREMENTAL"] == "0"
    assert runner._STATE.env["CARGO_HOME"] == str(tmp_path / "cargo")
    # Only what is not set already (CARGO_TERM_COLOR is), and the sparse
    # protocol only for 1.68 / 1.69, as the action does.
    assert "CARGO_TERM_COLOR" not in runner._STATE.env
    assert "CARGO_REGISTRIES_CRATES_IO_PROTOCOL" not in runner._STATE.env


@_LINUX_ONLY
def test_rust_toolchain_installs_rustup_when_missing(tmp_path, monkeypatch):
    run = _fresh(tmp_path, monkeypatch)
    fake = tmp_path / "fakebin"
    rustup = _script(fake / "rustup", 'echo "$@" >> "$LOG"\n')
    rustc = _script(fake / "rustc", _RUSTC_VV)
    init = (
        "#!/bin/sh\n"
        'echo "$@" > "$CARGO_HOME/init-args"\n'
        # The PATH is empty (no rustup on it): call the tools by path.
        '/bin/mkdir -p "$CARGO_HOME/bin"\n'
        f'/bin/cp "{rustup}" "$CARGO_HOME/bin/rustup"\n'
        f'/bin/cp "{rustc}" "$CARGO_HOME/bin/rustc"\n'
    ).encode()
    base = "https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu"
    _serve(
        monkeypatch,
        {
            f"{base}/rustup-init": init,
            f"{base}/rustup-init.sha256": f"{_sha(init)}  *rustup-init\n".encode(),
        },
    )
    cargo = tmp_path / "cargo"
    cargo.mkdir()
    empty = tmp_path / "empty-path"
    empty.mkdir()
    env = {"PATH": str(empty), "LOG": str(tmp_path / "log"), "CARGO_HOME": str(cargo)}
    rc, out = _act(run, "dtolnay/rust-toolchain@stable", {}, env)
    assert rc == 0 and out["name"] == "stable"
    assert (cargo / "init-args").read_text().split() == [
        "-y",
        "--no-modify-path",
        "--profile",
        "minimal",
        "--default-toolchain",
        "none",
    ]
    assert str(cargo / "bin") in runner._STATE.path


def test_rust_cache_is_a_no_op(tmp_path, monkeypatch):
    run = _fresh(tmp_path, monkeypatch)
    _offline(monkeypatch)
    rc, out = _act(run, "Swatinem/rust-cache@v2", {"workspaces": "src/rust -> target"})
    assert (rc, out) == (0, {"cache-hit": "false"})


# ---- taiki-e/install-action -------------------------------------------------

_IA = "https://raw.githubusercontent.com/taiki-e/install-action/v2.91.1/manifests"


def _wasm_pack_manifest(sha: str) -> dict:
    return {
        "rust_crate": "wasm-pack",
        "template": {
            "x86_64_linux_musl": {
                "url": "https://github.com/wasm-bindgen/wasm-pack/releases/download/v${version}/wasm-pack-v${version}-x86_64-unknown-linux-musl.tar.gz",
                "bin": "wasm-pack-v${version}-x86_64-unknown-linux-musl/wasm-pack",
            }
        },
        "latest": {"version": "0.15.0"},
        "0.15": {"version": "0.15.0"},
        "0.15.0": {"x86_64_linux_musl": {"etag": "x", "hash": sha}},
    }


def _wasm_pack_tar() -> tuple[str, bytes]:
    url = "https://github.com/wasm-bindgen/wasm-pack/releases/download/v0.15.0/wasm-pack-v0.15.0-x86_64-unknown-linux-musl.tar.gz"
    tar = _tarball(
        {
            "wasm-pack-v0.15.0-x86_64-unknown-linux-musl/wasm-pack": "#!/bin/sh\necho wasm-pack 0.15.0\n"
        }
    )
    return url, tar


@_LINUX_ONLY
def test_install_action_uses_the_action_manifest_and_falls_back_to_cargo_install(
    tmp_path, monkeypatch
):
    run = _fresh(tmp_path, monkeypatch)
    url, tar = _wasm_pack_tar()
    llvm_url = "https://github.com/taiki-e/cargo-llvm-cov/releases/download/v0.9.4/cargo-llvm-cov-x86_64-unknown-linux-musl.tar.gz"
    llvm_tar = _tarball({"cargo-llvm-cov": "#!/bin/sh\necho cargo-llvm-cov 0.9.4\n"})
    calls = _serve(
        monkeypatch,
        {url: tar, llvm_url: llvm_tar},
        {
            f"{_IA}/wasm-pack.json": _wasm_pack_manifest(_sha(tar)),
            f"{_IA}/cargo-llvm-cov.json": {
                "template": {
                    "x86_64_linux_musl": {
                        "url": "https://github.com/taiki-e/cargo-llvm-cov/releases/download/v${version}/cargo-llvm-cov-x86_64-unknown-linux-musl.tar.gz"
                    }
                },
                "latest": {"version": "0.9.4"},
                "0.9.4": {"x86_64_linux_musl": {"hash": _sha(llvm_tar)}},
            },
        },
    )
    fake = tmp_path / "fakebin"
    log = tmp_path / "cargo.log"
    _script(fake / "cargo", 'echo "$@" >> "$LOG"\n')
    env = {"PATH": str(fake), "LOG": str(log)}
    rc, _ = _act(
        run,
        "taiki-e/install-action@v2.91.1",
        {"tool": "wasm-pack@0.15, cargo-llvm-cov,cargo-foo@1.2.3", "checksum": "true"},
        env,
    )
    assert rc == 0
    cache = tmp_path / "toolcache" / "install-action"
    assert (cache / "wasm-pack/0.15.0/bin/wasm-pack").exists()
    assert (cache / "cargo-llvm-cov/0.9.4/bin/cargo-llvm-cov").exists()
    assert str(cache / "wasm-pack/0.15.0/bin") in runner._STATE.path
    assert log.read_text().split() == [
        "install",
        "--locked",
        "cargo-foo",
        "--version",
        "1.2.3",
        "--root",
        str(cache / "cargo-foo/1.2.3"),
    ]
    assert url in calls and llvm_url in calls
    # Installed tools are not downloaded again (the manifest is kept too).
    runner._STATE.__init__()
    _offline(monkeypatch)
    rc, _ = _act(
        run,
        "taiki-e/install-action@v2.91.1",
        {"tool": "wasm-pack@0.15.0,cargo-llvm-cov"},
        env,
    )
    assert rc == 0
    assert str(cache / "cargo-llvm-cov/0.9.4/bin") in runner._STATE.path


@_LINUX_ONLY
def test_install_action_checksum_and_missing_cargo(tmp_path, monkeypatch):
    run = _fresh(tmp_path, monkeypatch)
    url, tar = _wasm_pack_tar()
    _serve(
        monkeypatch,
        {url: tar},
        {f"{_IA}/wasm-pack.json": _wasm_pack_manifest("0" * 64)},
    )
    empty = tmp_path / "empty-path"
    empty.mkdir()
    with pytest.raises(ValueError, match="sha256"):
        _act(
            run,
            "taiki-e/install-action@v2.91.1",
            {"tool": "wasm-pack@0.15.0"},
            {"PATH": str(empty)},
        )
    # No prebuilt and no cargo on the PATH: the step fails.
    rc, _ = _act(
        run,
        "taiki-e/install-action@v2.91.1",
        {"tool": "cargo-foo"},
        {"PATH": str(empty)},
    )
    assert rc == 1
    assert _act(run, "taiki-e/install-action@v2.91.1", {}, {"PATH": str(empty)})[0] == 1


# ---- golangci/golangci-lint-action ------------------------------------------

_GCL_MAP = "https://raw.githubusercontent.com/golangci/golangci-lint/HEAD/assets/github-action-config-v2.json"


def test_golangci_version_follows_the_action(tmp_path, monkeypatch):
    run = _fresh(tmp_path, monkeypatch)
    _serve(
        monkeypatch,
        {},
        {
            _GCL_MAP: {
                "MinorVersionToConfig": {
                    "latest": {"TargetVersion": "v2.16.0"},
                    "v2.1": {"TargetVersion": "v2.1.6"},
                    "v2.0": {"Error": "nope"},
                }
            }
        },
    )
    assert runner._golangci_version(run, {"version": "v2.3.4"}) == "v2.3.4"
    assert runner._golangci_version(run, {}) == "v2.16.0"
    assert runner._golangci_version(run, {"version": "latest"}) == "v2.16.0"
    assert runner._golangci_version(run, {"version": "v2.1"}) == "v2.1.6"
    for bad in ("v1.64.8", "v2.0", "2.1.6x"):
        with pytest.raises(ValueError):
            runner._golangci_version(run, {"version": bad})


def _golangci_dist(version: str, sha: str | None = None) -> dict[str, bytes]:
    v = version.removeprefix("v")
    name = f"golangci-lint-{v}-linux-amd64"
    tar = _tarball(
        {
            f"{name}/golangci-lint": (
                "#!/bin/sh\n"
                'echo "$PWD|$*" >> "$LOG"\n'
                'if [ "$1 $2" = "config path" ]; then echo .golangci.yml >&2; fi\n'
                'if [ "$1" = run ]; then exit "${RC:-0}"; fi\n'
            )
        }
    )
    base = f"https://github.com/golangci/golangci-lint/releases/download/{version}"
    return {
        f"{base}/{name}.tar.gz": tar,
        f"{base}/golangci-lint-{v}-checksums.txt": f"{sha or _sha(tar)}  {name}.tar.gz\n".encode(),
    }


@_LINUX_ONLY
def test_golangci_lint_installs_verifies_and_runs(tmp_path, monkeypatch):
    run = _fresh(tmp_path, monkeypatch)
    (tmp_path / "src/go").mkdir(parents=True)
    _serve(
        monkeypatch,
        _golangci_dist("v2.16.0"),
        {_GCL_MAP: {"MinorVersionToConfig": {"latest": {"TargetVersion": "v2.16.0"}}}},
    )
    log = tmp_path / "gcl.log"
    env = {"PATH": "/usr/bin:/bin", "LOG": str(log)}
    with_ = {
        "working-directory": "src/go",
        "args": "--timeout=5m",
        "skip-save-cache": "true",
    }
    rc, _ = _act(run, "golangci/golangci-lint-action@v9.3.0", with_, env)
    assert rc == 0
    wd = str(tmp_path / "src/go")
    assert log.read_text().splitlines() == [
        f"{wd}|config path",
        f"{wd}|config verify",
        f"{wd}|run --path-mode=abs --timeout=5m",
    ]
    # Issues found (exit 1) fail the step; the binary comes from the cache.
    _offline(monkeypatch)
    log.unlink()
    rc, _ = _act(
        run,
        "golangci/golangci-lint-action@v9.3.0",
        {**with_, "version": "v2.16.0"},
        {**env, "RC": "1"},
    )
    assert rc == 1
    # install-only installs and puts it on the PATH without running it.
    log.unlink()
    rc, _ = _act(
        run,
        "golangci/golangci-lint-action@v9.3.0",
        {"version": "v2.16.0", "install-only": "true"},
        env,
    )
    assert rc == 0 and not log.exists()
    assert runner._STATE.path[-1].endswith("golangci-lint-2.16.0-linux-amd64")


@_LINUX_ONLY
def test_golangci_lint_checksum_and_unsupported_inputs(tmp_path, monkeypatch):
    run = _fresh(tmp_path, monkeypatch)
    _serve(monkeypatch, _golangci_dist("v2.16.0", sha="0" * 64), {})
    with pytest.raises(ValueError, match="sha256"):
        _act(run, "golangci/golangci-lint-action@v9.3.0", {"version": "v2.16.0"}, {})
    for bad in (
        {"version": "v2.16.0", "only-new-issues": "true"},
        {"version": "v2.16.0", "install-mode": "goinstall"},
        {"version": "v2.16.0", "working-directory": "missing"},
    ):
        assert _act(run, "golangci/golangci-lint-action@v9.3.0", bad, {})[0] == 1


# ---- dorny/paths-filter -----------------------------------------------------


def _git(cwd: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def _pr_repo(tmp_path: Path) -> tuple[str, str]:
    """A dev with a later commit and a pull request head; returns (dev, head)."""
    _git(tmp_path, "init", "-q", "-b", "dev")
    _git(tmp_path, "config", "user.email", "ci@example.invalid")
    _git(tmp_path, "config", "user.name", "ci")
    _git(tmp_path, "config", "commit.gpgsign", "false")
    _write(tmp_path / "old.txt", "o\n" * 20)
    _write(tmp_path / "src/go/a.go", "package a\n")
    _write(tmp_path / "src/rust/lib.rs", "//\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "base")
    _git(tmp_path, "checkout", "-qb", "feat")
    _write(tmp_path / "src/go/a.go", "package a // changed\n")
    _write(tmp_path / "docs/x.md", "x\n")
    _git(tmp_path, "mv", "old.txt", "new.txt")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "pr")
    head = _git(tmp_path, "rev-parse", "HEAD")
    _git(tmp_path, "checkout", "-q", "dev")
    _write(tmp_path / "src/rust/lib.rs", "// dev moved on\n")
    _git(tmp_path, "commit", "-qam", "dev")
    return _git(tmp_path, "rev-parse", "HEAD"), head


_FILTERS = """
go:
  - &shared
    - 'scripts/**'
    - 'docs/**'
  - 'src/go/**'
rust:
  - *shared
  - 'src/rust/**'
cpp:
  - 'src/cpp/**'
old:
  - 'old.txt'
"""


def test_paths_filter_matches_the_pull_request_files(tmp_path, monkeypatch):
    run = _fresh(tmp_path, monkeypatch)
    _offline(monkeypatch)
    run.base_sha, run.pr_head_sha = _pr_repo(tmp_path)
    rc, out = _act(run, "dorny/paths-filter@v4.0.3", {"token": "", "filters": _FILTERS})
    assert rc == 0
    # dev's own later change (src/rust) is not the pull request's; a rename
    # is a deletion plus an addition (dorny runs git with --no-renames).
    assert out == {
        "go": "true",
        "go_count": "2",
        "rust": "true",
        "rust_count": "1",
        "cpp": "false",
        "cpp_count": "0",
        "old": "true",
        "old_count": "1",
        "changes": '["go", "rust", "old"]',
    }
    rc, out = _act(
        run,
        "dorny/paths-filter@v4.0.3",
        {
            "filters": "go:\n  - '**/*.go'\n  - 'src/**'\n",
            "predicate-quantifier": "every",
        },
    )
    assert (rc, out["go_count"]) == (0, "1")


@pytest.mark.parametrize(
    "extra",
    [
        {"list-files": "json"},
        {"base": "main"},
        {"ref": "feature"},
        {"working-directory": "src"},
        {"predicate-quantifier": "most"},
        {"filters": "go:\n  - '!src/go/**'\n"},
        {"filters": "go:\n  - added: 'src/go/**'\n"},
    ],
)
def test_paths_filter_rejects_what_it_cannot_do(tmp_path, monkeypatch, extra):
    run = _fresh(tmp_path, monkeypatch)
    _offline(monkeypatch)
    run.base_sha, run.pr_head_sha = _pr_repo(tmp_path)
    assert (
        _act(run, "dorny/paths-filter@v4.0.3", {"filters": _FILTERS, **extra})[0] == 1
    )


# --- env context: workflow / job env, GITHUB_ENV and step env ---------------


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs bash steps the way the Linux CircleCI job does; the runner is Linux-only",
)
def test_env_context_sees_the_workflow_and_job_env(tmp_path):
    """``${{ env.X }}`` in ``with:`` / ``run:`` / ``if:`` reads the workflow
    and job ``env:`` (g2p-wasm-ci's ``node-version: ${{ env.NODE_VERSION }}``,
    security-audit's ``cargo-audit@${{ env.CARGO_AUDIT_VERSION }}``)."""
    doc = {
        "env": {"WF": "w", "BOTH": "workflow"},
        "jobs": {
            "j": {
                "runs-on": "ubuntu-24.04",
                "env": {"JV": "j", "BOTH": "job"},
                "steps": [
                    {
                        "if": "env.JV == 'j' && env.WF == 'w'",
                        "run": "printf '[%s][%s][%s]' '${{ env.WF }}' '${{ env.JV }}' '${{ env.BOTH }}' > got.txt",
                    }
                ],
            }
        },
    }
    assert runner.run_job(_run(tmp_path), doc, "j") == 0
    assert (tmp_path / "got.txt").read_text() == "[w][j][job]"


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs bash steps the way the Linux CircleCI job does; the runner is Linux-only",
)
def test_github_env_overrides_the_job_env_and_the_step_env_overrides_both(tmp_path):
    rc = _job(
        tmp_path,
        [
            {"run": 'echo "X=from-github-env" >> "$GITHUB_ENV"'},
            {"run": "printf '[%s][%s]' \"$X\" '${{ env.X }}' > later.txt"},
            {
                "env": {"X": "step"},
                "run": "printf '[%s][%s]' \"$X\" '${{ env.X }}' > step.txt",
            },
        ],
        env={"X": "job"},
    )
    assert rc == 0
    assert (tmp_path / "later.txt").read_text() == "[from-github-env][from-github-env]"
    assert (tmp_path / "step.txt").read_text() == "[step][step]"


# --- setup-dotnet: global-json-file ------------------------------------------


@pytest.mark.parametrize(
    "sdk,want",
    [
        ({"version": "10.0.100", "rollForward": "latestFeature"}, "10.0"),
        ({"version": "10.0.100"}, "10.0.100"),
        ({"version": "10.0.100", "rollForward": "latestPatch"}, "10.0.100"),
    ],
)
def test_global_json_version_follows_setup_dotnet(tmp_path, sdk, want):
    """setup-dotnet reads ``sdk.version``; ``rollForward: latestFeature``
    becomes ``<major>.<minor>`` (the newest SDK of that channel)."""
    (tmp_path / "global.json").write_text(json.dumps({"sdk": sdk}), encoding="utf-8")
    assert runner._dotnet_version_from_global_json(tmp_path / "global.json") == want


def test_global_json_without_a_version_is_an_error(tmp_path):
    (tmp_path / "global.json").write_text('{"sdk": {}}', encoding="utf-8")
    with pytest.raises(ValueError):
        runner._dotnet_version_from_global_json(tmp_path / "global.json")


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs sh scripts the way the Linux CircleCI job does; the runner is Linux-only",
)
def test_setup_dotnet_reads_global_json_file(tmp_path, monkeypatch):
    run = _fresh(tmp_path, monkeypatch)
    _offline(monkeypatch)
    (tmp_path / "global.json").write_text(
        '{"sdk": {"version": "10.0.100", "rollForward": "latestFeature"}}',
        encoding="utf-8",
    )
    bindir = tmp_path / "fake-dotnet"
    _script(bindir / "dotnet", 'echo "10.0.105 [/fake]"\n')
    rc, out = _act(
        run,
        "actions/setup-dotnet@v5.4.0",
        {"global-json-file": "global.json"},
        {"PATH": f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}"},
    )
    assert rc == 0
    assert out["dotnet-version"] == "10.0.105"


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs bash steps the way the Linux CircleCI job does; the runner is Linux-only",
)
def test_steps_do_not_source_the_circleci_bash_env(tmp_path, monkeypatch):
    # CircleCI's BASH_ENV puts its own Python first on the PATH again in every
    # bash it starts; the runner was started after it was read, and an
    # Actions step has no BASH_ENV, so a step must not read it again (it put
    # the image's pip-less Python before the one setup-python chose).
    bash_env = tmp_path / "bash_env"
    bash_env.write_text(
        f'export PATH="/from-bash-env:$PATH"\necho sourced >> "{tmp_path}/marker"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("BASH_ENV", str(bash_env))
    rc = _job(
        tmp_path,
        [
            {"run": 'echo "${PATH%%:*}" > first.txt'},
            {"shell": "bash", "run": 'echo "${BASH_ENV-unset}" > bash-env.txt'},
        ],
    )
    assert rc == 0
    assert not (tmp_path / "marker").exists()
    assert (tmp_path / "first.txt").read_text().strip() != "/from-bash-env"
    assert (tmp_path / "bash-env.txt").read_text().strip() == "unset"


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("uv") is None,
    reason="setup-python makes a uv venv the way the Linux CircleCI job does",
)
def test_setup_python_puts_a_python_with_pip_first_and_uv_installs_into_it(
    tmp_path, monkeypatch
):
    # actions/setup-python: `pip`, `pip3`, `python` and `python3` are the
    # chosen Python's, and `uv pip install --system` installs into it. Here
    # the image's Python (first on the PATH, as CircleCI's py313 venv) has no
    # pip, and uv skips a virtual environment for --system unless UV_PYTHON
    # names it.
    want = f"{sys.version_info[0]}.{sys.version_info[1]}"
    image = tmp_path / "image-python"
    _script(image / "python", f"echo {want}\n")
    _script(image / "pip", "echo 'not the chosen pip' >&2; exit 1\n")
    monkeypatch.setenv("PATH", f"{image}{os.pathsep}{os.environ.get('PATH', '')}")
    rc = _job(
        tmp_path,
        [
            {"uses": "actions/setup-python@v6.3.0", "with": {"python-version": want}},
            {
                "run": (
                    "for t in pip pip3 python python3; do command -v $t; done > where.txt\n"
                    "python -m pip --version\n"
                    "pip --version\n"
                    'python -c "import sys; print(sys.prefix)" > prefix.txt\n'
                    "uv pip show --system pip > uv-show.txt 2>&1"
                )
            },
        ],
    )
    assert rc == 0
    prefix = Path((tmp_path / "prefix.txt").read_text().strip())
    assert prefix.name == f"setup-python-{want}"
    where = (tmp_path / "where.txt").read_text().split()
    assert len(where) == 4
    assert all(Path(p).parent == prefix / "bin" for p in where), where
    shown = (tmp_path / "uv-show.txt").read_text()
    assert f"setup-python-{want}" in shown and "Name: pip" in shown, shown


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("uv") is None,
    reason="setup-python makes a uv venv the way the Linux CircleCI job does",
)
def test_setup_python_exports_the_base_python_like_actions(tmp_path):
    # actions/setup-python on Linux exports pythonLocation, Python_ROOT_DIR,
    # Python2_ROOT_DIR, Python3_ROOT_DIR, PKG_CONFIG_PATH and LD_LIBRARY_PATH
    # (<pythonLocation>/lib): `cargo test -p piper-plus-python --lib` runs a
    # binary linked to libpythonX.Y.so. The values are the base Python's
    # (sys.base_prefix), not the venv's.
    want = f"{sys.version_info[0]}.{sys.version_info[1]}"
    rc = _job(
        tmp_path,
        [
            {"uses": "actions/setup-python@v6.3.0", "with": {"python-version": want}},
            {
                "run": (
                    'python -c "import sys; print(sys.base_prefix)" > base.txt\n'
                    "for v in pythonLocation Python_ROOT_DIR Python2_ROOT_DIR "
                    "Python3_ROOT_DIR PKG_CONFIG_PATH LD_LIBRARY_PATH; do "
                    'printenv "$v"; done > got.txt'
                )
            },
        ],
    )
    assert rc == 0
    base = (tmp_path / "base.txt").read_text().strip()
    got = (tmp_path / "got.txt").read_text().splitlines()
    assert got[:4] == [base] * 4
    assert got[4] == f"{base}/lib/pkgconfig"
    assert got[5].split(os.pathsep)[0] == f"{base}/lib"


def _fake_python(path: Path, info: dict) -> Path:
    return _script(path, f"echo '{json.dumps(info)}'\n")


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs a sh script as the Python; the runner is Linux-only",
)
def test_python_base_env_finds_libpython_in_libdir_or_multiarch(tmp_path):
    # A python-build-standalone base: libpython in <base>/lib, whatever its
    # build-time LIBDIR says.
    base = tmp_path / "base"
    (base / "lib").mkdir(parents=True)
    (base / "lib" / "libpython3.11.so.1.0").write_bytes(b"")
    info = {
        "base_prefix": str(base),
        "version": "3.11",
        "shared": 1,
        "ldlibrary": "libpython3.11.so",
        "libdir": "/install/lib",
        "multiarch": "",
    }
    fake = _fake_python(tmp_path / "python", info)
    env, warning = runner._python_base_env(fake, {"LD_LIBRARY_PATH": "/old"})
    assert warning is None
    assert env == {
        "pythonLocation": str(base),
        "Python_ROOT_DIR": str(base),
        "Python2_ROOT_DIR": str(base),
        "Python3_ROOT_DIR": str(base),
        "PKG_CONFIG_PATH": f"{base}/lib/pkgconfig",
        "LD_LIBRARY_PATH": f"{base}/lib{os.pathsep}/old",
    }
    # Debian / Ubuntu's system Python (cimg): LIBDIR /usr/lib, the library
    # in LIBDIR/MULTIARCH (/usr/lib/x86_64-linux-gnu), nothing in <base>/lib.
    usr = tmp_path / "usr"
    (usr / "lib" / "x86_64-linux-gnu").mkdir(parents=True)
    (usr / "lib" / "x86_64-linux-gnu" / "libpython3.12.so.1.0").write_bytes(b"")
    info = {
        "base_prefix": str(usr),
        "version": "3.12",
        "shared": 1,
        "ldlibrary": "libpython3.12.so",
        "libdir": f"{usr}/lib",
        "multiarch": "x86_64-linux-gnu",
    }
    fake = _fake_python(tmp_path / "python", info)
    env, warning = runner._python_base_env(fake, {})
    assert warning is None
    assert env["pythonLocation"] == str(usr)
    assert env["LD_LIBRARY_PATH"] == f"{usr}/lib/x86_64-linux-gnu"


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="runs a sh script as the Python; the runner is Linux-only",
)
def test_setup_python_only_warns_without_libpython(tmp_path, monkeypatch):
    # actions/setup-python does not fail for a Python without a shared
    # libpython; only what links to it (Rust pyo3 tests) needs it, and that
    # fails on its own. The step warns and the job goes on.
    base = tmp_path / "base"
    (base / "lib").mkdir(parents=True)
    info = {
        "base_prefix": str(base),
        "version": "3.12",
        "shared": 0,
        "ldlibrary": "libpython3.12.a",
        "libdir": f"{base}/lib",
        "multiarch": "",
    }
    fake = _fake_python(tmp_path / "python", info)
    env, warning = runner._python_base_env(fake, {})
    assert warning and "libpython3.12.so" in warning
    assert env["pythonLocation"] == str(base)
    assert env["LD_LIBRARY_PATH"] == f"{base}/lib"
    monkeypatch.setattr(
        runner, "_python_base_env", lambda exe, env: ({}, "no libpython3.12.so")
    )
    if shutil.which("uv") is None:
        return
    want = f"{sys.version_info[0]}.{sys.version_info[1]}"
    rc = _job(
        tmp_path,
        [
            {"uses": "actions/setup-python@v6.3.0", "with": {"python-version": want}},
            {"run": "echo after > after.txt"},
        ],
    )
    assert rc == 0
    assert (tmp_path / "after.txt").read_text().strip() == "after"


def _evil_tar(path: Path, kind: str) -> Path:
    import io
    import tarfile

    with tarfile.open(path, "w:gz") as tf:
        if kind in ("dotdot", "absolute"):
            data = b"evil\n"
            info = tarfile.TarInfo(
                "../evil.txt" if kind == "dotdot" else "/tmp/piper-evil.txt"
            )
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        else:
            info = tarfile.TarInfo("link")
            info.type = tarfile.SYMTYPE if kind.startswith("sym") else tarfile.LNKTYPE
            info.linkname = "/etc/passwd" if kind.endswith("abs") else "../../outside"
            tf.addfile(info)
    return path


@pytest.mark.parametrize("filters", [True, False], ids=["data-filter", "fallback"])
@pytest.mark.parametrize("kind", ["dotdot", "absolute", "sym", "symabs", "hard"])
def test_extract_refuses_a_tar_that_points_outside_dest(
    tmp_path, monkeypatch, kind, filters
):
    # Every member is checked before anything is written, with or without
    # tarfile's extraction filters (Python 3.12+, and 3.11.4+ backports).
    if not filters:
        monkeypatch.setattr(runner, "_TAR_FILTERS", False)
    archive = _evil_tar(tmp_path / "evil.tar.gz", kind)
    dest = tmp_path / "a" / "dest"
    with pytest.raises(ValueError, match=r"evil\.tar\.gz"):
        runner._extract(archive, dest)
    assert list(dest.iterdir()) == []
    assert not (tmp_path / "a" / "evil.txt").exists()


@pytest.mark.parametrize(
    "filters",
    [
        True,
        pytest.param(
            False,
            marks=pytest.mark.skipif(
                sys.platform == "win32",
                reason=(
                    "the fallback extracts a symlink member one at a time, which Windows "
                    "cannot create without the symlink privilege; it serves Pythons without "
                    "tarfile filters, and the runner is Linux-only"
                ),
            ),
        ),
    ],
    ids=["data-filter", "fallback"],
)
def test_extract_keeps_a_tar_inside_dest(tmp_path, monkeypatch, filters):
    import io
    import tarfile

    if not filters:
        monkeypatch.setattr(runner, "_TAR_FILTERS", False)
    archive = tmp_path / "ok.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        data = b"#!/bin/sh\necho ok\n"
        info = tarfile.TarInfo("pkg/bin/tool")
        info.size, info.mode = len(data), 0o755
        tf.addfile(info, io.BytesIO(data))
        link = tarfile.TarInfo("pkg/tool")
        link.type, link.linkname = tarfile.SYMTYPE, "bin/tool"
        tf.addfile(link)
    runner._extract(archive, tmp_path / "dest")
    assert (tmp_path / "dest" / "pkg" / "tool").read_bytes() == data
