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
