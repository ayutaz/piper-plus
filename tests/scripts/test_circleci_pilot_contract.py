"""Keep the opt-in CircleCI Linux pilot fail-closed and non-required."""

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / ".circleci" / "config.yml"
PILOT_JOB = "circleci-linux-script-pilot"
PILOT_WORKFLOW = "circleci-opt-in-pilot"


def _config():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_pilot_is_disabled_without_an_explicit_pipeline_parameter():
    config = _config()
    parameter = config["parameters"]["run_circleci_pilot"]
    assert parameter == {"type": "boolean", "default": False}

    workflow = config["workflows"][PILOT_WORKFLOW]
    assert workflow["when"] == "<< pipeline.parameters.run_circleci_pilot >>"
    assert workflow["jobs"] == [PILOT_JOB]


def test_pr_merge_mode_is_disabled_and_requires_protected_config_provenance():
    config = _config()
    assert config["parameters"]["run_circleci_pr_merge_pilot"] == {
        "type": "boolean",
        "default": False,
    }
    assert config["parameters"]["circleci_pr_number"] == {"type": "integer", "default": 0}
    for name in (
        "circleci_pr_expected_base_sha",
        "circleci_pr_expected_head_sha",
        "circleci_pr_expected_merge_sha",
    ):
        assert config["parameters"][name] == {"type": "string", "default": ""}
    workflow = config["workflows"]["circleci-pr-merge-ref-pilot"]
    assert workflow["when"] == "<< pipeline.parameters.run_circleci_pr_merge_pilot >>"
    assert workflow["jobs"][0][PILOT_JOB]["verify_pr_merge_ref"] is True
    job = config["jobs"][PILOT_JOB]
    merge_step = next(
        step["when"]["steps"][0]["run"]
        for step in job["steps"]
        if "when" in step and "verify_pr_merge_ref" in str(step)
    )
    assert "verify_circleci_pr_merge_ref.py" in merge_step["command"]
    assert "--checkout" in merge_step["command"]
    assert 'test "$(git rev-parse --verify HEAD)" = "$CIRCLE_PIPELINE_CONFIG_SHA"' in merge_step[
        "command"
    ]
    assert "pipeline.config.ref" in str(job)
    assert "pipeline.config.sha" in str(job)


def test_pilot_runs_the_existing_linux_scripts_tests_entrypoint():
    config = _config()
    job = config["jobs"][PILOT_JOB]
    assert job["docker"] == [{"image": "cimg/python:3.13-node"}]
    assert job["resource_class"] == "small"

    commands = [step["run"]["command"] for step in job["steps"] if "run" in step]
    install = next(command for command in commands if "pip install" in command)
    assert "node --version" in install
    assert "npm --version" in install
    tests = next(command for command in commands if "pytest tests/scripts" in command)
    assert "scripts/requirements_scripts_tests.txt" in install
    assert "python -m pytest tests/scripts -q -o addopts= -p no:cacheprovider" in tests
    assert "--junitxml=test-results/circleci/scripts-tests.xml" in tests
    assert "timeout --signal=TERM --kill-after=30s 15m" in tests
    orphan = next(command for command in commands if "check_orphan_test_files.py" in command)
    assert "timeout --signal=TERM --kill-after=30s 2m" in orphan

    actions = yaml.safe_load(
        (ROOT / ".github/workflows/scripts-tests.yml").read_text(encoding="utf-8")
    )
    strategy = actions["jobs"]["scripts-tests"]["strategy"]
    assert strategy["fail-fast"] is False
    matrix_os = strategy["matrix"]["os"]
    assert "fromJSON" in matrix_os
    assert "CIRCLECI_TRUSTED_MERGE_SHAS" in matrix_os
    assert "github.sha" in matrix_os
    assert "head.repo.full_name == github.repository" in matrix_os
    assert "base.ref == 'dev'" in matrix_os
    assert "ubuntu-latest" in matrix_os
    assert "windows-latest" in matrix_os
    # macOS is a job of its own, skipped by `if:` on a pull request that
    # changes no shell input; the route accepts that skipped job by name.
    assert "macos-latest" not in matrix_os
    mac = actions["jobs"]["scripts-tests-macos"]
    assert mac["name"] == "tests/scripts (macos-latest)"
    # macos-latest unless the repository variable MACOS_GROUNDBOX_ENABLED
    # moves it to Groundbox (docs/ci/macos-runner-distribution.md); the
    # name above does not change with the runner.
    assert mac["runs-on"] == "${{ needs.changes.outputs.macos-runner || 'macos-latest' }}"
    assert "MACOS_GROUNDBOX_ENABLED" in actions["jobs"]["changes"]["outputs"]["macos-runner"]
    assert mac["if"] == "needs.changes.outputs.macos == 'true'"
    assert actions["jobs"]["changes"]["outputs"]["macos"].startswith(
        "${{ github.event_name != 'pull_request' || "
    )
    mac_steps = {step.get("name"): step for step in mac["steps"]}
    assert "scripts/requirements_scripts_tests.txt" in mac_steps["Install dependencies"]["run"]
    pytest_command = "python -m pytest tests/scripts -q -o addopts= -p no:cacheprovider"
    # The Actions jobs add pytest-xdist: one worker per logical CPU, each
    # file on one worker. The CircleCI pilot keeps the serial command above.
    xdist = " -n logical --dist loadfile"
    assert mac_steps["Run tests/scripts"]["run"].strip() == pytest_command + xdist
    action_steps = actions["jobs"]["scripts-tests"]["steps"]
    action_install = next(
        step["run"] for step in action_steps if step.get("name") == "Install dependencies"
    )
    action_tests = next(
        step["run"] for step in action_steps if step.get("name") == "Run tests/scripts"
    )
    assert "scripts/requirements_scripts_tests.txt" in action_install
    assert action_tests == (
        pytest_command
        + xdist
        + " ${{ runner.os == 'Linux' && format('--junitxml=\"{0}/ubuntu-scripts-tests.xml\"', runner.temp) || '' }}"
    )

    report = next(
        step for step in action_steps if step.get("name") == "Upload Ubuntu scripts JUnit report"
    )
    assert report["if"] == "${{ !cancelled() && runner.os == 'Linux' }}"
    assert report["uses"] == "actions/upload-artifact@v7.0.2"
    assert report["with"] == {
        "name": "scripts-tests-ubuntu-junit-${{ github.run_id }}-${{ github.run_attempt }}",
        "path": "${{ runner.temp }}/ubuntu-scripts-tests.xml",
        "if-no-files-found": "warn",
        "retention-days": 7,
    }

    orphan = next(
        step["run"] for step in action_steps if step.get("name") == "Check every test file is run by a workflow"
    )
    assert orphan == "python scripts/check_orphan_test_files.py"


def test_pilot_has_only_minimal_test_result_storage():
    config = _config()
    job = config["jobs"][PILOT_JOB]
    stores = [step["store_test_results"] for step in job["steps"] if "store_test_results" in step]
    assert stores == [{"path": "test-results/circleci"}]
    assert not any("store_artifacts" in step for step in job["steps"])
    assert "context" not in job
