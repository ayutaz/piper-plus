"""Pure tests for the future dev-failure notification policy."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from test_required_gate_workflow_contract import _literal_name

SCRIPT = Path(__file__).parents[2] / "scripts" / "dev_failure_notification_policy.py"
REPORTER = Path(__file__).parents[2] / "scripts" / "report_dev_workflow_failure.py"


def _load():
    spec = importlib.util.spec_from_file_location("dev_failure_notification_policy", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_reporter():
    spec = importlib.util.spec_from_file_location("report_dev_workflow_failure", REPORTER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_inventory_is_derived_from_push_dev_and_schedule(tmp_path):
    mod = _load()
    (tmp_path / "dev.yml").write_text(
        "name: dev\non:\n  push:\n    branches: [dev]\n  schedule:\n    - cron: '0 0 * * *'\n",
        encoding="utf-8",
    )
    (tmp_path / "main.yml").write_text(
        "name: main\non:\n  push:\n    branches: [main]\n",
        encoding="utf-8",
    )
    (tmp_path / "pr.yml").write_text("name: pr\non: [pull_request]\n", encoding="utf-8")
    assert mod.derive_inventory(tmp_path) == [
        mod.WorkflowTarget("dev.yml", "dev", ("schedule", "push:dev"))
    ]


def test_trusted_source_rejects_fork_dependabot_and_unprotected_contexts():
    mod = _load()
    common = dict(
        repository=mod.REPOSITORY,
        ref=mod.DEV_REF,
        actor="maintainer",
        head_repository=mod.REPOSITORY,
        ref_protected=True,
    )
    assert mod.trusted_source(event="push", **common)
    assert mod.trusted_source(event="schedule", **common)
    assert not mod.trusted_source(event="pull_request", **common)
    assert not mod.trusted_source(event="push", **{**common, "actor": "dependabot[bot]"})
    assert not mod.trusted_source(event="push", **{**common, "head_repository": "fork/x"})
    assert not mod.trusted_source(
        event="push", **{**common, "repository": "fork-owner/piper-plus", "head_repository": "fork-owner/piper-plus"}
    )
    assert not mod.trusted_source(event="push", **{**common, "ref_protected": False})


def test_dedup_decision_is_bounded_and_side_effect_free():
    mod = _load()
    title = "[ci-failure] deploy-huggingface.yml failed on dev"
    assert mod.dedup_action([], title) == "create"
    assert mod.dedup_action([title], title) == "comment"
    assert mod.dedup_action([title, title], title) == "fail-closed"


def test_workflow_run_requires_derived_name_and_trusted_metadata(tmp_path):
    mod = _load()
    (tmp_path / "dev.yml").write_text(
        "name: Dev Build\non:\n  push:\n    branches: [dev]\n", encoding="utf-8"
    )
    inventory = mod.inventory_by_name(tmp_path)
    run = {
        "name": "Dev Build",
        "event": "push",
        "conclusion": "failure",
        "head_branch": "dev",
        "repository": {"full_name": mod.REPOSITORY},
        "head_repository": {"full_name": mod.REPOSITORY},
        "actor": {"login": "maintainer"},
    }
    assert mod.eligible_workflow_run(run, inventory) == (True, "eligible")
    run["event"] = "pull_request"
    assert mod.eligible_workflow_run(run, inventory)[0] is False
    run["event"] = "push"
    run["repository"] = {"full_name": "fork-owner/piper-plus"}
    run["head_repository"] = {"full_name": "fork-owner/piper-plus"}
    assert mod.eligible_workflow_run(run, inventory, repository="fork-owner/piper-plus")[0] is False
    run["repository"] = {"full_name": mod.REPOSITORY}
    run["head_repository"] = {"full_name": mod.REPOSITORY}
    run.pop("name")
    assert mod.eligible_workflow_run(run, inventory)[0] is False


def test_reporter_create_and_comment_are_mocked_and_deduplicated(tmp_path):
    policy = _load()
    reporter = _load_reporter()
    (tmp_path / "dev.yml").write_text(
        "name: Dev Build\non:\n  push:\n    branches: [dev]\n", encoding="utf-8"
    )
    run = {
        "id": 123,
        "name": "Dev Build",
        "event": "push",
        "conclusion": "failure",
        "head_branch": "dev",
        "repository": {"full_name": policy.REPOSITORY},
        "head_repository": {"full_name": policy.REPOSITORY},
        "actor": {"login": "maintainer"},
    }
    calls = []

    def create_gh(args):
        calls.append(args)
        if args[:2] == ["issue", "list"]:
            return __import__("subprocess").CompletedProcess(args, 0, "[]", "")
        return __import__("subprocess").CompletedProcess(args, 0, "", "")

    assert reporter.report_failure(
        run, tmp_path, repository=policy.REPOSITORY, run_url="https://example/run", runner=create_gh
    ) == "create"
    assert calls[1][:2] == ["issue", "create"]

    calls.clear()

    def comment_gh(args):
        calls.append(args)
        if args[:2] == ["issue", "list"]:
            return __import__("subprocess").CompletedProcess(
                args, 0, '[{"number": 9, "title": "[ci-failure] Dev Build failed on dev"}]', ""
            )
        return __import__("subprocess").CompletedProcess(args, 0, "", "")

    assert reporter.report_failure(
        run, tmp_path, repository=policy.REPOSITORY, run_url="https://example/run", runner=comment_gh
    ) == "comment"
    assert calls[1][:3] == ["issue", "comment", "9"]


def test_reporter_skips_lint_schedule_to_avoid_link_report_duplication(tmp_path):
    policy = _load()
    reporter = _load_reporter()
    (tmp_path / "lint.yml").write_text(
        "name: Lint and gates\non:\n  schedule:\n    - cron: '0 0 * * *'\n", encoding="utf-8"
    )
    run = {
        "id": 9,
        "name": "Lint and gates",
        "event": "schedule",
        "conclusion": "failure",
        "head_branch": "dev",
        "repository": {"full_name": policy.REPOSITORY},
        "head_repository": {"full_name": policy.REPOSITORY},
        "actor": {"login": "maintainer"},
    }
    assert reporter.report_failure(
        run,
        tmp_path,
        repository=policy.REPOSITORY,
        run_url="https://example/run",
        failed_steps=["link-check: external links"],
        dedicated_reported=True,
        runner=lambda _: (_ for _ in ()).throw(AssertionError("API")),
    ).startswith("skip:")


def test_lint_schedule_other_failure_is_not_suppressed(tmp_path):
    policy = _load()
    reporter = _load_reporter()
    (tmp_path / "lint.yml").write_text(
        "name: Lint and gates\non:\n  schedule:\n    - cron: '0 0 * * *'\n", encoding="utf-8"
    )
    run = {
        "id": 10,
        "name": "Lint and gates",
        "event": "schedule",
        "conclusion": "failure",
        "head_branch": "dev",
        "repository": {"full_name": policy.REPOSITORY},
        "head_repository": {"full_name": policy.REPOSITORY},
        "actor": {"login": "maintainer"},
    }
    calls = []

    def fake(args):
        calls.append(args)
        if args[:2] == ["issue", "list"]:
            import subprocess

            return subprocess.CompletedProcess(args, 0, "[]", "")
        import subprocess

        return subprocess.CompletedProcess(args, 0, "", "")

    assert reporter.report_failure(
        run,
        tmp_path,
        repository=policy.REPOSITORY,
        run_url="https://example/run",
        failed_steps=["link-check: external links", "action-pin-gate: check"],
        runner=fake,
    ) == "create"
    assert calls[1][:2] == ["issue", "create"]


def test_lint_link_failure_is_not_suppressed_without_dedicated_success(tmp_path):
    policy = _load()
    reporter = _load_reporter()
    (tmp_path / "lint.yml").write_text(
        "name: Lint and gates\non:\n  schedule:\n    - cron: '0 0 * * *'\n", encoding="utf-8"
    )
    run = {
        "id": 11,
        "name": "Lint and gates",
        "event": "schedule",
        "conclusion": "failure",
        "head_branch": "dev",
        "repository": {"full_name": policy.REPOSITORY},
        "head_repository": {"full_name": policy.REPOSITORY},
        "actor": {"login": "maintainer"},
    }
    calls = []

    def fake(args):
        calls.append(args)
        import subprocess

        if args[:2] == ["issue", "list"]:
            return subprocess.CompletedProcess(args, 0, "[]", "")
        return subprocess.CompletedProcess(args, 0, "", "")

    assert reporter.report_failure(
        run,
        tmp_path,
        repository=policy.REPOSITORY,
        run_url="https://example/run",
        failed_steps=["link-check: external links"],
        dedicated_reported=False,
        runner=fake,
    ) == "create"
    assert calls[1][:2] == ["issue", "create"]


def test_listener_contract_matches_explicit_policy_inventory():
    policy = _load()
    workflow = (Path(__file__).parents[2] / ".github/workflows/dev-failure-notifier.yml").read_text()
    document = yaml.safe_load(workflow)
    trigger = document.get("on", document.get(True, {}))
    configured = trigger["workflow_run"]["workflows"]
    expected = [
        target.name
        for target in policy.derive_inventory(Path(__file__).parents[2] / ".github/workflows")
    ]
    assert [_literal_name(pattern) for pattern in configured] == expected
    assert all(_literal_name(pattern) is not None for pattern in configured)
    assert "*" not in configured
    assert "branches: [dev]" in workflow
    assert "persist-credentials: false" in workflow
    assert (
        "dev-failure-notifier-${{ github.event.workflow_run.name || inputs.workflow }}"
        in workflow
    )
    assert "cancel-in-progress: false" in workflow
    assert "PyYAML==6.0.3" in workflow
    assert "github.repository == 'ayutaz/piper-plus'" in workflow


# --- hand-off to rerun-runner-cancels.yml (#1100) -------------------------------

ROOT = Path(__file__).parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"


def _push_run(**overrides):
    policy = _load()
    run = {
        "id": 77,
        "name": "Dev Build",
        "event": "push",
        "status": "completed",
        "conclusion": "failure",
        "run_attempt": 1,
        "head_branch": "dev",
        "repository": {"full_name": policy.REPOSITORY},
        "head_repository": {"full_name": policy.REPOSITORY},
        "actor": {"login": "maintainer"},
    }
    run.update(overrides)
    return run


def test_rerun_inventory_is_the_literal_list_of_the_rerun_workflow():
    policy = _load()
    document = yaml.safe_load((WORKFLOWS / "rerun-runner-cancels.yml").read_text())
    trigger = document.get("on", document.get(True, {}))
    expected = {_literal_name(p) for p in trigger["workflow_run"]["workflows"]}
    assert policy.rerun_inventory(WORKFLOWS) == expected
    assert "C++ Tests" in expected


def test_rerun_inventory_is_empty_without_the_rerun_workflow(tmp_path):
    policy = _load()
    assert policy.rerun_inventory(tmp_path) == frozenset()


def test_only_a_first_failed_dev_push_of_a_rerun_workflow_may_be_deferred():
    policy = _load()
    listed = frozenset({"Dev Build"})
    assert policy.may_defer_to_rerun(_push_run(), listed) is True
    for overrides in (
        {"run_attempt": 2},
        {"event": "schedule"},
        {"event": "pull_request"},
        {"head_branch": "feature"},
        {"conclusion": "cancelled"},
        {"name": "Other"},
    ):
        assert policy.may_defer_to_rerun(_push_run(**overrides), listed) is False, overrides


class _Decision:
    def __init__(self, runner_only):
        self.runner_only = runner_only


def _write_dev_and_rerun(tmp_path):
    (tmp_path / "dev.yml").write_text(
        "name: Dev Build\non:\n  push:\n    branches: [dev]\n", encoding="utf-8"
    )
    (tmp_path / "rerun-runner-cancels.yml").write_text(
        "name: Rerun\non:\n  workflow_run:\n    workflows: [Dev Build]\n"
        "    types: [completed]\n",
        encoding="utf-8",
    )


def test_runner_only_first_attempt_is_left_to_the_rerun_workflow(tmp_path):
    policy = _load()
    reporter = _load_reporter()
    _write_dev_and_rerun(tmp_path)
    seen = []

    def classify(repo, run_id):
        seen.append((repo, run_id))
        return _Decision(True)

    assert reporter.rerun_owns_run(
        _push_run(), tmp_path, repository=policy.REPOSITORY, classify=classify
    ) is True
    assert seen == [(policy.REPOSITORY, 77)]


def test_real_failure_is_reported_directly(tmp_path):
    policy = _load()
    reporter = _load_reporter()
    _write_dev_and_rerun(tmp_path)
    assert reporter.rerun_owns_run(
        _push_run(),
        tmp_path,
        repository=policy.REPOSITORY,
        classify=lambda repo, run_id: _Decision(False),
    ) is False


def test_classifier_error_means_report_directly(tmp_path):
    policy = _load()
    reporter = _load_reporter()
    _write_dev_and_rerun(tmp_path)

    def broken(repo, run_id):
        raise RuntimeError("API down")

    assert reporter.rerun_owns_run(
        _push_run(), tmp_path, repository=policy.REPOSITORY, classify=broken
    ) is False


def test_second_attempt_is_reported_without_asking_the_classifier(tmp_path):
    policy = _load()
    reporter = _load_reporter()
    _write_dev_and_rerun(tmp_path)

    def never(repo, run_id):
        raise AssertionError("classifier must not be called")

    assert reporter.rerun_owns_run(
        _push_run(run_attempt=2), tmp_path, repository=policy.REPOSITORY, classify=never
    ) is False


def test_report_failure_skips_a_run_owned_by_the_rerun_workflow(tmp_path):
    policy = _load()
    reporter = _load_reporter()
    _write_dev_and_rerun(tmp_path)
    result = reporter.report_failure(
        _push_run(),
        tmp_path,
        repository=policy.REPOSITORY,
        run_url="https://example/run",
        rerun_owned=True,
        runner=lambda _: (_ for _ in ()).throw(AssertionError("API")),
    )
    assert result.startswith("skip:")
    assert "rerun" in result


def _fake_gh(calls, listed="[]"):
    import subprocess

    def fake(args):
        calls.append(args)
        if args[:2] == ["issue", "list"]:
            return subprocess.CompletedProcess(args, 0, listed, "")
        return subprocess.CompletedProcess(args, 0, "", "")

    return fake


def _body_of(calls):
    args = calls[-1]
    return Path(args[args.index("--body-file") + 1])


def test_second_attempt_failure_is_reported_with_its_attempt(tmp_path):
    policy = _load()
    reporter = _load_reporter()
    _write_dev_and_rerun(tmp_path)
    bodies = []
    calls = []
    fake = _fake_gh(calls)

    def capture(args):
        result = fake(args)
        if "--body-file" in args:
            bodies.append(Path(args[args.index("--body-file") + 1]).read_text())
        return result

    assert reporter.report_failure(
        _push_run(run_attempt=2),
        tmp_path,
        repository=policy.REPOSITORY,
        run_url="https://example/run",
        runner=capture,
    ) == "create"
    assert "Run attempt: 2" in bodies[0]


def test_dispatched_run_that_never_finished_is_reported(tmp_path):
    """The rerun workflow hands the run back after its wait. A re-run still
    going then is reported rather than dropped (fail-closed)."""
    policy = _load()
    reporter = _load_reporter()
    _write_dev_and_rerun(tmp_path)
    bodies = []
    calls = []
    fake = _fake_gh(calls)

    def capture(args):
        result = fake(args)
        if "--body-file" in args:
            bodies.append(Path(args[args.index("--body-file") + 1]).read_text())
        return result

    run = _push_run(run_attempt=2, status="in_progress", conclusion=None)
    assert reporter.report_failure(
        run,
        tmp_path,
        repository=policy.REPOSITORY,
        run_url="https://example/run",
        dispatched=True,
        runner=capture,
    ) == "create"
    assert "did not finish" in bodies[0]


def test_dispatched_run_that_passed_is_not_reported(tmp_path):
    policy = _load()
    reporter = _load_reporter()
    _write_dev_and_rerun(tmp_path)
    result = reporter.report_failure(
        _push_run(run_attempt=2, conclusion="success"),
        tmp_path,
        repository=policy.REPOSITORY,
        run_url="https://example/run",
        dispatched=True,
        runner=lambda _: (_ for _ in ()).throw(AssertionError("API")),
    )
    assert result.startswith("skip:")


def test_fetch_dispatched_run_checks_the_workflow_name():
    import subprocess

    reporter = _load_reporter()
    payload = json.dumps(_push_run())

    def fake(args):
        assert args[0] == "api"
        assert args[1].endswith("/actions/runs/77")
        return subprocess.CompletedProcess(args, 0, payload, "")

    assert reporter.fetch_dispatched_run("o/r", 77, "Dev Build", runner=fake)["id"] == 77
    with pytest.raises(ValueError):
        reporter.fetch_dispatched_run("o/r", 77, "Other", runner=fake)


def test_listener_accepts_a_dispatch_from_dev_only():
    workflow = (WORKFLOWS / "dev-failure-notifier.yml").read_text()
    document = yaml.safe_load(workflow)
    trigger = document.get("on", document.get(True, {}))
    inputs = trigger["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"run_id", "workflow"}
    assert all(spec["required"] is True for spec in inputs.values())
    job = document["jobs"]["report"]
    condition = " ".join(job["if"].split())
    assert "github.event_name == 'workflow_dispatch'" in condition
    assert "github.ref == 'refs/heads/dev'" in condition
    # The classifier reads check-run annotations to recognise runner cancels.
    assert job["permissions"] == {
        "contents": "read",
        "actions": "read",
        "checks": "read",
        "issues": "write",
    }
    run = " ".join(step.get("run", "") for step in job["steps"])
    assert "--run-id" in run and "--expect-workflow" in run
    import re

    for step in job["steps"]:
        assert not re.search(r"\$\{\{\s*(github\.event|inputs)", step.get("run", "")), step


def test_body_file_is_closed_before_gh_reads_it(tmp_path):
    """Windows cannot open a file this process still holds open (a
    NamedTemporaryFile), so gh would fail there. On POSIX the same mistake
    shows as an open descriptor on the body file while gh runs."""
    import os
    import subprocess

    policy = _load()
    reporter = _load_reporter()
    _write_dev_and_rerun(tmp_path)
    held = []

    def check(args):
        if "--body-file" in args:
            body = Path(args[args.index("--body-file") + 1])
            assert body.read_text(encoding="utf-8").startswith("The trusted dev workflow")
            if os.name == "posix":
                target = os.stat(body)
                for fd in range(3, 1024):
                    try:
                        info = os.fstat(fd)
                    except OSError:
                        continue
                    if (info.st_dev, info.st_ino) == (target.st_dev, target.st_ino):
                        held.append(fd)
        if args[:2] == ["issue", "list"]:
            return subprocess.CompletedProcess(args, 0, "[]", "")
        return subprocess.CompletedProcess(args, 0, "", "")

    assert reporter.report_failure(
        _push_run(run_attempt=2),
        tmp_path,
        repository=policy.REPOSITORY,
        run_url="https://example/run",
        runner=check,
    ) == "create"
    assert held == []
