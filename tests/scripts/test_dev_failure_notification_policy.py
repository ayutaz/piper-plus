"""Pure tests for the future dev-failure notification policy."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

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
    assert "dev-failure-notifier-${{ github.event.workflow_run.name }}" in workflow
    assert "cancel-in-progress: false" in workflow
    assert "PyYAML==6.0.3" in workflow
    assert "github.repository == 'ayutaz/piper-plus'" in workflow
