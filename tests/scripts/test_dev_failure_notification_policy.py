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
    title = mod.issue_title()
    assert mod.dedup_action([], title) == "create"
    assert mod.dedup_action([title], title) == "edit"
    assert mod.dedup_action([title, title], title) == "fail-closed"


def test_one_title_for_every_workflow():
    mod = _load()
    assert mod.issue_title() == mod.ISSUE_TITLE == "[ci-failure] dev CI failures"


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
    assert any(call[:2] == ["issue", "create"] for call in calls)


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
    assert any(call[:2] == ["issue", "create"] for call in calls)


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


def test_only_a_first_failed_dev_push_or_schedule_of_a_rerun_workflow_may_be_deferred():
    """A dev schedule run is re-run like a dev push: the nightly macOS Python
    versions run on the schedule only, and two nights in a row their jobs
    were cancelled before a runner was assigned (runs 52639923283,
    52648931614)."""
    policy = _load()
    listed = frozenset({"Dev Build"})
    assert policy.may_defer_to_rerun(_push_run(), listed) is True
    assert policy.may_defer_to_rerun(_push_run(event="schedule"), listed) is True
    for event in ("push", "schedule"):
        for overrides in (
            {"run_attempt": 2},
            {"head_branch": "feature"},
            {"conclusion": "cancelled"},
            {"name": "Other"},
        ):
            run = _push_run(event=event, **overrides)
            assert policy.may_defer_to_rerun(run, listed) is False, (event, overrides)
    for event in ("pull_request", "workflow_dispatch"):
        assert policy.may_defer_to_rerun(_push_run(event=event), listed) is False, event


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


def test_runner_cancel_a_newer_dev_run_covers_is_not_reported(tmp_path):
    """The classifier's superseded verdict (a newer dev push run of the same
    workflow exists) keeps runner_only, so the notifier stands down; the
    rerun workflow neither re-runs nor hands it back, and the newer run
    reports its own result."""
    policy = _load()
    reporter = _load_reporter()
    _write_dev_and_rerun(tmp_path)
    classifier = importlib.util.spec_from_file_location(
        "classify_runner_cancels_for_notifier",
        Path(__file__).parents[2] / "scripts" / "classify_runner_cancels.py",
    )
    assert classifier and classifier.loader
    module = importlib.util.module_from_spec(classifier)
    classifier.loader.exec_module(module)
    run = _push_run()
    job = {
        "id": 2,
        "name": "build (macos-latest)",
        "status": "completed",
        "conclusion": "cancelled",
        "runner_name": "",
        "runner_id": 0,
        "steps": [],
    }
    decision = module.decide(
        run,
        [job],
        {2: ["The job was not acquired by Runner of type hosted"]},
        repo=policy.REPOSITORY,
        newer_dev_run=True,
    )
    assert decision.superseded is True
    assert reporter.rerun_owns_run(
        run,
        tmp_path,
        repository=policy.REPOSITORY,
        classify=lambda repo, run_id: decision,
    ) is True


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


def _write_push_schedule_and_rerun(tmp_path):
    (tmp_path / "python-tests.yml").write_text(
        "name: python-tests\non:\n  push:\n    branches: [dev]\n"
        "  schedule:\n    - cron: '23 17 * * *'\n",
        encoding="utf-8",
    )
    (tmp_path / "rerun-runner-cancels.yml").write_text(
        "name: Rerun\non:\n  workflow_run:\n    workflows: [python-tests]\n"
        "    types: [completed]\n",
        encoding="utf-8",
    )


def _classifier_module():
    spec = importlib.util.spec_from_file_location(
        "classify_runner_cancels_for_notifier_schedule",
        Path(__file__).parents[2] / "scripts" / "classify_runner_cancels.py",
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _runner_cancelled_job():
    return {
        "id": 2,
        "name": "test (macos-latest, 3.12)",
        "status": "completed",
        "conclusion": "cancelled",
        "runner_name": "",
        "runner_id": 0,
        "steps": [],
    }


def test_runner_only_first_dev_schedule_is_left_to_the_rerun_workflow(tmp_path):
    """The nightly run whose every failed job never got a runner is re-run
    by rerun-runner-cancels.yml, which hands the result back; the notifier
    stands down for the first attempt, as for a dev push."""
    policy = _load()
    reporter = _load_reporter()
    _write_push_schedule_and_rerun(tmp_path)
    run = _push_run(name="python-tests", event="schedule")
    decision = _classifier_module().decide(
        run,
        [_runner_cancelled_job()],
        {2: ["The job was not acquired by Runner of type hosted"]},
        repo=policy.REPOSITORY,
        newer_dev_run=False,
    )
    assert decision.rerun is True
    assert reporter.rerun_owns_run(
        run,
        tmp_path,
        repository=policy.REPOSITORY,
        classify=lambda repo, run_id: decision,
    ) is True
    assert reporter.report_failure(
        run,
        tmp_path,
        repository=policy.REPOSITORY,
        run_url="https://example/run",
        rerun_owned=True,
        runner=lambda _: (_ for _ in ()).throw(AssertionError("API")),
    ).startswith("skip:")


def test_real_failure_of_a_dev_schedule_is_reported_directly(tmp_path):
    policy = _load()
    reporter = _load_reporter()
    _write_push_schedule_and_rerun(tmp_path)
    assert reporter.rerun_owns_run(
        _push_run(name="python-tests", event="schedule"),
        tmp_path,
        repository=policy.REPOSITORY,
        classify=lambda repo, run_id: _Decision(False),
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
    row = next(line for line in bodies[0].splitlines() if line.startswith("| Dev Build |"))
    assert row.split("|")[3].strip() == "2"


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
            assert body.read_text(encoding="utf-8").startswith("Dev workflows whose")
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


# --- one tracking Issue for every dev failure ------------------------------------


class _FakeGitHub:
    """gh stand-in: open Issues, the dev runs list and the calls made."""

    def __init__(self, issues=(), runs=None, runs_fail=False, files=None, fail_files=()):
        self.issues = [dict(issue) for issue in issues]
        self.runs = runs
        self.runs_fail = runs_fail
        # Workflow file -> name, as _write_inventory writes them. A run is
        # listed under a file by its ``path`` when it has one, else by name.
        self.files = dict(files or {})
        self.fail_files = set(fail_files)
        self.calls = []
        self.after_edit = None

    def _workflow_runs(self, endpoint):
        from urllib.parse import unquote, urlsplit

        parts = urlsplit(endpoint)
        workflow = unquote(parts.path.split("/actions/workflows/")[1].split("/")[0])
        name = self.files.get(workflow, workflow)
        from urllib.parse import parse_qs

        event = parse_qs(parts.query).get("event", [None])[0]
        listed = [
            run
            for run in sorted(self.runs or [], key=lambda run: run["id"], reverse=True)
            if run.get("path", f".github/workflows/{workflow}") == f".github/workflows/{workflow}"
            and (run.get("path") or run.get("name") == name)
            and (event is None or run.get("event") == event)
        ]
        return self._page(endpoint, listed)

    @staticmethod
    def _page(endpoint, runs):
        from urllib.parse import parse_qs, urlsplit

        query = parse_qs(urlsplit(endpoint).query)
        per_page = int(query.get("per_page", ["30"])[0])
        page = int(query.get("page", ["1"])[0])
        newest_first = sorted(runs, key=lambda run: run["id"], reverse=True)
        return newest_first[(page - 1) * per_page : page * per_page]

    def _by_number(self, number):
        return next(issue for issue in self.issues if issue["number"] == number)

    def __call__(self, args):
        import subprocess

        self.calls.append(args)

        def ok(stdout=""):
            return subprocess.CompletedProcess(args, 0, stdout, "")

        if args[0] == "api":
            endpoint = args[-1]
            if self.runs_fail or any(
                f"/actions/workflows/{name}/" in endpoint for name in self.fail_files
            ):
                return subprocess.CompletedProcess(args, 1, "", "HTTP 502")
            if "/actions/workflows/" in endpoint:
                return ok(json.dumps({"workflow_runs": self._workflow_runs(endpoint)}))
            return ok(json.dumps({"workflow_runs": self._page(endpoint, self.runs or [])}))
        if args[:2] == ["issue", "list"]:
            return ok(json.dumps(self.issues))
        if args[:2] == ["issue", "view"]:
            return ok(json.dumps({"body": self._by_number(int(args[2]))["body"]}))
        body = Path(args[args.index("--body-file") + 1]).read_text(encoding="utf-8")
        if args[:2] == ["issue", "create"]:
            title = args[args.index("--title") + 1]
            self.issues.append({"number": 50 + len(self.issues), "title": title, "body": body})
            return ok()
        if args[:2] == ["issue", "edit"]:
            self._by_number(int(args[2]))["body"] = body
            if self.after_edit:
                self.after_edit(self)
            return ok()
        raise AssertionError(f"unexpected gh call {args}")

    def kinds(self):
        return [tuple(call[:2]) for call in self.calls]


def _write_inventory(tmp_path, *names):
    files = {}
    for index, name in enumerate(names):
        (tmp_path / f"w{index}.yml").write_text(
            f"name: {name}\non:\n  push:\n    branches: [dev]\n", encoding="utf-8"
        )
        files[f"w{index}.yml"] = name
    return files


def _row(run_id, *, attempt=1, failures=1, failed_at="2026-12-20T10:00:00Z"):
    return {
        "run_id": run_id,
        "run_url": f"https://github.com/ayutaz/piper-plus/actions/runs/{run_id}",
        "run_attempt": attempt,
        "failed_at": failed_at,
        "failures": failures,
        "unfinished": False,
    }


def _tracking_issue(state, number=7):
    policy = _load()
    return {"number": number, "title": policy.ISSUE_TITLE, "body": policy.issue_body(state)}


def _dev_run(run_id, name, conclusion, *, event="push", attempt=1):
    return {
        "id": run_id,
        "name": name,
        "event": event,
        "status": "completed",
        "conclusion": conclusion,
        "run_attempt": attempt,
        "head_branch": "dev",
        "html_url": f"https://github.com/ayutaz/piper-plus/actions/runs/{run_id}",
        "updated_at": "2026-12-21T09:30:00Z",
    }


def _report(tmp_path, gh, run=None, **kwargs):
    policy = _load()
    reporter = _load_reporter()
    if isinstance(gh, _FakeGitHub) and not gh.files:
        gh.files = {
            target.workflow: target.name for target in policy.derive_inventory(tmp_path)
        }
    # No test calls the GitHub API: a failed run found while refreshing a row
    # is judged as a real failure unless the test passes its own check.
    kwargs.setdefault("runner_check", lambda repository, run: False)
    return reporter.report_failure(
        run or _push_run(id=500, run_attempt=2, updated_at="2026-12-22T01:02:03Z"),
        tmp_path,
        repository=policy.REPOSITORY,
        run_url="https://github.com/ayutaz/piper-plus/actions/runs/500",
        runner=gh,
        sleep=lambda _: None,
        **kwargs,
    )


def _state_of(gh, number=None):
    policy = _load()
    issue = gh.issues[-1] if number is None else gh._by_number(number)
    return policy.parse_state(issue["body"])


def test_tracking_issue_is_created_when_none_is_open(tmp_path):
    policy = _load()
    _write_inventory(tmp_path, "Dev Build")
    gh = _FakeGitHub(runs=[])
    assert _report(tmp_path, gh) == "create"
    assert ("issue", "create") in gh.kinds()
    create = next(call for call in gh.calls if call[:2] == ["issue", "create"])
    assert create[create.index("--title") + 1] == policy.ISSUE_TITLE
    assert ("issue", "comment") not in gh.kinds()
    assert _state_of(gh) == {
        "Dev Build": {
            "run_id": 500,
            "run_url": "https://github.com/ayutaz/piper-plus/actions/runs/500",
            "run_attempt": 2,
            "failed_at": "2026-12-22T01:02:03Z",
            "failures": 1,
            "unfinished": False,
        }
    }
    body = gh.issues[-1]["body"]
    assert "| Dev Build | [500](https://github.com/ayutaz/piper-plus/actions/runs/500) | 2 | 2026-12-22 01:02 | 1 |" in body


def test_open_tracking_issue_is_edited_not_commented(tmp_path):
    _write_inventory(tmp_path, "Dev Build", "Go CI")
    gh = _FakeGitHub(issues=[_tracking_issue({"Go CI": _row(400)})], runs=[])
    assert _report(tmp_path, gh) == "edit"
    assert ("issue", "edit") in gh.kinds()
    assert ("issue", "create") not in gh.kinds()
    assert ("issue", "comment") not in gh.kinds()
    edit = next(call for call in gh.calls if call[:2] == ["issue", "edit"])
    assert edit[2] == "7"
    assert set(_state_of(gh, 7)) == {"Dev Build", "Go CI"}


def test_two_open_tracking_issues_fail_closed(tmp_path):
    _write_inventory(tmp_path, "Dev Build")
    gh = _FakeGitHub(issues=[_tracking_issue({}, 7), _tracking_issue({}, 8)], runs=[])
    with pytest.raises(RuntimeError, match="multiple open matching issues"):
        _report(tmp_path, gh)
    assert not any(call[:2] in (["issue", "create"], ["issue", "edit"]) for call in gh.calls)


def test_issue_with_another_title_is_not_the_tracking_issue(tmp_path):
    _write_inventory(tmp_path, "Dev Build")
    old = {"number": 3, "title": "[ci-failure] Dev Build failed on dev", "body": "x"}
    gh = _FakeGitHub(issues=[old], runs=[])
    assert _report(tmp_path, gh) == "create"
    assert gh._by_number(3)["body"] == "x"


def test_existing_row_of_the_workflow_is_replaced_and_counted(tmp_path):
    _write_inventory(tmp_path, "Dev Build")
    gh = _FakeGitHub(issues=[_tracking_issue({"Dev Build": _row(300, failures=2)})], runs=[])
    assert _report(tmp_path, gh) == "edit"
    row = _state_of(gh, 7)["Dev Build"]
    assert (row["run_id"], row["run_attempt"], row["failures"]) == (500, 2, 3)
    assert gh._by_number(7)["body"].count("| Dev Build |") == 1


def test_workflow_whose_newest_dev_run_passed_is_dropped(tmp_path):
    _write_inventory(tmp_path, "Dev Build", "Go CI", "CI")
    gh = _FakeGitHub(
        issues=[_tracking_issue({"Go CI": _row(400), "CI": _row(410)})],
        runs=[
            _dev_run(450, "Go CI", "success"),
            _dev_run(420, "Go CI", "failure"),
            _dev_run(430, "CI", "failure"),
        ],
    )
    assert _report(tmp_path, gh) == "edit"
    state = _state_of(gh, 7)
    assert set(state) == {"Dev Build", "CI"}
    # A newer failure in the window replaces the stored one.
    assert (state["CI"]["run_id"], state["CI"]["failures"]) == (430, 2)


def test_rerun_attempt_that_passed_drops_the_row(tmp_path):
    _write_inventory(tmp_path, "Dev Build", "Go CI")
    gh = _FakeGitHub(
        issues=[_tracking_issue({"Go CI": _row(400, attempt=1)})],
        runs=[_dev_run(400, "Go CI", "success", attempt=2)],
    )
    _report(tmp_path, gh)
    assert set(_state_of(gh, 7)) == {"Dev Build"}


def test_pull_request_runs_and_older_successes_do_not_drop_a_row(tmp_path):
    _write_inventory(tmp_path, "Dev Build", "Go CI", "CI")
    gh = _FakeGitHub(
        issues=[_tracking_issue({"Go CI": _row(400), "CI": _row(410)})],
        runs=[
            _dev_run(460, "Go CI", "success", event="pull_request"),
            _dev_run(390, "CI", "success"),
        ],
    )
    _report(tmp_path, gh)
    assert set(_state_of(gh, 7)) == {"Dev Build", "Go CI", "CI"}


def test_workflow_absent_from_the_runs_window_keeps_its_row(tmp_path):
    _write_inventory(tmp_path, "Dev Build", "Go CI")
    gh = _FakeGitHub(
        issues=[_tracking_issue({"Go CI": _row(400)})],
        runs=[_dev_run(501, "Dev Build", "success")],
    )
    _report(tmp_path, gh)
    state = _state_of(gh, 7)
    assert state["Go CI"] == _row(400)
    # The reported run stays even when the window holds a newer success.
    assert state["Dev Build"]["run_id"] == 500


def test_newer_dev_failure_of_the_reported_workflow_updates_its_row(tmp_path):
    _write_inventory(tmp_path, "Dev Build")
    gh = _FakeGitHub(runs=[_dev_run(520, "Dev Build", "failure")])
    assert _report(tmp_path, gh) == "create"
    row = _state_of(gh)["Dev Build"]
    assert (row["run_id"], row["run_attempt"], row["failures"]) == (520, 1, 2)


def test_runs_api_failure_skips_pruning(tmp_path):
    _write_inventory(tmp_path, "Dev Build", "Go CI")
    gh = _FakeGitHub(issues=[_tracking_issue({"Go CI": _row(400)})], runs_fail=True)
    assert _report(tmp_path, gh) == "edit"
    assert set(_state_of(gh, 7)) == {"Dev Build", "Go CI"}


def _api_calls(gh):
    return [call[-1] for call in gh.calls if call[0] == "api"]


def test_each_row_is_looked_up_by_its_own_workflow(tmp_path):
    """One read of /actions/workflows/{file}/runs per row and for the reported
    workflow: completed dev runs, newest first. No repository-wide window."""
    reporter = _load_reporter()
    _write_inventory(tmp_path, "Dev Build", "Go CI", "CI")
    gh = _FakeGitHub(
        issues=[_tracking_issue({"Go CI": _row(400), "CI": _row(410)})], runs=[]
    )
    _report(tmp_path, gh)
    api = _api_calls(gh)
    assert sorted(call.split("/actions/workflows/")[1].split("/")[0] for call in api) == [
        "w0.yml",
        "w1.yml",
        "w2.yml",
    ]
    for call in api:
        assert call.startswith("repos/ayutaz/piper-plus/actions/workflows/")
        assert "branch=dev" in call
        assert "status=completed" in call
        assert f"per_page={reporter.WORKFLOW_RUNS_PER_PAGE}" in call


def test_success_older_than_the_newest_two_hundred_dev_runs_drops_the_row(tmp_path):
    """#1397: 200 completed dev runs are 20-40 minutes of dev. A workflow that
    passed hours ago was outside that window and its row never left the table
    (9 of the 12 rows). Reading the workflow's own runs finds that success."""
    _write_inventory(tmp_path, "Dev Build", "Go CI")
    noise = [_dev_run(1000 + i, "Other", "success") for i in range(200)]
    gh = _FakeGitHub(
        issues=[_tracking_issue({"Go CI": _row(400)})],
        runs=[*noise, _dev_run(450, "Go CI", "success")],
    )
    _report(tmp_path, gh)
    assert set(_state_of(gh, 7)) == {"Dev Build"}


def test_cancelled_runs_filling_the_first_page_do_not_hide_the_success(tmp_path):
    reporter = _load_reporter()
    _write_inventory(tmp_path, "Dev Build", "Go CI")
    per_page = reporter.WORKFLOW_RUNS_PER_PAGE
    cancelled = [_dev_run(600 + i, "Go CI", "cancelled") for i in range(per_page)]
    gh = _FakeGitHub(
        issues=[_tracking_issue({"Go CI": _row(400)})],
        runs=[*cancelled, _dev_run(450, "Go CI", "success")],
    )
    _report(tmp_path, gh)
    assert set(_state_of(gh, 7)) == {"Dev Build"}
    go_calls = [call for call in _api_calls(gh) if "/w1.yml/" in call]
    assert len(go_calls) == 2


def test_lookup_reads_a_bounded_number_of_pages(tmp_path):
    reporter = _load_reporter()
    _write_inventory(tmp_path, "Dev Build", "Go CI")
    pages = reporter.WORKFLOW_RUN_PAGES * reporter.WORKFLOW_RUNS_PER_PAGE
    assert pages >= 300
    cancelled = [_dev_run(600 + i, "Go CI", "cancelled") for i in range(pages)]
    gh = _FakeGitHub(
        issues=[_tracking_issue({"Go CI": _row(400)})],
        runs=[*cancelled, _dev_run(450, "Go CI", "success")],
    )
    _report(tmp_path, gh)
    go_calls = [call for call in _api_calls(gh) if "/w1.yml/" in call]
    assert len(go_calls) == reporter.WORKFLOW_RUN_PAGES
    # Nothing found within the pages read: the row stays.
    assert _state_of(gh, 7)["Go CI"] == _row(400)


def test_dispatch_and_pull_request_runs_on_dev_do_not_count(tmp_path):
    _write_inventory(tmp_path, "Dev Build", "Go CI")
    gh = _FakeGitHub(
        issues=[_tracking_issue({"Go CI": _row(400)})],
        runs=[
            _dev_run(470, "Go CI", "success", event="workflow_dispatch"),
            _dev_run(460, "Go CI", "success", event="pull_request"),
        ],
    )
    _report(tmp_path, gh)
    assert _state_of(gh, 7)["Go CI"] == _row(400)


def test_schedule_success_drops_the_row(tmp_path):
    _write_inventory(tmp_path, "Dev Build", "Go CI")
    gh = _FakeGitHub(
        issues=[_tracking_issue({"Go CI": _row(400)})],
        runs=[_dev_run(470, "Go CI", "success", event="schedule")],
    )
    _report(tmp_path, gh)
    assert set(_state_of(gh, 7)) == {"Dev Build"}


# --- push and schedule rows (the nightly macOS Python versions) -------------


def _write_push_and_schedule(tmp_path, index, name):
    (tmp_path / f"w{index}.yml").write_text(
        f"name: {name}\non:\n  push:\n    branches: [dev]\n"
        "  schedule:\n    - cron: '23 17 * * *'\n",
        encoding="utf-8",
    )


def _schedule_run(run_id, name="python-tests"):
    return _push_run(
        id=run_id, name=name, event="schedule", updated_at="2026-12-22T17:40:00Z"
    )


def test_schedule_failure_of_a_push_and_schedule_workflow_gets_its_own_row(tmp_path):
    """python-tests runs the macOS Python versions but 3.13 nightly only: its
    nightly failure is a row of its own, next to the push row."""
    policy = _load()
    _write_inventory(tmp_path, "Dev Build")
    _write_push_and_schedule(tmp_path, 1, "python-tests")
    gh = _FakeGitHub(issues=[_tracking_issue({"python-tests": _row(400)})], runs=[])
    assert _report(tmp_path, gh, _schedule_run(500)) == "edit"
    state = _state_of(gh, 7)
    assert set(state) == {"python-tests", "python-tests" + policy.SCHEDULE_ROW_SUFFIX}
    assert state["python-tests"] == _row(400)
    assert state["python-tests (schedule)"]["run_id"] == 500
    assert "| python-tests (schedule) | [500](" in gh._by_number(7)["body"]
    # Each row is looked up in the runs of its own event.
    lookups = [call for call in _api_calls(gh) if "/w1.yml/" in call]
    assert sorted("event=schedule" in call for call in lookups) == [False, True]
    assert sorted("event=push" in call for call in lookups) == [False, True]


def test_a_dev_push_that_passed_does_not_drop_the_schedule_row(tmp_path):
    _write_inventory(tmp_path, "Dev Build")
    _write_push_and_schedule(tmp_path, 1, "python-tests")
    gh = _FakeGitHub(
        issues=[_tracking_issue({"python-tests": _row(400), "python-tests (schedule)": _row(410)})],
        runs=[_dev_run(450, "python-tests", "success")],
    )
    _report(tmp_path, gh)
    state = _state_of(gh, 7)
    # The push row is fixed by the push; the nightly failure stays.
    assert set(state) == {"Dev Build", "python-tests (schedule)"}
    assert state["python-tests (schedule)"] == _row(410)


def test_a_schedule_run_that_passed_drops_only_the_schedule_row(tmp_path):
    _write_inventory(tmp_path, "Dev Build")
    _write_push_and_schedule(tmp_path, 1, "python-tests")
    gh = _FakeGitHub(
        issues=[_tracking_issue({"python-tests": _row(400), "python-tests (schedule)": _row(410)})],
        runs=[_dev_run(450, "python-tests", "success", event="schedule")],
    )
    _report(tmp_path, gh)
    assert set(_state_of(gh, 7)) == {"Dev Build", "python-tests"}


def test_a_newer_schedule_failure_replaces_the_schedule_row_only(tmp_path):
    _write_inventory(tmp_path, "Dev Build")
    _write_push_and_schedule(tmp_path, 1, "python-tests")
    gh = _FakeGitHub(
        issues=[_tracking_issue({"python-tests": _row(400), "python-tests (schedule)": _row(410)})],
        runs=[_dev_run(460, "python-tests", "failure", event="schedule")],
    )
    _report(tmp_path, gh)
    state = _state_of(gh, 7)
    assert state["python-tests"] == _row(400)
    assert (state["python-tests (schedule)"]["run_id"], state["python-tests (schedule)"]["failures"]) == (460, 2)


def test_a_schedule_only_workflow_keeps_one_plain_row(tmp_path):
    policy = _load()
    (tmp_path / "w0.yml").write_text(
        "name: Rekor Verify\non:\n  schedule:\n    - cron: '0 3 * * 1'\n", encoding="utf-8"
    )
    gh = _FakeGitHub(runs=[])
    assert _report(tmp_path, gh, _schedule_run(500, "Rekor Verify")) == "create"
    assert set(_state_of(gh)) == {"Rekor Verify"}
    inventory = policy.inventory_by_name(tmp_path)
    assert policy.row_keys(inventory) == {"Rekor Verify"}
    assert policy.row_source("Rekor Verify", inventory)[1] is None
    # No event filter: the lookup counts push and schedule runs as before.
    assert all("event=" not in call for call in _api_calls(gh))


def test_handed_back_schedule_rerun_that_failed_goes_to_the_schedule_row(tmp_path):
    """rerun-runner-cancels-followup.yml hands the re-run nightly run back
    with workflow_dispatch; the API run says ``event: schedule``, so it is
    written to the ``(schedule)`` row, not the push row."""
    _write_inventory(tmp_path, "Dev Build")
    _write_push_and_schedule(tmp_path, 1, "python-tests")
    gh = _FakeGitHub(issues=[_tracking_issue({"python-tests": _row(400)})], runs=[])
    run = {**_schedule_run(500), "run_attempt": 2}
    assert _report(tmp_path, gh, run, dispatched=True, no_runner=True) == "edit"
    state = _state_of(gh, 7)
    assert state["python-tests"] == _row(400)
    row = state["python-tests (schedule)"]
    assert (row["run_id"], row["run_attempt"], row["no_runner"]) == (500, 2, True)
    assert row["unfinished"] is False


def test_handed_back_schedule_rerun_that_did_not_finish_goes_to_the_schedule_row(
    tmp_path,
):
    _write_inventory(tmp_path, "Dev Build")
    _write_push_and_schedule(tmp_path, 1, "python-tests")
    gh = _FakeGitHub(runs=[])
    run = {
        **_schedule_run(500),
        "run_attempt": 2,
        "status": "in_progress",
        "conclusion": None,
    }
    assert _report(tmp_path, gh, run, dispatched=True) == "create"
    row = _state_of(gh)["python-tests (schedule)"]
    assert row["unfinished"] is True


def test_handed_back_schedule_rerun_that_passed_writes_nothing(tmp_path):
    _write_inventory(tmp_path, "Dev Build")
    _write_push_and_schedule(tmp_path, 1, "python-tests")
    run = {**_schedule_run(500), "run_attempt": 2, "conclusion": "success"}
    result = _report(
        tmp_path,
        lambda _: (_ for _ in ()).throw(AssertionError("API")),
        run,
        dispatched=True,
    )
    assert result.startswith("skip:")


def test_a_passed_schedule_rerun_drops_the_schedule_row_on_the_next_report(tmp_path):
    """The re-run attempt of the stored nightly run passed: the next report
    (any workflow) finds it newer than the stored attempt and drops the
    ``(schedule)`` row only."""
    _write_inventory(tmp_path, "Dev Build")
    _write_push_and_schedule(tmp_path, 1, "python-tests")
    gh = _FakeGitHub(
        issues=[
            _tracking_issue(
                {"python-tests": _row(400), "python-tests (schedule)": _row(410)}
            )
        ],
        runs=[_dev_run(410, "python-tests", "success", event="schedule", attempt=2)],
    )
    _report(tmp_path, gh)
    assert set(_state_of(gh, 7)) == {"Dev Build", "python-tests"}


def test_row_keys_and_sources_of_a_push_and_schedule_workflow(tmp_path):
    policy = _load()
    _write_inventory(tmp_path, "Dev Build")
    _write_push_and_schedule(tmp_path, 1, "python-tests")
    inventory = policy.inventory_by_name(tmp_path)
    assert policy.row_keys(inventory) == {"Dev Build", "python-tests", "python-tests (schedule)"}
    assert policy.row_key("python-tests", "schedule", inventory) == "python-tests (schedule)"
    assert policy.row_key("python-tests", "push", inventory) == "python-tests"
    assert policy.row_key("Dev Build", "schedule", inventory) == "Dev Build"
    assert policy.row_source("python-tests", inventory) == (inventory["python-tests"], "push")
    assert policy.row_source("python-tests (schedule)", inventory) == (inventory["python-tests"], "schedule")
    assert policy.row_source("Dev Build (schedule)", inventory) is None


def test_nightly_macos_python_workflows_have_push_and_schedule_rows():
    """The three workflows whose macOS Python versions but 3.13 run nightly
    only (docs/ci/pr-vs-dev-matrix.md) report their nightly runs in a row of
    their own."""
    policy = _load()
    inventory = policy.inventory_by_name(WORKFLOWS)
    keys = policy.row_keys(inventory)
    for name in ("python-tests", "rust-tests", "G2P Python CI"):
        assert {name, name + policy.SCHEDULE_ROW_SUFFIX} <= keys, name


def test_a_failed_lookup_keeps_only_that_workflows_row(tmp_path):
    """An API error must not hide a failure: that row stays as it is, while
    the rows whose lookup worked are still refreshed."""
    _write_inventory(tmp_path, "Dev Build", "Go CI", "CI")
    gh = _FakeGitHub(
        issues=[_tracking_issue({"Go CI": _row(400), "CI": _row(410)})],
        runs=[_dev_run(450, "Go CI", "success"), _dev_run(460, "CI", "success")],
        fail_files={"w1.yml"},
    )
    assert _report(tmp_path, gh) == "edit"
    assert set(_state_of(gh, 7)) == {"Dev Build", "Go CI"}


def test_invalid_json_from_a_lookup_keeps_the_row(tmp_path):
    import subprocess

    _write_inventory(tmp_path, "Dev Build", "Go CI")
    gh = _FakeGitHub(issues=[_tracking_issue({"Go CI": _row(400)})], runs=[])

    def broken(args):
        if args[0] == "api":
            gh.calls.append(args)
            return subprocess.CompletedProcess(args, 0, "not json", "")
        return gh(args)

    _report(tmp_path, broken)
    assert _state_of(gh, 7)["Go CI"] == _row(400)


def test_runs_of_a_renamed_workflow_still_count(tmp_path):
    """The lookup is by workflow file, so a success recorded under the
    workflow's previous name (before a rename) is still its result."""
    _write_inventory(tmp_path, "Dev Build", "Go CI")
    old_name = {**_dev_run(450, "Go tests", "success"), "path": ".github/workflows/w1.yml"}
    gh = _FakeGitHub(issues=[_tracking_issue({"Go CI": _row(400)})], runs=[old_name])
    _report(tmp_path, gh)
    assert set(_state_of(gh, 7)) == {"Dev Build"}


def test_a_row_added_by_a_concurrent_report_is_looked_up_on_the_retry(tmp_path):
    policy = _load()
    _write_inventory(tmp_path, "Dev Build", "Go CI", "CI")
    gh = _FakeGitHub(
        issues=[_tracking_issue({})],
        runs=[_dev_run(450, "Go CI", "success")],
    )
    overwritten = []

    def race(fake):
        if not overwritten:
            overwritten.append(True)
            fake._by_number(7)["body"] = policy.issue_body(
                {"Go CI": _row(400), "CI": _row(410)}
            )

    gh.after_edit = race
    assert _report(tmp_path, gh) == "edit"
    # Go CI passed after its stored failure; CI has no newer run.
    assert set(_state_of(gh, 7)) == {"Dev Build", "CI"}
    files = [call.split("/actions/workflows/")[1].split("/")[0] for call in _api_calls(gh)]
    # Each workflow is read once across the retries.
    assert sorted(files) == ["w0.yml", "w1.yml", "w2.yml"]


def test_row_of_a_workflow_no_longer_in_the_inventory_is_dropped(tmp_path):
    _write_inventory(tmp_path, "Dev Build")
    gh = _FakeGitHub(issues=[_tracking_issue({"Removed": _row(400)})], runs=[])
    _report(tmp_path, gh)
    assert set(_state_of(gh, 7)) == {"Dev Build"}


def test_edit_is_retried_when_a_concurrent_report_overwrote_the_row(tmp_path):
    policy = _load()
    _write_inventory(tmp_path, "Dev Build", "Go CI")
    gh = _FakeGitHub(issues=[_tracking_issue({})], runs=[])
    overwritten = []

    def race(fake):
        # Another workflow's report writes its own body right after ours once.
        if not overwritten:
            overwritten.append(True)
            fake._by_number(7)["body"] = policy.issue_body({"Go CI": _row(400)})

    gh.after_edit = race
    assert _report(tmp_path, gh) == "edit"
    assert gh.kinds().count(("issue", "edit")) == 2
    assert set(_state_of(gh, 7)) == {"Dev Build", "Go CI"}


def test_edit_gives_up_after_three_overwrites(tmp_path):
    policy = _load()
    _write_inventory(tmp_path, "Dev Build")
    gh = _FakeGitHub(issues=[_tracking_issue({})], runs=[])

    def always(fake):
        fake._by_number(7)["body"] = policy.issue_body({})

    gh.after_edit = always
    with pytest.raises(RuntimeError, match="after 3 writes"):
        _report(tmp_path, gh)
    assert gh.kinds().count(("issue", "edit")) == 3


def test_empty_table_says_nothing_is_failing_and_keeps_the_state():
    policy = _load()
    body = policy.issue_body({})
    assert "No workflow is currently failing on dev" in body
    assert policy.parse_state(body) == {}


def test_state_round_trips_and_cannot_end_the_comment_early():
    policy = _load()
    state = {"A | <b> -->": _row(1)}
    body = policy.issue_body(state)
    assert "-->" not in body.split("<!-- dev-failure-state:")[1].rsplit("-->", 1)[0]
    assert policy.parse_state(body) == state
    assert "A \\| <b> -->" in body


def test_broken_state_comment_reads_as_empty():
    policy = _load()
    assert policy.parse_state("") == {}
    assert policy.parse_state("<!-- dev-failure-state: {not json} -->") == {}
    assert policy.parse_state(
        '<!-- dev-failure-state: {"version": 1, "workflows": {"A": {"run_id": "x"}}} -->'
    ) == {}


def test_a_superseded_run_does_not_hide_an_older_success(tmp_path):
    """#1397: a newer dev push cancels the waiting run of the same workflow.
    That cancelled run is not a result, so the success before it still drops
    the row (G2P WASM CI stayed in the table after a dev run passed)."""
    _write_inventory(tmp_path, "Dev Build", "Go CI")
    gh = _FakeGitHub(
        issues=[_tracking_issue({"Go CI": _row(400)})],
        runs=[
            _dev_run(450, "Go CI", "success"),
            _dev_run(460, "Go CI", "cancelled"),
        ],
    )
    _report(tmp_path, gh)
    assert set(_state_of(gh, 7)) == {"Dev Build"}


def test_a_cancelled_newest_run_alone_keeps_the_row(tmp_path):
    _write_inventory(tmp_path, "Dev Build", "Go CI")
    gh = _FakeGitHub(
        issues=[_tracking_issue({"Go CI": _row(400)})],
        runs=[_dev_run(460, "Go CI", "cancelled"), _dev_run(470, "Go CI", "skipped")],
    )
    _report(tmp_path, gh)
    assert _state_of(gh, 7)["Go CI"] == _row(400)


def test_newest_dev_result_skips_cancelled_skipped_and_untracked_runs():
    policy = _load()
    runs = [
        _dev_run(450, "Go CI", "failure"),
        _dev_run(460, "Go CI", "cancelled"),
        _dev_run(470, "Go CI", "skipped"),
        _dev_run(480, "Go CI", "success", event="workflow_dispatch"),
        {**_dev_run(490, "Go CI", "success"), "head_branch": "feature"},
        {**_dev_run(500, "Go CI", "success"), "status": "in_progress"},
    ]
    assert policy.newest_dev_result(runs)["id"] == 450
    assert policy.newest_dev_result(runs[1:3]) is None


def test_a_row_with_no_runner_says_so_and_survives_a_round_trip():
    """#1397: a re-run whose failed jobs again never got a runner is GitHub's
    macOS capacity, not a test failure; the table says so in the attempt cell."""
    policy = _load()
    row = {**_row(400, attempt=2), "no_runner": True}
    body = policy.issue_body({"C# CI": row})
    line = next(line for line in body.splitlines() if line.startswith("| C# CI |"))
    assert "no runner was assigned" in line.split("|")[3]
    assert policy.parse_state(body)["C# CI"]["no_runner"] is True
    # A row without the mark keeps the stored shape.
    assert "no_runner" not in policy.parse_state(policy.issue_body({"Go CI": _row(401)}))["Go CI"]


def test_dispatched_run_whose_jobs_never_got_a_runner_is_marked(tmp_path):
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
        dispatched=True,
        no_runner=True,
        runner=capture,
    ) == "create"
    assert "no runner was assigned" in bodies[0]
    assert policy.parse_state(bodies[0])["Dev Build"]["no_runner"] is True


def test_a_first_attempt_row_with_no_runner_does_not_claim_a_rerun():
    """A first attempt that was not re-run automatically (a workflow the
    rerun workflow does not follow, such as the Cache Warm schedule, or a run
    it could not classify) says no runner was assigned without mentioning a
    re-run."""
    policy = _load()
    body = policy.issue_body({"Cache Warm": {**_row(400, attempt=1), "no_runner": True}})
    cell = next(line for line in body.splitlines() if line.startswith("| Cache Warm |"))
    attempt = cell.split("|")[3]
    assert "no runner was assigned to this attempt" in attempt
    assert "re-run" not in attempt
    # An offline external macOS runner (docs/ci/macos-runner-distribution.md)
    # looks the same; the cell does not blame GitHub alone.
    assert "external macOS runner" in attempt


def _main_with_event(tmp_path, monkeypatch, run, *, owned=False, check=None):
    reporter = _load_reporter()
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"workflow_run": run}), encoding="utf-8")
    seen = {}
    checked = []

    def fake_report(run, workflows_dir, **kwargs):
        seen.update(kwargs)
        return "edit"

    def default_check(repository, run):
        checked.append(run["id"])
        return True

    monkeypatch.setattr(reporter, "report_failure", fake_report)
    monkeypatch.setattr(reporter, "rerun_owns_run", lambda *a, **k: owned)
    monkeypatch.setattr(
        reporter, "_latest_attempt_runner_only", check or default_check
    )
    assert reporter.main(
        ["--event", str(event), "--workflows", str(tmp_path), "--run-url", "https://x/1"]
    ) == 0
    return seen, checked


def test_workflow_run_of_a_rerun_attempt_with_no_runner_is_marked(tmp_path, monkeypatch):
    """#1397: the Swift G2P CI row (run 51855416778, attempt 2) came through the
    workflow_run event of the automatic re-run, not the dispatch hand-back,
    so it lacked the mark although no job of either attempt got a runner."""
    seen, checked = _main_with_event(
        tmp_path, monkeypatch, _push_run(id=88, run_attempt=2)
    )
    assert checked == [88]
    assert seen["no_runner"] is True


def test_workflow_run_of_a_first_attempt_with_no_runner_is_marked(tmp_path, monkeypatch):
    seen, _ = _main_with_event(
        tmp_path, monkeypatch, _push_run(id=88, event="schedule")
    )
    assert seen["no_runner"] is True


def test_a_run_left_to_the_rerun_workflow_is_not_checked(tmp_path, monkeypatch):
    seen, checked = _main_with_event(tmp_path, monkeypatch, _push_run(id=88), owned=True)
    assert checked == []
    assert seen["no_runner"] is False


def test_a_runner_check_error_leaves_the_row_unmarked(tmp_path, monkeypatch):
    def broken(repository, run):
        raise RuntimeError("HTTP 502")

    seen, _ = _main_with_event(
        tmp_path, monkeypatch, _push_run(id=88, run_attempt=2), check=broken
    )
    assert seen["no_runner"] is False


def test_a_job_that_ran_and_failed_leaves_the_row_unmarked(tmp_path, monkeypatch):
    seen, _ = _main_with_event(
        tmp_path,
        monkeypatch,
        _push_run(id=88, run_attempt=2),
        check=lambda repository, run: False,
    )
    assert seen["no_runner"] is False


def test_no_lookup_runs_between_the_last_read_and_the_write(tmp_path):
    """Reports of different workflows run at the same time. The lookups take
    seconds, so they go before the body read the write is based on: a
    report that read early and wrote late would erase a row another report
    wrote in between, and the read-back cannot catch that order."""
    _write_inventory(tmp_path, "Dev Build", "Go CI", "CI")
    gh = _FakeGitHub(
        issues=[_tracking_issue({"Go CI": _row(400), "CI": _row(410)})], runs=[]
    )
    _report(tmp_path, gh)
    kinds = [call[0] if call[0] == "api" else tuple(call[:2]) for call in gh.calls]
    edit = kinds.index(("issue", "edit"))
    last_read = max(i for i, kind in enumerate(kinds[:edit]) if kind == ("issue", "list"))
    assert "api" not in kinds[last_read:edit]


def test_a_row_that_appears_while_looking_up_is_looked_up_before_the_write(tmp_path):
    policy = _load()
    files = _write_inventory(tmp_path, "Dev Build", "Go CI", "CI")
    gh = _FakeGitHub(
        issues=[_tracking_issue({"Go CI": _row(400)})],
        runs=[_dev_run(450, "Go CI", "success"), _dev_run(405, "CI", "success")],
        files=files,
    )
    real = gh.__call__
    added = []

    def runner(args):
        # Another report adds the CI row while this one reads Go CI's runs.
        if args[0] == "api" and "/w1.yml/" in args[-1] and not added:
            added.append(True)
            gh._by_number(7)["body"] = policy.issue_body(
                {"Go CI": _row(400), "CI": _row(410)}
            )
        return real(args)

    _report(tmp_path, runner)
    # The CI row is kept (its success is older than the stored failure), not
    # erased by a write based on the body read before it appeared.
    assert set(_state_of(gh, 7)) == {"Dev Build", "CI"}
    assert sum("/w2.yml/" in call[-1] for call in gh.calls if call[0] == "api") == 1


# --- #1397: a row refreshed from another workflow's report keeps the mark -------

PY_LICENSE = "Python license and wheel consumers"


def _refresh_report(tmp_path, stored, runs, check):
    """Report Dev Build run 500 while the table holds ``stored`` rows."""
    _write_inventory(tmp_path, "Dev Build", PY_LICENSE)
    gh = _FakeGitHub(issues=[_tracking_issue(stored)], runs=runs)
    assert _report(tmp_path, gh, runner_check=check) == "edit"
    return _state_of(gh, 7)


def test_a_runner_only_run_found_while_refreshing_another_row_is_marked(tmp_path):
    """#1397: run 52286694202 (Python license and wheel consumers) never got a
    runner, and neither rerun-runner-cancels nor the notifier reported it.
    A report of another workflow then replaced the stored row with it, and
    the table showed it as a real failure without the mark."""
    checked = []

    def check(repository, run):
        checked.append((repository, run["id"], run["run_attempt"]))
        return True

    state = _refresh_report(
        tmp_path,
        {PY_LICENSE: _row(400)},
        [_dev_run(450, PY_LICENSE, "failure")],
        check,
    )
    row = state[PY_LICENSE]
    assert (row["run_id"], row["failures"], row.get("no_runner")) == (450, 2, True)
    # Asked once, about that run's latest attempt; not about the reported run,
    # whose mark main() already decided.
    assert checked == [(_load().REPOSITORY, 450, 1)]
    assert "no_runner" not in state["Dev Build"]


def test_a_real_failure_found_while_refreshing_another_row_stays_unmarked(tmp_path):
    state = _refresh_report(
        tmp_path,
        {PY_LICENSE: _row(400)},
        [_dev_run(450, PY_LICENSE, "failure")],
        lambda repository, run: False,
    )
    assert state[PY_LICENSE]["run_id"] == 450
    assert "no_runner" not in state[PY_LICENSE]


def test_a_runner_check_error_while_refreshing_leaves_the_row_unmarked(tmp_path):
    """Same as no_runner_mark on the reported run: a doubt drops the mark,
    it never hides the failure or fails the report."""

    def broken(repository, run):
        raise RuntimeError("HTTP 502")

    state = _refresh_report(
        tmp_path,
        {PY_LICENSE: _row(400)},
        [_dev_run(450, PY_LICENSE, "failure")],
        broken,
    )
    assert state[PY_LICENSE]["run_id"] == 450
    assert "no_runner" not in state[PY_LICENSE]


def test_a_marked_row_keeps_its_mark_when_its_run_is_not_newer(tmp_path):
    checked = []

    def check(repository, run):
        checked.append(run["id"])
        return False

    state = _refresh_report(
        tmp_path,
        {PY_LICENSE: {**_row(400), "no_runner": True}},
        [_dev_run(400, PY_LICENSE, "failure")],
        check,
    )
    assert state[PY_LICENSE]["no_runner"] is True
    assert checked == []


def test_a_marked_row_replaced_by_a_newer_runner_only_run_stays_marked(tmp_path):
    state = _refresh_report(
        tmp_path,
        {PY_LICENSE: {**_row(400), "no_runner": True}},
        [_dev_run(400, PY_LICENSE, "failure", attempt=2)],
        lambda repository, run: True,
    )
    row = state[PY_LICENSE]
    assert (row["run_id"], row["run_attempt"], row["no_runner"]) == (400, 2, True)


def test_a_marked_reported_row_is_kept_while_another_row_is_refreshed(tmp_path):
    state = _refresh_report(
        tmp_path,
        {PY_LICENSE: _row(400)},
        [_dev_run(450, PY_LICENSE, "failure")],
        lambda repository, run: False,
    )
    assert "no_runner" not in state["Dev Build"]
    _write_inventory(tmp_path, "Dev Build", PY_LICENSE)
    gh = _FakeGitHub(
        issues=[_tracking_issue({PY_LICENSE: _row(400)})],
        runs=[_dev_run(450, PY_LICENSE, "failure")],
    )
    _report(tmp_path, gh, no_runner=True, runner_check=lambda repository, run: False)
    state = _state_of(gh, 7)
    assert state["Dev Build"]["no_runner"] is True
    assert "no_runner" not in state[PY_LICENSE]


def test_merge_state_marks_a_refreshed_row_by_the_given_check():
    policy = _load()
    entry = policy.run_entry(_push_run(id=500))
    latest = {
        "Go CI": _dev_run(450, "Go CI", "failure"),
        "CI": _dev_run(460, "CI", "failure"),
    }
    state = policy.merge_state(
        {"Go CI": _row(400), "CI": {**_row(410), "no_runner": True}},
        "Dev Build",
        entry,
        inventory_names={"Dev Build", "Go CI", "CI"},
        latest=latest,
        no_runner=lambda run: run["id"] == 450,
    )
    assert state["Go CI"]["no_runner"] is True
    # A newer real failure replaces a marked row, and the mark goes with it.
    assert state["CI"]["run_id"] == 460
    assert "no_runner" not in state["CI"]
    # Without a check (an older caller), a refreshed row is unmarked as before.
    state = policy.merge_state(
        {"Go CI": _row(400)},
        "Dev Build",
        entry,
        inventory_names={"Dev Build", "Go CI"},
        latest=latest,
    )
    assert "no_runner" not in state["Go CI"]
