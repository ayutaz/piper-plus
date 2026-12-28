"""Unit tests for scripts/check_required_gate.py (M1.1)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_required_gate.py"
FIXTURES = Path(__file__).resolve().parent / "fixtures"
HEAD_SHA = "deadbeef0000000000000000000000000000beef"
MONITORED = (
    "Multi-Runtime RTF Benchmark,Memory regression (per-language),"
    "CodeQL,Parity Hub,PUA Consistency Gate"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("check_required_gate", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def gate():
    return _load_module()


def _run(gate, fixture_name: str, **extra) -> tuple[int, str]:
    argv = [
        "--head-sha", HEAD_SHA,
        "--monitored", MONITORED,
        "--runs-json", str(FIXTURES / fixture_name),
    ]
    for k, v in extra.items():
        argv.append(f"--{k.replace('_', '-')}")
        argv.append(str(v))
    parser = gate.build_parser()
    args = parser.parse_args(argv)
    rc = gate.run(args)
    return rc, ""


def test_all_success_exits_zero(gate, capsys):
    rc, _ = _run(gate, "gh_runs_all_success.json")
    captured = capsys.readouterr()
    assert rc == 0
    assert "All monitored spokes succeeded" in captured.out


def test_single_cancelled_fails_gate(gate, capsys):
    rc, _ = _run(gate, "gh_runs_cancelled.json")
    captured = capsys.readouterr()
    assert rc == 1
    assert "Multi-Runtime RTF Benchmark" in captured.out
    assert "cancelled" in captured.out


def test_cancelled_runner_without_steps_gets_hosted_runner_diagnosis(gate, monkeypatch):
    run = _r(7001, "Build All Platforms", conclusion="failure")
    spokes, _ = gate.pick_latest_per_workflow([run], ["Build All Platforms"], HEAD_SHA)
    bad, _pending = gate.classify(spokes, on_cancelled="fail", on_skipped="fail")

    monkeypatch.setattr(
        gate,
        "gh_get",
        lambda path, token, **_: {
            "total_count": 2,
            "jobs": [
                {"conclusion": "success", "runner_name": "ubuntu", "steps": []},
                {
                    "conclusion": "cancelled",
                    "runner_name": "",
                    "runner_id": 0,
                    "steps": [],
                },
            ],
        },
    )
    diagnosed = gate.diagnose_runner_cancellations("o/r", "token", spokes, bad)
    body = gate.format_diagnostic(
        HEAD_SHA, [], bad, spokes, runner_unavailable=diagnosed
    )
    verdict = gate._verdict(body, 1, ["Build All Platforms"], [], diagnosed)

    assert diagnosed == ["Build All Platforms"]
    assert "Runner was not acquired" in body
    assert "Hosted runner" not in body
    # An external macOS runner that is offline leaves the same trace, and
    # rerun-runner-cancels.yml re-runs only GitHub's own runner cancels.
    assert "external macOS runner" in body
    assert "runner not acquired" in body
    assert "runner unavailable" in verdict.description


def test_cancelled_job_that_started_is_left_as_generic_failure(gate, monkeypatch):
    run = _r(7002, "Build All Platforms", conclusion="cancelled")
    spokes, _ = gate.pick_latest_per_workflow([run], ["Build All Platforms"], HEAD_SHA)
    bad, _pending = gate.classify(spokes, on_cancelled="fail", on_skipped="fail")

    monkeypatch.setattr(
        gate,
        "gh_get",
        lambda path, token, **_: {
            "total_count": 1,
            "jobs": [
                {
                    "conclusion": "cancelled",
                    "runner_name": "macos-15",
                    "steps": [{"name": "Set up job", "conclusion": "success"}],
                }
            ],
        },
    )
    diagnosed = gate.diagnose_runner_cancellations("o/r", "token", spokes, bad)
    body = gate.format_diagnostic(
        HEAD_SHA, [], bad, spokes, runner_unavailable=diagnosed
    )

    assert diagnosed == []
    assert "hosted runner was acquired" not in body
    assert "Non-success spokes" in body


def test_cancelled_job_api_failure_stays_generic(gate, monkeypatch):
    run = _r(7003, "Build All Platforms", conclusion="cancelled")
    spokes, _ = gate.pick_latest_per_workflow([run], ["Build All Platforms"], HEAD_SHA)
    bad, _pending = gate.classify(spokes, on_cancelled="fail", on_skipped="fail")

    def fail_get(path, token, **_):
        raise RuntimeError("temporary API failure")

    monkeypatch.setattr(gate, "gh_get", fail_get)
    assert gate.diagnose_runner_cancellations("o/r", "token", spokes, bad) == []


def test_summary_failure_after_runner_cancellation_stays_generic(gate, monkeypatch):
    run = _r(7004, "Build All Platforms", conclusion="failure")
    spokes, _ = gate.pick_latest_per_workflow([run], ["Build All Platforms"], HEAD_SHA)
    bad, _pending = gate.classify(spokes, on_cancelled="fail", on_skipped="fail")

    monkeypatch.setattr(
        gate,
        "gh_get",
        lambda path, token, **_: {
            "total_count": 2,
            "jobs": [
                {
                    "conclusion": "cancelled",
                    "runner_name": "",
                    "runner_id": 0,
                    "steps": [],
                },
                {
                    "conclusion": "failure",
                    "runner_name": "ubuntu-24.04",
                    "runner_id": 42,
                    "steps": [{"name": "Check build results", "conclusion": "failure"}],
                },
            ],
        },
    )
    diagnosed = gate.diagnose_runner_cancellations("o/r", "token", spokes, bad)
    assert diagnosed == []


def test_single_skipped_fails_gate(gate, capsys):
    rc, _ = _run(gate, "gh_runs_skipped.json")
    captured = capsys.readouterr()
    assert rc == 1
    assert "CodeQL" in captured.out
    assert "skipped" in captured.out


def test_single_failure_fails_gate(gate, capsys):
    rc, _ = _run(gate, "gh_runs_failure.json")
    captured = capsys.readouterr()
    assert rc == 1
    assert "Memory regression (per-language)" in captured.out
    assert "failure" in captured.out


def test_supersede_returns_zero_with_deferred_message(gate, capsys):
    rc, _ = _run(
        gate,
        "gh_runs_supersede.json",
        latest_sha_for_supersede="cafebabe0000000000000000000000000000babe",
    )
    captured = capsys.readouterr()
    assert rc == 0
    assert "deferred" in captured.out.lower()
    assert "cafebab" in captured.out


def test_head_sha_mismatch_is_missing(gate, capsys):
    """Runs whose head_sha differs from the requested SHA must not satisfy
    the spoke — even if the workflow name matches."""
    rc, _ = _run(gate, "gh_runs_head_sha_mismatch.json")
    captured = capsys.readouterr()
    assert rc == 1
    # Multi-Runtime RTF Benchmark exists in fixture but at the wrong head_sha,
    # so it must be reported as missing rather than as a success.
    assert "Multi-Runtime RTF Benchmark" in captured.out
    assert "Missing spokes" in captured.out


def test_on_cancelled_ignore_lets_cancelled_pass(gate, capsys):
    rc, _ = _run(gate, "gh_runs_cancelled.json", on_cancelled="ignore")
    captured = capsys.readouterr()
    assert rc == 0
    assert "All monitored spokes succeeded" in captured.out


def test_on_skipped_ignore_lets_skipped_pass(gate, capsys):
    rc, _ = _run(gate, "gh_runs_skipped.json", on_skipped="ignore")
    captured = capsys.readouterr()
    assert rc == 0


def test_diagnostic_contains_sticky_marker(gate, capsys):
    _run(gate, "gh_runs_cancelled.json")
    captured = capsys.readouterr()
    assert gate.STICKY_MARKER in captured.out


def test_invalid_circleci_route_fails_all_workflows_gate(gate, tmp_path, capsys):
    report = tmp_path / "circleci-route.json"
    report.write_text(
        json.dumps(
            {
                "head_sha": HEAD_SHA,
                "state": "invalid",
                "reason": "receipt missing",
            }
        ),
        encoding="utf-8",
    )
    args = gate.build_parser().parse_args(
        [
            "--head-sha",
            HEAD_SHA,
            "--all-workflows",
            "--runs-json",
            str(FIXTURES / "gh_runs_all_success.json"),
            "--circleci-route-report",
            str(report),
        ]
    )
    assert gate.run(args) == 1
    assert "receipt missing" in capsys.readouterr().out


def test_unenrolled_circleci_route_keeps_all_workflows_gate_green(gate, tmp_path):
    report = tmp_path / "circleci-route.json"
    report.write_text(
        json.dumps({"head_sha": HEAD_SHA, "state": "not_enrolled"}),
        encoding="utf-8",
    )
    args = gate.build_parser().parse_args(
        [
            "--head-sha",
            HEAD_SHA,
            "--all-workflows",
            "--runs-json",
            str(FIXTURES / "gh_runs_all_success.json"),
            "--circleci-route-report",
            str(report),
        ]
    )
    assert gate.run(args) == 0


def test_pending_circleci_route_defers_all_workflows_gate(gate, tmp_path, capsys):
    report = tmp_path / "circleci-route.json"
    report.write_text(
        json.dumps(
            {
                "head_sha": HEAD_SHA,
                "state": "pending",
                "reason": "workflow jobs are still visible as pending",
            }
        ),
        encoding="utf-8",
    )
    args = gate.build_parser().parse_args(
        [
            "--head-sha",
            HEAD_SHA,
            "--all-workflows",
            "--runs-json",
            str(FIXTURES / "gh_runs_all_success.json"),
            "--circleci-route-report",
            str(report),
        ]
    )
    assert gate.run(args) == 0
    assert "deferred" in capsys.readouterr().out.lower()


def test_neutral_conclusion_treated_as_success(gate, tmp_path):
    """``neutral`` is a deliberate non-failure; the gateway must not flag it
    as fail-open."""
    payload = {
        "workflow_runs": [
            {
                "id": 7001, "name": "Parity Hub", "head_sha": HEAD_SHA,
                "status": "completed", "conclusion": "neutral", "run_number": 1,
                "html_url": "https://example/7001",
            },
        ]
    }
    runs_file = tmp_path / "runs.json"
    runs_file.write_text(json.dumps(payload))
    args = gate.build_parser().parse_args([
        "--head-sha", HEAD_SHA,
        "--monitored", "Parity Hub",
        "--runs-json", str(runs_file),
    ])
    rc = gate.run(args)
    assert rc == 0


def test_picks_most_recent_run_per_workflow(gate, tmp_path):
    payload = {
        "workflow_runs": [
            {
                "id": 1, "name": "Parity Hub", "head_sha": HEAD_SHA,
                "status": "completed", "conclusion": "cancelled", "run_number": 1,
                "html_url": "https://example/1",
            },
            {
                "id": 2, "name": "Parity Hub", "head_sha": HEAD_SHA,
                "status": "completed", "conclusion": "success", "run_number": 2,
                "html_url": "https://example/2",
            },
        ]
    }
    runs_file = tmp_path / "runs.json"
    runs_file.write_text(json.dumps(payload))
    args = gate.build_parser().parse_args([
        "--head-sha", HEAD_SHA,
        "--monitored", "Parity Hub",
        "--runs-json", str(runs_file),
    ])
    rc = gate.run(args)
    assert rc == 0


def test_paths_filtered_missing_is_exempt(gate, tmp_path, capsys):
    """A workflow listed in --paths-filtered that didn't queue (missing) must
    exit 0 and be rendered in the 'Paths-filtered spokes' informational
    section, not as a Missing-spokes failure."""
    payload = {
        "workflow_runs": [
            {
                "id": 1, "name": "Parity Hub", "head_sha": HEAD_SHA,
                "status": "completed", "conclusion": "success", "run_number": 1,
                "html_url": "https://example/1",
            },
        ]
    }
    runs_file = tmp_path / "runs.json"
    runs_file.write_text(json.dumps(payload))
    args = gate.build_parser().parse_args([
        "--head-sha", HEAD_SHA,
        "--monitored", "Parity Hub,PUA Consistency Gate",
        "--paths-filtered", "PUA Consistency Gate",
        "--runs-json", str(runs_file),
    ])
    rc = gate.run(args)
    captured = capsys.readouterr()
    assert rc == 0
    assert "Paths-filtered spokes" in captured.out
    assert "PUA Consistency Gate" in captured.out
    assert "Missing spokes" not in captured.out
    # The unqualified "All monitored spokes succeeded." line would contradict
    # the Paths-filtered section above (Copilot review on PR #587). Use the
    # qualified phrasing instead.
    assert "All monitored spokes succeeded." not in captured.out
    assert "All eligible spokes succeeded" in captured.out


def test_paths_filtered_workflow_still_fails_when_run_cancelled(gate, tmp_path, capsys):
    """The paths-filter exemption only covers the missing-from-runs case. If
    the workflow DID queue and was cancelled, the gate must still fail."""
    payload = {
        "workflow_runs": [
            {
                "id": 1, "name": "PUA Consistency Gate", "head_sha": HEAD_SHA,
                "status": "completed", "conclusion": "cancelled", "run_number": 1,
                "html_url": "https://example/1",
            },
        ]
    }
    runs_file = tmp_path / "runs.json"
    runs_file.write_text(json.dumps(payload))
    args = gate.build_parser().parse_args([
        "--head-sha", HEAD_SHA,
        "--monitored", "PUA Consistency Gate",
        "--paths-filtered", "PUA Consistency Gate",
        "--runs-json", str(runs_file),
    ])
    rc = gate.run(args)
    captured = capsys.readouterr()
    assert rc == 1
    assert "PUA Consistency Gate" in captured.out
    assert "cancelled" in captured.out


def test_unfiltered_missing_workflow_still_fails(gate, tmp_path, capsys):
    """Regression guard: a missing workflow NOT named in --paths-filtered
    must still fail the gate (the historical behavior)."""
    payload = {
        "workflow_runs": [
            {
                "id": 1, "name": "Parity Hub", "head_sha": HEAD_SHA,
                "status": "completed", "conclusion": "success", "run_number": 1,
                "html_url": "https://example/1",
            },
        ]
    }
    runs_file = tmp_path / "runs.json"
    runs_file.write_text(json.dumps(payload))
    args = gate.build_parser().parse_args([
        "--head-sha", HEAD_SHA,
        "--monitored", "Parity Hub,CodeQL",
        "--paths-filtered", "PUA Consistency Gate",
        "--runs-json", str(runs_file),
    ])
    rc = gate.run(args)
    captured = capsys.readouterr()
    assert rc == 1
    assert "Missing spokes" in captured.out
    assert "CodeQL" in captured.out


# ---------------------------------------------------------------------------
# Spoke still running == deferred, not failed.
#
# The gate is triggered by `workflow_run: completed` on each monitored spoke,
# so every firing but the last one observes a spoke that has not finished.
# Failing on that made 38 of the 60 runs preceding this fix red while the
# final (authoritative) firing was green — noise that hides real failures.
# ---------------------------------------------------------------------------


def test_pending_spoke_defers_instead_of_failing(gate, capsys):
    rc, _ = _run(gate, "gh_runs_pending.json")
    captured = capsys.readouterr()
    assert rc == 0
    assert "deferred — spokes still running" in captured.out
    assert "Spokes still running" in captured.out
    assert "Multi-Runtime RTF Benchmark" in captured.out
    # The unqualified success line must not appear — not every spoke is done.
    assert "All monitored spokes succeeded" not in captured.out


def test_pending_does_not_mask_a_real_failure(gate, capsys):
    rc, _ = _run(gate, "gh_runs_pending_with_failure.json")
    captured = capsys.readouterr()
    assert rc == 1
    assert "deferred" not in captured.out
    assert "Non-success spokes" in captured.out
    assert "CodeQL" in captured.out
    # The still-running spoke is still reported, just not as a failure.
    assert "Spokes still running" in captured.out


def test_classify_returns_pending_separately(gate):
    runs = json.loads((FIXTURES / "gh_runs_pending.json").read_text())["workflow_runs"]
    monitored = gate.parse_monitored(MONITORED)
    spokes, _missing = gate.pick_latest_per_workflow(runs, monitored, HEAD_SHA)
    bad, pending = gate.classify(spokes, on_cancelled="fail", on_skipped="fail")
    assert bad == []
    assert [name for name, _ in pending] == ["Multi-Runtime RTF Benchmark"]


# ---------------------------------------------------------------------------
# --all-workflows: wait for EVERY workflow run at head_sha and report the
# verdict as a commit status.
#
# The spoke list above covered 5 of the ~90 workflows a PR can trigger, and the
# authoritative (workflow_run) verdict never reached the PR: workflow_run runs
# are recorded against dev, so the final evaluation was only a sticky comment
# while the PR's own check was a pull_request firing that always deferred.
# These tests pin the replacement: every run for the PR head counts, and the
# verdict is a commit status on that head, which a ruleset can require.
# ---------------------------------------------------------------------------

GATE_NAME = "Required Status Check Gate"


def _check_suite_fixture(head_sha=HEAD_SHA, *, details_repo="o/r", event="pull_request"):
    return {
        "suite": {
            "id": 900,
            "head_sha": head_sha,
            "status": "queued",
            "conclusion": None,
            "app": {"id": 15368, "slug": "github-actions"},
        },
        "run": {
            "id": 123,
            "name": "python-tests",
            "run_number": 7,
            "check_suite_id": 900,
            "head_sha": head_sha,
            "event": event,
            "status": "queued",
            "conclusion": None,
            "pull_requests": [{"number": 1146}],
            "repository": "o/r",
            "html_url": "https://github.com/o/r/actions/runs/123",
        },
        "pr": {
            "number": 1146,
            "state": "open",
            "base": {"ref": "dev", "sha": "b" * 40, "repo": {"full_name": "o/r"}},
            "head": {"sha": head_sha, "repo": {"full_name": "o/r"}},
        },
        "check_runs": [
            {
                "id": 1,
                "name": "python-tests (ubuntu-latest, 3.13)",
                "status": "completed",
                "conclusion": "success",
                "head_sha": head_sha,
                "check_suite": {"id": 900},
                "app": {"id": 15368, "slug": "github-actions"},
                "details_url": f"https://github.com/{details_repo}/actions/runs/123/job/1",
            },
            {
                "id": 2,
                "name": "python-tests (macos-latest, 3.13)",
                "status": "queued",
                "conclusion": None,
                "head_sha": head_sha,
                "check_suite": {"id": 900},
                "app": {"id": 15368, "slug": "github-actions"},
                "details_url": f"https://github.com/{details_repo}/actions/runs/123/job/2",
            },
        ],
    }


def _fake_check_suite_api(gate, monkeypatch, fixture):
    def fake_get(path, _token, **_kwargs):
        if "/check-suites?" in path:
            return {"total_count": 1, "check_suites": [fixture["suite"]]}
        if "/check-suites/900/check-runs?" in path:
            return {"total_count": 2, "check_runs": fixture["check_runs"]}
        if path == "/repos/o/r/actions/runs/123":
            return fixture["run"]
        if path == "/repos/o/r/pulls/1146":
            return fixture["pr"]
        raise AssertionError(path)

    monkeypatch.setattr(gate, "gh_get", fake_get)


def test_unmatched_actions_suite_with_queued_job_is_pending(gate, monkeypatch):
    fixture = _check_suite_fixture()
    _fake_check_suite_api(gate, monkeypatch, fixture)
    recovered, bad, pending = gate.supplement_unmatched_check_suites(
        "o/r", HEAD_SHA, [{"check_suite_id": 1}], "token"
    )
    assert [run.name for run in recovered] == ["python-tests"]
    assert recovered[0].status == "queued"
    assert bad == []
    assert pending == [("python-tests", "check-suite has queued or in-progress check-runs")]


def test_unmatched_actions_suite_all_success_is_recovered(gate, monkeypatch):
    fixture = _check_suite_fixture()
    fixture["suite"]["status"] = "completed"
    fixture["run"]["status"] = "completed"
    fixture["run"]["conclusion"] = "success"
    for check_run in fixture["check_runs"]:
        check_run["status"] = "completed"
        check_run["conclusion"] = "success"
    _fake_check_suite_api(gate, monkeypatch, fixture)
    recovered, bad, pending = gate.supplement_unmatched_check_suites(
        "o/r", HEAD_SHA, [{"check_suite_id": 1}], "token"
    )
    assert [run.name for run in recovered] == ["python-tests"]
    assert bad == []
    assert pending == []


def test_incomplete_direct_run_never_synthesizes_success(gate, monkeypatch):
    fixture = _check_suite_fixture()
    fixture["suite"]["status"] = "completed"
    for check_run in fixture["check_runs"]:
        check_run["status"] = "completed"
        check_run["conclusion"] = "success"
    _fake_check_suite_api(gate, monkeypatch, fixture)
    recovered, bad, pending = gate.supplement_unmatched_check_suites(
        "o/r", HEAD_SHA, [{"check_suite_id": 1}], "token"
    )
    assert [run.name for run in recovered] == ["python-tests"]
    assert bad == []
    assert pending == [("python-tests", "direct Actions run is not completed successfully")]


def test_unmatched_suite_fork_or_push_evidence_fails_closed(gate, monkeypatch):
    fixture = _check_suite_fixture(event="push")
    _fake_check_suite_api(gate, monkeypatch, fixture)
    recovered, bad, pending = gate.supplement_unmatched_check_suites(
        "o/r", HEAD_SHA, [{"check_suite_id": 1}], "token"
    )
    assert recovered == []
    assert bad == []
    assert pending == []


def test_missing_or_malformed_event_is_pending_not_non_pr(gate, monkeypatch):
    for event in (None, ""):
        fixture = _check_suite_fixture()
        fixture["run"]["event"] = event
        _fake_check_suite_api(gate, monkeypatch, fixture)
        recovered, bad, pending = gate.supplement_unmatched_check_suites(
            "o/r", HEAD_SHA, [{"check_suite_id": 1}], "token"
        )
        assert recovered == []
        assert bad == []
        assert pending and pending[0][0] == "unmatched-check-suite:900"


def test_untrusted_actions_app_identity_is_pending(gate, monkeypatch):
    fixture = _check_suite_fixture()
    fixture["suite"]["app"]["id"] = 999
    _fake_check_suite_api(gate, monkeypatch, fixture)
    recovered, bad, pending = gate.supplement_unmatched_check_suites(
        "o/r", HEAD_SHA, [{"check_suite_id": 1}], "token"
    )
    assert recovered == []
    assert bad == []
    assert pending == [("unmatched-check-suite:900", "untrusted GitHub Actions app identity")]


def test_same_repo_actions_run_can_validate_a_fork_pr(gate, monkeypatch):
    fixture = _check_suite_fixture()
    fixture["suite"]["status"] = "completed"
    fixture["run"]["status"] = "completed"
    fixture["run"]["conclusion"] = "success"
    fixture["pr"]["head"]["repo"]["full_name"] = "contributor/piper-plus"
    for check_run in fixture["check_runs"]:
        check_run["status"] = "completed"
        check_run["conclusion"] = "success"
    _fake_check_suite_api(gate, monkeypatch, fixture)
    recovered, bad, pending = gate.supplement_unmatched_check_suites(
        "o/r", HEAD_SHA, [{"check_suite_id": 1}], "token"
    )
    assert [run.name for run in recovered] == ["python-tests"]
    assert bad == []
    assert pending == []


def _r(run_id, name, *, status="completed", conclusion="success", event="pull_request",
       sha=HEAD_SHA, run_number=1):
    return {
        "id": run_id, "name": name, "head_sha": sha, "status": status,
        "conclusion": conclusion if status == "completed" else None,
        "event": event, "run_number": run_number,
        "html_url": f"https://example/{run_id}",
    }


def _all_mode(gate, tmp_path, runs, *extra):
    runs_file = tmp_path / "runs.json"
    runs_file.write_text(json.dumps({"workflow_runs": runs}))
    argv = [
        "--head-sha", HEAD_SHA,
        "--all-workflows",
        "--event", "pull_request",
        "--exclude", GATE_NAME,
        "--require-present", "CI",
        "--runs-json", str(runs_file),
        *extra,
    ]
    args = gate.build_parser().parse_args(argv)
    return gate.evaluate(args)


def test_all_workflows_success_when_every_run_succeeded(gate, tmp_path):
    verdict = _all_mode(gate, tmp_path, [
        _r(1, "CI"), _r(2, "Go CI"), _r(3, "PR Title Check"),
    ])
    assert verdict.state == "success"
    assert verdict.exit_code == 0
    assert "3" in verdict.description


def test_all_workflows_failure_names_the_failed_workflow(gate, tmp_path):
    verdict = _all_mode(gate, tmp_path, [
        _r(1, "CI"), _r(2, "Go CI", conclusion="failure"), _r(3, "Kotlin G2P CI"),
    ])
    assert verdict.state == "failure"
    assert verdict.exit_code == 1
    assert "Go CI" in verdict.description


def test_all_workflows_failure_is_reported_while_others_still_run(gate, tmp_path):
    verdict = _all_mode(gate, tmp_path, [
        _r(1, "CI", status="in_progress"), _r(2, "Go CI", conclusion="timed_out"),
    ])
    assert verdict.state == "failure"


def test_all_workflows_pending_while_any_run_is_unfinished(gate, tmp_path):
    verdict = _all_mode(gate, tmp_path, [
        _r(1, "CI"), _r(2, "Build All Platforms", status="queued"),
    ])
    assert verdict.state == "pending"
    assert verdict.exit_code == 0
    assert "Build All Platforms" in verdict.body


def test_all_workflows_cancelled_run_fails(gate, tmp_path):
    verdict = _all_mode(gate, tmp_path, [_r(1, "CI"), _r(2, "Go CI", conclusion="cancelled")])
    assert verdict.state == "failure"


def test_all_workflows_skipped_and_neutral_runs_pass(gate, tmp_path):
    """A run whose jobs were all skipped by `if:` is intentional, and
    `neutral` is a deliberate non-failure."""
    verdict = _all_mode(gate, tmp_path, [
        _r(1, "CI"), _r(2, "Release Kotlin G2P (Maven Central)", conclusion="skipped"),
        _r(3, "Parity Hub", conclusion="neutral"),
    ])
    assert verdict.state == "success"


def test_all_workflows_startup_failure_fails(gate, tmp_path):
    """An invalid workflow file still creates a run, concluded startup_failure."""
    verdict = _all_mode(gate, tmp_path, [_r(1, "CI"), _r(2, "Go CI", conclusion="startup_failure")])
    assert verdict.state == "failure"


def test_all_workflows_ignores_the_gate_itself_and_other_events(gate, tmp_path):
    verdict = _all_mode(gate, tmp_path, [
        _r(1, "CI"),
        _r(2, GATE_NAME, status="in_progress"),
        _r(3, "CodeQL", conclusion="failure", event="schedule"),
        _r(4, "Go CI", conclusion="failure", sha="0" * 40),
    ])
    assert verdict.state == "success"


def test_all_workflows_uses_the_latest_attempt_per_workflow(gate, tmp_path):
    verdict = _all_mode(gate, tmp_path, [
        _r(1, "CI"),
        _r(2, "Go CI", conclusion="failure", run_number=7),
        _r(3, "Go CI", conclusion="success", run_number=8),
    ])
    assert verdict.state == "success"


def test_all_workflows_stays_pending_until_the_anchor_run_exists(gate, tmp_path):
    """Runs are created a moment after the push. A firing that sees only the
    fast workflows must not call the head green before CI's run exists."""
    verdict = _all_mode(gate, tmp_path, [_r(2, "PR Title Check")])
    assert verdict.state == "pending"
    assert "CI" in verdict.body


def test_all_workflows_does_not_require_monitored(gate):
    args = gate.build_parser().parse_args(["--head-sha", HEAD_SHA, "--all-workflows"])
    assert args.all_workflows is True


def _completed_suite_fixture(*, run_conclusion, check_conclusions, run_number=7):
    fixture = _check_suite_fixture()
    fixture["suite"]["status"] = "completed"
    fixture["run"]["status"] = "completed"
    fixture["run"]["conclusion"] = run_conclusion
    fixture["run"]["run_number"] = run_number
    for check_run, conclusion in zip(fixture["check_runs"], check_conclusions, strict=True):
        check_run["status"] = "completed"
        check_run["conclusion"] = conclusion
    return fixture


def _live_all_mode(gate, monkeypatch, runs, fixture, *extra):
    """Evaluate --all-workflows through the live supplement path (no --runs-json)."""
    _fake_check_suite_api(gate, monkeypatch, fixture)
    monkeypatch.setattr(gate, "fetch_jobs_for_run", lambda *_args, **_kwargs: None)
    argv = [
        "--head-sha", HEAD_SHA,
        "--repo", "o/r",
        "--all-workflows",
        "--event", "pull_request",
        "--exclude", GATE_NAME,
        "--require-present", "CI",
        "--on-cancelled", "fail",
        *extra,
    ]
    args = gate.build_parser().parse_args(argv)
    assert args.runs_json is None
    return gate._evaluate_all_workflows(args, runs, repo="o/r", token="token")


def test_supplement_skipped_suite_passes_even_with_on_skipped_fail(gate, monkeypatch):
    # The production gate runs with the default --on-skipped fail, but a
    # workflow whose jobs were all skipped by `if:` is intentional in
    # all-workflows mode; the supplement path must agree with classify().
    fixture = _completed_suite_fixture(
        run_conclusion="skipped", check_conclusions=("skipped", "skipped")
    )
    verdict = _live_all_mode(gate, monkeypatch, [_r(1, "CI")], fixture, "--on-skipped", "fail")
    assert verdict.state == "success", verdict.body
    assert verdict.exit_code == 0


def test_supplement_partially_skipped_suite_passes(gate, monkeypatch):
    fixture = _completed_suite_fixture(
        run_conclusion="success", check_conclusions=("success", "skipped")
    )
    verdict = _live_all_mode(gate, monkeypatch, [_r(1, "CI")], fixture)
    assert verdict.state == "success", verdict.body


def test_supplement_neutral_direct_run_is_not_a_failure(gate, monkeypatch):
    fixture = _completed_suite_fixture(
        run_conclusion="neutral", check_conclusions=("success", "neutral")
    )
    verdict = _live_all_mode(gate, monkeypatch, [_r(1, "CI")], fixture)
    assert verdict.state == "success", verdict.body


def test_supplement_older_cancelled_run_is_superseded_by_newer_listed_run(gate, monkeypatch):
    # Suite 900 (run_number 7, cancelled) is missing from actions/runs, while
    # the newer run_number 8 of the same workflow is listed and succeeded.
    fixture = _completed_suite_fixture(
        run_conclusion="cancelled", check_conclusions=("success", "cancelled")
    )
    runs = [_r(1, "CI"), _r(2, "python-tests", run_number=8)]
    verdict = _live_all_mode(gate, monkeypatch, runs, fixture)
    assert verdict.state == "success", verdict.body
    assert verdict.exit_code == 0


def test_supplement_older_queued_run_does_not_hold_the_gate_pending(gate, monkeypatch):
    fixture = _check_suite_fixture()  # run_number 7, queued check-run
    runs = [_r(1, "CI"), _r(2, "python-tests", run_number=8)]
    verdict = _live_all_mode(gate, monkeypatch, runs, fixture)
    assert verdict.state == "success", verdict.body


def test_supplement_newer_cancelled_run_still_fails(gate, monkeypatch):
    fixture = _completed_suite_fixture(
        run_conclusion="cancelled", check_conclusions=("success", "cancelled"), run_number=9
    )
    runs = [_r(1, "CI"), _r(2, "python-tests", run_number=8)]
    verdict = _live_all_mode(gate, monkeypatch, runs, fixture)
    assert verdict.state == "failure"
    assert verdict.exit_code == 1
    assert "python-tests" in verdict.description


def test_supplement_drops_stale_evidence_only_for_the_older_run(gate, monkeypatch):
    fixture = _completed_suite_fixture(
        run_conclusion="cancelled", check_conclusions=("success", "cancelled")
    )
    _fake_check_suite_api(gate, monkeypatch, fixture)
    listed = gate.SpokeRun(
        name="python-tests", conclusion="success", status="completed",
        head_sha=HEAD_SHA, html_url="", run_id=2, run_number=8,
    )
    recovered, bad, pending = gate.supplement_unmatched_check_suites(
        "o/r", HEAD_SHA, [{"check_suite_id": 1}], "token",
        existing_spokes={"python-tests": listed},
    )
    assert (recovered, bad, pending) == ([], [], [])

    recovered, bad, pending = gate.supplement_unmatched_check_suites(
        "o/r", HEAD_SHA, [{"check_suite_id": 1}], "token"
    )
    assert [run.run_number for run in recovered] == [7]
    assert bad == [("python-tests", "check-suite has non-success check-runs")]


def test_supplement_invalid_run_number_is_pending_not_dropped(gate, monkeypatch):
    for run_number in (None, 0, True, "7"):
        fixture = _completed_suite_fixture(
            run_conclusion="cancelled", check_conclusions=("success", "cancelled")
        )
        fixture["run"]["run_number"] = run_number
        _fake_check_suite_api(gate, monkeypatch, fixture)
        recovered, bad, pending = gate.supplement_unmatched_check_suites(
            "o/r", HEAD_SHA, [{"check_suite_id": 1}], "token"
        )
        assert recovered == []
        assert bad == []
        assert pending == [
            ("unmatched-check-suite:900", "direct Actions run number is missing or invalid")
        ]


def test_supplement_fork_pr_run_without_pull_requests_stays_pending(gate, monkeypatch):
    # GitHub leaves `pull_requests` empty on runs triggered from a fork, so
    # the run cannot be bound to the current PR: pending, never success.
    fixture = _completed_suite_fixture(
        run_conclusion="success", check_conclusions=("success", "success")
    )
    fixture["run"]["pull_requests"] = []
    fixture["pr"]["head"]["repo"]["full_name"] = "contributor/piper-plus"
    _fake_check_suite_api(gate, monkeypatch, fixture)
    recovered, bad, pending = gate.supplement_unmatched_check_suites(
        "o/r", HEAD_SHA, [{"check_suite_id": 1}], "token"
    )
    assert recovered == []
    assert bad == []
    assert pending == [
        ("unmatched-check-suite:900", "run has missing or ambiguous pull_request association")
    ]
    verdict = _live_all_mode(gate, monkeypatch, [_r(1, "CI")], fixture)
    assert verdict.state == "pending"
    assert verdict.exit_code == 0


def test_fetch_runs_for_sha_follows_every_page(gate, monkeypatch):
    pages = {
        "1": {"total_count": 150, "workflow_runs": [{"id": i} for i in range(100)]},
        "2": {"total_count": 150, "workflow_runs": [{"id": i} for i in range(100, 150)]},
    }
    seen = []

    def fake_get(path, token, **_):
        page = path.split("page=")[-1].split("&")[0]
        seen.append(page)
        return pages[page]

    monkeypatch.setattr(gate, "gh_get", fake_get)
    runs = gate.fetch_runs_for_sha("o/r", HEAD_SHA, "t")
    assert len(runs) == 150
    assert seen == ["1", "2"]


def test_fetch_check_suites_follows_every_page(gate, monkeypatch):
    pages = {
        "1": {"total_count": 150, "check_suites": [{"id": i, "head_sha": HEAD_SHA} for i in range(1, 101)]},
        "2": {"total_count": 150, "check_suites": [{"id": i, "head_sha": HEAD_SHA} for i in range(101, 151)]},
    }
    seen = []

    def fake_get(path, token, **_):
        page = path.split("page=")[-1].split("&")[0]
        seen.append(page)
        return pages[page]

    monkeypatch.setattr(gate, "gh_get", fake_get)
    suites = gate.fetch_check_suites_for_sha("o/r", HEAD_SHA, "t")
    assert len(suites) == 150
    assert seen == ["1", "2"]


def test_collection_requires_stable_complete_metadata(gate, monkeypatch):
    def fake_get(path, token, **_):
        page = path.split("page=")[-1].split("&")[0]
        if page == "1":
            return {"total_count": 150, "check_suites": [{"id": 1, "head_sha": HEAD_SHA}] * 100}
        return {"total_count": 151, "check_suites": [{"id": i, "head_sha": HEAD_SHA} for i in range(101, 151)]}

    monkeypatch.setattr(gate, "gh_get", fake_get)
    with pytest.raises(ValueError, match="total_count changed|duplicate"):
        gate.fetch_check_suites_for_sha("o/r", HEAD_SHA, "t")


def test_collection_rejects_missing_key_malformed_item_and_incomplete_page(
    gate, monkeypatch
):
    cases = [
        {"total_count": 1},
        {"total_count": 1, "check_suites": [None]},
        {"total_count": 2, "check_suites": [{"id": 1, "head_sha": HEAD_SHA}]},
    ]
    for payload in cases:
        monkeypatch.setattr(gate, "gh_get", lambda *args, payload=payload, **kwargs: payload)
        with pytest.raises(ValueError):
            gate.fetch_check_suites_for_sha("o/r", HEAD_SHA, "t")


def test_check_suite_wrong_head_is_not_filtered_as_absent(gate, monkeypatch):
    payload = {
        "total_count": 1,
        "check_suites": [{"id": 1, "head_sha": "0" * 40}],
    }
    monkeypatch.setattr(gate, "gh_get", lambda *args, **kwargs: payload)
    with pytest.raises(ValueError, match="wrong or missing head"):
        gate.fetch_check_suites_for_sha("o/r", HEAD_SHA, "t")


def test_empty_check_suite_collection_is_pending_when_runs_have_suite_ids(gate, monkeypatch):
    monkeypatch.setattr(
        gate,
        "gh_get",
        lambda path, _token, **_kwargs: {"total_count": 0, "check_suites": []},
    )
    _synthetic, bad, pending = gate.supplement_unmatched_check_suites(
        "o/r", HEAD_SHA, [{"check_suite_id": 1}], "token"
    )
    assert bad == []
    assert pending == [("check-suites", "empty despite observed workflow suite IDs")]


def test_status_payload_carries_state_context_and_target(gate, tmp_path, monkeypatch):
    posted = {}

    def fake_post(repo, sha, payload, token):
        posted.update(repo=repo, sha=sha, **payload)

    monkeypatch.setattr(gate, "post_commit_status", fake_post)
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    runs_file = tmp_path / "runs.json"
    runs_file.write_text(json.dumps({"workflow_runs": [_r(1, "CI", conclusion="failure")]}))
    args = gate.build_parser().parse_args([
        "--head-sha", HEAD_SHA, "--repo", "o/r", "--all-workflows",
        "--require-present", "CI", "--runs-json", str(runs_file),
        "--status-context", "all-workflows", "--target-url", "https://example/run",
    ])
    rc = gate.run(args)
    assert rc == 1
    assert posted["sha"] == HEAD_SHA
    assert posted["state"] == "failure"
    assert posted["context"] == "all-workflows"
    assert posted["target_url"] == "https://example/run"
    assert len(posted["description"]) <= 140


# --- Issue #1100: runner-less cancels are counted, never turned green ----------


def _runner_cancel_jobs(path, token, **_):
    return {
        "total_count": 1,
        "jobs": [
            {
                "conclusion": "cancelled",
                "runner_name": "",
                "runner_id": 0,
                "steps": [],
            }
        ],
    }


def test_runner_cancel_note_survives_description_truncation(gate):
    names = [f"Very Long Workflow Name Number {i}" for i in range(8)]
    description = gate._summarise("failure", 10, names, runner_unavailable=names[:2])
    assert len(description) <= gate.STATUS_DESCRIPTION_MAX
    assert description.startswith("8 failed (2 runner unavailable, rerun needed): ")


def test_description_without_runner_cancel_is_unchanged(gate):
    assert gate._summarise("failure", 3, ["CI", "Go CI"]) == "2 failed: CI, Go CI"


def test_runner_cancel_keeps_the_verdict_failed(gate, monkeypatch):
    run = _r(7101, "python-tests", conclusion="failure")
    spokes, _ = gate.pick_latest_per_workflow([run], ["python-tests"], HEAD_SHA)
    bad, pending = gate.classify(spokes, on_cancelled="fail", on_skipped="fail")
    monkeypatch.setattr(gate, "gh_get", _runner_cancel_jobs)
    diagnosed = gate.diagnose_runner_cancellations("o/r", "token", spokes, bad)
    body = gate.format_diagnostic(HEAD_SHA, [], bad, spokes, runner_unavailable=diagnosed)
    verdict = gate._verdict(body, 1, [n for n, _ in bad], pending, diagnosed)

    assert diagnosed == ["python-tests"]
    assert verdict.state == "failure"
    assert verdict.exit_code == 1
    assert "1 runner unavailable, rerun needed" in verdict.description
    assert "no automatic retry" not in body
    assert "rerun-runner-cancels.yml" in body
    assert "Runner was not acquired (1 workflow)" in body
