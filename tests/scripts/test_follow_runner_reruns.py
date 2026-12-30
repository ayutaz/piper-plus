"""Tests for scripts/follow_runner_reruns.py (Issue #1100).

The scheduled follow-up of rerun-runner-cancels.yml: it reads ``follow run
<id>`` / ``done run <id>`` markers, then re-runs the gate run of a finished
pull_request re-run or hands a finished dev push re-run to the dev failure
notifier, once. The REST API is replaced by an in-memory fake.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import follow_runner_reruns as follow  # noqa: E402


REPO = "o/r"
SERVER = "https://github.com"
NOW = datetime(2026, 12, 25, 12, 0, tzinfo=UTC)
GATE_ID = 900


def _iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _marker(mark: str, run_id: int, minutes_ago: float) -> dict:
    return {
        "event": "workflow_dispatch",
        "display_title": f"{mark} run {run_id}",
        "created_at": _iso(NOW - timedelta(minutes=minutes_ago)),
    }


def _pr_run(run_id: int = 42, **overrides) -> dict:
    run = {
        "id": run_id,
        "name": "C# CI",
        "event": "pull_request",
        "head_branch": "feature",
        "head_sha": "a" * 40,
        "run_attempt": 2,
        "status": "completed",
        "conclusion": "success",
        "updated_at": _iso(NOW - timedelta(minutes=3)),
        "repository": {"full_name": REPO},
        "head_repository": {"full_name": "someone/fork"},
    }
    run.update(overrides)
    return run


def _push_run(run_id: int = 43, **overrides) -> dict:
    run = _pr_run(
        run_id,
        event="push",
        head_branch="dev",
        head_repository={"full_name": REPO},
    )
    run.update(overrides)
    return run


def _gate(**overrides) -> dict:
    gate = {
        "id": GATE_ID,
        "path": follow.GATE_PATH,
        "status": "completed",
        "run_started_at": _iso(NOW - timedelta(minutes=30)),
    }
    gate.update(overrides)
    return gate


class FakeApi:
    """Answers the script's requests from dicts; records every call."""

    def __init__(self, markers, runs, *, gate=None, statuses=None, fail=()):
        self.markers = markers
        self.runs = {run["id"]: run for run in runs}
        if gate is not None:
            self.runs[gate["id"]] = gate
        self.statuses = (
            statuses
            if statuses is not None
            else [
                {"context": "other", "target_url": f"{SERVER}/{REPO}/actions/runs/1"},
                {
                    "context": follow.GATE_CONTEXT,
                    "target_url": f"{SERVER}/{REPO}/actions/runs/{GATE_ID}",
                },
            ]
        )
        self.fail = set(fail)
        self.calls: list[tuple[str, str, dict | None]] = []

    def __call__(self, method, path, body=None):
        self.calls.append((method, path, body))
        for prefix in self.fail:
            if f"{method} {path}".startswith(prefix):
                raise follow.ApiError(403, "This workflow is already running")
        if method == "GET" and f"/workflows/{follow.FOLLOWUP_WORKFLOW}/runs" in path:
            return {"workflow_runs": self.markers}
        if method == "GET" and "/statuses" in path:
            return self.statuses
        if method == "GET" and "/actions/runs/" in path:
            return self.runs[int(path.rsplit("/", 1)[1])]
        if method == "POST":
            if path.endswith("/rerun"):
                self.runs[GATE_ID] = {**self.runs[GATE_ID], "status": "queued"}
            return None
        raise AssertionError(f"unexpected request {method} {path}")

    def posts(self):
        return [(path, body) for method, path, body in self.calls if method == "POST"]


def _tick(api, now=NOW):
    lines: list[str] = []
    errors = follow.follow(api, REPO, server=SERVER, now=now, log=lines.append)
    return errors, "\n".join(lines)


def _done(run_id):
    return (
        f"/repos/{REPO}/actions/workflows/{follow.FOLLOWUP_WORKFLOW}/dispatches",
        {"ref": "dev", "inputs": {"mark": "done", "run_id": str(run_id)}},
    )


def _handback(run):
    return (
        f"/repos/{REPO}/actions/workflows/{follow.NOTIFIER_WORKFLOW}/dispatches",
        {"ref": "dev", "inputs": {"run_id": str(run["id"]), "workflow": run["name"]}},
    )


# --- markers -----------------------------------------------------------------


def test_markers_are_read_from_dispatch_titles_only():
    markers = follow.parse_markers(
        [
            _marker("follow", 42, 10),
            _marker("follow", 42, 20),  # a second marker keeps the earliest
            _marker("done", 43, 5),
            {**_marker("follow", 44, 5), "event": "schedule"},
            {
                **_marker("follow", 45, 5),
                "display_title": "Follow runner-cancel re-runs",
            },
            {**_marker("follow", 46, 5), "display_title": "follow run 46; rm -rf"},
            {**_marker("follow", 47, 5), "created_at": None},
        ]
    )
    assert markers.follow == {42: NOW - timedelta(minutes=20)}
    assert markers.done == frozenset({43})


def test_markers_are_listed_once_per_tick_within_the_lookback():
    api = FakeApi([], [])
    errors, _ = _tick(api)
    assert errors == 0
    assert len(api.calls) == 1
    method, path, _ = api.calls[0]
    assert method == "GET"
    assert "event=workflow_dispatch" in path
    since = _iso(NOW - timedelta(minutes=follow.LOOKBACK_MINUTES))
    assert "created=%3E%3D" + since.replace(":", "%3A") in path
    assert follow.LOOKBACK_MINUTES > follow.GIVE_UP_MINUTES == 180


def test_a_run_with_a_done_marker_is_not_read_again():
    api = FakeApi([_marker("follow", 42, 30), _marker("done", 42, 10)], [_pr_run()])
    errors, _ = _tick(api)
    assert errors == 0
    assert api.calls[1:] == []


# --- pull requests: re-evaluate the gate ---------------------------------------


def test_finished_pr_rerun_re_runs_a_gate_that_started_before_it_finished():
    run = _pr_run()
    api = FakeApi([_marker("follow", 42, 30)], [run], gate=_gate())
    errors, log = _tick(api)
    assert errors == 0
    assert api.posts() == [
        (f"/repos/{REPO}/actions/runs/{GATE_ID}/rerun", None),
        _done(42),
    ]
    assert f"Re-ran gate run {GATE_ID}" in log
    assert any(f"/commits/{'a' * 40}/statuses" in path for _, path, _ in api.calls)


def test_gate_that_started_after_the_rerun_finished_is_not_re_run_twice():
    """Idempotence: a second tick (or a lost done marker) finds the gate
    attempt started after the re-run finished and only marks the run done."""
    gate = _gate(run_started_at=_iso(NOW - timedelta(minutes=1)))
    api = FakeApi([_marker("follow", 42, 30)], [_pr_run()], gate=gate)
    errors, log = _tick(api)
    assert errors == 0
    assert api.posts() == [_done(42)]
    assert "already started after the re-run finished" in log


def test_two_ticks_re_run_the_gate_once():
    run = _pr_run()
    api = FakeApi([_marker("follow", 42, 30)], [run], gate=_gate())
    _tick(api)
    # Lose the done marker: the next tick reads the gate again. It is now
    # queued (re-run), then later completed with a newer start time.
    api.runs[GATE_ID] = {
        **api.runs[GATE_ID],
        "status": "completed",
        "run_started_at": _iso(NOW + timedelta(seconds=5)),
    }
    api.calls.clear()
    _tick(api, now=NOW + timedelta(minutes=5))
    assert [p for p, _ in api.posts() if p.endswith("/rerun")] == []


def test_running_gate_is_left_for_the_next_tick():
    api = FakeApi(
        [_marker("follow", 42, 30)], [_pr_run()], gate=_gate(status="in_progress")
    )
    errors, log = _tick(api)
    assert errors == 0
    assert api.posts() == []
    assert "looking again next time" in log


class RacingApi(FakeApi):
    """The gate POST answers 403 because someone re-ran the gate first."""

    def __call__(self, method, path, body=None):
        if method == "POST" and path.endswith(f"/runs/{GATE_ID}/rerun"):
            self.calls.append((method, path, body))
            self.runs[GATE_ID] = {**self.runs[GATE_ID], "status": "queued"}
            raise follow.ApiError(403, "This workflow is already running")
        return super().__call__(method, path, body)


def test_gate_re_run_by_someone_else_meanwhile_is_accepted():
    api = RacingApi([_marker("follow", 42, 30)], [_pr_run()], gate=_gate())
    errors, log = _tick(api)
    assert errors == 0
    assert "already running again" in log
    assert api.posts()[-1] == _done(42)


def test_gate_post_failure_on_a_completed_gate_is_retried_next_tick():
    api = FakeApi(
        [_marker("follow", 42, 30)],
        [_pr_run()],
        gate=_gate(),
        fail={f"POST /repos/{REPO}/actions/runs/{GATE_ID}/rerun"},
    )
    errors, log = _tick(api)
    assert errors == 1
    assert "::error::run 42" in log
    assert _done(42) not in api.posts()


def test_status_target_that_is_not_a_gate_run_is_an_error_and_not_retried():
    api = FakeApi(
        [_marker("follow", 42, 30)],
        [_pr_run()],
        gate=_gate(path=".github/workflows/x.yml"),
    )
    errors, log = _tick(api)
    assert errors == 0
    assert "::error::status target" in log
    assert api.posts() == [_done(42)]


def test_missing_gate_status_is_an_error_and_not_retried():
    api = FakeApi([_marker("follow", 42, 30)], [_pr_run()], statuses=[])
    errors, log = _tick(api)
    assert errors == 0
    assert "::error::no gate run behind" in log
    assert api.posts() == [_done(42)]


def test_gate_run_id_takes_the_newest_gate_status_only():
    statuses = [
        {
            "context": follow.GATE_CONTEXT,
            "target_url": f"{SERVER}/{REPO}/actions/runs/7/job/1",
        },
        {
            "context": follow.GATE_CONTEXT,
            "target_url": f"{SERVER}/{REPO}/actions/runs/8",
        },
    ]
    assert follow.gate_run_id(statuses, server=SERVER, repo=REPO) is None
    assert follow.gate_run_id(statuses[1:], server=SERVER, repo=REPO) == 8
    assert follow.gate_run_id([], server=SERVER, repo=REPO) is None


# --- dev pushes: hand back to the notifier --------------------------------------


def test_finished_dev_rerun_is_handed_to_the_notifier_then_marked_done():
    run = _push_run()
    api = FakeApi([_marker("follow", 43, 30)], [run])
    errors, log = _tick(api)
    assert errors == 0
    assert api.posts() == [_handback(run), _done(43)]
    assert "Handed run 43 back" in log


def test_dev_rerun_already_handed_back_is_not_dispatched_again():
    api = FakeApi([_marker("follow", 43, 30), _marker("done", 43, 20)], [_push_run()])
    _tick(api)
    assert api.posts() == []


def test_failed_done_marker_costs_one_repeated_hand_back_at_most():
    run = _push_run()
    api = FakeApi(
        [_marker("follow", 43, 30)],
        [run],
        fail={
            f"POST /repos/{REPO}/actions/workflows/{follow.FOLLOWUP_WORKFLOW}/dispatches"
        },
    )
    errors, _ = _tick(api)
    assert errors == 1  # the job fails, so the lost marker is visible
    assert api.posts()[0] == _handback(run)


# --- dev schedules: hand back to the notifier like a dev push --------------------


def _schedule_run(run_id: int = 45, **overrides) -> dict:
    return _push_run(run_id, event="schedule", name="python-tests", **overrides)


def test_finished_dev_schedule_rerun_is_handed_to_the_notifier_then_marked_done():
    """The nightly macOS run re-run after a runner cancel goes back to the
    notifier, which writes or drops its ``(schedule)`` row."""
    run = _schedule_run()
    api = FakeApi([_marker("follow", 45, 30)], [run])
    errors, log = _tick(api)
    assert errors == 0
    assert api.posts() == [_handback(run), _done(45)]
    assert "Handed run 45 back" in log


def test_dev_schedule_rerun_unfinished_after_the_old_wait_limit_is_handed_back():
    run = _schedule_run(status="in_progress")
    api = FakeApi([_marker("follow", 45, follow.GIVE_UP_MINUTES + 1)], [run])
    errors, log = _tick(api)
    assert errors == 0
    assert "::error::" not in log
    assert api.posts() == [_handback(run), _done(45)]


# --- unfinished re-runs ----------------------------------------------------------


@pytest.mark.parametrize(
    "run",
    [_pr_run(status="in_progress"), _push_run(status="queued"), _pr_run(run_attempt=1)],
)
def test_unfinished_rerun_is_left_for_the_next_tick(run):
    api = FakeApi([_marker("follow", run["id"], 30)], [run])
    errors, _ = _tick(api)
    assert errors == 0
    assert api.posts() == []


def test_pr_rerun_unfinished_after_the_old_wait_limit_gets_an_error_once():
    run = _pr_run(status="in_progress")
    api = FakeApi([_marker("follow", 42, follow.GIVE_UP_MINUTES + 1)], [run])
    errors, log = _tick(api)
    assert errors == 0
    assert "::error::run 42" in log and "by hand" in log
    assert api.posts() == [_done(42)]


def test_dev_rerun_unfinished_after_the_old_wait_limit_is_reported_as_unfinished():
    """The notifier reports a dispatched run that is not completed as "did
    not finish", as after the old 180-minute wait."""
    run = _push_run(status="in_progress")
    api = FakeApi([_marker("follow", 43, follow.GIVE_UP_MINUTES + 1)], [run])
    errors, _ = _tick(api)
    assert errors == 0
    assert api.posts() == [_handback(run), _done(43)]


# --- bad markers and errors --------------------------------------------------------


@pytest.mark.parametrize(
    "run",
    [
        _push_run(head_branch="feature"),
        _push_run(head_repository={"full_name": "someone/fork"}),
        _pr_run(event="schedule"),
        _push_run(event="schedule", head_repository={"full_name": "someone/fork"}),
        _push_run(event="workflow_dispatch"),
    ],
)
def test_marker_for_a_run_the_rerun_workflow_never_re_runs_is_ignored(run):
    api = FakeApi([_marker("follow", run["id"], 30)], [run])
    errors, log = _tick(api)
    assert errors == 0
    assert "::warning::" in log and "not followed" in log
    assert api.posts() == [_done(run["id"])]


def test_one_failing_run_does_not_stop_the_others():
    good = _push_run(44)
    api = FakeApi([_marker("follow", 43, 30), _marker("follow", 44, 30)], [good])
    errors, log = _tick(api)  # run 43 is unknown to the fake: KeyError
    assert errors == 1
    assert "::error::run 43" in log
    assert api.posts() == [_handback(good), _done(44)]


def test_plan_gate_needs_both_times():
    assert follow.plan_gate(_gate(run_started_at=None), NOW).startswith("error:")
    assert follow.plan_gate(_gate(), None).startswith("error:")
    assert follow.plan_gate(_gate(), NOW) == "rerun"
    assert follow.plan_gate(_gate(run_started_at=_iso(NOW)), NOW) == "done"


def test_main_fails_when_a_run_errored(monkeypatch):
    monkeypatch.setattr(
        follow, "make_request", lambda token: FakeApi([_marker("follow", 9, 1)], [])
    )
    assert follow.main(["--repo", REPO]) == 1
    monkeypatch.setattr(follow, "make_request", lambda token: FakeApi([], []))
    assert follow.main(["--repo", REPO]) == 0
