#!/usr/bin/env python3
"""Follow the automatic re-runs of runner-unassigned cancels (Issue #1100).

``.github/workflows/rerun-runner-cancels.yml`` re-runs, once, the failed jobs
of a run whose every failed job was cancelled before a runner was assigned.
A re-run started with ``GITHUB_TOKEN`` is not relied on to fire a
``workflow_run`` event (GitHub documents none; one did reach the dev failure
notifier for run 51855416778), so the required gate and the dev failure
notifier might never see its result. That job used to wait for the re-run (up to 180 minutes of
``sleep 60`` on a runner); it now only posts the re-run and leaves a marker,
and ``.github/workflows/rerun-runner-cancels-followup.yml`` runs this script
every few minutes on a schedule to finish the job.

Markers are workflow_dispatch runs of the follow-up workflow whose only job
is skipped (no runner). Their ``run-name`` (``display_title``) carries the
target run id, so one ``GET .../workflows/{file}/runs`` lists them all:

* ``follow run <id>`` -- written by the rerun job right after it re-ran the
  failed jobs of run ``<id>`` (or found it already re-run). It exists only
  for an automatic re-run, so no classification is repeated here.
* ``done run <id>`` -- written by this script once it has finished with run
  ``<id>``. Later ticks skip that run without another request, so a dev run
  is handed to the notifier once and a gate run is not re-run twice.

For every ``follow`` marker created in the last ``LOOKBACK_MINUTES`` without
a ``done`` marker, the script reads the target run:

* attempt >= 2 and completed, ``pull_request``: the commit status
  ``required-gate/all-workflows`` of the head names the gate run. If that
  run is a ``required_status_check_gate.yml`` run, completed, and its latest
  attempt started before the re-run finished (``updated_at``), it is
  re-run; while it is running nothing happens (the next tick looks again).
  A gate attempt that started after the re-run finished already read it.
* attempt >= 2 and completed, ``push`` or ``schedule`` on ``dev``:
  dev-failure-notifier.yml is dispatched with ``run_id`` and ``workflow``, as
  the old ``handoff`` job did after its wait. The notifier reads the run's
  event from the API, so a schedule run goes to its ``(schedule)`` row.
* not finished yet: left for the next tick. After ``GIVE_UP_MINUTES`` (the
  old wait limit) a pull request gets an error annotation and a dev run is
  handed to the notifier, which reports it as "did not finish".

Then the ``done`` marker is written. A failed write of it costs at most one
more (harmless) gate re-evaluation or notifier report on the next tick.

Stdlib only, so the workflow needs no install step::

    python3 scripts/follow_runner_reruns.py --repo owner/name
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import NamedTuple


GITHUB_API = "https://api.github.com"
USER_AGENT = "piper-plus-follow-runner-reruns/1.0"
DEV_BRANCH = "dev"
# Dev run events the rerun workflow re-runs (its classify job's ``if:``).
DEV_EVENTS = frozenset({"push", "schedule"})
FOLLOWUP_WORKFLOW = "rerun-runner-cancels-followup.yml"
NOTIFIER_WORKFLOW = "dev-failure-notifier.yml"
GATE_PATH = ".github/workflows/required_status_check_gate.yml"
GATE_CONTEXT = "required-gate/all-workflows"
# The rerun job used to wait this long before giving up.
GIVE_UP_MINUTES = 180
# Markers older than this are not read: room after GIVE_UP_MINUTES for a few
# late ticks (GitHub may delay a scheduled run).
LOOKBACK_MINUTES = 240
MAX_MARKER_PAGES = 5

MARKER_TITLE = re.compile(r"^(follow|done) run ([1-9][0-9]*)$")


class Markers(NamedTuple):
    # target run id -> creation time of its earliest ``follow`` marker
    follow: dict[int, datetime]
    done: frozenset[int]


class Step(NamedTuple):
    """What to do with one target run on this tick."""

    kind: str  # wait | gate | handback | give-up | ignore
    reason: str


def parse_time(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def parse_markers(runs: list[dict]) -> Markers:
    """Read ``follow`` / ``done`` markers from follow-up workflow runs."""
    follow: dict[int, datetime] = {}
    done: set[int] = set()
    for run in runs:
        if run.get("event") != "workflow_dispatch":
            continue
        match = MARKER_TITLE.match(str(run.get("display_title", "")).strip())
        created = parse_time(run.get("created_at"))
        if not match or created is None:
            continue
        target = int(match.group(2))
        if match.group(1) == "done":
            done.add(target)
        elif target not in follow or created < follow[target]:
            follow[target] = created
    return Markers(follow, frozenset(done))


def _full_name(value: object) -> object:
    return value.get("full_name") if isinstance(value, dict) else None


def target_rejection(run: dict, repo: str) -> str | None:
    """Why the run is not one the rerun workflow re-runs (a bad marker)."""
    event = run.get("event")
    if event == "pull_request":
        return None
    if event in DEV_EVENTS:
        if run.get("head_branch") != DEV_BRANCH:
            return f"{event} on {run.get('head_branch')!r}, not {DEV_BRANCH}"
        if {
            _full_name(run.get("repository")),
            _full_name(run.get("head_repository")),
        } != {repo}:
            return f"{event} run is not from this repository"
        return None
    return f"event is {event!r}, not pull_request, push or schedule"


def rerun_finished(run: dict) -> bool:
    attempt = run.get("run_attempt")
    return (
        isinstance(attempt, int)
        and not isinstance(attempt, bool)
        and attempt >= 2
        and run.get("status") == "completed"
    )


def plan_target(run: dict, marked_at: datetime, now: datetime, *, repo: str) -> Step:
    """Pure decision for one target run of a ``follow`` marker."""
    rejection = target_rejection(run, repo)
    if rejection:
        return Step("ignore", rejection)
    if rerun_finished(run):
        if run.get("event") == "pull_request":
            return Step("gate", "the re-run finished; re-evaluate the gate")
        return Step("handback", "the re-run finished; hand it to the notifier")
    if now - marked_at >= timedelta(minutes=GIVE_UP_MINUTES):
        return Step(
            "give-up",
            f"run is still {run.get('status')} (attempt {run.get('run_attempt')})"
            f" after {GIVE_UP_MINUTES} minutes",
        )
    return Step("wait", f"re-run is {run.get('status')}")


def gate_run_id(statuses: list[dict], *, server: str, repo: str) -> int | None:
    """The run id behind the newest ``required-gate/all-workflows`` status."""
    for status in statuses:
        if isinstance(status, dict) and status.get("context") == GATE_CONTEXT:
            target = str(status.get("target_url") or "")
            match = re.fullmatch(
                re.escape(f"{server}/{repo}/actions/runs/") + r"([0-9]+)", target
            )
            return int(match.group(1)) if match else None
    return None


def plan_gate(gate: dict, finished_at: datetime | None) -> str:
    """``rerun`` | ``wait`` | ``done`` | ``error:<why>`` for the gate run.

    ``done`` when the gate's latest attempt started at or after the re-run
    finished: that attempt read the re-run's result.
    """
    if gate.get("path") != GATE_PATH:
        return f"error:status target {gate.get('id')} is not a gate run ({gate.get('path')})"
    if gate.get("status") != "completed":
        return "wait"
    started = parse_time(gate.get("run_started_at"))
    if finished_at is None or started is None:
        return "error:missing run_started_at or updated_at"
    return "done" if started >= finished_at else "rerun"


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


Request = Callable[[str, str, "dict | None"], object]


def make_request(token: str, *, max_retries: int = 3) -> Request:
    """``request(method, path, body)`` against the REST API, with retries.

    4xx answers are not retried (a 403 "already running" is an answer).
    """

    def request(method: str, path: str, body: dict | None = None) -> object:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        backoff = 2.0
        for attempt in range(max_retries):
            req = urllib.request.Request(
                f"{GITHUB_API}{path}",
                data=data,
                method=method,
                headers={
                    "Accept": "application/vnd.github+json",
                    "Authorization": f"Bearer {token}",
                    "User-Agent": USER_AGENT,
                    "X-GitHub-Api-Version": "2022-11-28",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as response:
                    raw = response.read().decode("utf-8")
                    return json.loads(raw) if raw.strip() else None
            except urllib.error.HTTPError as exc:
                if 400 <= exc.code < 500 or attempt == max_retries - 1:
                    raise ApiError(exc.code, exc.reason or "") from exc
            except urllib.error.URLError:
                if attempt == max_retries - 1:
                    raise
            time.sleep(backoff)
            backoff *= 2
        raise RuntimeError("unreachable")

    return request


def fetch_markers(request: Request, repo: str, now: datetime) -> Markers:
    since = (now - timedelta(minutes=LOOKBACK_MINUTES)).strftime("%Y-%m-%dT%H:%M:%SZ")
    created = urllib.parse.quote(f">={since}", safe="")
    runs: list[dict] = []
    for page in range(1, MAX_MARKER_PAGES + 1):
        data = request(
            "GET",
            f"/repos/{repo}/actions/workflows/{FOLLOWUP_WORKFLOW}/runs"
            f"?event=workflow_dispatch&created={created}&per_page=100&page={page}",
            None,
        )
        batch = data.get("workflow_runs") if isinstance(data, dict) else None
        if not isinstance(batch, list):
            raise ValueError("workflow runs response is malformed")
        runs.extend(r for r in batch if isinstance(r, dict))
        if len(batch) < 100:
            break
    return parse_markers(runs)


def dispatch(
    request: Request, repo: str, workflow: str, inputs: dict[str, str]
) -> None:
    request(
        "POST",
        f"/repos/{repo}/actions/workflows/{workflow}/dispatches",
        {"ref": DEV_BRANCH, "inputs": inputs},
    )


def mark_done(request: Request, repo: str, run_id: int) -> None:
    dispatch(request, repo, FOLLOWUP_WORKFLOW, {"mark": "done", "run_id": str(run_id)})


def follow_gate(
    request: Request, repo: str, server: str, run: dict
) -> tuple[bool, str]:
    """Re-run the gate run of a finished pull_request re-run when needed.

    Returns (finished, message); not finished means look again next tick.
    """
    sha = str(run.get("head_sha", ""))
    statuses = request(
        "GET", f"/repos/{repo}/commits/{sha}/statuses?per_page=100", None
    )
    gate_id = gate_run_id(
        statuses if isinstance(statuses, list) else [], server=server, repo=repo
    )
    if gate_id is None:
        return (
            True,
            f"::error::no gate run behind {GATE_CONTEXT} for {sha}; re-run the gate by hand",
        )
    gate = request("GET", f"/repos/{repo}/actions/runs/{gate_id}", None)
    if not isinstance(gate, dict):
        raise ValueError("gate run response is malformed")
    plan = plan_gate(gate, parse_time(run.get("updated_at")))
    if plan.startswith("error:"):
        return True, f"::error::{plan[len('error:') :]}; re-run the gate by hand"
    if plan == "wait":
        return (
            False,
            f"gate run {gate_id} is {gate.get('status')}; looking again next time",
        )
    if plan == "done":
        return True, f"gate run {gate_id} already started after the re-run finished"
    try:
        request("POST", f"/repos/{repo}/actions/runs/{gate_id}/rerun", None)
    except ApiError:
        again = request("GET", f"/repos/{repo}/actions/runs/{gate_id}", None)
        if isinstance(again, dict) and again.get("status") != "completed":
            # Someone else re-ran the gate first; that attempt reads the re-run too.
            return True, f"::notice::gate run {gate_id} is already running again"
        raise
    return True, (
        f"::notice::Re-ran gate run {gate_id} so {GATE_CONTEXT} reflects the re-run of run {run.get('id')}"
    )


def hand_back(request: Request, repo: str, run: dict) -> str:
    dispatch(
        request,
        repo,
        NOTIFIER_WORKFLOW,
        {"run_id": str(run.get("id")), "workflow": str(run.get("name", ""))},
    )
    return f"::notice::Handed run {run.get('id')} back to Dev failure notifier"


def follow(
    request: Request,
    repo: str,
    *,
    server: str = "https://github.com",
    now: datetime | None = None,
    log: Callable[[str], None] = print,
) -> int:
    """One tick. Returns the number of target runs that raised an error."""
    now = now or datetime.now(UTC)
    markers = fetch_markers(request, repo, now)
    pending = sorted(set(markers.follow) - markers.done)
    log(f"{len(markers.follow)} followed re-run(s), {len(pending)} not done")
    errors = 0
    for run_id in pending:
        try:
            run = request("GET", f"/repos/{repo}/actions/runs/{run_id}", None)
            if not isinstance(run, dict) or run.get("id") != run_id:
                raise ValueError("run response does not match the requested run id")
            step = plan_target(run, markers.follow[run_id], now, repo=repo)
            finished = True
            if step.kind == "wait":
                finished = False
                log(f"run {run_id}: {step.reason}")
            elif step.kind == "ignore":
                log(f"::warning::run {run_id}: not followed ({step.reason})")
            elif step.kind == "gate":
                finished, message = follow_gate(request, repo, server, run)
                log(f"run {run_id}: {message}")
            elif step.kind == "handback":
                log(hand_back(request, repo, run))
            elif run.get("event") in DEV_EVENTS:  # give-up on a dev run
                log(f"::warning::run {run_id}: {step.reason}")
                log(hand_back(request, repo, run))
            else:  # give-up on a pull request
                log(
                    f"::error::run {run_id}: {step.reason}; re-run the gate run behind"
                    f" {GATE_CONTEXT} by hand once it finishes"
                )
            if finished:
                mark_done(request, repo, run_id)
        except Exception as exc:  # noqa: BLE001 - one bad run must not stop the rest
            errors += 1
            log(f"::error::run {run_id}: {type(exc).__name__}: {exc}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True)
    args = parser.parse_args(argv)
    token = os.environ.get("GITHUB_TOKEN", "")
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    errors = follow(make_request(token), args.repo, server=server)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
