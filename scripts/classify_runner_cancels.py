#!/usr/bin/env python3
"""Decide whether a failed pull_request, dev push or dev schedule run may be re-run automatically.

GitHub sometimes never assigns a hosted runner (most often ``macos-latest``)
and cancels the job with "The job was not acquired by Runner of type hosted
even after multiple attempts". The run then ends as ``failure`` and the
required gate turns red until someone re-runs it by hand (Issue #1100).

``.github/workflows/rerun-runner-cancels.yml`` runs this classifier with a
read-only token. It writes ``rerun=true`` to ``$GITHUB_OUTPUT`` only when
every one of these holds; a separate job holding ``actions: write`` then
re-runs the failed jobs once:

* the run ended as ``failure`` on its first attempt (a second attempt is
  never re-run automatically) and is either a ``pull_request`` run or a
  ``push`` / ``schedule`` run on ``dev`` of this repository that no newer
  ``dev`` run of the same workflow and event covers (see below);
* at least one job never got a runner: it was ``cancelled`` with an empty
  ``runner_name``, ``runner_id`` 0 and no steps, *and* its check run carries
  the "not acquired by Runner" annotation. The annotation matters: a newer
  push cancels queued jobs with exactly the same shape, and those carry
  "Canceling since a higher priority waiting request" instead;
* every other non-success job is a needs-only aggregator of the same
  workflow (``NEEDS_AGGREGATORS``), which fails only because the cancelled
  job did and is re-run with it.

Anything else -- a job that ran steps and failed, a missing field, an API
error, an unfinished job -- means no re-run. The classifier never writes to
the API and never changes the required gate's verdict.

``runner_only`` is the same verdict without the newer-run check. The dev
failure notifier (scripts/report_dev_workflow_failure.py) stands down for a
runner-only dev push or schedule run, so the rerun workflow writes
``handoff=true`` for it (and on any error) and dispatches the notifier once
the re-run settled.

A runner-only dev push run is ``superseded`` when the same workflow already
has a newer ``dev`` push run, whatever its state (queued, in progress or
completed): that run checks a tree containing this commit and reports its
own failure, so this one is neither re-run nor handed back
(``handoff=false``) and never reaches the ``[ci-failure]`` table. Without a
newer run -- the commit is still the dev head, or the workflow's ``paths``
kept the newer commits from running it -- the run is re-run as above.

A dev schedule run is superseded only by a newer schedule run of the same
workflow. A push run does not replace it: python-tests, rust-tests and G2P
Python CI run the macOS Python versions but 3.13 on the nightly schedule
only (docs/ci/pr-vs-dev-matrix.md), and the notifier keeps the schedule's
failures in a ``(schedule)`` row of their own that only a schedule run
updates. The check is one read of ``GET /actions/workflows/{id}/runs``
filtered by the run's event and is made only for a runner-only dev push or
schedule run.

Stdlib only, so the workflow needs no install step::

    python3 scripts/classify_runner_cancels.py --repo owner/name --run-id 123
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import NamedTuple


GITHUB_API = "https://api.github.com"
USER_AGENT = "piper-plus-rerun-runner-cancels/1.0"
NOT_ACQUIRED_MARKER = "was not acquired by Runner"
OK_CONCLUSIONS = frozenset({"success", "skipped", "neutral"})
MAX_JOB_PAGES = 3
# The runs API lists the newest runs first; a newer run is always among them.
NEWER_RUN_WINDOW = 20

# Jobs that only read ``needs`` and fail when one of them did. Keyed by
# workflow name; tests/scripts/test_classify_runner_cancels.py checks that
# ``ci-required`` still runs nothing but scripts/check_ci_required.py.
NEEDS_AGGREGATORS: dict[str, frozenset[str]] = {
    "CI": frozenset({"ci-required"}),
}


DEV_BRANCH = "dev"
# Events of dev runs that are re-run like a pull_request run, once a newer
# run of the same workflow and event is ruled out.
DEV_EVENTS = frozenset({"push", "schedule"})


class Decision(NamedTuple):
    rerun: bool
    reason: str
    runner_cancelled: tuple[str, ...] = ()
    other_failed: tuple[str, ...] = ()
    # Every failed job never got a runner (the newer-run check aside).
    runner_only: bool = False
    # A newer dev run of the workflow and event covers this run: no re-run,
    # no hand-back to the notifier.
    superseded: bool = False


def never_got_a_runner(job: dict) -> bool:
    """True when the job API says the job was cancelled before any runner.

    Same rule as ``_runner_was_not_acquired`` in check_required_gate.py for
    one job; missing fields count as a runner (ambiguous -> no re-run).
    """
    if job.get("conclusion") != "cancelled":
        return False
    if "runner_name" not in job or "runner_id" not in job:
        return False
    if job["runner_name"] not in ("", None) or job["runner_id"] not in (0, None):
        return False
    steps = job.get("steps")
    return isinstance(steps, list) and not steps


def _full_name(value: object) -> object:
    return value.get("full_name") if isinstance(value, dict) else None


def run_rejection(run: dict, repo: str | None = None) -> str | None:
    """Why the run itself cannot be re-run, or None when it may be.

    The newer-run check is separate (``decide``): it needs another request
    and a superseded run still counts as runner-only for the notifier.
    """
    event = run.get("event")
    if event in DEV_EVENTS:
        if run.get("head_branch") != DEV_BRANCH:
            return f"{event} on {run.get('head_branch')!r}, not {DEV_BRANCH}"
        if not repo or {
            _full_name(run.get("repository")),
            _full_name(run.get("head_repository")),
        } != {repo}:
            return f"{event} run is not from this repository"
    elif event != "pull_request":
        return f"event is {event!r}, not pull_request, push or schedule"
    if run.get("status") != "completed" or run.get("conclusion") != "failure":
        return (
            f"run is {run.get('status')}/{run.get('conclusion')}, not completed/failure"
        )
    if run.get("run_attempt") != 1:
        return f"run_attempt is {run.get('run_attempt')}; only attempt 1 is re-run"
    return None


def newer_dev_run_in(run: dict, listed: list[dict], *, repo: str) -> bool:
    """True when ``listed`` holds a newer dev run of the run's workflow and event.

    Any state counts (queued, in progress, completed): the newer run checks
    a tree containing this commit and reports its own result. Only a run of
    the same event counts: a push run does not run the nightly schedule's
    matrix and is reported in another row, so it does not replace a
    schedule run (nor the other way round). ``run_number`` grows per
    workflow, so it orders the runs; a missing or non-integer number is
    never newer.
    """
    number = run.get("run_number")
    if not isinstance(number, int) or isinstance(number, bool):
        return False
    for other in listed:
        other_number = other.get("run_number")
        if (
            other.get("id") != run.get("id")
            and other.get("workflow_id") == run.get("workflow_id")
            and other.get("event") == run.get("event")
            and other.get("event") in DEV_EVENTS
            and other.get("head_branch") == DEV_BRANCH
            and _full_name(other.get("head_repository")) == repo
            and isinstance(other_number, int)
            and not isinstance(other_number, bool)
            and other_number > number
        ):
            return True
    return False


def _split_failed_jobs(
    workflow: str, jobs: list[dict], annotations: dict[int, list[str]]
) -> tuple[list[str], list[str], list[str]] | str:
    """The failed jobs as (runner cancels, needs aggregators, other failures).

    Returns the reason as a string when a job is not completed yet.
    """
    aggregators = NEEDS_AGGREGATORS.get(workflow, frozenset())
    runner_cancelled: list[str] = []
    aggregator_failed: list[str] = []
    other_failed: list[str] = []
    for job in jobs:
        name = str(job.get("name", ""))
        if job.get("status") != "completed":
            return f"job {name!r} is still {job.get('status')}"
        if job.get("conclusion") in OK_CONCLUSIONS:
            continue
        messages = annotations.get(job.get("id"), [])
        if never_got_a_runner(job) and any(NOT_ACQUIRED_MARKER in m for m in messages):
            runner_cancelled.append(name)
        elif name in aggregators:
            aggregator_failed.append(name)
        else:
            other_failed.append(name)
    return runner_cancelled, aggregator_failed, other_failed


def only_runner_cancels(
    workflow: str, jobs: list[dict], annotations: dict[int, list[str]]
) -> bool:
    """True when every failed job of these jobs (any attempt) never got a runner.

    The dev failure notifier asks this of the latest attempt of each failure
    it reports (#1397), first attempts and re-runs alike: GitHub's macOS
    arm64 capacity, not a test, is then the cause, and the tracking Issue
    says so. A job still running, a job that ran and failed,
    or no runner cancel at all is False.
    """
    split = _split_failed_jobs(workflow, jobs, annotations)
    if isinstance(split, str):
        return False
    runner_cancelled, _aggregators, other_failed = split
    return bool(runner_cancelled) and not other_failed


def latest_attempt_runner_only(repo: str, run: dict, token: str) -> bool:
    """``only_runner_cancels`` over the jobs of the run's latest attempt."""
    run_id = run.get("id")
    attempt = run.get("run_attempt") or 1
    if not isinstance(run_id, int) or isinstance(run_id, bool):
        raise ValueError("run has no id")
    data = gh_get(
        f"/repos/{repo}/actions/runs/{run_id}/attempts/{attempt}/jobs?per_page=100",
        token,
    )
    jobs = data.get("jobs") if isinstance(data, dict) else None
    if not isinstance(jobs, list) or not all(isinstance(j, dict) for j in jobs):
        raise ValueError("jobs response is malformed")
    total = data.get("total_count")
    if isinstance(total, int) and total > len(jobs):
        # A real failure may be on a page not read: a doubt, not a verdict.
        raise ValueError("attempt has more jobs than one page")
    annotations = {
        job["id"]: fetch_annotations(repo, job["id"], token)
        for job in jobs
        if never_got_a_runner(job) and isinstance(job.get("id"), int)
    }
    return only_runner_cancels(str(run.get("name")), jobs, annotations)


def decide(
    run: dict,
    jobs: list[dict],
    annotations: dict[int, list[str]],
    *,
    repo: str | None = None,
    newer_dev_run: bool | None = None,
) -> Decision:
    """Pure verdict from the run, its first-attempt jobs and job annotations.

    ``annotations`` maps a job id to the messages of its check run; a job
    absent from the map has no evidence and is not a runner cancel. A dev
    push or schedule run needs ``repo`` and ``newer_dev_run`` (whether a
    newer dev run of the same workflow and event exists); while that is
    unknown (None) it is not re-run and is handed back to the notifier.
    """
    rejection = run_rejection(run, repo)
    if rejection:
        return Decision(False, rejection)

    split = _split_failed_jobs(str(run.get("name")), jobs, annotations)
    if isinstance(split, str):
        return Decision(False, split)
    runner_cancelled, aggregator_failed, other_failed = split

    if other_failed:
        return Decision(
            False,
            "a job ran and failed, or was cancelled for another reason",
            tuple(runner_cancelled),
            tuple(other_failed),
        )
    if not runner_cancelled:
        return Decision(
            False,
            "no job was cancelled for want of a runner",
            (),
            tuple(aggregator_failed),
        )
    event = run.get("event")
    if event in DEV_EVENTS:
        if newer_dev_run is None:
            return Decision(
                False,
                f"could not tell whether a newer {DEV_BRANCH} {event} run covers this run",
                tuple(runner_cancelled),
                runner_only=True,
            )
        if newer_dev_run:
            return Decision(
                False,
                f"a newer {DEV_BRANCH} {event} run of this workflow covers this commit"
                " and reports its own result",
                tuple(runner_cancelled),
                runner_only=True,
                superseded=True,
            )
    return Decision(
        True,
        "every failed job never got a runner",
        tuple(runner_cancelled),
        runner_only=True,
    )


def gh_get(path: str, token: str, *, max_retries: int = 3):
    backoff = 2.0
    for attempt in range(max_retries):
        request = urllib.request.Request(
            f"{GITHUB_API}{path}",
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {token}",
                "User-Agent": USER_AGENT,
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError):
            if attempt == max_retries - 1:
                raise
            time.sleep(backoff)
            backoff *= 2
    raise RuntimeError("unreachable")


def fetch_first_attempt_jobs(repo: str, run_id: int, token: str) -> list[dict]:
    jobs: list[dict] = []
    for page in range(1, MAX_JOB_PAGES + 1):
        data = gh_get(
            f"/repos/{repo}/actions/runs/{run_id}/attempts/1/jobs?per_page=100&page={page}",
            token,
        )
        batch = data.get("jobs") if isinstance(data, dict) else None
        if not isinstance(batch, list) or not all(isinstance(j, dict) for j in batch):
            raise ValueError("jobs response is malformed")
        jobs.extend(batch)
        total = data.get("total_count")
        if isinstance(total, int) and len(jobs) >= total:
            return jobs
        if len(batch) < 100:
            return jobs
    raise ValueError("run has more jobs than the classifier inspects")


def fetch_annotations(repo: str, job_id: int, token: str) -> list[str]:
    data = gh_get(f"/repos/{repo}/check-runs/{job_id}/annotations", token)
    if not isinstance(data, list):
        raise ValueError("annotations response is malformed")
    return [str(item.get("message", "")) for item in data if isinstance(item, dict)]


def fetch_newer_dev_run(repo: str, run: dict, token: str) -> bool:
    """Whether the run's workflow has a newer dev run of its event (one request)."""
    workflow_id = run.get("workflow_id")
    if not isinstance(workflow_id, int) or isinstance(workflow_id, bool):
        raise ValueError("run has no workflow_id")
    event = run.get("event")
    if event not in DEV_EVENTS:
        raise ValueError(f"event {event!r} has no newer-run check")
    data = gh_get(
        f"/repos/{repo}/actions/workflows/{workflow_id}/runs"
        f"?branch={DEV_BRANCH}&event={event}&per_page={NEWER_RUN_WINDOW}",
        token,
    )
    listed = data.get("workflow_runs") if isinstance(data, dict) else None
    if not isinstance(listed, list) or not all(isinstance(r, dict) for r in listed):
        raise ValueError("workflow runs response is malformed")
    return newer_dev_run_in(run, listed, repo=repo)


def classify_run(repo: str, run_id: int, token: str) -> tuple[dict, Decision]:
    run = gh_get(f"/repos/{repo}/actions/runs/{run_id}", token)
    if not isinstance(run, dict) or run.get("id") != run_id:
        return {}, Decision(False, "run response does not match the requested run id")
    rejection = run_rejection(run, repo)
    if rejection:
        return run, Decision(False, rejection)
    jobs = fetch_first_attempt_jobs(repo, run_id, token)
    annotations = {
        job["id"]: fetch_annotations(repo, job["id"], token)
        for job in jobs
        if never_got_a_runner(job) and isinstance(job.get("id"), int)
    }
    decision = decide(run, jobs, annotations, repo=repo)
    # Only a runner-only dev push or schedule run needs the newer-run lookup.
    if run.get("event") in DEV_EVENTS and decision.runner_only:
        newer = fetch_newer_dev_run(repo, run, token)
        decision = decide(run, jobs, annotations, repo=repo, newer_dev_run=newer)
    return run, decision


def format_summary(run: dict, decision: Decision) -> str:
    lines = [
        "## Re-run of jobs cancelled before a runner was assigned",
        "",
        f"Run: {run.get('name', '?')} #{run.get('id', '?')} (attempt {run.get('run_attempt', '?')})",
        f"Decision: {'re-run the failed jobs once' if decision.rerun else 'no re-run'}"
        f" ({decision.reason})",
        "",
    ]
    if decision.runner_cancelled:
        lines.append(f"Jobs that never got a runner: {len(decision.runner_cancelled)}")
        lines.extend(f"- `{name}`" for name in decision.runner_cancelled)
        lines.append("")
    if decision.other_failed:
        lines.append(
            f"Other failed jobs (not re-run automatically): {len(decision.other_failed)}"
        )
        lines.extend(f"- `{name}`" for name in decision.other_failed)
        lines.append("")
    return "\n".join(lines)


def _append(env_name: str, text: str) -> None:
    path = os.environ.get(env_name)
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True)
    parser.add_argument("--run-id", required=True, type=int)
    args = parser.parse_args(argv)
    token = os.environ.get("GITHUB_TOKEN", "")
    errored = False
    try:
        run, decision = classify_run(args.repo, args.run_id, token)
    except Exception as exc:  # any doubt means no re-run
        errored = True
        run, decision = (
            {"id": args.run_id},
            Decision(False, f"API error ({type(exc).__name__})"),
        )
    # handoff: the dev failure notifier stood down (runner-only) or may have
    # (we could not tell); the workflow uses it for dev push and schedule
    # runs only. A superseded run is not handed back: the newer run reports
    # for it.
    handoff = errored or (decision.runner_only and not decision.superseded)
    summary = format_summary(run, decision)
    print(summary)
    _append("GITHUB_STEP_SUMMARY", summary)
    _append(
        "GITHUB_OUTPUT",
        f"rerun={'true' if decision.rerun else 'false'}\n"
        f"handoff={'true' if handoff else 'false'}\n",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
