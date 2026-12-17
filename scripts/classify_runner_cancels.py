#!/usr/bin/env python3
"""Decide whether a failed pull_request run may be re-run automatically.

GitHub sometimes never assigns a hosted runner (most often ``macos-latest``)
and cancels the job with "The job was not acquired by Runner of type hosted
even after multiple attempts". The run then ends as ``failure`` and the
required gate turns red until someone re-runs it by hand (Issue #1100).

``.github/workflows/rerun-runner-cancels.yml`` runs this classifier with a
read-only token. It writes ``rerun=true`` to ``$GITHUB_OUTPUT`` only when
every one of these holds; a separate job holding ``actions: write`` then
re-runs the failed jobs once:

* the run is a completed ``pull_request`` run that ended as ``failure``, on
  its first attempt (a second attempt is never re-run automatically);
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

# Jobs that only read ``needs`` and fail when one of them did. Keyed by
# workflow name; tests/scripts/test_classify_runner_cancels.py checks that
# ``ci-required`` still runs nothing but scripts/check_ci_required.py.
NEEDS_AGGREGATORS: dict[str, frozenset[str]] = {
    "CI": frozenset({"ci-required"}),
}


class Decision(NamedTuple):
    rerun: bool
    reason: str
    runner_cancelled: tuple[str, ...] = ()
    other_failed: tuple[str, ...] = ()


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


def run_rejection(run: dict) -> str | None:
    """Why the run itself cannot be re-run, or None when it may be."""
    if run.get("event") != "pull_request":
        return f"event is {run.get('event')!r}, not pull_request"
    if run.get("status") != "completed" or run.get("conclusion") != "failure":
        return (
            f"run is {run.get('status')}/{run.get('conclusion')}, not completed/failure"
        )
    if run.get("run_attempt") != 1:
        return f"run_attempt is {run.get('run_attempt')}; only attempt 1 is re-run"
    return None


def decide(run: dict, jobs: list[dict], annotations: dict[int, list[str]]) -> Decision:
    """Pure verdict from the run, its first-attempt jobs and job annotations.

    ``annotations`` maps a job id to the messages of its check run; a job
    absent from the map has no evidence and is not a runner cancel.
    """
    rejection = run_rejection(run)
    if rejection:
        return Decision(False, rejection)

    aggregators = NEEDS_AGGREGATORS.get(str(run.get("name")), frozenset())
    runner_cancelled: list[str] = []
    aggregator_failed: list[str] = []
    other_failed: list[str] = []
    for job in jobs:
        name = str(job.get("name", ""))
        if job.get("status") != "completed":
            return Decision(False, f"job {name!r} is still {job.get('status')}")
        if job.get("conclusion") in OK_CONCLUSIONS:
            continue
        messages = annotations.get(job.get("id"), [])
        if never_got_a_runner(job) and any(NOT_ACQUIRED_MARKER in m for m in messages):
            runner_cancelled.append(name)
        elif name in aggregators:
            aggregator_failed.append(name)
        else:
            other_failed.append(name)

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
    return Decision(
        True, "every failed job never got a runner", tuple(runner_cancelled)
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


def classify_run(repo: str, run_id: int, token: str) -> tuple[dict, Decision]:
    run = gh_get(f"/repos/{repo}/actions/runs/{run_id}", token)
    if not isinstance(run, dict) or run.get("id") != run_id:
        return {}, Decision(False, "run response does not match the requested run id")
    rejection = run_rejection(run)
    if rejection:
        return run, Decision(False, rejection)
    jobs = fetch_first_attempt_jobs(repo, run_id, token)
    annotations = {
        job["id"]: fetch_annotations(repo, job["id"], token)
        for job in jobs
        if never_got_a_runner(job) and isinstance(job.get("id"), int)
    }
    return run, decide(run, jobs, annotations)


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
    try:
        run, decision = classify_run(args.repo, args.run_id, token)
    except Exception as exc:  # any doubt means no re-run
        run, decision = (
            {"id": args.run_id},
            Decision(False, f"API error ({type(exc).__name__})"),
        )
    summary = format_summary(run, decision)
    print(summary)
    _append("GITHUB_STEP_SUMMARY", summary)
    _append("GITHUB_OUTPUT", f"rerun={'true' if decision.rerun else 'false'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
