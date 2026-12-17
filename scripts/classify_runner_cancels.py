#!/usr/bin/env python3
"""Decide whether a failed pull_request or dev push run may be re-run automatically.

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
  ``push`` to ``dev`` of this repository whose commit is still the dev head
  (a newer dev commit runs the workflows again, so an older one is left);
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

``runner_only`` is the same verdict without the dev-head check. The dev
failure notifier (scripts/report_dev_workflow_failure.py) stands down for a
runner-only dev push run, so the rerun workflow writes ``handoff=true`` for
it (and on any error) and dispatches the notifier once the re-run settled.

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


DEV_BRANCH = "dev"


class Decision(NamedTuple):
    rerun: bool
    reason: str
    runner_cancelled: tuple[str, ...] = ()
    other_failed: tuple[str, ...] = ()
    # Every failed job never got a runner (the dev-head check aside).
    runner_only: bool = False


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

    The dev-head check is separate (``decide``): it needs another request
    and a stale head still counts as runner-only for the notifier.
    """
    event = run.get("event")
    if event == "push":
        if run.get("head_branch") != DEV_BRANCH:
            return f"push to {run.get('head_branch')!r}, not {DEV_BRANCH}"
        if not repo or {
            _full_name(run.get("repository")),
            _full_name(run.get("head_repository")),
        } != {repo}:
            return "push run is not from this repository"
    elif event != "pull_request":
        return f"event is {event!r}, not pull_request or push"
    if run.get("status") != "completed" or run.get("conclusion") != "failure":
        return (
            f"run is {run.get('status')}/{run.get('conclusion')}, not completed/failure"
        )
    if run.get("run_attempt") != 1:
        return f"run_attempt is {run.get('run_attempt')}; only attempt 1 is re-run"
    return None


def decide(
    run: dict,
    jobs: list[dict],
    annotations: dict[int, list[str]],
    *,
    repo: str | None = None,
    dev_head_sha: str | None = None,
) -> Decision:
    """Pure verdict from the run, its first-attempt jobs and job annotations.

    ``annotations`` maps a job id to the messages of its check run; a job
    absent from the map has no evidence and is not a runner cancel. A push
    run needs ``repo`` and the current ``dev_head_sha``; without them it is
    not re-run.
    """
    rejection = run_rejection(run, repo)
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
    if run.get("event") == "push" and (
        not dev_head_sha or run.get("head_sha") != dev_head_sha
    ):
        return Decision(
            False,
            f"{DEV_BRANCH} has moved past this commit; the newer commit runs again",
            tuple(runner_cancelled),
            runner_only=True,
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


def classify_run(repo: str, run_id: int, token: str) -> tuple[dict, Decision]:
    run = gh_get(f"/repos/{repo}/actions/runs/{run_id}", token)
    if not isinstance(run, dict) or run.get("id") != run_id:
        return {}, Decision(False, "run response does not match the requested run id")
    rejection = run_rejection(run, repo)
    if rejection:
        return run, Decision(False, rejection)
    dev_head_sha = None
    if run.get("event") == "push":
        branch = gh_get(f"/repos/{repo}/branches/{DEV_BRANCH}", token)
        commit = branch.get("commit") if isinstance(branch, dict) else None
        dev_head_sha = commit.get("sha") if isinstance(commit, dict) else None
    jobs = fetch_first_attempt_jobs(repo, run_id, token)
    annotations = {
        job["id"]: fetch_annotations(repo, job["id"], token)
        for job in jobs
        if never_got_a_runner(job) and isinstance(job.get("id"), int)
    }
    return run, decide(run, jobs, annotations, repo=repo, dev_head_sha=dev_head_sha)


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
    # (we could not tell); the workflow uses it for dev push runs only.
    handoff = errored or decision.runner_only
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
