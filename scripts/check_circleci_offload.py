#!/usr/bin/env python3
"""Check the Linux jobs a pull request runs on CircleCI instead of Actions.

A same-repository pull request to dev runs the Linux jobs listed in
``.circleci/offload.toml`` on CircleCI (a GitHub App pipeline triggered by
the pull request), and the matching GitHub Actions job is left out while the
repository variable ``CIRCLECI_PR_OFFLOAD`` is not ``false``. The required gate
must still see a result for every such job, so for each entry this script
accepts either of:

* the GitHub Actions job (``workflow`` / ``gha_job``) concluded ``success``;
* the CircleCI commit status ``ci/circleci: <circleci_job>`` is ``success``.

One CircleCI job may replace several Actions jobs (a bundle: several
entries with the same ``circleci_job``, each with ``job`` and, for a matrix
leg, ``matrix``; scripts/run_offload_bundle.py runs them). Every entry is
still decided on its own, so a bundle's entries all read the one status of
their CircleCI job, and an entry whose Actions job ran is decided by it.
An Actions job (``workflow`` / ``gha_job``) is listed once.

An entry whose workflow has no pull_request run for the commit is not
needed: GitHub creates every run of the event at once, so its paths did not
match (CircleCI applies the same paths and stops green). This also keeps a
pull request opened before an entry joined the map from waiting for a
CircleCI job its own config does not have. A CircleCI failure still fails.

The decision is made from what ran, not from the variable: if the variable
is switched while a pull request is open, a job that ran on neither side
keeps the gate pending (no result yet) or failed (CircleCI failed), never
green. A fork pull request never starts a GitHub App pipeline, and the
workflows do not leave its jobs out, so its entries are not checked here
(the aggregate gate already sees its Actions jobs).

The report is read by ``check_required_gate.py --circleci-offload-report``:

    {"head_sha": ..., "state": "ok" | "pending" | "failure",
     "items": [{"circleci_job": ..., "state": ..., "reason": ...}]}

Stdlib only: the gate runs it from a sparse checkout of dev.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

GITHUB_API = "https://api.github.com"
USER_AGENT = "piper-plus-required-gate"
STATUS_PREFIX = "ci/circleci: "
MAX_PAGES = 10
FAILED_JOB = {"failure", "cancelled", "timed_out", "action_required", "startup_failure"}


@dataclass(frozen=True)
class Entry:
    circleci_job: str
    workflow: str
    gha_job: str
    # A bundle entry: the job id in the workflow and the matrix leg's values.
    # Read by scripts/run_offload_bundle.py, not by the decision here.
    job: str | None = None
    matrix: dict[str, str] | None = field(default=None, hash=False)

    @property
    def context(self) -> str:
        return f"{STATUS_PREFIX}{self.circleci_job}"


def _nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _entry(path: Path, raw: object) -> Entry:
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: [[job]] must be a table")
    values = [raw.get(k) for k in ("circleci_job", "workflow", "gha_job")]
    if not all(_nonempty(v) for v in values):
        raise ValueError(f"{path}: every [[job]] needs circleci_job, workflow and gha_job")
    where = f"{path}: [[job]] {values[1]!r} / {values[2]!r}"
    job = raw.get("job")
    if job is not None and not _nonempty(job):
        raise ValueError(f"{where}: job must be a non-empty string")
    matrix = raw.get("matrix")
    if matrix is not None:
        if job is None:
            raise ValueError(f"{where}: matrix needs job")
        if not isinstance(matrix, dict) or not matrix:
            raise ValueError(f"{where}: matrix must be a non-empty table")
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in matrix.items()):
            raise ValueError(f"{where}: matrix values must be strings")
        matrix = dict(matrix)
    return Entry(*values, job=job, matrix=matrix)


def load_map(path: Path) -> list[Entry]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError(f"{path}: schema_version must be 1")
    entries: list[Entry] = []
    seen: set[tuple[str, str]] = set()
    for raw in data.get("job", []):
        entry = _entry(path, raw)
        # Several entries may name one CircleCI job (a bundle), but an
        # Actions job is replaced by one entry only.
        pair = (entry.workflow, entry.gha_job)
        if pair in seen:
            raise ValueError(f"{path}: duplicate Actions job {entry.workflow!r} / {entry.gha_job!r}")
        seen.add(pair)
        entries.append(entry)
    return entries


def gh_get(path: str, token: str) -> object:
    req = urllib.request.Request(
        f"{GITHUB_API}{path}",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "User-Agent": USER_AGENT,
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _pages(path: str, token: str, key: str | None) -> list[dict]:
    items: list[dict] = []
    for page in range(1, MAX_PAGES + 1):
        sep = "&" if "?" in path else "?"
        data = gh_get(f"{path}{sep}per_page=100&page={page}", token)
        batch = data if key is None else data.get(key) if isinstance(data, dict) else None
        if not isinstance(batch, list):
            raise ValueError(f"GitHub response for {path} is malformed")
        items.extend(b for b in batch if isinstance(b, dict))
        if len(batch) < 100:
            return items
    raise ValueError(f"GitHub collection {path} exceeded {MAX_PAGES} pages")


def fetch_runs(repo: str, sha: str, token: str) -> list[dict]:
    query = urllib.parse.urlencode({"head_sha": sha, "event": "pull_request"})
    return _pages(f"/repos/{repo}/actions/runs?{query}", token, "workflow_runs")


def fetch_jobs(repo: str, run_id: int, token: str) -> list[dict]:
    return _pages(f"/repos/{repo}/actions/runs/{run_id}/jobs?filter=latest", token, "jobs")


def fetch_statuses(repo: str, sha: str, token: str) -> list[dict]:
    """Every commit status of ``sha``, newest first (the API's order)."""
    return _pages(f"/repos/{repo}/commits/{sha}/statuses", token, None)


def latest_status(statuses: list[dict], context: str) -> str | None:
    for status in statuses:
        if status.get("context") == context:
            state = status.get("state")
            return state if isinstance(state, str) else "error"
    return None


def latest_run(runs: list[dict], workflow: str) -> dict | None:
    best: dict | None = None
    for run in runs:
        if run.get("name") != workflow:
            continue
        if best is None or (run.get("run_number") or 0) >= (best.get("run_number") or 0):
            best = run
    return best


def is_same_repo_pr(runs: list[dict], repo: str) -> bool:
    for run in runs:
        head = run.get("head_repository")
        if isinstance(head, dict) and head.get("full_name") == repo:
            return True
    return False


def evaluate(
    entries: list[Entry],
    runs: list[dict],
    jobs_of_run,
    statuses: list[dict],
    repo: str,
) -> tuple[str, list[dict]]:
    items: list[dict] = []
    if not runs:
        return "ok", [{"state": "ok", "reason": "no pull_request run for this commit"}]
    if not is_same_repo_pr(runs, repo):
        return "ok", [{"state": "ok", "reason": "fork pull request: Actions runs every job"}]
    jobs_cache: dict[int, list[dict]] = {}
    for entry in entries:
        run = latest_run(runs, entry.workflow)
        job: dict | None = None
        if run is not None and isinstance(run.get("id"), int):
            run_id = run["id"]
            if run_id not in jobs_cache:
                jobs_cache[run_id] = jobs_of_run(run_id)
            job = next((j for j in jobs_cache[run_id] if j.get("name") == entry.gha_job), None)
        item = {"circleci_job": entry.circleci_job, "gha_job": entry.gha_job}
        if run is None:
            # GitHub creates every workflow run of the event at once, so no
            # run of the workflow means its paths did not match: the job is
            # not needed. (A pull request opened before the entry joined the
            # map has no CircleCI job for it and would wait forever.) A
            # CircleCI failure still fails.
            state = latest_status(statuses, entry.context)
            if state in ("failure", "error"):
                items.append({**item, "state": "failure", "reason": f"CircleCI {state}"})
            else:
                items.append({**item, "state": "ok", "reason": "workflow did not run (paths)"})
            continue
        if job is not None and job.get("status") != "completed":
            items.append({**item, "state": "pending", "reason": "Actions job still running"})
            continue
        if job is not None and job.get("conclusion") == "success":
            items.append({**item, "state": "ok", "reason": "Actions job succeeded"})
            continue
        if job is not None and job.get("conclusion") in FAILED_JOB:
            # The workflow's own conclusion fails the aggregate gate.
            items.append({**item, "state": "ok", "reason": "Actions job failed (reported by its workflow)"})
            continue
        state = latest_status(statuses, entry.context)
        if state == "success":
            items.append({**item, "state": "ok", "reason": "CircleCI succeeded"})
        elif state in (None, "pending"):
            reason = "no CircleCI status yet" if state is None else "CircleCI still running"
            items.append({**item, "state": "pending", "reason": reason})
        else:
            items.append({**item, "state": "failure", "reason": f"CircleCI {state}"})
    states = {i["state"] for i in items}
    overall = "failure" if "failure" in states else "pending" if "pending" in states else "ok"
    return overall, items


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", required=True)
    p.add_argument("--head-sha", required=True)
    p.add_argument("--map", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args(argv)
    token = os.environ.get("GITHUB_TOKEN", "")
    report: dict = {"head_sha": args.head_sha}
    try:
        entries = load_map(args.map)
        runs = fetch_runs(args.repo, args.head_sha, token)
        statuses = fetch_statuses(args.repo, args.head_sha, token)
        state, items = evaluate(
            entries,
            runs,
            lambda run_id: fetch_jobs(args.repo, run_id, token),
            statuses,
            args.repo,
        )
        report.update(state=state, items=items)
    except (OSError, ValueError, tomllib.TOMLDecodeError, urllib.error.URLError) as exc:
        report.update(state="failure", items=[], reason=f"offload check failed: {exc}")
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
