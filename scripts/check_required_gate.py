#!/usr/bin/env python3
"""Required status-check gate (M1.1 — cancelled / skipped baseline alarm).

GitHub branch protection treats ``cancelled`` and ``skipped`` workflow runs
as a pass (fail-open). PR #419 (memory ``feedback_ci_cancelled_baseline``)
showed how that lets a baseline collapse merge silently. This script is the
hub of a hub-and-spoke gateway: it asks the REST API for the latest run of
every monitored spoke workflow at ``head_sha`` and exits non-zero if any
spoke is missing, cancelled, skipped, failed, or timed out.

A spoke that is still running is reported but does NOT fail the gate — see
``classify`` for why deferring is both necessary (the gate fires while other
spokes run) and safe (the last spoke to complete triggers an authoritative
final firing).

The script is deliberately stdlib-only (``urllib`` + ``json``) so the gate
workflow has no install step. ``GITHUB_TOKEN`` (read-only ``actions:read``
+ ``pull-requests:write`` is enough) is read from the environment.

CLI usage::

    python scripts/check_required_gate.py \
        --head-sha "$HEAD_SHA" \
        --monitored "Multi-Runtime RTF Benchmark,CodeQL,Parity Hub" \
        --repo owner/name \
        [--on-cancelled fail] [--on-skipped fail] \
        [--post-pr-comment 123] \
        [--latest-sha-for-supersede $(git rev-parse origin/dev)]

``--all-workflows`` replaces the spoke list with every workflow run recorded
for ``head_sha`` (filtered by ``--event``, minus ``--exclude``), and
``--status-context`` publishes the verdict as a commit status on that SHA.
That is the mode the gate workflow uses: a ``workflow_run`` firing is recorded
against the default branch, so its own check never shows up on the PR, while a
commit status on the PR head does and can be required by a ruleset::

    python scripts/check_required_gate.py \
        --head-sha "$HEAD_SHA" --all-workflows --event pull_request \
        --exclude "Required Status Check Gate" --require-present CI \
        --status-context all-workflows --target-url "$RUN_URL"

For unit tests the network layer is replaced via ``--runs-json`` (path to a
pre-recorded ``GET /actions/runs?head_sha=...`` payload) and
``--latest-sha-for-supersede`` (skips the second REST call).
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
from dataclasses import dataclass
from pathlib import Path

GITHUB_API = "https://api.github.com"
USER_AGENT = "piper-plus-required-gate/1.0"
STICKY_MARKER = "<!-- required-status-check-gate -->"

# Conclusions that branch protection treats as pass but we want to reject.
FAIL_OPEN_CONCLUSIONS = {"cancelled", "skipped", "failure", "timed_out", "action_required"}

# GitHub truncates a commit status description beyond this many characters.
STATUS_DESCRIPTION_MAX = 140
MAX_COLLECTION_PAGES = 5
MAX_COLLECTION_ITEMS = 500
MAX_JOB_PAGES = 3
GITHUB_ACTIONS_APP_ID = 15368
ACTIONS_JOB_URL_RE = re.compile(
    r"^https://github\.com/(?P<owner>[^/]+)/(?P<repo>[^/]+)/"
    r"actions/runs/(?P<run_id>[0-9]+)/job/(?P<job_id>[0-9]+)$"
)
NON_PR_EVENT = "__ignore_non_pr__"


@dataclass(frozen=True)
class SpokeRun:
    name: str
    conclusion: str | None
    status: str
    head_sha: str
    html_url: str
    run_id: int
    run_number: int = 0


def _paginate(path: str, token: str, collection_key: str) -> list[dict]:
    """Read a GitHub collection without trusting the first page's size."""
    items: list[dict] = []
    seen_ids: set[int] = set()
    expected_total: int | None = None
    for page in range(1, MAX_COLLECTION_PAGES + 1):
        separator = "&" if "?" in path else "?"
        data = gh_get(
            f"{path}{separator}per_page=100&page={page}",
            token,
        )
        if not isinstance(data, dict):
            raise ValueError("GitHub collection response is not an object")
        if collection_key not in data:
            raise ValueError(f"GitHub response is missing {collection_key!r}")
        batch = data[collection_key]
        if not isinstance(batch, list):
            raise ValueError(f"GitHub response field {collection_key!r} is not a list")
        total = data.get("total_count")
        if not isinstance(total, int) or isinstance(total, bool) or total < 0:
            raise ValueError("GitHub collection total_count is malformed")
        if expected_total is None:
            expected_total = total
            if total > MAX_COLLECTION_ITEMS:
                raise ValueError("GitHub collection exceeds the safe item bound")
        elif total != expected_total:
            raise ValueError("GitHub collection total_count changed between pages")
        for item in batch:
            if not isinstance(item, dict):
                raise ValueError("GitHub collection contains a malformed item")
            item_id = item.get("id")
            if not isinstance(item_id, int) or isinstance(item_id, bool) or item_id <= 0:
                raise ValueError("GitHub collection item has a malformed id")
            if item_id in seen_ids:
                raise ValueError("GitHub collection contains a duplicate id")
            seen_ids.add(item_id)
        if len(items) + len(batch) > total:
            raise ValueError("GitHub collection returned more items than total_count")
        items.extend(batch)
        if len(items) == total:
            return items
        if not batch or len(batch) < 100:
            raise ValueError("GitHub collection ended before total_count was reached")
    raise ValueError("GitHub collection exceeded the page bound")


def fetch_check_suites_for_sha(repo: str, head_sha: str, token: str) -> list[dict]:
    """Return all check suites recorded for an exact commit ref."""
    suites = _paginate(
        f"/repos/{repo}/commits/{head_sha}/check-suites", token, "check_suites"
    )
    if any(suite.get("head_sha") != head_sha for suite in suites):
        raise ValueError("check-suite response contains a wrong or missing head SHA")
    return suites


def fetch_check_runs_for_suite(repo: str, suite_id: int, token: str) -> list[dict]:
    """Return all check runs in one exact check suite."""
    return _paginate(
        f"/repos/{repo}/check-suites/{suite_id}/check-runs", token, "check_runs"
    )


def _parse_actions_job_url(url: object, repo: str) -> tuple[int, int] | None:
    if not isinstance(url, str):
        return None
    match = ACTIONS_JOB_URL_RE.fullmatch(url)
    if not match or f"{match['owner']}/{match['repo']}" != repo:
        return None
    return int(match["run_id"]), int(match["job_id"])


def _validate_current_pr(repo: str, run: dict, head_sha: str, token: str) -> str | None:
    """Validate one direct run against exactly one current same-repo PR."""
    if run.get("head_sha") != head_sha:
        return "run head is not the exact ref"
    event = run.get("event")
    if not isinstance(event, str) or not event:
        return "run event is missing or malformed"
    if event != "pull_request":
        return NON_PR_EVENT
    pull_requests = run.get("pull_requests")
    if (
        not isinstance(pull_requests, list)
        or len(pull_requests) != 1
        or not isinstance(pull_requests[0], dict)
    ):
        return "run has missing or ambiguous pull_request association"
    number = pull_requests[0].get("number")
    if not isinstance(number, int) or isinstance(number, bool) or number <= 0:
        return "run pull_request number is invalid"
    try:
        pr = gh_get(f"/repos/{repo}/pulls/{number}", token)
    except Exception as exc:  # fail closed; do not expose transport details
        return f"current pull_request lookup failed ({type(exc).__name__})"
    if not isinstance(pr, dict):
        return "current pull_request response is not an object"
    base = pr.get("base") or {}
    head = pr.get("head") or {}
    if not isinstance(base, dict) or not isinstance(head, dict):
        return "current pull_request base/head response is malformed"
    base_repo = (base.get("repo") or {}).get("full_name")
    head_repo = (head.get("repo") or {}).get("full_name")
    if (
        pr.get("state") != "open"
        or base.get("ref") != "dev"
        or base_repo != repo
        or not isinstance(head_repo, str)
        or not head_repo
        or head.get("sha") != head_sha
    ):
        return "current pull_request tuple is not the exact same-repo dev PR"
    return None


def supplement_unmatched_check_suites(
    repo: str,
    head_sha: str,
    runs: list[dict],
    token: str,
    *,
    on_skipped: str = "ignore",
    existing_spokes: dict[str, SpokeRun] | None = None,
) -> tuple[list[SpokeRun], list[tuple[str, str]], list[tuple[str, str]]]:
    """Recover exact GitHub Actions suites omitted by the runs endpoint.

    Returns synthetic successful spokes, bad evidence, and pending evidence.
    Any ambiguity is pending rather than success. This is intentionally only
    called by the live all-workflows gate; test payloads remain deterministic.

    A recovered run is evaluated with the same latest-run-per-workflow rule as
    the listed runs: when ``existing_spokes`` (or another recovered suite)
    already holds a newer ``run_number`` for the same workflow name, the older
    recovered run is dropped together with its bad and pending evidence, so a
    superseded cancelled run cannot fail a head whose newer run succeeded.
    """
    observed_suite_ids = {
        int(run["check_suite_id"])
        for run in runs
        if isinstance(run, dict)
        if isinstance(run.get("check_suite_id"), int)
        and not isinstance(run.get("check_suite_id"), bool)
    }
    try:
        suites = fetch_check_suites_for_sha(repo, head_sha, token)
    except Exception:
        return [], [], [("check-suites", "unavailable or malformed API evidence")]
    if not suites and observed_suite_ids:
        return [], [], [("check-suites", "empty despite observed workflow suite IDs")]

    candidates: list[
        tuple[SpokeRun, list[tuple[str, str]], list[tuple[str, str]]]
    ] = []
    bad: list[tuple[str, str]] = []
    pending: list[tuple[str, str]] = []
    for suite in suites:
        suite_id = suite.get("id")
        if (
            not isinstance(suite_id, int)
            or isinstance(suite_id, bool)
            or suite_id in observed_suite_ids
            or not isinstance(suite.get("app"), dict)
            or suite["app"].get("slug") != "github-actions"
        ):
            continue
        label = f"unmatched-check-suite:{suite_id}"
        if suite["app"].get("id") != GITHUB_ACTIONS_APP_ID:
            pending.append((label, "untrusted GitHub Actions app identity"))
            continue
        try:
            check_runs = fetch_check_runs_for_suite(repo, suite_id, token)
        except Exception:
            pending.append((label, "check-runs unavailable or malformed"))
            continue
        if not check_runs:
            pending.append((label, "no check-runs evidence"))
            continue

        direct_runs: dict[int, dict] = {}
        direct_run_errors: dict[int, str | None] = {}
        evidence_error: str | None = None
        ignore_suite = False
        for check_run in check_runs:
            check_app = check_run.get("app")
            check_suite = check_run.get("check_suite")
            if (
                not isinstance(check_app, dict)
                or check_app.get("slug") != "github-actions"
                or check_app.get("id") != GITHUB_ACTIONS_APP_ID
                or check_run.get("head_sha") != head_sha
                or not isinstance(check_suite, dict)
                or check_suite.get("id") != suite_id
            ):
                evidence_error = "check-run suite/app/head binding is invalid"
                break
            parsed = _parse_actions_job_url(check_run.get("details_url"), repo)
            if parsed is None:
                evidence_error = "check-run details URL is not a same-repo Actions job"
                break
            run_id, job_id = parsed
            if check_run.get("id") != job_id:
                evidence_error = "check-run ID does not match its Actions job URL"
                break
            try:
                direct_run = direct_runs.get(run_id)
                if direct_run is None:
                    direct_run = gh_get(f"/repos/{repo}/actions/runs/{run_id}", token)
                    direct_runs[run_id] = direct_run
            except Exception as exc:  # fail closed; no caller-controlled text
                evidence_error = f"direct Actions run lookup failed ({type(exc).__name__})"
                break
            if not isinstance(direct_run, dict):
                evidence_error = "direct Actions run response is malformed"
                break
            if direct_run.get("id") != run_id:
                evidence_error = "direct Actions run ID does not match the job URL"
                break
            repository = direct_run.get("repository")
            if isinstance(repository, dict):
                repository_name = repository.get("full_name")
            else:
                repository_name = repository
            if repository_name != repo:
                evidence_error = "direct Actions run repository is not canonical"
                break
            if direct_run.get("check_suite_id") != suite_id:
                evidence_error = "direct Actions run is bound to another check suite"
                break
            if run_id not in direct_run_errors:
                direct_run_errors[run_id] = _validate_current_pr(
                    repo, direct_run, head_sha, token
                )
            if direct_run_errors[run_id] == NON_PR_EVENT:
                ignore_suite = True
                break
            if direct_run_errors[run_id]:
                evidence_error = direct_run_errors[run_id]
                break

        if ignore_suite:
            continue

        run_names = {run.get("name") for run in direct_runs.values()}
        run_names.discard(None)
        if evidence_error or len(run_names) != 1 or len(direct_runs) != 1:
            pending.append((label, evidence_error or "ambiguous direct Actions runs"))
            continue
        name = next(iter(run_names))
        direct = next(iter(direct_runs.values()))
        run_number = direct.get("run_number")
        if (
            not isinstance(run_number, int)
            or isinstance(run_number, bool)
            or run_number <= 0
        ):
            # Without a trustworthy run_number the run cannot be ordered
            # against the listed runs, so it must not be dropped as stale.
            pending.append((label, "direct Actions run number is missing or invalid"))
            continue
        spoke = SpokeRun(
            name=name,
            conclusion=direct.get("conclusion"),
            status=str(direct.get("status", "")),
            head_sha=head_sha,
            html_url=str(direct.get("html_url", "")),
            run_id=run_id,
            run_number=run_number,
        )
        run_bad: list[tuple[str, str]] = []
        run_pending: list[tuple[str, str]] = []
        candidates.append((spoke, run_bad, run_pending))
        allowed_conclusions = {"success", "neutral"}
        if on_skipped == "ignore":
            allowed_conclusions.add("skipped")
        failed = [
            check_run
            for check_run in check_runs
            if check_run.get("status") == "completed"
            and check_run.get("conclusion") not in allowed_conclusions
        ]
        unfinished = [
            check_run for check_run in check_runs if check_run.get("status") != "completed"
        ]
        if failed:
            run_bad.append((name, "check-suite has non-success check-runs"))
        if unfinished:
            run_pending.append((name, "check-suite has queued or in-progress check-runs"))
        if (
            not failed
            and not unfinished
            and direct.get("status") != "completed"
        ):
            run_pending.append((name, "direct Actions run is not completed successfully"))
        direct_conclusion = direct.get("conclusion")
        skipped_ok = direct_conclusion == "skipped" and on_skipped == "ignore"
        if (
            not failed
            and not unfinished
            and direct.get("status") == "completed"
            and direct_conclusion not in {"success", "neutral"}
            and not skipped_ok
        ):
            run_bad.append((name, f"direct Actions run conclusion {direct_conclusion!r}"))

    latest: dict[
        str, tuple[SpokeRun, list[tuple[str, str]], list[tuple[str, str]]]
    ] = {}
    for spoke, run_bad, run_pending in candidates:
        listed = (existing_spokes or {}).get(spoke.name)
        if listed is not None and spoke.run_number < listed.run_number:
            continue
        previous = latest.get(spoke.name)
        if previous is None or spoke.run_number >= previous[0].run_number:
            latest[spoke.name] = (spoke, run_bad, run_pending)
    recovered: list[SpokeRun] = []
    for spoke, run_bad, run_pending in latest.values():
        recovered.append(spoke)
        bad.extend(run_bad)
        pending.extend(run_pending)
    return recovered, bad, pending


def gh_get(path: str, token: str, *, max_retries: int = 4) -> dict:
    url = f"{GITHUB_API}{path}"
    backoff = 1.0
    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {token}",
                "User-Agent": USER_AGENT,
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (403, 429) and attempt < max_retries - 1:
                reset = exc.headers.get("X-RateLimit-Reset")
                sleep_for = backoff
                if reset and reset.isdigit():
                    sleep_for = max(sleep_for, int(reset) - int(time.time()) + 1)
                time.sleep(min(sleep_for, 60))
                backoff *= 2
                continue
            raise
        except urllib.error.URLError as exc:
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(backoff)
                backoff *= 2
                continue
            raise
    raise RuntimeError(f"gh_get failed: {last_err}")


def fetch_runs_for_sha(repo: str, head_sha: str, token: str) -> list[dict]:
    # A PR head already carries ~55 runs; a single page of 100 would silently
    # drop the rest once the repository grows past that, and a dropped failed
    # run is a fail-open path. Walk every page.
    runs: list[dict] = []
    page = 1
    while True:
        query = urllib.parse.urlencode(
            {"head_sha": head_sha, "per_page": "100", "page": str(page)}
        )
        data = gh_get(f"/repos/{repo}/actions/runs?{query}", token)
        batch = list(data.get("workflow_runs", []))
        runs.extend(batch)
        if not batch or len(runs) >= int(data.get("total_count", 0)):
            return runs
        page += 1


def fetch_branch_head_sha(repo: str, branch: str, token: str) -> str:
    data = gh_get(f"/repos/{repo}/branches/{urllib.parse.quote(branch)}", token)
    return str(data["commit"]["sha"])


def fetch_jobs_for_run(repo: str, run_id: int, token: str) -> list[dict] | None:
    """Fetch a bounded set of jobs for a cancelled workflow run.

    Job inspection is intentionally only used for cancelled runs.  A normal
    gate evaluation therefore keeps its existing one-request-per-page cost;
    cancellation diagnostics fetch at most three pages (300 jobs).  If the
    response is malformed or larger than that bound, return ``None`` so the
    caller keeps the generic fail-closed diagnostic.
    """
    jobs: list[dict] = []
    for page in range(1, MAX_JOB_PAGES + 1):
        try:
            data = gh_get(
                f"/repos/{repo}/actions/runs/{run_id}/jobs"
                f"?per_page=100&page={page}",
                token,
            )
        except (
            KeyError,
            RuntimeError,
            TypeError,
            ValueError,
            urllib.error.HTTPError,
            urllib.error.URLError,
        ):
            return None
        if not isinstance(data, dict):
            return None
        batch = data.get("jobs")
        if not isinstance(batch, list) or not all(isinstance(job, dict) for job in batch):
            return None
        jobs.extend(batch)
        total_count = data.get("total_count")
        if isinstance(total_count, int):
            if len(jobs) >= total_count:
                return jobs
        if len(batch) < 100:
            return jobs
    # A full final page means there may be more jobs than we inspected.
    return None


def _runner_was_not_acquired(jobs: list[dict]) -> bool:
    """Return true only for an unambiguous runner-less cancellation.

    A successful/skipped job is harmless, but every non-success job must be a
    cancelled job whose API response explicitly says no runner was assigned
    and contains no executed steps.  Missing fields remain ambiguous and are
    deliberately treated as the existing generic failure.
    """
    non_success = [
        job
        for job in jobs
        if job.get("conclusion") not in {"success", "skipped", "neutral"}
    ]
    if not non_success:
        return False
    for job in non_success:
        if job.get("conclusion") != "cancelled":
            return False
        if "runner_name" not in job or "runner_id" not in job:
            return False
        if job["runner_name"] not in ("", None) or job["runner_id"] not in (0, None):
            return False
        if not isinstance(job.get("steps"), list) or job["steps"]:
            return False
    return True


def diagnose_runner_cancellations(
    repo: str,
    token: str,
    spokes: dict[str, SpokeRun],
    bad: list[tuple[str, str]],
) -> list[str]:
    """Identify failed spokes caused only by hosted-runner non-acquisition.

    A workflow can be ``failure`` because GitHub records a runner-less
    cancelled job as a failed run. Any API error, missing job data, mixed
    cancellation/failure, or ambiguous job shape returns no special
    diagnosis. The caller still reports the spoke as a non-success and
    therefore keeps the fail-closed verdict.
    """
    if not repo or not token:
        return []
    diagnosed: list[str] = []
    for name, conclusion in bad:
        if conclusion not in {"cancelled", "failure"} or name not in spokes:
            continue
        jobs = fetch_jobs_for_run(repo, spokes[name].run_id, token)
        if jobs is not None and _runner_was_not_acquired(jobs):
            diagnosed.append(name)
    return diagnosed


def pick_latest_per_workflow(
    runs: list[dict], monitored: list[str] | None, head_sha: str
) -> tuple[dict[str, SpokeRun], list[str]]:
    """Return (latest_run_per_workflow, missing_workflow_names).

    ``runs`` is the raw ``workflow_runs`` list from the REST API. We filter
    to entries whose ``head_sha`` matches and whose ``name`` is in
    ``monitored``, then keep the most recent ``run_number`` per workflow.
    Workflows that monitored expects but never appear are reported as
    missing — those are also a fail-open path (paths-filter skipped the
    workflow entirely, no run was queued). ``monitored=None`` keeps every
    workflow (``--all-workflows``) and reports nothing as missing.
    """
    best: dict[str, tuple[int, SpokeRun]] = {}
    for raw in runs:
        if raw.get("head_sha") != head_sha:
            continue
        name = raw.get("name")
        if monitored is not None and name not in monitored:
            continue
        run_number = int(raw.get("run_number", 0))
        candidate = SpokeRun(
            name=name,
            conclusion=raw.get("conclusion"),
            status=raw.get("status", ""),
            head_sha=raw["head_sha"],
            html_url=raw.get("html_url", ""),
            run_id=int(raw.get("id", 0)),
            run_number=run_number,
        )
        prev = best.get(name)
        if prev is None or run_number >= prev[0]:
            best[name] = (run_number, candidate)
    by_name = {name: run for name, (_, run) in best.items()}
    missing = sorted(set(monitored or []) - set(by_name))
    return by_name, missing


def classify(
    spokes: dict[str, SpokeRun],
    *,
    on_cancelled: str,
    on_skipped: str,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return ``(bad, pending)`` spoke lists.

    ``bad`` are spokes that must fail the gate. ``pending`` are spokes that
    have not reached ``status == "completed"`` yet.

    Pending is deliberately NOT a failure. The gate is triggered by
    ``workflow_run: completed`` on each monitored spoke, so by construction
    it fires while the *other* spokes are still running: every firing but
    the last one would see a pending spoke. Treating that as a failure made
    2-7 of the ~3-8 firings per push red (38 failure / 22 success over the
    60 runs preceding this fix) and buried genuine gate failures in noise.

    Deferring is safe because the last monitored spoke to complete always
    triggers a final firing, and at that point every other monitored spoke
    has completed — so the authoritative evaluation always happens. This is
    the same reasoning as the ``--branch-for-supersede`` escape hatch, which
    already covered the "head_sha is stale" case but not this one.
    """
    bad: list[tuple[str, str]] = []
    pending: list[tuple[str, str]] = []
    for name, run in spokes.items():
        if run.status != "completed":
            pending.append((name, f"still {run.status}"))
            continue
        conclusion = run.conclusion or "missing"
        if conclusion == "success":
            continue
        # `neutral` is a deliberate non-failure (a check that chose to
        # warn instead of fail), so it is not a fail-open conclusion.
        if conclusion == "neutral":
            continue
        if conclusion == "cancelled" and on_cancelled != "fail":
            continue
        if conclusion == "skipped" and on_skipped != "fail":
            continue
        if conclusion in FAIL_OPEN_CONCLUSIONS:
            bad.append((name, conclusion))
        elif conclusion != "success":
            bad.append((name, conclusion))
    return bad, pending


def format_diagnostic(
    head_sha: str,
    missing: list[str],
    bad: list[tuple[str, str]],
    spokes: dict[str, SpokeRun],
    exempt_missing: list[str] | None = None,
    pending: list[tuple[str, str]] | None = None,
    runner_unavailable: list[str] | None = None,
) -> str:
    deferred = bool(pending) and not missing and not bad
    heading = (
        "## Required status-check gate (deferred — spokes still running)"
        if deferred
        else "## Required status-check gate"
    )
    lines = [
        STICKY_MARKER,
        heading,
        "",
        f"Head SHA: `{head_sha[:7]}`",
        "",
    ]
    if missing:
        lines.append("**Missing spokes** (no run queued — paths filter or trigger gap):")
        for name in missing:
            lines.append(f"- `{name}`")
        lines.append("")
    if bad:
        lines.append("**Non-success spokes** (cancelled / skipped / failure / timed_out):")
        for name, reason in bad:
            url = spokes[name].html_url if name in spokes else ""
            suffix = f" — [run]({url})" if url else ""
            lines.append(f"- `{name}` → `{reason}`{suffix}")
        lines.append("")
    if runner_unavailable:
        count = len(runner_unavailable)
        plural = "workflow" if count == 1 else "workflows"
        lines.append(
            f"**Runner was not acquired ({count} {plural})** "
            "(cancelled before a runner started; still failing closed). "
            "`rerun-runner-cancels.yml` re-runs the failed jobs once on the "
            "first attempt when GitHub reports that no runner picked them up; "
            "an external macOS runner that is offline or busy "
            "(docs/ci/macos-runner-distribution.md) is not re-run. "
            "Otherwise re-run them by hand:"
        )
        for name in runner_unavailable:
            url = spokes[name].html_url if name in spokes else ""
            suffix = f" — [run]({url})" if url else ""
            lines.append(f"- `{name}` → `runner not acquired`{suffix}")
        lines.append("")
    if pending:
        lines.append(
            "**Spokes still running** (not a failure — the gate re-fires when "
            "each one completes):"
        )
        for name, reason in pending:
            url = spokes[name].html_url if name in spokes else ""
            suffix = f" — [run]({url})" if url else ""
            lines.append(f"- `{name}` → `{reason}`{suffix}")
        lines.append("")
    if exempt_missing:
        lines.append("**Paths-filtered spokes (intentionally not run on this push)**:")
        for name in exempt_missing:
            lines.append(f"- `{name}`")
        lines.append("")
    if deferred:
        lines.append(
            "Deferring: no spoke has failed so far. The final firing "
            "(triggered by the last monitored spoke to complete) is the "
            "authoritative evaluation."
        )
    elif not missing and not bad:
        if exempt_missing:
            # Don't emit the unqualified success line — it contradicts the
            # Paths-filtered section above (Copilot review on PR #587).
            lines.append(
                "All eligible spokes succeeded "
                "(paths-filtered spokes listed above did not run by design)."
            )
        else:
            lines.append("All monitored spokes succeeded.")
    return "\n".join(lines).rstrip() + "\n"


def format_deferred(head_sha: str, latest_sha: str) -> str:
    return (
        f"{STICKY_MARKER}\n"
        "## Required status-check gate (deferred)\n\n"
        f"Head SHA `{head_sha[:7]}` is no longer the branch tip "
        f"(latest: `{latest_sha[:7]}`). Waiting for the new commit's "
        "spoke runs to complete before re-evaluating.\n"
    )


def upsert_sticky_comment(repo: str, pr_number: int, body: str, token: str) -> None:
    comments = gh_get(
        f"/repos/{repo}/issues/{pr_number}/comments?per_page=100", token
    )
    target_id: int | None = None
    if isinstance(comments, list):
        for c in comments:
            if STICKY_MARKER in (c.get("body") or ""):
                target_id = int(c["id"])
                break
    payload = json.dumps({"body": body}).encode("utf-8")
    if target_id is None:
        url = f"{GITHUB_API}/repos/{repo}/issues/{pr_number}/comments"
        method = "POST"
    else:
        url = f"{GITHUB_API}/repos/{repo}/issues/comments/{target_id}"
        method = "PATCH"
    req = urllib.request.Request(
        url,
        data=payload,
        method=method,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    urllib.request.urlopen(req, timeout=30).close()


def post_commit_status(repo: str, sha: str, payload: dict, token: str) -> None:
    req = urllib.request.Request(
        f"{GITHUB_API}/repos/{repo}/statuses/{sha}",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    urllib.request.urlopen(req, timeout=30).close()


@dataclass(frozen=True)
class Verdict:
    state: str  # commit status state: success / failure / pending
    description: str
    body: str
    exit_code: int


def _summarise(
    state: str,
    count: int,
    names: list[str],
    runner_unavailable: list[str] | None = None,
) -> str:
    if state == "success":
        text = f"All {count} workflows succeeded"
    else:
        label = "failed" if state == "failure" else "waiting"
        # The runner note goes before the names: a long name list is cut at
        # STATUS_DESCRIPTION_MAX, and the note is what says a re-run fixes it.
        note = (
            f" ({len(runner_unavailable)} runner unavailable, rerun needed)"
            if runner_unavailable
            else ""
        )
        text = f"{len(names)} {label}{note}: " + ", ".join(names)
    if len(text) > STATUS_DESCRIPTION_MAX:
        text = text[: STATUS_DESCRIPTION_MAX - 3] + "..."
    return text


def parse_monitored(arg: str) -> list[str]:
    return [w.strip() for w in arg.split(",") if w.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    p.add_argument("--head-sha", required=True)
    p.add_argument(
        "--monitored",
        default="",
        help="Comma-separated list of spoke workflow names (case-sensitive).",
    )
    p.add_argument(
        "--all-workflows",
        action="store_true",
        help=(
            "Monitor every workflow run recorded for head-sha instead of "
            "--monitored. A run skipped as a whole (every job's `if:` false) "
            "passes; any other non-success conclusion fails."
        ),
    )
    p.add_argument(
        "--event",
        default="",
        help="Only count runs triggered by this event (e.g. pull_request).",
    )
    p.add_argument(
        "--exclude",
        default="",
        help="Comma-separated workflow names to leave out (the gate itself).",
    )
    p.add_argument(
        "--require-present",
        default="",
        help=(
            "Comma-separated workflows whose run must exist before the verdict "
            "can be success. Until then the verdict is pending: a firing right "
            "after the push can otherwise see only the fastest workflows."
        ),
    )
    p.add_argument(
        "--status-context",
        default="",
        help="If set, publish the verdict as a commit status with this context.",
    )
    p.add_argument("--target-url", default="", help="Link for the commit status.")
    p.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    p.add_argument("--on-cancelled", choices=["fail", "ignore"], default="fail")
    p.add_argument("--on-skipped", choices=["fail", "ignore"], default="fail")
    p.add_argument(
        "--paths-filtered",
        default="",
        help=(
            "Comma-separated list of monitored workflow names that have paths "
            "filters. If such a workflow is missing at head_sha (no run queued "
            "because the push diff didn't match its paths filter), treat it as "
            "OK instead of fail. The gate still fails if such a workflow DID "
            "run and produced cancelled/skipped/failure."
        ),
    )
    p.add_argument("--post-pr-comment", type=int, default=None)
    p.add_argument(
        "--branch-for-supersede",
        default="",
        help="If set, gate defers when head-sha != branch tip.",
    )
    p.add_argument(
        "--latest-sha-for-supersede",
        default="",
        help="Test hook: skip the branch-tip REST call.",
    )
    p.add_argument(
        "--runs-json",
        type=Path,
        default=None,
        help="Test hook: read workflow_runs JSON from a file instead of REST.",
    )
    p.add_argument(
        "--circleci-route-report",
        type=Path,
        default=None,
        help=(
            "Read the protected route verifier report. An enrolled route must "
            "contain a verified exact CircleCI receipt; missing or invalid "
            "evidence fails the aggregate gate."
        ),
    )
    p.add_argument(
        "--circleci-offload-report",
        type=Path,
        default=None,
        help=(
            "Read the report of scripts/check_circleci_offload.py: every Linux "
            "job a same-repository pull request runs on CircleCI must have "
            "succeeded on CircleCI or on Actions."
        ),
    )
    return p


def _load_runs(args: argparse.Namespace, token: str) -> list[dict] | None:
    if args.runs_json is not None:
        payload = json.loads(args.runs_json.read_text())
        return list(payload.get("workflow_runs", payload if isinstance(payload, list) else []))
    if not token or not args.repo:
        print("GITHUB_TOKEN and --repo (or GITHUB_REPOSITORY) required", file=sys.stderr)
        return None
    return fetch_runs_for_sha(args.repo, args.head_sha, token)


def _verdict(
    body: str,
    count: int,
    failed: list[str],
    pending: list[tuple[str, str]],
    runner_unavailable: list[str] | None = None,
) -> Verdict:
    if failed:
        state, names = "failure", failed
    elif pending:
        state, names = "pending", [name for name, _ in pending]
    else:
        state, names = "success", []
    # `pending` alone defers (exit 0); a real failure still fails the gate
    # immediately even while other spokes run, so the signal is not delayed.
    return Verdict(
        state=state,
        description=_summarise(
            state, count, sorted(names), runner_unavailable=runner_unavailable
        ),
        body=body,
        exit_code=1 if failed else 0,
    )


def _circleci_route_status(path: Path | None, head_sha: str) -> tuple[str, str | None]:
    """Return ``(ok|pending|failure, reason)`` for the route report."""
    if path is None:
        return "ok", None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return "failure", f"CircleCI route report is unavailable or malformed: {exc}"
    if not isinstance(report, dict):
        return "failure", "CircleCI route report is not an object"
    if report.get("head_sha") != head_sha:
        return "failure", "CircleCI route report head SHA does not match the gated head"
    if report.get("state") in {"not_enrolled", "pending"}:
        if report.get("state") == "pending":
            return "pending", str(report.get("reason") or "CircleCI route is pending")
        return "ok", None
    if (
        report.get("state") == "verified"
        and report.get("provider") == "circleci"
        and report.get("result") == "circleci_verified_exact_result"
    ):
        return "ok", None
    return "failure", str(report.get("reason") or "CircleCI route receipt was not verified")


def _circleci_offload_status(
    path: Path | None, head_sha: str
) -> list[tuple[str, str, str]]:
    """Return ``(state, name, reason)`` for the offload report's open items."""
    if path is None:
        return []
    name = "CircleCI offloaded jobs"
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return [("failure", name, f"offload report is unavailable or malformed: {exc}")]
    if not isinstance(report, dict) or report.get("head_sha") != head_sha:
        return [("failure", name, "offload report does not match the gated head")]
    state = report.get("state")
    if state == "ok":
        return []
    items = report.get("items")
    out: list[tuple[str, str, str]] = []
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict) and item.get("state") in {"pending", "failure"}:
                out.append((
                    str(item["state"]),
                    f"CircleCI {item.get('circleci_job', '?')}",
                    str(item.get("reason") or ""),
                ))
    if state in {"pending", "failure"} and not any(s == state for s, _, _ in out):
        out.append((state, name, str(report.get("reason") or state)))
    if state not in {"pending", "failure"}:
        out.append(("failure", name, f"offload report state {state!r} is unknown"))
    return out


def _evaluate_all_workflows(
    args: argparse.Namespace,
    runs: list[dict],
    *,
    repo: str = "",
    token: str = "",
) -> Verdict:
    excluded = set(parse_monitored(args.exclude))
    eligible = [
        r
        for r in runs
        if r.get("name") not in excluded and (not args.event or r.get("event") == args.event)
    ]
    spokes, _ = pick_latest_per_workflow(eligible, None, args.head_sha)
    supplemental_bad: list[tuple[str, str]] = []
    supplemental_pending: list[tuple[str, str]] = []
    if args.runs_json is None and repo and token:
        recovered, supplemental_bad, supplemental_pending = (
            supplement_unmatched_check_suites(
                repo,
                args.head_sha,
                runs,
                token,
                # Same policy as the classify() call below: a workflow whose
                # jobs were all skipped by `if:` is intentional here.
                on_skipped="ignore",
                existing_spokes=spokes,
            )
        )
        for run in recovered:
            previous = spokes.get(run.name)
            if previous is None or run.run_number >= previous.run_number:
                spokes[run.name] = run
    # A workflow skipped as a whole (all jobs' `if:` false) is intentional
    # here: unlike a named spoke, nothing says it should have run.
    bad, pending = classify(spokes, on_cancelled=args.on_cancelled, on_skipped="ignore")
    bad.extend(supplemental_bad)
    pending.extend(supplemental_pending)
    pending_by_name: dict[str, str] = {}
    for name, reason in pending:
        pending_by_name.setdefault(name, reason)
    pending = list(pending_by_name.items())
    runner_unavailable = diagnose_runner_cancellations(
        args.repo, token, spokes, bad
    )
    route_state, route_reason = _circleci_route_status(
        args.circleci_route_report, args.head_sha
    )
    if route_state == "failure":
        bad.append(("CircleCI Linux replacement", route_reason or "invalid route"))
    elif route_state == "pending":
        pending.append(("CircleCI Linux replacement", route_reason or "pending route"))
    for state, name, reason in _circleci_offload_status(
        args.circleci_offload_report, args.head_sha
    ):
        (bad if state == "failure" else pending).append((name, reason))
    absent = [n for n in parse_monitored(args.require_present) if n not in spokes]
    pending = pending + [(name, "no run yet") for name in absent]
    body = format_diagnostic(
        args.head_sha,
        [],
        bad,
        spokes,
        None,
        pending,
        runner_unavailable,
    )
    return _verdict(
        body,
        len(spokes),
        [name for name, _ in bad],
        pending,
        runner_unavailable,
    )


def evaluate(args: argparse.Namespace) -> Verdict | None:
    token = os.environ.get("GITHUB_TOKEN", "")
    if not args.all_workflows and not parse_monitored(args.monitored):
        print("--monitored is empty (or pass --all-workflows)", file=sys.stderr)
        return None
    runs = _load_runs(args, token)
    if runs is None:
        return None

    latest_sha = args.latest_sha_for_supersede
    if not latest_sha and args.branch_for_supersede and args.runs_json is None:
        latest_sha = fetch_branch_head_sha(args.repo, args.branch_for_supersede, token)
    if latest_sha and latest_sha != args.head_sha:
        body = format_deferred(args.head_sha, latest_sha)
        return Verdict("pending", "Superseded by a newer commit", body, 0)

    if args.all_workflows:
        return _evaluate_all_workflows(args, runs, repo=args.repo, token=token)

    monitored = parse_monitored(args.monitored)
    spokes, missing = pick_latest_per_workflow(runs, monitored, args.head_sha)
    paths_filtered = parse_monitored(args.paths_filtered) if args.paths_filtered else []
    exempt_missing = [m for m in missing if m in paths_filtered]
    missing = [m for m in missing if m not in paths_filtered]
    bad, pending = classify(
        spokes, on_cancelled=args.on_cancelled, on_skipped=args.on_skipped
    )
    runner_unavailable = diagnose_runner_cancellations(
        args.repo, token, spokes, bad
    )
    body = format_diagnostic(
        args.head_sha,
        missing,
        bad,
        spokes,
        exempt_missing,
        pending,
        runner_unavailable,
    )
    return _verdict(
        body,
        len(spokes),
        missing + [name for name, _ in bad],
        pending,
        runner_unavailable,
    )


def run(args: argparse.Namespace) -> int:
    verdict = evaluate(args)
    if verdict is None:
        return 2
    print(verdict.body)
    token = os.environ.get("GITHUB_TOKEN", "")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(verdict.body)
    if args.post_pr_comment and token and args.repo and args.runs_json is None:
        upsert_sticky_comment(args.repo, args.post_pr_comment, verdict.body, token)
    if args.status_context and token and args.repo:
        post_commit_status(
            args.repo,
            args.head_sha,
            {
                "state": verdict.state,
                "context": args.status_context,
                "description": verdict.description,
                "target_url": args.target_url,
            },
            token,
        )
    return verdict.exit_code


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
