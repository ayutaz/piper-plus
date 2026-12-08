#!/usr/bin/env python3
"""Collect GitHub Actions measurements for a CircleCI migration study.

The collector deliberately shells out to ``gh api`` rather than accepting a
token argument.  Authentication stays in the user's ``gh`` credential store
and is never written to the checkpoint or output.  Run metadata is collected
completely in date slices (splitting a slice again when GitHub reports the
1,000-result cap).  Jobs are sampled per workflow because one jobs request is
needed per workflow run; the sampled endpoint uses ``filter=all`` so rerun
attempts are not silently collapsed.

Example::

    python scripts/collect_github_actions_metrics.py \
      --repo ayutaz/piper-plus \
      --since 2026-11-09T00:00:00Z \
      --until 2026-12-08T23:59:59Z \
      --jobs-per-workflow 2 \
      --checkpoint /private/tmp/piper-plus-circleci.json \
      --output /private/tmp/piper-plus-circleci-final.json

The checkpoint is safe to resume after an API/rate-limit interruption.  The
output is measurement data, not a workflow or billing configuration.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any


API_PREFIX = "repos/{repo}"
PER_PAGE = 100
MAX_RESULTS_PER_QUERY = 1000


def parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp must include a timezone: {value}")
    return parsed.astimezone(UTC).replace(microsecond=0)


def timestamp(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def gh_json(endpoint: str) -> Any:
    proc = subprocess.run(
        ["gh", "api", endpoint, "--header", "Accept: application/vnd.github+json"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"gh api failed for {endpoint}: {detail}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid JSON from gh api for {endpoint}") from exc


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def load_state(
    path: Path | None, repo: str, since: datetime, until: datetime
) -> dict[str, Any]:
    if path and path.is_file():
        state = json.loads(path.read_text(encoding="utf-8"))
        expected = {
            "repo": repo,
            "since": timestamp(since),
            "until": timestamp(until),
        }
        if {key: state.get(key) for key in expected} != expected:
            raise SystemExit("checkpoint scope does not match --repo/--since/--until")
        return state
    return {
        "version": 1,
        "repo": repo,
        "since": timestamp(since),
        "until": timestamp(until),
        "completed_slices": {},
        "runs": {},
        "jobs": {},
        "errors": [],
    }


def checkpoint(path: Path | None, state: dict[str, Any]) -> None:
    if path:
        write_json(path, state)


def workflow_inventory(repo: str) -> list[dict[str, Any]]:
    workflows: list[dict[str, Any]] = []
    for page in range(1, 101):
        data = gh_json(
            f"{API_PREFIX.format(repo=repo)}/actions/workflows?per_page={PER_PAGE}&page={page}"
        )
        workflows.extend(data.get("workflows", []))
        if len(data.get("workflows", [])) < PER_PAGE:
            break
    return workflows


def fetch_page(repo: str, start: datetime, end: datetime, page: int) -> dict[str, Any]:
    # GitHub's created range is inclusive.  The caller passes an exclusive end.
    inclusive_end = end - timedelta(seconds=1)
    query = f"created={timestamp(start)}..{timestamp(inclusive_end)}"
    endpoint = f"{API_PREFIX.format(repo=repo)}/actions/runs?{query}&per_page={PER_PAGE}&page={page}"
    return gh_json(endpoint)


def compact_run(run: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "id",
        "workflow_id",
        "name",
        "path",
        "event",
        "status",
        "conclusion",
        "created_at",
        "run_started_at",
        "updated_at",
        "run_attempt",
        "head_branch",
        "head_sha",
    )
    return {key: run.get(key) for key in fields}


def collect_slice(repo: str, start: datetime, end: datetime) -> list[dict[str, Any]]:
    first = fetch_page(repo, start, end, 1)
    total = int(first.get("total_count", 0))
    if total >= MAX_RESULTS_PER_QUERY:
        duration = end - start
        if duration <= timedelta(minutes=1):
            raise RuntimeError(f"GitHub result cap remains at {timestamp(start)}")
        midpoint = start + duration / 2
        return collect_slice(repo, start, midpoint) + collect_slice(repo, midpoint, end)

    runs = list(first.get("workflow_runs", []))
    for page in range(2, (total + PER_PAGE - 1) // PER_PAGE + 1):
        runs.extend(fetch_page(repo, start, end, page).get("workflow_runs", []))
    return [compact_run(run) for run in runs]


def day_slices(since: datetime, until: datetime) -> list[tuple[datetime, datetime]]:
    slices = []
    cursor = since
    while cursor < until:
        end = min(cursor + timedelta(days=1), until)
        slices.append((cursor, end))
        cursor = end
    return slices


def compact_job(
    job: dict[str, Any], run_id: int, workflow_id: int | None
) -> dict[str, Any]:
    fields = (
        "id",
        "name",
        "status",
        "conclusion",
        "created_at",
        "started_at",
        "completed_at",
        "run_attempt",
        "runner_name",
        "runner_group_name",
        "labels",
        "workflow_name",
    )
    result = {key: job.get(key) for key in fields}
    result.update({"run_id": run_id, "workflow_id": workflow_id})
    return result


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    offset = (len(ordered) - 1) * fraction
    lower = int(offset)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (offset - lower)


def summarize_jobs(jobs_by_run: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    jobs = [job for run_jobs in jobs_by_run.values() for job in run_jobs]
    runner_jobs = [job for job in jobs if job.get("runner_name")]
    queue = []
    runtime = []
    for job in runner_jobs:
        created = job.get("created_at")
        started = job.get("started_at")
        completed = job.get("completed_at")
        if (
            created
            and started
            and job.get("status") not in ("queued", "requested")
            and started != created
        ):
            queue.append((parse_time(started) - parse_time(created)).total_seconds())
        if completed and started and job.get("conclusion") not in (None, "skipped"):
            runtime.append(
                (parse_time(completed) - parse_time(started)).total_seconds()
            )
    active_seconds = sum(runtime)
    sample_times = [
        parse_time(value)
        for job in jobs
        for value in (job.get("created_at"), job.get("completed_at"))
        if value
    ]
    sample_wall = (
        (max(sample_times) - min(sample_times)).total_seconds()
        if len(sample_times) > 1
        else None
    )
    return {
        "job_count": len(jobs),
        "status_counts": dict(Counter(job.get("status") for job in jobs)),
        "conclusion_counts": dict(Counter(job.get("conclusion") for job in jobs)),
        "runner_job_count": len(runner_jobs),
        "unknown_runner_job_count": len(jobs) - len(runner_jobs),
        "queue_proxy": {
            "definition": "created_at_to_started_at; runner_name present; non-queued; started_at != created_at",
            "count": len(queue),
            "mean_seconds": statistics.mean(queue) if queue else None,
            "p50_seconds": statistics.median(queue) if queue else None,
            "p95_seconds": percentile(queue, 0.95),
            "pure_runner_ready_queue": "unavailable from GitHub Actions API",
        },
        "runtime_seconds": {
            "definition": "started_at_to_completed_at; runner_name present; conclusion not null/skipped",
            "count": len(runtime),
            "mean_seconds": statistics.mean(runtime) if runtime else None,
            "p50_seconds": statistics.median(runtime) if runtime else None,
            "p95_seconds": percentile(runtime, 0.95),
        },
        "active_runner_seconds_sum": active_seconds,
        "sample_wall_seconds": sample_wall,
        "sample_occupancy_proxy": active_seconds / sample_wall if sample_wall else None,
        "cache_hit_measurement": "unavailable: cache step bytes/hit state are not retained in compact job records",
    }


def collect_jobs(repo: str, run: dict[str, Any]) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for page in range(1, 101):
        endpoint = (
            f"{API_PREFIX.format(repo=repo)}/actions/runs/{run['id']}/jobs"
            f"?filter=all&per_page={PER_PAGE}&page={page}"
        )
        data = gh_json(endpoint)
        batch = data.get("jobs", [])
        jobs.extend(
            compact_job(job, int(run["id"]), run.get("workflow_id")) for job in batch
        )
        if len(batch) < PER_PAGE:
            break
    return jobs


def summarize(state: dict[str, Any], workflows: list[dict[str, Any]]) -> dict[str, Any]:
    runs = list(state["runs"].values())
    by_workflow: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"runs": 0, "conclusions": Counter()}
    )
    for run in runs:
        key = str(run.get("workflow_id"))
        bucket = by_workflow[key]
        bucket["runs"] += 1
        bucket["conclusions"][str(run.get("conclusion"))] += 1

    ranked = []
    for workflow in workflows:
        key = str(workflow["id"])
        bucket = by_workflow.get(key, {"runs": 0, "conclusions": Counter()})
        durations = []
        queues = []
        for run in runs:
            if str(run.get("workflow_id")) != key:
                continue
            started = run.get("run_started_at")
            created = run.get("created_at")
            updated = run.get("updated_at")
            if started and updated:
                durations.append(
                    (parse_time(updated) - parse_time(started)).total_seconds()
                )
            if created and started:
                queues.append(
                    (parse_time(started) - parse_time(created)).total_seconds()
                )
        ranked.append(
            {
                "workflow_id": workflow["id"],
                "name": workflow["name"],
                "path": workflow["path"],
                "state": workflow["state"],
                "run_count": bucket["runs"],
                "conclusions": dict(bucket["conclusions"]),
                "median_elapsed_seconds": median(durations),
                "mean_elapsed_seconds": statistics.mean(durations)
                if durations
                else None,
                "p95_elapsed_seconds": percentile(durations, 0.95),
                "median_workflow_queue_seconds": median(queues),
                "sampled_job_runs": sum(
                    1
                    for run_id in state["jobs"]
                    if str(run_id)
                    in {str(r["id"]) for r in runs if str(r.get("workflow_id")) == key}
                ),
            }
        )
    ranked.sort(
        key=lambda row: (row["median_elapsed_seconds"] or 0) * row["run_count"],
        reverse=True,
    )
    return {
        "run_count": len(runs),
        "workflow_count": len(workflows),
        "workflow_ranking_by_observed_elapsed": ranked,
        "job_count_sampled": sum(len(jobs) for jobs in state["jobs"].values()),
        "job_measurements": summarize_jobs(state["jobs"]),
        "errors": state["errors"],
    }


def median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--since", required=True, type=parse_time)
    parser.add_argument("--until", required=True, type=parse_time)
    parser.add_argument("--jobs-per-workflow", type=int, default=0)
    parser.add_argument(
        "--refresh-jobs",
        action="store_true",
        help="discard sampled jobs in an existing checkpoint and collect them again",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.until <= args.since:
        parser.error("--until must be after --since")
    if args.jobs_per_workflow < 0:
        parser.error("--jobs-per-workflow must be non-negative")

    state = load_state(args.checkpoint, args.repo, args.since, args.until)
    if args.refresh_jobs:
        state["jobs"] = {}
    try:
        workflows = workflow_inventory(args.repo)
        for start, end in day_slices(args.since, args.until):
            key = f"{timestamp(start)}..{timestamp(end)}"
            if state["completed_slices"].get(key):
                continue
            runs = collect_slice(args.repo, start, end)
            for run in runs:
                state["runs"][str(run["id"])] = run
            state["completed_slices"][key] = len(runs)
            checkpoint(args.checkpoint, state)
            print(f"collected {key}: {len(runs)} runs", flush=True)

        if args.jobs_per_workflow:
            by_workflow: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for run in state["runs"].values():
                by_workflow[str(run.get("workflow_id"))].append(run)
            for workflow_id, runs in by_workflow.items():
                # Prefer a recent completed run. The newest run in a live
                # window is often still queued; sampling only it would turn
                # compute-duration measurement into right-censored data.
                candidates = sorted(
                    runs,
                    key=lambda item: (
                        item.get("conclusion") is not None,
                        item.get("created_at") or "",
                    ),
                    reverse=True,
                )
                for run in candidates[: args.jobs_per_workflow]:
                    run_id = str(run["id"])
                    if run_id in state["jobs"]:
                        continue
                    state["jobs"][run_id] = collect_jobs(args.repo, run)
                    checkpoint(args.checkpoint, state)
                    print(
                        f"collected jobs run={run_id} workflow={workflow_id}",
                        flush=True,
                    )
    except Exception as exc:
        state["errors"].append({"error": str(exc), "at": timestamp(datetime.now(UTC))})
        checkpoint(args.checkpoint, state)
        raise

    output = {
        "schema_version": 1,
        "repo": args.repo,
        "coverage": {
            "since": timestamp(args.since),
            "until": timestamp(args.until),
            "completed_slices": state["completed_slices"],
            "workflow_inventory_count": len(workflows),
            "jobs_filter": "all" if args.jobs_per_workflow else None,
            "jobs_per_workflow": args.jobs_per_workflow,
        },
        "workflows": workflows,
        "runs": list(state["runs"].values()),
        "jobs": state["jobs"],
        "summary": summarize(state, workflows),
        "errors": state["errors"],
    }
    write_json(args.output, output)
    print(json.dumps(output["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
