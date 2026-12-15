#!/usr/bin/env python3
"""CI flake / cancel / skip observability snapshot (proposals §3.9 #1).

`docs/proposals/ci-expansion-2026-05.md` §3.9 #1 由来、 Top 10 外の CI
observability 拡張。 M1.1 cancelled baseline alarm が「個別 PR の cancelled
silent skip」 を gate するのに対し、 本 script は「過去 N 日の workflow run
を集計して flake / cancel / skip 比率を可視化する」 trend dashboard の data
layer を提供する。

機能:
  - `gh run list -L <N> --json conclusion,workflowName,status,createdAt` を
    実行し、 過去 ``--days`` (default 7) の run を workflow 単位に集計
  - 各 workflow について total / success / failure / cancelled / skipped
    count + cancellation_rate / failure_rate を算出
  - cancellation_rate > ``--cancel-threshold`` (default 0.10) の workflow を
    "flake watch" 候補として明示
  - 結果を JSON artifact (default ``/tmp/ci-observability.json``) に書き出し

Stdlib + ``gh`` CLI のみ。 GitHub-hosted runner では ``gh`` が pre-installed。
informational tier (PR を block せず、 schedule で trend を観測)。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import median
from typing import Any


def fetch_runs(limit: int) -> list[dict[str, Any]]:
    """Return up to ``limit`` recent runs via ``gh run list --json ...``."""
    cmd = [
        "gh",
        "run",
        "list",
        "-L",
        str(limit),
        "--json",
        "conclusion,workflowName,status,createdAt,updatedAt,headSha,event,databaseId,attempt",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def _fetch_json_lines(cmd: list[str], *, timeout: float = 5.0) -> list[dict[str, Any]]:
    """Run a paginated gh command whose jq output contains one JSON object per line."""
    result = subprocess.run(
        cmd, capture_output=True, text=True, check=True, timeout=timeout
    )
    objects: list[dict[str, Any]] = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError("gh returned a non-object JSON item")
        objects.append(value)
    return objects


def fetch_jobs(repo: str, run_id: int) -> list[dict[str, Any]]:
    """Fetch jobs for the latest attempt of one workflow run.

    GitHub's jobs endpoint returns the latest attempt by default. The run
    inventory still carries ``attempt`` so the snapshot can report which run
    attempt was sampled without mixing stale retry jobs into timing data.
    """
    return _fetch_json_lines(
        [
            "gh",
            "api",
            "--paginate",
            f"repos/{repo}/actions/runs/{run_id}/jobs?per_page=100",
            "--jq",
            ".jobs[]",
        ]
    )


def fetch_statuses(repo: str, head_sha: str) -> list[dict[str, Any]]:
    """Fetch the complete commit-status timeline for an exact PR head."""
    return _fetch_json_lines(
        [
            "gh",
            "api",
            "--paginate",
            f"repos/{repo}/commits/{head_sha}/statuses?per_page=100",
            "--jq",
            ".[]",
        ]
    )


def fetch_runs_for_head(repo: str, head_sha: str) -> list[dict[str, Any]]:
    """Refresh the complete PR-run inventory for one exact head SHA."""
    raw_runs = _fetch_json_lines(
        [
            "gh",
            "api",
            "--paginate",
            f"repos/{repo}/actions/runs?event=pull_request&head_sha={head_sha}&per_page=100",
            "--jq",
            ".workflow_runs[]",
        ]
    )
    normalized: list[dict[str, Any]] = []
    for run in raw_runs:
        item = {
            **run,
            "headSha": run.get("head_sha", run.get("headSha")),
            "workflowName": run.get("name", run.get("workflowName")),
            "databaseId": run.get("id", run.get("databaseId")),
            "createdAt": run.get("created_at", run.get("createdAt")),
            "updatedAt": run.get("updated_at", run.get("updatedAt")),
        }
        if item["headSha"] == head_sha:
            normalized.append(item)
    return normalized


def parse_github_time(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)
    except ValueError:
        return None


def nearest_rank(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile * len(ordered)))
    return round(ordered[rank - 1], 3)


def summarize_seconds(values: list[float]) -> dict[str, Any]:
    return {
        "sample_count": len(values),
        "median": round(median(values), 3) if values else None,
        "p95_nearest_rank": nearest_rank(values, 0.95),
    }


def _completed_at(run: dict[str, Any]) -> datetime | None:
    # The run-list endpoint exposes updatedAt rather than completedAt. For a
    # completed run, updatedAt is the closest available completion timestamp.
    return parse_github_time(run.get("updatedAt"))


def _status_time(status: dict[str, Any]) -> datetime | None:
    return parse_github_time(status.get("updated_at") or status.get("created_at"))


def _job_timing(job: dict[str, Any]) -> tuple[float | None, float | None]:
    created = parse_github_time(job.get("created_at"))
    started = parse_github_time(job.get("started_at"))
    completed = parse_github_time(job.get("completed_at"))
    wait = (started - created).total_seconds() if created and started else None
    execution = (completed - started).total_seconds() if started and completed else None
    if wait is not None and wait < 0:
        wait = None
    if execution is not None and execution < 0:
        execution = None
    return wait, execution


def _timing_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    waits: list[float] = []
    executions: list[float] = []
    observed_jobs = 0
    for record in records:
        runner_id = record.get("runner_id")
        has_runner = (
            isinstance(runner_id, int)
            and not isinstance(runner_id, bool)
            and runner_id > 0
        )
        steps = record.get("steps") or []
        has_step_execution = any(
            isinstance(step, dict)
            and parse_github_time(step.get("started_at"))
            and parse_github_time(step.get("completed_at"))
            for step in steps
        )
        if not (has_runner or has_step_execution):
            continue
        observed_jobs += 1
        wait, execution = _job_timing(record)
        if wait is not None:
            waits.append(wait)
        if execution is not None:
            executions.append(execution)
    return {
        "job_count": observed_jobs,
        "job_start_wait_seconds": summarize_seconds(waits),
        "job_execution_seconds": summarize_seconds(executions),
    }


def _pr_gate_samples(
    runs: list[dict[str, Any]],
    statuses_by_sha: dict[str, list[dict[str, Any]]],
    max_heads: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        if run.get("event") == "pull_request" and isinstance(run.get("headSha"), str):
            grouped[run["headSha"]].append(run)

    samples: list[dict[str, Any]] = []
    incomplete = 0
    for head_sha, head_runs in sorted(grouped.items()):
        if any(run.get("status") != "completed" for run in head_runs):
            incomplete += 1
            continue
        if any(_completed_at(run) is None for run in head_runs):
            incomplete += 1
            continue
        last_workflow = max(
            _completed_at(run) for run in head_runs if _completed_at(run)
        )
        gate_successes = [
            _status_time(status)
            for status in statuses_by_sha.get(head_sha, [])
            if status.get("context") == "required-gate/all-workflows"
            and status.get("state") == "success"
        ]
        valid_gate_successes = [
            gate for gate in gate_successes if gate and gate >= last_workflow
        ]
        if not valid_gate_successes:
            incomplete += 1
            continue
        samples.append(
            {
                "head_sha": head_sha,
                "workflow_runs": head_runs,
                "last_workflow_completed_at": last_workflow,
                "gate_succeeded_at": min(valid_gate_successes),
            }
        )

    truncated = max(0, len(samples) - max_heads)
    samples = samples[:max_heads]
    return samples, {
        "candidate_heads": len(grouped),
        "incomplete_heads": incomplete,
        "truncated_heads": truncated,
    }


def timing_snapshot(
    repo: str,
    runs: list[dict[str, Any]],
    *,
    max_heads: int = 10,
    max_workflow_runs: int = 60,
) -> dict[str, Any]:
    """Build timing metrics only from PR heads with a final required gate success."""
    pr_heads = {
        run.get("headSha")
        for run in runs
        if run.get("event") == "pull_request" and isinstance(run.get("headSha"), str)
    }
    latest_by_head = {
        sha: max(
            (_completed_at(run) for run in runs if run.get("headSha") == sha),
            default=datetime.min.replace(tzinfo=UTC),
        )
        for sha in pr_heads
    }
    sampled_heads = sorted(pr_heads, key=lambda sha: latest_by_head[sha], reverse=True)[
        :max_heads
    ]
    statuses_by_sha: dict[str, list[dict[str, Any]]] = {}
    inventory_by_sha: dict[str, list[dict[str, Any]]] = {}
    api_errors: list[str] = []
    for sha in sampled_heads:
        try:
            statuses_by_sha[sha] = fetch_statuses(repo, sha)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError):
            api_errors.append(f"statuses:{sha[:12]}")
        try:
            inventory_by_sha[sha] = fetch_runs_for_head(repo, sha)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError):
            # Do not fall back to the initially limited run list. It may omit
            # a workflow for this head and would make the required-gate delay
            # look exact when its latest-workflow boundary is incomplete.
            api_errors.append(f"runs:{sha[:12]}")
    sampled_runs = [
        run for sha in sampled_heads for run in inventory_by_sha.get(sha, [])
    ]
    samples, gate_counts = _pr_gate_samples(sampled_runs, statuses_by_sha, max_heads)
    all_jobs: list[dict[str, Any]] = []
    by_workflow: dict[str, list[dict[str, Any]]] = defaultdict(list)
    gate_delays: list[float] = []
    workflow_run_count = 0
    workflow_run_cap_reached = False
    for sample in samples:
        gate_delays.append(
            (
                sample["gate_succeeded_at"] - sample["last_workflow_completed_at"]
            ).total_seconds()
        )
        for run in sample["workflow_runs"]:
            if workflow_run_count >= max_workflow_runs:
                workflow_run_cap_reached = True
                break
            workflow_run_count += 1
            try:
                jobs = fetch_jobs(repo, int(run["databaseId"]))
            except (
                subprocess.CalledProcessError,
                subprocess.TimeoutExpired,
                ValueError,
            ):
                api_errors.append(f"jobs:{run.get('databaseId', 'unknown')}")
                continue
            all_jobs.extend(jobs)
            by_workflow[run.get("workflowName", "<unknown>")].extend(jobs)

    return {
        "definition": {
            "job_start_wait": "job.created_at to job.started_at; includes dependency/setup delay and runner queue, not pure runner allocation",
            "job_execution": "job.started_at to job.completed_at",
            "run_completion": "run.updatedAt is used as a completion proxy because the run-list endpoint omits completedAt",
            "retries": "jobs endpoint samples the latest attempt; never-started jobs are excluded unless real step timestamps exist",
            "required_gate": "exact required-gate/all-workflows success updated at or after the latest completed PR workflow run for the same head SHA",
            "percentile": "nearest-rank",
        },
        "required_gate": {
            **gate_counts,
            "eligible_heads": len(samples),
            "last_workflow_to_gate_seconds": summarize_seconds(gate_delays),
        },
        "workflow_run_sample_count": workflow_run_count,
        "all_jobs": _timing_summary(all_jobs),
        "by_workflow": {
            workflow: _timing_summary(jobs)
            for workflow, jobs in sorted(by_workflow.items())
        },
        "collection": {
            "runs_limit": len(runs),
            "max_heads": max_heads,
            "heads_not_sampled": max(0, len(pr_heads) - len(sampled_heads)),
            "max_workflow_runs": max_workflow_runs,
            "workflow_run_cap_reached": workflow_run_cap_reached,
            "statuses_paginated": True,
            "jobs_paginated": True,
            "head_run_inventory_refetched": True,
            "api_errors": api_errors,
            "partial": bool(
                api_errors
                or gate_counts["truncated_heads"]
                or workflow_run_cap_reached
                or len(pr_heads) > len(sampled_heads)
            ),
        },
    }


def filter_window(
    runs: list[dict[str, Any]], days: int, now: datetime | None = None
) -> list[dict[str, Any]]:
    cutoff = (now or datetime.now(tz=UTC)) - timedelta(days=days)
    out: list[dict[str, Any]] = []
    for r in runs:
        # createdAt is ISO-8601 e.g. "2026-05-18T11:14:46Z"
        dt = parse_github_time(r.get("createdAt"))
        if dt is None:
            continue
        if dt >= cutoff:
            out.append(r)
    return out


def aggregate(runs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    buckets: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "total": 0,
            "success": 0,
            "failure": 0,
            "cancelled": 0,
            "skipped": 0,
            "in_progress": 0,
            "other": 0,
        }
    )
    for r in runs:
        wf = r.get("workflowName", "<unknown>")
        conc = (r.get("conclusion") or "").lower() or "in_progress"
        if r.get("status") == "in_progress":
            buckets[wf]["in_progress"] += 1
        else:
            key = {
                "success": "success",
                "failure": "failure",
                "cancelled": "cancelled",
                "skipped": "skipped",
            }.get(conc, "other")
            buckets[wf][key] += 1
        buckets[wf]["total"] += 1
    out: dict[str, dict[str, Any]] = {}
    for wf, b in buckets.items():
        total = b["total"]
        out[wf] = {
            **b,
            "cancellation_rate": (b["cancelled"] / total) if total else 0.0,
            "failure_rate": (b["failure"] / total) if total else 0.0,
            "success_rate": (b["success"] / total) if total else 0.0,
        }
    return out


def flake_candidates(
    stats: dict[str, dict[str, Any]], cancel_threshold: float, min_runs: int
) -> list[str]:
    out: list[str] = []
    for wf, s in stats.items():
        if s["total"] < min_runs:
            continue
        if s["cancellation_rate"] > cancel_threshold:
            out.append(
                f"{wf}: cancelled {s['cancelled']}/{s['total']}"
                f" ({s['cancellation_rate']:.1%}) > {cancel_threshold:.0%} threshold"
            )
    return sorted(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit",
        type=int,
        default=1000,
        help="max runs fetched from gh (default 1000)",
    )
    parser.add_argument(
        "--days", type=int, default=7, help="window in days (default 7)"
    )
    parser.add_argument(
        "--cancel-threshold",
        type=float,
        default=0.10,
        help="flake-watch threshold for cancellation_rate (default 0.10)",
    )
    parser.add_argument(
        "--min-runs",
        type=int,
        default=5,
        help="ignore workflows with fewer total runs (default 5)",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("/tmp/ci-observability.json")
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="testing aid: read runs from a JSON file instead of running gh",
    )
    parser.add_argument(
        "--repo",
        default=os.environ.get("GITHUB_REPOSITORY", ""),
        help="owner/name used for PR gate and job timing metrics",
    )
    parser.add_argument(
        "--timing-max-heads",
        type=int,
        default=10,
        help="maximum eligible PR heads sampled for job timing (default 10)",
    )
    parser.add_argument(
        "--timing-max-workflow-runs",
        type=int,
        default=60,
        help="maximum workflow runs whose jobs are fetched (default 60)",
    )
    args = parser.parse_args()

    if args.input:
        runs_all = json.loads(args.input.read_text(encoding="utf-8"))
    else:
        try:
            runs_all = fetch_runs(args.limit)
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            print(f"[ERROR] gh CLI failed: {e}", file=sys.stderr)
            return 2

    window = filter_window(runs_all, days=args.days)
    stats = aggregate(window)
    flakes = flake_candidates(
        stats, cancel_threshold=args.cancel_threshold, min_runs=args.min_runs
    )
    snapshot = {
        "generated_at": datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "window_days": args.days,
        "total_runs_in_window": len(window),
        "workflows": stats,
        "flake_candidates": flakes,
        "cancel_threshold": args.cancel_threshold,
    }
    if args.repo and not args.input:
        try:
            snapshot["timing"] = timing_snapshot(
                args.repo,
                window,
                max_heads=args.timing_max_heads,
                max_workflow_runs=args.timing_max_workflow_runs,
            )
        except (subprocess.CalledProcessError, FileNotFoundError, ValueError) as exc:
            # The trend snapshot remains useful when the supplementary REST
            # evidence is unavailable. Record the gap instead of treating a
            # partial timing sample as a runner measurement.
            snapshot["timing"] = {
                "status": "unavailable",
                "error": type(exc).__name__,
                "definition": {
                    "job_start_wait": "not collected",
                    "job_execution": "not collected",
                },
            }
    else:
        snapshot["timing"] = {
            "status": "not_collected",
            "reason": "repo is missing or --input fixture mode is active",
        }
    args.output.write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"snapshot written: {args.output}")
    print(f"total runs (last {args.days}d): {len(window)}")
    if flakes:
        print(
            f"\nflake watch ({len(flakes)} workflow(s) over {args.cancel_threshold:.0%} cancel rate):"
        )
        for f in flakes:
            print(f"  - {f}")
    else:
        print("no flake watch candidates (informational tier).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
