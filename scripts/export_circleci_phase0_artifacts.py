#!/usr/bin/env python3
"""Export compact, tracked Phase 0 inventory and aggregate CSV artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml


class GitHubWorkflowLoader(yaml.SafeLoader):
    """SafeLoader with YAML 1.2-like handling for the GitHub ``on`` key."""


for first, resolvers in list(GitHubWorkflowLoader.yaml_implicit_resolvers.items()):
    GitHubWorkflowLoader.yaml_implicit_resolvers[first] = [
        (tag, regexp) for tag, regexp in resolvers if tag != "tag:yaml.org,2002:bool"
    ]


def compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def workflow_inventory(root: Path) -> list[dict[str, str]]:
    rows = []
    for path in sorted((root / ".github" / "workflows").glob("*.y*ml")):
        data = (
            yaml.load(path.read_text(encoding="utf-8"), Loader=GitHubWorkflowLoader)
            or {}
        )
        trigger = data.get("on", {})
        jobs = data.get("jobs", {}) or {}
        runners = {}
        matrices = {}
        needs = {}
        concurrency = {"workflow": data.get("concurrency")}
        cache_refs = []
        platform = {}
        for job_name, job in jobs.items():
            if not isinstance(job, dict):
                continue
            runners[job_name] = job.get("runs-on")
            matrices[job_name] = (job.get("strategy") or {}).get("matrix")
            needs[job_name] = job.get("needs")
            concurrency[job_name] = job.get("concurrency")
            platform[job_name] = {
                "runs-on": job.get("runs-on"),
                "if": job.get("if"),
                "matrix": (job.get("strategy") or {}).get("matrix"),
            }
            for step in job.get("steps", []) or []:
                if not isinstance(step, dict):
                    continue
                uses = str(step.get("uses", ""))
                if "actions/cache" in uses or "cache" in uses.lower():
                    cache_refs.append(f"{job_name}:{uses}")
        rows.append(
            {
                "path": str(path.relative_to(root)),
                "workflow_name": str(data.get("name", path.stem)),
                "triggers": compact(trigger),
                "jobs": compact(sorted(jobs)),
                "runners": compact(runners),
                "matrices": compact(matrices),
                "needs": compact(needs),
                "concurrency": compact(concurrency),
                "cache_refs": ";".join(sorted(cache_refs)),
                "platform_constraints": compact(platform),
            }
        )
    return rows


def write_inventory(root: Path, output: Path) -> None:
    rows = workflow_inventory(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    offset = (len(ordered) - 1) * fraction
    lower = int(offset)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (offset - lower)


def aggregate_rows(metrics_path: Path, label: str) -> list[dict[str, Any]]:
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    workflows = {str(row["id"]): row for row in data["workflows"]}
    runs_by_workflow: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in data["runs"]:
        runs_by_workflow[str(run.get("workflow_id"))].append(run)
    rows = []
    for workflow_id, runs in runs_by_workflow.items():
        elapsed = []
        for run in runs:
            if run.get("run_started_at") and run.get("updated_at"):
                elapsed.append(
                    (
                        parse_time(run["updated_at"])
                        - parse_time(run["run_started_at"])
                    ).total_seconds()
                )
        conclusions = Counter(str(run.get("conclusion")) for run in runs)
        workflow = workflows.get(workflow_id, {})
        rows.append(
            {
                "window": label,
                "workflow_id": workflow_id,
                "workflow_name": workflow.get("name", ""),
                "path": workflow.get("path", ""),
                "run_count": len(runs),
                "success": conclusions.get("success", 0),
                "failure": conclusions.get("failure", 0),
                "cancelled": conclusions.get("cancelled", 0),
                "skipped": conclusions.get("skipped", 0),
                "unfinished": conclusions.get("None", 0),
                "observed_elapsed_hours": round(sum(elapsed) / 3600, 3),
                "median_elapsed_seconds": round(statistics.median(elapsed), 3)
                if elapsed
                else "",
                "mean_elapsed_seconds": round(statistics.mean(elapsed), 3)
                if elapsed
                else "",
                "p95_elapsed_seconds": round(percentile(elapsed, 0.95), 3)
                if elapsed
                else "",
            }
        )
    return sorted(rows, key=lambda row: (row["window"], -row["observed_elapsed_hours"]))


def write_aggregates(metrics: list[tuple[Path, str]], output: Path) -> None:
    rows = [row for path, label in metrics for row in aggregate_rows(path, label)]
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def job_aggregate_rows(metrics_path: Path) -> list[dict[str, Any]]:
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    names = {str(row["id"]): row["name"] for row in data["workflows"]}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for jobs in data.get("jobs", {}).values():
        for job in jobs:
            key = (
                str(job.get("workflow_id")),
                names.get(str(job.get("workflow_id")), ""),
            )
            grouped[key].append(job)
    rows = []
    for (workflow_id, workflow_name), jobs in grouped.items():
        runtime = []
        queue = []
        for job in jobs:
            if (
                job.get("runner_name")
                and job.get("started_at")
                and job.get("completed_at")
                and job.get("conclusion") not in (None, "skipped")
            ):
                runtime.append(
                    (
                        parse_time(job["completed_at"]) - parse_time(job["started_at"])
                    ).total_seconds()
                )
            if (
                job.get("runner_name")
                and job.get("created_at")
                and job.get("started_at")
                and job.get("status") not in ("queued", "requested")
                and job["started_at"] != job["created_at"]
            ):
                queue.append(
                    (
                        parse_time(job["started_at"]) - parse_time(job["created_at"])
                    ).total_seconds()
                )
        conclusions = Counter(str(job.get("conclusion")) for job in jobs)
        rows.append(
            {
                "window": "7d-sampled",
                "workflow_id": workflow_id,
                "workflow_name": workflow_name,
                "job_count": len(jobs),
                "runner_jobs": sum(bool(job.get("runner_name")) for job in jobs),
                "unknown_runner_jobs": sum(
                    not bool(job.get("runner_name")) for job in jobs
                ),
                "success": conclusions.get("success", 0),
                "failure": conclusions.get("failure", 0),
                "cancelled": conclusions.get("cancelled", 0),
                "skipped": conclusions.get("skipped", 0),
                "unfinished": conclusions.get("None", 0),
                "runtime_mean_seconds": round(statistics.mean(runtime), 3)
                if runtime
                else "",
                "runtime_p50_seconds": round(statistics.median(runtime), 3)
                if runtime
                else "",
                "runtime_p95_seconds": round(percentile(runtime, 0.95), 3)
                if runtime
                else "",
                "queue_proxy_mean_seconds": round(statistics.mean(queue), 3)
                if queue
                else "",
                "queue_proxy_p50_seconds": round(statistics.median(queue), 3)
                if queue
                else "",
                "queue_proxy_p95_seconds": round(percentile(queue, 0.95), 3)
                if queue
                else "",
            }
        )
    return sorted(rows, key=lambda row: (-row["job_count"], row["workflow_name"]))


def write_job_aggregates(metrics_path: Path, output: Path) -> None:
    rows = job_aggregate_rows(metrics_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--inventory-output", type=Path, required=True)
    parser.add_argument("--aggregate-output", type=Path, required=True)
    parser.add_argument("--job-output", type=Path, required=True)
    parser.add_argument("--metrics7", type=Path, required=True)
    parser.add_argument("--metrics30", type=Path, required=True)
    args = parser.parse_args()
    write_inventory(args.repo_root, args.inventory_output)
    write_aggregates(
        [(args.metrics7, "7d"), (args.metrics30, "30d")], args.aggregate_output
    )
    write_job_aggregates(args.metrics7, args.job_output)
    print(f"inventory={args.inventory_output}")
    print(f"aggregates={args.aggregate_output}")
    print(f"job_aggregates={args.job_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
