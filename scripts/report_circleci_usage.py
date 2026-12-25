#!/usr/bin/env python3
"""Report the CircleCI credits the pull request offload used.

Reads the public CircleCI API v2 of ``gh/ayutaz/piper-plus`` (no token is
needed for a public project): the pipelines created in the period, their
workflows, the jobs of each workflow and each job's details
(``/project/<slug>/job/<number>``). A job run's minutes come from the
details' ``duration`` (else ``started_at`` / ``stopped_at``) and its resource
class from the details' ``executor`` (the class it ran on). Without details
(``--no-job-details``, or the request failed) the class is the one the job
has in ``--config`` (``.circleci/pr-offload.yml`` by default):
``resource_class:`` under the job, else the ``resource_class:`` of the
executor named by ``executor:``, else ``medium`` (the CircleCI default). Only
Docker executors have a rate here; a machine / macOS run has an unknown rate.

CircleCI bills each job by the minute, rounded up, so the credits of a job
run are ``ceil(minutes) * credits_per_minute``; the minutes columns are the
unrounded sum. A job with no known class (not in the config and no details)
or a non-Docker executor is listed with an unknown rate and counted apart
from the totals.

The credits are scaled to a 30-day month by the effective length: from the
``created_at`` of the first pipeline in the period that ran a job to the end
of the period (with ``--since`` too), so the hours before the offload started
do not dilute the estimate. Under 24 hours the report warns that the
estimate is rough. The estimate is compared with ``--target`` and
``--budget``. Over the target, the jobs are listed by monthly credits as the
candidates to take out of ``.circleci/offload.toml``.

Exit code: 0, or 1 with ``--fail-over-budget`` when the monthly estimate is
over ``--budget``; 2 when the API cannot be read.

If ``CIRCLECI_TOKEN`` is set it is sent as the ``Circle-Token`` header; its
value is never printed.

Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path


API = "https://circleci.com/api/v2"
PROJECT_SLUG = "gh/ayutaz/piper-plus"
USER_AGENT = "piper-plus-ci-usage"
DEFAULT_CONFIG = ".circleci/pr-offload.yml"
DEFAULT_RESOURCE_CLASS = "medium"
MONTH_DAYS = 30

# Credits per minute of the Docker resource classes.
DOCKER_CREDITS_PER_MINUTE = {
    "small": 5,
    "medium": 10,
    "medium+": 15,
    "large": 20,
    "xlarge": 40,
    "2xlarge": 80,
    "2xlarge+": 100,
}

SUCCESS = {"success"}
FAILED = {"failed", "infrastructure_fail", "timedout"}

FetchJson = Callable[[str], dict]


class ApiError(RuntimeError):
    """The CircleCI API could not be read."""


class RequestLimitError(ApiError):
    """More requests were needed than ``--max-requests`` allows."""


# --------------------------------------------------------------------------
# config


def _strip_value(raw: str) -> str:
    value = re.sub(r"\s+#.*$", "", raw).strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    return value


def _top_level_blocks(text: str) -> dict[str, list[str]]:
    """Lines under each top-level key (``jobs:``, ``executors:``, ...)."""
    blocks: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            if current is not None:
                current.append(line)
            continue
        if not line[0].isspace():
            match = re.match(r"([A-Za-z0-9_.-]+):", line)
            current = blocks.setdefault(match.group(1), []) if match else None
            continue
        if current is not None:
            current.append(line)
    return blocks


def _entries(lines: list[str]) -> dict[str, list[str]]:
    """Children of a mapping block: name -> the lines under it."""
    indent = None
    for line in lines:
        if line.strip() and not line.lstrip().startswith("#"):
            indent = len(line) - len(line.lstrip())
            break
    entries: dict[str, list[str]] = {}
    if indent is None:
        return entries
    current: list[str] | None = None
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        level = len(line) - len(line.lstrip())
        if level == indent:
            match = re.match(r"([A-Za-z0-9_.+-]+):", stripped)
            current = entries.setdefault(match.group(1), []) if match else None
        elif level > indent and current is not None:
            current.append(line)
    return entries


def _direct_keys(lines: list[str]) -> dict[str, str | list[str]]:
    """Keys at the first indent of ``lines``; an empty value keeps its block."""
    children = _entries(lines)
    result: dict[str, str | list[str]] = {}
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        break
    else:
        return result
    for line in lines:
        if len(line) - len(line.lstrip()) != indent:
            continue
        match = re.match(r"([A-Za-z0-9_.+-]+):(.*)$", line.strip())
        if not match:
            continue
        key, raw = match.group(1), match.group(2)
        value = _strip_value(raw)
        result[key] = value if value else children.get(key, [])
    return result


def _executor_name(value: str | list[str]) -> str | None:
    if isinstance(value, str):
        return value or None
    name = _direct_keys(value).get("name")
    return name if isinstance(name, str) and name else None


def load_resource_classes(text: str) -> dict[str, str]:
    """Job name -> resource class, from a CircleCI config (line parsing)."""
    blocks = _top_level_blocks(text)
    executors: dict[str, str] = {}
    for name, lines in _entries(blocks.get("executors", [])).items():
        rc = _direct_keys(lines).get("resource_class")
        if isinstance(rc, str) and rc:
            executors[name] = rc
    classes: dict[str, str] = {}
    for name, lines in _entries(blocks.get("jobs", [])).items():
        keys = _direct_keys(lines)
        rc = keys.get("resource_class")
        if isinstance(rc, str) and rc:
            classes[name] = rc
            continue
        executor = _executor_name(keys.get("executor", ""))
        classes[name] = executors.get(executor or "", DEFAULT_RESOURCE_CLASS)
    return classes


# --------------------------------------------------------------------------
# HTTP


def make_fetcher(
    token: str | None = None,
    *,
    timeout: float = 30.0,
    retries: int = 3,
    max_requests: int = 2000,
    sleep: Callable[[float], None] | None = None,
    opener: Callable[..., object] | None = None,
) -> FetchJson:
    """A ``fetch_json(url)`` that retries, times out and counts requests."""
    count = 0
    do_sleep = sleep or time.sleep
    do_open = opener or urllib.request.urlopen

    def fetch_json(url: str) -> dict:
        nonlocal count
        last = ""
        for attempt in range(retries):
            if count >= max_requests:
                raise RequestLimitError(f"more than {max_requests} requests needed")
            count += 1
            headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
            if token:
                headers["Circle-Token"] = token
            request = urllib.request.Request(url, headers=headers)
            try:
                with do_open(request, timeout=timeout) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                last = f"HTTP {exc.code}"
                if exc.code != 429 and exc.code < 500:
                    break
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last = type(exc).__name__
            except json.JSONDecodeError:
                last = "invalid JSON"
            if attempt + 1 < retries:
                do_sleep(2**attempt)
        hint = "" if token else " (set CIRCLECI_TOKEN if the project is not public)"
        raise ApiError(f"GET {url} failed: {last}{hint}")

    return fetch_json


# --------------------------------------------------------------------------
# API walk


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def _paged(fetch_json: FetchJson, url: str, max_pages: int):
    """Items of a paged endpoint; yields ("truncated", None) at the page cap."""
    token = None
    for _ in range(max_pages):
        page_url = url
        if token:
            sep = "&" if "?" in url else "?"
            page_url = f"{url}{sep}page-token={urllib.parse.quote(token)}"
        data = fetch_json(page_url)
        yield from data.get("items") or []
        token = data.get("next_page_token")
        if not token:
            return
    yield None


@dataclass
class JobRun:
    name: str
    status: str
    minutes: float | None
    # From the job details (the class the run used); None: not known.
    resource_class: str | None = None
    executor_type: str | None = None


@dataclass
class Collected:
    runs: list[JobRun] = field(default_factory=list)
    pipelines: int = 0
    truncated: bool = False
    detail_failures: int = 0
    # created_at of the first (oldest) pipeline in the period that ran a job.
    first_job_at: datetime | None = None


def collect_jobs(
    fetch_json: FetchJson,
    since: datetime,
    until: datetime,
    *,
    project_slug: str = PROJECT_SLUG,
    max_pages: int = 50,
    job_details: bool = True,
) -> Collected:
    """Job runs of the pipelines created in [since, until)."""
    result = Collected()
    pipelines_url = f"{API}/project/{project_slug}/pipeline"
    for pipeline in _paged(fetch_json, pipelines_url, max_pages):
        if pipeline is None:
            result.truncated = True
            break
        created = parse_time(pipeline.get("created_at"))
        if created is None:
            continue
        if created < since:
            break
        if created >= until:
            continue
        result.pipelines += 1
        for workflow in _paged(
            fetch_json, f"{API}/pipeline/{pipeline['id']}/workflow", max_pages
        ):
            if workflow is None:
                result.truncated = True
                break
            for job in _paged(
                fetch_json, f"{API}/workflow/{workflow['id']}/job", max_pages
            ):
                if job is None:
                    result.truncated = True
                    break
                if job.get("type") == "approval":
                    continue
                started = parse_time(job.get("started_at"))
                stopped = parse_time(job.get("stopped_at"))
                minutes = None
                if started and stopped:
                    minutes = max((stopped - started).total_seconds(), 0.0) / 60.0
                run = JobRun(job.get("name", "?"), job.get("status", "?"), minutes)
                number = job.get("job_number")
                if job_details and number is not None and started:
                    _apply_details(fetch_json, project_slug, number, run, result)
                result.runs.append(run)
                if result.first_job_at is None or created < result.first_job_at:
                    result.first_job_at = created
    return result


def _apply_details(
    fetch_json: FetchJson,
    project_slug: str,
    number: int,
    run: JobRun,
    result: Collected,
) -> None:
    """Take the executor and duration of a job run from its details."""
    try:
        details = fetch_json(f"{API}/project/{project_slug}/job/{number}")
    except RequestLimitError:
        raise
    except ApiError:
        result.detail_failures += 1
        return
    executor = details.get("executor") or {}
    if executor.get("resource_class"):
        run.resource_class = executor["resource_class"]
        run.executor_type = executor.get("type")
    duration = details.get("duration")
    if isinstance(duration, (int, float)) and duration >= 0 and run.minutes is not None:
        run.minutes = duration / 60000.0


# --------------------------------------------------------------------------
# report


@dataclass
class JobSummary:
    name: str
    resource_class: str | None
    rate: int | None
    source: str  # "api" (job details), "config" or "none"
    runs: int = 0
    success: int = 0
    failed: int = 0
    other: int = 0
    timed: int = 0
    minutes: float = 0.0
    billed_minutes: int = 0

    @property
    def avg_minutes(self) -> float:
        return self.minutes / self.timed if self.timed else 0.0

    @property
    def credits(self) -> int | None:
        return None if self.rate is None else self.billed_minutes * self.rate


def _run_class(
    run: JobRun, classes: dict[str, str]
) -> tuple[str | None, int | None, str]:
    """Resource class, credits per minute and where the class came from."""
    if run.resource_class:
        docker = run.executor_type in (None, "docker")
        rate = DOCKER_CREDITS_PER_MINUTE.get(run.resource_class) if docker else None
        rc = (
            run.resource_class
            if docker
            else f"{run.executor_type} {run.resource_class}"
        )
        return rc, rate, "api"
    rc = classes.get(run.name)
    if rc is None:
        return None, None, "none"
    return rc, DOCKER_CREDITS_PER_MINUTE.get(rc), "config"


def summarize(runs: list[JobRun], classes: dict[str, str]) -> list[JobSummary]:
    """One row per job name and resource class (a class change splits it)."""
    jobs: dict[tuple[str, str | None], JobSummary] = {}
    for run in runs:
        rc, rate, source = _run_class(run, classes)
        summary = jobs.get((run.name, rc))
        if summary is None:
            summary = jobs[(run.name, rc)] = JobSummary(run.name, rc, rate, source)
        elif source == "api":
            summary.source = "api"
        summary.runs += 1
        if run.status in SUCCESS:
            summary.success += 1
        elif run.status in FAILED:
            summary.failed += 1
        else:
            summary.other += 1
        if run.minutes is not None:
            summary.timed += 1
            summary.minutes += run.minutes
            summary.billed_minutes += math.ceil(run.minutes)
    return sorted(
        jobs.values(), key=lambda s: (s.credits is None, -(s.credits or 0), s.name)
    )


def build_report(
    summaries: list[JobSummary],
    *,
    since: datetime,
    until: datetime,
    pipelines: int,
    truncated: bool,
    budget: int,
    target: int,
    detail_failures: int = 0,
    first_job_at: datetime | None = None,
) -> dict:
    days = max((until - since).total_seconds() / 86400.0, 1e-9)
    effective_since = max(since, first_job_at) if first_job_at else since
    # At least a minute, so a pipeline created at `until` cannot divide by 0.
    effective_hours = max((until - effective_since).total_seconds() / 3600.0, 1 / 60)
    scale = MONTH_DAYS * 24 / effective_hours
    jobs = []
    known_credits = 0
    unknown_minutes = 0.0
    for s in summaries:
        credits = s.credits
        if credits is None:
            unknown_minutes += s.minutes
        else:
            known_credits += credits
        jobs.append(
            {
                "job": s.name,
                "resource_class": s.resource_class,
                "class_source": s.source,
                "credits_per_minute": s.rate,
                "runs": s.runs,
                "success": s.success,
                "failed": s.failed,
                "other": s.other,
                "minutes": round(s.minutes, 2),
                "avg_minutes": round(s.avg_minutes, 2),
                "billed_minutes": s.billed_minutes,
                "credits": credits,
                "monthly_credits": None if credits is None else round(credits * scale),
            }
        )
    monthly = known_credits * scale
    candidates = []
    if monthly > target:
        candidates = [
            {
                "job": j["job"],
                "resource_class": j["resource_class"],
                "monthly_credits": j["monthly_credits"],
            }
            for j in sorted(jobs, key=lambda j: -(j["monthly_credits"] or 0))
            if j["monthly_credits"]
        ]
    return {
        "project": PROJECT_SLUG,
        "since": since.isoformat(),
        "until": until.isoformat(),
        "days": round(days, 3),
        "period_hours": round(days * 24, 2),
        "effective_since": effective_since.isoformat(),
        "effective_hours": round(effective_hours, 2),
        "short_period": effective_hours < 24,
        "pipelines": pipelines,
        "truncated": truncated,
        "detail_failures": detail_failures,
        "jobs": jobs,
        "total_credits": known_credits,
        "unknown_rate_minutes": round(unknown_minutes, 2),
        "monthly_credits": round(monthly),
        "target": target,
        "budget": budget,
        "target_percent": round(100.0 * monthly / target, 1) if target else None,
        "budget_percent": round(100.0 * monthly / budget, 1) if budget else None,
        "over_target": monthly > target,
        "over_budget": monthly > budget,
        "candidates": candidates,
    }


def _fmt(value) -> str:
    if value is None:
        return "?"
    if isinstance(value, float):
        return f"{value:.1f}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def render_markdown(report: dict) -> str:
    out = [
        f"## CircleCI usage of {report['project']}",
        "",
        (
            f"Period: {report['since']} to {report['until']} ({report['days']:g} days, "
            f"{report['pipelines']} pipelines)."
        ),
        "",
        (
            f"Effective length: {report['effective_hours']:.1f} hours, from the first "
            f"pipeline that ran a job ({report['effective_since']}) to the end of the "
            "period. The monthly figures are scaled by this length."
        ),
        "",
        (
            "| job | resource class | credits/min | runs | success | failed | other "
            "| minutes | avg min | credits | monthly credits |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for j in report["jobs"]:
        rc = j["resource_class"] or "not in config"
        if j["class_source"] == "config":
            rc += " (config)"
        if j["credits_per_minute"] is None:
            rc += " (unknown rate)"
        out.append(
            f"| {j['job']} | {rc} | {_fmt(j['credits_per_minute'])} | {j['runs']} "
            f"| {j['success']} | {j['failed']} | {j['other']} | {j['minutes']:.1f} "
            f"| {j['avg_minutes']:.1f} | {_fmt(j['credits'])} | {_fmt(j['monthly_credits'])} |"
        )
    out += [
        "",
        (
            "Credits are billed per job run as ceil(minutes) x credits/min (CircleCI "
            "rounds each job up to the minute); the minutes columns are the unrounded "
            "duration of the job details (else started_at to stopped_at). The resource "
            'class is the one the run used (job details); "(config)" marks a class '
            "read from the CircleCI config instead. Docker compute only (no storage or "
            "network). A job still running or never started has no minutes. Monthly = "
            f"credits x {MONTH_DAYS} x 24 / effective hours."
        ),
        "",
        f"- Total credits in the period: {report['total_credits']:,}",
        (
            f"- Monthly estimate: {report['monthly_credits']:,} credits "
            f"({_fmt(report['target_percent'])}% of the target {report['target']:,}, "
            f"{_fmt(report['budget_percent'])}% of the budget {report['budget']:,})"
        ),
    ]
    if report["short_period"]:
        out.append(
            f"- The effective length is under 24 hours ({report['effective_hours']:.1f} h): "
            "the monthly estimate is scaled from a short period and can be far off."
        )
    if report["unknown_rate_minutes"]:
        out.append(
            f"- Jobs with an unknown rate (no known class, or not Docker): "
            f"{report['unknown_rate_minutes']:.1f} minutes, not in the totals"
        )
    if report["truncated"]:
        out.append("- The page limit was reached: the period is not complete.")
    if report["detail_failures"]:
        out.append(
            f"- Job details could not be read for {report['detail_failures']} run(s); "
            "their class is from the config."
        )
    if report["candidates"]:
        out += [
            "",
            (
                "Over the target. Candidates to take out of .circleci/offload.toml "
                "(largest monthly credits first):"
            ),
            "",
        ]
        for c in report["candidates"]:
            out.append(
                f"1. {c['job']} ({c['resource_class']}): "
                f"{c['monthly_credits']:,} credits/month"
            )
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------
# CLI


def _parse_day(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def period(args: argparse.Namespace, now: datetime) -> tuple[datetime, datetime]:
    until = _parse_day(args.until) if args.until else now
    since = _parse_day(args.since) if args.since else until - timedelta(days=args.days)
    if since >= until:
        raise SystemExit("--since must be before --until")
    return since, until


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=7, help="period length (default 7)")
    parser.add_argument("--since", help="start, ISO date or time (UTC if no zone)")
    parser.add_argument("--until", help="end, ISO date or time (default now)")
    parser.add_argument(
        "--config",
        action="append",
        help=f"CircleCI config to read resource classes from (repeatable; default {DEFAULT_CONFIG})",
    )
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument(
        "--budget", type=int, default=400_000, help="monthly credits (default 400000)"
    )
    parser.add_argument(
        "--target", type=int, default=320_000, help="monthly aim (default 320000)"
    )
    parser.add_argument(
        "--fail-over-budget", action="store_true", help="exit 1 over --budget"
    )
    parser.add_argument("--project-slug", default=PROJECT_SLUG)
    parser.add_argument(
        "--max-pages", type=int, default=50, help="pages per listing (default 50)"
    )
    parser.add_argument(
        "--max-requests", type=int, default=5000, help="HTTP requests (default 5000)"
    )
    parser.add_argument(
        "--no-job-details",
        action="store_true",
        help="do not read each job's details (class from --config, fewer requests)",
    )
    parser.add_argument(
        "--timeout", type=float, default=30.0, help="seconds per request"
    )
    return parser


def main(
    argv: list[str] | None = None,
    *,
    fetch_json: FetchJson | None = None,
    now: datetime | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    since, until = period(args, now or datetime.now(UTC))
    classes: dict[str, str] = {}
    for path in args.config or [DEFAULT_CONFIG]:
        classes.update(load_resource_classes(Path(path).read_text(encoding="utf-8")))
    if fetch_json is None:
        fetch_json = make_fetcher(
            os.environ.get("CIRCLECI_TOKEN") or None,
            timeout=args.timeout,
            max_requests=args.max_requests,
        )
    try:
        collected = collect_jobs(
            fetch_json,
            since,
            until,
            project_slug=args.project_slug,
            max_pages=args.max_pages,
            job_details=not args.no_job_details,
        )
    except ApiError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    report = build_report(
        summarize(collected.runs, classes),
        since=since,
        until=until,
        pipelines=collected.pipelines,
        truncated=collected.truncated,
        detail_failures=collected.detail_failures,
        first_job_at=collected.first_job_at,
        budget=args.budget,
        target=args.target,
    )
    if args.format == "json":
        print(json.dumps(report, indent=2))
    else:
        print(render_markdown(report), end="")
    if args.fail_over_budget and report["over_budget"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
