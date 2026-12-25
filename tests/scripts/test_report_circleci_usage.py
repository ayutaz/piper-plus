"""Tests for scripts/report_circleci_usage.py (HTTP replaced by a fake)."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import urllib.error
from datetime import UTC, datetime
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
API = "https://circleci.com/api/v2"
PIPELINES = f"{API}/project/gh/ayutaz/piper-plus/pipeline"
NOW = datetime(2026, 12, 25, tzinfo=UTC)

CONFIG = """\
version: 2.1

executors:
  python:
    docker:
      - image: cimg/python:3.13-node
    resource_class: small  # cheap
    working_directory: ~/piper-plus

jobs:
  via-executor:
    executor: python
    steps:
      - run:
          name: resource_class: large is not this job's key
          command: echo resource_class: xlarge
  direct:
    docker:
      - image: cimg/base:2026.11-24.04
    resource_class: "large"
  mapping-executor:
    executor:
      name: python
  no-class:
    docker:
      - image: cimg/base:2026.11-24.04

workflows:
  pr-offload:
    jobs:
      - direct
"""


def _load(name: str):
    spec = importlib.util.spec_from_file_location(
        name, REPO_ROOT / "scripts" / f"{name}.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def usage():
    return _load("report_circleci_usage")


@pytest.fixture
def config_file(tmp_path):
    path = tmp_path / "pr-offload.yml"
    path.write_text(CONFIG, encoding="utf-8")
    return path


def _job(name, start, seconds, status="success", type_="build"):
    started = f"2026-12-{start}Z"
    item = {"name": name, "status": status, "type": type_, "started_at": started}
    if seconds is not None:
        stopped = (
            datetime.fromisoformat(started.replace("Z", "+00:00")).timestamp() + seconds
        )
        item["stopped_at"] = (
            datetime.fromtimestamp(stopped, UTC).isoformat().replace("+00:00", "Z")
        )
    return item


class FakeApi:
    """Routes the URLs the script requests to canned pages."""

    def __init__(self, pages: dict[str, dict]):
        self.pages = pages
        self.requested: list[str] = []

    def __call__(self, url: str) -> dict:
        self.requested.append(url)
        page = self.pages[url]
        if isinstance(page, Exception):
            raise page
        return page


def _api(pipelines_pages, workflows, jobs):
    pages = {}
    for i, page in enumerate(pipelines_pages):
        url = PIPELINES if i == 0 else f"{PIPELINES}?page-token=p{i}"
        token = f"p{i + 1}" if i + 1 < len(pipelines_pages) else None
        pages[url] = {"items": page, "next_page_token": token}
    for pid, wids in workflows.items():
        pages[f"{API}/pipeline/{pid}/workflow"] = {
            "items": [{"id": w} for w in wids],
            "next_page_token": None,
        }
    for wid, items in jobs.items():
        pages[f"{API}/workflow/{wid}/job"] = {"items": items, "next_page_token": None}
    return FakeApi(pages)


def _pipeline(pid, created):
    return {"id": pid, "created_at": created}


def _standard_api():
    return _api(
        [
            [
                _pipeline("p-new", "2026-12-24T10:00:00Z"),
                _pipeline("p-mid", "2026-12-23T10:00:00Z"),
            ],
            [
                _pipeline("p-in", "2026-12-22T10:00:00Z"),
                _pipeline("p-old", "2026-12-10T10:00:00Z"),
            ],
            [_pipeline("p-never", "2026-12-01T10:00:00Z")],
        ],
        {"p-new": ["w1"], "p-mid": ["w2"], "p-in": ["w3"]},
        {
            # 61 s bills 2 minutes; 60 s bills 1.
            "w1": [
                _job("direct", "24T10:00:00", 61),
                _job("via-executor", "24T10:00:00", 60),
            ],
            "w2": [
                _job("direct", "23T10:00:00", 30, status="failed"),
                _job("gone-job", "23T10:00:00", 120),
                _job("hold", "23T10:00:00", None, status="on_hold", type_="approval"),
            ],
            "w3": [_job("via-executor", "22T10:00:00", None, status="running")],
        },
    )


# --------------------------------------------------------------------------
# config


def test_resource_classes_from_job_executor_and_default(usage):
    classes = usage.load_resource_classes(CONFIG)
    assert classes == {
        "via-executor": "small",
        "direct": "large",
        "mapping-executor": "small",
        "no-class": "medium",
    }


def test_repository_config_parses(usage):
    classes = usage.load_resource_classes(
        (REPO_ROOT / ".circleci/pr-offload.yml").read_text(encoding="utf-8")
    )
    assert classes, "no job found in .circleci/pr-offload.yml"
    for rc in classes.values():
        assert rc in usage.DOCKER_CREDITS_PER_MINUTE


# --------------------------------------------------------------------------
# API walk


def test_pages_until_a_pipeline_is_older_than_the_period(usage):
    api = _standard_api()
    since = datetime(2026, 12, 18, tzinfo=UTC)
    collected = usage.collect_jobs(api, since, NOW)
    assert collected.pipelines == 3
    assert f"{PIPELINES}?page-token=p1" in api.requested
    # p-old ends the walk: the third page and p-old's workflows are not read.
    assert f"{PIPELINES}?page-token=p2" not in api.requested
    assert not any("p-old" in url for url in api.requested)
    assert not collected.truncated


def test_pipelines_after_until_are_skipped(usage):
    api = _standard_api()
    collected = usage.collect_jobs(
        api, datetime(2026, 12, 18, tzinfo=UTC), datetime(2026, 12, 24, tzinfo=UTC)
    )
    assert collected.pipelines == 2
    assert not any("p-new" in url for url in api.requested)


def test_page_cap_marks_the_report_truncated(usage):
    api = _standard_api()
    collected = usage.collect_jobs(
        api, datetime(2026, 12, 1, tzinfo=UTC), NOW, max_pages=1
    )
    assert collected.truncated


def test_job_minutes_and_approval_jobs(usage):
    collected = usage.collect_jobs(
        _standard_api(), datetime(2026, 12, 18, tzinfo=UTC), NOW
    )
    names = [r.name for r in collected.runs]
    assert "hold" not in names
    by = {(r.name, r.status): r.minutes for r in collected.runs}
    assert by[("direct", "success")] == pytest.approx(61 / 60)
    assert by[("via-executor", "running")] is None


# --------------------------------------------------------------------------
# report


def _report(usage, api=None, **kwargs):
    since = datetime(2026, 12, 22, tzinfo=UTC)
    collected = usage.collect_jobs(api or _standard_api(), since, NOW)
    summaries = usage.summarize(collected.runs, usage.load_resource_classes(CONFIG))
    args = {"budget": 400_000, "target": 320_000} | kwargs
    return usage.build_report(
        summaries,
        since=since,
        until=NOW,
        pipelines=collected.pipelines,
        truncated=collected.truncated,
        **args,
    )


def test_credits_are_ceil_minutes_per_job_run(usage):
    report = _report(usage)
    jobs = {j["job"]: j for j in report["jobs"]}
    # direct (large, 20/min): ceil(61 s)=2 + ceil(30 s)=1 -> 3 minutes -> 60.
    assert jobs["direct"]["billed_minutes"] == 3
    assert jobs["direct"]["credits"] == 60
    assert jobs["direct"]["success"] == 1 and jobs["direct"]["failed"] == 1
    assert jobs["direct"]["minutes"] == pytest.approx(91 / 60, abs=0.01)
    # via-executor (small via the executor, 5/min): 1 minute; the running run has none.
    assert jobs["via-executor"]["resource_class"] == "small"
    assert jobs["via-executor"]["credits"] == 5
    assert jobs["via-executor"]["runs"] == 2 and jobs["via-executor"]["other"] == 1
    assert jobs["via-executor"]["avg_minutes"] == 1.0


def test_unknown_job_is_listed_but_not_in_the_total(usage):
    report = _report(usage)
    gone = next(j for j in report["jobs"] if j["job"] == "gone-job")
    assert gone["credits"] is None and gone["monthly_credits"] is None
    assert report["total_credits"] == 65
    assert report["unknown_rate_minutes"] == 2.0
    assert report["jobs"][-1]["job"] == "gone-job"


def test_monthly_scaling_and_percentages(usage):
    report = _report(usage)  # 3 days -> x10
    assert report["days"] == 3
    assert report["monthly_credits"] == 650
    assert report["jobs"][0]["monthly_credits"] == 600
    assert report["target_percent"] == pytest.approx(100 * 650 / 320_000, abs=0.1)
    assert not report["over_target"] and report["candidates"] == []


def test_over_target_lists_candidates_by_monthly_credits(usage):
    report = _report(usage, target=100, budget=1000)
    assert report["over_target"] and not report["over_budget"]
    assert [c["job"] for c in report["candidates"]] == ["direct", "via-executor"]
    assert report["candidates"][0] == {
        "job": "direct",
        "resource_class": "large",
        "monthly_credits": 600,
    }
    text = usage.render_markdown(report)
    assert "Candidates to take out" in text
    assert text.index("1. direct") < text.index("1. via-executor")


def test_markdown_table_and_note(usage):
    text = usage.render_markdown(_report(usage))
    assert "| direct | large (config) | 20 | 2 | 1 | 1 | 0 |" in text
    assert "| gone-job | not in config (unknown rate) | ? |" in text
    assert "ceil(minutes) x credits/min" in text
    assert "not in the totals" in text


# --------------------------------------------------------------------------
# CLI


def test_main_json_output(usage, config_file, capsys):
    rc = usage.main(
        ["--days", "3", "--config", str(config_file), "--format", "json"],
        fetch_json=_standard_api(),
        now=NOW,
    )
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["total_credits"] == 65
    assert data["pipelines"] == 3


def test_main_since_until(usage, config_file, capsys):
    rc = usage.main(
        [
            "--since",
            "2026-12-23",
            "--until",
            "2026-12-24",
            "--config",
            str(config_file),
            "--format",
            "json",
        ],
        fetch_json=_standard_api(),
    )
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["pipelines"] == 1 and data["days"] == 1


def test_fail_over_budget_exit_code(usage, config_file, capsys):
    argv = [
        "--days",
        "3",
        "--config",
        str(config_file),
        "--budget",
        "100",
        "--target",
        "50",
    ]
    assert usage.main(argv, fetch_json=_standard_api(), now=NOW) == 0
    assert (
        usage.main([*argv, "--fail-over-budget"], fetch_json=_standard_api(), now=NOW)
        == 1
    )
    assert (
        usage.main(
            ["--days", "3", "--config", str(config_file), "--fail-over-budget"],
            fetch_json=_standard_api(),
            now=NOW,
        )
        == 0
    )
    capsys.readouterr()


def test_api_error_exits_2(usage, config_file, capsys):
    def broken(url):
        raise usage.ApiError(f"GET {url} failed: HTTP 404")

    assert usage.main(["--config", str(config_file)], fetch_json=broken, now=NOW) == 2
    assert "HTTP 404" in capsys.readouterr().err


# --------------------------------------------------------------------------
# HTTP fetcher


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


SECRET = "s3cr3t-token-value"


def test_fetcher_sends_token_header_and_user_agent(usage):
    seen = []

    def opener(request, timeout):
        seen.append((dict(request.header_items()), timeout))
        return _Response(b'{"items": []}')

    fetch = usage.make_fetcher(SECRET, timeout=5, opener=opener, sleep=lambda _s: None)
    assert fetch("https://example.invalid/x") == {"items": []}
    headers, timeout = seen[0]
    assert headers["Circle-token"] == SECRET
    assert headers["User-agent"] == "piper-plus-ci-usage"
    assert timeout == 5


def test_fetcher_without_token_sends_no_token_header(usage):
    seen = []

    def opener(request, timeout):
        seen.append(dict(request.header_items()))
        return _Response(b"{}")

    usage.make_fetcher(None, opener=opener)("https://example.invalid/x")
    assert "Circle-token" not in seen[0]


def test_fetcher_retries_then_fails_without_leaking_the_token(
    usage, config_file, capsys, monkeypatch
):
    calls = []

    def opener(request, timeout):
        calls.append(1)
        raise urllib.error.HTTPError(request.full_url, 503, "busy", {}, None)

    fetch = usage.make_fetcher(SECRET, retries=3, opener=opener, sleep=lambda _s: None)
    with pytest.raises(usage.ApiError) as excinfo:
        fetch("https://example.invalid/x")
    assert len(calls) == 3
    assert SECRET not in str(excinfo.value)

    monkeypatch.setenv("CIRCLECI_TOKEN", SECRET)
    monkeypatch.setattr(usage.urllib.request, "urlopen", opener)
    monkeypatch.setattr(usage.time, "sleep", lambda _s: None)
    assert usage.main(["--config", str(config_file)], now=NOW) == 2
    out = capsys.readouterr()
    assert SECRET not in out.out and SECRET not in out.err


def test_fetcher_does_not_retry_a_client_error(usage):
    calls = []

    def opener(request, timeout):
        calls.append(1)
        raise urllib.error.HTTPError(request.full_url, 404, "missing", {}, None)

    with pytest.raises(usage.ApiError, match="CIRCLECI_TOKEN"):
        usage.make_fetcher(None, opener=opener, sleep=lambda _s: None)(
            "https://example.invalid/x"
        )
    assert len(calls) == 1


def test_fetcher_request_limit(usage):
    fetch = usage.make_fetcher(
        None, max_requests=1, opener=lambda r, timeout: _Response(b"{}")
    )
    fetch("https://example.invalid/a")
    with pytest.raises(usage.RequestLimitError):
        fetch("https://example.invalid/b")


def test_token_not_in_successful_output(usage, config_file, capsys, monkeypatch):
    monkeypatch.setenv("CIRCLECI_TOKEN", SECRET)
    api = _standard_api()

    def opener(request, timeout):
        return _Response(json.dumps(api(request.full_url)).encode())

    monkeypatch.setattr(usage.urllib.request, "urlopen", opener)
    for fmt in ("markdown", "json"):
        assert (
            usage.main(
                ["--days", "3", "--config", str(config_file), "--format", fmt], now=NOW
            )
            == 0
        )
        out = capsys.readouterr()
        assert SECRET not in out.out and SECRET not in out.err


# --------------------------------------------------------------------------
# job details (the class a run used)

DETAIL = f"{API}/project/gh/ayutaz/piper-plus/job"


def _details_api(usage, details):
    """One pipeline whose jobs have job numbers; ``details`` by number."""
    jobs = [
        # via-executor is small in the config; the details say large.
        _job("via-executor", "24T10:00:00", 30) | {"job_number": 1},
        # A second run on the config's class (details have no executor).
        _job("via-executor", "24T10:00:00", 30) | {"job_number": 2},
        _job("gone-job", "24T10:00:00", 120) | {"job_number": 3},
        _job("mac-job", "24T10:00:00", 60) | {"job_number": 4},
        # Never started: no details are read.
        {"name": "direct", "status": "blocked", "type": "build", "job_number": 5},
    ]
    api = _api(
        [[_pipeline("p1", "2026-12-24T09:00:00Z")]], {"p1": ["w1"]}, {"w1": jobs}
    )
    for number, page in details.items():
        api.pages[f"{DETAIL}/{number}"] = page
    return api


def _standard_details(usage):
    return {
        1: {
            "executor": {"resource_class": "large", "type": "docker"},
            "duration": 150_000,
        },
        2: {"duration": 30_000},
        3: {
            "executor": {"resource_class": "medium", "type": "docker"},
            "duration": 120_000,
        },
        4: {"executor": {"resource_class": "macos.m1.medium.gen1", "type": "macos"}},
    }


def _details_report(usage, api, **kwargs):
    since = datetime(2026, 12, 24, tzinfo=UTC)
    until = datetime(2026, 12, 25, tzinfo=UTC)
    collected = usage.collect_jobs(api, since, until, **kwargs)
    summaries = usage.summarize(collected.runs, usage.load_resource_classes(CONFIG))
    return collected, usage.build_report(
        summaries,
        since=since,
        until=until,
        pipelines=collected.pipelines,
        truncated=collected.truncated,
        detail_failures=collected.detail_failures,
        budget=400_000,
        target=320_000,
    )


def _rows(report):
    return {(j["job"], j["resource_class"]): j for j in report["jobs"]}


def test_details_class_and_duration_win_over_the_config(usage):
    api = _details_api(usage, _standard_details(usage))
    collected, report = _details_report(usage, api)
    assert f"{DETAIL}/5" not in api.requested
    rows = _rows(report)
    # Ran on large for 150 s (duration, not the 30 s of the timestamps): 3 min x 20.
    large = rows[("via-executor", "large")]
    assert large["class_source"] == "api"
    assert large["minutes"] == 2.5 and large["credits"] == 60
    # The class changed between runs: the config's small is a row of its own.
    small = rows[("via-executor", "small")]
    assert small["class_source"] == "config" and small["credits"] == 5
    # Not in the config, but the details know its class.
    assert rows[("gone-job", "medium")]["credits"] == 20
    assert collected.detail_failures == 0


def test_non_docker_executor_has_an_unknown_rate(usage):
    _, report = _details_report(usage, _details_api(usage, _standard_details(usage)))
    mac = _rows(report)[("mac-job", "macos macos.m1.medium.gen1")]
    assert mac["credits_per_minute"] is None and mac["credits"] is None
    assert report["unknown_rate_minutes"] == 1.0
    assert report["total_credits"] == 85
    text = usage.render_markdown(report)
    assert "| via-executor | large | 20 |" in text
    assert "| via-executor | small (config) | 5 |" in text


def test_failed_details_fall_back_to_the_config(usage):
    details = _standard_details(usage)
    details[1] = usage.ApiError("GET x failed: HTTP 500")
    collected, report = _details_report(usage, _details_api(usage, details))
    assert collected.detail_failures == 1
    small = _rows(report)[("via-executor", "small")]
    assert small["runs"] == 2 and small["credits"] == 10
    assert "could not be read for 1 run(s)" in usage.render_markdown(report)


def test_request_limit_in_details_is_not_swallowed(usage):
    details = _standard_details(usage)
    details[1] = usage.RequestLimitError("more than 3 requests needed")
    with pytest.raises(usage.RequestLimitError):
        _details_report(usage, _details_api(usage, details))


def test_no_job_details_reads_no_details(usage, config_file, capsys):
    api = _details_api(usage, _standard_details(usage))
    argv = [
        "--since",
        "2026-12-24",
        "--until",
        "2026-12-25",
        "--config",
        str(config_file),
    ]
    assert (
        usage.main([*argv, "--no-job-details", "--format", "json"], fetch_json=api) == 0
    )
    assert not any(url.startswith(DETAIL) for url in api.requested)
    data = json.loads(capsys.readouterr().out)
    assert {j["class_source"] for j in data["jobs"]} == {"config", "none"}


# --------------------------------------------------------------------------
# effective length (the monthly estimate starts when the offload did)


def _late_start_api():
    """No job before 2026-12-24T12:00Z; an earlier pipeline ran nothing."""
    return _api(
        [
            [
                _pipeline("p-late", "2026-12-24T12:00:00Z"),
                _pipeline("p-empty", "2026-12-20T10:00:00Z"),
            ]
        ],
        {"p-late": ["w1"], "p-empty": ["w-empty"]},
        {"w1": [_job("direct", "24T12:00:00", 60)], "w-empty": []},
    )


def test_monthly_is_scaled_by_the_effective_length(usage, config_file, capsys):
    argv = [
        "--since",
        "2026-12-18",
        "--until",
        "2026-12-25",
        "--config",
        str(config_file),
    ]
    assert usage.main([*argv, "--format", "json"], fetch_json=_late_start_api()) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["days"] == 7 and data["period_hours"] == 168
    # The empty pipeline of 12-20 does not start the effective length.
    assert data["effective_since"] == "2026-12-24T12:00:00+00:00"
    assert data["effective_hours"] == 12
    # 1 minute on large = 20 credits in 12 hours -> 20 x 720 / 12, not 20 x 30 / 7.
    assert data["total_credits"] == 20
    assert data["monthly_credits"] == 1200
    assert data["jobs"][0]["monthly_credits"] == 1200
    assert data["short_period"] is True


def test_short_effective_length_is_flagged_in_markdown(usage, config_file, capsys):
    argv = [
        "--since",
        "2026-12-18",
        "--until",
        "2026-12-25",
        "--config",
        str(config_file),
    ]
    assert usage.main(argv, fetch_json=_late_start_api()) == 0
    text = capsys.readouterr().out
    assert "(7 days, 2 pipelines)" in text
    assert "Effective length: 12.0 hours" in text
    assert "under 24 hours" in text and "can be far off" in text


def test_long_effective_length_has_no_warning(usage, config_file, capsys):
    argv = ["--days", "3", "--config", str(config_file), "--format", "json"]
    assert usage.main(argv, fetch_json=_standard_api(), now=NOW) == 0
    data = json.loads(capsys.readouterr().out)
    # First job: the pipeline of 2026-12-22T10:00Z -> 62 hours to NOW.
    assert data["effective_hours"] == 62
    assert data["monthly_credits"] == round(65 * 720 / 62)
    assert data["short_period"] is False
    assert usage.main(argv[:-2], fetch_json=_standard_api(), now=NOW) == 0
    assert "under 24 hours" not in capsys.readouterr().out


def test_no_jobs_falls_back_to_the_period(usage, config_file, capsys):
    api = _api([[_pipeline("p-empty", "2026-12-24T10:00:00Z")]], {"p-empty": []}, {})
    argv = ["--days", "2", "--config", str(config_file), "--format", "json"]
    assert usage.main(argv, fetch_json=api, now=NOW) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["effective_hours"] == 48 and data["monthly_credits"] == 0
