"""Unit tests for scripts/ci_observability_snapshot.py.

`docs/proposals/ci-expansion-2026-05.md` §3.9 #1 由来の CI observability
data layer のテスト。 gh CLI に依存せず ``--input`` 経路で fixture JSON を
食わせて集計ロジックを検証する。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "ci_observability_snapshot.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "ci_observability_snapshot", SCRIPT_PATH
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mod():
    return _load_module()


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def test_filter_window_drops_old_runs(mod):
    now = datetime(2026, 5, 18, tzinfo=UTC)
    runs = [
        {
            "createdAt": _iso(now - timedelta(days=2)),
            "workflowName": "A",
            "conclusion": "success",
        },
        {
            "createdAt": _iso(now - timedelta(days=8)),
            "workflowName": "A",
            "conclusion": "success",
        },
        {
            "createdAt": _iso(now - timedelta(hours=1)),
            "workflowName": "A",
            "conclusion": "failure",
        },
    ]
    out = mod.filter_window(runs, days=7, now=now)
    assert len(out) == 2


def test_aggregate_basic(mod):
    runs = [
        {
            "workflowName": "A",
            "conclusion": "success",
            "status": "completed",
            "createdAt": "2026-05-18T00:00:00Z",
        },
        {
            "workflowName": "A",
            "conclusion": "failure",
            "status": "completed",
            "createdAt": "2026-05-18T00:00:00Z",
        },
        {
            "workflowName": "A",
            "conclusion": "cancelled",
            "status": "completed",
            "createdAt": "2026-05-18T00:00:00Z",
        },
        {
            "workflowName": "B",
            "conclusion": "success",
            "status": "completed",
            "createdAt": "2026-05-18T00:00:00Z",
        },
    ]
    stats = mod.aggregate(runs)
    assert stats["A"]["total"] == 3
    assert stats["A"]["success"] == 1
    assert stats["A"]["failure"] == 1
    assert stats["A"]["cancelled"] == 1
    assert pytest.approx(stats["A"]["cancellation_rate"], abs=1e-9) == 1 / 3
    assert pytest.approx(stats["A"]["failure_rate"], abs=1e-9) == 1 / 3
    assert pytest.approx(stats["A"]["success_rate"], abs=1e-9) == 1 / 3
    assert stats["B"]["total"] == 1
    assert stats["B"]["success_rate"] == 1.0


def test_aggregate_in_progress_handled(mod):
    runs = [
        {
            "workflowName": "A",
            "conclusion": None,
            "status": "in_progress",
            "createdAt": "2026-05-18T00:00:00Z",
        },
        {
            "workflowName": "A",
            "conclusion": "success",
            "status": "completed",
            "createdAt": "2026-05-18T00:00:00Z",
        },
    ]
    stats = mod.aggregate(runs)
    assert stats["A"]["in_progress"] == 1
    assert stats["A"]["total"] == 2


def test_aggregate_skipped_bucketed(mod):
    runs = [
        {
            "workflowName": "A",
            "conclusion": "skipped",
            "status": "completed",
            "createdAt": "2026-05-18T00:00:00Z",
        },
        {
            "workflowName": "A",
            "conclusion": "success",
            "status": "completed",
            "createdAt": "2026-05-18T00:00:00Z",
        },
    ]
    stats = mod.aggregate(runs)
    assert stats["A"]["skipped"] == 1
    assert stats["A"]["success"] == 1


def test_nearest_rank_summary_and_missing_job_timestamps(mod):
    assert mod.summarize_seconds([1, 2, 3, 4, 5]) == {
        "sample_count": 5,
        "median": 3,
        "p95_nearest_rank": 5,
    }
    summary = mod._timing_summary(
        [
            {
                "runner_id": 10,
                "created_at": "2026-05-18T00:00:00Z",
                "started_at": "2026-05-18T00:00:10Z",
                "completed_at": "2026-05-18T00:00:30Z",
            },
            {"created_at": "2026-05-18T00:00:00Z"},
        ]
    )
    assert summary["job_start_wait_seconds"]["sample_count"] == 1
    assert summary["job_execution_seconds"]["median"] == 20


def test_pr_gate_sample_requires_latest_workflow_completion(mod):
    runs = [
        {
            "event": "pull_request",
            "status": "completed",
            "headSha": "a" * 40,
            "workflowName": "CI",
            "databaseId": 10,
            "updatedAt": "2026-05-18T00:02:00Z",
        },
        {
            "event": "push",
            "status": "completed",
            "headSha": "b" * 40,
            "workflowName": "CI",
            "databaseId": 11,
            "updatedAt": "2026-05-18T00:03:00Z",
        },
    ]
    statuses = {
        "a" * 40: [
            {
                "context": "required-gate/all-workflows",
                "state": "success",
                "updated_at": "2026-05-18T00:01:00Z",
            },
            {
                "context": "required-gate/all-workflows",
                "state": "success",
                "updated_at": "2026-05-18T00:03:00Z",
            },
        ]
    }
    samples, counts = mod._pr_gate_samples(runs, statuses, max_heads=50)
    assert len(samples) == 1
    assert counts == {"candidate_heads": 1, "incomplete_heads": 0, "truncated_heads": 0}
    assert samples[0]["gate_succeeded_at"].isoformat() == "2026-05-18T00:03:00+00:00"


def test_pr_gate_sample_excludes_head_with_incomplete_workflow(mod):
    head = "c" * 40
    samples, counts = mod._pr_gate_samples(
        [
            {
                "event": "pull_request",
                "status": "in_progress",
                "headSha": head,
                "updatedAt": "2026-05-18T00:02:00Z",
            },
            {
                "event": "pull_request",
                "status": "completed",
                "headSha": head,
                "updatedAt": "2026-05-18T00:03:00Z",
            },
        ],
        {
            head: [
                {
                    "context": "required-gate/all-workflows",
                    "state": "success",
                    "updated_at": "2026-05-18T00:04:00Z",
                }
            ]
        },
        max_heads=10,
    )
    assert samples == []
    assert counts["incomplete_heads"] == 1


def test_flake_candidates_threshold(mod):
    stats = {
        "A": {"total": 10, "cancelled": 3, "cancellation_rate": 0.3},
        "B": {"total": 10, "cancelled": 1, "cancellation_rate": 0.1},
        "C": {"total": 100, "cancelled": 15, "cancellation_rate": 0.15},
        "D": {"total": 3, "cancelled": 3, "cancellation_rate": 1.0},  # below min_runs
    }
    out = mod.flake_candidates(stats, cancel_threshold=0.10, min_runs=5)
    # B is exactly at threshold (not strictly >); D is below min_runs
    assert any(s.startswith("A:") for s in out)
    assert any(s.startswith("C:") for s in out)
    assert not any(s.startswith("B:") for s in out)
    assert not any(s.startswith("D:") for s in out)


def test_main_writes_snapshot(mod, tmp_path: Path, monkeypatch):
    fixture = tmp_path / "runs.json"
    now = datetime.now(tz=UTC)
    fixture.write_text(
        json.dumps(
            [
                {
                    "workflowName": "A",
                    "conclusion": "success",
                    "status": "completed",
                    "createdAt": _iso(now),
                },
                {
                    "workflowName": "A",
                    "conclusion": "cancelled",
                    "status": "completed",
                    "createdAt": _iso(now),
                },
            ]
        ),
        encoding="utf-8",
    )
    output = tmp_path / "snapshot.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ci_observability_snapshot",
            "--input",
            str(fixture),
            "--output",
            str(output),
            "--min-runs",
            "1",
            "--cancel-threshold",
            "0.4",
        ],
    )
    rc = mod.main()
    assert rc == 0
    snap = json.loads(output.read_text(encoding="utf-8"))
    assert snap["total_runs_in_window"] == 2
    assert "A" in snap["workflows"]
    assert snap["workflows"]["A"]["cancelled"] == 1
    # cancellation_rate == 0.5 > threshold 0.4
    assert any("A:" in s for s in snap["flake_candidates"])
