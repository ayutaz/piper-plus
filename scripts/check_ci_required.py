#!/usr/bin/env python3
"""Verdict of the ``ci-required`` job in .github/workflows/ci.yml.

``ci-required`` is the check the dev ruleset requires. It reads the results
of every job it needs (``${{ toJSON(needs) }}``) and fails unless:

  * each job named in ``--always-run`` succeeded, and
  * every other job succeeded or was skipped.

Skipped is accepted only for the path-filtered test jobs, and only because
``changes`` (the job that decides which of them run) is in ``--always-run``:
when ``changes`` failed, every job depending on it was skipped and the old
check, which did not look at ``changes`` at all, passed with no test run.

Usage (in the workflow)::

    NEEDS='${{ toJSON(needs) }}' python3 scripts/check_ci_required.py \\
        --always-run release-contract,changes,wasm-onnx-contract \\
        [--jobs-jsonl jobs.jsonl]

``--jobs-jsonl`` is diagnosis only (Issue #1100): one job object per line from
``GET /actions/runs/{id}/attempts/{n}/jobs``. Jobs of ``needs`` that were
cancelled before any runner started (empty ``runner_name``, ``runner_id`` 0,
no steps) are counted on their own line, so a red check caused by a runner
shortage reads differently from a test failure. The verdict does not change:
``needs`` alone decides it, and a missing or unreadable file is ignored.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def verdict(needs: dict, always_run: list[str]) -> list[str]:
    """Return one message per job that must fail the check (empty = pass)."""
    problems: list[str] = []
    for name in always_run:
        if name not in needs:
            problems.append(f"{name}: not in needs (it must always run)")
    for name, info in sorted(needs.items()):
        result = (info or {}).get("result", "missing")
        allowed = {"success"} if name in always_run else {"success", "skipped"}
        if result not in allowed:
            problems.append(f"{name}: {result}")
    return problems


def never_got_a_runner(job: dict) -> bool:
    """Cancelled with no runner and no steps (see check_required_gate.py)."""
    if job.get("conclusion") != "cancelled":
        return False
    if "runner_name" not in job or "runner_id" not in job:
        return False
    if job["runner_name"] not in ("", None) or job["runner_id"] not in (0, None):
        return False
    steps = job.get("steps")
    return isinstance(steps, list) and not steps


def runnerless_jobs(path: Path | None, needs: dict) -> list[str]:
    """Names of jobs in ``needs`` that never got a runner (diagnosis only).

    An API job is named after its job id, with the matrix values in
    parentheses for a matrix leg (``csharp-build (macos-15, osx-x64, true)``).
    """
    if path is None:
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        jobs = [json.loads(line) for line in lines if line.strip()]
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return []
    found = []
    for job in jobs:
        if not isinstance(job, dict):
            continue
        name = str(job.get("name", ""))
        base = name.split(" (", 1)[0]
        if base in needs and never_got_a_runner(job):
            found.append(name)
    return sorted(found)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--always-run", required=True)
    parser.add_argument("--jobs-jsonl", type=Path, default=None)
    args = parser.parse_args(argv)
    raw = os.environ.get("NEEDS", "")
    if not raw:
        print("NEEDS is empty; pass ${{ toJSON(needs) }}", file=sys.stderr)
        return 2
    needs = json.loads(raw)
    always_run = [n.strip() for n in args.always_run.split(",") if n.strip()]
    problems = verdict(needs, always_run)
    for name, info in sorted(needs.items()):
        print(f"{name}: {(info or {}).get('result')}")
    runnerless = runnerless_jobs(args.jobs_jsonl, needs)
    if runnerless:
        print(
            f"Jobs that never got a runner: {len(runnerless)} job(s) "
            "(cancelled before one was assigned). Re-run the failed jobs; "
            "this check still fails until they succeed."
        )
        for name in runnerless:
            print(f"  {name}")
    if problems:
        print("ci-required fails:", file=sys.stderr)
        for line in problems:
            print(f"  {line}", file=sys.stderr)
        return 1
    print("All jobs passed (path-filtered jobs may be skipped)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
