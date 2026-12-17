"""Every job a pull request or a push to dev can start has a timeout.

A job without ``timeout-minutes`` runs for up to 360 minutes. A hung test or
download then holds a runner for six hours (the free plan runs 20 jobs at once,
5 on macOS), and a required gate that waits for it does not finish either. In
2026-12 the pull request and dev push workflows had 44 such jobs.

The check covers every job of a workflow that starts on ``pull_request`` or on
a ``push`` to dev, whatever its ``if:`` says (a job gated on ``schedule`` in the
same file gets a timeout too; it costs nothing), and every job of a reusable
workflow those call. A job that calls a reusable workflow cannot set
``timeout-minutes``; the callee's jobs are checked instead.

The value: about two to three times the measured p95 of the job (warm caches),
at least 10 minutes for a new one (older small jobs keep their 5), with more headroom for compiled jobs whose caches can be
cold. A reusable workflow takes the value as ``inputs.timeout-minutes`` with a
default (``_build-test-cpp.yml``, ``build-piper.yml``). docs/ci/job-timeouts.md.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
_SPEC = importlib.util.spec_from_file_location("ci_job_matrix", ROOT / "scripts" / "ci_job_matrix.py")
assert _SPEC and _SPEC.loader
ci_job_matrix = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ci_job_matrix
_SPEC.loader.exec_module(ci_job_matrix)

# "<workflow>::<job id>" -> why the job has no timeout. Keep the reason
# specific; an empty dict is the goal.
NO_TIMEOUT: dict[str, str] = {}

# GitHub's default. A value at or above it is the same as no timeout.
DEFAULT_MINUTES = 360
_INPUT = re.compile(r"^\$\{\{\s*inputs\.([\w-]+)\s*\}\}$")


def _docs() -> dict[str, dict[str, Any]]:
    return {
        p.name: yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        for p in sorted(WORKFLOWS.glob("*.yml"))
    }


def _covered(docs: dict[str, dict[str, Any]]) -> list[str]:
    """Workflows a pull request or a dev push starts, and the ones they call."""
    todo = [
        name
        for name, doc in docs.items()
        if ci_job_matrix.starts_on(doc, "pull_request") or ci_job_matrix.starts_on(doc, "push")
    ]
    seen: set[str] = set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        for job in (docs[name].get("jobs") or {}).values():
            uses = str((job or {}).get("uses", ""))
            if uses.startswith("./.github/workflows/"):
                todo.append(Path(uses).name)
    return sorted(seen)


def _input_default(doc: dict[str, Any], name: str) -> Any:
    call = ci_job_matrix._triggers(doc).get("workflow_call") or {}
    return ((call.get("inputs") or {}).get(name) or {}).get("default")


def _problem(doc: dict[str, Any], job: dict[str, Any]) -> str | None:
    if "timeout-minutes" not in job:
        return "no timeout-minutes (GitHub's default is 360)"
    value = job["timeout-minutes"]
    match = _INPUT.match(str(value))
    if match:
        value = _input_default(doc, match.group(1))
        if value is None:
            return f"inputs.{match.group(1)} has no default"
    if not isinstance(value, int) or isinstance(value, bool):
        return f"timeout-minutes is {value!r}, not a number of minutes"
    if not 0 < value < DEFAULT_MINUTES:
        return f"timeout-minutes {value} is outside (0, {DEFAULT_MINUTES})"
    return None


def _jobs() -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    docs = _docs()
    out = []
    for name in _covered(docs):
        for job_id, job in (docs[name].get("jobs") or {}).items():
            if "uses" in (job or {}):
                continue
            out.append((f"{name}::{job_id}", docs[name], job or {}))
    return out


def test_the_check_covers_the_pull_request_and_dev_workflows():
    keys = {key for key, *_ in _jobs()}
    assert len(keys) > 150, len(keys)
    for key in ("python-tests.yml::test", "rust-tests.yml::test", "ci.yml::ci-required",
                "build-piper.yml::build", "_build-test-cpp.yml::build-and-test"):
        assert key in keys, key


def test_every_job_a_pull_request_or_dev_push_starts_has_a_timeout():
    problems = {
        key: problem
        for key, doc, job in _jobs()
        if key not in NO_TIMEOUT and (problem := _problem(doc, job))
    }
    assert not problems, (
        "Give these jobs `timeout-minutes` (about 2-3x their p95, at least 10 "
        "for a new one; docs/ci/job-timeouts.md), or list them in NO_TIMEOUT "
        "with the reason:\n" + "\n".join(f"{k}: {v}" for k, v in sorted(problems.items()))
    )


def test_no_timeout_entries_are_live():
    keys = {key: job for key, _doc, job in _jobs()}
    stale = [k for k in NO_TIMEOUT if k not in keys or "timeout-minutes" in keys[k]]
    assert not stale, f"Remove these NO_TIMEOUT entries: {stale}"
