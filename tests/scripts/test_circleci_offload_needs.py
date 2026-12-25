"""A job left on Actions still runs when a job it needs moved to CircleCI.

With the PR offload on (.circleci/offload.toml, docs/ci/circleci-pilot.md), a
same-repository pull request to dev skips the Actions jobs whose every pull
request leg runs on CircleCI. A job that stays on Actions and lists one of
them in ``needs`` is then skipped too under the default ``success()`` status
check, without an error: nothing runs it and the required gate never sees it
(``build (x86_64-unknown-linux-gnu)`` of rust-tests.yml needs ``clippy``).
Such a job needs an ``if:`` with a status function that still runs after a
skipped need and looks at ``failure``, so a failed need still stops it, e.g.
``${{ !cancelled() && !contains(needs.*.result, 'failure') }}``.

scripts/ci_job_matrix.py reads every ``needs`` as succeeded, so the job sets
it expands do not show the skip; this test reads the ``needs`` lists.
"""

from __future__ import annotations

import importlib.util
import re
import sys
import tomllib
from functools import cache
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "ci_job_matrix_offload_needs", ROOT / "scripts" / "ci_job_matrix.py"
)
assert _SPEC and _SPEC.loader
ci_job_matrix = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ci_job_matrix
_SPEC.loader.exec_module(ci_job_matrix)
MAP = ROOT / ".circleci" / "offload.toml"
WORKFLOWS = ROOT / ".github" / "workflows"

STATUS_FUNCTION = re.compile(r"\b(?:always|success|failure|cancelled)\(\s*\)")
LOOKS_AT_FAILURE = re.compile(r"\bfailure\(\s*\)|'failure'")


def _entries() -> list[dict]:
    return tomllib.loads(MAP.read_text(encoding="utf-8"))["job"]


def _workflow_files_by_name() -> dict[str, str]:
    found: dict[str, str] = {}
    for path in sorted(WORKFLOWS.glob("*.yml")):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(doc, dict) and isinstance(doc.get("name"), str):
            found[doc["name"]] = path.name
    return found


@cache
def _pull_request_jobs(offload_on: bool) -> frozenset[tuple[str, str, str]]:
    """``(workflow file, top-level job id, display name)`` of every job leg a
    same-repository pull request to dev starts, paths ignored."""
    vars_ = {} if offload_on else {"CIRCLECI_PR_OFFLOAD": "false"}
    jobs, _ = ci_job_matrix.expand("pull_request", vars=vars_)
    return frozenset((j.workflow, j.job.split(" / ")[0], j.name) for j in jobs)


@cache
def _offloaded_whole_jobs() -> frozenset[tuple[str, str]]:
    """Jobs the pull request runs with the offload off and not at all with it
    on: every leg moved to CircleCI, so the job is skipped on Actions."""
    off = {(wf, job) for wf, job, _ in _pull_request_jobs(False)}
    on = {(wf, job) for wf, job, _ in _pull_request_jobs(True)}
    return frozenset(off - on)


def _needs(job: dict) -> list[str]:
    needs = job.get("needs") or []
    return [needs] if isinstance(needs, str) else list(needs)


def _remaining_dependents() -> list[tuple[str, str, list[str], str]]:
    """Jobs the offloaded pull request still starts on Actions whose ``needs``
    list a job that moved to CircleCI as a whole."""
    gone = _offloaded_whole_jobs()
    remaining = {(wf, job) for wf, job, _ in _pull_request_jobs(True)}
    found = []
    for wf, job_id in sorted(remaining):
        doc = yaml.safe_load((WORKFLOWS / wf).read_text(encoding="utf-8"))
        job = doc["jobs"][job_id]
        skipped = [n for n in _needs(job) if (wf, n) in gone]
        if skipped:
            found.append((wf, job_id, skipped, str(job.get("if") or "")))
    return found


def test_offloaded_whole_jobs_are_mapped():
    """Every job the offload skips as a whole has all its pull request legs in
    .circleci/offload.toml (nothing else disappears from the run)."""
    files = _workflow_files_by_name()
    mapped = {(files[e["workflow"]], e["gha_job"]) for e in _entries()}
    gone = _offloaded_whole_jobs()
    assert gone, "the offload skips no whole job; the checks below see nothing"
    for wf, job, name in _pull_request_jobs(False):
        if (wf, job) in gone:
            assert (wf, name) in mapped, f"{wf}: {name!r} is skipped but not mapped"


def test_rust_build_is_a_dependent_of_an_offloaded_job():
    """The case this test was written for stays visible: if it drops out, the
    dependent search below may have stopped finding anything."""
    found = {(wf, job) for wf, job, _, _ in _remaining_dependents()}
    assert ("rust-tests.yml", "build") in found


@pytest.mark.parametrize(
    "dependent",
    _remaining_dependents(),
    ids=lambda d: f"{d[0]}::{d[1]}",
)
def test_dependent_runs_after_a_skipped_need_but_not_after_a_failed_one(dependent):
    wf, job_id, skipped, condition = dependent
    assert STATUS_FUNCTION.search(condition), (
        f"{wf}: job {job_id!r} needs {skipped}, which a same-repository pull "
        f"request runs on CircleCI; without a status function in `if:` "
        f"(e.g. `!cancelled()`) it is skipped with them: {condition!r}"
    )
    assert LOOKS_AT_FAILURE.search(condition), (
        f"{wf}: job {job_id!r} runs after a skipped need but `if:` does not "
        f"look at `failure`, so it also runs after a failed one: {condition!r}"
    )


@pytest.mark.parametrize(
    "dependent",
    _remaining_dependents(),
    ids=lambda d: f"{d[0]}::{d[1]}",
)
def test_dependent_reads_no_output_of_a_skipped_need(dependent):
    """A skipped job sets no outputs: reading them gives ''."""
    wf, job_id, skipped, _ = dependent
    doc = yaml.safe_load((WORKFLOWS / wf).read_text(encoding="utf-8"))
    text = yaml.safe_dump(doc["jobs"][job_id])
    for need in skipped:
        assert f"needs.{need}.outputs" not in text, (
            f"{wf}: job {job_id!r} reads the outputs of {need!r}, which a "
            f"same-repository pull request skips on Actions"
        )
