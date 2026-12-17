"""A ci.yml job picked by a path filter runs when the checkers it calls change.

ci.yml starts on every pull request and picks its jobs with the ``changes``
job (dorny/paths-filter). A job whose ``if:`` reads those outputs runs only
when a file in the filters it reads changed. If the job runs a checker
(``scripts/{check,test,verify}_*.py``) that is not in one of those filters, a
pull request that edits only the checker skips the job, so the change is never
run before it merges.

``npm-package-tests`` ran ``scripts/check_npm_exports_shipped.py`` and
``scripts/check_wasm_variant_shipping.py`` while neither was in the ``wasm``
filter; scripts/check_trigger_coverage.py does not see this case because
ci.yml has no ``paths`` on its pull request.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / ".github" / "workflows" / "ci.yml"
_SPEC = importlib.util.spec_from_file_location("ci_job_matrix", ROOT / "scripts" / "ci_job_matrix.py")
assert _SPEC and _SPEC.loader
ci_job_matrix = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ci_job_matrix
_SPEC.loader.exec_module(ci_job_matrix)

FILTER_JOB = "changes"
_CHECKER = re.compile(r"scripts/(?:check|test|verify)_\w+\.py")


def _filters(jobs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    step = next(
        s for s in jobs[FILTER_JOB]["steps"] if "dorny/paths-filter" in str(s.get("uses", ""))
    )
    return yaml.safe_load(step["with"]["filters"]), jobs[FILTER_JOB].get("outputs") or {}


def _globs_read(job: dict[str, Any], filters: dict[str, Any], outputs: dict[str, Any]) -> list[str]:
    globs: list[str] = []
    for output in re.findall(rf"needs\.{FILTER_JOB}\.outputs\.([\w-]+)", str(job.get("if", ""))):
        source = re.search(r"steps\.[\w-]+\.outputs\.([\w-]+)", str(outputs.get(output, "")))
        name = source.group(1) if source else output
        globs += ci_job_matrix._flat(filters.get(name, []))
    return globs


def test_filtered_jobs_run_when_the_checkers_they_call_change():
    jobs = yaml.safe_load(CI.read_text(encoding="utf-8"))["jobs"]
    filters, outputs = _filters(jobs)
    checked = 0
    gaps: dict[str, list[str]] = {}
    for name, job in jobs.items():
        globs = _globs_read(job, filters, outputs)
        if name == FILTER_JOB or not globs:
            continue
        runs = "\n".join(str(step.get("run", "")) for step in job.get("steps") or [])
        scripts = sorted(set(_CHECKER.findall(runs)))
        checked += len(scripts)
        missing = [s for s in scripts if not ci_job_matrix.paths_match(globs, [s])]
        if missing:
            gaps[name] = missing
    assert checked, "no filtered ci.yml job runs a checker; the test reads nothing"
    assert not gaps, (
        "These ci.yml jobs run a checker that is in none of the `changes` filters "
        "their `if:` reads, so a pull request that edits only the checker skips "
        f"the job. Add the script to one of those filters: {gaps}"
    )
