"""Workflow contract for CI cache writes and Gradle dependency resolution.

Issue #1099: PR-scoped Rust caches filled the repository's Actions cache
quota and evicted the dev caches that every PR restores from. Gradle then
started from an empty cache on every PR, so a short Maven Central / Plugin
Portal outage failed several Kotlin workflows at once.

This module pins the fix in place:

* every ``Swatinem/rust-cache`` step only *saves* on ``refs/heads/dev``
  (PRs restore only);
* Rust cache keys are not split per Python interpreter, and matrix jobs that
  fan out over Python versions save from a single interpreter;
* every job that runs Gradle sets up ``gradle/actions/setup-gradle`` (cache +
  wrapper validation) and runs the bounded-retry resolver
  (``.github/actions/gradle-resolve``) before the first Gradle invocation;
* none of the integrity / cache-scope defaults of setup-gradle are weakened.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
ACTIONS = ROOT / ".github" / "actions"

RUST_CACHE = "Swatinem/rust-cache@"
SETUP_GRADLE = "gradle/actions/setup-gradle@"
GRADLE_RESOLVE = "./.github/actions/gradle-resolve"

# `${{ github.ref == 'refs/heads/dev' }}`, optionally narrowed with `&&`
# clauses (e.g. a single matrix interpreter). `||` would widen the write
# scope back to non-dev refs, so it is rejected below.
DEV_ONLY_SAVE_IF = re.compile(
    r"^\$\{\{\s*github\.ref\s*==\s*'refs/heads/dev'(\s*&&\s*[^}]+?)?\s*\}\}$"
)
# A Gradle invocation in a `run:` script: the wrapper or an installed
# `gradle` followed by a task / flag (a `\` line continuation may sit
# between them).
GRADLE_RUN = re.compile(r"(^|[\s;&|(])(\./gradlew|gradle)[\s\\]+[:\-a-zA-Z]", re.M)
PYTHON_MATRIX_AXES = ("python", "python-version")


def _load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _workflow_files() -> list[Path]:
    return sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")])


def _action_files() -> list[Path]:
    return sorted([*ACTIONS.glob("*/action.yml"), *ACTIONS.glob("*/action.yaml")])


def _jobs() -> Iterator[tuple[str, str, dict[str, Any]]]:
    """Yield (relative file, job id, job) for workflows and composite actions."""
    for path in _workflow_files():
        rel = path.relative_to(ROOT).as_posix()
        for job_id, job in (_load(path).get("jobs") or {}).items():
            if isinstance(job, dict):
                yield rel, job_id, job
    for path in _action_files():
        rel = path.relative_to(ROOT).as_posix()
        runs = _load(path).get("runs") or {}
        if runs.get("using") == "composite":
            yield rel, "<composite>", {"steps": runs.get("steps") or []}


def _uses(step: dict[str, Any], prefix: str) -> bool:
    return str(step.get("uses", "")).startswith(prefix)


def _rust_cache_steps() -> list[tuple[str, str, dict[str, Any], dict[str, Any]]]:
    return [
        (rel, job_id, job, step)
        for rel, job_id, job in _jobs()
        for step in job.get("steps") or []
        if _uses(step, RUST_CACHE)
    ]


def _matrix_axes(job: dict[str, Any]) -> set[str]:
    matrix = (job.get("strategy") or {}).get("matrix")
    if not isinstance(matrix, dict):
        return set()
    axes = {key for key in matrix if key not in ("include", "exclude")}
    for entry in matrix.get("include") or []:
        if isinstance(entry, dict):
            axes.update(entry)
    return axes


def _gradle_jobs() -> list[tuple[str, str, list[dict[str, Any]], int]]:
    """Jobs with a Gradle `run:` step, with the index of the first one."""
    found = []
    for rel, job_id, job in _jobs():
        steps = job.get("steps") or []
        for index, step in enumerate(steps):
            if GRADLE_RUN.search(str(step.get("run", ""))):
                found.append((rel, job_id, steps, index))
                break
    return found


# -- Rust caches ------------------------------------------------------------


def test_rust_cache_inventory_is_not_vacuous():
    # 25 steps across 15 workflows at the time of Issue #1099. A parser
    # regression that finds nothing must not turn the contract green.
    assert len(_rust_cache_steps()) >= 20


def test_every_rust_cache_saves_only_on_dev():
    offenders = []
    for rel, job_id, _job, step in _rust_cache_steps():
        save_if = str((step.get("with") or {}).get("save-if", "")).strip()
        if not DEV_ONLY_SAVE_IF.match(save_if) or "||" in save_if:
            offenders.append(f"{rel}:{job_id}: save-if={save_if!r}")
    assert not offenders, (
        "Swatinem/rust-cache must save only on dev "
        "(save-if: ${{ github.ref == 'refs/heads/dev' }}); PRs restore only "
        "(Issue #1099):\n" + "\n".join(offenders)
    )


def test_rust_cache_key_is_not_split_by_python_version():
    offenders = []
    for rel, job_id, _job, step in _rust_cache_steps():
        with_ = step.get("with") or {}
        for field in ("key", "shared-key", "prefix-key"):
            value = str(with_.get(field, ""))
            if any(f"matrix.{axis}" in value for axis in PYTHON_MATRIX_AXES):
                offenders.append(f"{rel}:{job_id}: {field}={value!r}")
    assert not offenders, (
        "A Rust cache key per Python interpreter multiplies ~0.9 GB entries "
        "per version (Issue #1099):\n" + "\n".join(offenders)
    )


def test_python_matrix_rust_cache_saves_from_one_interpreter():
    checked = 0
    offenders = []
    for rel, job_id, job, step in _rust_cache_steps():
        axes = _matrix_axes(job) & set(PYTHON_MATRIX_AXES)
        if not axes:
            continue
        checked += 1
        save_if = str((step.get("with") or {}).get("save-if", ""))
        if not any(re.search(rf"matrix\.{axis}\s*==\s*'", save_if) for axis in axes):
            offenders.append(f"{rel}:{job_id}: save-if={save_if!r}")
    # rust-tests.yml python-bindings fans out over Python versions.
    assert checked >= 1
    assert not offenders, (
        "Jobs that fan out over Python versions share one Rust cache key; "
        "save it from exactly one interpreter so the dev entry is "
        "deterministic:\n" + "\n".join(offenders)
    )


# -- Gradle -----------------------------------------------------------------


def test_gradle_job_inventory_covers_issue_1099_workflows():
    files = {rel for rel, *_ in _gradle_jobs()}
    for expected in (
        ".github/workflows/codeql.yml",
        ".github/workflows/bundle-size-gate.yml",
        ".github/workflows/kotlin-g2p-ci.yml",
        ".github/workflows/release-kotlin-g2p.yml",
    ):
        assert expected in files


def test_gradle_jobs_set_up_gradle_and_resolve_before_first_invocation():
    offenders = []
    for rel, job_id, steps, first in _gradle_jobs():
        before = steps[:first]
        setup = [i for i, step in enumerate(before) if _uses(step, SETUP_GRADLE)]
        resolve = [
            i for i, step in enumerate(before) if step.get("uses") == GRADLE_RESOLVE
        ]
        if not setup:
            offenders.append(f"{rel}:{job_id}: no setup-gradle before Gradle run")
        elif not resolve or resolve[-1] < setup[0]:
            offenders.append(
                f"{rel}:{job_id}: no gradle-resolve between setup-gradle and Gradle run"
            )
    assert not offenders, (
        "Every Gradle job needs setup-gradle (cache + wrapper validation) and "
        "the bounded-retry resolver before the first Gradle call "
        "(Issue #1099):\n" + "\n".join(offenders)
    )


def test_setup_gradle_ref_is_uniform():
    refs = {
        str(step["uses"])
        for _rel, _job_id, job in _jobs()
        for step in job.get("steps") or []
        if _uses(step, SETUP_GRADLE)
    }
    assert len(refs) == 1, f"setup-gradle refs drifted: {sorted(refs)}"


@pytest.mark.parametrize(
    ("field", "weakened"),
    [
        # Wrapper jar checksum validation is on by default; never turn it off.
        ("validate-wrappers", False),
        ("allow-snapshot-wrappers", True),
        # Keep the default write scope (default branch only) and caching on.
        ("cache-disabled", True),
        ("cache-write-only", True),
        ("cache-read-only", False),
        ("cache-overwrite-existing", True),
    ],
)
def test_setup_gradle_does_not_weaken_defaults(field: str, weakened: bool):
    offenders = []
    for rel, job_id, job in _jobs():
        for step in job.get("steps") or []:
            if not _uses(step, SETUP_GRADLE):
                continue
            value = (step.get("with") or {}).get(field)
            if value is None:
                continue
            if str(value).strip().lower() == str(weakened).lower():
                offenders.append(f"{rel}:{job_id}: {field}={value!r}")
    assert not offenders, "\n".join(offenders)


def test_gradle_dependency_verification_is_not_relaxed():
    pattern = re.compile(r"dependency-verification|dependency\.verification")
    offenders = [
        path.relative_to(ROOT).as_posix()
        for path in [*_workflow_files(), *_action_files()]
        if pattern.search(path.read_text(encoding="utf-8"))
    ]
    assert not offenders, f"Gradle dependency verification overridden in {offenders}"


@pytest.mark.parametrize(
    "properties",
    [
        "android/gradle/wrapper/gradle-wrapper.properties",
    ],
)
def test_gradle_wrapper_keeps_distribution_url_validation(properties: str):
    text = (ROOT / properties).read_text(encoding="utf-8")
    assert re.search(r"^validateDistributionUrl=true$", text, re.M)
