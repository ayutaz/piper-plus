"""Contract tests for the test matrix of .github/workflows/g2p-rust-ci.yml.

The matrix used to be ``os: [...]`` with two ``include`` entries, one adding
``toolchain: stable`` and one adding ``toolchain: "1.88"``. ``toolchain`` was
not an axis, so GitHub added the first entry to every ``os`` and then let the
second one overwrite it: the workflow ran 3 OS x 1.88 and never ran the
stable toolchain (#1103). These tests expand the matrix the way GitHub does
and check that every OS runs both stable and the pinned (MSRV) toolchain.
"""

from __future__ import annotations

import itertools
import re
from pathlib import Path

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "g2p-rust-ci.yml"
PINNED_VERSION = re.compile(r"^\d+\.\d+(\.\d+)?$")


def expand_matrix(matrix: dict) -> list[dict]:
    """Expand a ``strategy.matrix`` the way GitHub Actions does.

    https://docs.github.com/en/actions/using-jobs/using-a-matrix-for-your-jobs
    ("Expanding or adding matrix configurations"): the axes are crossed, then
    ``exclude`` removes combinations, then each ``include`` entry is added to
    every combination whose *original* axis values it does not change. Values
    that an earlier ``include`` added are not protected and are overwritten.
    An entry that fits no combination becomes a combination of its own.
    """
    axes = {k: v for k, v in matrix.items() if k not in ("include", "exclude")}
    original_keys = set(axes)
    names = list(axes)
    combos = [dict(zip(names, values)) for values in itertools.product(*(axes[n] for n in names))] if axes else []

    for ex in matrix.get("exclude", []) or []:
        combos = [c for c in combos if not all(c.get(k) == v for k, v in ex.items())]

    base = [dict(c) for c in combos]
    extra: list[dict] = []
    for entry in matrix.get("include", []) or []:
        matched = False
        for original, combo in zip(base, combos):
            if all(original.get(k, v) == v for k, v in entry.items() if k in original_keys):
                combo.update(entry)
                matched = True
        if not matched:
            extra.append(dict(entry))
    return combos + extra


# `test` holds the Ubuntu entries; `test-macos-windows` (the same steps) the
# macOS and Windows ones, so that only it waits for the `changes` job.
TEST_JOBS = ("test", "test-macos-windows")


def _test_matrices() -> list[dict]:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return [workflow["jobs"][job]["strategy"]["matrix"] for job in TEST_JOBS]


# --- the expansion helper itself ---------------------------------------------


def test_expand_matrix_follows_the_github_docs_example():
    # The example from the GitHub docs page cited in expand_matrix().
    matrix = {
        "fruit": ["apple", "pear"],
        "animal": ["cat", "dog"],
        "include": [
            {"color": "green"},
            {"color": "pink", "animal": "cat"},
            {"fruit": "apple", "shape": "circle"},
            {"fruit": "banana"},
            {"fruit": "banana", "animal": "cat"},
        ],
    }
    assert expand_matrix(matrix) == [
        {"fruit": "apple", "animal": "cat", "color": "pink", "shape": "circle"},
        {"fruit": "apple", "animal": "dog", "color": "green", "shape": "circle"},
        {"fruit": "pear", "animal": "cat", "color": "pink"},
        {"fruit": "pear", "animal": "dog", "color": "green"},
        {"fruit": "banana"},
        {"fruit": "banana", "animal": "cat"},
    ]


def test_expand_matrix_reproduces_the_1103_overwrite():
    # The matrix as it was before the fix: the second include overwrites the
    # toolchain the first one added, so stable is gone from every OS.
    before = {
        "os": ["ubuntu-24.04", "macos-latest", "windows-latest"],
        "include": [
            {"toolchain": "stable", "features": "--all-features"},
            {"toolchain": "1.88", "features": "--all-features"},
        ],
    }
    toolchains = {c["toolchain"] for c in expand_matrix(before)}
    assert toolchains == {"1.88"}
    assert len(expand_matrix(before)) == 3


def test_expand_matrix_applies_exclude_before_include():
    matrix = {"os": ["a", "b"], "tc": ["x", "y"], "exclude": [{"os": "b", "tc": "y"}]}
    assert expand_matrix(matrix) == [
        {"os": "a", "tc": "x"},
        {"os": "a", "tc": "y"},
        {"os": "b", "tc": "x"},
    ]


# --- the g2p-rust-ci test matrix ---------------------------------------------


@pytest.fixture(scope="module")
def combos() -> list[dict]:
    return [c for matrix in _test_matrices() for c in expand_matrix(matrix)]


def test_every_os_runs_stable_and_the_pinned_toolchain(combos):
    oses = {c["os"] for c in combos}
    assert oses == {"ubuntu-24.04", "macos-latest", "windows-latest"}
    toolchains = {str(c.get("toolchain")) for c in combos}
    assert "stable" in toolchains, f"no stable job: {sorted(toolchains)}"
    pinned = {t for t in toolchains if PINNED_VERSION.match(t)}
    assert len(pinned) == 1, f"expected one pinned (MSRV) toolchain, got {sorted(toolchains)}"
    expected = {(os, tc) for os in oses for tc in ("stable", *pinned)}
    assert {(c["os"], str(c["toolchain"])) for c in combos} == expected


def test_matrix_has_no_duplicate_or_extra_jobs(combos):
    pairs = [(c["os"], str(c["toolchain"])) for c in combos]
    assert len(pairs) == len(set(pairs)) == 6, pairs


def test_toolchain_is_an_axis_not_an_include():
    # An include that adds `toolchain` is what overwrote stable; keep the
    # toolchain list an axis so GitHub crosses it with the OS list.
    for matrix in _test_matrices():
        assert isinstance(matrix.get("toolchain"), list), matrix
        for entry in matrix.get("include", []) or []:
            assert "toolchain" not in entry, entry


@pytest.mark.parametrize("job_id", TEST_JOBS)
def test_every_job_runs_the_full_feature_set(job_id):
    job = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"][job_id]
    runs = [s["run"] for s in job["steps"] if "run" in s]
    assert any("cargo test -p piper-plus-g2p --all-features" in r for r in runs), runs


@pytest.mark.parametrize("job_id", TEST_JOBS)
def test_job_name_and_toolchain_input_use_the_matrix_toolchain(job_id):
    job = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"][job_id]
    assert "${{ matrix.toolchain }}" in job["name"]
    toolchain_steps = [s for s in job["steps"] if str(s.get("uses", "")).startswith("dtolnay/rust-toolchain@")]
    assert len(toolchain_steps) == 1
    assert toolchain_steps[0]["with"]["toolchain"] == "${{ matrix.toolchain }}"


# --- the same mistake in any workflow ----------------------------------------


def dead_include_values(matrix: dict) -> list[tuple[dict, str]]:
    """Return ``(entry, key)`` for include values that no combination keeps.

    An include value that a later include overwrites on *every* combination it
    was added to has no effect at all, which is the #1103 shape. Overwriting
    it on some combinations only is a documented way to special-case them and
    is not reported. Entries that matched no combination (new combinations)
    are not reported either.
    """
    axes = {k: v for k, v in matrix.items() if k not in ("include", "exclude")}
    original_keys = set(axes)
    names = list(axes)
    combos = [dict(zip(names, values)) for values in itertools.product(*(axes[n] for n in names))] if axes else []
    for ex in matrix.get("exclude", []) or []:
        combos = [c for c in combos if not all(c.get(k) == v for k, v in ex.items())]
    base = [dict(c) for c in combos]
    # owner[i][key] = index of the include entry whose value combination i holds
    owner: list[dict[str, int]] = [{} for _ in combos]
    applied: dict[int, list[int]] = {}
    includes = matrix.get("include", []) or []
    for idx, entry in enumerate(includes):
        for i, (original, combo) in enumerate(zip(base, combos)):
            if all(original.get(k, v) == v for k, v in entry.items() if k in original_keys):
                combo.update(entry)
                for k in entry:
                    if k not in original_keys:
                        owner[i][k] = idx
                applied.setdefault(idx, []).append(i)
    dead = []
    for idx, rows in applied.items():
        for k in includes[idx]:
            if k in original_keys:
                continue
            if all(owner[i].get(k) != idx for i in rows):
                dead.append((includes[idx], k))
    return dead


def _static_matrices():
    for path in sorted((REPO_ROOT / ".github" / "workflows").glob("*.y*ml")):
        workflow = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for job_name, job in (workflow.get("jobs") or {}).items():
            matrix = (job.get("strategy") or {}).get("matrix") if isinstance(job, dict) else None
            # Skip matrices built from expressions (fromJSON etc.).
            if not isinstance(matrix, dict):
                continue
            axes = {k: v for k, v in matrix.items() if k not in ("include", "exclude")}
            if not all(isinstance(v, list) for v in axes.values()):
                continue
            if not isinstance(matrix.get("include", []) or [], list):
                continue
            yield f"{path.name}:{job_name}", matrix


def test_dead_include_values_flags_the_1103_shape():
    before = {
        "os": ["ubuntu-24.04", "macos-latest", "windows-latest"],
        "include": [{"toolchain": "stable"}, {"toolchain": "1.88"}],
    }
    assert dead_include_values(before) == [({"toolchain": "stable"}, "toolchain")]
    # Overwriting on some combinations only is a documented special case.
    partial = {"os": ["a", "b"], "include": [{"tc": "x"}, {"os": "b", "tc": "y"}]}
    assert dead_include_values(partial) == []


def test_no_workflow_has_an_include_value_that_never_takes_effect():
    found = {name: dead for name, matrix in _static_matrices() if (dead := dead_include_values(matrix))}
    assert not found, found
