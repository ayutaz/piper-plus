from __future__ import annotations

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]


def _setup_uv_cache() -> dict:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/python-tests.yml").read_text(encoding="utf-8")
    )
    step = next(
        step
        for step in workflow["jobs"]["test"]["steps"]
        if step.get("id") == "setup-uv"
    )
    return step["with"]


def test_python_tests_uv_cache_is_matrix_and_dependency_scoped():
    cache = _setup_uv_cache()
    assert cache["enable-cache"] is True
    suffix = cache["cache-suffix"]
    assert "runner.os" in suffix
    assert "runner.arch" in suffix
    assert "matrix.python-version" in suffix
    glob = cache["cache-dependency-glob"]
    for path in (
        ".github/workflows/python-tests.yml",
        "pyproject.toml",
        "uv.lock",
        "src/python/pyproject.toml",
        "src/python/g2p/pyproject.toml",
        "src/python/g2p/uv.lock",
        "src/python_run/pyproject.toml",
        "src/python_run/setup.py",
    ):
        assert path in glob


def test_python_tests_uv_cache_writes_dev_and_same_repo_pr_only():
    save = _setup_uv_cache()["save-cache"]
    assert "github.event_name == 'push'" in save
    assert "github.ref == 'refs/heads/dev'" in save
    assert "github.event_name == 'pull_request'" in save
    assert "github.event.pull_request.head.repo.full_name == github.repository" in save
