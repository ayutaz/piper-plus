"""Regression tests for the Python OpenJTalk lock/CI version gate."""

from __future__ import annotations

from pathlib import Path

from scripts.check_pyopenjtalk_post9_sync import check


def _tree(root: Path, *, version: str = "0.4.1.post9", helper: bool = True):
    for relative in (
        "uv.lock",
        "src/python/g2p/uv.lock",
        "environments/webui/uv.lock",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f'[[package]]\nname = "pyopenjtalk-plus"\nversion = "{version}"\n', encoding="utf-8"
        )
    for relative in (
        ".github/workflows/python-tests.yml",
        ".github/workflows/dev-build-all.yml",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "python scripts/read_pyopenjtalk_locked_version.py\n"
            + ("pip install pyopenjtalk-plus==${OPENJTALK_VERSION}\n" if helper else ""),
            encoding="utf-8",
        )
    for relative in (
        "pyproject.toml",
        "src/python/pyproject.toml",
        "src/python/g2p/pyproject.toml",
        "src/python_run/requirements.txt",
        "huggingface-space/requirements.txt",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"pyopenjtalk-plus>={version}\n", encoding="utf-8")
    spec = root / "docs/spec/dictionary-versions.toml"
    spec.parent.mkdir(parents=True, exist_ok=True)
    spec.write_text(
        'version = "0.4.1.post9"\n'
        'sdist_url = "https://x/pyopenjtalk_plus-0.4.1.post9.tar.gz"\n',
        encoding="utf-8",
    )


def test_current_repository_is_post9_consistent():
    root = Path(__file__).resolve().parents[2]
    assert check(root) == []


def test_lock_drift_is_reported(tmp_path):
    _tree(tmp_path)
    (tmp_path / "src/python/g2p/uv.lock").write_text(
        '[[package]]\nname = "pyopenjtalk-plus"\nversion = "0.4.1.post8"\n',
        encoding="utf-8",
    )
    errors = check(tmp_path)
    assert any("locks disagree" in error for error in errors)


def test_ci_lock_helper_drift_is_reported(tmp_path):
    _tree(tmp_path, helper=False)
    errors = check(tmp_path)
    assert any("no install pin sourced" in error for error in errors)
