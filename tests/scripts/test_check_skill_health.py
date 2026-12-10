"""Regression tests for resolving scripts referenced by skills."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_skill_health.py"


def _load_module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("check_skill_health", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def gate():
    return _load_module()


def _skill(tmp_path: Path, text: str) -> Path:
    skill_dir = tmp_path / ".claude" / "skills" / "demo"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: demo\n"
        "description: A sufficiently long description for this test skill used by the regression tests.\n"
        "---\n"
        f"{text}\n",
        encoding="utf-8",
    )
    return skill_dir


def test_nested_existing_script_references_pass(gate, tmp_path, monkeypatch):
    (tmp_path / "tests" / "scripts").mkdir(parents=True)
    (tmp_path / "tests" / "scripts" / "existing.py").write_text("", encoding="utf-8")
    nested = tmp_path / "src" / "wasm" / "openjtalk-web" / "scripts"
    nested.mkdir(parents=True)
    (nested / "existing.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "relative.py").write_text("", encoding="utf-8")

    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    skill_dir = _skill(
        tmp_path,
        "\n".join(
            [
                "tests/scripts/existing.py",
                "src/wasm/openjtalk-web/scripts/existing.sh",
                "../../../scripts/relative.py",
            ]
        ),
    )

    assert gate.check_skill(skill_dir) == []


def test_nested_missing_reference_does_not_fall_back_to_root_scripts(
    gate, tmp_path, monkeypatch
):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "same-name.py").write_text("", encoding="utf-8")

    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    skill_dir = _skill(tmp_path, "src/python/scripts/same-name.py")

    errors = gate.check_skill(skill_dir)
    assert len(errors) == 1
    assert "src/python/scripts/same-name.py" in errors[0]


def test_root_and_relative_missing_references_still_fail(gate, tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    skill_dir = _skill(
        tmp_path,
        "\n".join(
            [
                "scripts/missing-start.py",
                "  scripts/missing-space.py",
                "`scripts/missing-backtick.py`",
                "(scripts/missing-paren.py)",
                "../../scripts/missing-relative.py",
            ]
        ),
    )

    errors = gate.check_skill(skill_dir)
    assert len(errors) == 5
    assert all("references" in error and "file does not exist" in error for error in errors)
    assert any("../../scripts/missing-relative.py" in error for error in errors)
