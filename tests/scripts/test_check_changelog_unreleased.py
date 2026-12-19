"""Tests for scripts/check_changelog_unreleased.py (#1060).

Without a ``## [Unreleased]`` heading the gate printed a WARN and exited 0,
so renaming or dropping the heading switched the check off. An unparsable
release-versions.toml crashed with a traceback.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_changelog_unreleased.py"

VERSIONS = '[python]\nexpected_prefix = "2.1."\n'


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("check_changelog_unreleased", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "check_changelog_unreleased", module)
    spec.loader.exec_module(module)
    return module


def _inputs(gate, monkeypatch, tmp_path, changelog: str, versions: str = VERSIONS):
    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    log = tmp_path / "CHANGELOG.md"
    log.write_text(changelog, encoding="utf-8")
    toml = tmp_path / "release-versions.toml"
    toml.write_text(versions, encoding="utf-8")
    monkeypatch.setattr(gate, "CHANGELOG_PATH", log)
    monkeypatch.setattr(gate, "RELEASE_VERSIONS_PATH", toml)


def test_the_committed_changelog_passes(gate):
    assert gate.main() == 0


def test_a_clean_unreleased_section_passes(gate, monkeypatch, tmp_path):
    _inputs(gate, monkeypatch, tmp_path, "# Changelog\n\n## [Unreleased]\n\n### Fixed\n")
    assert gate.main() == 0


def test_a_stray_release_heading_fails(gate, monkeypatch, tmp_path):
    _inputs(gate, monkeypatch, tmp_path, "## [Unreleased]\n\n### [2.1.0]\n")
    assert gate.main() == 1


@pytest.mark.parametrize("text", ["# Changelog\n\n## [2.1.0]\n", "", "## Unreleasedness\n"])
def test_a_changelog_without_unreleased_fails(gate, monkeypatch, tmp_path, text):
    _inputs(gate, monkeypatch, tmp_path, text)
    assert gate.main() == 1


def test_an_unparsable_release_versions_fails(gate, monkeypatch, tmp_path):
    _inputs(gate, monkeypatch, tmp_path, "## [Unreleased]\n", "[python\n")
    assert gate.main() == 1
