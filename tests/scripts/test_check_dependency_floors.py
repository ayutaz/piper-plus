"""Tests for scripts/check_dependency_floors.py (Issue #709)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_dependency_floors.py"


@pytest.fixture(scope="module")
def floors():
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("check_dependency_floors", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


NLTK = {
    "package": "nltk",
    "minimum": "3.10.4",
    "fixed_advisories": ["GHSA-8mgp-746c-j5xp"],
    "issue": 709,
}


def test_floor_below_minimum_fails(floors):
    files = {"pyproject.toml": 'dependencies = [\n    "nltk>=3.10.0",\n]\n'}
    errors = floors.check(files, [NLTK])
    assert any("pyproject.toml:2" in e and "3.10.0" in e for e in errors)


def test_floor_at_minimum_passes(floors):
    files = {"pyproject.toml": 'dependencies = ["nltk>=3.10.4"]\n'}
    assert floors.check(files, [NLTK]) == []


def test_workflow_pip_install_floor_is_checked(floors):
    files = {
        "pyproject.toml": '"nltk>=3.10.4"\n',
        ".github/workflows/x.yml": 'run: pip install inflect "nltk>=3.10.0"\n',
    }
    errors = floors.check(files, [NLTK])
    assert any(".github/workflows/x.yml:1" in e for e in errors)


def test_lock_version_below_minimum_fails(floors):
    files = {
        "pyproject.toml": '"nltk>=3.10.4"\n',
        "uv.lock": '[[package]]\nname = "nltk"\nversion = "3.10.3"\n',
    }
    errors = floors.check(files, [NLTK])
    assert any("uv.lock" in e and "3.10.3" in e for e in errors)


def test_lock_version_at_minimum_passes(floors):
    files = {
        "pyproject.toml": '"nltk>=3.10.4"\n',
        "uv.lock": '[[package]]\nname = "nltk"\nversion = "3.10.4"\n',
    }
    assert floors.check(files, [NLTK]) == []


def test_lock_recorded_specifier_below_minimum_fails(floors):
    """uv.lock records each member's requirements. A stale record means the
    lock was not regenerated after the floor moved (PR #852: uv 0.12 kept
    `specifier = ">=3.10.0"` for a requirements.txt-driven member, and
    `uv lock --check` on uv 0.13 failed in CI)."""
    files = {
        "pyproject.toml": '"nltk>=3.10.4"\n',
        "uv.lock": (
            "[package.metadata]\nrequires-dist = [\n"
            '    { name = "nltk", specifier = ">=3.10.0" },\n'
            '    { name = "nltk", marker = "extra == \'en\'", specifier = ">=3.10.4" },\n'
            "]\n"
        ),
    }
    errors = floors.check(files, [NLTK])
    assert len(errors) == 1
    assert "uv.lock:3" in errors[0] and "3.10.0" in errors[0]


def test_no_floor_site_fails(floors):
    """A gate that finds nothing to check must not pass silently."""
    errors = floors.check({"pyproject.toml": '"numpy>=1.26"\n'}, [NLTK])
    assert any("no floor" in e for e in errors)


def test_floor_in_comment_is_not_a_declaration(floors):
    """History comments name old floors (`旧 floor nltk>=3.9.4`)."""
    files = {
        "pyproject.toml": '"nltk>=3.10.4"\n',
        ".github/workflows/x.yml": "        #   旧 floor `nltk>=3.9.4` は範囲の内側\n",
        "src/requirements.txt": "#   nltk>=3.9.4 was the old floor\nnltk>=3.10.4\n",
    }
    assert floors.check(files, [NLTK]) == []


def test_similar_package_name_is_not_matched(floors):
    files = {"pyproject.toml": '"nltk>=3.10.4"\n"nltk-extras>=0.1"\n'}
    assert floors.check(files, [NLTK]) == []


@pytest.mark.parametrize(
    "line",
    [
        "            --ignore-vuln GHSA-8mgp-746c-j5xp",
        "          allow-ghsas: GHSA-8mgp-746c-j5xp",
        "          allow-ghsas: GHSA-aaaa-bbbb-cccc, GHSA-8mgp-746c-j5xp",
    ],
)
def test_suppression_of_fixed_advisory_fails(floors, line: str):
    """Once the floor is above the affected range, keeping the suppression
    only hides a regression to a vulnerable version (Issue #709, #588)."""
    files = {
        "pyproject.toml": '"nltk>=3.10.4"\n',
        ".github/workflows/security-audit.yml": line + "\n",
    }
    errors = floors.check(files, [NLTK])
    assert any("GHSA-8mgp-746c-j5xp" in e and "suppress" in e for e in errors)


def test_advisory_mentioned_in_comment_is_allowed(floors):
    files = {
        "pyproject.toml": '"nltk>=3.10.4"\n',
        ".github/workflows/security-audit.yml": (
            "        #   - GHSA-8mgp-746c-j5xp (nltk <= 3.10.3) — 3.10.4 で解除\n"
        ),
    }
    assert floors.check(files, [NLTK]) == []


def test_repository_satisfies_spec(floors):
    """The committed tree must pass the committed spec."""
    spec = floors.load_floors(REPO_ROOT / "docs" / "spec" / "dependency-floors.toml")
    assert {f["package"] for f in spec} >= {"nltk", "joblib"}
    errors = floors.check(floors.collect_files(REPO_ROOT), spec)
    assert errors == []


# --- #1057: specifiers other than `>=` -------------------------------------


def test_issue_1057_repro_pins_below_floor_fail(floors):
    """#1057 の再現: `>=` の宣言があると、 workflow の `==` / `~=` で floor
    未満を入れても check() は [] を返していた。"""
    files = {
        "requirements.txt": "nltk>=3.10.4\n",
        ".github/workflows/x.yml": 'run: pip install nltk==3.9.1 "nltk~=3.8"\n',
    }
    errors = floors.check(files, [NLTK])
    assert len(errors) == 2, errors
    assert any("nltk==3.9.1" in e and "x.yml:1" in e for e in errors)
    assert any("nltk~=3.8" in e and "x.yml:1" in e for e in errors)


@pytest.mark.parametrize(
    "decl",
    [
        "nltk==3.9.1",
        "nltk~=3.8",
        "nltk~=3.10.0",
        "nltk==3.10.*",
        "nltk>3.9",
        "nltk<4",
        "nltk!=3.10.3",
        "nltk<=3.10.4",
        "nltk",
        "nltk[extra]",
        "nltk>=3.9,<4",
        "nltk ; python_version >= '3.10'",
    ],
)
def test_specifier_that_allows_a_version_below_the_floor_fails(floors, decl):
    files = {"requirements.txt": f"{decl}\n"}
    errors = floors.check(files, [NLTK])
    assert any("requirements.txt:1" in e for e in errors), errors


@pytest.mark.parametrize(
    "decl",
    [
        "nltk>=3.10.4",
        "nltk==3.10.4",
        "nltk~=3.10.4",
        "nltk==3.11.*",
        "nltk>=3.10.4,<4",
        "nltk>=3.11",
        "NLTK>=3.10.4",
        "nltk[extra] >= 3.10.4 ; python_version >= '3.10'",
    ],
)
def test_specifier_that_keeps_the_floor_passes(floors, decl):
    files = {"requirements.txt": f"{decl}\n"}
    assert floors.check(files, [NLTK]) == []


@pytest.mark.parametrize(
    "run",
    [
        "pip install inflect nltk pypinyin",
        "python -m pip install --upgrade nltk",
        "uv pip install --system nltk",
        "uv add nltk",
        "pip3 install \\\n            nltk",
    ],
)
def test_workflow_install_without_version_fails(floors, run):
    """バージョン無しで入れると resolver は脆弱な版も選べる (#1057)。"""
    files = {
        "pyproject.toml": '"nltk>=3.10.4"\n',
        ".github/workflows/x.yml": f"run: {run}\n",
    }
    errors = floors.check(files, [NLTK])
    assert len(errors) == 1, errors
    assert ".github/workflows/x.yml:1" in errors[0]


@pytest.mark.parametrize(
    "text",
    [
        "- name: Download NLTK data\n",
        "  python -c \"import nltk; nltk.download('punkt')\"\n",
        "  pip install -r requirements.txt  # pulls nltk\n",
        "  pip install nltk-extras\n",
    ],
)
def test_workflow_mentions_that_are_not_installs_pass(floors, text):
    files = {"pyproject.toml": '"nltk>=3.10.4"\n', ".github/workflows/x.yml": text}
    assert floors.check(files, [NLTK]) == []


def test_pyproject_bare_dependency_fails(floors):
    files = {
        "pyproject.toml": (
            '[project]\nname = "x"\ndependencies = [\n    "numpy",\n    "nltk",\n]\n'
        )
    }
    errors = floors.check(files, [NLTK])
    assert any("pyproject.toml:5" in e for e in errors), errors


def test_pyproject_non_dependency_strings_are_ignored(floors):
    """isort の known-third-party などは依存の宣言ではない。"""
    files = {
        "pyproject.toml": (
            '[project]\ndependencies = ["nltk>=3.10.4"]\n'
            '[tool.ruff.lint.isort]\nknown-third-party = ["nltk"]\n'
        )
    }
    assert floors.check(files, [NLTK]) == []


def test_lock_recorded_pin_below_minimum_fails(floors):
    files = {
        "pyproject.toml": '"nltk>=3.10.4"\n',
        "uv.lock": (
            "[package.metadata]\nrequires-dist = [\n"
            '    { name = "nltk", specifier = "==3.9.1" },\n'
            "]\n"
        ),
    }
    errors = floors.check(files, [NLTK])
    assert len(errors) == 1, errors
    assert "uv.lock:3" in errors[0] and "==3.9.1" in errors[0]
