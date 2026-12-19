"""Tests for scripts/check_cargo_lock_duplicates.py (#1060).

The baseline only ever capped counts from above. An allowlisted crate that was
no longer duplicated (``ndarray``, ``windows_i686_gnullvm``) printed a Note and
passed, and a cap above the real count (``windows-sys = 4`` with 3 versions)
stayed, so a later PR could add duplicates back up to the old cap unnoticed.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_cargo_lock_duplicates.py"


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("check_cargo_lock_duplicates", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "check_cargo_lock_duplicates", module)
    spec.loader.exec_module(module)
    return module


def _lock(packages: dict[str, int]) -> str:
    out = ["version = 4", ""]
    for name, count in packages.items():
        for i in range(count):
            out += ["[[package]]", f'name = "{name}"', f'version = "{i}.0.0"', ""]
    return "\n".join(out)


def _run(gate, monkeypatch, tmp_path, packages, baseline: str | None) -> int:
    lock = tmp_path / "Cargo.lock"
    lock.write_text(_lock(packages), encoding="utf-8")
    toml = tmp_path / "baseline.toml"
    if baseline is not None:
        toml.write_text(baseline, encoding="utf-8")
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    monkeypatch.setattr(gate, "LOCKFILE", lock)
    monkeypatch.setattr(gate, "BASELINE", toml)
    return gate.main()


def test_the_committed_lockfile_matches_the_baseline(gate):
    assert gate.main() == 0


def test_an_exact_baseline_passes(gate, monkeypatch, tmp_path):
    baseline = '[allowlist]\n"syn" = 2\n"windows-sys" = 3\n'
    packages = {"syn": 2, "windows-sys": 3, "serde": 1}
    assert _run(gate, monkeypatch, tmp_path, packages, baseline) == 0


def test_a_new_duplicate_fails(gate, monkeypatch, tmp_path):
    packages = {"syn": 2, "rand": 2}
    assert _run(gate, monkeypatch, tmp_path, packages, '[allowlist]\n"syn" = 2\n') == 1


def test_a_count_above_the_cap_fails(gate, monkeypatch, tmp_path):
    assert _run(gate, monkeypatch, tmp_path, {"syn": 3}, '[allowlist]\n"syn" = 2\n') == 1


def test_a_stale_entry_fails(gate, monkeypatch, tmp_path):
    baseline = '[allowlist]\n"syn" = 2\n"ndarray" = 2\n'
    packages = {"syn": 2, "ndarray": 1}
    assert _run(gate, monkeypatch, tmp_path, packages, baseline) == 1


def test_an_entry_for_an_absent_crate_fails(gate, monkeypatch, tmp_path):
    baseline = '[allowlist]\n"syn" = 2\n"gone" = 2\n'
    assert _run(gate, monkeypatch, tmp_path, {"syn": 2}, baseline) == 1


def test_a_cap_above_the_count_fails(gate, monkeypatch, tmp_path):
    baseline = '[allowlist]\n"windows-sys" = 4\n'
    assert _run(gate, monkeypatch, tmp_path, {"windows-sys": 3}, baseline) == 1


@pytest.mark.parametrize(
    "baseline",
    [None, "[allowlist\n", "x = 1\n", '[allowlist]\n"syn" = "2"\n', '[allowlist]\n"syn" = 1\n'],
)
def test_a_missing_or_malformed_baseline_fails(gate, monkeypatch, tmp_path, baseline):
    assert _run(gate, monkeypatch, tmp_path, {"syn": 2}, baseline) == 1


def test_a_lockfile_without_packages_fails(gate, monkeypatch, tmp_path):
    assert _run(gate, monkeypatch, tmp_path, {}, "[allowlist]\n") == 1
