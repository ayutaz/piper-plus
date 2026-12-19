"""Tests for scripts/check_spec_meta.py (#1060).

With no spec TOML found (a moved directory, a glob that stops matching) the
gate printed "nothing to check" and exited 0.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_spec_meta.py"


@pytest.fixture
def gate(monkeypatch):
    spec = importlib.util.spec_from_file_location("check_spec_meta", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "check_spec_meta", module)
    spec.loader.exec_module(module)
    return module


def test_the_committed_specs_pass(gate):
    assert gate.main() == 0


def test_a_missing_spec_directory_fails(gate, monkeypatch, tmp_path):
    monkeypatch.setattr(gate, "SPEC_DIR", tmp_path / "absent")
    assert gate.main() == 1


def test_no_spec_toml_fails(gate, monkeypatch, tmp_path):
    (tmp_path / "_implementation-map.auto.toml").write_text("", encoding="utf-8")
    monkeypatch.setattr(gate, "SPEC_DIR", tmp_path)
    assert gate.main() == 1


def test_a_spec_with_meta_passes(gate, monkeypatch, tmp_path):
    (tmp_path / "a.toml").write_text(
        '[meta]\nforward_compat_policy = "strict"\n', encoding="utf-8"
    )
    monkeypatch.setattr(gate, "SPEC_DIR", tmp_path)
    assert gate.main() == 0


@pytest.mark.parametrize(
    "text",
    ["x = 1\n", "[meta]\n", '[meta]\nforward_compat_policy = "loose"\n', "[meta\n"],
)
def test_a_spec_without_a_valid_meta_fails(gate, monkeypatch, tmp_path, text):
    (tmp_path / "a.toml").write_text(text, encoding="utf-8")
    monkeypatch.setattr(gate, "SPEC_DIR", tmp_path)
    assert gate.main() == 1
