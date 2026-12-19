"""Tests for scripts/check_unwrap_density.py (#1060).

The budget listed crates by hand: a listed crate that did not exist only
warned, a workspace crate missing from the budget was never scanned, an entry
without ``max_pct`` silently got 5%, and a crate with no source lines was
skipped. The budgets were also loose (piper-core 2.5% against 1.7-1.9%
measured, room for about 200 more unwraps).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_unwrap_density.py"

# Headroom the committed budget allows above the measured density.
HEADROOM_PCT = 0.2
# How far the density may fall below the value the budget was set from before
# the budget must be lowered. Adding lines without unwraps lowers the density,
# so without this slack every pull request that grows a crate would have to
# re-ratchet the budget and would conflict with the next one that does.
DRIFT_SLACK_PCT = 0.05
# Crates whose cap is fixed instead: piper-cli has about 1100 lines, so 0.2 pt
# is only about 2 unwraps and a few added tests would exceed it.
FIXED_CAPS = {"piper-cli": 1.2}


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("check_unwrap_density", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "check_unwrap_density", module)
    spec.loader.exec_module(module)
    return module


def _tree(
    gate,
    monkeypatch,
    tmp_path,
    members: list[str] | None,
    crates: dict[str, tuple[int, int]],
    budget: str,
) -> None:
    """crates: name -> (unwrap lines, plain lines) written under src/lib.rs."""
    rust = tmp_path / "src" / "rust"
    rust.mkdir(parents=True)
    if members is not None:
        listed = ", ".join(f'"{m}"' for m in members)
        (rust / "Cargo.toml").write_text(
            f"[workspace]\nmembers = [{listed}]\n", encoding="utf-8"
        )
    for name, (unwraps, plain) in crates.items():
        src = rust / name / "src"
        src.mkdir(parents=True)
        lines = ["x.unwrap();"] * unwraps + ["let a = 1;"] * plain
        (src / "lib.rs").write_text("\n".join(lines), encoding="utf-8")
    toml = tmp_path / "budget.toml"
    toml.write_text(budget, encoding="utf-8")
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    monkeypatch.setattr(gate, "WORKSPACE", rust / "Cargo.toml")
    monkeypatch.setattr(gate, "BUDGET", toml)


def test_the_committed_budget_passes(gate):
    assert gate.main() == 0


def test_the_committed_budget_is_measured_plus_headroom(gate):
    """Each max_pct is the measured density + 0.2 (rounded up to 0.01, plus
    DRIFT_SLACK_PCT for code added since), except the fixed caps."""
    import tomllib

    spec = tomllib.loads(gate.BUDGET.read_text(encoding="utf-8"))
    for name, entry in spec["crates"].items():
        if name in FIXED_CAPS:
            assert entry["max_pct"] == FIXED_CAPS[name], name
            continue
        unwraps, lines = gate._scan_crate(gate.ROOT / "src" / "rust" / name)
        pct = unwraps / lines * 100.0
        assert pct <= entry["max_pct"] <= pct + HEADROOM_PCT + DRIFT_SLACK_PCT + 0.01, name


def test_a_crate_within_budget_passes(gate, monkeypatch, tmp_path):
    _tree(gate, monkeypatch, tmp_path, ["a"], {"a": (1, 99)}, "[crates.a]\nmax_pct = 1.2\n")
    assert gate.main() == 0


def test_a_crate_over_budget_fails(gate, monkeypatch, tmp_path):
    _tree(gate, monkeypatch, tmp_path, ["a"], {"a": (2, 98)}, "[crates.a]\nmax_pct = 1.2\n")
    assert gate.main() == 1


def test_a_workspace_crate_without_a_budget_fails(gate, monkeypatch, tmp_path):
    _tree(
        gate,
        monkeypatch,
        tmp_path,
        ["a", "b"],
        {"a": (1, 99), "b": (1, 99)},
        "[crates.a]\nmax_pct = 1.2\n",
    )
    assert gate.main() == 1


def test_a_budget_for_a_crate_outside_the_workspace_fails(gate, monkeypatch, tmp_path):
    _tree(
        gate,
        monkeypatch,
        tmp_path,
        ["a"],
        {"a": (1, 99)},
        "[crates.a]\nmax_pct = 1.2\n[crates.gone]\nmax_pct = 1.0\n",
    )
    assert gate.main() == 1


def test_a_member_without_sources_fails(gate, monkeypatch, tmp_path):
    _tree(gate, monkeypatch, tmp_path, ["a"], {}, "[crates.a]\nmax_pct = 1.2\n")
    assert gate.main() == 1


def test_a_member_with_empty_sources_fails(gate, monkeypatch, tmp_path):
    _tree(gate, monkeypatch, tmp_path, ["a"], {"a": (0, 0)}, "[crates.a]\nmax_pct = 1.2\n")
    (tmp_path / "src" / "rust" / "a" / "src" / "lib.rs").unlink()
    assert gate.main() == 1


@pytest.mark.parametrize("entry", ["", 'max_pct = "1.2"\n', "max_pct = -1\n", "max_pct = true\n"])
def test_a_budget_without_a_valid_max_fails(gate, monkeypatch, tmp_path, entry):
    _tree(gate, monkeypatch, tmp_path, ["a"], {"a": (1, 99)}, f"[crates.a]\n{entry}")
    assert gate.main() == 1


@pytest.mark.parametrize("members", [None, []])
def test_a_missing_or_empty_workspace_fails(gate, monkeypatch, tmp_path, members):
    _tree(gate, monkeypatch, tmp_path, members, {"a": (1, 99)}, "[crates.a]\nmax_pct = 1.2\n")
    assert gate.main() == 1
