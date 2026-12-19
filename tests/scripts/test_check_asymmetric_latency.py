"""Tests for scripts/check_asymmetric_latency.py (#1060).

The gate used to pass when there was nothing to compare: a missing baseline,
an empty ``runtimes`` table and an all-null baseline all exited 0, and a
negative ``short`` latency (-50 ms) gave a ratio below the warn threshold.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_asymmetric_latency.py"


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("check_asymmetric_latency", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "check_asymmetric_latency", module)
    spec.loader.exec_module(module)
    return module


def _runtime(short, medium):
    return {
        "short": {"latency_p50_ms": short},
        "medium": {"latency_p50_ms": medium},
    }


def _write(tmp_path, data) -> Path:
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _run(gate, monkeypatch, path) -> int:
    monkeypatch.setattr(gate, "BASELINE", path)
    return gate.main()


def test_the_committed_baseline_passes(gate):
    assert gate.main() == 0


def test_a_missing_baseline_fails(gate, monkeypatch, tmp_path):
    assert _run(gate, monkeypatch, tmp_path / "absent.json") == 1


def test_an_unreadable_baseline_fails(gate, monkeypatch, tmp_path):
    path = tmp_path / "baseline.json"
    path.write_text("{not json", encoding="utf-8")
    assert _run(gate, monkeypatch, path) == 1


@pytest.mark.parametrize("data", [{}, {"runtimes": {}}, {"runtimes": []}])
def test_no_runtimes_fails(gate, monkeypatch, tmp_path, data):
    assert _run(gate, monkeypatch, _write(tmp_path, data)) == 1


def test_an_all_null_baseline_fails(gate, monkeypatch, tmp_path):
    data = {"runtimes": {"a": _runtime(None, None), "b": _runtime(None, None)}}
    assert _run(gate, monkeypatch, _write(tmp_path, data)) == 1


def test_a_null_runtime_beside_a_measured_one_is_skipped(gate, monkeypatch, tmp_path):
    data = {"runtimes": {"a": _runtime(100.0, 100.0), "wasm": _runtime(None, None)}}
    assert _run(gate, monkeypatch, _write(tmp_path, data)) == 0


@pytest.mark.parametrize(
    ("short", "medium"),
    [
        (-50.0, 100.0),
        (100.0, -50.0),
        (0, 100.0),
        (100.0, 0),
        (2_000_000.0, 1_500_000.0),
        ("100", 100.0),
        (True, 100.0),
        (float("nan"), 100.0),
        (100.0, None),
        (None, 100.0),
    ],
)
def test_an_invalid_latency_fails(gate, monkeypatch, tmp_path, short, medium):
    data = {"runtimes": {"ok": _runtime(100.0, 100.0), "bad": _runtime(short, medium)}}
    assert _run(gate, monkeypatch, _write(tmp_path, data)) == 1


def test_a_ratio_at_the_fail_threshold_fails(gate, monkeypatch, tmp_path):
    data = {"runtimes": {"a": _runtime(300.0, 100.0)}}
    assert _run(gate, monkeypatch, _write(tmp_path, data)) == 1


def test_a_ratio_at_the_warn_threshold_only_warns(gate, monkeypatch, tmp_path):
    data = {"runtimes": {"a": _runtime(200.0, 100.0)}}
    assert _run(gate, monkeypatch, _write(tmp_path, data)) == 0
