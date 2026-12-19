"""Tests for scripts/check_benchmark_json.py (#1060).

The gate exited 0 when it found no benchmark JSON at all, and the per-run
latency keys of the RTF baseline (``latency_p50_ms`` / ``latency_p95_ms``)
had no bounds: 0, the ``-1`` "unknown" sentinel and absurdly large values
passed, as did ``rtf = -1``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_benchmark_json.py"


@pytest.fixture
def gate(monkeypatch):
    spec = importlib.util.spec_from_file_location("check_benchmark_json", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "check_benchmark_json", module)
    spec.loader.exec_module(module)
    return module


def _baseline(tmp_path, monkeypatch, gate, short: dict) -> Path:
    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    path = tmp_path / "multi-runtime-rtf-baseline.json"
    run = {"rtf": 0.5, "latency_p50_ms": 100.0, "latency_p95_ms": 120.0}
    data = {"runtimes": {"python": {"short": {**run, **short}, "medium": run}}}
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_the_committed_benchmarks_pass(gate):
    assert gate.main([]) == 0


def test_no_file_in_scope_fails(gate, monkeypatch, tmp_path):
    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    assert gate.main([]) == 1


def test_arguments_without_a_json_file_fail(gate):
    assert gate.main(["README.md"]) == 1


def test_a_valid_baseline_passes(gate, monkeypatch, tmp_path):
    path = _baseline(tmp_path, monkeypatch, gate, {})
    assert gate.main([str(path)]) == 0


def test_null_placeholders_pass(gate, monkeypatch, tmp_path):
    nulls = {"rtf": None, "latency_p50_ms": None, "latency_p95_ms": None}
    path = _baseline(tmp_path, monkeypatch, gate, nulls)
    assert gate.main([str(path)]) == 0


@pytest.mark.parametrize("key", ["latency_p50_ms", "latency_p95_ms", "rtf"])
@pytest.mark.parametrize("value", [-50.0, -1, 0, 2_000_000.0])
def test_an_out_of_range_run_value_fails(gate, monkeypatch, tmp_path, key, value):
    path = _baseline(tmp_path, monkeypatch, gate, {key: value})
    assert gate.main([str(path)]) == 1


def test_the_legacy_g2p_sentinel_still_passes(gate, monkeypatch, tmp_path):
    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    path = tmp_path / "baseline_results.json"
    path.write_text(json.dumps([{"g2p_ms": -1, "ort_ms": 10.0}]), encoding="utf-8")
    assert gate.main([str(path)]) == 0
