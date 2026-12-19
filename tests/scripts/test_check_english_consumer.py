"""Tests for the fixture check of scripts/check_english_consumer.py (#1060).

The consumer check looped over ``fixture["cases"]`` and
``fixture["mixed_cases"]``; with both lists empty it compared nothing and
reported success.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_english_consumer.py"
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "english_g2p_compat.json"


@pytest.fixture
def consumer(monkeypatch):
    spec = importlib.util.spec_from_file_location("check_english_consumer", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "check_english_consumer", module)
    spec.loader.exec_module(module)
    return module


def _write(tmp_path, data) -> Path:
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_the_committed_fixture_loads(consumer):
    fixture = consumer.load_fixture(FIXTURE)
    assert fixture["cases"]
    assert fixture["mixed_cases"]


@pytest.mark.parametrize(
    "data",
    [
        {"cases": [], "mixed_cases": []},
        {"cases": [{"text": "a"}], "mixed_cases": []},
        {"cases": [], "mixed_cases": [{"text": "a"}]},
        {"mixed_cases": [{"text": "a"}]},
        {"cases": {"text": "a"}, "mixed_cases": [{"text": "a"}]},
        [],
    ],
)
def test_a_fixture_without_cases_fails(consumer, tmp_path, data):
    with pytest.raises(ValueError):
        consumer.load_fixture(_write(tmp_path, data))


def test_an_unreadable_fixture_fails(consumer, tmp_path):
    path = tmp_path / "fixture.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        consumer.load_fixture(path)
