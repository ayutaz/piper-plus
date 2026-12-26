"""Tests for scripts/check_language_parity.py (#1060).

The gate compared three language lists as sets, so three empty lists agreed
("OK ... on 0 languages") and passed. A missing or unparsable source crashed
with a traceback instead of a gate error.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_language_parity.py"

WEBUI = "SAMPLE_TEXTS = {{{}}}\n"
CLI = 'parser.add_argument("--language", choices=[{}])\n'
TEST = 'assert data["languages"] == [{}]\n'


@pytest.fixture
def gate(monkeypatch):
    spec = importlib.util.spec_from_file_location("check_language_parity", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "check_language_parity", module)
    spec.loader.exec_module(module)
    return module


def _sources(gate, monkeypatch, tmp_path, webui, cli, test):
    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    for attr, name, text in (
        ("WEBUI_PATH", "app.py", webui),
        ("CLI_PATH", "inference.py", cli),
        ("TEST_PATH", "test_openai_api.py", test),
    ):
        path = tmp_path / name
        if text is not None:
            path.write_text(text, encoding="utf-8")
        monkeypatch.setattr(gate, attr, path)


def test_the_committed_sources_pass(gate):
    assert gate.main() == 0


def test_matching_lists_pass(gate, monkeypatch, tmp_path):
    _sources(
        gate,
        monkeypatch,
        tmp_path,
        WEBUI.format('"ja": "x", "en": "y"'),
        CLI.format('"en", "ja"'),
        TEST.format('"en", "ja"'),
    )
    assert gate.main() == 0


def test_three_empty_lists_fail(gate, monkeypatch, tmp_path):
    _sources(
        gate,
        monkeypatch,
        tmp_path,
        WEBUI.format(""),
        CLI.format(""),
        TEST.format(""),
    )
    assert gate.main() == 1


@pytest.mark.parametrize("missing", ["webui", "cli", "test"])
def test_a_missing_source_fails(gate, monkeypatch, tmp_path, missing):
    texts = {
        "webui": WEBUI.format('"en": "y"'),
        "cli": CLI.format('"en"'),
        "test": TEST.format('"en"'),
    }
    texts[missing] = None
    _sources(gate, monkeypatch, tmp_path, **texts)
    assert gate.main() == 1


def test_an_unparsable_source_fails(gate, monkeypatch, tmp_path):
    _sources(
        gate,
        monkeypatch,
        tmp_path,
        "SAMPLE_TEXTS = {\n",
        CLI.format('"en"'),
        TEST.format('"en"'),
    )
    assert gate.main() == 1


def test_drift_fails(gate, monkeypatch, tmp_path):
    _sources(
        gate,
        monkeypatch,
        tmp_path,
        WEBUI.format('"en": "y", "sv": "z"'),
        CLI.format('"en"'),
        TEST.format('"en"'),
    )
    assert gate.main() == 1


def test_pt_dialect_codes_count_as_pt(gate, monkeypatch, tmp_path):
    """Issue #1399: the WebUI's pt-PT sample and the CLI's dialect choices are pt."""
    _sources(
        gate,
        monkeypatch,
        tmp_path,
        WEBUI.format('"en": "y", "pt": "z", "pt-PT": "w"'),
        CLI.format('"en", "pt", "pt-BR", "pt-br", "pt-PT", "pt-pt"'),
        TEST.format('"en", "pt"'),
    )
    assert gate.main() == 0


def test_a_dialect_code_does_not_hide_a_missing_base_language(gate, monkeypatch, tmp_path):
    _sources(
        gate,
        monkeypatch,
        tmp_path,
        WEBUI.format('"en": "y", "pt-PT": "w"'),
        CLI.format('"en", "pt-PT"'),
        TEST.format('"en", "sv"'),
    )
    assert gate.main() == 1
