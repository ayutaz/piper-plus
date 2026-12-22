"""The default-hop part of scripts/check_short_text_contract.py (#1084).

Every runtime resolves ``audio.hop_size`` with a named default hop constant
that must equal ``[trim] default_hop_size``; a hop default written as a bare
256 elsewhere in the runtime sources fails the gate.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_short_text_contract.py"


@pytest.fixture(scope="module")
def gate():
    spec = importlib.util.spec_from_file_location(
        "check_short_text_contract", SCRIPT_PATH
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _fake_tree(tmp_path: Path, gate, monkeypatch, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        gate,
        "DEFAULT_HOP_CONSTANTS",
        [("src/cpp/hop_size.hpp", r"constexpr int kDefaultHopSize = (\d+);")],
    )
    monkeypatch.setattr(
        gate,
        "HOP_LITERAL_SCAN",
        [("src/cpp", (".cpp", ".hpp")), ("src/rust", (".rs",))],
    )


def test_repository_passes(gate):
    assert gate.check_default_hop(256) == []


def test_constant_drift_is_reported(gate, tmp_path, monkeypatch):
    _fake_tree(
        tmp_path,
        gate,
        monkeypatch,
        {
            "src/cpp/hop_size.hpp": "constexpr int kDefaultHopSize = 512;\n",
            "src/rust/a.rs": "",
        },
    )
    errors = gate.check_default_hop(256)
    assert len(errors) == 1
    assert "default hop 512" in errors[0]


@pytest.mark.parametrize(
    "line",
    [
        "void f(int hopSize = 256);",
        "const int hop_size = 256;",
        "int HOP_LENGTH=256;",
    ],
)
def test_bare_256_hop_default_is_reported(gate, tmp_path, monkeypatch, line):
    _fake_tree(
        tmp_path,
        gate,
        monkeypatch,
        {
            "src/cpp/hop_size.hpp": "constexpr int kDefaultHopSize = 256;\n",
            "src/cpp/piper.hpp": f"// header\n{line}\n",
            "src/rust/a.rs": "",
        },
    )
    errors = gate.check_default_hop(256)
    assert len(errors) == 1
    assert "src/cpp/piper.hpp:2" in errors[0]


def test_rust_struct_literal_is_reported(gate, tmp_path, monkeypatch):
    _fake_tree(
        tmp_path,
        gate,
        monkeypatch,
        {
            "src/cpp/hop_size.hpp": "constexpr int kDefaultHopSize = 256;\n",
            "src/rust/a.rs": "fn d() -> A { A { hop_size: 256 } }\n",
        },
    )
    assert len(gate.check_default_hop(256)) == 1


@pytest.mark.parametrize(
    "text",
    [
        "// int hopSize = 256 was the old default\n",
        "int hopSize = kDefaultHopSize;\n",
        "if (hopSize == 256) {}\n",
        "int fftSize = 256;\n",
    ],
)
def test_comments_constants_and_comparisons_pass(gate, tmp_path, monkeypatch, text):
    _fake_tree(
        tmp_path,
        gate,
        monkeypatch,
        {
            "src/cpp/hop_size.hpp": "constexpr int kDefaultHopSize = 256;\n",
            "src/cpp/piper.cpp": text,
            "src/rust/a.rs": "",
        },
    )
    assert gate.check_default_hop(256) == []


def test_test_files_are_not_scanned(gate, tmp_path, monkeypatch):
    _fake_tree(
        tmp_path,
        gate,
        monkeypatch,
        {
            "src/cpp/hop_size.hpp": "constexpr int kDefaultHopSize = 256;\n",
            "src/cpp/tests/test_a.cpp": "int hopSize = 256;\n",
            "src/rust/a.rs": "",
        },
    )
    assert gate.check_default_hop(256) == []
