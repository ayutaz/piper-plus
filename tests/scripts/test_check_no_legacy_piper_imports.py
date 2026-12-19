"""The legacy-import gate must read imports, not the start of a line (#1060).

Regression focus: a line regex anchored at the start of the line missed
``import os, piper_phonemize`` and ``__import__("piper_phonemize")``, and
notebooks were not scanned at all.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_no_legacy_piper_imports.py"

_spec = importlib.util.spec_from_file_location("check_no_legacy_piper_imports", SCRIPT_PATH)
gate = importlib.util.module_from_spec(_spec)
sys.modules["check_no_legacy_piper_imports"] = gate
_spec.loader.exec_module(gate)


def _py(tmp_path: Path, source: str) -> Path:
    path = tmp_path / "offender.py"
    path.write_text(source, encoding="utf-8")
    return path


def _notebook(tmp_path: Path, cells: list[tuple[str, str]]) -> Path:
    path = tmp_path / "offender.ipynb"
    path.write_text(
        json.dumps(
            {
                "cells": [
                    {
                        "cell_type": kind,
                        "metadata": {},
                        "source": source.splitlines(keepends=True),
                        **({"outputs": [], "execution_count": None} if kind == "code" else {}),
                    }
                    for kind, source in cells
                ],
                "metadata": {},
                "nbformat": 4,
                "nbformat_minor": 5,
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    "source",
    [
        "import os, piper_phonemize\n",
        "import os, piper\n",
        "import sys; import piper\n",
        '__import__("piper_phonemize")\n',
        'importlib.import_module("piper.voice")\n',
        'import_module("piper_phonemize")\n',
        "if True:\n    import piper.voice as v\n",
        "from piper.voice import PiperVoice\n",
    ],
)
def test_import_anywhere_on_the_line_is_flagged(tmp_path: Path, capsys, source: str) -> None:
    assert gate.main([str(_py(tmp_path, source))]) == 1
    assert "offender.py" in capsys.readouterr().err


@pytest.mark.parametrize(
    "source",
    [
        'TEXT = "import piper"\n',
        '"""Migration example:\n\nfrom piper import PiperVoice\n"""\n',
        "import piper_plus, piper_train\n",
        "from piper_plus import piper\n",
        "from . import piper\n",
        '__import__("piper_plus")\n',
        "# import piper\n",
    ],
)
def test_strings_comments_and_live_modules_pass(tmp_path: Path, source: str) -> None:
    assert gate.main([str(_py(tmp_path, source))]) == 0


def test_unparsable_file_falls_back_to_the_line_scan(tmp_path: Path) -> None:
    assert gate.main([str(_py(tmp_path, "def broken(:\nimport piper\n"))]) == 1


@pytest.mark.parametrize("use_nbformat", [True, False])
def test_notebook_code_cell_is_scanned(tmp_path: Path, monkeypatch, capsys, use_nbformat) -> None:
    if use_nbformat:
        pytest.importorskip("nbformat", reason="nbformat reader path needs nbformat")
    else:
        monkeypatch.setattr(gate, "nbformat", None)
    path = _notebook(
        tmp_path,
        [
            ("markdown", "import piper is fine in prose\n"),
            ("code", "%pip install piper-plus\n!ls\nimport os, piper_phonemize\n"),
        ],
    )
    assert gate.main([str(path)]) == 1
    err = capsys.readouterr().err
    assert "offender.ipynb" in err
    assert "cell 2" in err
    assert "piper_phonemize" in err


def test_notebook_markdown_cell_is_not_scanned(tmp_path: Path) -> None:
    path = _notebook(tmp_path, [("markdown", "from piper import PiperVoice\n")])
    assert gate.main([str(path)]) == 0


def test_repository_passes() -> None:
    assert gate.main([]) == 0
