"""The secret-path gate must scan every executable file type (#1060).

Regression focus: the gate matched file names exactly, so ``Dockerfile.cpu``
was not scanned, and ``.ps1`` / ``.bat`` / ``.ipynb`` were not in the list.
Writing the maintainer's ``.env`` path into
``docker/python-inference/Dockerfile.cpu`` or ``scripts/speak.ps1`` still
exited 0.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_secret_path_reference.py"

_spec = importlib.util.spec_from_file_location("check_secret_path_reference", SCRIPT_PATH)
gate = importlib.util.module_from_spec(_spec)
sys.modules["check_secret_path_reference"] = gate
_spec.loader.exec_module(gate)

# Built from two parts so that this file does not hold the literal path
# itself (the gate scans tests/scripts too).
LEAK = "/data/" + "piper/.env"


@pytest.mark.parametrize(
    ("rel", "text"),
    [
        ("docker/python-inference/Dockerfile.cpu", f"RUN grep KEY {LEAK}\n"),
        ("docker/webui/Dockerfile.distroless", f"COPY {LEAK} /app/.env\n"),
        ("scripts/speak.ps1", f"Get-Content {LEAK}\n"),
        ("scripts/train.bat", f"type {LEAK}\n"),
        (
            "notebooks/leak.ipynb",
            '{"cells": [{"cell_type": "code", "source": ["!cat ' + LEAK + '"]}]}\n',
        ),
    ],
)
def test_leak_in_executable_file_fails(tmp_path: Path, rel: str, text: str, capsys) -> None:
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    assert gate.main([str(path)]) == 1
    assert path.name in capsys.readouterr().err


def test_same_path_in_markdown_is_not_scanned(tmp_path: Path) -> None:
    path = tmp_path / "notes.md"
    path.write_text(f"see {LEAK}\n", encoding="utf-8")
    assert gate.main([str(path)]) == 0


def test_clean_dockerfile_passes(tmp_path: Path) -> None:
    path = tmp_path / "Dockerfile.cpu"
    path.write_text("FROM python:3.13-slim\n", encoding="utf-8")
    assert gate.main([str(path)]) == 0
