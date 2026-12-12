"""Regression tests for per-alternative pre-commit path coverage."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import check_precommit_file_regex as gate  # noqa: E402


def test_unmatched_alternative_is_reported(tmp_path, monkeypatch, capsys) -> None:
    config = tmp_path / ".pre-commit-config.yaml"
    config.write_text(
        "repos:\n"
        "  - repo: local\n"
        "    hooks:\n"
        "      - id: example\n"
        "        entry: python scripts/check_example.py\n"
        "        files: ^(src/existing\\.py|src/missing\\.py)$\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(gate, "CONFIG_PATH", config)
    monkeypatch.setattr(gate, "list_tracked_files", lambda: ["src/existing.py"])

    assert gate.main() == 1
    assert "src/missing" in capsys.readouterr().err
