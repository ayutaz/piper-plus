"""pua.json in a shape the phoneme-set gate cannot read must fail (#1060).

Regression focus: when none of the shapes it knew matched, or the entries
list was empty, the gate printed a warning and exited 0. A top-level fallback
also counted any one-character string value, so a pua.json without its
``entries`` list could still pass.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_phoneme_set_version.py"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location("check_phoneme_set_version", SCRIPT_PATH)
gate = importlib.util.module_from_spec(_spec)
sys.modules["check_phoneme_set_version"] = gate
_spec.loader.exec_module(gate)


@pytest.mark.parametrize(
    "pua",
    [
        {"version": "1.0", "description": "renamed list", "items": [{"phoneme": "a"}]},
        {"version": "1.0", "a": "\ue000", "b": "\ue001"},
        {"version": "1.0", "entries": []},
        {"version": "1.0", "entries": {"a": "\ue000"}},
        [{"phoneme": "a", "codepoint": 57344}],
    ],
    ids=["unknown-key", "top-level-strings", "empty-entries", "entries-not-list", "not-an-object"],
)
def test_unreadable_pua_json_fails(tmp_path: Path, monkeypatch, capsys, pua) -> None:
    path = tmp_path / "pua.json"
    path.write_text(json.dumps(pua), encoding="utf-8")
    monkeypatch.setattr(gate, "PUA_JSON", path)
    assert gate.main() == 1
    assert "pua.json" in capsys.readouterr().err


def test_committed_tree_passes() -> None:
    assert gate.main() == 0
