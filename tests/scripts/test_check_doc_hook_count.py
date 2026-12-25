"""CLAUDE.md and .claude/README.md must not hard-code the hook counts.

History: 2026-11, both documents said 119 hooks while .pre-commit-config.yaml
had 120, so a gate pinned the numbers. That made every PR that adds a hook edit
the same line of two documents, and two such PRs conflicted there on every
merge of dev. The counts are now printed on demand instead.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_doc_hook_count.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("check_doc_hook_count", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def gate():
    return _load_module()


CONFIG = """\
repos:
  - repo: local
    hooks:
      - id: ruff
      - id: pua-contract
      - id: trigger-coverage
"""

CLEAN_CLAUDE = "gate は `.pre-commit-config.yaml` に集約 (数は `--print` で表示)。 pre-push hook は opt-in。\n"
CLEAN_README = "集約されています (数は `python scripts/check_doc_hook_count.py --print`)。\n"


def _repo(root: Path, claude: str = CLEAN_CLAUDE, readme: str = CLEAN_README) -> Path:
    (root / ".claude").mkdir()
    (root / ".pre-commit-config.yaml").write_text(CONFIG, encoding="utf-8")
    (root / "CLAUDE.md").write_text(claude, encoding="utf-8")
    (root / ".claude/README.md").write_text(readme, encoding="utf-8")
    return root


def test_docs_without_counts_pass(gate, tmp_path):
    assert gate.check(_repo(tmp_path)) == []


@pytest.mark.parametrize(
    ("doc", "text", "phrase"),
    [
        ("claude", "集約 (128 hook、 うち id に `contract` を含む gate 21)。\n", "128 hook"),
        ("claude", "`contract` を含む gate 21 個\n", "`contract` を含む gate 21"),
        ("readme", "集約されています (hook 数は 128、 2026-12-22 時点)。\n", "hook 数は 128"),
        ("readme", "There are 129 hooks.\n", "129 hooks"),
    ],
)
def test_a_stated_count_is_reported(gate, tmp_path, doc, text, phrase):
    root = _repo(tmp_path, **{doc: text})
    errors = gate.check(root)
    assert errors
    assert any(repr(phrase) in e for e in errors), errors


def test_print_shows_the_counts(gate, tmp_path, capsys):
    root = _repo(tmp_path)
    assert gate.main(["--root", str(root), "--print"]) == 0
    assert "3 hooks, 1 with `contract`" in capsys.readouterr().out


def test_main_returns_1_and_prints_error(gate, tmp_path, capsys):
    root = _repo(tmp_path, claude="(2 hook)\n")
    assert gate.main(["--root", str(root)]) == 1
    assert "ERROR: CLAUDE.md:1: states a hook count" in capsys.readouterr().err


def test_real_repository_states_no_count(gate):
    assert gate.check(REPO_ROOT) == []
