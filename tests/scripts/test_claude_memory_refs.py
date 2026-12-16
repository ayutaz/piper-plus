"""Rules under ``.claude/`` quote their content instead of naming memory files (#1122).

Skills and hooks used to cite memory files such as
``feedback_merge_caution.md`` as the reason for a rule. Those files live only
in one person's local Claude memory, so in any other environment the rule
could not be read. #1028 (PR #1036) and #1029 fixed the PR-flow and developer
skills; this test covers every tracked file under ``.claude/`` so the names do
not come back anywhere.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

# Memory file names (``feedback_<slug>``) and the ``(memory: ...)`` /
# ``memory `...` `` citation forms that pointed at them.
MEMORY_NAME_RE = re.compile(r"\bfeedback_[a-z0-9_]+")
MEMORY_CITE_RE = re.compile(r"\(memory[:)]|\bmemory\s*`|\*\*memory\s|^#\s*memory:", re.MULTILINE)


def _tracked_claude_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", ".claude"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    return [p for p in out if p.endswith((".md", ".sh", ".json"))]


CLAUDE_FILES = _tracked_claude_files()


def test_claude_files_are_found():
    # Guard against the parametrized test silently running on nothing.
    assert any(p.startswith(".claude/skills/") for p in CLAUDE_FILES)
    assert any(p.startswith(".claude/hooks/") for p in CLAUDE_FILES)


@pytest.mark.parametrize("rel", CLAUDE_FILES)
def test_rules_are_quoted_not_named_after_memory_files(rel):
    text = (REPO_ROOT / rel).read_text(encoding="utf-8")
    hits = [
        f"{rel}:{text.count(chr(10), 0, m.start()) + 1}: {m.group(0)}"
        for rx in (MEMORY_NAME_RE, MEMORY_CITE_RE)
        for m in rx.finditer(text)
    ]
    assert not hits, "\n".join(hits)
