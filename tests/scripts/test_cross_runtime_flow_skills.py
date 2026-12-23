"""The cross-runtime implementation flow lives in skill and rule text.

piper-plus implements the same rule in up to ten runtimes. Issues kept coming
back because the workflow let a change land in one runtime first:

* ``check-cross-runtime`` / ``check-runtime-parity`` could not be invoked by
  Claude (``disable-model-invocation: true``), and fired only when canonical
  Python changed.
* Both skills let a Medium change defer WASM / C++ / iOS / Kotlin / Swift (or
  C# / C++ / WASM) to follow-up issues.
* ``check-pr-ready`` checked lint, tests and docs, not the other runtimes.
* Nothing told the implementer to list the readers of a changed output, the
  other places that do the same kind of work, or to test through the
  production entry point.

These tests pin the rules so they do not drift back.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILLS = REPO_ROOT / ".claude" / "skills"
IMPLEMENT = SKILLS / "implement-cross-runtime" / "SKILL.md"
CROSS = SKILLS / "check-cross-runtime" / "SKILL.md"
PARITY = SKILLS / "check-runtime-parity" / "SKILL.md"
PR_READY = SKILLS / "check-pr-ready" / "SKILL.md"
SYNC_DOCS = SKILLS / "sync-docs" / "SKILL.md"
PROMPT_GUARD = REPO_ROOT / ".claude" / "hooks" / "prompt-guard.sh"

# The runtime roots of scripts/cross_runtime_check.py RUNTIME_PATHS plus the
# canonical Python trees.
RUNTIME_ROOTS = [
    "src/python/",
    "src/python_run/",
    "src/rust/",
    "src/go/",
    "src/csharp/",
    "src/cpp/",
    "src/wasm/",
    "android/",
    "Sources/",
]

FRONTMATTER_RE = re.compile(r"^---\n(.+?)\n---", re.DOTALL)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _frontmatter(path: Path) -> str:
    m = FRONTMATTER_RE.match(_read(path))
    assert m, f"{path} has no frontmatter"
    return m.group(1)


# --------------------------------------------------------------------------
# implement-cross-runtime
# --------------------------------------------------------------------------


def test_implement_skill_exists_and_model_can_invoke_it():
    assert IMPLEMENT.is_file()
    fm = _frontmatter(IMPLEMENT)
    assert "name: implement-cross-runtime" in fm
    assert "disable-model-invocation: true" not in fm


@pytest.mark.parametrize(
    "needle",
    [
        "docs/spec/feature-matrix.toml",  # ledger row first
        "docs/spec/_template-contract.toml",  # new contracts start here
        "## Runtime Coverage",  # PR body table
        "workflow_dispatch",  # dev-only matrix verified on the PR branch
        "/check-cross-runtime",  # last step
        "RED",
        "GREEN",
    ],
)
def test_implement_skill_covers_each_step(needle):
    assert needle in _read(IMPLEMENT)


def test_implement_skill_lists_readers_same_kind_and_entry_points():
    text = _read(IMPLEMENT)
    for word in ("読み手", "同じ種類", "入口"):
        assert word in text, word
    # Expected values come from canonical Python, never from a runtime's output.
    assert "正本" in text


def test_implement_skill_has_a_per_runtime_subagent_template():
    text = _read(IMPLEMENT)
    assert "<!-- runtime-agent-template:begin -->" in text
    assert "<!-- runtime-agent-template:end -->" in text
    tmpl = text.split("<!-- runtime-agent-template:begin -->", 1)[1].split(
        "<!-- runtime-agent-template:end -->", 1
    )[0]
    for word in ("RED", "GREEN", "入口", "同じ種類", "Issue"):
        assert word in tmpl, word


# --------------------------------------------------------------------------
# check-cross-runtime / check-runtime-parity
# --------------------------------------------------------------------------


@pytest.mark.parametrize("path", [CROSS, PARITY], ids=["cross", "parity"])
def test_parity_skills_are_model_invocable(path):
    assert "disable-model-invocation: true" not in _frontmatter(path)


@pytest.mark.parametrize("path", [CROSS, PARITY], ids=["cross", "parity"])
def test_parity_skills_fire_on_any_runtime_path(path):
    desc = _frontmatter(path)
    for root in RUNTIME_ROOTS:
        assert root in desc, f"{path.parent.name}: description lacks {root}"


@pytest.mark.parametrize("path", [CROSS, PARITY], ids=["cross", "parity"])
def test_parity_skills_do_not_defer_runtimes_to_follow_ups(path):
    text = _read(path)
    assert "gh issue create" not in text
    assert not re.search(r"follow-up\s*(issue|PR)\s*(化|を issue 化)", text)
    assert "feature-matrix.toml" in text  # gaps are written in the ledger


def test_runtime_parity_sees_uncommitted_changes():
    text = _read(PARITY)
    assert "dev_change_scope.py" in text
    assert "git diff --name-only origin/dev...HEAD" not in text


def test_runtime_parity_lists_every_onnx_input_reader():
    text = _read(PARITY)
    for path in (
        "src/rust/piper-core/src/input.rs",
        "src/csharp/PiperPlus.Core/Inference/PiperModel.cs",
        "src/wasm/openjtalk-web/src/onnx-input-contract.js",
        "docker/python-inference/inference.py",
        "docker/webui/app.py",
    ):
        assert path in text, path
        assert (REPO_ROOT / path).is_file(), path


# --------------------------------------------------------------------------
# check-pr-ready / sync-docs
# --------------------------------------------------------------------------


def test_pr_ready_checks_cross_runtime_coverage():
    text = _read(PR_READY)
    assert "/check-cross-runtime" in text
    assert "feature-matrix.toml" in text
    assert "## Runtime Coverage" in text


def test_sync_docs_reads_the_feature_matrix_not_a_readme_table():
    text = _read(SYNC_DOCS)
    assert "Feature Support Matrix" not in text
    assert "docs/spec/feature-matrix.toml" in text


# --------------------------------------------------------------------------
# CLAUDE.md / .claude/README.md
# --------------------------------------------------------------------------


def test_claude_md_lists_the_skill_and_the_rule():
    text = _read(REPO_ROOT / "CLAUDE.md")
    assert "`/implement-cross-runtime`" in text
    assert "### 新しい振る舞いの実装ルール" in text


def test_claude_readme_lists_the_skill():
    text = _read(REPO_ROOT / ".claude" / "README.md")
    assert "implement-cross-runtime/SKILL.md" in text
    assert "`/implement-cross-runtime`" in text


# --------------------------------------------------------------------------
# prompt-guard.sh
# --------------------------------------------------------------------------


def _find_bash() -> str | None:
    """Git Bash on Windows, as tests/scripts/test_claude_hooks.py uses.

    On the Windows runners ``bash`` on PATH is WSL's ``bash.exe``, which has
    no distribution installed and fails instead of running the hook.
    """
    if os.name == "nt":
        git_bash = (
            Path(os.environ.get("PROGRAMFILES", "C:/Program Files"))
            / "Git/bin/bash.exe"
        )
        return str(git_bash) if git_bash.is_file() else None
    return shutil.which("bash")


BASH = _find_bash()


def _prompt_context(prompt: str) -> str:
    if BASH is None:
        pytest.skip("prompt-guard.sh needs bash (Git Bash on Windows)")
    proc = subprocess.run(
        [BASH, str(PROMPT_GUARD)],
        input=json.dumps({"prompt": prompt}),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    if not proc.stdout.strip():
        return ""
    return json.loads(proc.stdout)["hookSpecificOutput"]["additionalContext"]


@pytest.mark.parametrize(
    "prompt",
    [
        "SSML のロケールを修正して",
        "文分割を実装して",
        "バグを直して",
        "新機能を追加したい",
        "fix the timing bug",
        "feat: add a CLI flag",
        "implement streaming in Go",
        "言語追加したい",
    ],
)
def test_prompt_guard_reminds_implement_cross_runtime(prompt):
    assert "/implement-cross-runtime" in _prompt_context(prompt)


@pytest.mark.parametrize(
    "prompt",
    ["学習開始します", "PR作成して", "コミットして", "このファイルを読んで", "prefix を確認して"],
)
def test_prompt_guard_does_not_fire_on_unrelated_prompts(prompt):
    assert "/implement-cross-runtime" not in _prompt_context(prompt)
