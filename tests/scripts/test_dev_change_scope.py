"""Tests for scripts/dev_change_scope.py and the scope line of the skills that use it.

/precheck and /run-tests used to pick their scope from
``git diff --name-only HEAD``. That lists only uncommitted changes, so once the
work was committed the scope was empty and nothing ran (Issue #1029). The scope
is now the union of ``origin/dev...HEAD`` and the uncommitted changes.

The tests build a throwaway git repository with an ``origin/dev`` ref, so they
do not depend on the state of the checkout they run in.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "dev_change_scope.py"
SKILLS = {
    "precheck": REPO_ROOT / ".claude" / "skills" / "precheck" / "SKILL.md",
    "run-tests": REPO_ROOT / ".claude" / "skills" / "run-tests" / "SKILL.md",
}
# A skill's dynamic context line: !`<command>`
INJECTION_RE = re.compile(r"^!`(?P<cmd>[^`]+)`\s*$", re.MULTILINE)

needs_posix_shell = pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None,
    reason="the skill commands are run by a POSIX shell",
)


def _module():
    spec = importlib.util.spec_from_file_location("dev_change_scope", SCRIPT)
    assert spec and spec.loader, f"missing {SCRIPT}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _git(repo: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }
    return subprocess.run(
        ["git", "-c", "commit.gpgsign=false", *args],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _write(repo: Path, rel: str, text: str = "x\n") -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository whose ``origin/dev`` is one commit behind HEAD.

    The commit after ``origin/dev`` changes ``src/python/piper_train/preprocess.py``
    (committed). The working tree also has a staged change, an unstaged change
    and an untracked file.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "dev")
    for rel in (
        "README.md",
        "src/python/piper_train/preprocess.py",
        "src/rust/piper-core/src/lib.rs",
        "src/go/phonemize/swedish.go",
    ):
        _write(repo, rel)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    _git(repo, "update-ref", "refs/remotes/origin/dev", "HEAD")
    _git(repo, "checkout", "-q", "-b", "feature")
    _write(repo, "src/python/piper_train/preprocess.py", "changed\n")
    _git(repo, "commit", "-q", "-am", "committed change")
    _write(repo, "src/rust/piper-core/src/lib.rs", "staged\n")
    _git(repo, "add", "src/rust/piper-core/src/lib.rs")
    _write(repo, "src/go/phonemize/swedish.go", "unstaged\n")
    _write(repo, "src/wasm/g2p/src/new.js", "untracked\n")
    return repo


# ---------------------------------------------------------------------------
# The skills' scope line
# ---------------------------------------------------------------------------


@needs_posix_shell
@pytest.mark.parametrize("skill", sorted(SKILLS))
def test_skill_scope_line_lists_committed_changes(skill: str, repo: Path, tmp_path: Path):
    """The ``!`...``` line of the skill must list a change that is already committed."""
    text = SKILLS[skill].read_text(encoding="utf-8")
    commands = INJECTION_RE.findall(text)
    assert commands, f"{skill}: no !`...` scope line"
    (repo / "scripts").mkdir(exist_ok=True)
    if SCRIPT.exists():
        shutil.copy2(SCRIPT, repo / "scripts" / SCRIPT.name)
    # `python3` in the skill must be this interpreter (Windows / pyenv shims).
    shim = tmp_path / "bin"
    shim.mkdir()
    (shim / "python3").symlink_to(sys.executable)
    env = {**os.environ, "PATH": f"{shim}{os.pathsep}{os.environ['PATH']}"}
    out = ""
    for cmd in commands:
        result = subprocess.run(
            ["bash", "-c", cmd], cwd=repo, env=env, capture_output=True, text=True
        )
        out += result.stdout
    assert "src/python/piper_train/preprocess.py" in out, (
        f"{skill}: the scope line does not list a committed change.\n"
        f"commands: {commands}\noutput:\n{out}"
    )
    assert "src/rust/piper-core/src/lib.rs" in out, f"{skill}: staged change missing"
    assert "src/go/phonemize/swedish.go" in out, f"{skill}: unstaged change missing"
    assert "src/wasm/g2p/src/new.js" in out, f"{skill}: untracked file missing"


@pytest.mark.parametrize("skill", sorted(SKILLS))
def test_skill_does_not_scope_by_uncommitted_diff_only(skill: str):
    text = SKILLS[skill].read_text(encoding="utf-8")
    assert "git diff --name-only HEAD" not in text, (
        f"{skill}: `git diff --name-only HEAD` lists only uncommitted changes"
    )
    assert "scripts/dev_change_scope.py" in text


@pytest.mark.parametrize("skill", sorted(SKILLS))
def test_skill_python_steps_follow_claude_md(skill: str):
    """CLAUDE.md: `uv sync --extra dev` then `uv run --no-sync pytest <dir> --no-cov`."""
    text = SKILLS[skill].read_text(encoding="utf-8")
    assert "uv sync --extra dev" in text
    assert "uv run --no-sync pytest" in text
    assert "--no-cov" in text
    assert "src/python/tests" in text
    assert '-o addopts=""' not in text


@pytest.mark.parametrize("skill", sorted(SKILLS))
def test_skill_go_runs_both_modules(skill: str):
    """src/go and src/go/phonemize are separate modules (CLAUDE.md)."""
    text = SKILLS[skill].read_text(encoding="utf-8")
    assert "./phonemize/..." not in text, "phonemize is its own go.mod"
    assert re.search(r"cd src/go/phonemize\b", text) or "src/go/phonemize" in text


# ---------------------------------------------------------------------------
# scripts/dev_change_scope.py
# ---------------------------------------------------------------------------


def test_changed_files_is_union_of_branch_and_working_tree(repo: Path):
    files = _module().changed_files(repo, base="origin/dev")
    assert files == sorted(
        [
            "src/go/phonemize/swedish.go",
            "src/python/piper_train/preprocess.py",
            "src/rust/piper-core/src/lib.rs",
            "src/wasm/g2p/src/new.js",
        ]
    )


def test_changed_files_after_everything_is_committed(repo: Path):
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "rest")
    files = _module().changed_files(repo, base="origin/dev")
    assert "src/python/piper_train/preprocess.py" in files
    assert "src/wasm/g2p/src/new.js" in files


def test_missing_base_falls_back_to_working_tree(repo: Path, capsys):
    files = _module().changed_files(repo, base="origin/no-such-branch")
    assert "src/python/piper_train/preprocess.py" not in files
    assert "src/go/phonemize/swedish.go" in files
    assert "origin/no-such-branch" in capsys.readouterr().err


def test_fetch_failure_is_a_warning(repo: Path, capsys):
    """The repository has no `origin` remote; --fetch must not abort."""
    files = _module().changed_files(repo, base="origin/dev", fetch=True)
    assert "src/python/piper_train/preprocess.py" in files
    assert "fetch" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("path", "test_dir"),
    [
        ("src/python/piper_train/preprocess.py", "src/python/tests"),
        ("src/python/tests/test_preprocess_native_g2p.py", "src/python/tests"),
        ("src/python_run/piper_plus/voice.py", "src/python_run/tests"),
        ("src/python/g2p/piper_plus_g2p/swedish.py", "src/python/g2p/tests"),
        ("scripts/check_pua_consistency.py", "tests/scripts"),
        ("tests/scripts/test_dev_change_scope.py", "tests/scripts"),
    ],
)
def test_python_test_dir_per_change(path: str, test_dir: str):
    plan = _module().classify([path])
    assert "python" in plan["scopes"]
    assert test_dir in plan["python_test_dirs"]


def test_piper_train_change_runs_training_tests_not_only_runtime():
    plan = _module().classify(["src/python/piper_train/preprocess.py"])
    assert plan["python_test_dirs"] == ["src/python/tests"]


def test_other_python_file_is_lint_only():
    plan = _module().classify(["docker/webui/app.py"])
    assert plan["scopes"] == ["python"]
    assert plan["python_test_dirs"] == []


@pytest.mark.parametrize(
    ("path", "scope", "key", "value"),
    [
        ("src/rust/piper-core/src/voice.rs", "rust", "rust_crates", "piper-plus"),
        ("src/rust/piper-cli/src/main.rs", "rust", "rust_crates", "piper-plus-cli"),
        ("src/rust/piper-plus-g2p/src/ffi.rs", "rust", "rust_crates", "piper-plus-g2p"),
        ("src/rust/piper-wasm/src/lib.rs", "rust", "rust_crates", "piper-plus-wasm"),
        ("src/rust/piper-python/src/lib.rs", "rust", "rust_crates", "piper-plus-python"),
        ("src/go/piperplus/voice.go", "go", "go_modules", "src/go"),
        ("src/go/phonemize/swedish.go", "go", "go_modules", "src/go/phonemize"),
        ("src/wasm/openjtalk-web/src/index.js", "js", "js_packages", "src/wasm/openjtalk-web"),
        ("src/wasm/g2p/src/sv/index.js", "js", "js_packages", "src/wasm/g2p"),
    ],
)
def test_runtime_units(path: str, scope: str, key: str, value: str):
    plan = _module().classify([path])
    assert scope in plan["scopes"]
    assert value in plan[key]


def test_go_phonemize_change_does_not_pick_parent_module():
    plan = _module().classify(["src/go/phonemize/swedish.go"])
    assert plan["go_modules"] == ["src/go/phonemize"]


@pytest.mark.parametrize(
    ("path", "scope"),
    [
        ("src/csharp/PiperPlus.Core/Phonemize/TextSplitter.cs", "cs"),
        ("src/cpp/piper.cpp", "cpp"),
        ("cmake/PiperCommon.cmake", "cpp"),
        ("CMakeLists.txt", "cpp"),
        ("android/piper-plus-g2p/src/main/java/com/piperplus/g2p/PiperPlusG2p.kt", "kotlin"),
        ("Sources/PiperPlusG2P/Language.swift", "swift"),
        ("Package.swift", "swift"),
    ],
)
def test_other_scopes(path: str, scope: str):
    assert _module().classify([path])["scopes"] == [scope]


def test_docs_only_change_has_no_scope():
    assert _module().classify(["docs/spec/release-versions.toml", "CHANGELOG.md"])["scopes"] == []


def test_scope_order_is_stable():
    plan = _module().classify(
        ["src/cpp/a.cpp", "src/go/piperplus/a.go", "src/python_run/piper_plus/a.py"]
    )
    assert plan["scopes"] == ["python", "go", "cpp"]


def test_cli_plan_output(repo: Path):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--repo", str(repo), "--format", "plan"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "src/python/piper_train/preprocess.py" in result.stdout
    assert "src/python/tests" in result.stdout
    assert "src/go/phonemize" in result.stdout


def test_cli_scopes_output(repo: Path):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--repo", str(repo), "--format", "scopes"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.split() == ["python", "rust", "go", "js"]
