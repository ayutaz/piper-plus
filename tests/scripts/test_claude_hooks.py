"""Behaviour of the Claude Code hooks in ``.claude/hooks`` (issue #1027).

The hooks used to look only at ``CLAUDE_PROJECT_DIR`` (the main checkout).
Work done in a git worktree outside the project (``~/Desktop/pp-wt-*``) was
invisible to them, and the main checkout's changes were reported instead.
These tests build a real repository and a worktree in a temporary directory
and feed each hook the JSON Claude Code sends on stdin
(``cwd``, ``tool_input``, ``stop_hook_active``, ...).

The guidance hooks (``prompt-guard.sh``, ``session-env.sh``) are checked for
the rules CLAUDE.md states today, and for the outdated ones they used to give.

``guard-bash.sh`` has its own harness (``.claude/hooks/test-guard-bash.sh``).
"""

from __future__ import annotations

import json
import os
import posixpath
import re
import shutil
import subprocess
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
HOOKS = REPO_ROOT / ".claude" / "hooks"

def _find_bash() -> str | None:
    """Git Bash on Windows, as the other script tests use.

    On the Windows runners ``bash`` on PATH is WSL's ``bash.exe``, which has
    no distribution installed and prints a UTF-16 error instead of running
    the hook.
    """
    if os.name == "nt":
        git_bash = (
            Path(os.environ.get("PROGRAMFILES", "C:/Program Files"))
            / "Git/bin/bash.exe"
        )
        return str(git_bash) if git_bash.is_file() else None
    return shutil.which("bash")


BASH = _find_bash()

pytestmark = pytest.mark.skipif(
    BASH is None or shutil.which("git") is None,
    reason="the hooks are bash scripts that call git",
)


def _git_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.invalid",
        }
    )
    return env


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True, env=_git_env()
    ).stdout


@pytest.fixture
def repos(tmp_path: Path) -> tuple[Path, Path]:
    """A main checkout on ``dev`` and a worktree of it on ``feat``, both clean."""
    root = tmp_path.resolve()
    main = root / "main"
    wt = root / "wt"
    main.mkdir()
    _git("-C", str(main), "init", "-q", "-b", "dev")
    (main / "README").write_text("x\n")
    _git("-C", str(main), "add", "README")
    _git("-C", str(main), "commit", "-q", "-m", "init")
    _git("-C", str(main), "worktree", "add", "-q", "-b", "feat", str(wt))
    return main, wt


def run_hook(
    name: str,
    payload: dict,
    *,
    project_dir: Path | None = None,
    extra_env: dict[str, str] | None = None,
    run_from: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    env = _git_env()
    env.pop("CLAUDE_PROJECT_DIR", None)
    env.pop("CLAUDE_ENV_FILE", None)
    if project_dir is not None:
        env["CLAUDE_PROJECT_DIR"] = str(project_dir)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [BASH, str(HOOKS / name)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env=env,
        cwd=run_from or REPO_ROOT,
        timeout=30,
        check=False,
    )


def _json_out(proc: subprocess.CompletedProcess[str]) -> dict | None:
    out = proc.stdout.strip()
    return json.loads(out) if out else None


def _path_key(value: str | Path) -> str:
    """Compare native Windows and Git Bash spellings of the same path."""
    path = str(value).replace("\\", "/")
    drive = re.match(r"^([A-Za-z]):(.*)$", path)
    if drive:
        path = f"/{drive.group(1).lower()}{drive.group(2)}"
    return posixpath.normpath(path).casefold()


def _same_path(actual: str, expected: str | Path) -> bool:
    return _path_key(actual) == _path_key(expected)


def _endswith_path(actual: str, expected: str | Path) -> bool:
    normalized = actual.replace("\\", "/").casefold()
    return any(normalized.endswith(form) for form in _path_forms(expected))


def _path_forms(value: str | Path) -> set[str]:
    raw = str(value).replace("\\", "/").casefold()
    forms = {raw, _path_key(value)}
    drive = re.match(r"^([a-z]):(.*)$", raw)
    if drive:
        forms.add(f"{drive.group(1)}{drive.group(2)}")
    posix_drive = re.match(r"^/([a-z])/(.*)$", raw)
    if posix_drive:
        forms.add(f"{posix_drive.group(1)}:/{posix_drive.group(2)}")
        forms.add(f"{posix_drive.group(1)}/{posix_drive.group(2)}")
    return forms


def _contains_path(text: str, expected: str | Path) -> bool:
    normalized = text.replace("\\", "/").casefold()
    return any(form in normalized for form in _path_forms(expected))


@pytest.mark.parametrize(
    ("actual", "expected"),
    [
        (r"C:\Users\runner\repo\wt", "/c/Users/runner/repo/wt"),
        ("C:/Users/runner/repo/wt", r"C:\Users\runner\repo\wt"),
    ],
)
def test_path_comparison_accepts_windows_and_git_bash_spellings(actual, expected):
    assert _same_path(actual, expected)
    assert _endswith_path(f"uv run {actual}", expected)
    assert _contains_path(f"checkout: {actual}", expected)


# --------------------------------------------------------------------------
# stop-warn-uncommitted.sh
# --------------------------------------------------------------------------

STOP = "stop-warn-uncommitted.sh"


def _stop_payload(cwd: Path | None, active: bool = False) -> dict:
    payload: dict = {"hook_event_name": "Stop", "stop_hook_active": active}
    if cwd is not None:
        payload["cwd"] = str(cwd)
    return payload


def test_stop_warns_about_changes_in_the_worktree_it_runs_in(repos):
    main, wt = repos
    (wt / "wt_change.txt").write_text("y\n")

    proc = run_hook(STOP, _stop_payload(wt), project_dir=main)

    out = _json_out(proc)
    assert out is not None, f"worktree change was missed: {proc.stdout!r} {proc.stderr!r}"
    assert out["decision"] == "block"
    assert "wt_change.txt" in out["reason"]
    assert _contains_path(out["reason"], wt)


def test_stop_ignores_main_checkout_changes_when_working_in_a_worktree(repos):
    main, wt = repos
    (main / "main_change.txt").write_text("y\n")

    proc = run_hook(STOP, _stop_payload(wt), project_dir=main)

    assert proc.stdout.strip() == "", f"warned about the main checkout: {proc.stdout!r}"


def test_stop_follows_cwd_in_a_subdirectory_of_the_worktree(repos):
    main, wt = repos
    sub = wt / "pkg"
    sub.mkdir()
    (sub / "new.py").write_text("y\n")

    out = _json_out(run_hook(STOP, _stop_payload(sub), project_dir=main))

    assert out is not None and "pkg/" in out["reason"]


def test_stop_still_warns_about_the_main_checkout(repos):
    main, _wt = repos
    (main / "main_change.txt").write_text("y\n")

    out = _json_out(run_hook(STOP, _stop_payload(main), project_dir=main))

    assert out is not None and "main_change.txt" in out["reason"]


def test_stop_falls_back_to_project_dir_without_cwd(repos):
    main, _wt = repos
    (main / "main_change.txt").write_text("y\n")

    out = _json_out(run_hook(STOP, _stop_payload(None), project_dir=main))

    assert out is not None and "main_change.txt" in out["reason"]


def test_stop_is_silent_when_clean_or_on_the_second_pass(repos):
    main, wt = repos
    assert run_hook(STOP, _stop_payload(wt), project_dir=main).stdout.strip() == ""
    (wt / "wt_change.txt").write_text("y\n")
    proc = run_hook(STOP, _stop_payload(wt, active=True), project_dir=main)
    assert proc.stdout.strip() == ""


def test_stop_is_silent_outside_a_git_repository(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    proc = run_hook(STOP, _stop_payload(plain), project_dir=plain, run_from=plain)
    assert proc.returncode == 0
    assert proc.stdout.strip() == ""


# --------------------------------------------------------------------------
# ruff-format.sh
# --------------------------------------------------------------------------

RUFF = "ruff-format.sh"


@pytest.fixture
def fake_uv(tmp_path: Path) -> tuple[dict[str, str], Path]:
    """A ``uv`` on PATH that records the directory it runs in and its args."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "uv.log"
    uv = bindir / "uv"
    uv.write_text(
        '#!/usr/bin/env bash\nprintf \'%s\\t%s\\n\' "$PWD" "$*" >> "$UV_LOG"\n',
        newline="\n",
    )
    uv.chmod(0o755)
    env = {"PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}", "UV_LOG": str(log)}
    return env, log


def _uv_calls(log: Path) -> list[tuple[str, str]]:
    if not log.exists():
        return []
    return [tuple(line.split("\t", 1)) for line in log.read_text().splitlines()]


def _edit_payload(file_path: str, cwd: Path) -> dict:
    return {
        "hook_event_name": "PostToolUse",
        "tool_name": "Edit",
        "cwd": str(cwd),
        "tool_input": {"file_path": file_path},
    }


def _py(repo: Path, rel: str = "src/python/foo.py") -> Path:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x=1\n")
    return path


def test_ruff_runs_in_the_worktree_that_holds_the_file(repos, fake_uv):
    main, wt = repos
    env, log = fake_uv
    target = _py(wt)

    run_hook(RUFF, _edit_payload(str(target), main), project_dir=main, extra_env=env)

    calls = _uv_calls(log)
    assert calls, "ruff was not run"
    for pwd, args in calls:
        assert _same_path(pwd, wt), f"ran in {pwd}, not in the worktree"
        assert _endswith_path(args, target)


def test_ruff_resolves_a_relative_path_against_cwd_not_the_main_checkout(repos, fake_uv):
    main, wt = repos
    env, log = fake_uv
    target = _py(wt)
    _py(main)  # same relative path exists in main: it must not be the one formatted

    run_hook(RUFF, _edit_payload("src/python/foo.py", wt), project_dir=main, extra_env=env)

    calls = _uv_calls(log)
    assert calls, "ruff was not run"
    for pwd, args in calls:
        assert _same_path(pwd, wt)
        assert _endswith_path(args, target), f"formatted the wrong file: {args}"


def test_ruff_runs_in_the_main_checkout_for_its_files(repos, fake_uv):
    main, wt = repos
    env, log = fake_uv
    target = _py(main, "docker/webui/app.py")

    run_hook(RUFF, _edit_payload(str(target), wt), project_dir=main, extra_env=env)

    calls = _uv_calls(log)
    assert [_path_key(c[0]) for c in calls] == [_path_key(main), _path_key(main)]
    assert all(_endswith_path(args, target) for _pwd, args in calls)


@pytest.mark.parametrize("rel", ["src/python/notes.md", "scripts/foo.py"])
def test_ruff_skips_files_it_does_not_own(repos, fake_uv, rel):
    main, wt = repos
    env, log = fake_uv
    target = wt / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("x\n")

    run_hook(RUFF, _edit_payload(str(target), wt), project_dir=main, extra_env=env)

    assert _uv_calls(log) == []


# --------------------------------------------------------------------------
# worktree-setup-reminder.sh (PostToolUse, Bash)
# --------------------------------------------------------------------------

WT_REMINDER = "worktree-setup-reminder.sh"


def _bash_payload(command: str, cwd: Path) -> dict:
    return {
        "hook_event_name": "PostToolUse",
        "tool_name": "Bash",
        "cwd": str(cwd),
        "tool_input": {"command": command},
    }


def _context(proc: subprocess.CompletedProcess[str]) -> str:
    out = _json_out(proc)
    assert out is not None, f"no reminder: {proc.stdout!r} {proc.stderr!r}"
    assert out["hookSpecificOutput"]["hookEventName"] == "PostToolUse"
    return out["hookSpecificOutput"]["additionalContext"]


def test_reminder_lists_the_setup_steps_after_worktree_add_with_a_branch(tmp_path):
    cmd = "git -C /repo/main worktree add -b fix/x /work/pp-wt-1 origin/dev"

    ctx = _context(run_hook(WT_REMINDER, _bash_payload(cmd, tmp_path)))

    assert "git -C /work/pp-wt-1 branch --unset-upstream" in ctx
    assert "uv sync --extra dev" in ctx
    assert "pre-commit install" in ctx
    assert "/work/pp-wt-1" in ctx


def test_reminder_resolves_a_relative_path_against_git_dash_c(tmp_path):
    cmd = "cd /x && git -C /repo/main worktree add ../pp-wt-2 -b y origin/dev"

    ctx = _context(run_hook(WT_REMINDER, _bash_payload(cmd, tmp_path)))

    assert "git -C /repo/main/../pp-wt-2 branch --unset-upstream" in ctx


def test_reminder_resolves_a_relative_path_against_cwd(tmp_path):
    cmd = "git worktree add -B y wt3"

    ctx = _context(run_hook(WT_REMINDER, _bash_payload(cmd, tmp_path)))

    assert f"{tmp_path}/wt3" in ctx


def test_reminder_omits_unset_upstream_without_a_new_branch(tmp_path):
    cmd = "git worktree add --detach /work/pp-wt-4 origin/dev"

    ctx = _context(run_hook(WT_REMINDER, _bash_payload(cmd, tmp_path)))

    assert "--unset-upstream" not in ctx
    assert "uv sync --extra dev" in ctx
    assert "pre-commit install" in ctx


@pytest.mark.parametrize(
    "cmd",
    ["git worktree list", "git worktree remove /work/pp-wt-1", "git status", "ls worktree add"],
)
def test_reminder_is_silent_for_other_commands(tmp_path, cmd):
    proc = run_hook(WT_REMINDER, _bash_payload(cmd, tmp_path))
    assert proc.returncode == 0
    assert proc.stdout.strip() == ""


def test_reminder_is_registered_for_bash_in_settings():
    settings = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text())
    commands = [
        hook["command"]
        for entry in settings["hooks"]["PostToolUse"]
        if entry.get("matcher") == "Bash"
        for hook in entry["hooks"]
    ]
    assert any(c.endswith(f"/.claude/hooks/{WT_REMINDER}") for c in commands)
    assert os.access(HOOKS / WT_REMINDER, os.X_OK)


# --------------------------------------------------------------------------
# Guidance: prompt-guard.sh / session-env.sh follow CLAUDE.md
# --------------------------------------------------------------------------

OUTDATED = [
    "-o addopts",  # pytest: CLAUDE.md uses `uv sync --extra dev` + `--no-cov`
    "32-true` 必須",  # precision: bf16-mixed is the default
    "`--no-wavlm` 推奨",  # WavLM is usable on Ada 6000 / RTX 5090
    "6 フェーズ",  # /add-language covers more runtimes than the old 6 phases
    "→ `gh pr create`",  # guard-bash.sh denies it; /create-pr is the flow
]


def _prompt_context(prompt: str) -> str:
    out = _json_out(run_hook("prompt-guard.sh", {"prompt": prompt}))
    assert out is not None
    return out["hookSpecificOutput"]["additionalContext"]


@pytest.mark.parametrize(
    "prompt",
    ["PR作成して", "コミットして", "学習開始します", "言語追加したい", "テスト追加して"],
)
def test_prompt_guard_gives_no_outdated_guidance(prompt):
    ctx = _prompt_context(prompt)
    for stale in OUTDATED:
        assert stale not in ctx, f"{prompt!r} still says {stale!r}"


def test_prompt_guard_points_pr_creation_at_create_pr():
    pr = _prompt_context("PR作成して")
    assert "`/create-pr`" in pr
    assert "uv run --no-sync pytest" in pr and "--no-cov" in pr
    assert "`/sync-docs` → `/commit` → `/create-pr`" in _prompt_context("コミットして")


def test_prompt_guard_training_matches_claude_md():
    ctx = _prompt_context("学習開始します")
    assert "bf16-mixed" in ctx
    assert "RTX 5090" in ctx and "Ada 6000" in ctx


def test_prompt_guard_tests_use_uv_sync_extra_dev():
    ctx = _prompt_context("テスト追加して")
    assert "uv sync --extra dev" in ctx
    assert "uv run --no-sync pytest" in ctx and "--no-cov" in ctx


def _session_context(cwd: Path, project_dir: Path) -> str:
    payload = {"hook_event_name": "SessionStart", "source": "startup", "cwd": str(cwd)}
    out = _json_out(run_hook("session-env.sh", payload, project_dir=project_dir))
    assert out is not None
    return out["hookSpecificOutput"]["additionalContext"]


def test_session_env_follows_claude_md(repos):
    main, _wt = repos
    ctx = _session_context(main, main)
    for stale in OUTDATED:
        assert stale not in ctx
    assert "bf16-mixed" in ctx
    assert "uv sync --extra dev" in ctx and "--no-cov" in ctx
    assert "`/create-pr`" in ctx


def test_session_env_reports_the_worktree_branch(repos):
    main, wt = repos
    (main / "main_change.txt").write_text("y\n")

    ctx = _session_context(wt, main)

    assert "ブランチ: feat" in ctx
    assert "未コミット変更あり" not in ctx
