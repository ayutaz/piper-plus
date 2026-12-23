"""Regression tests for resolving scripts referenced by skills."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_skill_health.py"


def _load_module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("check_skill_health", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def gate():
    return _load_module()


def _skill(tmp_path: Path, text: str) -> Path:
    skill_dir = tmp_path / ".claude" / "skills" / "demo"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: demo\n"
        "description: A sufficiently long description for this test skill used by the regression tests.\n"
        "---\n"
        f"{text}\n",
        encoding="utf-8",
    )
    return skill_dir


def test_nested_existing_script_references_pass(gate, tmp_path, monkeypatch):
    (tmp_path / "tests" / "scripts").mkdir(parents=True)
    (tmp_path / "tests" / "scripts" / "existing.py").write_text("", encoding="utf-8")
    nested = tmp_path / "src" / "wasm" / "openjtalk-web" / "scripts"
    nested.mkdir(parents=True)
    (nested / "existing.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "relative.py").write_text("", encoding="utf-8")

    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    skill_dir = _skill(
        tmp_path,
        "\n".join(
            [
                "tests/scripts/existing.py",
                "src/wasm/openjtalk-web/scripts/existing.sh",
                "../../../scripts/relative.py",
            ]
        ),
    )

    assert gate.check_skill(skill_dir) == []


def test_nested_missing_reference_does_not_fall_back_to_root_scripts(
    gate, tmp_path, monkeypatch
):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "same-name.py").write_text("", encoding="utf-8")

    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    skill_dir = _skill(tmp_path, "src/python/scripts/same-name.py")

    errors = gate.check_skill(skill_dir)
    assert len(errors) == 1
    assert "src/python/scripts/same-name.py" in errors[0]


def test_root_and_relative_missing_references_still_fail(gate, tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    skill_dir = _skill(
        tmp_path,
        "\n".join(
            [
                "scripts/missing-start.py",
                "  scripts/missing-space.py",
                "`scripts/missing-backtick.py`",
                "(scripts/missing-paren.py)",
                "../../scripts/missing-relative.py",
            ]
        ),
    )

    errors = gate.check_skill(skill_dir)
    assert len(errors) == 5
    assert all(
        "references" in error and "file does not exist" in error for error in errors
    )
    assert any("../../scripts/missing-relative.py" in error for error in errors)


# --- .claude/settings.json hook references (#1060) --------------------------
# The guard that blocks `gh pr create` lives in .claude/hooks/guard-bash.sh and
# only runs because settings.json registers it. Renaming the script, dropping
# its exec bit or removing the registration used to leave the gate green.

LINT_GATES = REPO_ROOT / ".github" / "workflows" / "lint-gates.yml"


def _hook_script(
    root: Path, name: str, *, executable: bool = True, shebang: bool = True
) -> Path:
    hooks = root / ".claude" / "hooks"
    hooks.mkdir(parents=True, exist_ok=True)
    path = hooks / name
    path.write_text(("#!/bin/bash\n" if shebang else "") + "exit 0\n", encoding="utf-8")
    path.chmod(0o755 if executable else 0o644)
    return path


def _settings(root: Path, hooks: dict) -> Path:
    import json

    path = root / ".claude" / "settings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"hooks": hooks}), encoding="utf-8")
    return path


def _command(name: str) -> dict:
    return {"type": "command", "command": f'"$CLAUDE_PROJECT_DIR"/.claude/hooks/{name}'}


def _healthy_repo(root: Path) -> None:
    _hook_script(root, "guard-bash.sh")
    _hook_script(root, "session-env.sh")
    _hook_script(root, "test-guard-bash.sh")  # test harness, never registered
    _settings(
        root,
        {
            "PreToolUse": [{"matcher": "Bash", "hooks": [_command("guard-bash.sh")]}],
            "SessionStart": [{"hooks": [_command("session-env.sh")]}],
        },
    )


def test_settings_hooks_pass_on_a_healthy_tree(gate, tmp_path):
    _healthy_repo(tmp_path)
    assert gate.check_settings_hooks(tmp_path) == []


def test_settings_reference_to_a_renamed_hook_fails(gate, tmp_path):
    _healthy_repo(tmp_path)
    (tmp_path / ".claude/hooks/guard-bash.sh").rename(
        tmp_path / ".claude/hooks/guard.sh"
    )
    errors = gate.check_settings_hooks(tmp_path)
    assert any("guard-bash.sh" in e and "does not exist" in e for e in errors), errors


def test_registered_hook_without_shebang_fails(gate, tmp_path):
    _healthy_repo(tmp_path)
    _hook_script(tmp_path, "session-env.sh", shebang=False)
    errors = gate.check_settings_hooks(tmp_path)
    assert any("session-env.sh" in e and "shebang" in e for e in errors), errors


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no exec bit")
def test_registered_hook_without_exec_bit_fails(gate, tmp_path):
    _healthy_repo(tmp_path)
    (tmp_path / ".claude/hooks/guard-bash.sh").chmod(0o644)
    errors = gate.check_settings_hooks(tmp_path)
    assert any("guard-bash.sh" in e and "not executable" in e for e in errors), errors


def test_hook_script_missing_from_settings_fails(gate, tmp_path):
    _healthy_repo(tmp_path)
    _hook_script(tmp_path, "orphan.sh")
    errors = gate.check_settings_hooks(tmp_path)
    assert any("orphan.sh" in e and "not registered" in e for e in errors), errors


def test_guard_bash_must_stay_a_pretooluse_bash_hook(gate, tmp_path):
    _healthy_repo(tmp_path)
    _settings(
        tmp_path,
        {
            "PostToolUse": [{"matcher": "Bash", "hooks": [_command("guard-bash.sh")]}],
            "SessionStart": [{"hooks": [_command("session-env.sh")]}],
        },
    )
    errors = gate.check_settings_hooks(tmp_path)
    assert any("guard-bash.sh" in e and "PreToolUse" in e for e in errors), errors


def test_missing_or_broken_settings_fails(gate, tmp_path):
    _hook_script(tmp_path, "guard-bash.sh")
    assert any("settings.json" in e for e in gate.check_settings_hooks(tmp_path))
    (tmp_path / ".claude/settings.json").write_text("{not json", encoding="utf-8")
    assert any("settings.json" in e for e in gate.check_settings_hooks(tmp_path))


def test_committed_tree_is_healthy(gate, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["check_skill_health.py"])
    assert gate.main() == 0, capsys.readouterr().err


def test_lint_gates_runs_skill_health():
    text = LINT_GATES.read_text(encoding="utf-8")
    assert "python scripts/check_skill_health.py" in text


def test_trigger_fragments_skip_path_segments(gate):
    # `/python` inside `src/python/` is a path, not a slash command; counting
    # it made every skill that names a runtime directory "overlap".
    desc = "`/watch-pr` を呼ぶ。 `src/python/` と `scripts/cross_runtime_check.py`、 「PR を作って」"
    assert gate.extract_trigger_fragments(desc) == ["/watch-pr", "PR を作って"]


PRECOMMIT = REPO_ROOT / ".pre-commit-config.yaml"


def _precommit_hook():
    import yaml

    config = yaml.safe_load(PRECOMMIT.read_text(encoding="utf-8"))
    for repo in config["repos"]:
        for hook in repo.get("hooks", []):
            if "scripts/check_skill_health.py" in hook.get("entry", ""):
                return hook
    raise AssertionError("no pre-commit hook runs scripts/check_skill_health.py")


@pytest.mark.parametrize(
    "rel",
    [
        ".claude/settings.json",
        ".claude/hooks/guard-bash.sh",
        ".claude/hooks/a-renamed-guard.sh",
        ".claude/skills/create-pr/SKILL.md",
        ".claude/skills/create-pr/scripts/helper.py",
        "scripts/check_skill_health.py",
        "scripts/some_script_a_skill_names.py",
    ],
)
def test_precommit_runs_skill_health_on_claude_changes(rel):
    # CI runs the gate in lint-gates.yml, but a commit that renames a hook or
    # a skill-referenced script should fail locally before the push (#1060).
    import re

    hook = _precommit_hook()
    assert hook.get("pass_filenames") is False
    assert re.search(hook["files"], rel), f"{rel} does not trigger the hook"
