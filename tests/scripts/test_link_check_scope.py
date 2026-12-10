"""Tests for fail-closed PR Markdown link scope computation."""

import importlib.util
import subprocess
from pathlib import Path


SCRIPT = Path(__file__).parents[2] / "scripts" / "link_check_scope.py"


def _load():
    spec = importlib.util.spec_from_file_location("link_check_scope", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _git(repo: Path, *args: str):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _repo(tmp_path: Path) -> tuple[Path, str, str]:
    _git(tmp_path, "init", "-q")
    (tmp_path / "unchanged.md").write_text("[broken](https://invalid.example/)\n")
    (tmp_path / "page.md").write_text("[ok](other.md#ok)\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "base")
    base = _git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "page.md").write_text("[broken internal](other.md#missing)\n")
    _git(tmp_path, "commit", "-q", "-am", "changed")
    head = _git(tmp_path, "rev-parse", "HEAD")
    return tmp_path, base, head


def test_only_changed_markdown_is_selected(tmp_path):
    mod = _load()
    repo, base, head = _repo(tmp_path)
    assert mod.changed_markdown(repo, base, head) == ["page.md"]


def test_missing_git_context_fails_closed(tmp_path):
    mod = _load()
    try:
        mod.changed_markdown(tmp_path, "", "HEAD")
    except ValueError as exc:
        assert "required" in str(exc)
    else:
        raise AssertionError("missing base must fail closed")
