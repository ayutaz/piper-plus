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


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def test_only_changed_markdown_is_selected(tmp_path):
    mod = _load()
    repo, base, head = _repo(tmp_path)
    assert mod.changed_markdown(repo, base, head) == ["page.md"]


def test_changelog_fragments_are_left_to_their_own_gate(tmp_path):
    mod = _load()
    repo, base, _ = _repo(tmp_path)
    (repo / "changelog.d").mkdir()
    (repo / "changelog.d" / "12.fixed.md").write_text("- see [m](docs/m.md).\n")
    head = _commit(repo, "fragment")
    assert mod.changed_markdown(repo, base, head) == ["page.md"]


def test_missing_git_context_fails_closed(tmp_path):
    mod = _load()
    try:
        mod.changed_markdown(tmp_path, "", "HEAD")
    except ValueError as exc:
        assert "required" in str(exc)
    else:
        raise AssertionError("missing base must fail closed")


def test_short_revision_fails_closed(tmp_path):
    mod = _load()
    repo, _base, head = _repo(tmp_path)
    try:
        mod.changed_markdown(repo, "HEAD", head)
    except ValueError as exc:
        assert "full lowercase SHA-1" in str(exc)
    else:
        raise AssertionError("symbolic revisions must fail closed")


def test_paths_round_trip_with_unicode_spaces_and_glob_characters(tmp_path):
    mod = _load()
    _git(tmp_path, "init", "-q")
    names = ["日本語 page [1].md", "space page.md"]
    for name in names:
        (tmp_path / name).write_text("[ok](other.md#ok)\n")
    base = _commit(tmp_path, "base")
    (tmp_path / names[0]).write_text("[changed](other.md#ok)\n")
    head = _commit(tmp_path, "changed")
    assert mod.changed_markdown(tmp_path, base, head) == [names[0]]


def test_unsafe_newline_path_fails_closed(tmp_path, monkeypatch):
    mod = _load()

    def fake_run(argv, **kwargs):
        if argv[1] == "rev-parse":
            return subprocess.CompletedProcess(argv, 0, b"", b"")
        if argv[1] in {"diff", "ls-files"}:
            # Simulate real `git ... -z` bytes without asking Windows to create
            # an invalid filename. The production _git_z validator still runs.
            return subprocess.CompletedProcess(argv, 0, b"line\nfeed.md\0", b"")
        raise AssertionError(argv)

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    try:
        mod.changed_markdown(tmp_path, "a" * 40, "b" * 40)
    except ValueError as exc:
        assert "newline-delimited" in str(exc)
    else:
        raise AssertionError("newline-containing paths must fail closed")
