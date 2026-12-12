"""Regression tests for the shared canonical-to-mirror checker."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import _mirror_check as mirror


def _spec(tmp_path: Path, *, name: str = "group", mirrors: str = "[\".pre-commit-config.yaml\"]") -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "mirrors.toml"
    path.write_text(
        "schema_version = 1\n"
        "[[groups]]\n"
        f'name = "{name}"\n'
        'canonical = "docs/spec/dictionary-mirrors.toml"\n'
        f"mirrors = {mirrors}\n",
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    "body",
    [
        'name = ""\ncanonical = "x"\nmirrors = ["y"]\n',
        'name = "g"\ncanonical = ""\nmirrors = ["y"]\n',
        'name = "g"\ncanonical = "x"\nmirrors = []\n',
        'name = "g"\ncanonical = "x"\nmirrors = [""]\n',
    ],
)
def test_empty_mandatory_group_fields_fail_closed(tmp_path, body):
    spec = tmp_path / "invalid.toml"
    spec.write_text(
        "schema_version = 1\n[[groups]]\n" + body,
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        mirror.load_groups(spec)


@pytest.mark.parametrize("argv", [[], ["--schema-only"]])
def test_registered_validator_rename_fails_in_both_modes(tmp_path, capsys, argv):
    result = mirror.run_from_toml(
        _spec(tmp_path, name="renamed"),
        argv=argv,
        schema_validators={"old-name": lambda _: None},
    )
    assert result == 1
    assert "no matching group" in capsys.readouterr().err


def test_schema_validator_scope_does_not_leak(tmp_path):
    calls: list[str] = []
    first = mirror.run_from_toml(
        _spec(tmp_path / "first", name="first"),
        argv=["--schema-only"],
        schema_validators={"first": lambda _: calls.append("first")},
    )
    second = mirror.run_from_toml(
        _spec(tmp_path / "second", name="second"),
        argv=["--schema-only"],
        schema_validators={"second": lambda _: calls.append("second")},
    )
    assert (first, second) == (0, 0)
    assert calls == ["first", "second"]


def test_tracked_same_basename_copy_is_rejected(monkeypatch, tmp_path, capsys):
    groups = mirror.load_groups(_spec(tmp_path))
    canonical = groups[0].canonical
    monkeypatch.setattr(
        mirror,
        "_tracked_repo_files",
        lambda: {canonical, mirror.REPO_ROOT / "benign" / canonical.name},
    )
    assert mirror.run_check(groups) == 1
    assert "UNDECLARED MIRROR" in capsys.readouterr().err


def test_fix_remains_explicit(monkeypatch, tmp_path):
    canonical = tmp_path / "canonical.json"
    mirror_path = tmp_path / "mirror.json"
    canonical.write_text("canonical", encoding="utf-8")
    groups = [mirror.MirrorGroup("g", canonical, [mirror_path])]
    monkeypatch.setattr(mirror, "_tracked_repo_files", lambda: set())

    assert mirror.run_check(groups) == 1
    assert not mirror_path.exists()
    assert mirror.run_check(groups, fix=True) == 0
    assert mirror_path.read_text(encoding="utf-8") == "canonical"
