"""Unit tests for scripts/check_g2p_lock_sync.py (Issue #1076).

The gate requires the packages that decide English, Chinese and Korean G2P
output to be locked at the same version in the root ``uv.lock`` (piper-train /
piper-plus) and ``src/python/g2p/uv.lock`` (piper-plus-g2p alone, where the
goldens are regenerated). These tests write small lock files to tmp_path.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_g2p_lock_sync.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_g2p_lock_sync", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_g2p_lock_sync"] = module
    spec.loader.exec_module(module)
    return module


gate = _load()

PYPI = 'source = { registry = "https://pypi.org/simple" }'


def _lock(path: Path, packages: dict[str, list[str]], source: str = PYPI) -> Path:
    blocks = ["version = 1", "revision = 3", 'requires-python = ">=3.11"', ""]
    for name, versions in packages.items():
        for version in versions:
            blocks += [
                "[[package]]",
                f'name = "{name}"',
                f'version = "{version}"',
                source,
                "",
            ]
    path.write_text("\n".join(blocks), encoding="utf-8")
    return path


def _pair(tmp_path: Path, root: dict, g2p: dict, **kw) -> tuple[Path, Path]:
    return (
        _lock(tmp_path / "root.lock", root, **kw.get("root_kw", {})),
        _lock(tmp_path / "g2p.lock", g2p, **kw.get("g2p_kw", {})),
    )


# --- locked_versions ----------------------------------------------------------


def test_locked_versions_collects_every_version(tmp_path) -> None:
    path = _lock(tmp_path / "a.lock", {"numpy": ["2.4.6", "2.5.5"], "nltk": ["3.10.4"]})
    versions = gate.locked_versions(path)
    assert versions["numpy"] == {
        ("2.4.6", "registry:https://pypi.org/simple"),
        ("2.5.5", "registry:https://pypi.org/simple"),
    }
    assert versions["nltk"] == {("3.10.4", "registry:https://pypi.org/simple")}


def test_package_names_are_normalised(tmp_path) -> None:
    path = _lock(tmp_path / "a.lock", {"Python_Mecab.Ko": ["1.3.7"]})
    assert "python-mecab-ko" in gate.locked_versions(path)


# --- compare ------------------------------------------------------------------

TRACKED = ("nltk", "pypinyin")


def test_same_versions_pass() -> None:
    a = {
        "nltk": {("3.10.4", "r")},
        "pypinyin": {("0.55.0", "r")},
        "regex": {("1", "r")},
    }
    b = {
        "nltk": {("3.10.4", "r")},
        "pypinyin": {("0.55.0", "r")},
        "regex": {("2", "r")},
    }
    assert gate.compare(a, b, TRACKED) == []


def test_version_drift_fails() -> None:
    a = {"nltk": {("3.10.4", "r")}, "pypinyin": {("0.55.0", "r")}}
    b = {"nltk": {("3.10.4", "r")}, "pypinyin": {("0.56.0", "r")}}
    problems = gate.compare(a, b, TRACKED)
    assert len(problems) == 1
    assert "pypinyin" in problems[0]
    assert "0.55.0" in problems[0] and "0.56.0" in problems[0]


def test_source_drift_fails() -> None:
    """Same version string from a git checkout is not the same code."""
    a = {
        "nltk": {("3.10.4", "registry:https://pypi.org/simple")},
        "pypinyin": {("0.55.0", "r")},
    }
    b = {
        "nltk": {("3.10.4", "git:https://example.invalid/nltk")},
        "pypinyin": {("0.55.0", "r")},
    }
    problems = gate.compare(a, b, TRACKED)
    assert len(problems) == 1 and "nltk" in problems[0]


def test_missing_from_one_lock_fails() -> None:
    a = {"nltk": {("3.10.4", "r")}, "pypinyin": {("0.55.0", "r")}}
    b = {"nltk": {("3.10.4", "r")}}
    problems = gate.compare(a, b, TRACKED)
    assert len(problems) == 1
    assert "pypinyin" in problems[0]


def test_missing_from_both_locks_fails() -> None:
    """A tracked package neither lock holds is a stale list, not a pass: a
    rename (g2pk2 -> g2pk3) would otherwise leave the gate checking nothing."""
    a = {"nltk": {("3.10.4", "r")}}
    b = {"nltk": {("3.10.4", "r")}}
    problems = gate.compare(a, b, TRACKED)
    assert len(problems) == 1
    assert "pypinyin" in problems[0]


def test_tracked_list_excludes_pyopenjtalk_plus() -> None:
    """pyopenjtalk-plus moves on its own schedule (#1021) and is out of scope."""
    assert "pyopenjtalk-plus" not in gate.TRACKED_PACKAGES


def test_tracked_list_covers_en_zh_ko() -> None:
    for name in (
        "pypinyin",
        "nltk",
        "inflect",
        "g2pk2",
        "python-mecab-ko",
        "python-mecab-ko-dic",
        "jamo",
    ):
        assert name in gate.TRACKED_PACKAGES


# --- main ---------------------------------------------------------------------


def test_main_ok(tmp_path, capsys) -> None:
    pkgs = {name: ["1.0"] for name in gate.TRACKED_PACKAGES}
    root, g2p = _pair(tmp_path, pkgs, pkgs)
    assert gate.main(["--root-lock", str(root), "--g2p-lock", str(g2p)]) == 0
    out = capsys.readouterr().out
    assert str(len(gate.TRACKED_PACKAGES)) in out


def test_main_drift_reports_error(tmp_path, capsys) -> None:
    pkgs = {name: ["1.0"] for name in gate.TRACKED_PACKAGES}
    drifted = {**pkgs, "inflect": ["2.0"]}
    root, g2p = _pair(tmp_path, pkgs, drifted)
    assert gate.main(["--root-lock", str(root), "--g2p-lock", str(g2p)]) == 1
    out = capsys.readouterr().out
    assert "::error" in out and "inflect" in out


def test_main_missing_lock_file_fails(tmp_path, capsys) -> None:
    pkgs = {name: ["1.0"] for name in gate.TRACKED_PACKAGES}
    root = _lock(tmp_path / "root.lock", pkgs)
    assert (
        gate.main(["--root-lock", str(root), "--g2p-lock", str(tmp_path / "nope.lock")])
        == 1
    )
    assert "::error" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["pypinyin", "g2pk2", "jamo"])
def test_main_package_dropped_from_g2p_lock(tmp_path, capsys, name) -> None:
    pkgs = {n: ["1.0"] for n in gate.TRACKED_PACKAGES}
    dropped = {n: v for n, v in pkgs.items() if n != name}
    root, g2p = _pair(tmp_path, pkgs, dropped)
    assert gate.main(["--root-lock", str(root), "--g2p-lock", str(g2p)]) == 1
    assert name in capsys.readouterr().out


def test_real_locks_are_in_sync() -> None:
    """The current tree passes (the default paths are the two real locks)."""
    assert gate.main([]) == 0
