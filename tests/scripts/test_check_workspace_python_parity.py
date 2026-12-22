"""The requires-python parity gate must cover every tracked pyproject.toml (#1060).

Regression focus: the gate read a hand-written list of six files and only
warned when one was missing. environments/webui/pyproject.toml was not on the
list, and moving five of the six files away still printed "1 member(s) OK".
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_workspace_python_parity.py"
PRECOMMIT = REPO_ROOT / ".pre-commit-config.yaml"


def _load_module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("check_workspace_python_parity", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def gate():
    return _load_module()


def _write(root: Path, rel: str, requires: str = ">=3.11") -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'[project]\nname = "x"\nrequires-python = "{requires}"\n', encoding="utf-8"
    )


def _fake_repo(tmp_path: Path, gate, monkeypatch, tracked: list[str]) -> Path:
    for rel in gate.REQUIRED:
        _write(tmp_path, rel)
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    monkeypatch.setattr(gate, "tracked_pyprojects", lambda: tracked, raising=False)
    return tmp_path


def test_webui_environment_is_required(gate):
    assert "environments/webui/pyproject.toml" in gate.REQUIRED


def test_missing_required_member_fails(gate, tmp_path, monkeypatch, capsys):
    root = _fake_repo(tmp_path, gate, monkeypatch, [])
    assert gate.main() == 0
    (root / "src/python_stub/pyproject.toml").unlink()
    assert gate.main() == 1
    assert "src/python_stub/pyproject.toml" in capsys.readouterr().err


def test_tracked_pyproject_outside_the_list_is_checked(gate, tmp_path, monkeypatch, capsys):
    root = _fake_repo(tmp_path, gate, monkeypatch, ["src/new-member/pyproject.toml"])
    _write(root, "src/new-member/pyproject.toml", ">=3.10")
    assert gate.main() == 1
    assert "src/new-member/pyproject.toml" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("rel", "selected"),
    [
        ("pyproject.toml", True),
        ("src/new-member/pyproject.toml", True),
        ("build/lib/pyproject.toml", False),
        ("src/python/build-full/pyproject.toml", False),
        ("tests/fixtures/sample/pyproject.toml", False),
        ("src/python/fixture/pyproject.toml", False),
        ("src/python/notpyproject.toml", False),
    ],
)
def test_build_and_fixture_trees_are_not_members(gate, rel, selected):
    assert (rel in gate.select_pyprojects([rel])) is selected


def test_committed_tree_passes(gate):
    assert gate.main() == 0


def _tracked() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "*pyproject.toml"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    return [p for p in out if Path(p).name == "pyproject.toml"]


def test_every_tracked_pyproject_is_a_target(gate):
    tracked = set(gate.select_pyprojects(_tracked()))
    assert "environments/webui/pyproject.toml" in tracked
    assert tracked - set(gate.targets()) == set()


def _hook():
    config = yaml.safe_load(PRECOMMIT.read_text(encoding="utf-8"))
    for repo in config["repos"]:
        for hook in repo.get("hooks", []):
            if hook["id"] == "workspace-python-parity":
                return hook
    raise AssertionError("workspace-python-parity hook not found")


def test_hook_files_match_every_target(gate):
    pattern = re.compile(_hook()["files"])
    paths = set(gate.REQUIRED) | set(_tracked())
    assert sorted(p for p in paths if not pattern.search(p)) == []
    assert pattern.search("src/some/new/place/pyproject.toml")
    assert pattern.search("scripts/check_workspace_python_parity.py")


def _set_workspace_members(root: Path, members: list[str]) -> None:
    listed = ", ".join(f'"{m}"' for m in members)
    (root / "pyproject.toml").write_text(
        '[project]\nname = "x"\nrequires-python = ">=3.11"\n\n'
        f"[tool.uv.workspace]\nmembers = [{listed}]\n",
        encoding="utf-8",
    )


def test_a_workspace_member_without_pyproject_fails(gate, tmp_path, monkeypatch, capsys):
    # A member named in [tool.uv.workspace].members is required even when it is
    # not on the hand-written list and git does not track its pyproject.toml.
    root = _fake_repo(tmp_path, gate, monkeypatch, [])
    _set_workspace_members(root, ["src/python", "src/extra-member"])
    assert gate.main() == 1
    assert "src/extra-member/pyproject.toml" in capsys.readouterr().err


def test_a_workspace_member_glob_is_expanded(gate, tmp_path, monkeypatch, capsys):
    root = _fake_repo(tmp_path, gate, monkeypatch, [])
    _write(root, "packages/a/pyproject.toml", ">=3.10")
    _set_workspace_members(root, ["src/python", "packages/*"])
    assert gate.main() == 1
    assert "packages/a/pyproject.toml" in capsys.readouterr().out


def test_an_unreadable_workspace_table_fails(gate, tmp_path, monkeypatch, capsys):
    root = _fake_repo(tmp_path, gate, monkeypatch, [])
    (root / "pyproject.toml").write_text(
        '[project]\nname = "x"\nrequires-python = ">=3.11"\n\n'
        '[tool.uv.workspace]\nmembers = "src/python"\n',
        encoding="utf-8",
    )
    assert gate.main() == 1
    assert "members" in capsys.readouterr().err


def test_every_committed_workspace_member_is_a_target(gate):
    members = gate.workspace_members()
    assert members, "root pyproject.toml lists no uv workspace member"
    assert set(members) - set(gate.targets()) == set()
