"""The lockfile gate must cover every lockfile git tracks (#1060).

Regression focus: the hand-written list missed environments/webui/uv.lock,
src/python/g2p/uv.lock and three of the five C# packages.lock.json files, and
kept the C# files it did list as optional. Deleting any of them left the gate
green.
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
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_lockfile_consistency.py"
PRECOMMIT = REPO_ROOT / ".pre-commit-config.yaml"
LINT_GATES = REPO_ROOT / ".github" / "workflows" / "lint-gates.yml"


def _load_module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("check_lockfile_consistency", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def gate():
    return _load_module()


def _tracked_lockfiles() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    return [p for p in out if Path(p).name in _load_module().LOCKFILE_NAMES]


def test_every_tracked_lockfile_is_required(gate):
    tracked = _tracked_lockfiles()
    assert tracked, "git ls-files found no lockfile"
    required = {rel for rel, _label, hard in gate.LOCKFILES if hard}
    assert set(tracked) - required == set()


@pytest.mark.parametrize(
    "rel",
    [
        "environments/webui/uv.lock",
        "src/python/g2p/uv.lock",
        "src/csharp/PiperPlus.Bench/packages.lock.json",
        "src/csharp/PiperPlus.Cli.Tests/packages.lock.json",
        "src/csharp/PiperPlus.Core.Tests/packages.lock.json",
        "src/csharp/PiperPlus.Core/packages.lock.json",
        "src/csharp/PiperPlus.Cli/packages.lock.json",
    ],
)
def test_previously_unguarded_lockfile_is_hard_required(gate, rel):
    assert (rel, True) in {(r, hard) for r, _label, hard in gate.LOCKFILES}


def _fake_repo(tmp_path: Path, gate) -> Path:
    for rel, _label, hard in gate.LOCKFILES:
        if hard:
            path = tmp_path / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("lock\n", encoding="utf-8")
    return tmp_path


def test_deleting_a_hard_lockfile_fails(gate, tmp_path, monkeypatch):
    root = _fake_repo(tmp_path, gate)
    monkeypatch.setattr(gate, "REPO_ROOT", root)
    monkeypatch.setattr(gate, "tracked_lockfiles", lambda: [])
    assert gate.check() == 0
    (root / "src/csharp/PiperPlus.Core.Tests/packages.lock.json").unlink()
    assert gate.check() == 1


def test_unregistered_tracked_lockfile_fails(gate, tmp_path, monkeypatch, capsys):
    root = _fake_repo(tmp_path, gate)
    monkeypatch.setattr(gate, "REPO_ROOT", root)
    monkeypatch.setattr(
        gate, "tracked_lockfiles", lambda: ["src/new-runtime/uv.lock"]
    )
    assert gate.check() == 1
    assert "src/new-runtime/uv.lock" in capsys.readouterr().err


def test_committed_tree_passes(gate):
    assert gate.check() == 0


def _hook():
    config = yaml.safe_load(PRECOMMIT.read_text(encoding="utf-8"))
    for repo in config["repos"]:
        for hook in repo.get("hooks", []):
            if hook["id"] == "lockfile-consistency":
                return hook
    raise AssertionError("lockfile-consistency hook not found")


def test_hook_files_match_every_tracked_and_listed_lockfile(gate):
    pattern = re.compile(_hook()["files"])
    paths = {rel for rel, _label, _hard in gate.LOCKFILES} | set(_tracked_lockfiles())
    unmatched = sorted(p for p in paths if not pattern.search(p))
    assert unmatched == []
    # A lockfile added anywhere must re-run the gate, so it can report the
    # file as unregistered.
    assert pattern.search("src/some/new/place/uv.lock")
    assert pattern.search("scripts/check_lockfile_consistency.py")


def test_lint_gates_runs_the_gate_on_every_pull_request():
    # pre-commit skips deleted files, so a PR that only deletes a lockfile
    # never runs the hook. lint-gates.yml runs on every PR without paths:.
    text = LINT_GATES.read_text(encoding="utf-8")
    assert "python scripts/check_lockfile_consistency.py" in text
