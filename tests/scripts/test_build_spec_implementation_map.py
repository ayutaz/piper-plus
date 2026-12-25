"""Contract for the generated (uncommitted) spec implementation map."""

import importlib.util
import subprocess
from pathlib import Path


SCRIPT = Path(__file__).parents[2] / "scripts" / "build_spec_implementation_map.py"


def _load():
    spec = importlib.util.spec_from_file_location("build_spec_implementation_map", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_check_renders_without_writing(tmp_path, monkeypatch, capsys):
    mod = _load()
    spec_dir = tmp_path / "docs" / "spec"
    spec_dir.mkdir(parents=True)
    (spec_dir / "toy.toml").write_text(
        '[meta]\npaths = ["src/toy/runtime.py"]\n', encoding="utf-8"
    )
    out = spec_dir / "_implementation-map.auto.toml"
    monkeypatch.setattr(mod, "SPEC_DIR", spec_dir)
    monkeypatch.setattr(mod, "OUT_PATH", out)

    assert mod.main(["--check"]) == 0
    assert not out.exists()
    assert "1 specs, 1 unique paths" in capsys.readouterr().out


def test_default_mode_writes_the_rendered_map(tmp_path, monkeypatch):
    mod = _load()
    spec_dir = tmp_path / "docs" / "spec"
    spec_dir.mkdir(parents=True)
    (spec_dir / "toy.toml").write_text(
        '[meta]\npaths = ["src/toy/runtime.py"]\n', encoding="utf-8"
    )
    out = spec_dir / "_implementation-map.auto.toml"
    monkeypatch.setattr(mod, "SPEC_DIR", spec_dir)
    monkeypatch.setattr(mod, "OUT_PATH", out)

    assert mod.main([]) == 0
    assert out.read_text(encoding="utf-8") == mod.render_map(spec_dir)
    assert '[path."src/toy/runtime.py"]' in out.read_text(encoding="utf-8")


def test_check_fails_when_the_spec_dir_is_missing(tmp_path, monkeypatch):
    mod = _load()
    monkeypatch.setattr(mod, "SPEC_DIR", tmp_path / "missing")
    assert mod.main(["--check"]) == 1


def test_the_map_is_not_committed_and_is_ignored():
    """Committing it made every spec-touching PR conflict on this one file."""
    repo = SCRIPT.parents[1]
    rel = "docs/spec/_implementation-map.auto.toml"
    tracked = subprocess.run(
        ["git", "ls-files", "--", rel], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    assert tracked == ""
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", "--no-index", rel], cwd=repo, check=False
    )
    assert ignored.returncode == 0, f"{rel} must be in .gitignore"


def test_the_map_still_renders_on_this_tree():
    mod = _load()
    assert mod.main(["--check"]) == 0
