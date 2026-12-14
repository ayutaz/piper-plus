"""Freshness contract for the generated spec implementation map."""

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).parents[2] / "scripts" / "build_spec_implementation_map.py"


def _load():
    spec = importlib.util.spec_from_file_location("build_spec_implementation_map", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_check_accepts_a_fresh_generated_map(tmp_path, monkeypatch):
    mod = _load()
    spec_dir = tmp_path / "docs" / "spec"
    spec_dir.mkdir(parents=True)
    (spec_dir / "toy.toml").write_text(
        '[meta]\npaths = ["src/toy/runtime.py"]\n', encoding="utf-8"
    )
    out = spec_dir / "_implementation-map.auto.toml"
    monkeypatch.setattr(mod, "SPEC_DIR", spec_dir)
    monkeypatch.setattr(mod, "OUT_PATH", out)
    out.write_text(mod.render_map(spec_dir), encoding="utf-8")

    assert mod.main(["--check"]) == 0


def test_check_rejects_a_stale_map_without_rewriting_it(tmp_path, monkeypatch, capsys):
    mod = _load()
    spec_dir = tmp_path / "docs" / "spec"
    spec_dir.mkdir(parents=True)
    (spec_dir / "toy.toml").write_text(
        '[meta]\npaths = ["src/toy/runtime.py"]\n', encoding="utf-8"
    )
    out = spec_dir / "_implementation-map.auto.toml"
    stale = "# stale\n"
    out.write_text(stale, encoding="utf-8")
    monkeypatch.setattr(mod, "SPEC_DIR", spec_dir)
    monkeypatch.setattr(mod, "OUT_PATH", out)

    assert mod.main(["--check"]) == 1
    assert out.read_text(encoding="utf-8") == stale
    assert "stale" in capsys.readouterr().err


def test_committed_map_is_current_on_dev():
    mod = _load()
    assert mod.main(["--check"]) == 0
