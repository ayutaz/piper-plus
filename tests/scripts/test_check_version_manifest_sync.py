"""Regression tests for strict release-version manifest drift."""

from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).parents[2] / "scripts" / "check_version_manifest_sync.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_version_manifest_sync", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module


def test_manifest_drift_fails_in_fail_mode(tmp_path, monkeypatch, capsys):
    module = _load()
    (tmp_path / "VERSION").write_text("9.9.9\n", encoding="utf-8")
    (tmp_path / "release-versions.toml").write_text(
        '[meta]\nmode = "fail"\n\n[python]\nmanifest = "VERSION"\nexpected_prefix = "2.1."\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(module, "SPEC", tmp_path / "release-versions.toml")
    assert module.main([]) == 1
    assert "version drift detected" in capsys.readouterr().err


def test_committed_manifest_is_fail_mode():
    module = _load()
    import tomllib

    with module.SPEC.open("rb") as fh:
        spec = tomllib.load(fh)
    assert spec["meta"]["mode"] == "fail"
