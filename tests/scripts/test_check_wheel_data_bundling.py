"""Tests for the wheel package-data bundling gate."""

import importlib.util
import sys
import zipfile
from pathlib import Path

import pytest


ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "scripts/check_wheel_data_bundling.py"
sys.path.insert(0, str(ROOT / "scripts"))


def _module():
    spec = importlib.util.spec_from_file_location("check_wheel_data_bundling", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _wheel(path: Path, names: set[str]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name in names:
            archive.writestr(name, b"fixture")
    return path


def test_current_package_data_expands_tracked_vendor_assets():
    mod = _module()
    required = set(mod.required_files())
    assert "piper_plus/voices.json" in required
    assert "piper_plus/_vendor/g2p_en/checkpoint20.npz" in required
    assert "piper_plus/_vendor/g2p_en/homographs.en" in required
    assert "piper_plus/_vendor/g2p_en/LICENSE.txt" in required
    assert "piper_plus/_vendor/g2p_en/provenance.json" in required


def test_previous_three_file_wheel_is_rejected(tmp_path):
    mod = _module()
    old_three = {
        "piper_plus/voices.json",
        "piper_plus/phonemize/data/zh_en_loanword.json",
        "piper_plus/phonemize/data/sv_function_words.json",
    }
    missing, unexpected = mod._inspect_wheel(_wheel(tmp_path / "old.whl", old_three))
    assert missing
    assert unexpected == []
    assert "piper_plus/_vendor/g2p_en/checkpoint20.npz" in missing


def test_complete_package_data_wheel_passes(tmp_path):
    mod = _module()
    missing, unexpected = mod._inspect_wheel(
        _wheel(tmp_path / "valid.whl", set(mod.required_files()))
    )
    assert missing == []
    assert unexpected == []


@pytest.mark.parametrize(
    "contents",
    [
        "[tool.setuptools.package-data]\npiper_plus = []\n",
        '[tool.setuptools.package-data]\npiper_plus = "bad"\n',
        '[tool.setuptools.package-data]\npiper_plus = ["missing/*.dat"]\n',
    ],
)
def test_empty_malformed_or_unmatched_package_data_fails(
    tmp_path, monkeypatch, contents
):
    mod = _module()
    project = tmp_path / "pyproject.toml"
    package_root = tmp_path / "piper_plus"
    package_root.mkdir()
    project.write_text(contents, encoding="utf-8")
    monkeypatch.setattr(mod, "RUNTIME_PYPROJECT", project)
    monkeypatch.setattr(mod, "RUNTIME_PACKAGE_ROOT", package_root)
    with pytest.raises(ValueError, match="package-data"):
        mod.required_files()


@pytest.mark.parametrize(
    "pattern",
    [
        "../outside/*.dat",
        "/tmp/*.dat",
        r"\tmp\*.dat",
        "C:tmp/*.dat",
        r"C:\tmp\*.dat",
        "C:/tmp/*.dat",
        r"data\..\outside\*.dat",
    ],
)
def test_package_data_cannot_escape_package_root(tmp_path, monkeypatch, pattern):
    mod = _module()
    project = tmp_path / "pyproject.toml"
    package_root = tmp_path / "piper_plus"
    package_root.mkdir()
    project.write_text(
        f"[tool.setuptools.package-data]\npiper_plus = [{pattern!r}]\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(mod, "RUNTIME_PYPROJECT", project)
    monkeypatch.setattr(mod, "RUNTIME_PACKAGE_ROOT", package_root)
    with pytest.raises(ValueError, match="escapes package root"):
        mod.required_files()


def test_top_level_legacy_piper_remains_rejected(tmp_path):
    mod = _module()
    names = set(mod.required_files()) | {"piper/__init__.py"}
    missing, unexpected = mod._inspect_wheel(_wheel(tmp_path / "legacy.whl", names))
    assert missing == []
    assert unexpected == ["piper/__init__.py"]
