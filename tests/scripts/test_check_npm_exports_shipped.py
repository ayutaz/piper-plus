"""Tarball-level npm exports regression tests."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_npm_exports_shipped.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("check_npm_exports_shipped", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _package(tmp_path: Path, exports: dict, files: list[str], contents: list[str]):
    package = tmp_path / "package"
    package.mkdir()
    (package / "package.json").write_text(
        json.dumps(
            {
                "name": "fixture-package",
                "version": "1.0.0",
                "exports": exports,
                "files": files,
            }
        ),
        encoding="utf-8",
    )
    for relative in contents:
        path = package / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture\n", encoding="utf-8")
    return package


def test_windows_resolves_npm_cmd(monkeypatch):
    checker = _load_module()
    seen = []

    def which(name):
        seen.append(name)
        return f"C:/node/{name}"

    monkeypatch.setattr(checker.shutil, "which", which)
    assert checker._npm_executable(windows=True) == "C:/node/npm.cmd"
    assert seen == ["npm.cmd"]


def test_missing_npm_fails_closed(monkeypatch):
    checker = _load_module()
    monkeypatch.setattr(checker.shutil, "which", lambda _name: None)
    with pytest.raises(FileNotFoundError, match="npm executable not found"):
        checker._npm_executable(windows=True)


def test_export_targets_recurses_nested_conditions():
    checker = _load_module()
    targets = checker.export_targets(
        {
            "exports": {
                ".": {"browser": {"import": "./dist/pkg.js"}},
                "./plain": "./src/plain.js",
            }
        }
    )
    assert (".", "browser.import", "dist/pkg.js") in targets
    assert ("./plain", "default", "src/plain.js") in targets


def test_missing_wasm_companion_is_red(tmp_path: Path, monkeypatch):
    checker = _load_module()
    package = _package(
        tmp_path,
        {"./wasm/multilingual": "./dist/rust-wasm/piper_plus_wasm.js"},
        ["dist/rust-wasm/**"],
        ["dist/rust-wasm/piper_plus_wasm.js"],
    )
    monkeypatch.setattr(checker, "PKG_DIR", package)
    assert checker.main() == 1


def test_wasm_companion_in_tarball_is_green(tmp_path: Path, monkeypatch):
    checker = _load_module()
    package = _package(
        tmp_path,
        {"./wasm/multilingual": "./dist/rust-wasm/piper_plus_wasm.js"},
        ["dist/rust-wasm/**"],
        [
            "dist/rust-wasm/piper_plus_wasm.js",
            "dist/rust-wasm/piper_plus_wasm_bg.wasm",
        ],
    )
    monkeypatch.setattr(checker, "PKG_DIR", package)
    assert checker.main() == 0


def test_renamed_wasm_glue_still_requires_companion(tmp_path: Path, monkeypatch):
    checker = _load_module()
    package = _package(
        tmp_path,
        {"./wasm/multilingual": "./dist/rust-wasm/glue.js"},
        ["dist/rust-wasm/**"],
        ["dist/rust-wasm/glue.js"],
    )
    monkeypatch.setattr(checker, "PKG_DIR", package)
    assert checker.main() == 1


def test_nested_target_and_ordinary_source_js_need_no_wasm(tmp_path: Path, monkeypatch):
    checker = _load_module()
    package = _package(
        tmp_path,
        {".": {"browser": {"import": "./src/index.js"}}},
        ["src/**"],
        ["src/index.js"],
    )
    monkeypatch.setattr(checker, "PKG_DIR", package)
    assert checker.main() == 0


def test_empty_nested_condition_is_red(tmp_path: Path, monkeypatch):
    checker = _load_module()
    package = _package(tmp_path, {".": {"browser": {}}}, ["src/**"], ["src/index.js"])
    monkeypatch.setattr(checker, "PKG_DIR", package)
    assert checker.main() == 1
