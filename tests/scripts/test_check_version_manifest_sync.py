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


def test_nested_version_file_and_static_pyproject_are_extracted(tmp_path, monkeypatch, capsys):
    module = _load()
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "VERSION").write_text("2.0.0\n", encoding="utf-8")
    (tmp_path / "pkg" / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["x"]\n\n[project]\nname = "pkg"\nversion = "2.0.0"\n',
        encoding="utf-8",
    )
    (tmp_path / "release-versions.toml").write_text(
        '[meta]\nmode = "fail"\n\n'
        '[train]\nmanifest = "pkg/VERSION"\nexpected_prefix = "2.1."\n\n'
        '[train.pyproject]\nmanifest = "pkg/pyproject.toml"\nexpected_prefix = "2.1."\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(module, "SPEC", tmp_path / "release-versions.toml")
    assert module.main([]) == 1
    err = capsys.readouterr().err
    assert "pkg/VERSION reports `2.0.0`" in err
    assert "pkg/pyproject.toml reports `2.0.0`" in err


def test_committed_manifest_covers_python_sub_packages():
    module = _load()
    import tomllib

    with module.SPEC.open("rb") as fh:
        spec = tomllib.load(fh)
    manifests = set()
    for name, body in spec.items():
        if name == "meta" or not isinstance(body, dict):
            continue
        if "manifest" in body:
            manifests.add(body["manifest"])
        manifests.update(
            sub["manifest"] for sub in body.values() if isinstance(sub, dict) and "manifest" in sub
        )
    assert {
        "src/python/piper_train/VERSION",
        "src/python/pyproject.toml",
        "src/python/g2p/pyproject.toml",
    } <= manifests


def test_committed_manifests_pass():
    module = _load()
    assert module.main([]) == 0


def test_lint_gates_inline_copy_passes_on_the_repo():
    # lint-gates.yml carries its own copy of the extractors; a manifest type
    # only this script understands would fail there with "extraction error".
    import subprocess
    import sys
    import textwrap

    root = Path(__file__).parents[2]
    text = (root / ".github/workflows/lint-gates.yml").read_text(encoding="utf-8")
    step = text[text.index('- name: "version-consistency: pinned versions vs manifests"') :]
    body = step[step.index("python3 - <<'PY'\n") + len("python3 - <<'PY'\n") :]
    body = body[: body.index("\n          PY\n")]
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(body)],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "::warning::" not in result.stdout
    assert "src/python/piper_train/VERSION" in result.stdout
