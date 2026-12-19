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


# ---------------------------------------------------------------------------
# C# User-Agent (#1083): the version ModelManager / DictionaryManager send
# ---------------------------------------------------------------------------

UA_REL = "src/csharp/PiperPlus.Core/Config/HttpUserAgent.cs"
UA_FROM_ASSEMBLY = (
    "internal static class HttpUserAgent\n{\n"
    "    internal static string Value { get; } =\n"
    '        $"PiperPlus/{typeof(HttpUserAgent).Assembly.GetName().Version'
    '?.ToString(3) ?? "0.0.0"}";\n}\n'
)


def _ua_tree(root: Path, source: str, csproj_props: str) -> None:
    ua = root / UA_REL
    ua.parent.mkdir(parents=True)
    ua.write_text(source, encoding="utf-8")
    (root / "src/csharp/PiperPlus.Core/PiperPlus.Core.csproj").write_text(
        f"<Project><PropertyGroup>{csproj_props}</PropertyGroup></Project>\n",
        encoding="utf-8",
    )
    (root / "docs/spec").mkdir(parents=True)
    (root / "docs/spec/release-versions.toml").write_text(
        '[meta]\nmode = "fail"\n\n'
        f'[dotnet.user_agent]\nmanifest = "{UA_REL}"\nexpected_prefix = "0.6."\n',
        encoding="utf-8",
    )


def _run_script(module, root: Path, monkeypatch) -> int:
    monkeypatch.setattr(module, "REPO_ROOT", root)
    monkeypatch.setattr(module, "SPEC", root / "docs/spec/release-versions.toml")
    return module.main([])


def test_csharp_user_agent_with_a_literal_version_is_drift(tmp_path, monkeypatch, capsys):
    module = _load()
    source = 'client.DefaultRequestHeaders.UserAgent.ParseAdd("PiperPlus/1.0");\n'
    _ua_tree(tmp_path, source, "<Version>0.6.1</Version>")
    assert _run_script(module, tmp_path, monkeypatch) == 1
    assert f"{UA_REL} reports `1.0`" in capsys.readouterr().err


def test_csharp_user_agent_follows_the_csproj_version(tmp_path, monkeypatch, capsys):
    module = _load()
    _ua_tree(tmp_path, UA_FROM_ASSEMBLY, "<Version>0.5.2</Version>")
    assert _run_script(module, tmp_path, monkeypatch) == 1
    assert f"{UA_REL} reports `0.5.2`" in capsys.readouterr().err


def test_csharp_user_agent_prefers_an_explicit_assembly_version(tmp_path, monkeypatch, capsys):
    module = _load()
    props = "<Version>0.6.1</Version><AssemblyVersion>1.0.0</AssemblyVersion>"
    _ua_tree(tmp_path, UA_FROM_ASSEMBLY, props)
    assert _run_script(module, tmp_path, monkeypatch) == 1
    assert f"{UA_REL} reports `1.0.0`" in capsys.readouterr().err


def test_csharp_user_agent_matching_the_csproj_passes(tmp_path, monkeypatch):
    module = _load()
    _ua_tree(tmp_path, UA_FROM_ASSEMBLY, "<Version>0.6.1</Version>")
    assert _run_script(module, tmp_path, monkeypatch) == 0


def test_csharp_user_agent_with_an_unknown_source_is_an_error(tmp_path, monkeypatch, capsys):
    module = _load()
    _ua_tree(tmp_path, 'var ua = BuildAgent();\n', "<Version>0.6.1</Version>")
    assert _run_script(module, tmp_path, monkeypatch) == 1
    assert "User-Agent" in capsys.readouterr().err


def test_committed_manifest_covers_the_csharp_user_agent():
    import tomllib

    module = _load()
    with module.SPEC.open("rb") as fh:
        spec = tomllib.load(fh)
    entry = spec["dotnet"]["user_agent"]
    assert entry["manifest"] == UA_REL
    assert entry["expected_prefix"] == spec["dotnet"]["core"]["expected_prefix"]


def _inline_body() -> str:
    import textwrap

    root = Path(__file__).parents[2]
    text = (root / ".github/workflows/lint-gates.yml").read_text(encoding="utf-8")
    step = text[text.index('- name: "version-consistency: pinned versions vs manifests"') :]
    body = step[step.index("python3 - <<'PY'\n") + len("python3 - <<'PY'\n") :]
    return textwrap.dedent(body[: body.index("\n          PY\n")])


def test_lint_gates_inline_copy_reads_the_csharp_user_agent(tmp_path):
    import subprocess
    import sys

    _ua_tree(tmp_path, 'ParseAdd("PiperPlus/1.0");\n', "<Version>0.6.1</Version>")
    result = subprocess.run(
        [sys.executable, "-c", _inline_body()],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "actual=1.0" in result.stdout

    (tmp_path / UA_REL).write_text(UA_FROM_ASSEMBLY, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-c", _inline_body()],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "actual=0.6.1" in result.stdout


def test_committed_manifest_covers_the_piper_python_wheel():
    # #1083: the PyO3 wheel's pyproject must keep taking its version from the
    # Cargo workspace ([rust]); a static version would drift unseen.
    import tomllib

    module = _load()
    with module.SPEC.open("rb") as fh:
        spec = tomllib.load(fh)
    entry = spec["rust"]["python"]
    assert entry == {"manifest": "src/rust/piper-python/pyproject.toml", "dynamic": True}
