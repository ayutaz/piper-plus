"""Tests for scripts/release_versions_table.py.

/release-prep kept a hand-written table of 9 manifests. It missed
``src/python/g2p/pyproject.toml`` (piper-plus-g2p) and others, and nothing told
anyone the table was stale (Issue #1029). The table is now built from
``docs/spec/release-versions.toml`` with the rules of the ``version-consistency``
step of ``.github/workflows/lint-gates.yml``, and the manifests the toml does
not list are printed as "uncovered".
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "release_versions_table.py"
REAL_SPEC = REPO_ROOT / "docs" / "spec" / "release-versions.toml"


def _module():
    spec = importlib.util.spec_from_file_location("release_versions_table", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


SPEC = """\
[meta]
schema_version = 1
mode = "warn"

[python]
manifest = "VERSION"
expected_prefix = "1.2."

[python.pyproject]
manifest = "pyproject.toml"
dynamic = true

[rust]
manifest = "rs/Cargo.toml"
expected_prefix = "0.5."

[dotnet.core]
manifest = "cs/Core/Core.csproj"
expected_prefix = "0.7."

[npm.g2p]
manifest = "js/g2p/package.json"
expected_prefix = "0.5."

[swift.g2p]
manifest = "Package.swift"
field = "g2pVersion"
expected_prefix = "2.1."

[kotlin.android]
manifest = "android/gradle.properties"
field = "VERSION_NAME"
expected_prefix = "1.1."

[gone.missing]
manifest = "js/missing/package.json"
expected_prefix = "1."

[nested.deeper.too]
manifest = "never/read/package.json"
expected_prefix = "9."
"""


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    root = tmp_path
    _write(root, "docs/spec/release-versions.toml", SPEC)
    _write(root, "VERSION", "1.2.3\n")
    _write(root, "pyproject.toml", '[project]\nname = "ws"\ndynamic = ["version"]\n')
    _write(
        root,
        "rs/Cargo.toml",
        '[workspace]\nmembers = ["core"]\n\n[workspace.package]\nversion = "0.5.4"\n',
    )
    _write(
        root,
        "rs/core/Cargo.toml",
        '[package]\nname = "my-core"\nversion.workspace = true\n',
    )
    _write(
        root,
        "rs/tool/Cargo.toml",
        '[package]\nname = "my-tool"\nversion = "0.1.0"\npublish = false\n',
    )
    _write(
        root,
        "rs/core/fuzz/Cargo.toml",
        '[package]\nname = "my-fuzz"\nversion = "0.0.0"\n',
    )
    _write(
        root,
        "cs/Core/Core.csproj",
        "<Project><PropertyGroup><PackageId>My.Core</PackageId>"
        "<Version>0.6.1</Version></PropertyGroup></Project>\n",
    )
    _write(root, "cs/Core.Tests/Core.Tests.csproj", "<Project></Project>\n")
    _write(root, "cs/My.Bench/My.Bench.csproj", "<Project></Project>\n")
    _write(
        root,
        "cs/Packer/Packer.csproj",
        "<Project><PropertyGroup><IsPackable>false</IsPackable>"
        "</PropertyGroup></Project>\n",
    )
    _write(root, "js/g2p/package.json", '{"name": "@my/g2p", "version": "0.5.0"}\n')
    _write(root, "js/g2p/node_modules/dep/package.json", '{"name": "dep", "version": "9.9.9"}\n')
    _write(root, "js/web/package.json", '{"name": "my-web", "version": "0.3.0", "private": true}\n')
    _write(root, "Package.swift", 'let version = "2.1.0"\nlet g2pVersion = "2.1.0"\n')
    _write(root, "android/gradle.properties", "VERSION_NAME=1.1.0\n")
    _write(root, "py/g2p/pyproject.toml", '[project]\nname = "my-g2p"\nversion = "0.4.0"\n')
    _write(
        root,
        "py/stub/pyproject.toml",
        '[project]\nname = "my-stub"\ndynamic = ["version"]\n\n'
        '[tool.setuptools.dynamic]\nversion = {file = "VERSION"}\n',
    )
    _write(root, "py/stub/VERSION", "2.0.2\n")
    _write(root, "py/.venv/lib/pyproject.toml", '[project]\nname = "x"\nversion = "1"\n')
    _write(root, "build/pyproject.toml", '[project]\nname = "y"\nversion = "1"\n')
    _write(root, "go/go.mod", "module example.com/my/go\n\ngo 1.26.0\n")
    return root


def _by_label(rows):
    return {row["label"]: row for row in rows if row["source"] == "spec"}


def _uncovered(report):
    return {row["manifest"]: row for row in report["uncovered"]}


# ---------------------------------------------------------------------------
# Reading the toml like lint-gates does
# ---------------------------------------------------------------------------


def test_entries_follow_lint_gates_walk(tree):
    mod = _module()
    spec = mod.load_spec(tree / "docs/spec/release-versions.toml")
    labels = [label for label, _ in mod.spec_entries(spec)]
    assert labels == [
        "python",
        "python.pyproject",
        "rust",
        "dotnet.core",
        "npm.g2p",
        "swift.g2p",
        "kotlin.android",
        "gone.missing",
    ]
    # lint-gates looks only one table deep; the gate never reads nested.deeper.too.
    assert "nested.deeper.too" not in labels


def test_covered_rows_versions_and_status(tree):
    report = _module().build_report(tree)
    rows = _by_label(report["covered"])
    assert report["mode"] == "warn"

    assert rows["python"]["actual"] == "1.2.3"
    assert rows["python"]["status"] == "OK"
    assert rows["python.pyproject"]["actual"] == "dynamic"
    assert rows["python.pyproject"]["status"] == "OK"
    assert rows["rust"]["actual"] == "0.5.4"
    assert rows["rust"]["status"] == "OK"
    assert rows["dotnet.core"]["actual"] == "0.6.1"
    assert rows["dotnet.core"]["expected"] == "0.7."
    assert rows["dotnet.core"]["status"] == "MISS"
    assert rows["dotnet.core"]["package"] == "My.Core"
    assert rows["npm.g2p"]["package"] == "@my/g2p"
    assert rows["npm.g2p"]["actual"] == "0.5.0"
    assert rows["swift.g2p"]["actual"] == "2.1.0"
    assert rows["kotlin.android"]["actual"] == "1.1.0"
    assert rows["gone.missing"]["status"] == "ERROR"
    assert rows["gone.missing"]["actual"] == ""


def test_dynamic_pyproject_without_declaration_is_flagged(tree):
    _write(tree, "pyproject.toml", '[project]\nname = "ws"\nversion = "1.0.0"\n')
    rows = _by_label(_module().build_report(tree)["covered"])
    assert rows["python.pyproject"]["status"] == "ERROR"


def test_workspace_member_is_shown_as_inherited(tree):
    report = _module().build_report(tree)
    inherited = [row for row in report["covered"] if row["source"] == "workspace"]
    assert [row["manifest"] for row in inherited] == ["rs/core/Cargo.toml"]
    row = inherited[0]
    assert row["label"] == "rust"
    assert row["package"] == "my-core"
    assert row["actual"] == "0.5.4"
    assert row["status"] == "OK"
    assert "rs/core/Cargo.toml" not in _uncovered(report)


def test_uncovered_lists_manifests_missing_from_the_toml(tree):
    uncovered = _uncovered(_module().build_report(tree))
    assert set(uncovered) == {
        "py/g2p/pyproject.toml",
        "py/stub/pyproject.toml",
        "rs/tool/Cargo.toml",
        "js/web/package.json",
        "go/go.mod",
    }
    assert uncovered["py/g2p/pyproject.toml"]["package"] == "my-g2p"
    assert uncovered["py/g2p/pyproject.toml"]["actual"] == "0.4.0"
    # dynamic = ["version"] read from a file next to the pyproject.
    assert uncovered["py/stub/pyproject.toml"]["actual"] == "2.0.2"
    assert "publish = false" in uncovered["rs/tool/Cargo.toml"]["note"]
    assert "private" in uncovered["js/web/package.json"]["note"]
    assert uncovered["go/go.mod"]["package"] == "example.com/my/go"
    assert "tag" in uncovered["go/go.mod"]["actual"]


def test_uncovered_skips_tests_benches_and_build_dirs(tree):
    uncovered = _uncovered(_module().build_report(tree))
    for rel in (
        "cs/Core.Tests/Core.Tests.csproj",
        "cs/My.Bench/My.Bench.csproj",
        "cs/Packer/Packer.csproj",
        "js/g2p/node_modules/dep/package.json",
        "py/.venv/lib/pyproject.toml",
        "build/pyproject.toml",
        "rs/core/fuzz/Cargo.toml",
    ):
        assert rel not in uncovered


def test_virtual_workspace_cargo_is_not_uncovered(tmp_path):
    _write(tmp_path, "docs/spec/release-versions.toml", '[meta]\nmode = "warn"\n')
    _write(tmp_path, "rs/Cargo.toml", '[workspace]\nmembers = []\n')
    assert _module().build_report(tmp_path)["uncovered"] == []


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_markdown_output(tree):
    result = _run("--root", str(tree))
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "| 名前 | パッケージ | manifest | 実際の version | 期待値 | 判定 |" in out
    assert "| `dotnet.core` | My.Core | `cs/Core/Core.csproj` | `0.6.1` | `0.7.` | MISS |" in out
    assert "uncovered" in out
    assert "`py/g2p/pyproject.toml`" in out


def test_json_output(tree):
    result = _run("--root", str(tree), "--format", "json")
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert {"spec", "mode", "covered", "uncovered"} <= set(data)
    assert any(row["manifest"] == "py/g2p/pyproject.toml" for row in data["uncovered"])


def test_drift_still_exits_zero(tree):
    # MISS and ERROR rows are information for the release work, not a gate.
    result = _run("--root", str(tree))
    assert result.returncode == 0
    assert "MISS" in result.stdout and "ERROR" in result.stdout


def test_missing_toml_exits_one(tmp_path):
    result = _run("--root", str(tmp_path))
    assert result.returncode == 1
    assert "release-versions.toml" in result.stderr


def test_broken_toml_exits_one(tmp_path):
    _write(tmp_path, "docs/spec/release-versions.toml", "[meta\nmode = \n")
    result = _run("--root", str(tmp_path))
    assert result.returncode == 1
    assert "release-versions.toml" in result.stderr


# ---------------------------------------------------------------------------
# The real repository
# ---------------------------------------------------------------------------


def _real_spec_manifests() -> dict[str, str]:
    """label -> manifest, walked the way lint-gates.yml walks the toml."""
    with REAL_SPEC.open("rb") as fh:
        spec = tomllib.load(fh)
    found = {}
    for name, body in spec.items():
        if name == "meta" or not isinstance(body, dict):
            continue
        if "manifest" in body:
            found[name] = body["manifest"]
        for sub, sub_body in body.items():
            if isinstance(sub_body, dict) and "manifest" in sub_body:
                found[f"{name}.{sub}"] = sub_body["manifest"]
    return found


@pytest.fixture(scope="module")
def real_report():
    return _module().build_report(REPO_ROOT)


def test_real_repo_every_toml_manifest_is_in_the_table(real_report):
    expected = _real_spec_manifests()
    assert expected, "release-versions.toml lists no manifest"
    rows = _by_label(real_report["covered"])
    assert set(rows) == set(expected)
    for label, manifest in expected.items():
        assert rows[label]["manifest"] == manifest
        assert rows[label]["status"] != "ERROR", rows[label]


def test_real_repo_python_sub_packages_are_covered(real_report):
    # Issue #1083: piper-train and the Python piper-plus-g2p are in the toml,
    # read with the gate's nested-VERSION and static-pyproject rules.
    rows = {row["manifest"]: row for row in real_report["covered"]}
    for manifest, package in (
        ("src/python/g2p/pyproject.toml", "piper-plus-g2p"),
        ("src/python/pyproject.toml", "piper-train"),
        ("src/python/piper_train/VERSION", ""),
    ):
        assert manifest in rows
        assert rows[manifest]["status"] == "OK", rows[manifest]
        if package:
            assert rows[manifest]["package"] == package
    assert "src/python/g2p/pyproject.toml" not in _uncovered(real_report)


def test_real_repo_markdown_names_every_toml_manifest():
    result = _run("--root", str(REPO_ROOT))
    assert result.returncode == 0, result.stderr
    for manifest in _real_spec_manifests().values():
        assert f"`{manifest}`" in result.stdout


def test_csharp_user_agent_row_follows_the_gate(tmp_path):
    # #1083: the version the C# User-Agent sends, read with the same rule
    # as lint-gates (a literal `PiperPlus/<v>`, else the csproj's
    # AssemblyVersion / Version).
    ua = "cs/Core/Config/HttpUserAgent.cs"
    _write(
        tmp_path,
        "docs/spec/release-versions.toml",
        '[meta]\nmode = "warn"\n\n'
        f'[dotnet.user_agent]\nmanifest = "{ua}"\nexpected_prefix = "0.6."\n',
    )
    _write(
        tmp_path,
        "cs/Core/Core.csproj",
        "<Project><PropertyGroup><Version>0.6.1</Version></PropertyGroup></Project>\n",
    )
    _write(
        tmp_path,
        ua,
        '$"PiperPlus/{typeof(HttpUserAgent).Assembly.GetName().Version?.ToString(3)}";\n',
    )
    row = _by_label(_module().build_report(tmp_path)["covered"])["dotnet.user_agent"]
    assert (row["actual"], row["status"]) == ("0.6.1", "OK")

    _write(tmp_path, ua, 'ParseAdd("PiperPlus/1.0");\n')
    row = _by_label(_module().build_report(tmp_path)["covered"])["dotnet.user_agent"]
    assert (row["actual"], row["status"]) == ("1.0", "MISS")
