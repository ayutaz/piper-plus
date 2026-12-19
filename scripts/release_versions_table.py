#!/usr/bin/env python3
"""Print the release version table from docs/spec/release-versions.toml.

/release-prep used to carry a hand-written table of 9 manifests. It went stale
without anyone noticing: ``src/python/g2p/pyproject.toml`` (piper-plus-g2p) and
others were never in it (Issue #1029). This script builds the table instead.

Two tables are printed:

1. Every manifest the toml lists, read with the same rules as the
   ``version-consistency`` step of ``.github/workflows/lint-gates.yml``
   (which tables, which keys, how each manifest type gives its version).
   Rust crates that inherit the version of a listed workspace
   (``version.workspace = true``) are shown under the workspace's entry.
2. "uncovered": pyproject.toml / package.json / *.csproj / Cargo.toml (with a
   ``[package]``) / go.mod files in the repository that the toml does not
   list. Test and bench projects and build / dependency directories are
   skipped. These are candidates to add to release-versions.toml.

The output is information for the release work, not a gate: the exit code is
0 even when a version does not match. It is 1 only when the toml cannot be
read.

Usage:
    uv run --no-sync python scripts/release_versions_table.py
    uv run --no-sync python scripts/release_versions_table.py --format json
    uv run --no-sync python scripts/release_versions_table.py --root <repo>

Standard library only (Python 3.11+ for tomllib).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tomllib
from pathlib import Path


SPEC_REL = "docs/spec/release-versions.toml"
DEFAULT_ROOT = Path(__file__).resolve().parent.parent

MANIFEST_NAMES = {"pyproject.toml", "package.json", "Cargo.toml", "go.mod"}
# Directories that hold build output, dependencies, or tests, not packages.
SKIP_DIRS = {
    "node_modules",
    "target",
    "build",
    "dist",
    "obj",
    "bin",
    "venv",
    "__pycache__",
    "fuzz",
    "tests",
    "test",
    "testdata",
    "fixtures",
}
TEST_PROJECT_RE = re.compile(r"(?:Tests?|Bench(?:mark)?s?)$")


class SpecError(Exception):
    """release-versions.toml is missing or cannot be parsed."""


# ---------------------------------------------------------------------------
# The toml, read like lint-gates.yml version-consistency
# ---------------------------------------------------------------------------


def load_spec(path: Path) -> dict:
    try:
        with path.open("rb") as fh:
            return tomllib.load(fh)
    except FileNotFoundError as exc:
        raise SpecError(f"{SPEC_REL} が見つかりません: {path}") from exc
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise SpecError(f"{SPEC_REL} を読めません: {path}: {exc}") from exc


def spec_entries(spec: dict) -> list[tuple[str, dict]]:
    """(label, entry) for each table that has ``manifest``.

    Same walk as lint-gates: every top-level table except [meta], the table
    itself if it has ``manifest``, and its direct child tables that have
    ``manifest``. Deeper tables are not read by the gate, so not here either.
    """
    entries = []
    for section, body in spec.items():
        if section == "meta" or not isinstance(body, dict):
            continue
        if "manifest" in body:
            entries.append((section, body))
        for sub, sub_body in body.items():
            if isinstance(sub_body, dict) and "manifest" in sub_body:
                entries.append((f"{section}.{sub}", sub_body))
    return entries


def _read(root: Path, rel: str) -> str:
    path = root / rel
    if not path.exists():
        raise FileNotFoundError(rel)
    return path.read_text(encoding="utf-8")


def _csharp_user_agent_version(root: Path, manifest: str) -> str:
    """The C# User-Agent's version, read as lint-gates reads it (#1083)."""
    text = _read(root, manifest)
    m = re.search(r'"PiperPlus/(\d[^"{}]*)"', text)
    if m:
        return m.group(1)
    if not re.search(
        r"PiperPlus/\{typeof\(\w+\)\.Assembly\.GetName\(\)\.Version", text
    ):
        raise ValueError(f"no `PiperPlus/<version>` User-Agent in {manifest}")
    for parent in (root / manifest).parents:
        projects = sorted(parent.glob("*.csproj"))
        if projects:
            csproj = projects[0].read_text(encoding="utf-8")
            for tag in ("AssemblyVersion", "Version"):
                v = re.search(rf"<{tag}>([^<]+)</{tag}>", csproj)
                if v:
                    return v.group(1).strip()
            raise ValueError(f"<Version> not found in {projects[0].name}")
        if parent == root:
            break
    raise ValueError(f"no .csproj above {manifest}")


def _gate_version(root: Path, manifest: str, field: str | None) -> str:
    """The version lint-gates extracts from ``manifest`` (same regexes)."""
    if manifest == "VERSION" or manifest.endswith("/VERSION"):
        return _read(root, manifest).strip()
    if manifest.endswith("pyproject.toml"):
        project = tomllib.loads(_read(root, manifest)).get("project", {})
        if "version" not in project:
            raise ValueError(f"[project].version not found in {manifest}")
        return str(project["version"])
    if manifest.endswith(".csproj"):
        m = re.search(r"<Version>([^<]+)</Version>", _read(root, manifest))
        if not m:
            raise ValueError(f"<Version> not found in {manifest}")
        return m.group(1).strip()
    if manifest.endswith(".cs"):
        return _csharp_user_agent_version(root, manifest)
    if manifest.endswith("Cargo.toml"):
        for line in _read(root, manifest).splitlines():
            m = re.match(r'^\s*version\s*=\s*"([^"]+)"\s*$', line)
            if m:
                return m.group(1)
        raise ValueError(f"version line not found in {manifest}")
    if manifest.endswith("package.json"):
        return str(json.loads(_read(root, manifest))["version"])
    if manifest.endswith("Package.swift"):
        if not field:
            raise ValueError("Package.swift entry needs `field` (version|g2pVersion)")
        pat = rf'^\s*let\s+{re.escape(field)}\s*=\s*"([^"]+)"'
        m = re.search(pat, _read(root, manifest), flags=re.MULTILINE)
        if not m:
            raise ValueError(f"`let {field}` not found in {manifest}")
        return m.group(1)
    if manifest.endswith("gradle.properties"):
        if not field:
            raise ValueError("gradle.properties entry needs `field`")
        pat = rf"^\s*{re.escape(field)}\s*=\s*([^\s#]+)"
        m = re.search(pat, _read(root, manifest), flags=re.MULTILINE)
        if not m:
            raise ValueError(f"property `{field}` not found in {manifest}")
        return m.group(1).strip()
    raise ValueError(f"unsupported manifest type: {manifest}")


def _package_name(root: Path, manifest: str, field: str | None) -> str:
    """Best-effort package name for the table; empty when there is none."""
    path = root / manifest
    try:
        if manifest.endswith("package.json"):
            return str(json.loads(path.read_text(encoding="utf-8")).get("name", ""))
        if manifest.endswith(".csproj"):
            m = re.search(
                r"<PackageId>([^<]+)</PackageId>", path.read_text(encoding="utf-8")
            )
            return m.group(1).strip() if m else path.stem
        if manifest.endswith(("pyproject.toml", "Cargo.toml")):
            with path.open("rb") as fh:
                data = tomllib.load(fh)
            table = data.get("project") or data.get("package") or {}
            return str(table.get("name", ""))
        if manifest.endswith(("Package.swift", "gradle.properties")) and field:
            return f"field: {field}"
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        return ""
    return ""


def _row(**kw) -> dict:
    return {
        "source": kw.get("source", "spec"),
        "label": kw.get("label", ""),
        "package": kw.get("package", ""),
        "manifest": kw["manifest"],
        "actual": kw.get("actual", ""),
        "expected": kw.get("expected", ""),
        "status": kw.get("status", ""),
        "note": kw.get("note", ""),
    }


def covered_row(root: Path, label: str, entry: dict) -> dict:
    manifest = entry["manifest"]
    expected = entry.get("expected_prefix")
    field = entry.get("field")
    base = {
        "label": label,
        "manifest": manifest,
        "package": _package_name(root, manifest, field),
    }
    try:
        if entry.get("dynamic", False) and manifest.endswith("pyproject.toml"):
            declared = re.search(
                r'dynamic\s*=\s*\[\s*"version"\s*\]', _read(root, manifest)
            )
            if declared:
                return _row(**base, actual="dynamic", expected="dynamic", status="OK")
            return _row(
                **base,
                expected="dynamic",
                status="ERROR",
                note='`dynamic = ["version"]` が無い',
            )
        actual = _gate_version(root, manifest, field)
    except FileNotFoundError:
        return _row(
            **base, expected=expected or "", status="ERROR", note="manifest が無い"
        )
    except Exception as exc:  # noqa: BLE001 — reported in the table like the gate does
        return _row(
            **base, expected=expected or "", status="ERROR", note=f"抽出エラー: {exc}"
        )
    if expected is None:
        return _row(**base, actual=actual, status="INFO", note="expected_prefix なし")
    status = "OK" if actual.startswith(expected) else "MISS"
    return _row(**base, actual=actual, expected=expected, status=status)


# ---------------------------------------------------------------------------
# Manifests in the repository
# ---------------------------------------------------------------------------


def find_manifests(root: Path) -> list[str]:
    """Repo-relative POSIX paths of candidate manifests, sorted."""
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if not d.startswith(".") and d not in SKIP_DIRS
        )
        for name in filenames:
            if name in MANIFEST_NAMES or name.endswith(".csproj"):
                found.append((Path(dirpath) / name).relative_to(root).as_posix())
    return sorted(found)


def _load_toml(path: Path) -> dict | None:
    try:
        with path.open("rb") as fh:
            return tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError):
        return None


def _workspace_root(root: Path, crate_rel: str) -> str | None:
    """Nearest Cargo.toml above the crate that has a [workspace] table."""
    crate_dir = (root / crate_rel).parent
    own = _load_toml(root / crate_rel) or {}
    if "workspace" in own:
        return crate_rel
    for parent in crate_dir.parents:
        if not parent.is_relative_to(root):
            break
        candidate = parent / "Cargo.toml"
        if candidate.exists() and "workspace" in (_load_toml(candidate) or {}):
            return candidate.relative_to(root).as_posix()
    return None


def _pyproject_version(root: Path, rel: str, data: dict) -> tuple[str, str]:
    project = data.get("project", {})
    if isinstance(project.get("version"), str):
        return project["version"], ""
    if "version" not in project.get("dynamic", []):
        return "", "version なし"
    dyn = (
        data.get("tool", {}).get("setuptools", {}).get("dynamic", {}).get("version", {})
    )
    files = dyn.get("file") if isinstance(dyn, dict) else None
    if isinstance(files, list):
        files = files[0] if files else None
    if isinstance(files, str):
        version_file = (root / rel).parent / files
        try:
            return version_file.read_text(
                encoding="utf-8"
            ).strip(), f"dynamic (file: {files})"
        except OSError:
            return "", f"dynamic (file: {files} が無い)"
    if isinstance(dyn, dict) and dyn.get("attr"):
        return "dynamic", f"dynamic (attr: {dyn['attr']})"
    if ((root / rel).parent / "setup.py").exists():
        return "dynamic", "dynamic (setup.py が決める)"
    return "dynamic", ""


def _uncovered_row(root: Path, rel: str) -> dict | None:
    """A row for a manifest the toml does not list; None to skip it."""
    path = root / rel
    name = path.name
    if name.endswith(".csproj"):
        text = path.read_text(encoding="utf-8", errors="replace")
        if TEST_PROJECT_RE.search(path.stem) or re.search(
            r"<IsPackable>\s*false\s*</IsPackable>", text, flags=re.IGNORECASE
        ):
            return None
        m = re.search(r"<Version>([^<]+)</Version>", text)
        return _row(
            source="uncovered",
            label=".csproj",
            package=_package_name(root, rel, None),
            manifest=rel,
            actual=m.group(1).strip() if m else "",
            note="" if m else "<Version> なし",
        )
    if name == "package.json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return _row(
                source="uncovered", label="package.json", manifest=rel, note="読めない"
            )
        notes = []
        if data.get("private") is True:
            notes.append("private")
        if "version" not in data:
            notes.append("version なし")
        return _row(
            source="uncovered",
            label="package.json",
            package=str(data.get("name", "")),
            manifest=rel,
            actual=str(data.get("version", "")),
            note=", ".join(notes),
        )
    if name == "pyproject.toml":
        data = _load_toml(path)
        if data is None:
            return _row(
                source="uncovered",
                label="pyproject.toml",
                manifest=rel,
                note="読めない",
            )
        if "project" not in data:
            return None
        actual, note = _pyproject_version(root, rel, data)
        return _row(
            source="uncovered",
            label="pyproject.toml",
            package=str(data["project"].get("name", "")),
            manifest=rel,
            actual=actual,
            note=note,
        )
    if name == "Cargo.toml":
        data = _load_toml(path)
        if data is None:
            return _row(
                source="uncovered", label="Cargo.toml", manifest=rel, note="読めない"
            )
        package = data.get("package")
        if not isinstance(package, dict):
            return None  # virtual workspace: its version is the members' business
        notes = []
        version = package.get("version", "")
        if isinstance(version, dict) and version.get("workspace"):
            ws = _workspace_root(root, rel)
            ws_data = _load_toml(root / ws) if ws else None
            version = (
                str(ws_data.get("workspace", {}).get("package", {}).get("version", ""))
                if ws_data
                else ""
            )
            notes.append(f"version.workspace = true ({ws or 'workspace 不明'})")
        if package.get("publish") is False:
            notes.append("publish = false")
        return _row(
            source="uncovered",
            label="Cargo.toml",
            package=str(package.get("name", "")),
            manifest=rel,
            actual=str(version),
            note=", ".join(notes),
        )
    if name == "go.mod":
        m = re.search(
            r"^module\s+(\S+)", path.read_text(encoding="utf-8"), flags=re.MULTILINE
        )
        return _row(
            source="uncovered",
            label="go.mod",
            package=m.group(1) if m else "",
            manifest=rel,
            actual="tag-based (go.mod に version なし)",
        )
    return None


def _inherited_rows(
    root: Path, manifests: list[str], covered: list[dict]
) -> list[dict]:
    """Crates with ``version.workspace = true`` under a workspace the toml lists."""
    by_manifest = {
        row["manifest"]: row
        for row in covered
        if row["manifest"].endswith("Cargo.toml")
    }
    rows = []
    for rel in manifests:
        if not rel.endswith("Cargo.toml") or rel in by_manifest:
            continue
        data = _load_toml(root / rel) or {}
        package = data.get("package")
        if not isinstance(package, dict):
            continue
        version = package.get("version")
        if not (isinstance(version, dict) and version.get("workspace")):
            continue
        ws = _workspace_root(root, rel)
        if ws not in by_manifest:
            continue
        ws_row = by_manifest[ws]
        status = ws_row["status"]
        if ws_row["expected"] and ws_row["actual"]:
            status = "OK" if ws_row["actual"].startswith(ws_row["expected"]) else "MISS"
        notes = [f"version.workspace = true ({ws})"]
        if package.get("publish") is False:
            notes.append("publish = false")
        rows.append(
            _row(
                source="workspace",
                label=ws_row["label"],
                package=str(package.get("name", "")),
                manifest=rel,
                actual=ws_row["actual"],
                expected=ws_row["expected"],
                status=status,
                note=", ".join(notes),
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def build_report(root: Path, spec_path: Path | None = None) -> dict:
    root = Path(root).resolve()
    spec_path = spec_path or root / SPEC_REL
    spec = load_spec(spec_path)
    covered = [covered_row(root, label, entry) for label, entry in spec_entries(spec)]
    manifests = find_manifests(root)
    inherited = _inherited_rows(root, manifests, covered)
    listed = {row["manifest"] for row in covered + inherited}
    uncovered = []
    for rel in manifests:
        if rel in listed:
            continue
        row = _uncovered_row(root, rel)
        if row is not None:
            uncovered.append(row)
    return {
        "spec": spec_path.relative_to(root).as_posix()
        if spec_path.is_relative_to(root)
        else str(spec_path),
        "mode": str(spec.get("meta", {}).get("mode", "warn")),
        "covered": covered + inherited,
        "uncovered": uncovered,
    }


def _cell(value: str, code: bool = False) -> str:
    if not value:
        return "—"
    value = value.replace("|", "\\|")
    return f"`{value}`" if code else value


def render_markdown(report: dict) -> str:
    lines = [
        f"### release-versions.toml の manifest (`{report['spec']}`, mode = {report['mode']})",
        "",
        "| 名前 | パッケージ | manifest | 実際の version | 期待値 | 判定 |",
        "|------|-----------|----------|----------------|--------|------|",
    ]
    for row in report["covered"]:
        label = row["label"] if row["source"] == "spec" else f"{row['label']} (継承)"
        status = row["status"] + (f" ({row['note']})" if row["note"] else "")
        lines.append(
            f"| {_cell(label, code=True)} | {_cell(row['package'])} | "
            f"{_cell(row['manifest'], code=True)} | {_cell(row['actual'], code=True)} | "
            f"{_cell(row['expected'], code=True)} | {_cell(status)} |"
        )
    lines += ["", "### release-versions.toml に無い manifest (uncovered)", ""]
    if report["uncovered"]:
        lines += [
            "| 種別 | パッケージ | manifest | 実際の version | 備考 |",
            "|------|-----------|----------|----------------|------|",
        ]
        for row in report["uncovered"]:
            lines.append(
                f"| {_cell(row['label'])} | {_cell(row['package'])} | "
                f"{_cell(row['manifest'], code=True)} | {_cell(row['actual'], code=True)} | "
                f"{_cell(row['note'])} |"
            )
    else:
        lines.append("なし")
    counts = {
        s: sum(1 for r in report["covered"] if r["status"] == s)
        for s in ("MISS", "ERROR")
    }
    lines += [
        "",
        f"MISS {counts['MISS']} 件 / ERROR {counts['ERROR']} 件 / "
        f"uncovered {len(report['uncovered'])} 件",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument(
        "--root", type=Path, default=DEFAULT_ROOT, help="repository root"
    )
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        report = build_report(args.root)
    except SpecError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        sys.stdout.write(render_markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
