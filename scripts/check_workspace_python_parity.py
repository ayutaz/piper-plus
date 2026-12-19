#!/usr/bin/env python3
# Wave 5-13 — uv workspace member requires-python parity gate.
#
# Why: uv workspace の member pyproject (root / src/python / src/python_run /
#   src/python_stub / src/rust/piper-python / src/python/g2p) で requires-python
#   が drift すると、 一部 member だけ古い Python で動作 → import 時に
#   silent failure / type error が発生する。 既存 ruff version sync gate と
#   同パターンで「全 pyproject の requires-python が一致」 を pin する。
#
# How to apply: pre-commit / CI gate。 REQUIRED と、 git ls-files で見つかる
#   pyproject.toml (build / fixture の下を除く) の和を tomllib parse し、
#   requires-python 値の unique 集合が 1 でない場合と、 REQUIRED が欠けた場合に
#   fail。

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path, PurePosixPath

from platform_utils import force_utf8_output

force_utf8_output()

ROOT = Path(__file__).resolve().parent.parent

# Required pyproject.toml files (uv workspace members + main sub-projects).
# Every tracked pyproject.toml outside build and fixture trees is checked as
# well, so a new sub-project is covered without being listed here. The list
# used to be the only source: environments/webui/pyproject.toml was not on it,
# and a missing member only printed a warning, so moving five of the six files
# away still passed (#1060). A missing required file now fails.
REQUIRED = [
    "pyproject.toml",
    "src/python/pyproject.toml",
    "src/python_run/pyproject.toml",
    "src/python_stub/pyproject.toml",
    "src/rust/piper-python/pyproject.toml",
    "src/python/g2p/pyproject.toml",
    "environments/webui/pyproject.toml",
]


def _excluded(part: str) -> bool:
    """Build output (build/, build-full/, build-shared/) and test fixtures."""
    return part == "build" or part.startswith("build-") or part in {"fixture", "fixtures"}


def select_pyprojects(paths: list[str]) -> list[str]:
    """Keep the pyproject.toml files that are not under a build or fixture tree."""
    selected = []
    for rel in paths:
        parts = PurePosixPath(rel).parts
        if parts and parts[-1] == "pyproject.toml" and not any(map(_excluded, parts[:-1])):
            selected.append(rel)
    return selected


def tracked_pyprojects() -> list[str]:
    """Every pyproject.toml git tracks, as repo-relative POSIX paths."""
    out = subprocess.run(
        ["git", "ls-files", "-z", "*pyproject.toml"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    return select_pyprojects([p for p in out.split("\0") if p])


def targets() -> list[str]:
    """The required list joined with every tracked pyproject.toml."""
    return sorted(set(REQUIRED) | set(tracked_pyprojects()))


def main() -> int:
    found: dict[str, str | None] = {}
    missing: list[str] = []

    try:
        rels = targets()
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"::error::cannot list tracked files with git: {exc}", file=sys.stderr)
        return 1

    for rel in rels:
        path = ROOT / rel
        if not path.exists():
            missing.append(rel)
            continue
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as e:
            print(f"::error file={rel}::TOML parse failed: {e}")
            return 1

        project = data.get("project") or {}
        req = project.get("requires-python")
        found[rel] = req

    if missing:
        print(
            f"::error::Workspace members missing: {', '.join(missing)}",
            file=sys.stderr,
        )
        return 1

    if not found:
        print("::error::No pyproject.toml files found", file=sys.stderr)
        return 1

    # None (unspecified) は library 用 sub-project では valid のため warning に降格。
    with_value = {rel: v for rel, v in found.items() if v is not None}
    without_value = [rel for rel, v in found.items() if v is None]

    if without_value:
        for rel in without_value:
            print(
                f"::warning file={rel}::requires-python not set "
                f"(library sub-project may inherit from workspace, but explicit is preferred)"
            )

    unique_values = set(with_value.values())
    if len(unique_values) > 1:
        print("::error::Workspace requires-python drift detected:")
        for rel, value in sorted(with_value.items()):
            print(f"  - {rel}: {value}")
        print()
        print(
            "All workspace members should pin the same requires-python to "
            "prevent silent import-time failures on lower Python versions."
        )
        return 1

    canonical = next(iter(unique_values))
    print(
        f"[check_workspace_python_parity] OK — {len(with_value)} member(s) "
        f"all pinned to requires-python={canonical}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
