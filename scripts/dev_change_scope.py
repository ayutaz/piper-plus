#!/usr/bin/env python3
"""Changed files and test scope for the dev skills (/precheck, /run-tests, /check-cross-runtime).

The scope of a branch is the union of

- ``git diff --name-only <base>...HEAD`` (what the branch committed since it
  left ``origin/dev``),
- ``git diff --name-only HEAD`` (staged and unstaged changes), and
- ``git ls-files --others --exclude-standard`` (new files not yet added).

The skills used to look only at ``git diff --name-only HEAD``, so after a
commit the scope was empty and nothing ran (Issue #1029).

Standard library only and Python 3.9 compatible: the skills call it as
``python3 scripts/dev_change_scope.py`` (macOS ships Python 3.9 as python3).

Usage:
  python3 scripts/dev_change_scope.py --fetch                # plan (default)
  python3 scripts/dev_change_scope.py --format files         # one path per line
  python3 scripts/dev_change_scope.py --format scopes        # python rust go ...
  python3 scripts/dev_change_scope.py --format json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


DEFAULT_BASE = "origin/dev"
REPO_ROOT = Path(__file__).resolve().parents[1]

# Order in which the scopes are reported and run.
SCOPE_ORDER = ["python", "rust", "cs", "go", "js", "cpp", "kotlin", "swift"]

# (path prefix, Python test directory). A change under the prefix runs the
# tests in the directory with `uv run --no-sync pytest <dir> --no-cov`.
PYTHON_TEST_DIRS = [
    ("src/python_run/", "src/python_run/tests"),
    ("src/python/g2p/", "src/python/g2p/tests"),
    # piper_train (preprocess, export, training) and its own tests (#1009).
    ("src/python/piper_train/", "src/python/tests"),
    ("src/python/tests/", "src/python/tests"),
    ("src/python/pyproject.toml", "src/python/tests"),
    # The gates and their tests: scripts-tests.yml runs the whole directory.
    ("scripts/", "tests/scripts"),
    ("tests/scripts/", "tests/scripts"),
]

# Rust crate directory -> package name (cargo test -p <name>).
RUST_CRATES = {
    "src/rust/piper-core/": "piper-plus",
    "src/rust/piper-cli/": "piper-plus-cli",
    "src/rust/piper-plus-g2p/": "piper-plus-g2p",
    "src/rust/piper-wasm/": "piper-plus-wasm",
    "src/rust/piper-python/": "piper-plus-python",
}

# Go modules: src/go and src/go/phonemize have separate go.mod files.
GO_MODULES = ["src/go/phonemize", "src/go"]

JS_PACKAGES = ["src/wasm/openjtalk-web", "src/wasm/g2p"]


def _warn(message: str) -> None:
    print(f"[dev_change_scope] warning: {message}", file=sys.stderr)


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def _lines(stdout: str) -> list[str]:
    return [line.strip() for line in stdout.splitlines() if line.strip()]


def fetch_base(repo: Path, base: str) -> bool:
    """`git fetch <remote> <branch>` for a base like ``origin/dev``. Never raises."""
    remote, _, branch = base.partition("/")
    if not branch:
        return False
    result = _git(repo, "fetch", "--quiet", remote, branch)
    if result.returncode != 0:
        _warn(
            f"git fetch {remote} {branch} failed; using the local {base} ref "
            f"({result.stderr.strip() or 'no output'})"
        )
        return False
    return True


def changed_files(
    repo: Path | str = REPO_ROOT, base: str = DEFAULT_BASE, fetch: bool = False
) -> list[str]:
    """Sorted union of the branch changes since ``base`` and the uncommitted changes."""
    repo = Path(repo)
    if fetch:
        fetch_base(repo, base)
    files: set[str] = set()
    branch = _git(repo, "diff", "--name-only", f"{base}...HEAD")
    if branch.returncode == 0:
        files.update(_lines(branch.stdout))
    else:
        _warn(
            f"cannot diff {base}...HEAD; only uncommitted changes are used "
            f"({branch.stderr.strip() or 'no output'})"
        )
    worktree = _git(repo, "diff", "--name-only", "HEAD")
    if worktree.returncode == 0:
        files.update(_lines(worktree.stdout))
    untracked = _git(repo, "ls-files", "--others", "--exclude-standard")
    if untracked.returncode == 0:
        files.update(_lines(untracked.stdout))
    return sorted(files)


def _scope_of(path: str) -> str | None:
    if path.startswith("src/rust/"):
        return "rust"
    if path.startswith("src/csharp/"):
        return "cs"
    if path.startswith("src/go/"):
        return "go"
    if path.startswith(("src/wasm/openjtalk-web/", "src/wasm/g2p/")):
        return "js"
    if path.startswith(("src/cpp/", "cmake/")) or path == "CMakeLists.txt":
        return "cpp"
    if path.startswith("android/"):
        return "kotlin"
    if (
        path.startswith(("Sources/", "tests/PiperPlusG2PTests/"))
        or path == "Package.swift"
    ):
        return "swift"
    # ruff runs on every .py of the repository (lint-gates.yml python-lint).
    if path.endswith(".py") or path.startswith(("src/python/", "src/python_run/")):
        return "python"
    return None


def classify(files: list[str]) -> dict:
    """Scopes and the test units each scope should run."""
    scopes: set[str] = set()
    python_dirs: list[str] = []
    rust_crates: list[str] = []
    go_modules: list[str] = []
    js_packages: list[str] = []

    def add(items: list[str], value: str) -> None:
        if value not in items:
            items.append(value)

    for path in files:
        scope = _scope_of(path)
        if scope:
            scopes.add(scope)
        for prefix, test_dir in PYTHON_TEST_DIRS:
            if path.startswith(prefix) or path == prefix:
                scopes.add("python")
                add(python_dirs, test_dir)
        for prefix, crate in RUST_CRATES.items():
            if path.startswith(prefix):
                add(rust_crates, crate)
        for module in GO_MODULES:
            if path.startswith(module + "/"):
                add(go_modules, module)
                break
        for package in JS_PACKAGES:
            if path.startswith(package + "/"):
                add(js_packages, package)

    return {
        "scopes": [s for s in SCOPE_ORDER if s in scopes],
        "python_test_dirs": python_dirs,
        "rust_crates": rust_crates,
        "go_modules": go_modules,
        "js_packages": js_packages,
    }


def format_plan(base: str, files: list[str], plan: dict, limit: int = 40) -> str:
    out = [f"範囲: {base}...HEAD + 未コミットの変更 (staged / unstaged / untracked)"]
    out.append(f"変更ファイル: {len(files)} 件")
    for path in files[:limit]:
        out.append(f"  - {path}")
    if len(files) > limit:
        out.append(f"  ... ほか {len(files) - limit} 件")
    out.append("スコープ: " + (" ".join(plan["scopes"]) or "(なし)"))
    labels = [
        ("python_test_dirs", "Python テスト"),
        ("rust_crates", "Rust crate"),
        ("go_modules", "Go module"),
        ("js_packages", "npm package"),
    ]
    for key, label in labels:
        if plan[key]:
            out.append(f"{label}: " + " ".join(plan[key]))
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--base", default=DEFAULT_BASE, help="base ref (default: origin/dev)"
    )
    parser.add_argument("--fetch", action="store_true", help="git fetch the base first")
    parser.add_argument("--repo", default=str(REPO_ROOT), help="repository root")
    parser.add_argument(
        "--format", choices=["plan", "files", "scopes", "json"], default="plan"
    )
    args = parser.parse_args(argv)

    files = changed_files(Path(args.repo), base=args.base, fetch=args.fetch)
    plan = classify(files)
    if args.format == "files":
        print("\n".join(files))
    elif args.format == "scopes":
        print(" ".join(plan["scopes"]))
    elif args.format == "json":
        print(
            json.dumps(
                {"base": args.base, "files": files, **plan},
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(format_plan(args.base, files, plan))
    return 0


if __name__ == "__main__":
    sys.exit(main())
