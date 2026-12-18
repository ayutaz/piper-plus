"""The native Python binding takes its version from the Cargo workspace.

`src/rust/piper-python` is built by maturin into a wheel named `piper-plus`.
A static `[project].version` in its pyproject.toml overrides the crate's
`version.workspace = true` and was left at 0.2.0 while the workspace moved
to 0.5.x (Issue #1083). Declaring the version dynamic makes maturin use the
crate version, which the release-versions gate already pins.
"""

from __future__ import annotations

import tomllib
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
CRATE_DIR = REPO_ROOT / "src" / "rust" / "piper-python"


def test_pyproject_version_is_dynamic():
    project = tomllib.loads((CRATE_DIR / "pyproject.toml").read_text("utf-8"))[
        "project"
    ]
    assert "version" not in project, (
        "piper-python pyproject.toml must not pin a static version; it would "
        "override the Cargo workspace version"
    )
    assert "version" in project.get("dynamic", [])


def test_crate_inherits_the_workspace_version():
    cargo = tomllib.loads((CRATE_DIR / "Cargo.toml").read_text("utf-8"))
    assert cargo["package"]["version"] == {"workspace": True}
