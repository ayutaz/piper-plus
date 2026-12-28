"""Cargo tools in CI are installed as prebuilt binaries, at a pinned version.

``cargo install`` builds the tool from source on every run that has no cached
binary: cargo-public-api took 54-82 s per run, cargo-cyclonedx 40-60 s, and
cargo-audit 126-181 s whenever its dev-saved cache missed (docs/ci/actions-cache.md).
Each tool now comes from ``taiki-e/install-action`` (release binary, sha256
pinned in its manifest) or, where the tool has no manifest there, from
``cargo binstall`` with the compile strategy disabled. ``cargo install`` stays
only as the fallback when ``cargo binstall`` finds no signed prebuilt.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
# The install action pinned to a release tag. The tag itself is bumped by
# Dependabot; that every workflow uses one tag is checked by the action pin
# gate (scripts/check_action_pins.py), so this test does not repeat the number.
INSTALL_ACTION = "taiki-e/install-action@v<release>"
INSTALL_ACTION_RE = re.compile(r"taiki-e/install-action@v\d+\.\d+\.\d+")
BINSTALL_TOOL = "cargo-binstall@1.29.0"

# Workflows that install a tool through cargo-binstall: tool -> version.
BINSTALL_TOOLS = {
    "public-api-diff.yml": ("cargo-public-api", "0.52.0"),
    "swift-g2p-ci.yml": ("cbindgen", "0.29.2"),
    "release-shared-lib.yml": ("cbindgen", "0.29.2"),
}

# Workflows that install a tool from its install-action manifest:
# (job id, tool spec as written in `with.tool`).
MANIFEST_TOOLS = {
    "security-audit.yml": ("cargo-audit", "cargo-audit@${{ env.CARGO_AUDIT_VERSION }}"),
    "sbom.yml": ("generate", "cargo-cyclonedx@${{ env.CARGO_CYCLONEDX_VERSION }}"),
}

_CARGO_INSTALL = re.compile(r"\bcargo install\b(?!\s+piper-plus-cli\b)")


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _steps(doc: dict):
    for job in (doc.get("jobs") or {}).values():
        yield from (job or {}).get("steps") or []


def test_cargo_install_is_only_a_binstall_fallback():
    """A bare `cargo install` rebuilds the tool from source on every run."""
    offenders = []
    for path in sorted(WORKFLOWS.glob("*.y*ml")):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        for step in _steps(doc):
            run = str(step.get("run", ""))
            if not _CARGO_INSTALL.search(run):
                continue
            if "cargo binstall" in run and "--disable-strategies compile" in run:
                continue
            offenders.append(f"{path.name}: {step.get('name') or run[:60]}")
    assert not offenders, (
        "Install cargo tools with taiki-e/install-action, or with cargo binstall "
        "(cargo install only as its fallback):\n" + "\n".join(offenders)
    )


@pytest.mark.parametrize("workflow", sorted(BINSTALL_TOOLS))
def test_binstall_tools_are_prebuilt_signed_and_pinned(workflow):
    tool, version = BINSTALL_TOOLS[workflow]
    steps = list(_steps(_load(workflow)))
    assert any(
        INSTALL_ACTION_RE.fullmatch(str(s.get("uses", ""))) and (s.get("with") or {}).get("tool") == BINSTALL_TOOL
        for s in steps
    ), f"{workflow}: install {BINSTALL_TOOL} with {INSTALL_ACTION}"
    runs = [str(s.get("run", "")) for s in steps if "cargo binstall" in str(s.get("run", ""))]
    assert len(runs) == 1, workflow
    run = runs[0]
    for flag in ("--no-confirm", "--disable-telemetry", "--only-signed", "--disable-strategies compile"):
        assert flag in run, (workflow, flag)
    # The version is pinned in the binstall spec, the fallback and the check.
    assert re.search(rf"{tool}@(\"?\$\w+|{re.escape(version)})", run), run
    assert "set -euo pipefail" in run
    assert "--version" in run and "test " in run, "verify the installed version"
    if workflow == "public-api-diff.yml":
        env = _load(workflow)["jobs"]["rust-public-api"]["env"]
        assert env["CARGO_PUBLIC_API_VERSION"] == version
    else:
        assert version in run


@pytest.mark.parametrize("workflow", sorted(MANIFEST_TOOLS))
def test_manifest_tools_come_from_install_action(workflow):
    job_id, spec = MANIFEST_TOOLS[workflow]
    job = _load(workflow)["jobs"][job_id]
    assert any(
        INSTALL_ACTION_RE.fullmatch(str(s.get("uses", ""))) and (s.get("with") or {}).get("tool") == spec
        for s in job.get("steps") or []
    ), f"{workflow}::{job_id}: {spec} via {INSTALL_ACTION}"
    var = re.search(r"env\.(\w+)", spec).group(1)
    assert re.fullmatch(r"\d+\.\d+\.\d+", str(job["env"][var])), (workflow, var)
