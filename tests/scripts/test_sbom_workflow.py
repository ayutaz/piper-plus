"""Contract tests for .github/workflows/sbom.yml.

The workflow was green while three of its six SBOMs were wrong or missing:
both npm steps failed without node_modules behind ``continue-on-error``, the
Rust upload looked for files cargo-cyclonedx never writes, and the Python
SBOM described the runner's bare environment instead of the packages. These
tests keep a missing or empty SBOM failing the job.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "sbom.yml"


@pytest.fixture(scope="module")
def workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _steps(workflow: dict):
    for name, job in workflow["jobs"].items():
        for step in job.get("steps", []):
            yield name, step


# The syft download retries (#1102): an attempt that fails runs the next one,
# and the last attempt has no continue-on-error, so a lasting outage still
# fails the job. tests/scripts/test_network_retry_policy.py checks the chain.
SYFT_RETRY_ATTEMPTS = {"Fetch syft (attempt 1)", "Fetch syft (attempt 2)"}


def test_no_continue_on_error(workflow):
    for name, job in workflow["jobs"].items():
        assert "continue-on-error" not in job, name
    for name, step in _steps(workflow):
        if step.get("name") in SYFT_RETRY_ATTEMPTS:
            assert str(step.get("uses", "")).startswith("anchore/sbom-action/download-syft@")
            continue
        assert "continue-on-error" not in step, (name, step.get("name"))


def test_every_upload_fails_when_its_files_are_missing(workflow):
    uploads = [
        (name, step)
        for name, step in _steps(workflow)
        if str(step.get("uses", "")).startswith("actions/upload-artifact@")
    ]
    assert len(uploads) >= 6
    for name, step in uploads:
        assert step["with"].get("if-no-files-found") == "error", name


def test_every_generator_checks_its_output_is_not_empty(workflow):
    generators = {
        s["name"]: s["run"]
        for s in workflow["jobs"]["generate"]["steps"]
        if s.get("name", "").startswith("Generate")
    }
    for ecosystem in ("Python", "Rust", "Go", "C#", "NPM SBOM (g2p)", "NPM SBOM (openjtalk-web)"):
        assert any(ecosystem in name for name in generators), ecosystem
    for name, run in generators.items():
        assert "jq -e" in run and "components | length" in run, (name, run)


def test_one_failed_generator_does_not_hide_the_others(workflow):
    """The generators share one job, so each step must run after a failure."""
    for step in workflow["jobs"]["generate"]["steps"][1:]:
        condition = step.get("if")
        if step.get("name") != "Fetch syft (attempt 1)" and str(
            step.get("name", "")
        ).startswith(("Fetch syft", "Wait before")):
            # A retry runs only after the previous attempt failed.
            assert str(condition).startswith("${{ !cancelled() && steps.syft"), step["name"]
            continue
        assert condition == "${{ !cancelled() }}", step.get("name") or step.get("uses")


def test_tools_are_pinned():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "@latest" not in text
    for line in text.splitlines():
        cmd = line.strip()
        if re.match(r"(cargo install|dotnet tool install|npm install -g|go install|pip install)\b", cmd):
            assert re.search(r"--version|@\$|@v?\d|==", cmd), cmd


def test_python_sbom_comes_from_the_lock_file(workflow):
    run = next(
        s["run"]
        for s in workflow["jobs"]["generate"]["steps"]
        if s.get("name") == "Generate Python SBOMs from uv.lock"
    )
    assert "cyclonedx-py environment" not in run
    assert "uv export" in run and "--frozen" in run


def test_rust_upload_matches_cargo_cyclonedx_output(workflow):
    upload = next(
        s
        for s in workflow["jobs"]["generate"]["steps"]
        if "upload-artifact" in str(s.get("uses")) and s["with"]["name"] == "sbom-rust"
    )
    # cargo-cyclonedx writes <crate dir>/<package>.cdx.json
    assert upload["with"]["path"] == "src/rust/*/*.cdx.json"


# ---------------------------------------------------------------------------
# Pull request trigger: manifests and lock files only
# ---------------------------------------------------------------------------
# The generators read these; a dependency change can break one, so a pull
# request that changes one runs the workflow. A source-only change cannot, and
# `src/**` ran it on nearly every pull request; it runs on the push to dev.
GENERATOR_INPUTS = {
    "uv.lock",
    "src/python_run/pyproject.toml",
    "src/python/g2p/pyproject.toml",
    "src/rust/Cargo.lock",
    "src/rust/Cargo.toml",
    "src/go/go.mod",
    "src/go/go.sum",
    # The solution only lists projects; their .csproj files hold the
    # package references CycloneDX.DotNet reads.
    "src/csharp/PiperPlus.Core/PiperPlus.Core.csproj",
    "src/wasm/g2p/package.json",
    "src/wasm/openjtalk-web/package-lock.json",
}


def _pr_paths(workflow: dict) -> list[str]:
    trigger = workflow.get(True, workflow.get("on"))
    return list(trigger["pull_request"]["paths"])


def _tracked() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    )
    return out.stdout.split()


def _glob_re(pattern: str) -> re.Pattern[str]:
    regex = re.escape(pattern).replace(r"\*\*/", "(?:.*/)?").replace(r"\*", "[^/]*")
    return re.compile(regex + r"\Z")


def test_pull_request_paths_name_manifests_not_sources(workflow):
    paths = _pr_paths(workflow)
    assert "src/**" not in paths
    for pattern in paths:
        assert not pattern.endswith("/**"), pattern


def test_every_pull_request_path_matches_a_tracked_file(workflow):
    tracked = _tracked()
    for pattern in _pr_paths(workflow):
        regex = _glob_re(pattern)
        assert any(regex.match(path) for path in tracked), (
            f"{pattern} matches no tracked file; the trigger would never fire"
        )


def test_pull_request_paths_cover_every_generator_input(workflow):
    regexes = [_glob_re(pattern) for pattern in _pr_paths(workflow)]
    for path in sorted(GENERATOR_INPUTS):
        assert (REPO_ROOT / path).is_file(), path
        assert any(regex.match(path) for regex in regexes), (
            f"a change to {path} would not run the SBOM generators on the PR"
        )


def test_push_to_dev_and_tags_still_run_every_generator(workflow):
    push = workflow.get(True, workflow.get("on"))["push"]
    assert "dev" in push["branches"]
    assert "paths" not in push
    assert push["tags"] == ["v*"]
