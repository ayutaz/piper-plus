"""Focused regression guards for Issue #1102 network retry policy."""

import re
from pathlib import Path


ROOT = Path(__file__).parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"


def test_workflow_apt_invocations_use_bounded_acquire_retries():
    lines = [
        line
        for workflow in WORKFLOWS.glob("*.yml")
        for line in workflow.read_text(encoding="utf-8").splitlines()
        if re.search(r"\bapt-get\s+(?:update|install)", line)
    ]
    assert not lines, f"unbounded workflow apt invocation(s): {lines}"
    retry_lines = [
        line
        for workflow in WORKFLOWS.glob("*.yml")
        for line in workflow.read_text(encoding="utf-8").splitlines()
        if "apt-get -o Acquire::Retries=3" in line
    ]
    assert len(retry_lines) >= 30


def test_retry_downloads_stage_before_parsing_or_executing():
    cpp = (ROOT / ".github/workflows/_build-test-cpp.yml").read_text(encoding="utf-8")
    integration = (ROOT / ".github/workflows/integration-tests-issue-426.yml").read_text(encoding="utf-8")
    assert "curl --fail" in cpp and '--output "$archive"' in cpp
    assert "curl" in integration and '--output "$RUNNER_TEMP/uv-install.sh"' in integration
    assert "| tar" not in cpp
    assert "| sh" not in integration


def test_nuget_helper_scope_is_unchanged():
    """Issue #1102 excludes the shared checksum-verifying helper."""
    text = (ROOT / "scripts/install_onnxruntime_nuget.sh").read_text(encoding="utf-8")
    assert "curl --fail --silent --show-error --location \"$url\"" in text
    assert "shasum -a 512 -c" in text


def test_raw_release_and_ort_downloads_have_bounded_retries():
    cpp = (WORKFLOWS / "_build-test-cpp.yml").read_text(encoding="utf-8")
    assert "for ($attempt = 1; $attempt -le 3; $attempt++)" in cpp
    assert "Start-Sleep -Seconds 5" in cpp
    assert 'Invoke-WebRequest -Uri $url -OutFile $tmpPackage' in cpp

    lint = (WORKFLOWS / "lint-gates.yml").read_text(encoding="utf-8")
    assert lint.count("--retry 3 --retry-delay 5 --retry-all-errors") >= 4

    release = (WORKFLOWS / "release-verify.yml").read_text(encoding="utf-8")
    assert 'curl --fail --silent --location --retry 3 --retry-delay 5' in release
    assert 'curl -fsSL --retry 3 --retry-delay 5 --retry-all-errors' in release


def test_go_native_downloads_have_bounded_retries():
    openjtalk = (ROOT / "src/go/scripts/build-openjtalk.sh").read_text(encoding="utf-8")
    assert 'wget -q --tries=3 --waitretry=5 --timeout=60 "$url" -O' in openjtalk
    dockerfile = (ROOT / "src/go/docker/Dockerfile").read_text(encoding="utf-8")
    assert "wget -q --tries=3 --waitretry=5 --timeout=60" in dockerfile
    assert "sha512sum -c /tmp/ort.sha512" in dockerfile
