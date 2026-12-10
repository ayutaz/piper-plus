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


def test_nuget_helper_retries_before_checksum_verification():
    text = (ROOT / "scripts/install_onnxruntime_nuget.sh").read_text(encoding="utf-8")
    assert "--retry 3 --retry-delay 5" in text
    assert "--retry-all-errors" in text
    assert text.index("--retry 3") < text.index("shasum -a 512 -c")
