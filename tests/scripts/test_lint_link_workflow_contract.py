"""Regression coverage for the PR Markdown link-check input contract."""

import re
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml


WORKFLOW = Path(__file__).parents[2] / ".github" / "workflows" / "lint-gates.yml"


def test_pr_external_scan_allows_empty_scope_but_keeps_failure_retry():
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = {
        step["name"]: step for step in data["jobs"]["lint"]["steps"] if "name" in step
    }
    pr = steps["link-check: external links (changed Markdown on PR)"]["with"]
    internal = steps["link-check: internal links (all Markdown except schedule)"][
        "with"
    ]
    scheduled = steps["link-check: external links (full scheduled scan)"]["with"]

    assert pr["failIfEmpty"] is False
    assert "failIfEmpty" not in internal
    assert "failIfEmpty" not in scheduled

    # The action accepts zero changed files, while a nonzero external result
    # still enters the existing bounded retry/failure path.
    workflow_text = WORKFLOW.read_text(encoding="utf-8")
    assert 'EXTERNAL_EXIT" != "0"' in workflow_text
    assert "external_ok=0" in workflow_text


# ---------------------------------------------------------------------------
# The link check must not read its own reports (#1454).
#
# lychee-action writes `lychee/out.md` and the retry step writes
# `lychee/retry.md`; the scheduled retry then globbed `./**/*.md` again and
# reported every failure once per report file, so one 503 showed up three
# times. lychee 0.24.2 treats `exclude_path` as regular expressions and tests
# them with `Regex::is_match` (a search, not a full match), which `re.search`
# mirrors for these patterns.

REPO = Path(__file__).parents[2]
LYCHEE_CONFIG = REPO / ".lychee.toml"
LYCHEE_ACTION = "lycheeverse/lychee-action"
# lychee-action's `output` input default.
LYCHEE_ACTION_DEFAULT_OUTPUT = "lychee/out.md"
_REPORT_PATH = re.compile(r"(?<![\w/.-])lychee/[\w.-]+")
_OUTPUT_FLAG = re.compile(r"(?:--output|-o)(?:=|\s+)(['\"]?)([^\s'\"]+)\1")
_SHARED_CONFIG = re.compile(r"--config(?:=|\s+)['\"]?\.lychee\.toml['\"]?(?:\s|$)")
# Reports written outside the workspace are never globbed by `./**/*.md`.
_OUTSIDE_WORKSPACE = ("$RUNNER_TEMP", "${RUNNER_TEMP}", "${{ runner.temp }}", "/tmp/")


def _exclude_path_patterns() -> list[re.Pattern[str]]:
    config = tomllib.loads(LYCHEE_CONFIG.read_text(encoding="utf-8"))
    return [re.compile(pattern) for pattern in config.get("exclude_path", [])]


def _excluded(path: str) -> bool:
    return any(pattern.search(path) for pattern in _exclude_path_patterns())


def _link_check_steps() -> list[dict]:
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return [
        step
        for step in data["jobs"]["lint"]["steps"]
        if str(step.get("name", "")).startswith("link-check:")
    ]


def _lychee_commands(script: str) -> list[str]:
    """Each `lychee ...` command of a run script, continuation lines joined."""
    joined = re.sub(r"\\\n\s*", " ", script)
    return [
        line.strip()
        for line in joined.splitlines()
        if re.search(r"(^|[\s;&|(!]|then\s)lychee\s+-", line)
    ]


def _report_paths() -> set[str]:
    """Every report file the link-check steps write into the workspace.

    lychee-action's `output`, the `--output` of every `lychee` command (also
    one written outside `lychee/`), and any path under `lychee/` a step writes
    to by other means (the `printf ... > lychee/retry.md` fallbacks).
    """
    paths: set[str] = set()
    for step in _link_check_steps():
        if str(step.get("uses", "")).startswith(LYCHEE_ACTION):
            paths.add(
                str(
                    (step.get("with") or {}).get("output")
                    or LYCHEE_ACTION_DEFAULT_OUTPUT
                )
            )
        script = str(step.get("run", ""))
        paths.update(_REPORT_PATH.findall(script))
        for command in _lychee_commands(script):
            paths.update(match.group(2) for match in _OUTPUT_FLAG.finditer(command))
    return {p for p in paths if not p.startswith(_OUTSIDE_WORKSPACE)}


@pytest.mark.parametrize(
    "path",
    [
        "lychee/out.md",
        "./lychee/out.md",
        "lychee/retry.md",
        "./lychee/retry.md",
        "/home/runner/work/piper-plus/piper-plus/lychee/retry.md",
        "lychee\\retry.md",
        ".\\lychee\\out.md",
    ],
)
def test_lychee_config_excludes_its_own_reports(path):
    assert _excluded(path), f"{path} is scanned by lychee (.lychee.toml exclude_path)"


def test_every_report_the_link_check_writes_is_excluded_from_its_inputs():
    paths = _report_paths()
    # Both the lychee-action report and the retry report are found, so the
    # check below cannot pass on an empty set.
    assert {"lychee/out.md", "lychee/retry.md"} <= paths, paths
    for path in sorted(paths):
        assert _excluded(path), f"{path} is written by the link check and scanned by it"


def test_every_lychee_run_loads_the_shared_config():
    """The exclusion lives in .lychee.toml, so a run without it rescans the reports."""
    invocations = []
    for step in _link_check_steps():
        if str(step.get("uses", "")).startswith(LYCHEE_ACTION):
            invocations.append(str((step.get("with") or {}).get("args", "")))
        invocations.extend(_lychee_commands(str(step.get("run", ""))))
    assert len(invocations) >= 4, invocations  # internal, PR, schedule, retry
    for args in invocations:
        assert _SHARED_CONFIG.search(args), args


def test_report_exclusion_does_not_hide_tracked_markdown():
    """The pattern for the reports must not skip a real document."""
    patterns = [p for p in _exclude_path_patterns() if p.search("lychee/retry.md")]
    assert patterns
    tracked = subprocess.run(
        ["git", "ls-files", "-z", "--", "*.md"],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout.split("\0")
    hidden = [
        path for path in tracked if path and any(p.search(path) for p in patterns)
    ]
    assert not hidden, hidden
