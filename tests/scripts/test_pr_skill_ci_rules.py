"""Regression tests for the PR-flow skills' CI and review rules (#1028).

The rules of ``create-pr`` / ``watch-pr`` / ``reply-review`` /
``watch-ci-patterns`` / ``check-loanword`` / ``check-pr-ready`` /
``sync-docs`` live only in their ``SKILL.md`` bodies, so these tests read
the Markdown and check two things:

* The bash the skills tell the agent to run is valid (``bash -n``), works on
  bash 3.2 (macOS ``/bin/bash``), and the log classifier in
  ``watch-ci-patterns`` labels real transient failures as ``FLAKE``.
  The Gradle sample is the actual log of the Kotlin jobs that failed on
  2026-12-08 (#992).
* The rules that #1028 fixed stay fixed: push to ``HEAD:refs/heads/<branch>``,
  take ranges from ``origin/<base>...HEAD`` after ``git fetch origin``,
  treat a ``cancel`` bucket as not green, re-run only a completed run,
  auto-resolve stale threads only for Copilot style comments, look up the
  loanword check by its display name, and quote rules instead of naming
  memory files that do not exist in every environment.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILLS_DIR = REPO_ROOT / ".claude" / "skills"

SKILLS = [
    "create-pr",
    "watch-pr",
    "reply-review",
    "watch-ci-patterns",
    "check-loanword",
    "check-pr-ready",
    "sync-docs",
]
# Skills that classify CI failures; they must share one transient signature.
CI_SKILLS = ["create-pr", "watch-pr", "watch-ci-patterns"]
# Skills that compute the commits / files of the branch.
RANGE_SKILLS = ["create-pr", "check-pr-ready", "sync-docs", "reply-review"]

# Real log excerpt: #992 Kotlin jobs, 2026-12-08.
GRADLE_PLUGIN_LOG = """\
* What went wrong:
Plugin [id: 'com.vanniktech.maven.publish', version: '0.30.0', apply: false] was not found in any of the following sources:
- Plugin Repositories (could not resolve plugin artifact 'com.vanniktech.maven.publish:com.vanniktech.maven.publish.gradle.plugin:0.30.0')
"""
GRADLE_DEPENDENCY_LOG = """\
* What went wrong:
Could not resolve all files for configuration ':piper-plus-g2p:debugRuntimeClasspath'.
> Could not resolve com.android.tools.build:gradle:8.7.3.
   > Could not GET 'https://plugins.gradle.org/m2/com/android/tools/build/gradle/8.7.3/gradle-8.7.3.pom'.
"""
RUNNER_NOT_ACQUIRED_LOG = """\
ANNOTATIONS
X The job was not acquired by Runner of type hosted even after multiple attempts
Kotlin G2P CI / instrumented (macos-latest): .github#1
"""
REAL_TEST_FAILURE_LOG = """\
FAILED src/python/tests/test_freeze_dp.py::test_dp_frozen - AssertionError: assert 3 == 0
=================== 1 failed, 211 passed in 41.20s ===================
"""

FENCE_RE = re.compile(r"^```bash\n(.*?)^```", re.M | re.S)
FLAKE_RE_LINE = re.compile(r"^\s*FLAKE_RE='([^']*)'$", re.M)
MEMORY_NAME_RE = re.compile(r"\bfeedback_[a-z0-9_]+")
# bash 4+ only constructs; macOS /bin/bash is 3.2.
BASH4_ONLY_RE = re.compile(
    r"declare\s+-A|\bmapfile\b|\breadarray\b|\$\{[A-Za-z_][A-Za-z0-9_]*(,,|\^\^)\}|\|&|&>>|\bcoproc\b"
)

ON_WINDOWS = sys.platform == "win32"
needs_posix_bash = pytest.mark.skipif(
    ON_WINDOWS or shutil.which("bash") is None,
    reason="runs the skills' bash; needs a POSIX bash with a fake gh on PATH",
)


def skill_text(name: str) -> str:
    return (SKILLS_DIR / name / "SKILL.md").read_text(encoding="utf-8")


def bash_blocks(name: str) -> list[str]:
    return FENCE_RE.findall(skill_text(name))


def section(text: str, heading: str) -> str:
    """Body of the Markdown section that starts with ``heading``."""
    start = text.index(heading)
    level = len(heading) - len(heading.lstrip("#"))
    lines = text[start + len(heading) :].splitlines(keepends=True)
    out: list[str] = []
    in_fence = False
    for line in lines:
        if line.startswith("```"):
            in_fence = not in_fence
        # `# comment` lines inside a code block are not headings.
        elif not in_fence and re.match(r"#{1,%d} " % level, line):
            break
        out.append(line)
    return "".join(out)


def classifier_block() -> str:
    """The bash block of watch-ci-patterns that classifies a failed run's log."""
    body = section(skill_text("watch-ci-patterns"), "## フェーズ 4")
    blocks = FENCE_RE.findall(body)
    assert blocks, "watch-ci-patterns フェーズ 4 has no bash block"
    return blocks[0]


def run_classifier(tmp_path: Path, log: str, bash: str = "bash") -> str:
    """Run the classifier block with a fake ``gh`` that prints ``log``."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    log_file = tmp_path / "sample.log"
    log_file.write_text(log, encoding="utf-8")
    gh = fake_bin / "gh"
    gh.write_text(f'#!/bin/sh\ncat "{log_file}"\n', encoding="utf-8")
    gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}{os.pathsep}{env['PATH']}"
    env["RUN_ID"] = "4242"
    env["TMPDIR"] = str(tmp_path)
    result = subprocess.run(
        [bash, "-c", classifier_block()],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=60,
        check=False,
    )
    return result.stdout + result.stderr


# --- behaviour: the transient-failure classifier -----------------------------


@needs_posix_bash
@pytest.mark.parametrize(
    "log",
    [GRADLE_PLUGIN_LOG, GRADLE_DEPENDENCY_LOG, RUNNER_NOT_ACQUIRED_LOG],
    ids=["gradle-plugin", "gradle-dependency", "runner-not-acquired"],
)
def test_classifier_labels_transient_failures_as_flake(tmp_path, log):
    out = run_classifier(tmp_path, log)
    assert re.search(r"^FLAKE\b", out, re.M), out


@needs_posix_bash
def test_classifier_does_not_call_a_real_test_failure_flake(tmp_path):
    out = run_classifier(tmp_path, REAL_TEST_FAILURE_LOG)
    assert not re.search(r"^FLAKE\b", out, re.M), out
    assert "test_freeze_dp" in out, out


@pytest.mark.skipif(
    ON_WINDOWS or not Path("/bin/bash").exists(), reason="needs /bin/bash"
)
def test_classifier_runs_on_bin_bash(tmp_path):
    """macOS /bin/bash is 3.2; the classifier must work there too."""
    out = run_classifier(tmp_path, GRADLE_PLUGIN_LOG, bash="/bin/bash")
    assert re.search(r"^FLAKE\b", out, re.M), out


def test_ci_skills_share_one_transient_signature():
    found = {}
    for name in CI_SKILLS:
        lines = FLAKE_RE_LINE.findall(skill_text(name))
        assert len(lines) == 1, f"{name}: expected one FLAKE_RE='...' line"
        found[name] = lines[0]
    assert len(set(found.values())) == 1, found
    signature = re.compile(next(iter(found.values())), re.I)
    for log in (GRADLE_PLUGIN_LOG, GRADLE_DEPENDENCY_LOG, RUNNER_NOT_ACQUIRED_LOG):
        assert signature.search(log), log
    assert not signature.search(REAL_TEST_FAILURE_LOG)


# --- bash syntax and bash 3.2 compatibility ----------------------------------


@needs_posix_bash
@pytest.mark.parametrize("name", SKILLS)
def test_bash_blocks_parse(name, tmp_path):
    bashes = ["bash"]
    if Path("/bin/bash").exists():
        bashes.append("/bin/bash")
    for i, block in enumerate(bash_blocks(name)):
        script = tmp_path / f"{name}-{i}.sh"
        script.write_text(block, encoding="utf-8")
        for bash in bashes:
            result = subprocess.run(
                [bash, "-n", str(script)], capture_output=True, text=True, check=False
            )
            assert result.returncode == 0, f"{name} block {i} ({bash}):\n{result.stderr}\n{block}"


@pytest.mark.parametrize("name", SKILLS)
def test_bash_blocks_avoid_bash4_only_syntax(name):
    for block in bash_blocks(name):
        assert not BASH4_ONLY_RE.search(block), block


# --- rules fixed by #1028 ----------------------------------------------------


def test_create_pr_always_pushes_to_the_same_named_remote_branch():
    text = skill_text("create-pr")
    push = section(text, "### フェーズ 3")
    assert 'git push -u origin "HEAD:refs/heads/$BRANCH"' in push
    assert "設定済みなら git push" not in text
    phase1 = section(text, "### フェーズ 1")
    assert "@{u}" in phase1
    assert '"origin/$BRANCH"' in phase1


@pytest.mark.parametrize("name", RANGE_SKILLS)
def test_ranges_come_from_fetched_origin_base(name):
    text = skill_text(name)
    assert "git fetch origin" in text, name
    # local `dev..HEAD` / `<base>..HEAD` picks up commits already merged
    # when the local base is stale (worktrees).
    assert not re.search(r"(?<![./\w])(dev|<base>|\$BASE)\.\.HEAD", text), name
    assert re.search(r"origin/(dev|<base>|\$BASE)\.\.\.HEAD", text), name


@pytest.mark.parametrize("name", RANGE_SKILLS)
def test_three_dot_git_log_is_right_only(name):
    """``git log A...B`` is a symmetric difference; it must be --right-only."""
    for line in skill_text(name).splitlines():
        if re.search(r"git log\b.*\.\.\.HEAD", line):
            assert "--right-only" in line, f"{name}: {line}"


@pytest.mark.parametrize("name", ["create-pr", "watch-pr"])
def test_cancel_bucket_is_not_green(name):
    text = skill_text(name)
    assert re.search(r"cancel\w*\s*(=|==)\s*0", text), name
    assert re.search(r"cancel\w*\s*≥\s*1", text), name


@pytest.mark.parametrize("name", CI_SKILLS)
def test_rerun_waits_for_completed_run(name):
    text = skill_text(name)
    assert "--json status" in text, name
    assert "completed" in text, name
    assert re.search(r"gh run rerun \S+ --failed", text), name
    assert "actions/runs/" in text and "/rerun-failed-jobs" in text, name
    assert "runner_name" in text, name


@pytest.mark.parametrize("name", ["create-pr", "reply-review", "watch-pr"])
def test_safe_stale_is_limited_to_copilot_style(name):
    text = skill_text(name)
    assert "REVIEW-stale" in text, name
    definitions = [line for line in text.splitlines() if "**SAFE-stale**" in line]
    assert definitions, name
    for line in definitions:
        assert "Copilot" in line and "style" in line, f"{name}: {line}"


def test_check_loanword_reads_checks_by_display_name():
    text = skill_text("check-loanword")
    assert "gh workflow view" not in text
    assert "gh pr checks" in text and "--json name,bucket" in text
    assert "zh_en_loanword.json copies match Python source" in text


@pytest.mark.parametrize("name", SKILLS)
def test_rules_are_quoted_not_named_after_memory_files(name):
    assert not MEMORY_NAME_RE.search(skill_text(name)), name
