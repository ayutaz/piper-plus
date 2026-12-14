"""The PR metadata commitlint step lints only the commits the pull request adds.

``wagoid/commitlint-github-action`` linted the GitHub API commit list of the
pull request, which starts at the ``base.sha`` stored when the pull request was
opened. After the branch merged a newer ``dev``, that list also held ``dev``'s
own commits, including the intentional ``[no dev image publish] ...`` ones,
and the step failed on commits the pull request did not add (#1036, #1160,
#1169, #1179). ``scripts/commitlint_pr_range.py`` lints
``merge-base(current base, head)..head`` without merge commits instead.

The repositories here are built with git; commitlint is replaced by a
stand-in that accepts only Conventional Commits headers, so the tests need
neither node nor the network.
"""

from __future__ import annotations

import importlib.util
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "commitlint_pr_range.py"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "pr-metadata.yml"


def _load_module():
    spec = importlib.util.spec_from_file_location("commitlint_pr_range", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


MOD = _load_module()

# Stand-in for commitlint: the header (first line of stdin) must be
# "<type>(<scope>)?!?: <subject>" with a type from .commitlintrc.json.
FAKE_COMMITLINT = (
    f"{shlex.quote(sys.executable)} -c "
    + shlex.quote(
        "import re, sys\n"
        "header = sys.stdin.read().splitlines()[0]\n"
        "ok = re.match(r'^(feat|fix|chore|docs|test|ci|refactor|perf|build|style|revert)"
        r"(\([^)]+\))?!?: \S', header)"
        "\nsys.exit(0 if ok else 1)\n"
    )
)

NON_CONVENTIONAL_DEV = "[no dev image publish] ci: rebuild only"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        [
            "git",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.com",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _commit(repo: Path, message: str) -> str:
    _git(repo, "commit", "-q", "--allow-empty", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _subjects(repo: Path, shas: list[str]) -> list[str]:
    return [_git(repo, "log", "-1", "--format=%s", sha) for sha in shas]


@pytest.fixture
def repo(tmp_path: Path) -> dict[str, object]:
    """A PR branched from an old dev that later merged a newer dev.

    dev:  init ── [no dev image publish] ── feat: dev feature ── (later) [no dev image publish]
                  \\                                       \\
    pr:            fix: pr change ───────────── merge dev ── fix: after merge
    """
    _git(tmp_path, "init", "-q", "-b", "dev")
    old_base = _commit(tmp_path, "chore: init")
    _git(tmp_path, "checkout", "-q", "-b", "pr")
    _commit(tmp_path, "fix: pr change")
    _git(tmp_path, "checkout", "-q", "dev")
    _commit(tmp_path, NON_CONVENTIONAL_DEV)
    _commit(tmp_path, "feat: dev feature")
    _git(tmp_path, "checkout", "-q", "pr")
    _git(tmp_path, "merge", "-q", "--no-ff", "--no-edit", "dev")
    head = _commit(tmp_path, "fix: after merge")
    # dev keeps moving after the PR merged it.
    _git(tmp_path, "checkout", "-q", "dev")
    _commit(tmp_path, NON_CONVENTIONAL_DEV + " again")
    _git(tmp_path, "checkout", "-q", "pr")
    return {"path": tmp_path, "old_base": old_base, "head": head}


def _run(repo: Path, head: str, *extra: str) -> int:
    return MOD.main(
        [
            "--base",
            "dev",
            "--head",
            head,
            "--cwd",
            str(repo),
            "--commitlint",
            FAKE_COMMITLINT,
            *extra,
        ]
    )


class TestRange:
    def test_selects_only_commits_the_pr_adds(self, repo):
        path = repo["path"]
        commits = MOD.pr_commits("dev", repo["head"], cwd=str(path))
        assert _subjects(path, commits) == ["fix: pr change", "fix: after merge"]

    def test_stored_base_sha_range_would_include_dev_commits(self, repo):
        # The range GitHub's pulls/N/commits list is built from (stored
        # base.sha..head) holds dev's commits once dev is merged in; this is
        # the failure the merge-base range avoids.
        path = repo["path"]
        stale = _git(path, "rev-list", "--no-merges", f"{repo['old_base']}..{repo['head']}").split()
        assert NON_CONVENTIONAL_DEV in _subjects(path, stale)

    def test_merge_commits_are_excluded(self, repo):
        path = repo["path"]
        commits = MOD.pr_commits("dev", repo["head"], cwd=str(path))
        for sha in commits:
            parents = _git(path, "rev-list", "--parents", "-n", "1", sha).split()
            assert len(parents) == 2, f"{sha} is a merge commit"

    def test_list_mode_prints_the_selection(self, repo, capsys):
        assert _run(repo["path"], repo["head"], "--list") == 0
        printed = capsys.readouterr().out.split()
        assert printed == MOD.pr_commits("dev", repo["head"], cwd=str(repo["path"]))


class TestLint:
    def test_dev_commits_merged_into_the_pr_do_not_fail(self, repo):
        assert _run(repo["path"], repo["head"]) == 0

    def test_a_bad_commit_of_the_pr_still_fails(self, repo, capsys):
        path = repo["path"]
        head = _commit(path, "update stuff")
        assert _run(path, head) == 1
        out = capsys.readouterr().out
        assert "::error::commit" in out
        assert "update stuff" in out

    def test_a_bad_commit_before_the_dev_merge_still_fails(self, tmp_path):
        _git(tmp_path, "init", "-q", "-b", "dev")
        _commit(tmp_path, "chore: init")
        _git(tmp_path, "checkout", "-q", "-b", "pr")
        _commit(tmp_path, "WIP")
        _git(tmp_path, "checkout", "-q", "dev")
        _commit(tmp_path, NON_CONVENTIONAL_DEV)
        _git(tmp_path, "checkout", "-q", "pr")
        _git(tmp_path, "merge", "-q", "--no-ff", "--no-edit", "dev")
        head = _commit(tmp_path, "fix: after merge")
        assert _subjects(tmp_path, MOD.pr_commits("dev", head, cwd=str(tmp_path))) == [
            "WIP",
            "fix: after merge",
        ]
        assert _run(tmp_path, head) == 1

    def test_no_commits_passes(self, tmp_path):
        _git(tmp_path, "init", "-q", "-b", "dev")
        head = _commit(tmp_path, "chore: init")
        assert _run(tmp_path, head) == 0


class TestWorkflow:
    @pytest.fixture(scope="class")
    def step(self):
        data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
        steps = data["jobs"]["validate"]["steps"]
        matches = [s for s in steps if s.get("id") == "commitlint"]
        assert len(matches) == 1
        return matches[0]

    def test_step_runs_the_range_script(self, step):
        assert "uses" not in step, "the GitHub API commit list starts at the stale base.sha"
        run = step["run"]
        assert "scripts/commitlint_pr_range.py" in run
        assert '--base "origin/${BASE_REF}"' in run
        assert '--head "${HEAD_SHA}"' in run

    def test_step_fetches_the_current_base_branch(self, step):
        assert step["env"]["BASE_REF"] == "${{ github.event.pull_request.base.ref }}"
        assert step["env"]["HEAD_SHA"] == "${{ github.event.pull_request.head.sha }}"
        assert re.search(r"git fetch\b.*refs/heads/\$\{BASE_REF\}", step["run"])

    def test_step_keeps_running_after_other_failures(self, step):
        assert step["if"] == "${{ !cancelled() }}"

    def test_checkout_has_full_history(self):
        data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
        checkout = data["jobs"]["validate"]["steps"][0]
        assert checkout["uses"].startswith("actions/checkout@")
        assert checkout["with"]["fetch-depth"] == 0


class TestPins:
    def test_commitlint_packages_are_pinned_to_one_exact_version(self):
        packages = re.findall(r"--package=(@commitlint/[a-z-]+)@(\S+)", MOD.DEFAULT_COMMITLINT)
        assert {name for name, _ in packages} == {
            "@commitlint/cli",
            "@commitlint/config-conventional",
        }
        versions = {version for _, version in packages}
        assert versions == {MOD.COMMITLINT_VERSION}
        assert re.fullmatch(r"\d+\.\d+\.\d+", MOD.COMMITLINT_VERSION)

    def test_default_command_uses_the_repo_config(self):
        assert "--config .commitlintrc.json" in MOD.DEFAULT_COMMITLINT
