"""Tests for the changelog.d/ fragment flow.

``scripts/check_changelog_fragments.py`` validates the fragments and fails a
pull request whose ``CHANGELOG.md`` ``[Unreleased]`` grew;
``scripts/build_changelog.py`` folds the fragments in at release time; and
``scripts/promote_changelog.py`` refuses to promote while fragments are left.
All PRs appending to one ``[Unreleased]`` section made every
``Merge origin/dev`` conflict on GitHub, which ignores ``merge=union``.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts"


def _load(name: str, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def frag(monkeypatch):
    return _load("check_changelog_fragments", monkeypatch)


@pytest.fixture
def build(monkeypatch, frag):
    return _load("build_changelog", monkeypatch)


CHANGELOG = """# Changelog

## [Unreleased]

### Breaking

- old breaking (#1).

### Added

- old added (#2).
  continued.

### Fixed

- old fixed (#3).

## [2.1.0] - 2026-11-13

### Added

- released.
"""


def _write(directory: Path, files: dict[str, str]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (directory / name).write_text(body, encoding="utf-8")
    return directory


# ----------------------------------------------------------------- validation


def test_the_committed_fragments_pass(frag):
    assert frag.main([]) == 0


def test_a_well_formed_fragment_loads(frag, tmp_path):
    d = _write(tmp_path / "changelog.d", {"12.fixed.md": "- a fix.\n  more.\n\n- another.\n", "README.md": "# x\n"})
    fragments, errors = frag.load_fragments(d)
    assert errors == []
    assert [(f.name, f.category, f.heading) for f in fragments] == [("12", "fixed", "Fixed")]
    assert fragments[0].body == "- a fix.\n  more.\n\n- another."


@pytest.mark.parametrize(
    ("name", "body", "needle"),
    [
        ("12.fix.md", "- x\n", "unknown category 'fix'"),
        ("12.md", "- x\n", "name must be"),
        ("12.fixed.txt", "- x\n", "name must be"),
        ("a.b.fixed.md", "- x\n", "name must be"),
        ("12.fixed.md", "\n\n", "is empty"),
        ("12.fixed.md", "text without bullet\n", "must start with"),
        ("12.fixed.md", "- x\n### Fixed\n", "headings are not allowed"),
        ("12.fixed.md", "- x\nunindented continuation\n", "expected a '- ' bullet"),
    ],
)
def test_a_malformed_fragment_is_reported(frag, tmp_path, name, body, needle):
    d = _write(tmp_path / "changelog.d", {name: body})
    fragments, errors = frag.load_fragments(d)
    assert fragments == []
    assert any(needle in e for e in errors), errors


def test_main_fails_on_a_malformed_fragment(frag, tmp_path, monkeypatch):
    d = _write(tmp_path / "changelog.d", {"12.fix.md": "- x\n"})
    monkeypatch.setattr(frag, "FRAGMENT_DIR", d)
    assert frag.main([]) == 1


def test_a_fragment_link_resolves_from_the_repository_root(frag, tmp_path):
    (tmp_path / "docs" / "ci").mkdir(parents=True)
    (tmp_path / "docs" / "ci" / "matrix.md").write_text("# m\n", encoding="utf-8")
    d = _write(
        tmp_path / "changelog.d",
        {
            "12.changed.md": "- see [the matrix](docs/ci/matrix.md#pr), "
            "[#12](https://example.invalid/12) and [here](#top).\n"
        },
    )
    fragments, errors = frag.load_fragments(d)
    assert errors == [] and len(fragments) == 1


def test_a_fragment_link_written_from_changelog_d_is_reported(frag, tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("# a\n", encoding="utf-8")
    d = _write(tmp_path / "changelog.d", {"12.fixed.md": "- see [a](../docs/a.md) and [b](docs/missing.md).\n"})
    _, errors = frag.load_fragments(d)
    assert len(errors) == 2
    assert all("does not exist from the repository root" in e for e in errors)


def test_fragments_sort_by_category_then_pr_number_then_name(frag, tmp_path):
    d = _write(
        tmp_path / "changelog.d",
        {
            "zeta.added.md": "- z\n",
            "100.added.md": "- 100\n",
            "9.added.md": "- 9\n",
            "alpha.added.md": "- a\n",
            "5.fixed.md": "- f\n",
            "7.breaking.md": "- b\n",
        },
    )
    fragments, _ = frag.load_fragments(d)
    assert [f.path.name for f in fragments] == [
        "7.breaking.md",
        "9.added.md",
        "100.added.md",
        "alpha.added.md",
        "zeta.added.md",
        "5.fixed.md",
    ]


# ---------------------------------------------------------- [Unreleased] growth


def test_unreleased_bullets_counts_only_top_level_bullets(frag):
    assert frag.unreleased_bullets(CHANGELOG) == [
        "- old breaking (#1).",
        "- old added (#2).",
        "- old fixed (#3).",
    ]


def test_a_new_unreleased_bullet_is_growth(frag):
    grown = CHANGELOG.replace("- old fixed (#3).", "- old fixed (#3).\n- new entry (#4).")
    assert frag.unreleased_growth(CHANGELOG, grown) == ["- new entry (#4)."]


def test_editing_or_removing_a_bullet_is_not_growth(frag):
    edited = CHANGELOG.replace("- old added (#2).", "- old added, reworded (#2).")
    removed = CHANGELOG.replace("- old fixed (#3).\n", "")
    assert frag.unreleased_growth(CHANGELOG, edited) == []
    assert frag.unreleased_growth(CHANGELOG, removed) == []


def test_a_bullet_in_a_released_section_is_not_growth(frag):
    grown = CHANGELOG.replace("- released.", "- released.\n- backfilled note.")
    assert frag.unreleased_growth(CHANGELOG, grown) == []


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def repo(frag, tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "CHANGELOG.md").write_text(CHANGELOG, encoding="utf-8")
    _git(root, "add", "CHANGELOG.md")
    _git(root, "commit", "-q", "-m", "base")
    monkeypatch.setattr(frag, "REPO_ROOT", root)
    monkeypatch.setattr(frag, "CHANGELOG", root / "CHANGELOG.md")
    monkeypatch.setattr(frag, "FRAGMENT_DIR", root / "changelog.d")
    return root


def test_main_with_base_fails_when_unreleased_grew(frag, repo, capsys):
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "CHANGELOG.md").write_text(
        CHANGELOG.replace("- old fixed (#3).", "- old fixed (#3).\n- new entry (#4)."),
        encoding="utf-8",
    )
    assert frag.main(["--base", base]) == 1
    err = capsys.readouterr().err
    assert "changelog.d/" in err and "- new entry (#4)." in err


def test_main_with_base_passes_for_a_fragment(frag, repo):
    base = _git(repo, "rev-parse", "HEAD")
    _write(repo / "changelog.d", {"4.fixed.md": "- new entry (#4).\n"})
    assert frag.main(["--base", base]) == 0


def test_main_with_an_unreadable_base_exits_2(frag, repo):
    assert frag.main(["--base", "0" * 40]) == 2


def test_base_auto_skips_without_origin_dev(frag, repo, capsys):
    (repo / "CHANGELOG.md").write_text(CHANGELOG + "\n", encoding="utf-8")
    assert frag.main(["--base", "auto"]) == 0
    assert "skipped" in capsys.readouterr().out


def _merge_dev_in_progress(repo: Path, branch_entry: str | None = None) -> None:
    """dev gains a bullet after the branch point; the branch merges dev without committing."""
    _git(repo, "checkout", "-q", "-b", "feature")
    (repo / "notes.txt").write_text("feature\n", encoding="utf-8")
    _git(repo, "add", "notes.txt")
    _git(repo, "commit", "-q", "-m", "feature")
    _git(repo, "checkout", "-q", "-b", "devline", "HEAD~1")
    (repo / "CHANGELOG.md").write_text(
        CHANGELOG.replace("- old fixed (#3).", "- old fixed (#3).\n- merged on dev (#5)."),
        encoding="utf-8",
    )
    _git(repo, "commit", "-q", "-am", "dev entry")
    _git(repo, "update-ref", "refs/remotes/origin/dev", "HEAD")
    _git(repo, "checkout", "-q", "feature")
    _git(repo, "merge", "-q", "--no-commit", "--no-ff", "origin/dev")
    if branch_entry is not None:
        text = (repo / "CHANGELOG.md").read_text(encoding="utf-8")
        (repo / "CHANGELOG.md").write_text(
            text.replace("- merged on dev (#5).", f"- merged on dev (#5).\n{branch_entry}"),
            encoding="utf-8",
        )


def test_base_auto_during_a_dev_merge_ignores_entries_that_came_from_dev(frag, repo):
    # The pre-commit hook runs before the merge commit exists, so HEAD is still
    # the branch tip: the merge-base of HEAD alone is the old branch point and
    # every bullet dev gained since then looked like this branch's growth.
    _merge_dev_in_progress(repo)
    assert frag.main(["--base", "auto"]) == 0


def test_base_auto_during_a_dev_merge_still_catches_a_bullet_the_branch_adds(frag, repo, capsys):
    _merge_dev_in_progress(repo, branch_entry="- added by the branch (#6).")
    assert frag.main(["--base", "auto"]) == 1
    err = capsys.readouterr().err
    assert "- added by the branch (#6)." in err and "merged on dev (#5)" not in err


# ------------------------------------------------------------------- collect


def test_merge_appends_to_existing_sections_and_creates_missing_ones(frag, build, tmp_path):
    d = _write(
        tmp_path / "changelog.d",
        {
            "10.added.md": "- new added (#10).\n  continued.\n",
            "11.fixed.md": "- new fixed (#11).\n",
            "12.changed.md": "- new changed (#12).\n",
            "13.security.md": "- new security (#13).\n",
        },
    )
    fragments, errors = frag.load_fragments(d)
    assert errors == []
    merged = build.merge(CHANGELOG, fragments)
    unreleased = merged.split("## [2.1.0]")[0]
    assert unreleased == (
        "# Changelog\n\n## [Unreleased]\n\n"
        "### Breaking\n\n- old breaking (#1).\n\n"
        "### Added\n\n- old added (#2).\n  continued.\n- new added (#10).\n  continued.\n\n"
        "### Changed\n\n- new changed (#12).\n\n"
        "### Fixed\n\n- old fixed (#3).\n- new fixed (#11).\n\n"
        "### Security\n\n- new security (#13).\n\n"
    )
    # The released sections are untouched.
    assert merged.split("## [2.1.0]")[1] == CHANGELOG.split("## [2.1.0]")[1]


def test_merge_into_an_empty_unreleased(frag, build, tmp_path):
    text = "# Changelog\n\n## [Unreleased]\n\n## [2.1.0] - 2026-11-13\n\n- x.\n"
    d = _write(tmp_path / "changelog.d", {"1.breaking.md": "- b.\n", "2.fixed.md": "- f.\n"})
    fragments, _ = frag.load_fragments(d)
    merged = build.merge(text, fragments)
    assert merged == (
        "# Changelog\n\n## [Unreleased]\n\n### Breaking\n\n- b.\n\n### Fixed\n\n- f.\n\n"
        "## [2.1.0] - 2026-11-13\n\n- x.\n"
    )


def test_merged_changelog_passes_the_format_and_fragment_gates(frag, build, tmp_path, monkeypatch):
    fmt = _load("check_changelog_format", monkeypatch)
    d = _write(tmp_path / "changelog.d", {"10.deprecated.md": "- dep (#10).\n", "11.removed.md": "- rm (#11).\n"})
    fragments, _ = frag.load_fragments(d)
    out = tmp_path / "CHANGELOG.md"
    out.write_text(build.merge(CHANGELOG, fragments), encoding="utf-8")
    errors, warnings = fmt.check(out)
    assert errors == [] and warnings == []
    sections = [line for line in out.read_text(encoding="utf-8").split("## [2.1.0]")[0].splitlines() if line.startswith("### ")]
    assert sections == ["### Breaking", "### Added", "### Deprecated", "### Removed", "### Fixed"]


def test_collect_writes_and_deletes_the_fragments(frag, build, tmp_path, monkeypatch):
    log = tmp_path / "CHANGELOG.md"
    log.write_text(CHANGELOG, encoding="utf-8")
    d = _write(tmp_path / "changelog.d", {"10.fixed.md": "- new fixed (#10).\n", "README.md": "# keep\n"})
    monkeypatch.setattr(build, "CHANGELOG", log)
    monkeypatch.setattr(build, "FRAGMENT_DIR", d)
    assert build.main(["collect", "--dry-run"]) == 0
    assert log.read_text(encoding="utf-8") == CHANGELOG
    assert build.main(["collect"]) == 0
    assert "- old fixed (#3).\n- new fixed (#10).\n" in log.read_text(encoding="utf-8")
    assert sorted(p.name for p in d.iterdir()) == ["README.md"]


def test_collect_refuses_malformed_fragments(build, tmp_path, monkeypatch):
    log = tmp_path / "CHANGELOG.md"
    log.write_text(CHANGELOG, encoding="utf-8")
    d = _write(tmp_path / "changelog.d", {"10.fix.md": "- x\n"})
    monkeypatch.setattr(build, "CHANGELOG", log)
    monkeypatch.setattr(build, "FRAGMENT_DIR", d)
    assert build.main(["collect"]) == 1
    assert log.read_text(encoding="utf-8") == CHANGELOG
    assert (d / "10.fix.md").exists()


def test_promote_refuses_while_fragments_are_left(tmp_path, monkeypatch):
    promote = _load("promote_changelog", monkeypatch)
    log = tmp_path / "CHANGELOG.md"
    log.write_text(CHANGELOG, encoding="utf-8")
    d = _write(tmp_path / "changelog.d", {"10.fixed.md": "- x\n", "README.md": "# keep\n"})
    monkeypatch.setattr(promote, "CHANGELOG", log)
    monkeypatch.setattr(promote, "FRAGMENT_DIR", d)
    monkeypatch.setattr(sys, "argv", ["promote_changelog.py", "--version", "2.2.0", "--date", "2026-12-25"])
    assert promote.main() == 1
    assert log.read_text(encoding="utf-8") == CHANGELOG
    (d / "10.fixed.md").unlink()
    assert promote.main() == 0
    assert "## [2.2.0] - 2026-12-25" in log.read_text(encoding="utf-8")
