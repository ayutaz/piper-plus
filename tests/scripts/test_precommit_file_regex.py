"""Regression tests for per-alternative pre-commit path coverage."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import check_precommit_file_regex as gate  # noqa: E402


@pytest.fixture(autouse=True)
def _empty_allowlists(monkeypatch):
    # The real allowlists name hooks of the real config; against the small
    # configs below they would all be stale, so every test starts empty.
    monkeypatch.setattr(gate, "ALLOW_ZERO_MATCH", set())
    monkeypatch.setattr(gate, "ALLOW_ZERO_ALTERNATIVE", {})


def _run(tmp_path, monkeypatch, hooks: list[tuple[str, str]], tracked: list[str]):
    """Write a config with ``(hook_id, files_yaml)`` hooks and run the gate.

    ``files_yaml`` is the text after ``files:`` — either a one-line regex or
    ``|`` followed by an indented block.
    """
    lines = ["repos:", "  - repo: local", "    hooks:"]
    for hook_id, files_yaml in hooks:
        lines.append(f"      - id: {hook_id}")
        lines.append("        entry: python scripts/check_example.py")
        lines.append(f"        files: {files_yaml}")
        lines.append("        language: system")
    config = tmp_path / ".pre-commit-config.yaml"
    config.write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(gate, "CONFIG_PATH", config)
    monkeypatch.setattr(gate, "list_tracked_files", lambda: list(tracked))
    return gate.main()


def test_unmatched_alternative_is_reported(tmp_path, monkeypatch, capsys) -> None:
    rc = _run(
        tmp_path,
        monkeypatch,
        [("example", r"^(src/existing\.py|src/missing\.py)$")],
        ["src/existing.py"],
    )
    assert rc == 1
    assert "src/missing" in capsys.readouterr().err


def test_typo_inside_nested_group_is_reported(tmp_path, monkeypatch, capsys) -> None:
    rc = _run(
        tmp_path,
        monkeypatch,
        [
            (
                "example",
                r"^(docs/x\.toml|src/python_run/piper_plus/(voice|http_server|webui|vocie)\.py)$",
            )
        ],
        [
            "docs/x.toml",
            "src/python_run/piper_plus/voice.py",
            "src/python_run/piper_plus/http_server.py",
            "src/python_run/piper_plus/webui.py",
        ],
    )
    err = capsys.readouterr().err
    assert rc == 1
    assert "vocie" in err
    assert err.count("matches ZERO") == 1


def test_typo_two_levels_deep_is_reported(tmp_path, monkeypatch, capsys) -> None:
    rc = _run(
        tmp_path,
        monkeypatch,
        [("example", r"^src/(a/(x|typo)|b)\.py$")],
        ["src/a/x.py", "src/b.py"],
    )
    err = capsys.readouterr().err
    assert rc == 1
    assert "typo" in err
    assert err.count("matches ZERO") == 1


def test_typo_inside_optional_group_is_reported(tmp_path, monkeypatch, capsys) -> None:
    # `(_(DE|XX))?` lets the variant for XX still match README.md through the
    # skipped optional group; the branch itself must take part in a match.
    rc = _run(
        tmp_path,
        monkeypatch,
        [("example", r"^README(_(DE|XX))?\.md$")],
        ["README.md", "README_DE.md"],
    )
    err = capsys.readouterr().err
    assert rc == 1
    assert "XX" in err
    assert err.count("matches ZERO") == 1


def test_typo_inside_verbose_block_is_reported(tmp_path, monkeypatch, capsys) -> None:
    block = (
        "|\n"
        "          (?x)^src/(\n"
        "            a/(x | typo)   # comment with a | bar and a (paren\n"
        "            | b            # second branch\n"
        "          )\\.py$"
    )
    rc = _run(tmp_path, monkeypatch, [("example", block)], ["src/a/x.py", "src/b.py"])
    err = capsys.readouterr().err
    assert rc == 1
    assert "typo" in err
    assert err.count("matches ZERO") == 1


def test_non_path_alternations_are_not_reported(tmp_path, monkeypatch, capsys) -> None:
    rc = _run(
        tmp_path,
        monkeypatch,
        [
            # `^` has no root CMakeLists.txt to match: boundary-only branch.
            ("anchor-only", r"(?:^|/)CMakeLists\.txt$"),
            ("anchor-only-capturing", r"(^|/)(pyproject\.toml|uv\.lock)$"),
            # `dist` / `lib/` never match, but they sit inside lookarounds.
            ("lookahead", r"^(?!(build|dist)/)src/.*\.py$"),
            ("lookbehind", r"(?<=src/|lib/)a\.py$"),
            # `|` inside a character class and an escaped `\|` are literals.
            ("char-class", r"^src/[a|b]\.py$"),
            ("escaped-bar", r"^src/a\|b\.py$"),
            ("class-with-bracket", r"^src/[]|x]y\.py$"),
        ],
        [
            "src/CMakeLists.txt",
            "src/pyproject.toml",
            "uv.lock",
            "build/x.py",
            "src/a.py",
            "src/a|b.py",
            "src/]y.py",
        ],
    )
    assert capsys.readouterr().err == ""
    assert rc == 0


def test_dead_outer_branch_is_reported_once(tmp_path, monkeypatch, capsys) -> None:
    rc = _run(
        tmp_path,
        monkeypatch,
        [("example", r"^(src/a\.py|lib/(x|y)\.py)$")],
        ["src/a.py"],
    )
    err = capsys.readouterr().err
    assert rc == 1
    assert err.count("matches ZERO") == 1
    assert r"lib/(x|y)\.py" in err


def test_allow_zero_match_hook_still_checks_branches(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(gate, "ALLOW_ZERO_MATCH", {"example"})
    rc = _run(
        tmp_path,
        monkeypatch,
        [("example", r"^(src/existing\.py|src/missing\.py)$")],
        ["src/existing.py"],
    )
    assert rc == 1
    assert "src/missing" in capsys.readouterr().err


def test_allow_zero_match_hook_with_no_match_passes(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(gate, "ALLOW_ZERO_MATCH", {"example"})
    rc = _run(
        tmp_path,
        monkeypatch,
        [("example", r"^(src/a\.py|src/b\.py)$")],
        ["other.py"],
    )
    assert capsys.readouterr().err == ""
    assert rc == 0


def test_legacy_top_level_allowlist_key_still_works(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(
        gate,
        "ALLOW_ZERO_ALTERNATIVE",
        {
            "example": {r"^src/missing\.py$": "absent on purpose"},
            "grouped": {
                r"^android/(piper-plus|piper-plus-g2p)/gradle\.lockfile$": "soft"
            },
        },
    )
    rc = _run(
        tmp_path,
        monkeypatch,
        [
            ("example", r"^(src/existing\.py|src/missing\.py)$"),
            (
                "grouped",
                r"^(uv\.lock|android/(piper-plus|piper-plus-g2p)/gradle\.lockfile)$",
            ),
        ],
        ["src/existing.py", "uv.lock"],
    )
    assert capsys.readouterr().err == ""
    assert rc == 0


def test_nested_branch_allowlist_key_is_branch_text(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(
        gate, "ALLOW_ZERO_ALTERNATIVE", {"example": {"typo": "absent on purpose"}}
    )
    rc = _run(
        tmp_path,
        monkeypatch,
        [("example", r"^src/(a/(x|typo)|b)\.py$")],
        ["src/a/x.py", "src/b.py"],
    )
    assert capsys.readouterr().err == ""
    assert rc == 0


@pytest.mark.parametrize(
    ("allowlist", "hook_id"),
    [
        # the branch matches a tracked file now
        ({"example": {r"^src/existing\.py$": "was absent"}}, "example"),
        # the branch is gone from the hook
        ({"example": {r"^src/gone\.py$": "was absent"}}, "example"),
        # the hook is gone from the config
        ({"removed-hook": {r"^src/x\.py$": "was absent"}}, "removed-hook"),
    ],
)
def test_stale_allow_zero_alternative_fails(
    tmp_path, monkeypatch, capsys, allowlist, hook_id
) -> None:
    monkeypatch.setattr(gate, "ALLOW_ZERO_ALTERNATIVE", allowlist)
    rc = _run(
        tmp_path,
        monkeypatch,
        [("example", r"^(src/existing\.py|src/other\.py)$")],
        ["src/existing.py", "src/other.py"],
    )
    err = capsys.readouterr().err
    assert rc == 1
    assert "stale" in err
    assert hook_id in err


@pytest.mark.parametrize("hook_id", ["example", "removed-hook"])
def test_stale_allow_zero_match_fails(tmp_path, monkeypatch, capsys, hook_id) -> None:
    monkeypatch.setattr(gate, "ALLOW_ZERO_MATCH", {hook_id})
    rc = _run(
        tmp_path,
        monkeypatch,
        [("example", r"^(src/existing\.py|src/other\.py)$")],
        ["src/existing.py", "src/other.py"],
    )
    err = capsys.readouterr().err
    assert rc == 1
    assert "stale" in err
    assert hook_id in err
