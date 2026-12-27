"""The pre-commit PUA hook and the sync-gates pua filter watch the same files.

``.pre-commit-config.yaml`` says the ``pua-cross-runtime-consistency`` hook's
``files:`` is a "Mirror of the pua filter in .github/workflows/sync-gates.yml",
but nothing compared them and they drifted: ``src/cpp/piper.cpp`` (whose
``knownTokens`` must match the PUA contract's raw aliases),
``scripts/check_config_phoneme_keys.py`` and the configs' generator were in the
filter only, so a commit that broke them passed the hook and failed in CI.

Both directions are checked on real paths:

* every entry of the filter (a glob is expanded to the tracked files it
  matches) is matched by the hook, unless ``SYNC_ONLY`` says why the hook does
  not need it;
* every tracked file the hook matches is in the filter.
"""

from __future__ import annotations

import re
import subprocess
from functools import cache
from pathlib import Path

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
PRECOMMIT = REPO_ROOT / ".pre-commit-config.yaml"
SYNC_GATES = REPO_ROOT / ".github" / "workflows" / "sync-gates.yml"
HOOK_ID = "pua-cross-runtime-consistency"

# Filter entries the commit hook does not watch, and why.
SYNC_ONLY = {
    ".github/workflows/sync-gates.yml": "the workflow itself",
    "scripts/test_sync_gates_meta.py": "run by the gate meta-test step, not by this hook",
    "scripts/regenerate_test_fixture.py": "checked by the pua-fixture-drift hook",
    "tests/scripts/test_check_config_phoneme_keys.py": "pytest, run by the tests/scripts workflow",
    "test/model_resolution_vectors.json": (
        "feeds check_config_phoneme_keys.py --distributed, which fetches from "
        "Hugging Face and is not run at commit time"
    ),
}


def _hook(config: dict, hook_id: str) -> dict:
    for repo in config["repos"]:
        for hook in repo.get("hooks", []):
            if hook.get("id") == hook_id:
                return hook
    raise AssertionError(f"hook not found: {hook_id}")


def _find_filter(node, name: str):
    """The list under the paths-filter key ``name`` inside sync-gates.yml.

    The filters are a YAML block string in the dorny/paths-filter step's
    ``with.filters``; parse that string and take ``name`` from it.
    """
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "filters" and isinstance(value, str):
                filters = yaml.safe_load(value)
                if isinstance(filters, dict) and name in filters:
                    return filters[name]
            found = _find_filter(value, name)
            if found is not None:
                return found
    elif isinstance(node, list):
        for item in node:
            found = _find_filter(item, name)
            if found is not None:
                return found
    return None


def _glob_regex(pattern: str) -> re.Pattern[str]:
    """A paths-filter (picomatch) glob as a regex over POSIX paths."""
    out = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out))


@cache
def _tracked() -> tuple[str, ...]:
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=REPO_ROOT, check=True, capture_output=True
    ).stdout.decode("utf-8")
    return tuple(filter(None, out.split("\0")))


def _hook_files(config: dict) -> re.Pattern[str]:
    pattern = _hook(config, HOOK_ID).get("files")
    assert pattern, f"{HOOK_ID} must declare files:"
    return re.compile(pattern)


def _sync_filter(workflow: dict) -> list[str]:
    entries = _find_filter(workflow, "pua")
    assert entries, "the pua paths-filter was not found in sync-gates.yml"
    return list(entries)


def _filter_paths(entries: list[str]) -> list[str]:
    """Literal entries as they are, globs expanded to the tracked files."""
    paths = []
    for entry in entries:
        if any(c in entry for c in "*?["):
            matched = [p for p in _tracked() if _glob_regex(entry).fullmatch(p)]
            assert matched, f"filter glob {entry!r} matches no tracked file"
            paths += matched
        else:
            paths.append(entry)
    return paths


def missing_from_hook(config: dict, workflow: dict) -> list[str]:
    files = _hook_files(config)
    return sorted(
        p
        for p in _filter_paths(_sync_filter(workflow))
        if p not in SYNC_ONLY and not files.search(p)
    )


def missing_from_filter(config: dict, workflow: dict) -> list[str]:
    files = _hook_files(config)
    globs = [_glob_regex(e) for e in _sync_filter(workflow)]
    return sorted(
        p
        for p in _tracked()
        if files.search(p) and not any(g.fullmatch(p) for g in globs)
    )


@pytest.fixture(scope="module")
def config() -> dict:
    return yaml.safe_load(PRECOMMIT.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def workflow() -> dict:
    return yaml.safe_load(SYNC_GATES.read_text(encoding="utf-8"))


def test_the_hook_watches_every_file_of_the_filter(config, workflow):
    assert missing_from_hook(config, workflow) == []


def test_the_filter_watches_every_file_of_the_hook(config, workflow):
    assert missing_from_filter(config, workflow) == []


def test_the_hook_watches_the_cpp_alias_table(config):
    assert _hook_files(config).search("src/cpp/piper.cpp")


def test_the_hook_runs_the_table_and_cpp_reader_checks(config):
    """The commit hook runs the table check and the C++ reader's alias and
    config checks (the --distributed fetch and the fixture regeneration stay in
    CI and in the pua-fixture-drift hook)."""
    entry = _hook(config, HOOK_ID)["entry"]
    assert "scripts/check_pua_consistency.py --check-version" in entry
    assert "scripts/check_config_phoneme_keys.py --repo --cpp-aliases" in entry


def test_sync_only_entries_are_still_in_the_filter(workflow):
    assert sorted(set(SYNC_ONLY) - set(_sync_filter(workflow))) == []


def test_a_path_dropped_from_the_hook_is_reported(config, workflow):
    hook = _hook(config, HOOK_ID)
    drifted = {
        "repos": [
            {
                "hooks": [
                    {
                        "id": HOOK_ID,
                        "files": hook["files"].replace(
                            r"|src/cpp/phoneme_parser\.cpp", ""
                        ),
                    }
                ]
            }
        ]
    }
    assert missing_from_hook(drifted, workflow) == ["src/cpp/phoneme_parser.cpp"]


def test_a_path_only_in_the_hook_is_reported(config, workflow):
    entries = [e for e in _sync_filter(workflow) if e != "src/go/phonemize/pua.go"]
    drifted = {
        "jobs": {
            "x": {"steps": [{"with": {"filters": yaml.safe_dump({"pua": entries})}}]}
        }
    }
    assert "src/go/phonemize/pua.go" in missing_from_filter(config, drifted)


@pytest.mark.parametrize(
    ("glob", "path", "expected"),
    [
        (
            "src/python/g2p/piper_plus_g2p/encode/**",
            "src/python/g2p/piper_plus_g2p/encode/a/b.py",
            True,
        ),
        ("data/dictionaries/**.json", "data/dictionaries/x.json", True),
        ("test/models/pinyin_*.json", "test/models/pinyin_single.json", True),
        ("test/models/pinyin_*.json", "test/models/sub/pinyin_single.json", False),
        (
            "tests/fixtures/phoneme_timing/**",
            "tests/fixtures/phoneme_timing_other/a",
            False,
        ),
    ],
)
def test_glob_regex(glob, path, expected):
    assert bool(_glob_regex(glob).fullmatch(path)) is expected
