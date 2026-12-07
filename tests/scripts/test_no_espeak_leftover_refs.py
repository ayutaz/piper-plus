"""Regression tests: leftover eSpeak NG references stay removed (#993 Task 6).

piper-plus does not depend on eSpeak NG at build or run time. These files
used to carry code and comments for an eSpeak path that no longer exists:

* ``scripts/test_japanese_tts.py`` exported ``ESPEAK_DATA_PATH`` when a
  ``share/espeak-ng-data`` directory sat next to the binary.
* ``huggingface-space/app_imports.py`` probed for ``espeak_phonemizer``
  and set an ``ESPEAK_AVAILABLE`` flag that nothing read.
* ``test/configs/multilingual_test_config.json`` described upstream
  ``rhasspy/piper-voices`` models with ``"phonemizer": "espeak"`` and no
  code loaded it.
* Several comments and docstrings described an eSpeak fallback that the
  code does not have.

Compatibility keys (``"espeak"`` in model configs), past CHANGELOG
entries, licence notes and tests that assert eSpeak is absent are out of
scope and intentionally not checked here.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

ESPEAK_WORD = re.compile(r"espeak", re.IGNORECASE)

# Files that must not mention eSpeak at all.
FILES_WITHOUT_ESPEAK = [
    "scripts/test_japanese_tts.py",
    "huggingface-space/app_imports.py",
    "huggingface-space/requirements.txt",
    "scripts/benchmark_streaming_comparison.py",
    "src/python_run/tests/test_config_fallback.py",
    ".claude/skills/run-tests/SKILL.md",
]


@pytest.mark.parametrize("rel_path", FILES_WITHOUT_ESPEAK)
def test_file_has_no_espeak_reference(rel_path: str) -> None:
    path = REPO_ROOT / rel_path
    assert path.is_file(), f"{rel_path} is missing; update this test if it moved"
    hits = [
        f"{rel_path}:{lineno}: {line.strip()}"
        for lineno, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        )
        if ESPEAK_WORD.search(line)
    ]
    assert not hits, "leftover eSpeak references:\n" + "\n".join(hits)


def test_japanese_tts_script_does_not_set_espeak_data_path() -> None:
    text = (REPO_ROOT / "scripts/test_japanese_tts.py").read_text(encoding="utf-8")
    assert "ESPEAK_DATA_PATH" not in text
    assert "espeak-ng-data" not in text


def test_hf_space_does_not_probe_espeak_phonemizer() -> None:
    text = (REPO_ROOT / "huggingface-space/app_imports.py").read_text(
        encoding="utf-8"
    )
    assert "espeak_phonemizer" not in text
    assert "ESPEAK_AVAILABLE" not in text


def test_test_configs_do_not_select_espeak_phonemizer() -> None:
    configs = REPO_ROOT / "test" / "configs"
    offenders = [
        str(path.relative_to(REPO_ROOT))
        for path in sorted(configs.rglob("*.json"))
        if re.search(r'"phonemizer"\s*:\s*"espeak"', path.read_text(encoding="utf-8"))
    ] if configs.is_dir() else []
    assert not offenders, f'configs still select "phonemizer": "espeak": {offenders}'


def test_test_readme_lists_only_existing_configs() -> None:
    """test/README.md must not describe config files that are not in the tree."""
    text = (REPO_ROOT / "test" / "README.md").read_text(encoding="utf-8")
    missing = [
        name
        for name in re.findall(r"`([\w.\-]+_config\.json)`", text)
        if not (REPO_ROOT / "test" / "configs" / name).is_file()
    ]
    assert not missing, f"test/README.md lists missing config files: {missing}"
