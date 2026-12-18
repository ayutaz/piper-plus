"""L4 golden comparison must fail on every case it cannot compare (#1076).

``tools/compare_g2p_golden.py`` used to compare only the cases present on
both sides and print a warning for the rest. When the job installed no
English / Chinese dependencies, every en / zh case failed to regenerate, fell
out of the comparison, and the job stayed green.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))

import compare_g2p_golden as compare  # noqa: E402


def _case(lang: str, text: str, phonemes: str) -> dict[str, str]:
    return {"language": lang, "input": text, "expected_phonemes": phonemes}


def _write(path: Path, cases: list[dict[str, str]], **extra: object) -> Path:
    path.write_text(
        json.dumps({"test_cases": cases, **extra}, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def _run(tmp_path: Path, committed, regen, **regen_extra) -> int:
    a = _write(tmp_path / "committed.json", committed)
    b = _write(tmp_path / "regen.json", regen, **regen_extra)
    sys_argv = sys.argv
    sys.argv = ["compare_g2p_golden.py", str(a), str(b)]
    try:
        return compare.main()
    finally:
        sys.argv = sys_argv


BASE = [
    _case("en", "hello", "h ə l oʊ"),
    _case("zh", "你好", "n i tone3"),
    _case("es", "hola", "o l a"),
]


def test_identical_goldens_pass(tmp_path: Path) -> None:
    assert _run(tmp_path, BASE, BASE) == 0


def test_drift_in_an_overlapping_case_fails(tmp_path: Path) -> None:
    regen = [*BASE[:2], _case("es", "hola", "o l ä")]
    assert _run(tmp_path, BASE, regen) == 1


def test_case_missing_from_regen_fails(tmp_path: Path, capsys) -> None:
    # The #1076 situation: en / zh failed to regenerate and dropped out.
    regen = [c for c in BASE if c["language"] == "es"]
    assert _run(tmp_path, BASE, regen) == 1
    err = capsys.readouterr().err
    assert "[en] 'hello'" in err
    assert "[zh] '你好'" in err


def test_case_missing_from_committed_fails(tmp_path: Path) -> None:
    # A regenerated case the committed golden lacks (Korean before #1246)
    # pins nothing for the runtimes.
    regen = [*BASE, _case("ko", "안녕", "a n n j ʌ ŋ")]
    assert _run(tmp_path, BASE, regen) == 1


def test_failed_cases_in_regen_fail(tmp_path: Path) -> None:
    failed = [{"language": "en", "input": "x", "error": "ImportError: nltk"}]
    assert _run(tmp_path, BASE, BASE, failed_cases=failed) == 1


def test_duplicate_input_is_compared_per_occurrence(tmp_path: Path) -> None:
    # phoneme_test_cases.json lists ('fr', 'français') twice. A dict keyed by
    # (language, input) kept only the last one, so drift in the first copy
    # went unseen.
    committed = [*BASE, _case("fr", "français", "a"), _case("fr", "français", "a")]
    regen = [*BASE, _case("fr", "français", "b"), _case("fr", "français", "a")]
    assert _run(tmp_path, committed, regen) == 1


@pytest.mark.parametrize("drop", [0, 1])
def test_dropping_one_duplicate_fails(tmp_path: Path, drop: int) -> None:
    dup = [_case("fr", "français", "a"), _case("fr", "français", "a")]
    regen_dup = [c for i, c in enumerate(dup) if i != drop]
    assert _run(tmp_path, [*BASE, *dup], [*BASE, *regen_dup]) == 1
