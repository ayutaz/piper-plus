"""Tests for scripts/regenerate_encode_training_layout.py (Issue #1066)."""

from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import regenerate_encode_training_layout as fixture  # noqa: E402


RUNTIMES = frozenset({"a", "b"})


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_the_fixture_is_up_to_date_and_read_by_every_runtime() -> None:
    assert fixture.main(["--check"]) == 0


def test_every_runtime_is_a_consumer_or_has_a_reason() -> None:
    listed = fixture.CONSUMER_TESTS.keys() | fixture.NO_ID_PATH.keys()
    assert listed == fixture.RUNTIMES


def test_the_fixture_covers_eight_languages_and_the_pad_edges() -> None:
    doc = fixture.build()
    languages = {case["language"] for case in doc["cases"]}
    assert {"ja", "zh", "en", "es", "fr", "pt", "ko", "sv"} <= languages
    for language in ("ko", "sv"):
        tokens = [
            t for case in doc["cases"] if case["language"] == language
            for t in case["tokens"]
        ]
        assert "?" in tokens and "," in tokens, language
    edge = next(c for c in doc["cases"] if c["name"] == "pause-runs-and-edges")
    # BOS, PAD, then the leading pause with no PAD of its own.
    assert edge["expected_ids"][:3] == [1, 0, 0]


def test_a_test_that_reads_the_fixture_passes(tmp_path: Path) -> None:
    _write(tmp_path, "a_test.go", 'load("encode_training_layout.json")')
    problems = fixture.consumer_problems(
        {"a": "a_test.go"}, {"b": "no ID path"}, RUNTIMES, tmp_path
    )
    assert problems == []


def test_a_runtime_in_neither_list_fails(tmp_path: Path) -> None:
    _write(tmp_path, "a_test.go", 'load("encode_training_layout.json")')
    problems = fixture.consumer_problems({"a": "a_test.go"}, {}, RUNTIMES, tmp_path)
    assert any(p.startswith("b:") for p in problems)


def test_a_listed_test_that_does_not_exist_fails(tmp_path: Path) -> None:
    problems = fixture.consumer_problems(
        {"a": "gone_test.go"}, {"b": "no ID path"}, RUNTIMES, tmp_path
    )
    assert any("gone_test.go" in p for p in problems)


def test_a_fixture_name_only_in_a_comment_fails(tmp_path: Path) -> None:
    _write(tmp_path, "a_test.go", '// encode_training_layout.json\nload("x.json")')
    problems = fixture.consumer_problems(
        {"a": "a_test.go"}, {"b": "no ID path"}, RUNTIMES, tmp_path
    )
    assert any("does not read" in p for p in problems)


def test_an_exception_needs_a_reason(tmp_path: Path) -> None:
    _write(tmp_path, "a_test.go", 'load("encode_training_layout.json")')
    problems = fixture.consumer_problems(
        {"a": "a_test.go"}, {"b": " "}, RUNTIMES, tmp_path
    )
    assert any("needs a reason" in p for p in problems)


def test_a_runtime_in_both_lists_fails(tmp_path: Path) -> None:
    _write(tmp_path, "a_test.go", 'load("encode_training_layout.json")')
    problems = fixture.consumer_problems(
        {"a": "a_test.go", "b": "a_test.go"}, {"b": "no ID path"}, RUNTIMES, tmp_path
    )
    assert any("in both" in p for p in problems)
