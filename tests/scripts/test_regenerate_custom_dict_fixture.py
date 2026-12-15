"""Tests for scripts/regenerate_custom_dict_fixture.py (Issue #1085)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import regenerate_custom_dict_fixture as fixture  # noqa: E402


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_the_fixture_is_up_to_date() -> None:
    assert fixture.main(["--check"]) == 0


def test_a_test_that_reads_the_fixture_passes(tmp_path: Path) -> None:
    _write(tmp_path, "a_test.go", 'load("apply_cases.json")')
    assert fixture.consumer_problems(["a_test.go"], tmp_path) == []


def test_a_listed_test_that_does_not_exist_fails(tmp_path: Path) -> None:
    problems = fixture.consumer_problems(["gone_test.go"], tmp_path)
    assert any("gone_test.go" in p for p in problems)


def test_a_test_that_stops_reading_the_fixture_fails(tmp_path: Path) -> None:
    _write(tmp_path, "a_test.go", 'load("other_cases.json")')
    problems = fixture.consumer_problems(["a_test.go"], tmp_path)
    assert any("a_test.go" in p for p in problems)


def test_an_empty_consumer_list_fails(tmp_path: Path) -> None:
    assert fixture.consumer_problems([], tmp_path) != []


@pytest.mark.parametrize(
    "runtime_dir",
    ["src/python/", "src/rust/", "src/go/", "src/csharp/", "src/cpp/"],
)
def test_every_runtime_has_a_consumer(runtime_dir: str) -> None:
    assert any(t.startswith(runtime_dir) for t in fixture.CONSUMER_TESTS)


def test_an_order_dependent_case_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    # Two keys of the same length that overlap: which one wins depends on the
    # key order, which Go, Rust and C++ do not keep.
    case = (
        "order_dependent",
        "",
        [fixture._v1({"あい": "X", "いう": "Y"})],
        ["あいう"],
    )
    monkeypatch.setattr(fixture, "CASES", [case])
    with pytest.raises(ValueError, match="order"):
        fixture.build()


def test_tsv_lines_are_parsed_like_csharp() -> None:
    lines = ["# comment", "", "   ", "AI\tエーアイ", "no tab", "\tempty key", "a\tb\tc"]
    assert fixture._tsv_entries(lines) == [("AI", "エーアイ"), ("a", "b\tc")]
