"""Tests for the split-case consumer check in check_text_splitter_contract.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import check_text_splitter_contract as gate  # noqa: E402


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _contract(*tests: str) -> dict:
    return {"consumers": {"split_case_tests": list(tests)}}


READS_SPLIT_CASES = 'def test_split():\n    load("tests/fixtures/text_splitter/contract.json")["split_cases"]\n'


def test_a_test_that_reads_split_cases_passes(tmp_path: Path) -> None:
    _write(tmp_path, "a_test.py", READS_SPLIT_CASES)
    assert gate.consumer_problems(_contract("a_test.py"), tmp_path, runtimes={}) == []


def test_an_empty_consumer_list_fails(tmp_path: Path) -> None:
    assert gate.consumer_problems(_contract(), tmp_path) != []


def test_a_missing_consumer_section_fails(tmp_path: Path) -> None:
    assert gate.consumer_problems({}, tmp_path) != []


def test_a_listed_test_that_does_not_exist_fails(tmp_path: Path) -> None:
    problems = gate.consumer_problems(_contract("gone_test.py"), tmp_path)
    assert any("gone_test.py" in p for p in problems)


@pytest.mark.parametrize(
    "text",
    [
        # Reads the fixture but not the split cases.
        'def test_x():\n    load("tests/fixtures/text_splitter/contract.json")["canonical"]\n',
        # Mentions split_cases but not the fixture.
        "def test_x():\n    cases = split_cases()\n",
    ],
)
def test_a_test_that_stops_reading_split_cases_fails(tmp_path: Path, text: str) -> None:
    _write(tmp_path, "a_test.py", text)
    problems = gate.consumer_problems(_contract("a_test.py"), tmp_path, runtimes={})
    assert any("a_test.py" in p for p in problems)


def test_the_repository_contract_lists_every_runtime() -> None:
    contract = gate.load_contract()
    tests = contract["consumers"]["split_case_tests"]
    # Python has both the canonical implementation test and the public API
    # consumer test. Keep the runtime ownership exact so adding a second
    # consumer cannot hide replacement/removal of another runtime.
    expected = {
        "python": {
            "src/python_run/tests/test_piper_plus_api.py",
            "src/python_run/tests/test_text_splitter_contract.py",
        },
        "rust": {"src/rust/piper-core/tests/test_text_splitter_contract.rs"},
        "go": {"src/go/piperplus/text_splitter_contract_test.go"},
        "csharp": {"src/csharp/PiperPlus.Core.Tests/TextSplitterContractTests.cs"},
        "cpp": {"src/cpp/tests/test_text_splitter_contract.cpp"},
        "wasm": {"src/wasm/openjtalk-web/test/js/test-streaming-pipeline.js"},
    }
    actual = {
        "python": {path for path in tests if path.startswith("src/python_run/")},
        "rust": {path for path in tests if path.startswith("src/rust/")},
        "go": {path for path in tests if path.startswith("src/go/")},
        "csharp": {path for path in tests if path.startswith("src/csharp/")},
        "cpp": {path for path in tests if path.startswith("src/cpp/")},
        "wasm": {path for path in tests if path.startswith("src/wasm/")},
    }
    assert actual == expected
    assert gate.consumer_problems(contract) == []


# ---- Issue #1055: prose must not satisfy the consumer check ----------------


def _go_header_only() -> str:
    """The real Go consumer cut down to its header comment: no func Test."""
    real = (REPO_ROOT / "src/go/piperplus/text_splitter_contract_test.go").read_text(
        encoding="utf-8"
    )
    header = real.split("\nimport (", 1)[0]
    assert "func Test" not in header
    return header + "\n"


def test_a_go_consumer_cut_to_its_header_comment_fails(tmp_path: Path) -> None:
    rel = "src/go/piperplus/text_splitter_contract_test.go"
    _write(tmp_path, rel, _go_header_only())
    problems = gate.consumer_problems(_contract(rel), tmp_path, runtimes={})
    assert any(rel in p for p in problems), problems


@pytest.mark.parametrize(
    ("rel", "text"),
    [
        # The fixture path and split_cases only in comments.
        (
            "a_test.go",
            "package x\n\n// Loads tests/fixtures/text_splitter/contract.json split_cases\n"
            'func TestX(t *testing.T) { t.Log("ok") }\n',
        ),
        # Only in a docstring and a log message.
        (
            "test_a.py",
            '"""Reads tests/fixtures/text_splitter/contract.json["split_cases"]."""\n\n'
            "def test_x():\n"
            '    print("checked split_cases from text_splitter/contract.json")\n',
        ),
    ],
)
def test_a_consumer_that_names_the_fixture_only_in_prose_fails(
    tmp_path: Path, rel: str, text: str
) -> None:
    _write(tmp_path, rel, text)
    problems = gate.consumer_problems(_contract(rel), tmp_path, runtimes={})
    assert any(rel in p for p in problems), problems


def test_a_consumer_list_cut_to_one_runtime_fails() -> None:
    contract = gate.load_contract()
    first = contract["consumers"]["split_case_tests"][0]
    problems = gate.consumer_problems({"consumers": {"split_case_tests": [first]}})
    for runtime in ("rust", "go", "csharp", "cpp", "wasm"):
        assert any(runtime in p and "no consumer" in p for p in problems), (
            runtime,
            problems,
        )
