"""Tests for scripts/build_cjk_punctuation_fixture.py and
scripts/check_cjk_punctuation_contract.py (Issue #823)."""

from __future__ import annotations

import sys
import textwrap
import tomllib
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_cjk_punctuation_fixture as fixture  # noqa: E402
import check_cjk_punctuation_contract as gate  # noqa: E402
import contract_consumers as cc  # noqa: E402


def _contract(**neutral_overrides) -> dict:
    contract = tomllib.loads(fixture.CONTRACT.read_text(encoding="utf-8"))
    contract["neutral"].update(neutral_overrides)
    return contract


def test_repository_fixture_is_up_to_date() -> None:
    assert fixture.main(["--check"]) == 0


@pytest.mark.parametrize(
    ("cp", "latin"),
    [
        (0xFF0C, ","),  # ， fullwidth ASCII
        (0xFF10, "0"),  # ０
        (0xFF5E, "~"),  # ～ (last fullwidth ASCII)
        (0x3001, ","),  # 、
        (0x3002, "."),  # 。
        (0xFF61, "."),  # ｡
        (0xFF64, ","),  # ､
        (0x300C, " "),  # 「
        (0x3000, " "),  # ideographic space
        (0xFF5F, " "),  # ｟ (past the fullwidth ASCII block)
        (0xFFE5, " "),  # ￥
    ],
)
def test_latin_replacement(cp: int, latin: str) -> None:
    assert fixture.latin_replacement(cp, _contract()) == latin


def test_fullwidth_latin_letters_are_never_neutral() -> None:
    codes = set(fixture.neutral_code_points(_contract()))
    assert not codes & {*range(0xFF21, 0xFF3B), *range(0xFF41, 0xFF5B)}


def test_neutral_range_over_fullwidth_letters_is_rejected(
    monkeypatch, tmp_path: Path
) -> None:
    contract = fixture.CONTRACT.read_text(encoding="utf-8").replace(
        '["U+FF00", "U+FF20"]', '["U+FF00", "U+FF21"]'
    )
    path = tmp_path / "contract.toml"
    path.write_text(contract, encoding="utf-8")
    monkeypatch.setattr(fixture, "CONTRACT", path)
    with pytest.raises(ValueError, match="fullwidth Latin"):
        fixture.build()


def test_stale_fixture_fails_the_check(monkeypatch, tmp_path: Path) -> None:
    out = tmp_path / "cases.json"
    out.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(fixture, "OUTPUT", out)
    monkeypatch.setattr(fixture, "REPO_ROOT", tmp_path)
    assert fixture.main(["--check"]) == 1


# ---- [[consumers]] rows -------------------------------------------------------
# The consumers are [[consumers]] rows, one per runtime of
# scripts/runtime_registry.py, checked by contract_consumers.check_consumers:
# a covered row's tests read the fixture and call the runtime's production
# entry point in code. The old [consumers].tests list only asked whether a
# file named the fixture, so a test that drove a detector helper and never
# the runtime's phonemize entry passed (#1399 is the same hole for pt-PT).

RUNTIMES = [cc.Runtime("Alpha", "src/alpha/"), cc.Runtime("Beta", "src/beta/")]

GOOD_TEST = textwrap.dedent(
    """\
    FIXTURE = "tests/fixtures/g2p/cjk_punctuation_cases.json"


    def test_cases():
        for case in load(FIXTURE)["neutral"]:
            assert phonemize("a" + case["char"] + "b") == phonemize("a" + case["latin"] + "b")
    """
)

ALPHA_COVERED = """
[[consumers]]
runtime = "Alpha"
status = "covered"
test = "src/alpha/test_cjk.py"
entry_points = ["phonemize"]
"""

BETA_NA = """
[[consumers]]
runtime = "Beta"
status = "n/a"
reason = "Beta reuses Alpha's G2P."
"""


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _rows(rows: str) -> dict:
    return tomllib.loads(
        '[consumer_defaults]\nfixture = "tests/fixtures/g2p/cjk_punctuation_cases.json"\n'
        + textwrap.dedent(rows)
    )


def _problems(root: Path, rows: str) -> list[str]:
    return gate.consumer_problems(_rows(rows), root, runtimes=RUNTIMES)


def test_complete_rows_pass(tmp_path: Path) -> None:
    _write(tmp_path, "src/alpha/test_cjk.py", GOOD_TEST)
    assert _problems(tmp_path, ALPHA_COVERED + BETA_NA) == []


def test_a_missing_runtime_row_fails(tmp_path: Path) -> None:
    _write(tmp_path, "src/alpha/test_cjk.py", GOOD_TEST)
    problems = _problems(tmp_path, ALPHA_COVERED)
    assert any("'Beta'" in p for p in problems), problems


def test_zero_rows_fail(tmp_path: Path) -> None:
    assert gate.consumer_problems(_rows(""), tmp_path, runtimes=RUNTIMES) != []


def test_the_old_consumer_table_fails(tmp_path: Path) -> None:
    _write(tmp_path, "src/alpha/test_cjk.py", GOOD_TEST)
    contract = {"consumers": {"tests": ["src/alpha/test_cjk.py"]}}
    problems = gate.consumer_problems(contract, tmp_path, runtimes=RUNTIMES)
    assert any("[[consumers]]" in p for p in problems), problems


def test_a_listed_test_that_does_not_exist_fails(tmp_path: Path) -> None:
    problems = _problems(tmp_path, ALPHA_COVERED + BETA_NA)
    assert any("src/alpha/test_cjk.py does not exist" in p for p in problems), problems


def test_a_test_that_only_calls_a_helper_fails(tmp_path: Path) -> None:
    # Drives the detector / rewrite helpers, never the phonemize entry.
    text = GOOD_TEST.replace("phonemize(", "normalize_cjk_punctuation_for_latin(")
    _write(tmp_path, "src/alpha/test_cjk.py", text)
    problems = _problems(tmp_path, ALPHA_COVERED + BETA_NA)
    assert any("does not call phonemize()" in p for p in problems), problems


def test_an_entry_point_named_only_in_a_comment_fails(tmp_path: Path) -> None:
    text = (
        GOOD_TEST.replace("phonemize(", "normalize(") + "# phonemize(x) is the entry\n"
    )
    assert "# phonemize(" in text
    _write(tmp_path, "src/alpha/test_cjk.py", text)
    problems = _problems(tmp_path, ALPHA_COVERED + BETA_NA)
    assert any("does not call phonemize()" in p for p in problems), problems


def test_consumer_that_stopped_reading_the_fixture_is_reported(tmp_path: Path) -> None:
    _write(
        tmp_path, "src/alpha/test_cjk.py", "def test_a():\n    assert phonemize('a')\n"
    )
    problems = _problems(tmp_path, ALPHA_COVERED + BETA_NA)
    assert any(
        "does not read tests/fixtures/g2p/cjk_punctuation_cases.json" in p
        for p in problems
    ), problems


# ---- Issue #1055: prose must not satisfy the consumer check ----------------


@pytest.mark.parametrize(
    ("name", "text"),
    [
        # Fixture named only in a comment.
        (
            "test_a.py",
            "# reads tests/fixtures/g2p/cjk_punctuation_cases.json\n"
            "def test_a():\n    assert phonemize('a')\n",
        ),
        # Only in a docstring and an error message.
        (
            "test_a.py",
            '"""Reads ``tests/fixtures/g2p/cjk_punctuation_cases.json``."""\n\n'
            "def test_a():\n"
            "    phonemize('a')\n"
            '    raise RuntimeError("cannot open cjk_punctuation_cases.json")\n',
        ),
        # Go: comment only.
        (
            "a_test.go",
            "package x\n\n// Reads tests/fixtures/g2p/cjk_punctuation_cases.json\n"
            'func TestA(t *testing.T) { phonemize("a") }\n',
        ),
        # C++: block comment only.
        (
            "test_a.cpp",
            "/* Reads tests/fixtures/g2p/cjk_punctuation_cases.json */\n"
            'TEST(Cjk, A) { phonemize("a"); }\n',
        ),
    ],
)
def test_consumer_that_names_the_fixture_only_in_prose_is_reported(
    tmp_path: Path, name: str, text: str
) -> None:
    rel = f"src/alpha/{name}"
    _write(tmp_path, rel, text)
    rows = ALPHA_COVERED.replace("src/alpha/test_cjk.py", rel)
    problems = _problems(tmp_path, rows + BETA_NA)
    assert any(rel in p and "does not read" in p for p in problems), problems


def test_consumer_without_a_test_is_reported(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/alpha/test_cjk.py",
        'FIXTURE = "tests/fixtures/g2p/cjk_punctuation_cases.json"\nphonemize(FIXTURE)\n',
    )
    problems = _problems(tmp_path, ALPHA_COVERED + BETA_NA)
    assert any("declares no test" in p for p in problems), problems


# ---- the repository ---------------------------------------------------------


def test_repository_consumers_have_a_row_for_every_runtime() -> None:
    contract = _contract()
    assert gate.consumer_problems(contract) == []
    runtimes, errors = cc.read_registry(REPO_ROOT)
    assert errors == []
    labels = [
        label
        for row in contract["consumers"]
        for label in (
            row["runtime"] if isinstance(row["runtime"], list) else [row["runtime"]]
        )
    ]
    assert sorted(labels) == sorted(r.label for r in runtimes)


def test_repository_contract_cut_to_one_row_fails() -> None:
    contract = _contract()
    contract["consumers"] = contract["consumers"][:1]
    problems = gate.consumer_problems(contract)
    assert any("no [[consumers]] row for runtime" in p for p in problems), problems
