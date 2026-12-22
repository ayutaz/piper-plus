"""Tests for check_text_splitter_contract.py: consumers and known differences.

The contract's consumers are ``[[consumers]]`` rows checked by
``scripts/contract_consumers.py`` against the one runtime list of
``scripts/runtime_registry.py`` (a hand-written ``RUNTIME_PREFIXES`` in the
gate checked six runtimes and never noticed the rest). On top of the shared
checks, each test of a covered or gap row must read ``split_cases`` from the
fixture (Issue #831), and every codepoint a runtime omits in
``regenerate_text_splitter_fixture.py`` must be a ``[[known_differences]]``
row with a reason and an issue (Issue #1093: Rust and C# omitted U+FF0E with
no issue and the fixture pinned the difference).
"""

from __future__ import annotations

import sys
import textwrap
import tomllib
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import check_text_splitter_contract as gate  # noqa: E402
import contract_consumers as cc  # noqa: E402


RUNTIMES = [cc.Runtime("Alpha", "src/alpha/"), cc.Runtime("Beta", "src/beta/")]

READS_SPLIT_CASES = textwrap.dedent(
    """\
    FIXTURE = "tests/fixtures/text_splitter/contract.json"


    def test_split():
        for case in load(FIXTURE)["split_cases"]:
            assert split_sentences(case["input"]) == case["expected"]
    """
)

ALPHA_COVERED = """
[[consumers]]
runtime = "Alpha"
status = "covered"
test = "src/alpha/test_split.py"
entry_points = ["split_sentences"]
"""

BETA_NA = """
[[consumers]]
runtime = "Beta"
status = "n/a"
reason = "Beta has no sentence splitter."
"""


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _contract(rows: str) -> dict:
    return tomllib.loads(
        '[consumer_defaults]\nfixture = "tests/fixtures/text_splitter/contract.json"\n'
        + textwrap.dedent(rows)
    )


def _problems(root: Path, rows: str) -> list[str]:
    return gate.consumer_problems(_contract(rows), root, runtimes=RUNTIMES)


# ---- [[consumers]] rows -----------------------------------------------------


def test_complete_rows_pass(tmp_path: Path) -> None:
    _write(tmp_path, "src/alpha/test_split.py", READS_SPLIT_CASES)
    assert _problems(tmp_path, ALPHA_COVERED + BETA_NA) == []


def test_a_missing_runtime_row_fails(tmp_path: Path) -> None:
    _write(tmp_path, "src/alpha/test_split.py", READS_SPLIT_CASES)
    problems = _problems(tmp_path, ALPHA_COVERED)
    assert any("'Beta'" in p for p in problems), problems


def test_zero_rows_fail(tmp_path: Path) -> None:
    assert gate.consumer_problems(_contract(""), tmp_path, runtimes=RUNTIMES) != []


def test_the_old_consumer_table_fails(tmp_path: Path) -> None:
    contract = {"consumers": {"split_case_tests": ["src/alpha/test_split.py"]}}
    problems = gate.consumer_problems(contract, tmp_path, runtimes=RUNTIMES)
    assert any("[[consumers]]" in p for p in problems), problems


def test_a_listed_test_that_does_not_exist_fails(tmp_path: Path) -> None:
    problems = _problems(tmp_path, ALPHA_COVERED + BETA_NA)
    assert any("src/alpha/test_split.py" in p for p in problems), problems


def test_a_test_that_does_not_call_the_entry_point_fails(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/alpha/test_split.py",
        READS_SPLIT_CASES.replace("split_sentences(", "_split_plain("),
    )
    problems = _problems(tmp_path, ALPHA_COVERED + BETA_NA)
    assert any("does not call split_sentences()" in p for p in problems), problems


def test_an_entry_point_named_only_in_a_comment_fails(tmp_path: Path) -> None:
    text = READS_SPLIT_CASES.replace(
        "assert split_sentences(", "# split_sentences(x)\n            assert _plain("
    )
    _write(tmp_path, "src/alpha/test_split.py", text)
    problems = _problems(tmp_path, ALPHA_COVERED + BETA_NA)
    assert any("does not call split_sentences()" in p for p in problems), problems


@pytest.mark.parametrize(
    "text",
    [
        # Reads the fixture but not the split cases.
        READS_SPLIT_CASES.replace('["split_cases"]', '["canonical"]'),
        # Calls the splitter on split_cases() but never opens the fixture.
        "def test_x():\n    for c in split_cases():\n        split_sentences(c)\n",
    ],
)
def test_a_test_that_stops_reading_split_cases_fails(tmp_path: Path, text: str) -> None:
    _write(tmp_path, "src/alpha/test_split.py", text)
    problems = _problems(tmp_path, ALPHA_COVERED + BETA_NA)
    assert any("src/alpha/test_split.py" in p for p in problems), problems


@pytest.mark.parametrize(
    ("rel", "text"),
    [
        # The fixture path and split_cases only in comments.
        (
            "src/alpha/a_test.go",
            "package x\n\n// Loads tests/fixtures/text_splitter/contract.json split_cases\n"
            'func TestX(t *testing.T) { SplitSentences("a"); split_sentences("a") }\n',
        ),
        # Only in a docstring and a log message.
        (
            "src/alpha/test_a.py",
            '"""Reads tests/fixtures/text_splitter/contract.json["split_cases"]."""\n\n'
            "def test_x():\n"
            '    print("checked split_cases from text_splitter/contract.json")\n'
            '    split_sentences("a")\n',
        ),
    ],
)
def test_a_consumer_that_names_the_fixture_only_in_prose_fails(
    tmp_path: Path, rel: str, text: str
) -> None:
    _write(tmp_path, rel, text)
    rows = ALPHA_COVERED.replace("src/alpha/test_split.py", rel)
    problems = _problems(tmp_path, rows + BETA_NA)
    assert any(rel in p for p in problems), problems


def test_a_go_consumer_cut_to_its_header_comment_fails(tmp_path: Path) -> None:
    real = (REPO_ROOT / "src/go/piperplus/text_splitter_contract_test.go").read_text(
        encoding="utf-8"
    )
    header = real.split("\nimport (", 1)[0]
    assert "func Test" not in header
    rel = "src/alpha/text_splitter_contract_test.go"
    _write(tmp_path, rel, header + "\n")
    rows = ALPHA_COVERED.replace("src/alpha/test_split.py", rel)
    problems = _problems(tmp_path, rows + BETA_NA)
    assert any(rel in p for p in problems), problems


def test_a_gap_row_test_must_still_read_split_cases(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/alpha/test_split.py",
        READS_SPLIT_CASES.replace('["split_cases"]', '["canonical"]').replace(
            "split_sentences(", "split_in("
        ),
    )
    rows = (
        ALPHA_COVERED.replace('"covered"', '"gap"')
        + 'reason = "the test calls a helper"\nissue = 1\n'
        + BETA_NA
    )
    problems = _problems(tmp_path, rows)
    assert any("split_cases" in p for p in problems), problems


# ---- [[known_differences]] vs RUNTIME_*_OMITS --------------------------------

FIXTURE_RUNTIMES = """
[fixture_runtimes]
alpha = "Alpha"
beta = "Beta"
"""

KD_ALPHA_FF0E = """
[[known_differences]]
runtime = "Alpha"
set = "sentence_terminators"
codepoint = "U+FF0E"
what = "U+FF0E does not end a sentence"
reason = "not added yet"
issue = 1093
"""


def _kd_problems(rows: str, *, closing=None, terminators=None) -> list[str]:
    contract = tomllib.loads(textwrap.dedent(FIXTURE_RUNTIMES + rows))
    return gate.known_difference_problems(
        contract,
        closing_omits=closing or {"alpha": [], "beta": []},
        terminator_omits=terminators or {"alpha": [], "beta": []},
        labels={"Alpha", "Beta"},
    )


def test_no_omits_and_no_rows_pass() -> None:
    assert _kd_problems("") == []


def test_an_omitted_codepoint_without_a_known_difference_row_fails() -> None:
    problems = _kd_problems("", terminators={"alpha": [0xFF0E], "beta": []})
    assert any("U+FF0E" in p and "Alpha" in p for p in problems), problems


def test_an_omitted_codepoint_with_its_row_passes() -> None:
    assert (
        _kd_problems(KD_ALPHA_FF0E, terminators={"alpha": [0xFF0E], "beta": []}) == []
    )


def test_a_row_for_a_codepoint_no_runtime_omits_fails() -> None:
    problems = _kd_problems(KD_ALPHA_FF0E)
    assert any("U+FF0E" in p and "does not omit" in p for p in problems), problems


def test_a_row_in_the_wrong_set_fails() -> None:
    problems = _kd_problems(KD_ALPHA_FF0E, closing={"alpha": [0xFF0E], "beta": []})
    assert len(problems) == 2, problems


def test_a_known_difference_needs_a_reason() -> None:
    rows = "\n".join(
        line for line in KD_ALPHA_FF0E.splitlines() if not line.startswith("reason")
    )
    problems = _kd_problems(rows, terminators={"alpha": [0xFF0E], "beta": []})
    assert any("no reason" in p for p in problems), problems


def test_a_known_difference_issue_is_optional() -> None:
    rows = "\n".join(
        line for line in KD_ALPHA_FF0E.splitlines() if not line.startswith("issue")
    )
    assert _kd_problems(rows, terminators={"alpha": [0xFF0E], "beta": []}) == []


def test_an_omits_runtime_missing_from_fixture_runtimes_fails() -> None:
    problems = _kd_problems("", closing={"alpha": [], "beta": [], "gamma": []})
    assert any("gamma" in p for p in problems), problems


def test_a_fixture_runtime_that_is_not_a_registry_label_fails() -> None:
    contract = tomllib.loads('[fixture_runtimes]\nalpha = "Alfa"\n')
    problems = gate.known_difference_problems(
        contract,
        closing_omits={"alpha": []},
        terminator_omits={"alpha": []},
        labels={"Alpha"},
    )
    assert any("Alfa" in p for p in problems), problems


# ---- the repository ---------------------------------------------------------


def test_the_repository_contract_has_a_row_for_every_runtime() -> None:
    contract = gate.load_contract()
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


def test_the_repository_known_differences_match_the_omits() -> None:
    assert gate.known_difference_problems(gate.load_contract()) == []


def test_the_repository_contract_cut_to_one_row_fails() -> None:
    contract = gate.load_contract()
    contract["consumers"] = contract["consumers"][:1]
    problems = gate.consumer_problems(contract)
    assert any("no [[consumers]] row for runtime" in p for p in problems), problems
