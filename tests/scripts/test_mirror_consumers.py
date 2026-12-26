"""The ``[[consumers]]`` rows of the mirror contracts.

Why: the three mirror gates (Swedish LID, ZH-EN loanword, language
segmentation) only compared bytes. A fixture copy that no test opened, or a
consumer test that called a detector part instead of the runtime's
phonemize entry point, passed them; which runtimes "read the fixture" was a
sentence in a TOML comment, not something a gate checked. Each mirror TOML
now carries one ``[[consumers]]`` row per runtime of
``scripts/runtime_registry.py``, and ``_mirror_check.run_from_toml``
(``require_consumers=True``) holds the rows to
``scripts/contract_consumers.check_consumers``.
"""

from __future__ import annotations

import sys
import textwrap
import tomllib
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import _mirror_check as mirror  # noqa: E402
import contract_consumers as cc  # noqa: E402


MIRROR_CONTRACTS = {
    "docs/spec/swedish-lid-mirrors.toml": "scripts/check_swedish_lid_consistency.py",
    "docs/spec/loanword-mirrors.toml": "scripts/check_loanword_consistency.py",
    "docs/spec/language-segmentation-mirrors.toml": "scripts/check_language_segmentation_consistency.py",
}

TOY = "docs/spec/toy-mirrors.toml"
FIXTURE = "tests/fixtures/toy/cases.json"
COPY = "src/beta/testdata/cases.json"

REGISTRY = textwrap.dedent(
    """\
    RUNTIME_PATHS = [("Alpha", "src/alpha/"), ("Beta", "src/beta/")]
    """
)
ALPHA_TEST = textwrap.dedent(
    """\
    FIXTURE = "tests/fixtures/toy/cases.json"


    def test_cases():
        for case in load(FIXTURE):
            assert phonemize(case["text"]) == case["want"]
    """
)
BETA_TEST = textwrap.dedent(
    """\
    FIXTURE = "src/beta/testdata/cases.json"


    def test_cases():
        for case in load(FIXTURE):
            assert phonemize(case["text"]) == case["want"]
    """
)
GROUPS = f"""
schema_version = 1

[[groups]]
name = "toy fixture"
canonical = "{FIXTURE}"
mirrors = ["{COPY}"]

[consumer_defaults]
fixture = "{FIXTURE}"
"""
ALPHA_ROW = """
[[consumers]]
runtime = "Alpha"
status = "covered"
test = "src/alpha/test_toy.py"
entry_points = ["phonemize"]
"""
BETA_ROW = f"""
[[consumers]]
runtime = "Beta"
status = "covered"
test = "src/beta/test_toy.py"
fixture = "{COPY}"
entry_points = ["phonemize"]
"""


def _tree(tmp_path: Path, rows: str, files: dict[str, str] | None = None) -> Path:
    contents = {
        "scripts/runtime_registry.py": REGISTRY,
        "src/alpha/test_toy.py": ALPHA_TEST,
        "src/beta/test_toy.py": BETA_TEST,
        FIXTURE: "{}\n",
        COPY: "{}\n",
        TOY: GROUPS + textwrap.dedent(rows),
    }
    contents.update(files or {})
    for rel, text in contents.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return tmp_path


def _check(tmp_path: Path, rows: str, files: dict[str, str] | None = None) -> list[str]:
    return mirror.check_mirror_consumers(_tree(tmp_path, rows, files), TOY)


def test_rows_for_every_runtime_pass(tmp_path):
    assert _check(tmp_path, ALPHA_ROW + BETA_ROW) == []


def test_zero_rows_fail(tmp_path):
    errors = _check(tmp_path, "")
    assert any("no [[consumers]] rows" in e for e in errors), errors


def test_a_runtime_without_a_row_fails(tmp_path):
    errors = _check(tmp_path, ALPHA_ROW)
    assert any("no [[consumers]] row for runtime 'Beta'" in e for e in errors), errors


def test_a_test_that_does_not_call_the_entry_point_fails(tmp_path):
    parts_only = BETA_TEST.replace("phonemize(", "UnicodeLanguageDetector().segment(")
    errors = _check(tmp_path, ALPHA_ROW + BETA_ROW, {"src/beta/test_toy.py": parts_only})
    assert any("does not call phonemize()" in e for e in errors), errors


def test_an_entry_point_named_only_in_a_comment_fails(tmp_path):
    commented = BETA_TEST.replace(
        "assert phonemize(case", "# phonemize(case) is the entry\n            assert segment(case"
    )
    errors = _check(tmp_path, ALPHA_ROW + BETA_ROW, {"src/beta/test_toy.py": commented})
    assert any("does not call phonemize()" in e for e in errors), errors


def test_a_test_that_reads_the_fixture_only_in_a_comment_fails(tmp_path):
    no_read = BETA_TEST.replace(
        'FIXTURE = "src/beta/testdata/cases.json"',
        '# reads src/beta/testdata/cases.json\nFIXTURE = None',
    )
    errors = _check(tmp_path, ALPHA_ROW + BETA_ROW, {"src/beta/test_toy.py": no_read})
    assert any("does not read src/beta/testdata/cases.json" in e for e in errors), errors


def test_a_row_fixture_that_is_not_a_declared_copy_fails(tmp_path):
    stray = BETA_ROW.replace(COPY, "src/beta/testdata/other.json")
    errors = _check(
        tmp_path,
        ALPHA_ROW + stray,
        {
            "src/beta/testdata/other.json": "{}\n",
            "src/beta/test_toy.py": BETA_TEST.replace(COPY, "src/beta/testdata/other.json"),
        },
    )
    assert any("not the canonical or a mirror" in e for e in errors), errors


def test_a_default_fixture_that_is_not_declared_fails(tmp_path):
    rows = ALPHA_ROW + BETA_ROW
    tree = _tree(tmp_path, rows)
    toy = tree / TOY
    toy.write_text(
        toy.read_text(encoding="utf-8").replace(
            f'[consumer_defaults]\nfixture = "{FIXTURE}"',
            '[consumer_defaults]\nfixture = "tests/fixtures/toy/elsewhere.json"',
        ),
        encoding="utf-8",
    )
    errors = mirror.check_mirror_consumers(tree, TOY)
    assert any("[consumer_defaults] fixture" in e for e in errors), errors


def test_run_from_toml_fails_a_contract_without_consumers(tmp_path, capsys):
    tree = _tree(tmp_path, "")
    result = mirror.run_from_toml(
        tree / TOY, argv=[], require_consumers=True, root=tree
    )
    assert result == 1
    assert "no [[consumers]] rows" in capsys.readouterr().err


@pytest.mark.parametrize("contract_rel", sorted(MIRROR_CONTRACTS))
def test_mirror_gate_requires_consumers(contract_rel):
    """Each wrapper opts in, so deleting its rows fails the gate itself."""
    source = (REPO_ROOT / MIRROR_CONTRACTS[contract_rel]).read_text(encoding="utf-8")
    assert "require_consumers=True" in source


@pytest.mark.parametrize("contract_rel", sorted(MIRROR_CONTRACTS))
def test_real_mirror_contract_accounts_for_every_runtime(contract_rel):
    contract = tomllib.loads((REPO_ROOT / contract_rel).read_text(encoding="utf-8"))
    runtimes, registry_errors = cc.read_registry(REPO_ROOT)
    assert registry_errors == []
    errors = mirror.check_mirror_consumers(REPO_ROOT, contract_rel)
    assert errors == []
    labels = {r.label for r in runtimes}
    named = {
        label
        for row in contract["consumers"]
        for label in (row["runtime"] if isinstance(row["runtime"], list) else [row["runtime"]])
    }
    assert named == labels
