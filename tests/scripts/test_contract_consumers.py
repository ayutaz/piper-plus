"""The shared [[consumers]] / [[known_differences]] checks of the contracts.

Why: each contract gate used to keep its own list of runtimes and only asked
whether a test file contained the fixture's name. pt-PT passed every gate
while the EU phonemizer was unreachable from five runtimes' entry points
(#1399), and a known difference could be written down with no reason or
issue (#1093). ``scripts/contract_consumers.py`` takes the runtimes from one
registry and checks that each consumer test reads the fixture and calls the
entry point in code, not in a comment or a string.
"""

from __future__ import annotations

import sys
import textwrap
import tomllib
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import contract_consumers as cc  # noqa: E402


RUNTIMES = [cc.Runtime("Alpha", "src/alpha/"), cc.Runtime("Beta", "src/beta/")]
CONTRACT = "docs/spec/toy-contract.toml"

GOOD_TEST = textwrap.dedent(
    """\
    FIXTURE = "tests/fixtures/toy/cases.json"


    def test_cases():
        for case in load(FIXTURE):
            assert phonemize_text(case["text"], "pt-PT") == case["want"]
    """
)


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _contract(
    rows: str, defaults: str = 'fixture = "tests/fixtures/toy/cases.json"'
) -> dict:
    return tomllib.loads(f"[consumer_defaults]\n{defaults}\n{textwrap.dedent(rows)}")


ALPHA_COVERED = """
[[consumers]]
runtime = "Alpha"
status = "covered"
test = "src/alpha/test_toy.py"
entry_points = ["phonemize_text"]
literals = ["pt-PT"]
"""

BETA_NA = """
[[consumers]]
runtime = "Beta"
status = "n/a"
reason = "Beta has no phonemizer."
"""


def _check(root: Path, rows: str, **kw) -> list[str]:
    return cc.check_consumers(root, CONTRACT, _contract(rows), runtimes=RUNTIMES, **kw)


# --------------------------------------------------------------- consumers


def test_complete_rows_pass(tmp_path):
    _write(tmp_path, "src/alpha/test_toy.py", GOOD_TEST)
    assert _check(tmp_path, ALPHA_COVERED + BETA_NA) == []


def test_missing_runtime_row_fails(tmp_path):
    _write(tmp_path, "src/alpha/test_toy.py", GOOD_TEST)
    errors = _check(tmp_path, ALPHA_COVERED)
    assert len(errors) == 1
    assert "Beta" in errors[0] and "src/beta/" in errors[0]


def test_zero_rows_fail(tmp_path):
    errors = cc.check_consumers(tmp_path, CONTRACT, {}, runtimes=RUNTIMES)
    assert errors and "no [[consumers]] rows" in errors[0]


def test_table_instead_of_rows_fails(tmp_path):
    contract = tomllib.loads('[consumers]\nsplit_case_tests = ["a.py"]\n')
    errors = cc.check_consumers(tmp_path, CONTRACT, contract, runtimes=RUNTIMES)
    assert errors and "[[consumers]]" in errors[0]


def test_unknown_runtime_fails(tmp_path):
    rows = (
        ALPHA_COVERED
        + BETA_NA
        + '\n[[consumers]]\nruntime = "Gamma"\nstatus = "n/a"\nreason = "x"\n'
    )
    _write(tmp_path, "src/alpha/test_toy.py", GOOD_TEST)
    errors = _check(tmp_path, rows)
    assert any("unknown runtime 'Gamma'" in e for e in errors)


def test_duplicate_runtime_fails(tmp_path):
    _write(tmp_path, "src/alpha/test_toy.py", GOOD_TEST)
    errors = _check(tmp_path, ALPHA_COVERED + BETA_NA + BETA_NA)
    assert any("more than one row" in e and "Beta" in e for e in errors)


def test_one_row_may_name_several_runtimes(tmp_path):
    rows = '[[consumers]]\nruntime = ["Alpha", "Beta"]\nstatus = "n/a"\nreason = "No phonemizer."\n'
    assert _check(tmp_path, rows) == []


def test_unknown_status_and_key_fail(tmp_path):
    rows = (
        BETA_NA
        + '\n[[consumers]]\nruntime = "Alpha"\nstatus = "done"\nreson = "typo"\n'
    )
    errors = _check(tmp_path, rows)
    assert any("status 'done'" in e for e in errors)
    assert any("unknown key 'reson'" in e for e in errors)


@pytest.mark.parametrize("status", ["n/a", "gap"])
def test_na_and_gap_need_a_reason(tmp_path, status):
    rows = (
        ALPHA_COVERED
        + f'\n[[consumers]]\nruntime = "Beta"\nstatus = "{status}"\nissue = 1399\n'
    )
    _write(tmp_path, "src/alpha/test_toy.py", GOOD_TEST)
    errors = _check(tmp_path, rows)
    assert any("needs a reason" in e and "Beta" in e for e in errors)


def test_gap_issue_is_optional_but_checked(tmp_path):
    # Issues are not filed per gap: the reason is required, an issue only
    # when an open one is about the same thing.
    rows = (
        ALPHA_COVERED
        + '\n[[consumers]]\nruntime = "Beta"\nstatus = "gap"\nreason = "the entry takes pt only"\n'
    )
    _write(tmp_path, "src/alpha/test_toy.py", GOOD_TEST)
    assert _check(tmp_path, rows) == []
    errors = _check(tmp_path, rows + 'issue = "soon"\n')
    assert any("issue must be" in e and "Beta" in e for e in errors)


def test_na_row_names_no_test(tmp_path):
    rows = ALPHA_COVERED + BETA_NA.replace("reason", 'test = "src/beta/t.py"\nreason')
    _write(tmp_path, "src/alpha/test_toy.py", GOOD_TEST)
    errors = _check(tmp_path, rows)
    assert any("n/a" in e and "test" in e for e in errors)


def test_covered_needs_test_and_entry_points(tmp_path):
    rows = BETA_NA + '\n[[consumers]]\nruntime = "Alpha"\nstatus = "covered"\n'
    errors = _check(tmp_path, rows)
    assert any("names no test" in e for e in errors)
    assert any("names no entry_points" in e for e in errors)


def test_missing_test_file_fails(tmp_path):
    errors = _check(tmp_path, ALPHA_COVERED + BETA_NA)
    assert any("src/alpha/test_toy.py" in e and "does not exist" in e for e in errors)


def test_file_without_test_declaration_fails(tmp_path):
    _write(
        tmp_path,
        "src/alpha/test_toy.py",
        GOOD_TEST.replace("def test_cases", "def helper"),
    )
    errors = _check(tmp_path, ALPHA_COVERED + BETA_NA)
    assert any("declares no test" in e for e in errors)


def test_test_that_does_not_read_the_fixture_fails(tmp_path):
    text = GOOD_TEST.replace(
        '"tests/fixtures/toy/cases.json"', '"tests/fixtures/toy/other.json"'
    )
    _write(tmp_path, "src/alpha/test_toy.py", text)
    errors = _check(tmp_path, ALPHA_COVERED + BETA_NA)
    assert any("cases.json" in e and "does not read" in e for e in errors)


def test_fixture_named_only_in_a_comment_fails(tmp_path):
    text = GOOD_TEST.replace(
        'FIXTURE = "tests/fixtures/toy/cases.json"',
        "# reads tests/fixtures/toy/cases.json\nFIXTURE = load_somewhere()",
    )
    _write(tmp_path, "src/alpha/test_toy.py", text)
    errors = _check(tmp_path, ALPHA_COVERED + BETA_NA)
    assert any("does not read" in e for e in errors)


def test_test_that_does_not_call_the_entry_point_fails(tmp_path):
    text = GOOD_TEST.replace("phonemize_text(", "PortuguesePhonemizer().phonemize(")
    _write(tmp_path, "src/alpha/test_toy.py", text)
    errors = _check(tmp_path, ALPHA_COVERED + BETA_NA)
    assert any("does not call phonemize_text" in e for e in errors)


def test_entry_point_only_in_a_comment_or_string_fails(tmp_path):
    text = GOOD_TEST.replace(
        'assert phonemize_text(case["text"], "pt-PT") == case["want"]',
        "# phonemize_text(text, 'pt-PT') is the entry\n"
        '            assert run("phonemize_text(x)", "pt-PT") == case["want"]',
    )
    _write(tmp_path, "src/alpha/test_toy.py", text)
    errors = _check(tmp_path, ALPHA_COVERED + BETA_NA)
    assert any("does not call phonemize_text" in e for e in errors)


def test_required_literal_missing_fails(tmp_path):
    _write(tmp_path, "src/alpha/test_toy.py", GOOD_TEST.replace('"pt-PT"', '"pt"'))
    errors = _check(tmp_path, ALPHA_COVERED + BETA_NA)
    assert any("'pt-PT'" in e and "literal" in e for e in errors)


def test_entry_point_call_forms_in_other_languages(tmp_path):
    rust = textwrap.dedent(
        """\
        const FIXTURE: &str = "tests/fixtures/toy/cases.json";
        #[test]
        fn cases() {
            let p = piper_plus::phonemize_text::<Lang>("x", "pt-PT");
        }
        """
    )
    _write(tmp_path, "src/alpha/toy.rs", rust)
    rows = ALPHA_COVERED.replace("src/alpha/test_toy.py", "src/alpha/toy.rs") + BETA_NA
    assert _check(tmp_path, rows) == []


@pytest.mark.parametrize(
    "definition",
    [
        "def phonemize_text(text, lang):\n    return text\n",
        "async def phonemize_text(text, lang):\n    return text\n",
    ],
)
def test_a_definition_is_not_a_call_python(tmp_path, definition):
    text = GOOD_TEST.replace("phonemize_text(", "stub(") + "\n\n" + definition
    _write(tmp_path, "src/alpha/test_toy.py", text)
    errors = _check(tmp_path, ALPHA_COVERED + BETA_NA)
    assert any("does not call phonemize_text" in e for e in errors)


@pytest.mark.parametrize(
    ("suffix", "source"),
    [
        (
            ".rs",
            'const F: &str = "tests/fixtures/toy/cases.json";\n#[test]\nfn t() { let _ = "pt-PT"; }\nfn phonemize_text(t: &str) -> String { t.into() }\npub(crate) fn phonemize_text2() {}\n',
        ),
        (
            ".go",
            'package x\nconst F = "tests/fixtures/toy/cases.json"\nfunc TestT(t *testing.T) { _ = "pt-PT" }\nfunc phonemize_text(s string) string { return s }\nfunc (p *P) phonemize_text(s string) string { return s }\n',
        ),
        (
            ".js",
            'const F = "tests/fixtures/toy/cases.json";\nit("t", () => { const x = "pt-PT"; });\nfunction phonemize_text(t) { return t; }\nconst stub = { phonemize_text(t) { return t; } };\nclass S { async phonemize_text(t) { return t; } }\n',
        ),
        (
            ".kt",
            'val F = "tests/fixtures/toy/cases.json"\n@Test fun t() { val x = "pt-PT" }\nfun phonemize_text(t: String): String = t\noverride fun phonemize_text(t: String) = t\n',
        ),
        (
            ".swift",
            'let F = "tests/fixtures/toy/cases.json"\nfunc testT() { _ = "pt-PT" }\nfunc phonemize_text(_ t: String) -> String { t }\n',
        ),
        (
            ".cs",
            'class T { const string F = "tests/fixtures/toy/cases.json";\n[Fact] public void A() { var x = "pt-PT"; }\npublic static string phonemize_text(string t) { return t; }\nprivate async Task<string> phonemize_text(string t) => t; }\n',
        ),
        (
            ".cpp",
            'const char* F = "tests/fixtures/toy/cases.json";\nTEST(A, B) { auto x = "pt-PT"; }\nstd::string phonemize_text(const std::string& t) { return t; }\nstatic std::vector<int> phonemize_text(int n) { return {}; }\n',
        ),
    ],
)
def test_a_definition_is_not_a_call_other_languages(tmp_path, suffix, source):
    _write(tmp_path, f"src/alpha/toy{suffix}", source)
    rows = (
        ALPHA_COVERED.replace("src/alpha/test_toy.py", f"src/alpha/toy{suffix}")
        + BETA_NA
    )
    errors = _check(tmp_path, rows)
    assert any("does not call phonemize_text" in e for e in errors), errors


@pytest.mark.parametrize(
    "call",
    [
        "piper::phonemize_text(voice, text, out);",
        "auto r = piper::phonemize_text(voice, text);",
        "return ns::phonemize_text(t);",
        "obj.phonemize_text(t);",
        "ptr->phonemize_text(t);",
    ],
)
def test_a_qualified_cpp_call_is_a_call(tmp_path, call):
    source = (
        'const char* F = "tests/fixtures/toy/cases.json";\n'
        'TEST(A, B) { auto x = "pt-PT";\n    ' + call + "\n}\n"
    )
    _write(tmp_path, "src/alpha/toy.cpp", source)
    rows = ALPHA_COVERED.replace("src/alpha/test_toy.py", "src/alpha/toy.cpp") + BETA_NA
    assert _check(tmp_path, rows) == []


def test_a_qualified_cpp_definition_is_not_a_call(tmp_path):
    source = (
        'const char* F = "tests/fixtures/toy/cases.json";\n'
        'TEST(A, B) { auto x = "pt-PT"; }\n'
        "std::string Stub::phonemize_text(const std::string& t) { return t; }\n"
    )
    _write(tmp_path, "src/alpha/toy.cpp", source)
    rows = ALPHA_COVERED.replace("src/alpha/test_toy.py", "src/alpha/toy.cpp") + BETA_NA
    assert any("does not call phonemize_text" in e for e in _check(tmp_path, rows))


def test_a_call_next_to_a_definition_still_counts(tmp_path):
    text = GOOD_TEST + "\n\ndef phonemize_text(text, lang):\n    return text\n"
    _write(tmp_path, "src/alpha/test_toy.py", text)
    assert _check(tmp_path, ALPHA_COVERED + BETA_NA) == []


def test_gap_row_still_checks_its_test_reads_the_fixture(tmp_path):
    _write(tmp_path, "src/alpha/test_toy.py", GOOD_TEST)
    _write(tmp_path, "src/beta/test_toy.py", "def test_x():\n    pass\n")
    rows = ALPHA_COVERED + textwrap.dedent(
        """
        [[consumers]]
        runtime = "Beta"
        status = "gap"
        test = "src/beta/test_toy.py"
        entry_points = ["phonemize_text"]
        reason = "#1399: the entry takes pt only"
        issue = 1399
        """
    )
    errors = _check(tmp_path, rows)
    assert any("src/beta/test_toy.py" in e and "does not read" in e for e in errors)
    assert not any("does not call" in e for e in errors)


def test_closed_gap_must_become_covered(tmp_path):
    _write(tmp_path, "src/alpha/test_toy.py", GOOD_TEST)
    _write(tmp_path, "src/beta/test_toy.py", GOOD_TEST)
    rows = ALPHA_COVERED + textwrap.dedent(
        """
        [[consumers]]
        runtime = "Beta"
        status = "gap"
        test = "src/beta/test_toy.py"
        entry_points = ["phonemize_text"]
        literals = ["pt-PT"]
        reason = "#1399: the entry takes pt only"
        issue = "#1399"
        """
    )
    errors = _check(tmp_path, rows)
    assert any('set status = "covered"' in e for e in errors)


def test_row_fixture_overrides_the_default(tmp_path):
    text = GOOD_TEST.replace("toy/cases.json", "toy/beta.json")
    _write(tmp_path, "src/alpha/test_toy.py", text)
    rows = (
        ALPHA_COVERED.replace(
            "literals", 'fixture = "tests/fixtures/toy/beta.json"\nliterals'
        )
        + BETA_NA
    )
    assert _check(tmp_path, rows) == []


# ---------------------------------------------------------------- registry


def test_registry_is_read_from_literal_pairs(tmp_path):
    _write(
        tmp_path,
        cc.REGISTRY,
        'RUNTIME_PATHS: list[tuple[str, str]] = [("Py", "src/py/"), ("Rs", "src/rs/"), ("Go", "src/go/")]\n',
    )
    runtimes, errors = cc.read_registry(tmp_path)
    assert errors == []
    assert [r.label for r in runtimes] == ["Py", "Rs", "Go"]


def test_registry_with_a_computed_row_fails(tmp_path):
    _write(
        tmp_path,
        cc.REGISTRY,
        'RUNTIME_PATHS = [("Rs", "src/rs/"), make_row()]\n',
    )
    _, errors = cc.read_registry(tmp_path)
    assert errors and "make_row()" in errors[0]


def test_registry_without_runtimes_fails(tmp_path):
    _write(tmp_path, cc.REGISTRY, "RUNTIME_PATHS = []\n")
    _, errors = cc.read_registry(tmp_path)
    assert errors and "no runtime" in errors[0]


def test_real_registry_matches_cross_runtime_check():
    """Until cross_runtime_check.py imports the list, the two copies agree.

    The Python G2P row is being added to cross_runtime_check.py by the
    feature-matrix change; until it lands, that one row may be missing there.
    """
    import cross_runtime_check
    import runtime_registry

    theirs = cross_runtime_check.RUNTIME_PATHS
    ours = runtime_registry.RUNTIME_PATHS
    python_g2p = ("Python G2P", "src/python/g2p/piper_plus_g2p/")
    assert ours[0] == python_g2p
    assert theirs in (ours, ours[1:])
    runtimes, errors = cc.read_registry(REPO_ROOT)
    assert errors == []
    assert [(r.label, r.path) for r in runtimes] == ours
    for runtime in runtimes:
        assert (REPO_ROOT / runtime.path).is_dir(), runtime


# ------------------------------------------------------- known differences


def _kd(text: str) -> list[str]:
    return cc.check_known_differences(CONTRACT, tomllib.loads(textwrap.dedent(text)))


def test_known_difference_with_reason_and_issue_passes():
    assert (
        _kd(
            """
        [[known_differences]]
        runtime = "Alpha"
        what = "U+FF0E does not end a sentence"
        reason = "the splitter predates the fullwidth rule"
        issue = 1093
        """
        )
        == []
    )


def test_known_difference_without_reason_fails():
    errors = _kd('[[known_differences]]\nwhat = "x"\nissue = 1093\n')
    assert errors and "reason" in errors[0]


def test_known_difference_issue_or_until_is_optional():
    assert _kd('[[known_differences]]\nwhat = "x"\nreason = "y"\n') == []
    errors = _kd('[[known_differences]]\nwhat = "x"\nreason = "y"\nuntil = "soon"\n')
    assert errors and "until" in errors[0]


def test_known_difference_with_until_passes():
    assert (
        _kd('[[known_differences]]\nwhat = "x"\nreason = "y"\nuntil = 2027-03-31\n')
        == []
    )


def test_known_difference_with_bad_issue_fails():
    errors = _kd('[[known_differences]]\nwhat = "x"\nreason = "y"\nissue = "soon"\n')
    assert errors and "issue" in errors[0]


def test_skips_row_without_reason_fails():
    errors = _kd(
        '[[skips]]\nruntime = "cpp"\nflag = "x"\n[[skips]]\nruntime = "go"\nflag = "y"\nreason = "z"\n'
    )
    assert len(errors) == 1 and "skips[0]" in errors[0]


def test_nested_exception_table_needs_a_reason():
    errors = _kd("[exceptions.cpp_g2p]\nlanguage_id_map = { ja = 0 }\n")
    assert errors and "exceptions.cpp_g2p" in errors[0]
    assert (
        _kd('[exceptions.cpp_g2p]\nlanguage_id_map = { ja = 0 }\nreason = "ABI"\n')
        == []
    )


def test_exception_values_need_reasons_for_every_key():
    errors = _kd(
        '[cache.exceptions]\ngo = "deferred"\nwasm = "deferred"\nreasons = { go = "#1081" }\n'
    )
    assert errors and "wasm" in errors[0]
    assert (
        _kd(
            '[cache.exceptions]\ngo = "deferred"\nreasons = { go = "#1081: cache deferred" }\n'
        )
        == []
    )


def test_list_of_strings_is_not_a_known_difference_row():
    errors = _kd('[limitations]\ndeferred = ["a"]\n')
    assert errors and "limitations" in errors[0]


def test_drift_row_needs_a_reason():
    # openjtalk-version-known-drift.toml writes a tolerated version pin as a
    # [[drift]] row; like a known difference it needs a way out.
    errors = _kd('[[drift]]\nsite = "uv.lock"\nversion = "x"\nissue = "#1075"\n')
    assert errors and "drift[0]" in errors[0] and "reason" in errors[0]
    assert _kd('[[drift]]\nsite = "uv.lock"\nversion = "x"\nreason = "y"\n') == []
    assert (
        _kd(
            '[[drift]]\nsite = "uv.lock"\nversion = "x"\nreason = "y"\nissue = "#1075"\n'
        )
        == []
    )


def test_known_divergence_row_needs_a_reason():
    errors = _kd('[[known_divergences]]\ncase = "x"\nissue = 1080\n')
    assert errors and "known_divergences[0]" in errors[0] and "reason" in errors[0]
    assert _kd('[[known_divergences]]\ncase = "x"\nreason = "y"\n') == []


def test_divergent_case_row_needs_a_reason():
    # tests/fixtures/ssml/contract.json keeps inputs a runtime differs on as
    # divergent_cases, each with a reason; a contract that does the same is
    # held to it here.
    errors = _kd(
        '[[divergent_cases]]\nid = "a"\nreason = "z"\n[[divergent_cases]]\nid = "b"\n'
    )
    assert len(errors) == 1 and "divergent_cases[1]" in errors[0]


def test_deferred_items_need_a_reason():
    errors = _kd('[roadmap]\ndeferred = ["eu vowel reduction"]\n')
    assert errors and "roadmap.deferred" in errors[0]
    assert (
        _kd(
            '[[roadmap.deferred]]\nwhat = "eu vowel reduction"\nreason = "needs EU audio"\n'
        )
        == []
    )


def test_known_difference_inside_an_array_of_tables_is_checked():
    # A per-runtime row ([[runtime]]) can carry its own exceptions; the walk
    # has to look inside array rows, not only inside tables.
    errors = _kd(
        '[[runtime]]\nname = "go"\n[[runtime.exceptions]]\nwhat = "no cache"\n'
    )
    assert errors and "runtime[0].exceptions[0]" in errors[0]


def test_ort_session_cache_exceptions_give_a_reason_per_runtime():
    contract_rel = "docs/spec/ort-session-contract.toml"
    contract = tomllib.loads((REPO_ROOT / contract_rel).read_text(encoding="utf-8"))
    assert contract["cache"]["exceptions"], "the cache exceptions are gone"
    assert cc.check_known_differences(contract_rel, contract) == []


def test_known_difference_names_a_registry_runtime():
    errors = cc.check_known_differences(
        CONTRACT,
        tomllib.loads(
            '[[known_differences]]\nruntime = "Gamma"\nreason = "y"\nissue = 1\n'
        ),
        labels={"Alpha", "Beta"},
    )
    assert errors and "Gamma" in errors[0]


# ---------------------------------------------------------------- template


def test_template_has_the_common_sections():
    template = tomllib.loads((REPO_ROOT / cc.TEMPLATE).read_text(encoding="utf-8"))
    assert {"meta", "consumer_defaults", "consumers", "known_differences"} <= set(
        template
    )
    statuses = {row["status"] for row in template["consumers"]}
    assert statuses == set(cc.STATUSES)
    assert cc.check_known_differences(cc.TEMPLATE, template) == []


# -------------------------------------------------------------------- gate


def _gate():
    import check_contract_consumers

    return check_contract_consumers


def _gate_tree(root: Path, contracts: dict[str, str]) -> Path:
    _write(
        root,
        cc.REGISTRY,
        'RUNTIME_PATHS = [("Alpha", "src/alpha/")]\n',
    )
    for name, text in contracts.items():
        _write(root, f"docs/spec/{name}", textwrap.dedent(text))
    return root


def test_gate_checks_every_contract(tmp_path):
    root = _gate_tree(
        tmp_path,
        {
            "a-contract.toml": '[consumers]\nsplit_case_tests = ["x.py"]\n',
            "b-contract.toml": '[[skips]]\nruntime = "go"\n',
            "c-contract.toml": '[[consumers]]\nruntime = "Alpha"\nstatus = "n/a"\nreason = "none"\n',
        },
    )
    errors = _gate().check(root)
    assert len(errors) == 2
    assert "a-contract.toml" in errors[0] and "[[consumers]]" in errors[0]
    assert "b-contract.toml" in errors[1] and "reason" in errors[1]


def test_gate_leaves_the_generated_map_and_template_rows_alone(tmp_path):
    root = _gate_tree(
        tmp_path,
        {
            "_implementation-map.auto.toml": "[[skips]]\nx = 1\n",
            "_template-contract.toml": '[[consumers]]\nruntime = "Nobody"\nstatus = "covered"\n',
        },
    )
    assert _gate().check(root) == []


def test_gate_fails_without_a_registry(tmp_path):
    _write(tmp_path, "docs/spec/a-contract.toml", "[meta]\n")
    errors = _gate().check(tmp_path)
    assert errors and cc.REGISTRY in errors[0]


def test_gate_main_exit_codes(tmp_path):
    root = _gate_tree(tmp_path, {"b-contract.toml": "[[skips]]\nx = 1\n"})
    assert _gate().main(["--root", str(root)]) == 1
    root2 = _gate_tree(
        tmp_path / "ok", {"b-contract.toml": '[[skips]]\nreason = "r"\n'}
    )
    assert _gate().main(["--root", str(root2)]) == 0


@pytest.mark.parametrize(
    ("before", "rest"),
    [
        ("foo::", ""),
        ("std::vector<int>::", ""),
        ("a :: b :: ", ""),
        ("ns::Type<T> :: ", ""),
        ("int Class::", "int "),
        ("x", "x"),
    ],
)
def test_qualifier_chain_is_dropped(before: str, rest: str) -> None:
    assert cc._QUALIFIERS.sub("", before) == rest


def test_qualifier_pattern_does_not_backtrack_exponentially() -> None:
    # CodeQL py/redos: "0" followed by many " ::0" and no trailing "::".
    import time

    # 24 repetitions take seconds with the old pattern, so a regression fails
    # fast instead of hanging the job.
    text = "0" + " ::0" * 24 + "!"
    started = time.perf_counter()
    cc._QUALIFIERS.sub("", text)
    assert time.perf_counter() - started < 0.5
