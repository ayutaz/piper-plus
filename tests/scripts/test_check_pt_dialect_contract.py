"""scripts/check_pt_dialect_contract.py: consumers, mirror files and known differences.

Why: the gate kept two lists of its own, the 10 [parity_tests] keys and the 9
[runtimes] keys. A runtime missing from them was never checked, and a test
that only named the fixture passed even though five runtimes' entry points
never reached the EU phonemizer (#1399). The consumers now come from
[[consumers]] rows checked against scripts/runtime_registry.py, the mirror
files from the source tree, and the deferred EU rules are
[[known_differences]] rows with a reason.
"""

from __future__ import annotations

import importlib.util
import sys
import textwrap
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/check_pt_dialect_contract.py"
CONTRACT = ROOT / "docs/spec/pt-dialect-contract.toml"
FIXTURE = "tests/fixtures/g2p/pt_dialect_parity.json"


def _module():
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("check_pt_dialect_contract", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _contract() -> dict:
    return tomllib.loads(CONTRACT.read_text(encoding="utf-8"))


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text), encoding="utf-8")


# A Python consumer test that passes pt-PT to the entry point and reads the
# fixture.
GOOD_TEST = f"""\
    FIXTURE = "{FIXTURE}"


    def test_eu():
        for case in load(FIXTURE):
            assert get_phonemizer("pt-PT").phonemize(case["word"]) == case["eu"]
    """


def _toy(tmp_path: Path, test_text: str = GOOD_TEST):
    """A tree with two runtimes and one consumer test; returns (mod, runtimes)."""
    mod = _module()
    runtimes = [
        mod.Runtime("Alpha", "src/alpha/"),
        mod.Runtime("Beta", "src/beta/"),
    ]
    _write(tmp_path, "src/alpha/tests/test_pt.py", test_text)
    _write(tmp_path, FIXTURE, "{}")
    return mod, runtimes


def _rows(*rows: str) -> dict:
    return tomllib.loads(
        f'[consumer_defaults]\nfixture = "{FIXTURE}"\n' + "\n".join(rows)
    )


ALPHA = """
[[consumers]]
runtime = "Alpha"
status = "covered"
test = "src/alpha/tests/test_pt.py"
entry_points = ["get_phonemizer"]
literals = ["pt-PT"]
"""
BETA = """
[[consumers]]
runtime = "Beta"
status = "n/a"
reason = "Beta reads no Portuguese."
"""


# ------------------------------------------------------------ real contract


def test_current_contract_passes():
    assert _module().check(ROOT) == []


def test_current_contract_has_a_consumer_row_per_registry_runtime():
    mod = _module()
    labels = set()
    for row in _contract()["consumers"]:
        runtime = row["runtime"]
        labels |= set(runtime if isinstance(runtime, list) else [runtime])
    registry, errors = mod.read_registry(ROOT)
    assert errors == []
    assert labels == {r.label for r in registry}


def test_legacy_tables_are_gone():
    contract = _contract()
    assert "parity_tests" not in contract
    assert "limitations" not in contract


def test_deferred_rules_are_known_differences_with_a_reason():
    mod = _module()
    contract = _contract()
    rows = contract["known_differences"]
    assert len(rows) == 4
    assert all(row.get("what") and row.get("reason") for row in rows)
    assert mod.check_known_differences(mod.CONTRACT_REL, contract) == []


def test_every_parity_test_in_the_tree_is_a_consumer():
    mod = _module()
    named = set()
    for row in _contract()["consumers"]:
        test = row.get("test", [])
        named |= set(test if isinstance(test, list) else [test])
    found = set(mod.find_parity_tests(ROOT))
    assert len(found) >= 10
    assert found <= named


# --------------------------------------------------------------- consumers


def test_complete_rows_pass(tmp_path):
    mod, runtimes = _toy(tmp_path)
    assert mod.check_consumer_rows(tmp_path, _rows(ALPHA, BETA), runtimes) == []


def test_missing_runtime_row_fails(tmp_path):
    mod, runtimes = _toy(tmp_path)
    errors = mod.check_consumer_rows(tmp_path, _rows(ALPHA), runtimes)
    assert errors and "'Beta'" in errors[0]


def test_zero_consumers_fail(tmp_path):
    mod, runtimes = _toy(tmp_path)
    errors = mod.check_consumer_rows(tmp_path, _rows(), runtimes)
    assert errors and "no [[consumers]] rows" in errors[0]


def test_test_that_does_not_call_the_entry_point_fails(tmp_path):
    # The test reads the fixture but calls the phonemizer class, a component.
    mod, runtimes = _toy(
        tmp_path,
        f"""\
        def test_eu():
            for case in load("{FIXTURE}"):
                assert EuropeanPortuguesePhonemizer().phonemize(case["word"]) == case["eu"]
        """,
    )
    errors = mod.check_consumer_rows(tmp_path, _rows(ALPHA, BETA), runtimes)
    assert any("does not call get_phonemizer()" in e for e in errors), errors
    assert any("'pt-PT'" in e for e in errors), errors


def test_entry_point_and_language_code_in_a_comment_only_fail(tmp_path):
    mod, runtimes = _toy(
        tmp_path,
        f"""\
        def test_eu():
            # get_phonemizer("pt-PT") reads the EU rules
            for case in load("{FIXTURE}"):
                assert phonemize_european_portuguese(case["word"]) == case["eu"]
        """,
    )
    errors = mod.check_consumer_rows(tmp_path, _rows(ALPHA, BETA), runtimes)
    assert any("does not call get_phonemizer()" in e for e in errors), errors
    assert any("no 'pt-PT' string literal" in e for e in errors), errors


def test_test_that_does_not_read_the_fixture_fails(tmp_path):
    mod, runtimes = _toy(
        tmp_path,
        """\
        def test_eu():
            # tests/fixtures/g2p/pt_dialect_parity.json
            assert get_phonemizer("pt-PT").phonemize("noite") == ["n", "o", "j", "t", "ɨ"]
        """,
    )
    errors = mod.check_consumer_rows(tmp_path, _rows(ALPHA, BETA), runtimes)
    assert any("does not read" in e for e in errors), errors


def test_parity_test_named_by_no_row_fails(tmp_path):
    mod, runtimes = _toy(tmp_path)
    _write(tmp_path, "src/beta/tests/test_pt.py", GOOD_TEST)
    errors = mod.check_consumer_rows(tmp_path, _rows(ALPHA, BETA), runtimes)
    assert len(errors) == 1
    assert "src/beta/tests/test_pt.py" in errors[0]


# ------------------------------------------------------------ mirror files


def _mirror_tree(tmp_path: Path):
    mod = _module()
    runtimes = [mod.Runtime("Go G2P", "src/go/phonemize/")]
    _write(
        tmp_path,
        "src/go/phonemize/portuguese.go",
        """\
        package phonemize

        type PortuguesePhonemizer struct{}
        type EuropeanPortuguesePhonemizer struct{}
        """,
    )
    return mod, runtimes


def test_listed_mirror_files_pass(tmp_path):
    mod, runtimes = _mirror_tree(tmp_path)
    table = {"go": "src/go/phonemize/portuguese.go"}
    assert mod.check_runtime_files(tmp_path, table, runtimes) == []


def test_mirror_file_missing_from_runtimes_fails(tmp_path):
    mod, runtimes = _mirror_tree(tmp_path)
    _write(
        tmp_path,
        "src/go/phonemize/portuguese_eu.go",
        "package phonemize\n\nfunc phonemize_european_portuguese() {}\n",
    )
    table = {"go": "src/go/phonemize/portuguese.go"}
    errors = mod.check_runtime_files(tmp_path, table, runtimes)
    assert len(errors) == 1 and "portuguese_eu.go" in errors[0]


def test_dropping_a_runtimes_key_fails(tmp_path):
    mod, runtimes = _mirror_tree(tmp_path)
    errors = mod.check_runtime_files(tmp_path, {}, runtimes)
    assert any("src/go/phonemize/portuguese.go" in e for e in errors), errors


def test_mirror_definition_in_a_comment_does_not_count(tmp_path):
    mod, runtimes = _mirror_tree(tmp_path)
    _write(
        tmp_path,
        "src/go/phonemize/notes.go",
        "package phonemize\n\n// type EuropeanPortuguesePhonemizer struct lives in portuguese.go\n",
    )
    table = {"go": "src/go/phonemize/portuguese.go"}
    assert mod.check_runtime_files(tmp_path, table, runtimes) == []


def test_mirror_file_outside_every_runtime_fails(tmp_path):
    mod, runtimes = _mirror_tree(tmp_path)
    _write(tmp_path, "tools/portuguese.py", "class EuropeanPortuguesePhonemizer: ...\n")
    table = {
        "go": "src/go/phonemize/portuguese.go",
        "tool": "tools/portuguese.py",
    }
    errors = mod.check_runtime_files(tmp_path, table, runtimes)
    assert len(errors) == 1 and "tools/portuguese.py" in errors[0]


def test_missing_mirror_file_fails(tmp_path):
    mod, runtimes = _mirror_tree(tmp_path)
    table = {
        "go": "src/go/phonemize/portuguese.go",
        "gone": "src/go/phonemize/gone.go",
    }
    errors = mod.check_runtime_files(tmp_path, table, runtimes)
    assert len(errors) == 1 and "gone.go" in errors[0]


# ------------------------------------------- language codes at every entry
#
# Issue #1399: the TTS entries that take a language code (CLI --language,
# JSON input, the Voice / session API, the servers, the C API / FFI) took
# ``pt`` alone. Each entry has a test that passes every [language_codes]
# code through it, and a covered row pins all five codes.

ENTRY_POINT_TESTS = {
    "src/python_run/tests/test_cli_language.py",
    "src/python_run/tests/test_voice_language_code.py",
    "src/python/tests/test_infer_onnx_language.py",
    "docker/python-inference/test_openai_api.py",
    "src/rust/piper-core/src/voice.rs",
    "src/rust/piper-cli/tests/test_cli_smoke.rs",
    "src/rust/piper-wasm/src/lib.rs",
    "src/rust/piper-plus-g2p/tests/pt_language_codes.rs",
    "src/go/piperplus/language_code_test.go",
    "src/csharp/PiperPlus.Cli.Tests/LanguageCodeTests.cs",
    "src/cpp/tests/test_language_code.cpp",
    "src/cpp/tests/test_c_api_integration.cpp",
    "src/wasm/openjtalk-web/test/js/test-piper-plus-language-codes.js",
    "android/piper-plus-g2p/src/androidTest/java/com/piperplus/g2p/PtDialectParityTest.kt",
    "tests/PiperPlusG2PTests/PtDialectParityTests.swift",
}

CODES = '["pt", "pt-BR", "pt-br", "pt-PT", "pt-pt"]'
CODES_TOML = '[language_codes]\npt = "pt-BR"\n"pt-BR" = "pt-BR"\n"pt-br" = "pt-BR"\n"pt-PT" = "pt-PT"\n"pt-pt" = "pt-PT"\n'


def _covered(literals: str | None, test: str = "src/alpha/tests/test_pt.py") -> dict:
    row = f'[[consumers]]\nruntime = "Alpha"\nstatus = "covered"\ntest = "{test}"\n'
    row += 'entry_points = ["get_phonemizer"]\n'
    if literals is not None:
        row += f"literals = {literals}\n"
    return tomllib.loads(CODES_TOML + row)


def test_every_entry_point_test_is_a_consumer():
    named = set()
    for row in _contract()["consumers"]:
        if row["status"] != "covered":
            continue
        test = row.get("test", [])
        named |= set(test if isinstance(test, list) else [test])
    assert named >= ENTRY_POINT_TESTS


def test_current_contract_pins_every_code_on_covered_rows():
    assert _module().check_code_literals(ROOT, _contract()) == []


def test_covered_row_with_every_code_passes(tmp_path):
    mod, _ = _toy(tmp_path)
    assert mod.check_code_literals(tmp_path, _covered(CODES)) == []


def test_covered_row_that_misses_an_alias_fails(tmp_path):
    """A row that pins only ``pt`` / ``pt-PT`` does not pin the aliases."""
    mod, _ = _toy(tmp_path)
    errors = mod.check_code_literals(tmp_path, _covered('["pt", "pt-PT"]'))
    assert len(errors) == 1
    assert "pt-BR" in errors[0] and "pt-br" in errors[0] and "pt-pt" in errors[0]


def test_covered_row_without_literals_must_read_the_contract(tmp_path):
    mod, _ = _toy(tmp_path)
    errors = mod.check_code_literals(tmp_path, _covered(None))
    assert len(errors) == 1 and "pt-dialect-contract.toml" in errors[0]
    _write(
        tmp_path,
        "src/alpha/tests/test_pt.py",
        GOOD_TEST + '\nCONTRACT = "docs/spec/pt-dialect-contract.toml"\n',
    )
    assert mod.check_code_literals(tmp_path, _covered(None)) == []


def test_gap_row_need_not_name_every_code(tmp_path):
    mod, _ = _toy(tmp_path)
    contract = tomllib.loads(
        CODES_TOML
        + '[[consumers]]\nruntime = "Alpha"\nstatus = "gap"\nliterals = ["pt-PT"]\n'
        + 'reason = "not yet"\n'
    )
    assert mod.check_code_literals(tmp_path, contract) == []
