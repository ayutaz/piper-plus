"""Tests for scripts/gate_source.py helpers added for issue #1055.

The presence gates use these helpers so that a comment, a docstring or an
assertion message that merely mentions an idiom cannot stand in for the code.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from gate_source import (  # noqa: E402
    count_test_functions,
    names_path_literal,
    strip_comments_and_docstrings,
    strip_comments_and_strings,
    string_literals,
)


# --- strip_comments_and_docstrings ------------------------------------------


PY_SOURCE = '''"""Module doc: os.environ.get("PIPER_PLUS_DISABLE_WARMUP")."""
import os


def load():
    """Reads PIPER_PLUS_DISABLE_CACHE."""
    "a bare string statement is prose too"
    value = os.environ.get("A#B")  # os.environ.get("IN_COMMENT")
    return value, "tests/fixtures/x.json"
'''


def test_python_docstrings_and_comments_go_strings_stay():
    code = strip_comments_and_docstrings(PY_SOURCE, ".py")
    assert "PIPER_PLUS_DISABLE_WARMUP" not in code
    assert "PIPER_PLUS_DISABLE_CACHE" not in code
    assert "bare string statement" not in code
    assert "IN_COMMENT" not in code
    # A '#' inside a string does not start a comment.
    assert 'os.environ.get("A#B")' in code
    assert '"tests/fixtures/x.json"' in code


def test_line_numbers_are_kept():
    code = strip_comments_and_docstrings(PY_SOURCE, ".py")
    assert code.count("\n") == PY_SOURCE.count("\n")
    assert code.split("\n")[7].strip().startswith("value = os.environ.get")


def test_unparsable_python_falls_back_to_line_start_triple_quotes():
    source = 'def broken(:\n    """environ.get("X")"""\n    y = "kept"\n'
    code = strip_comments_and_docstrings(source, ".py")
    assert 'environ.get("X")' not in code
    assert '"kept"' in code


def test_non_ascii_before_a_docstring_does_not_shift_the_span():
    source = 'x = "é"; y = 1\ndef f():\n    """doc NAME"""\n    return "NAME"\n'
    code = strip_comments_and_docstrings(source, ".py")
    assert "doc NAME" not in code
    assert 'return "NAME"' in code


@pytest.mark.parametrize(
    ("suffix", "source"),
    [
        (".cs", '/// <summary>File.ReadAllText("x")</summary>\nvar a = "keep";'),
        (".rs", '//! include_str!("x")\n/* include_str!("x") */ let a = "keep";'),
        (".go", '// os.ReadFile("x")\na := "keep"'),
        (".js", '/** readFileSync("x") */\nconst a = "keep";'),
        (".kt", '// asset("x")\nval a = "keep"'),
        (".swift", '/// Data(contentsOf: "x")\nlet a = "keep"'),
    ],
)
def test_comments_go_in_other_languages(suffix, source):
    code = strip_comments_and_docstrings(source, suffix)
    assert '"x"' not in code
    assert '"keep"' in code


def test_comment_marker_inside_a_string_is_not_a_comment():
    code = strip_comments_and_docstrings('let url = "http://example.com"; // gone\n', ".rs")
    assert '"http://example.com"' in code
    assert "gone" not in code


# --- Kotlin / Swift literals --------------------------------------------------


def test_kotlin_raw_string_and_char_literal():
    source = 'val a = """raw "q" $x"""\nval c = \'"\'\nval d = "plain"'
    assert string_literals(source, ".kt") == ['raw "q" $x', '"', "plain"]


def test_swift_raw_and_multiline_strings():
    source = 'let a = #"raw "q" x"#\nlet b = """\nmulti\n"""\nlet c = "it\'s"'
    assert string_literals(source, ".swift") == ['raw "q" x', "\nmulti\n", "it's"]


def test_swift_raw_string_hides_comment_markers():
    code = strip_comments_and_strings('let a = #"// not a comment"#; let b = 1 // real', ".swift")
    assert "not a comment" not in code
    assert "let b = 1" in code
    assert "real" not in code


# --- string_literals -----------------------------------------------------------


def test_string_literals_skip_comments_and_docstrings():
    assert string_literals(PY_SOURCE, ".py") == ["A#B", "tests/fixtures/x.json"]


def test_string_literals_cpp_raw_and_rust_raw():
    assert string_literals('auto s = R"xx(a "b")xx";', ".cpp") == ['a "b"']
    assert string_literals('let s = r#"a "b""#;', ".rs") == ['a "b"']


# --- names_path_literal --------------------------------------------------------


@pytest.mark.parametrize(
    ("suffix", "source"),
    [
        (".py", 'FIXTURE = ROOT / "tests" / "fixtures" / "g2p" / "cases.json"'),
        (".go", 'readRepoJSON(t, "tests/fixtures/g2p/cases.json", &f)'),
        (".cs", 'LoadJson("tests", "fixtures", "g2p", "cases.json");'),
        (".cpp", 'std::ifstream in(kRoot + "/tests/fixtures/g2p/cases.json");'),
        (".kt", 'val json = asset("cases.json")'),
        (".swift", 'let data = try json("tests/fixtures/g2p/cases.json")'),
        (".js", 'readFileSync(join(ROOT, "tests", "fixtures", "g2p", "cases.json"), "utf-8")'),
        (".rs", 'let p = root.join("tests/fixtures/g2p/cases.json");'),
    ],
)
def test_path_literal_counts(suffix, source):
    assert names_path_literal(source, suffix, "cases.json")


@pytest.mark.parametrize(
    ("suffix", "source"),
    [
        # Issue #1055: the load is gone, prose and a failure message remain.
        (
            ".go",
            '// Reads tests/fixtures/g2p/cases.json\nfailures = append(failures, label+" remove it from cases.json")',
        ),
        (".py", '"""Reads ``tests/fixtures/g2p/cases.json``."""\nx = 1'),
        (".cs", "/// Reads <c>tests/fixtures/g2p/cases.json</c>\nvar x = 1;"),
        (".cpp", 'throw std::runtime_error("cannot open cases.json");'),
        # Another file whose name ends the same way is not this one.
        (".rs", 'let p = "tests/fixtures/g2p/other_cases.json";'),
    ],
)
def test_prose_or_message_does_not_count(suffix, source):
    assert not names_path_literal(source, suffix, "cases.json")


# --- count_test_functions ------------------------------------------------------


@pytest.mark.parametrize(
    ("suffix", "source", "expected"),
    [
        (".py", "def test_a():\n    pass\nasync def test_b():\n    pass\ndef helper():\n    pass\n", 2),
        (".rs", "#[test]\nfn a() {}\n#[tokio::test]\nasync fn b() {}\n", 2),
        (".go", "func TestA(t *testing.T) {}\nfunc helper(t *testing.T) {}\n", 1),
        (".cs", "[Fact]\npublic void A() {}\n[Theory]\n[InlineData(1)]\npublic void B(int x) {}\n", 2),
        (".js", 'describe("x", () => {\n  it("a", () => {});\n  test("b", () => {});\n});\n', 2),
        (".kt", "@Test\nfun a() {}\n", 1),
        (".swift", "func testA() {}\nfunc helper() {}\n", 1),
        (".cpp", "TEST(Suite, A) {}\nTEST_F(Fixture, B) {}\n", 2),
    ],
)
def test_count_test_functions(suffix, source, expected):
    assert count_test_functions(source, suffix) == expected


@pytest.mark.parametrize(
    ("suffix", "source"),
    [
        (".go", "// Package tests.\n// func TestA(t *testing.T) used to live here.\npackage x\n"),
        (".py", '"""def test_a(): pass"""\n# def test_b(): pass\n'),
        (".cs", '/// [Fact] public void A()\nvar s = "[Fact]";\n'),
        (".js", '// it("a", () => {})\nconst s = "it(";\n'),
        (".rs", '//! #[test]\nlet s = "#[test]";\n'),
    ],
)
def test_tests_only_in_comments_or_strings_count_zero(suffix, source):
    assert count_test_functions(source, suffix) == 0


def test_count_test_functions_rejects_an_unknown_suffix():
    with pytest.raises(ValueError, match=r"\.txt"):
        count_test_functions("TEST(a, b)", ".txt")
