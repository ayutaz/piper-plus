"""Source-text helpers shared by the cross-runtime presence gates.

A gate that greps source for an idiom must not be satisfiable by PROSE. That
is not hypothetical: `check_reverse_map_parity.py` asserted that C++ emits
`U+XXXX` for unnamed PUA codepoints, and the assertion passed for years
because `isClosingPunctuation` annotates its cases as
`// U+0029  Right Parenthesis` -- while C++ had no such fallback at all
(issue #656, C++ half). The inverse bites too: a gate that BANS an idiom will
fire on a comment explaining why that idiom was rejected.

Both are fixed the same way -- strip comments before matching.
"""

from __future__ import annotations

import ast
import re


# Comment syntax per file extension.
LINE_COMMENT_PREFIXES: dict[str, tuple[str, ...]] = {
    ".py": ("#",),
    ".rs": ("//",),
    ".go": ("//",),
    ".js": ("//",),
    ".ts": ("//",),
    ".cs": ("//",),
    ".c": ("//",),
    ".cpp": ("//",),
    ".h": ("//",),
    ".hpp": ("//",),
    ".cc": ("//",),
    ".mjs": ("//",),
    ".cjs": ("//",),
    ".kt": ("//",),
    ".kts": ("//",),
    ".swift": ("//",),
    ".toml": ("#",),
}

_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)


def strip_comments(source: str, suffix: str) -> str:
    """Remove line and block comments so prose cannot satisfy a code check.

    Deliberately crude: string literals are not tracked, so a ``//`` inside a
    string is also dropped. That direction is safe for a presence gate -- it
    can only make the gate stricter, never let a missing implementation
    through. A gate that BANS an idiom is likewise only made stricter, because
    the ban is evaluated against less text, not more.

    An unknown extension falls back to treating both ``#`` and ``//`` as
    comment starts, which is the conservative choice for the same reason.
    """
    prefixes = LINE_COMMENT_PREFIXES.get(suffix, ("#", "//"))
    if suffix != ".py":
        source = _BLOCK_COMMENT.sub(" ", source)
    out: list[str] = []
    for line in source.split("\n"):
        cut = len(line)
        for prefix in prefixes:
            idx = line.find(prefix)
            if idx != -1:
                cut = min(cut, idx)
        out.append(line[:cut])
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Comments AND string literals
# ---------------------------------------------------------------------------
#
# strip_comments() leaves string literals alone, and for Python it leaves
# docstrings alone. That is enough for an idiom gate, but not for a gate that
# asks "does this file DEFINE function X?": a docstring example such as
# ``def synthesize_stream(...)`` or a Rust ``r#"pub fn ..."#`` fixture would
# satisfy it. strip_comments_and_strings() walks the text once and removes
# both, so a ``//`` inside a string does not cut code and a quote inside a
# comment does not open a string. Issue #1046.

_IDENT_CHAR = re.compile(r"[A-Za-z0-9_]")
_RUST_RAW_STRING = re.compile(r'b?r(#*)"')
_RUST_CHAR = re.compile(r"'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F]{1,6}\}|.)|[^\\'\n])'")
_CPP_RAW_STRING = re.compile(r'(?:u8|u|U|L)?R"([^()\\\s"]{0,16})\(')
_SWIFT_RAW_STRING = re.compile(r'(#+)("""|")')
_BACKTICK_SUFFIXES = {".go", ".js", ".ts", ".mjs", ".cjs"}
_C_FAMILY_SUFFIXES = {".c", ".cc", ".cpp", ".h", ".hpp"}
_KOTLIN_SUFFIXES = {".kt", ".kts"}


def _scan_quoted(source: str, start: int, quote: str, multiline: bool) -> int:
    """Index just past a backslash-escaped literal opened at ``start``.

    A single-line literal that reaches a newline unterminated ends there, so a
    stray quote damages one line at most instead of inverting the rest of the
    file into "string".
    """
    i = start + len(quote)
    n = len(source)
    while i < n:
        ch = source[i]
        if ch == "\\":
            i += 2
            continue
        if source.startswith(quote, i):
            return i + len(quote)
        if ch == "\n" and not multiline:
            return i
        i += 1
    return n


def _literal_end(source: str, i: int, suffix: str) -> int | None:
    """End index of a string / char literal starting at ``i``, else None."""
    ch = source[i]
    prev_is_ident = i > 0 and bool(_IDENT_CHAR.match(source[i - 1]))

    if suffix == ".py":
        for triple in ('"""', "'''"):
            if source.startswith(triple, i):
                return _scan_quoted(source, i, triple, multiline=True)
        if ch in "\"'":
            return _scan_quoted(source, i, ch, multiline=False)
        return None

    if suffix == ".rs":
        if ch in "rb" and not prev_is_ident:
            m = _RUST_RAW_STRING.match(source, i)
            if m:
                close = '"' + m.group(1)
                end = source.find(close, m.end())
                return len(source) if end == -1 else end + len(close)
        if ch == '"':
            return _scan_quoted(source, i, '"', multiline=True)
        if ch == "'":
            m = _RUST_CHAR.match(source, i)
            return m.end() if m else None  # otherwise a lifetime: 'a
        return None

    if suffix == ".cs":
        if source.startswith('"""', i):
            k = 3
            while source.startswith('"', i + k):
                k += 1
            end = source.find('"' * k, i + k)
            return len(source) if end == -1 else end + k
        # @"..." / $@"..." / @$"...": no escapes, "" is a literal quote.
        if ch == '"' and "@" in source[max(0, i - 2) : i]:
            j = i + 1
            while j < len(source):
                if source.startswith('""', j):
                    j += 2
                    continue
                if source[j] == '"':
                    return j + 1
                j += 1
            return len(source)
        if ch in "\"'":
            return _scan_quoted(source, i, ch, multiline=False)
        return None

    if suffix in _KOTLIN_SUFFIXES:
        if source.startswith('"""', i):
            # Kotlin raw string: no escapes, ends at the first """.
            end = source.find('"""', i + 3)
            return len(source) if end == -1 else end + 3
        if ch in "\"'":
            return _scan_quoted(source, i, ch, multiline=False)
        return None

    if suffix == ".swift":
        # #"..."# / #"""..."""#: a backslash only escapes with the same
        # number of #, so scan straight to the closing delimiter.
        if ch == "#":
            m = _SWIFT_RAW_STRING.match(source, i)
            if not m:
                return None
            close = m.group(2) + m.group(1)
            end = source.find(close, m.end())
            return len(source) if end == -1 else end + len(close)
        if source.startswith('"""', i):
            return _scan_quoted(source, i, '"""', multiline=True)
        if ch == '"':
            return _scan_quoted(source, i, '"', multiline=False)
        return None  # ' is not a quote in Swift

    if suffix in _C_FAMILY_SUFFIXES and ch in "uULR" and not prev_is_ident:
        m = _CPP_RAW_STRING.match(source, i)
        if m:
            close = ")" + m.group(1) + '"'
            end = source.find(close, m.end())
            return len(source) if end == -1 else end + len(close)

    if ch == "`" and suffix in _BACKTICK_SUFFIXES:
        # Go raw strings have no escapes; JS templates do. Either way the
        # whole literal (including any ${...}) is dropped -- stricter.
        if suffix == ".go":
            end = source.find("`", i + 1)
            return len(source) if end == -1 else end + 1
        return _scan_quoted(source, i, "`", multiline=True)
    if ch in "\"'":
        return _scan_quoted(source, i, ch, multiline=False)
    return None


def _scan(source: str, suffix: str, *, keep_strings: bool) -> str:
    """Drop comments, and string literals unless ``keep_strings``.

    Newlines inside a dropped span are kept so line numbers and ``^``
    anchors still line up with the original text.
    """
    line_prefix = "#" if suffix == ".py" else "//"
    has_block = suffix != ".py"
    out: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        if source.startswith(line_prefix, i):
            end = source.find("\n", i)
            end = n if end == -1 else end
            out.append(" ")
            i = end
            continue
        if has_block and source.startswith("/*", i):
            end = source.find("*/", i + 2)
            end = n if end == -1 else end + 2
            out.append(" " + "\n" * source.count("\n", i, end))
            i = end
            continue
        end = _literal_end(source, i, suffix)
        if end is not None:
            if keep_strings:
                out.append(source[i:end])
            else:
                out.append('""' + "\n" * source.count("\n", i, end))
            i = end
            continue
        out.append(source[i])
        i += 1
    return "".join(out)


def strip_comments_and_strings(source: str, suffix: str) -> str:
    """Remove comments and string / char literals, keeping line structure.

    Each comment becomes a space and each literal becomes ``""``; newlines
    inside either are kept, so ``^``-anchored multiline patterns still see the
    original line starts. Supported: ``.py``, ``.rs``, ``.go``, ``.cs``,
    ``.js``/``.ts``, ``.kt``, ``.swift`` and the C family. Any other suffix is
    scanned as C-like (``//``, ``/* */``, ``"``, ``'``).

    Still heuristic, in the safe direction for a presence gate: a JS regex
    literal containing a quote, or a nested Rust block comment, can hide a
    line of real code (stricter); it cannot make prose look like code.
    """
    return _scan(source, suffix, keep_strings=False)


# ---------------------------------------------------------------------------
# Comments and docstrings, string literals kept
# ---------------------------------------------------------------------------
#
# Some gates look for a call whose ARGUMENT is a string: ``environ.get("NAME"``,
# ``readRepoJSON(t, ".../cases.json"``. strip_comments_and_strings() would
# erase the argument, and strip_comments() keeps Python docstrings (and cuts a
# ``#`` inside a string). strip_comments_and_docstrings() removes comments
# with the string-aware scanner, removes Python docstrings and other bare
# string statements, and keeps every other literal verbatim. Issue #1055.


def _python_docstring_spans(source: str) -> list[tuple[int, int]] | None:
    """Character spans of string-only expression statements, or None.

    A docstring is the common case, but any bare string statement is prose.
    None when the source does not parse; the caller then falls back to a
    textual rule.
    """
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    lines = source.split("\n")
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line) + 1)

    def char_index(lineno: int, byte_col: int) -> int:
        line = lines[lineno - 1]
        return starts[lineno - 1] + len(
            line.encode("utf-8")[:byte_col].decode("utf-8", "ignore")
        )

    spans: list[tuple[int, int]] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, (str, bytes))
            and node.end_lineno is not None
            and node.end_col_offset is not None
        ):
            spans.append(
                (
                    char_index(node.lineno, node.col_offset),
                    char_index(node.end_lineno, node.end_col_offset),
                )
            )
    return spans


_PY_BARE_TRIPLE = re.compile(r'^[ \t]*[rRbBuU]{0,2}("""|\'\'\')', re.MULTILINE)


def _blank(source: str, spans: list[tuple[int, int]]) -> str:
    out: list[str] = []
    pos = 0
    for start, end in sorted(spans):
        if start < pos:
            continue
        out.append(source[pos:start])
        out.append("\n" * source.count("\n", start, end))
        pos = end
    out.append(source[pos:])
    return "".join(out)


def strip_comments_and_docstrings(source: str, suffix: str) -> str:
    """Remove comments (and Python docstrings); keep other string literals.

    For ``.py``, every string-only expression statement is removed -- module,
    class and function docstrings, and any other bare string. If the file does
    not parse, a triple-quoted string that starts a line is treated as one.
    Other suffixes: comments only (``///`` C# XML doc and ``/** */`` JSDoc are
    comments). Newlines are kept, so line numbers still match.
    """
    if suffix == ".py":
        spans = _python_docstring_spans(source)
        if spans is None:
            spans = []
            for m in _PY_BARE_TRIPLE.finditer(source):
                quote_at = m.start(1)
                end = _scan_quoted(source, quote_at, m.group(1), multiline=True)
                spans.append((m.start(), end))
        source = _blank(source, spans)
    return _scan(source, suffix, keep_strings=True)


def string_literals(source: str, suffix: str) -> list[str]:
    """Raw text of the string literals in code, quotes and prefixes removed.

    Literals in comments and Python docstrings are not returned. Escapes are
    not decoded: the text is what appears between the delimiters.
    """
    code = strip_comments_and_docstrings(source, suffix)
    literals: list[str] = []
    i = 0
    n = len(code)
    while i < n:
        end = _literal_end(code, i, suffix)
        if end is None:
            i += 1
            continue
        literals.append(_literal_body(code[i:end]))
        i = end
    return literals


_CPP_RAW_BODY = re.compile(r'^(?:u8|u|U|L)?R"([^()\\\s"]{0,16})\(')
_LITERAL_OPEN = re.compile(r'^[A-Za-z@$]*(#*)("""|\'\'\'|"|\'|`)')


def _literal_body(literal: str) -> str:
    """Text between a literal's delimiters (escapes left as written)."""
    m = _CPP_RAW_BODY.match(literal)
    if m:
        close = ")" + m.group(1) + '"'
        end = len(literal) - len(close) if literal.endswith(close) else len(literal)
        return literal[m.end() : end]
    m = _LITERAL_OPEN.match(literal)
    if not m:
        return literal
    close = m.group(2) + m.group(1)
    body = literal[m.end() :]
    return (
        body[: -len(close)]
        if body.endswith(close) and len(body) >= len(close)
        else body
    )


def names_path_literal(source: str, suffix: str, filename: str) -> bool:
    """True when code names ``filename`` as a path, not just in prose.

    Matches a string literal (outside comments and Python docstrings) that is
    exactly ``filename`` or ends in ``/filename``, with no whitespace --
    ``"known_divergences.json"``, ``"tests/fixtures/g2p/cases.json"``. A
    message such as ``"remove it from known_divergences.json"`` does not
    count, so deleting the line that loads a fixture is caught even when an
    assertion message still mentions the file.
    """
    for body in string_literals(source, suffix):
        if any(c.isspace() for c in body):
            continue
        if body == filename or body.endswith("/" + filename):
            return True
    return False


# Test declarations per suffix, matched against strip_comments_and_strings()
# output (so the patterns cannot match inside a comment or a string).
_TEST_DECLARATIONS: dict[str, re.Pattern[str]] = {
    ".py": re.compile(r"^[ \t]*(?:async[ \t]+)?def[ \t]+test\w*[ \t]*\(", re.MULTILINE),
    ".rs": re.compile(r"#\[(?:tokio::)?test\]"),
    ".go": re.compile(
        r"^func[ \t]+Test\w*[ \t]*\([ \t]*\w+[ \t]+\*testing\.T[ \t]*\)", re.MULTILINE
    ),
    ".cs": re.compile(r"\[[ \t]*(?:Fact|Theory|Test|TestMethod|TestCase)\b"),
    ".js": re.compile(r"(?<![\w.$])(?:it|test)(?:\.only)?[ \t]*\("),
    ".kt": re.compile(r"@Test\b"),
    ".swift": re.compile(r"\bfunc[ \t]+test\w*[ \t]*\("),
}
for _alias, _base in (
    (".mjs", ".js"),
    (".cjs", ".js"),
    (".ts", ".js"),
    (".kts", ".kt"),
):
    _TEST_DECLARATIONS[_alias] = _TEST_DECLARATIONS[_base]
for _c in _C_FAMILY_SUFFIXES:
    _TEST_DECLARATIONS[_c] = re.compile(r"\b(?:TEST|TEST_F|TEST_P|TYPED_TEST)[ \t]*\(")


def count_test_functions(source: str, suffix: str) -> int:
    """Number of test declarations in code (comments and strings removed).

    Python ``def test_*``, Rust ``#[test]``, Go ``func TestX(t *testing.T)``,
    C# ``[Fact]``/``[Theory]``, JS ``it(``/``test(``, Kotlin ``@Test``,
    Swift ``func test*(``, GoogleTest ``TEST(``/``TEST_F(``. A header comment
    that only describes tests counts zero. Unknown suffix: ValueError.
    """
    try:
        pattern = _TEST_DECLARATIONS[suffix]
    except KeyError:
        raise ValueError(f"no test declaration pattern for {suffix!r}") from None
    return len(pattern.findall(strip_comments_and_strings(source, suffix)))
