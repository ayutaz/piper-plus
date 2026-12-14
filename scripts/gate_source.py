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
_BACKTICK_SUFFIXES = {".go", ".js", ".ts", ".mjs", ".cjs"}
_C_FAMILY_SUFFIXES = {".c", ".cc", ".cpp", ".h", ".hpp"}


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


def strip_comments_and_strings(source: str, suffix: str) -> str:
    """Remove comments and string / char literals, keeping line structure.

    Each comment becomes a space and each literal becomes ``""``; newlines
    inside either are kept, so ``^``-anchored multiline patterns still see the
    original line starts. Supported: ``.py``, ``.rs``, ``.go``, ``.cs``,
    ``.js``/``.ts``, and the C family. Any other suffix is scanned as C-like
    (``//``, ``/* */``, ``"``, ``'``).

    Still heuristic, in the safe direction for a presence gate: a JS regex
    literal containing a quote, or a nested Rust block comment, can hide a
    line of real code (stricter); it cannot make prose look like code.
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
            out.append('""' + "\n" * source.count("\n", i, end))
            i = end
            continue
        out.append(source[i])
        i += 1
    return "".join(out)
