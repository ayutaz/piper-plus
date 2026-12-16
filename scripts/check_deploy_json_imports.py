#!/usr/bin/env python3
"""Every relative JSON-module import in a deploy bundle must resolve (#733).

GitHub Pages returns its 404 HTML for a missing path, so a JSON module that
was not copied into the bundle fails with

    Loading JSON module from ".../g2p/data/sv_function_words.json" was blocked
    because of a disallowed MIME type ("text/html").

and the page breaks at runtime -- `deploy-pages` itself succeeds, which is why
the demo sat unusable until a user reported it.

`deploy-webassembly-demo.yml` already has a pre-deploy gate whose comment says
exactly this ("Pages 404s are silent"), but its list of required files is
hand-maintained. It listed `deploy/g2p/src/index.js` and was never updated
when `detect.js` started importing `../data/sv_function_words.json`, so the
gate passed on a bundle that could not load.

This script DERIVES the requirement from the source instead: it scans the
bundle's JavaScript for relative JSON-module imports and asserts each one
resolves inside the bundle. A new import cannot silently 404 because nobody
remembered to extend a list.

Every way an ES module can name a JSON file is covered (#1058):

    import x from "./a.json" with { type: "json" }   static (also `assert`)
    export { default as x } from "./a.json"          re-export
    import "./a.json" with { type: "json" }          side effect, no binding
    import("./a.json", { with: { type: "json" } })   dynamic

The dynamic form is how `en/cmudict.js` and `zh/pinyin-dict.js` load their
data; before #1058 only the first two were seen, and those bundles were right
only because the workflow happens to copy all of `g2p/data/`. The source is
tokenized rather than grepped, so an import written inside a comment (JSDoc's
`{import('./x.js').T}`, a commented-out line) is not counted, and a `//`
inside a string or a regex literal does not hide the code after it.

A dynamic import whose specifier is computed (`import(`./${lang}.json`)`)
cannot be resolved here, so it fails: passing it would be the same silence.
A specifier that resolves outside the bundle fails too -- the file may exist
in the CI checkout, but it is not uploaded, so Pages still 404s it.

Only RELATIVE specifiers are checked. A bare specifier ("pkg/data.json") is
resolved by an import map, which the workflow's "Validate import maps" step
covers.

Usage:  check_deploy_json_imports.py <bundle-dir>
Exit:   0 = every import resolves, 1 = at least one does not, 2 = bad usage
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

# After one of these, `/` starts a regex literal rather than a division.
_REGEX_AFTER_KEYWORDS = frozenset(
    {
        "return", "typeof", "instanceof", "in", "of", "new", "delete", "void",
        "throw", "case", "do", "else", "yield", "await",
    }
)  # fmt: skip


@dataclass
class Token:
    kind: str  # "name" | "num" | "punct" | "str" | "template" | "regex"
    value: str
    line: int
    # Templates only: False once a `${...}` substitution is seen.
    literal: bool = True


def _is_name_char(char: str) -> bool:
    return char.isalnum() or char in "_$" or ord(char) > 127


def _regex_allowed(prev: Token | None) -> bool:
    if prev is None:
        return True
    if prev.kind in ("num", "str", "template", "regex"):
        return False
    if prev.kind == "name":
        return prev.value in _REGEX_AFTER_KEYWORDS
    return prev.value not in (")", "]", "}")


def tokenize(text: str) -> list[Token]:
    """Split JavaScript into tokens, dropping comments.

    Enough of the lexical grammar to tell code from comments, strings,
    template literals and regex literals -- not a parser. A template
    substitution's expression is tokenized as code; the template token itself
    is marked non-literal.
    """
    tokens: list[Token] = []
    # One entry per open `${`: the brace depth at which it closes and the
    # template token it belongs to.
    templates: list[tuple[int, Token]] = []
    depth = 0
    i, n, line = 0, len(text), 1
    if text.startswith("#!"):
        i = text.find("\n") if "\n" in text else n

    def read_template(pos: int, token: Token) -> int:
        """Read template text from `pos`; return the index after it."""
        nonlocal line
        parts: list[str] = []
        while pos < n:
            char = text[pos]
            if char == "\\" and pos + 1 < n:
                parts.append(text[pos + 1])
                pos += 2
                continue
            if char == "`":
                token.value += "".join(parts)
                return pos + 1
            if char == "$" and text.startswith("${", pos):
                token.value += "".join(parts) + "${"
                token.literal = False
                templates.append((depth, token))
                return pos + 2
            if char == "\n":
                line += 1
            parts.append(char)
            pos += 1
        token.value += "".join(parts)
        return n

    while i < n:
        char = text[i]
        if char == "\n":
            line += 1
            i += 1
            continue
        if char.isspace():
            i += 1
            continue
        if text.startswith("//", i):
            end = text.find("\n", i)
            i = n if end < 0 else end
            continue
        if text.startswith("/*", i):
            end = text.find("*/", i + 2)
            end = n if end < 0 else end + 2
            line += text.count("\n", i, end)
            i = end
            continue
        prev = tokens[-1] if tokens else None
        if char in "'\"":
            parts: list[str] = []
            j = i + 1
            while j < n and text[j] != char and text[j] != "\n":
                if text[j] == "\\" and j + 1 < n:
                    if text[j + 1] == "\n":
                        line += 1
                    parts.append(text[j + 1])
                    j += 2
                    continue
                parts.append(text[j])
                j += 1
            tokens.append(Token("str", "".join(parts), line))
            i = j + 1
            continue
        if char == "`":
            token = Token("template", "", line)
            tokens.append(token)
            i = read_template(i + 1, token)
            continue
        if char == "/" and _regex_allowed(prev):
            j, in_class = i + 1, False
            while j < n and text[j] != "\n":
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == "[":
                    in_class = True
                elif text[j] == "]":
                    in_class = False
                elif text[j] == "/" and not in_class:
                    break
                j += 1
            if j < n and text[j] == "/":
                j += 1
                while j < n and _is_name_char(text[j]):
                    j += 1  # flags
                tokens.append(Token("regex", text[i:j], line))
                i = j
                continue
            # Unterminated on this line: not a regex after all.
        if _is_name_char(char):
            j = i + 1
            while j < n and _is_name_char(text[j]):
                j += 1
            kind = "num" if char.isdigit() else "name"
            tokens.append(Token(kind, text[i:j], line))
            i = j
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            if templates and templates[-1][0] == depth:
                _, token = templates.pop()
                token.value += "}"
                i = read_template(i + 1, token)
                continue
            depth -= 1
        tokens.append(Token("punct", char, line))
        i += 1
    return tokens


@dataclass
class JsonImport:
    spec: str | None  # None when the specifier is computed
    line: int
    form: str
    text: str = ""


def _is_json(spec: str) -> bool:
    return spec.split("?", 1)[0].split("#", 1)[0].endswith(".json")


def _literal(token: Token) -> str | None:
    if token.kind == "str" or (token.kind == "template" and token.literal):
        return token.value
    return None


def find_json_imports(text: str) -> list[JsonImport]:
    """Every JSON-module import in `text`, relative or not."""
    tokens = tokenize(text)
    found: list[JsonImport] = []
    for k, tok in enumerate(tokens):
        if tok.kind != "name" or tok.value not in ("import", "from"):
            continue
        if k > 0 and tokens[k - 1].value in (".", "?."):
            continue  # obj.import(...) / obj.from(...): a member, not syntax
        nxt = tokens[k + 1] if k + 1 < len(tokens) else None
        if nxt is None:
            continue
        spec = _literal(nxt)
        if spec is not None:
            # `import "x"` (side effect) or `... from "x"` (static/re-export)
            if _is_json(spec):
                form = "side-effect" if tok.value == "import" else "static"
                found.append(JsonImport(spec, nxt.line, form))
            continue
        if tok.value != "import" or nxt.value != "(":
            continue
        # Dynamic import: collect the first argument up to `,` or the
        # matching `)`.
        arg: list[Token] = []
        nest = 0
        for t in tokens[k + 2 :]:
            if t.kind == "punct" and t.value in "([{":
                nest += 1
            elif t.kind == "punct" and t.value in ")]}":
                if nest == 0:
                    break
                nest -= 1
            elif t.kind == "punct" and t.value == "," and nest == 0:
                break
            arg.append(t)
        if len(arg) == 1 and _literal(arg[0]) is not None:
            if _is_json(arg[0].value):
                found.append(JsonImport(arg[0].value, arg[0].line, "dynamic"))
            continue
        # Computed specifier: unresolvable here. Flag it only when it
        # visibly names JSON, so `import(url)` in generated glue stays quiet.
        if any(t.kind in ("str", "template") and ".json" in t.value for t in arg):
            shown = " ".join(t.value if t.kind != "str" else repr(t.value) for t in arg)
            found.append(JsonImport(None, tok.line, "dynamic", shown))
    return found


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"usage: {Path(argv[0]).name} <bundle-dir>", file=sys.stderr)
        return 2

    bundle = Path(argv[1])
    if not bundle.is_dir():
        print(f"ERROR: not a directory: {bundle}", file=sys.stderr)
        return 2

    sources = sorted(bundle.rglob("*.js"))
    root = bundle.resolve()
    missing: list[str] = []
    checked = 0

    for source in sources:
        text = source.read_text(encoding="utf-8", errors="replace")
        rel = source.relative_to(bundle)
        seen: set[str] = set()
        for imp in find_json_imports(text):
            if imp.spec is None:
                checked += 1
                missing.append(
                    f"{rel}:{imp.line} {imp.form} import({imp.text}) -> the "
                    "specifier is computed, so whether it is in the bundle "
                    "cannot be checked; import each JSON file by a literal path"
                )
                continue
            if not imp.spec.startswith(("./", "../")) or imp.spec in seen:
                continue  # bare specifier: import-map territory
            seen.add(imp.spec)
            checked += 1
            path = imp.spec.split("?", 1)[0].split("#", 1)[0]
            resolved = (source.parent / path).resolve()
            if not resolved.is_relative_to(root):
                missing.append(
                    f"{rel}:{imp.line} {imp.form} import {imp.spec!r} -> "
                    f"{resolved} is outside the bundle, so it is not uploaded"
                )
            elif not resolved.is_file():
                missing.append(
                    f"{rel}:{imp.line} {imp.form} import {imp.spec!r} -> "
                    f"{resolved} does not exist in the bundle"
                )

    if missing:
        print("Deploy JSON-module imports: FAIL")
        for line in missing:
            print(f"  - {line}")
        print()
        print(
            "Pages serves its 404 HTML for a missing path, so the browser "
            "rejects the module on MIME type and the page breaks at runtime "
            "(issue #733). Copy the file into the bundle."
        )
        return 1

    # Anti-vacuity: a bundle whose JS was not copied, or a regex that stopped
    # matching, would report success having verified nothing. The demo does
    # have such an import, so zero is a signal that this check went blind.
    if checked == 0:
        print("Deploy JSON-module imports: FAIL")
        print(
            f"  - scanned {len(sources)} .js file(s) in {bundle} and found no "
            "relative JSON-module import at all"
        )
        print()
        print(
            "The bundle is expected to contain at least one (g2p's detect.js "
            "imports ../data/sv_function_words.json). Zero means either the "
            "JavaScript was not copied into the bundle or this check's "
            "pattern no longer matches -- both hide exactly what it guards."
        )
        return 1

    print(
        f"Deploy JSON-module imports: OK "
        f"({checked} relative import(s) across {len(sources)} .js file(s))"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
