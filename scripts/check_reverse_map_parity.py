#!/usr/bin/env python3
"""Every runtime must implement the phoneme-ID reverse map (issue #656).

`docs/spec/phoneme-timing-contract.toml` `[reverse_map]` specifies how phoneme
IDs are turned back into display names: first-wins on collision, and PUA
characters (U+E000..U+F8FF) without an explicit name rendered as `U+XXXX`.

Rust and Go shipped without it. Their CLIs emitted positional placeholders --
`ph_0`, `ph_1`, ... and `p0`, `p1`, ... -- so the timing output could not
identify phonemes at all, which makes it useless for lip-sync or subtitles, and
disagrees with the four runtimes that do resolve names. The placeholders also
HID a second defect: with no real phoneme names in the output, nobody could see
that Rust was synthesizing its own SSML wrapper as speech for short inputs
(#694).

This gate asserts, per runtime, that the implementation file:

  1. exists,
  2. contains the PUA range bounds as code (``0xE000`` / ``'\\uE000'``, so
     the fallback branch is present),
  3. contains a ``U+`` format string with a 4-digit uppercase hex directive,
  4. uses the first-wins guard idiom declared in the contract INSIDE the
     reverse-map function.

Matching is done on source with comments and Python docstrings removed
(``gate_source``), and each idiom is matched in the shape it has in code, so
prose cannot satisfy a check: before #1055 the Python docstring's
"U+E000..U+F8FF" and doctest ``'U+E019'`` kept the gate green with the PUA
branch deleted, and ``TryAdd`` / ``emplace`` counted anywhere in the file.

It is a presence check, not a behaviour check: the values are pinned by each
runtime's own unit tests (Python doctests, `timing::tests` in Rust,
`TestBuildPhonemeIDReverseMap_*` in Go, and the JS/C#/C++ suites). What this
gate prevents is a runtime being added -- or reverted -- WITHOUT the map, which
is the state Rust and Go were in.

A second section checks the Rust/Go CLI WIRING. Having the map is not enough:
the CLI has to decide whether the id list actually lines up with the durations,
and fall back to placeholders when it does not. That decision first landed
inline in each CLI's main(), where no test and no CI step executed either
branch -- exactly the blind spot that let the original bug ship. So the gate
requires the decision to live in the shared, unit-tested helper
(`resolve_timing_tokens` / `ResolveTimingTokens`) -- guard, placeholder and
builtin-PUA default inside that helper's body --, requires the CLI to call it,
forbids the CLI from rebuilding the reverse map itself, and requires the named
tests for both branches to be declared as tests (``#[test] fn`` /
``func TestX(t *testing.T)``), not merely named somewhere.

Exit codes: 0 = every runtime implements it, 1 = at least one does not.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from gate_source import (  # noqa: E402
    string_literals,
    strip_comments_and_docstrings,
    strip_comments_and_strings,
)


def _idiom(text: str) -> re.Pattern[str]:
    """Literal idiom, any run of whitespace matching any run of whitespace."""
    return re.compile(r"\s+".join(re.escape(part) for part in text.split()))


# file -> function that builds the reverse map + the first-wins idiom that
# must appear INSIDE it. `function` is a regex for the DECLARATION (a call
# site would select the wrong block), matched on comment- and string-free
# code; the body is the brace block after it (or, for Python, the
# def's AST extent). An idiom elsewhere in the file does not count: `TryAdd` /
# `emplace` in an unrelated member satisfied the old whole-file search.
RUNTIMES: dict[str, dict[str, object]] = {
    "python": {
        "file": "src/python_run/piper_plus/timing.py",
        "function": "build_phoneme_id_reverse_map",
        "first_wins": _idiom("if phoneme_id not in reverse_map"),
        "first_wins_label": "if phoneme_id not in reverse_map",
    },
    "rust": {
        "file": "src/rust/piper-core/src/timing.rs",
        "function": r"\bfn\s+build_phoneme_id_reverse_map\b",
        "first_wins": re.compile(r"\.entry\s*\([^;]*?\)\s*\.or_insert_with\s*\("),
        "first_wins_label": ".entry(..).or_insert_with(",
    },
    "go": {
        "file": "src/go/piperplus/timing.go",
        "function": r"^func\s+BuildPhonemeIDReverseMap\s*\(",
        "first_wins": _idiom("if _, exists := reverse[id]; !exists"),
        "first_wins_label": "if _, exists := reverse[id]; !exists",
    },
    "js": {
        "file": "src/wasm/openjtalk-web/src/timing.js",
        "function": r"\bfunction\s+buildPhonemeIdToTokenMap\s*\(",
        "first_wins": _idiom("!(id in reverse)"),
        "first_wins_label": "!(id in reverse)",
    },
    "csharp": {
        "file": "src/csharp/PiperPlus.Core/Inference/TimingWriter.cs",
        "function": r"\bstatic\b[^;{}=()]*\bBuildReverseIdMap\s*\(",
        "first_wins": re.compile(r"\breverse\s*\.\s*TryAdd\s*\("),
        "first_wins_label": "reverse.TryAdd(",
    },
    "cpp": {
        # The map moved out of piper.cpp into an ORT-free header so tests
        # could reach it (issue #703). Pointing at piper.cpp was also how the
        # `U+` check went vacuous: piper.cpp's isClosingPunctuation documents
        # its cases as "// U+0029 Right Parenthesis", which satisfied a bare
        # search for "U+" while C++ had no U+XXXX fallback at all.
        "file": "src/cpp/timing_helpers.hpp",
        "function": r"^buildPhonemeIdToStringMap\s*\(",
        # `.emplace(` only: `emplace_back(` is a different operation.
        "first_wins": re.compile(r"\.\s*emplace\s*\("),
        "first_wins_label": ".emplace(",
    },
}

# Hex literals as code: 0xE000 / 0xe000 (Python, Rust, Go, JS, C++) or the C#
# char escape '\uE000'. Matched on comment- and docstring-free source, so the
# "U+E000..U+F8FF" prose that every runtime carries cannot satisfy it.
PUA_LOWER = re.compile(r"(?:\b0x|\\u)e000\b", re.IGNORECASE)
PUA_UPPER = re.compile(r"(?:\b0x|\\u)f8ff\b", re.IGNORECASE)
# A string literal that STARTS with "U+" followed by a 4-digit uppercase hex
# directive: f"U+{..:04X}", "U+{:04X}", "U+%04X", "U+{0:X4}", or the JS
# template `U+${...toUpperCase().padStart(4, "0")}`. A message that merely
# mentions "U+" does not match.
PUA_FORMAT = re.compile(
    r"^U\+(?:%04X|\{[^{}]*:04X\}|\{\d+:X4\}|\$\{.*toUpperCase\(\).*padStart\(\s*4\b.*\})",
    re.DOTALL,
)

# The token-resolution decision must live in the shared helper, not inline in
# the CLI. `forbidden_in_cli` is what inlining looks like: if the CLI builds the
# reverse map itself, it is making the alignment decision again in untested
# code. `tests` are required by name AS TEST DECLARATIONS so deleting them --
# or demoting them to helpers -- fails the gate rather than silently reducing
# coverage to zero.
#
# `guard`, `placeholder` and `pua_default` must appear inside the helper's
# body. `placeholder` contains a string literal, so it is matched on code with
# comments removed but strings kept; everything else on comment- and
# string-free code.
CLI_WIRING: dict[str, dict[str, object]] = {
    "rust": {
        "helper_file": "src/rust/piper-core/src/timing.rs",
        "helper_decl": r"\bpub\s+fn\s+resolve_timing_tokens\s*[(<]",
        "helper_label": "pub fn resolve_timing_tokens(",
        "guard": "duration_count > 0",
        "placeholder": 'format!("ph_{}", i)',
        # The bare name would also match the function DEFINITION, making this
        # check vacuous (caught by mutation: replacing the call kept the gate
        # green). Pin the assignment at the call site.
        "pua_default": "builtin = builtin_pua_names();",
        # The text timing moved from the CLI into PiperVoice::synthesize_with_timing
        # (#1503); the CLI calls that, so the wiring is checked there.
        "cli_file": "src/rust/piper-core/src/voice.rs",
        "cli_call": "timing::resolve_timing_tokens(",
        "forbidden_in_cli": ["build_phoneme_id_reverse_map("],
        "test_file": "src/rust/piper-core/src/timing.rs",
        "test_decl": r"#\[test\]\s*(?:#\[[^\]]*\]\s*)*fn\s+{name}\s*\(",
        "tests": [
            "resolve_timing_tokens_uses_real_phonemes_when_aligned",
            "resolve_timing_tokens_falls_back_when_counts_differ",
            "resolve_timing_tokens_treats_zero_durations_as_unresolved",
            "resolve_timing_tokens_uses_builtin_pua_names_by_default",
            "builtin_pua_names_cover_the_fixed_table",
        ],
    },
    "go": {
        "helper_file": "src/go/piperplus/timing.go",
        "helper_decl": r"^func\s+ResolveTimingTokens\s*\(",
        "helper_label": "func ResolveTimingTokens(",
        "guard": "durationCount > 0",
        "placeholder": 'fmt.Sprintf("ph_%d", i)',
        # Same vacuity trap as Rust: the bare name matches `func
        # BuiltinPUANames()`. Pin the assignment at the call site.
        "pua_default": "pua = BuiltinPUANames()",
        "cli_file": "src/go/cmd/piper-plus/main.go",
        "cli_call": "piperplus.ResolveTimingTokens(",
        "forbidden_in_cli": ["BuildPhonemeIDReverseMap("],
        "test_file": "src/go/piperplus/timing_test.go",
        "test_decl": r"^func\s+{name}\s*\(\s*\w+\s+\*testing\.T\s*\)",
        "tests": [
            "TestResolveTimingTokens_UsesRealPhonemesWhenAligned",
            "TestResolveTimingTokens_FallsBackWhenCountsDiffer",
            "TestResolveTimingTokens_TreatsZeroDurationsAsUnresolved",
            "TestResolveTimingTokens_UsesBuiltinPUANamesByDefault",
            "TestBuiltinPUANames_CoversTheFixedTable",
        ],
    },
}


def read(rel: str) -> str | None:
    path = REPO_ROOT / rel
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8", errors="replace")


def _line_of(text: str, index: int) -> int:
    return text.count("\n", 0, index)


def _brace_body_lines(bare: str, decl: str) -> tuple[int, int] | None:
    """0-based (first, last) lines of the brace block after ``decl``.

    ``bare`` is comment- and string-free code, so a brace inside a literal or a
    comment cannot unbalance the count. Line numbers are shared by every
    gate_source view of the same file, so the range can be applied to the
    strings-kept view as well.
    """
    m = re.search(decl, bare, re.MULTILINE)
    if not m:
        return None
    open_at = bare.find("{", m.end())
    if open_at == -1:
        return None
    depth = 0
    for i in range(open_at, len(bare)):
        if bare[i] == "{":
            depth += 1
        elif bare[i] == "}":
            depth -= 1
            if depth == 0:
                return _line_of(bare, m.start()), _line_of(bare, i)
    return None


def _python_body_lines(source: str, name: str) -> tuple[int, int] | None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
        ):
            return node.lineno - 1, (node.end_lineno or node.lineno) - 1
    return None


def _lines(text: str, span: tuple[int, int]) -> str:
    return "\n".join(text.split("\n")[span[0] : span[1] + 1])


def check_runtime(runtime: str, spec: dict[str, object]) -> list[str]:
    """Problems with one runtime's reverse map; empty when it is complete."""
    rel = str(spec["file"])
    path = REPO_ROOT / rel
    if not path.is_file():
        return [f"{runtime}: file not found: {rel}"]

    raw = path.read_text(encoding="utf-8", errors="replace")
    suffix = path.suffix
    code = strip_comments_and_docstrings(raw, suffix)
    bare = strip_comments_and_strings(raw, suffix)
    problems: list[str] = []

    if not PUA_LOWER.search(code) or not PUA_UPPER.search(code):
        problems.append(
            "no PUA range (U+E000..U+F8FF) bounds in code, so the "
            "[reverse_map.pua_handling] fallback cannot be implemented"
        )
    if not any(PUA_FORMAT.match(body) for body in string_literals(raw, suffix)):
        problems.append(
            "no 'U+' output format (a string literal starting 'U+' with a "
            "4-digit uppercase hex directive) for unmapped PUA characters"
        )

    function = str(spec["function"])
    if suffix == ".py":
        span = _python_body_lines(raw, function)
    else:
        span = _brace_body_lines(bare, function)
    label = str(spec["first_wins_label"])
    if span is None:
        problems.append(f"reverse-map function {function!r} not found")
    elif not spec["first_wins"].search(_lines(bare, span)):  # type: ignore[union-attr]
        problems.append(
            f"no first-wins guard (expected {label!r} inside the reverse-map "
            "function); a collision would then resolve non-deterministically"
        )

    return [f"{runtime} ({rel}): {problem}" for problem in problems]


def check_cli_wiring() -> list[str]:
    """Rust/Go: the alignment decision must be shared and unit-tested."""
    failures: list[str] = []

    for runtime, spec in sorted(CLI_WIRING.items()):
        helper_rel = str(spec["helper_file"])
        cli_rel = str(spec["cli_file"])
        test_rel = str(spec["test_file"])

        helper = read(helper_rel)
        cli = read(cli_rel)
        tests = read(test_rel)
        for rel, source in ((helper_rel, helper), (cli_rel, cli), (test_rel, tests)):
            if source is None:
                failures.append(f"{runtime}: file not found: {rel}")
        if helper is None or cli is None or tests is None:
            continue

        helper_suffix = Path(helper_rel).suffix
        helper_bare = strip_comments_and_strings(helper, helper_suffix)
        helper_code = strip_comments_and_docstrings(helper, helper_suffix)
        cli_bare = strip_comments_and_strings(cli, Path(cli_rel).suffix)
        tests_bare = strip_comments_and_strings(tests, Path(test_rel).suffix)

        problems: list[str] = []

        decl_label = str(spec["helper_label"])
        span = _brace_body_lines(helper_bare, str(spec["helper_decl"]))
        if span is None:
            problems.append(
                f"{helper_rel}: no shared helper (expected {decl_label!r}); the "
                "alignment decision would be inline in the CLI, where no test "
                "reaches either branch"
            )
        else:
            body_bare = _lines(helper_bare, span)
            body_code = _lines(helper_code, span)
            guard = str(spec["guard"])
            if not _idiom(guard).search(body_bare):
                problems.append(
                    f"{helper_rel}: no zero-duration guard (expected {guard!r} in "
                    f"{decl_label!r}); an empty id list trivially matches a "
                    "duration count of 0, so the helper would report a broken "
                    "result as resolved"
                )
            placeholder = str(spec["placeholder"])
            if not _idiom(placeholder).search(body_code):
                problems.append(
                    f"{helper_rel}: no {placeholder!r} fallback label in "
                    f"{decl_label!r}; Rust and Go must agree on the placeholder "
                    "spelling"
                )
            pua_default = str(spec["pua_default"])
            if not _idiom(pua_default).search(body_bare):
                problems.append(
                    f"{helper_rel}: {decl_label!r} does not fall back to "
                    f"{pua_default!r}; without the builtin PUA table, multi-char "
                    "tokens (a:, cl, N_m, ky, ?!) come out as U+E0xx and disagree "
                    "with Python canonical, C# and C++ -- 79 of 173 ids on the "
                    "in-tree model"
                )

        call = str(spec["cli_call"])
        if not re.search(r"\b" + _idiom(call).pattern, cli_bare):
            problems.append(
                f"{cli_rel}: does not call {call!r}; the CLI must delegate the "
                "decision to the tested helper"
            )
        for forbidden in spec["forbidden_in_cli"]:  # type: ignore[union-attr]
            if re.search(r"\b" + _idiom(str(forbidden)).pattern, cli_bare):
                problems.append(
                    f"{cli_rel}: contains {forbidden!r}; resolving ids in the "
                    "CLI re-introduces the untested inline decision"
                )

        test_decl = str(spec["test_decl"])
        for test_name in spec["tests"]:  # type: ignore[union-attr]
            pattern = test_decl.replace("{name}", re.escape(str(test_name)))
            if not re.search(pattern, tests_bare, re.MULTILINE):
                problems.append(
                    f"{test_rel}: missing test {test_name!r}; the branch it "
                    "covers would go unexercised"
                )

        if problems:
            failures.extend(f"{runtime} {problem}" for problem in problems)
        else:
            print(f"  OK: {runtime} CLI wiring -- {cli_rel} -> {helper_rel}")

    return failures


def main() -> int:
    failures: list[str] = []

    for runtime, spec in sorted(RUNTIMES.items()):
        problems = check_runtime(runtime, spec)
        if problems:
            failures.extend(problems)
        else:
            print(f"  OK: {runtime} -- {spec['file']}")

    failures.extend(check_cli_wiring())

    if failures:
        print(
            f"\nERROR: reverse map missing or incomplete in {len(failures)} place(s):",
            file=sys.stderr,
        )
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        print(
            "\nA runtime without the reverse map emits positional placeholders "
            "instead of phoneme names (issue #656).",
            file=sys.stderr,
        )
        return 1

    print(
        f"OK: all {len(RUNTIMES)} runtimes implement the phoneme-ID reverse map, "
        f"and {len(CLI_WIRING)} CLI(s) delegate token resolution to a tested helper"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
