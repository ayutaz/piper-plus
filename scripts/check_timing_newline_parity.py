#!/usr/bin/env python3
"""Every runtime must emit timing output with LF, on every platform.

``docs/spec/phoneme-timing-contract.toml`` pins LF --
``[output_formats.tsv].row_separator = "\\n"`` and
``[output_formats.srt].cue_format`` -- so a runtime that lets the platform pick
the separator produces files that byte-differ between Windows and everything
else, for the same model and the same input.

Two runtimes did exactly that, and neither test suite noticed:

* C# used ``StreamWriter.WriteLine`` without assigning ``NewLine``, whose
  default is ``Environment.NewLine`` (CRLF on Windows). The tests normalised
  the difference away -- ``srt.Replace("\\r\\n", "\\n")`` and
  ``lines[N].TrimEnd('\\r')`` -- so the ``windows-latest`` job stayed green.
* The C++ CLI opened the timing file without ``std::ios::binary``, so MSVC's
  text mode translated every ``\\n`` into ``\\r\\n``. The CLI E2E gate excludes
  Windows, so nothing checked the bytes there at all.

A unit test cannot cover this on its own: ``Environment.NewLine`` is already
LF on Linux and macOS, so an output-byte assertion passes on the developer's
machine whether or not the code is correct. What makes the defect detectable
is a check on the MECHANISM -- does the code force LF -- which is what this
gate does, statically, on every platform.

Everything is judged on code, not prose (Issue #1060): comments and Python
docstrings are removed first (``scripts/gate_source.py``), an LF must be a
``\\n`` escape inside a string literal, and the C++ check covers every
``ofstream`` the CLI opens, not only the one named ``timingFile``.

Exit codes: 0 = every runtime forces LF, 1 = at least one relies on the
platform default.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate_source import (  # noqa: E402  (intentional sys.path)
    string_literals,
    strip_comments_and_docstrings,
    strip_comments_and_strings,
)


REPO_ROOT = Path(__file__).resolve().parent.parent

# An LF escape: ``\n`` preceded by an even number of backslashes, so ``\\n``
# (a backslash and an n) does not count.
LF_ESCAPE = re.compile(r"(?<!\\)(?:\\\\)*\\n")

# Per runtime: the file that writes timing output and how LF is forced.
#   lf_literal    -- a string literal in code must contain an LF escape
#   requires      -- every pattern must match the code with comments (and
#                    Python docstrings) removed; string literals are kept
#   forbids       -- no pattern may match the code with string literals
#                    also removed (identifiers such as os.EOL)
#   forbid_imports -- no pattern may match the code with string literals
#                    kept (an import names its module in a string)
RUNTIMES: dict[str, dict[str, object]] = {
    "python": {
        "file": "src/python_run/piper_plus/timing.py",
        "lf_literal": True,
        "requires": [],
        "forbids": [r"\bos\.linesep\b"],
        "note": "LF appears as a literal in the join/format calls",
    },
    "rust": {
        "file": "src/rust/piper-core/src/timing.rs",
        "lf_literal": True,
        "requires": [],
        "forbids": [],
        "note": "LF is a literal inside write!/format! strings",
    },
    "go": {
        "file": "src/go/piperplus/timing.go",
        "lf_literal": True,
        "requires": [],
        "forbids": [],
        "note": "LF is a literal; Go has no platform-dependent newline",
    },
    "js": {
        "file": "src/wasm/openjtalk-web/src/timing.js",
        "lf_literal": True,
        "requires": [],
        "forbids": [r"\bEOL\b"],
        "forbid_imports": [
            r"\brequire\(\s*['\"](?:node:)?os['\"]\s*\)",
            r"\bfrom\s*['\"](?:node:)?os['\"]",
        ],
        "note": "LF is a literal; os.EOL would be platform-dependent",
    },
    "csharp": {
        "file": "src/csharp/PiperPlus.Core/Inference/TimingWriter.cs",
        "lf_literal": False,
        # StreamWriter.NewLine defaults to Environment.NewLine, so the
        # assignment is what makes the output platform-independent.
        # Two independent LF decisions: the StreamWriter (TSV/SRT) and the
        # JSON source-gen context. WriteIndented writes
        # Environment.NewLine, so the JSON path needed its own pin -- caught
        # on windows-latest by a test that passes on macOS.
        "requires": [
            r'\bwriter\.NewLine\s*=\s*"\\n"\s*;',
            r'\[\s*JsonSourceGenerationOptions\s*\([^)]*\bNewLine\s*=\s*"\\n"\s*\)\s*\]',
        ],
        "forbids": [r"\bEnvironment\.NewLine\b"],
        "note": "StreamWriter.NewLine and the JSON options must pin LF",
    },
}

# C# creates four writers; every one of them has to go through the factory,
# and three-of-four would only show up on Windows.
CSHARP_WRITER_FILE = "src/csharp/PiperPlus.Core/Inference/TimingWriter.cs"
CSHARP_WRITER_CREATION = re.compile(r"\bnew\s+(?:System\.IO\.)?StreamWriter\s*\(")
CSHARP_FORCE_LF_CALL = re.compile(
    r"\bForceLf\s*\(\s*new\s+(?:System\.IO\.)?StreamWriter\s*\("
)

# C++: every ofstream the CLI opens must be binary. MSVC's text mode rewrites
# '\n' as "\r\n" on write, and the timing stream is one of several in the
# file -- checking it by name alone missed the others (Issue #1060).
CPP_FILES = ["src/cpp/main.cpp", "src/cpp/cli_output_file.hpp"]
# The stream that --output-timing writes to: an ofstream on this member.
CPP_TIMING_TARGET = "outputTimingPath"
# Since the output-file contract (output-file-contract.toml) the CLI
# renders the timing in memory and writes it with piper_plus::writeOutput, whose
# Windows open (_wopen in cli_output_file.hpp) must ask for _O_BINARY.
CPP_MAIN = "src/cpp/main.cpp"
CPP_WRITER = "src/cpp/cli_output_file.hpp"
CPP_TIMING_ARGS = ("outputTimingGiven", "outputTimingPath")
CPP_WRITE_CALL = re.compile(r"\bwriteOutput\s*\(")
CPP_WOPEN_CALL = re.compile(r"\b_wopen\s*\(")
CPP_OFSTREAM_DECL = re.compile(
    r"\b(?:std\s*::\s*)?(?:basic_)?w?ofstream\b(?:\s*<[^>]*>)?\s*(\w+)?\s*([({;])"
)
CPP_BINARY = re.compile(r"\b(?:std\s*::\s*)?ios(?:_base)?\s*::\s*binary\b")


def _balanced(code: str, open_at: int) -> str:
    """Text between the bracket at ``open_at`` and its match (exclusive)."""
    pairs = {"(": ")", "{": "}"}
    opener = code[open_at]
    closer = pairs[opener]
    depth = 0
    for i in range(open_at, len(code)):
        if code[i] == opener:
            depth += 1
        elif code[i] == closer:
            depth -= 1
            if depth == 0:
                return code[open_at + 1 : i]
    return code[open_at + 1 :]


def _line(code: str, at: int) -> int:
    return code.count("\n", 0, at) + 1


def cpp_problems(rel: str, source: str) -> tuple[list[str], int]:
    """Problems with the ofstreams in one C++ file, and how many it opens.

    Comments and string literals are removed first, so neither a comment
    that still shows ``ios::binary`` nor a path string can satisfy it. A
    default-constructed stream must get ``ios::binary`` in its ``.open(``.
    """
    code = strip_comments_and_strings(source, ".cpp")
    problems: list[str] = []
    opened = 0
    deferred: dict[str, int] = {}
    for m in CPP_OFSTREAM_DECL.finditer(code):
        name = m.group(1) or "<temporary>"
        bracket = m.group(2)
        line = _line(code, m.start())
        if bracket == ";":
            if m.group(1):
                deferred[name] = line
            continue
        args = _balanced(code, m.end() - 1)
        opened += 1
        if not CPP_BINARY.search(args):
            problems.append(
                f"cpp ({rel}:{line}): ofstream {name} is opened without "
                "ios::binary; MSVC text mode writes \\r\\n for every \\n"
            )
    for name, line in deferred.items():
        opens = list(re.finditer(rf"\b{re.escape(name)}\s*\.\s*open\s*\(", code))
        if not opens:
            continue
        for m in opens:
            opened += 1
            args = _balanced(code, m.end() - 1)
            if not CPP_BINARY.search(args):
                problems.append(
                    f"cpp ({rel}:{_line(code, m.start())}): ofstream {name} "
                    "(declared on line "
                    f"{line}) is opened without ios::binary; MSVC text mode "
                    "writes \\r\\n for every \\n"
                )
    return problems, opened


def _cpp_writes_timing(code: str) -> bool:
    """An ofstream constructed or opened on the --output-timing path."""
    for m in CPP_OFSTREAM_DECL.finditer(code):
        if m.group(2) in "({" and CPP_TIMING_TARGET in _balanced(code, m.end() - 1):
            return True
        if m.group(2) == ";" and m.group(1):
            pattern = rf"\b{re.escape(m.group(1))}\s*\.\s*open\s*\("
            for o in re.finditer(pattern, code):
                if CPP_TIMING_TARGET in _balanced(code, o.end() - 1):
                    return True
    return False


def _cpp_writes_timing_through_writer(code: str) -> bool:
    """main.cpp hands the --output-timing path to writeOutput."""
    return any(
        any(arg in _balanced(code, m.end() - 1) for arg in CPP_TIMING_ARGS)
        for m in CPP_WRITE_CALL.finditer(code)
    )


def cpp_writer_problems(rel: str, source: str) -> list[str]:
    """Every _wopen in the writer opens in binary mode."""
    code = strip_comments_and_strings(source, ".cpp")
    calls = list(CPP_WOPEN_CALL.finditer(code))
    if not calls:
        return [
            f"cpp ({rel}): no _wopen call in code; the Windows open mode cannot be checked"
        ]
    return [
        f"cpp ({rel}:{_line(code, m.start())}): _wopen without _O_BINARY; "
        "MSVC text mode writes \\r\\n for every \\n"
        for m in calls
        if "_O_BINARY" not in _balanced(code, m.end() - 1)
    ]


def _has_lf_literal(source: str, suffix: str) -> bool:
    return any(LF_ESCAPE.search(body) for body in string_literals(source, suffix))


def csharp_writer_counts(source: str) -> tuple[int, int]:
    """(StreamWriter construction sites, those wrapped in ForceLf), in code."""
    code = strip_comments_and_strings(source, ".cs")
    return (
        len(CSHARP_WRITER_CREATION.findall(code)),
        len(CSHARP_FORCE_LF_CALL.findall(code)),
    )


def check(root: Path) -> list[str]:
    """One message per runtime that leaves the newline to the platform."""
    failures: list[str] = []

    for runtime, spec in sorted(RUNTIMES.items()):
        rel = str(spec["file"])
        path = root / rel
        if not path.is_file():
            failures.append(f"{runtime}: file not found: {rel}")
            continue
        source = path.read_text(encoding="utf-8", errors="replace")
        # Comments and docstrings removed, string literals kept: the C#
        # pins are an assignment of the literal "\n".
        code = strip_comments_and_docstrings(source, path.suffix)

        if spec["lf_literal"] and not _has_lf_literal(source, path.suffix):
            failures.append(
                f"{runtime} ({rel}): no string literal in code contains an LF "
                f"escape -- {spec['note']}"
            )
        for pattern in spec["requires"]:  # type: ignore[union-attr]
            if not re.search(str(pattern), code):
                failures.append(
                    f"{runtime} ({rel}): missing {pattern!r} in code -- {spec['note']}"
                )
        # Forbidden idioms are checked against code with strings removed too.
        # The C# fix's own doc comment names Environment.NewLine to explain
        # what it replaces, and a naive scan flagged that comment as the
        # defect.
        bare = strip_comments_and_strings(source, path.suffix)
        forbidden = [(p, bare) for p in spec["forbids"]]  # type: ignore[union-attr]
        forbidden += [(p, code) for p in spec.get("forbid_imports", [])]  # type: ignore[union-attr]
        for pattern, target in forbidden:
            if re.search(str(pattern), target):
                failures.append(
                    f"{runtime} ({rel}): uses {pattern!r} in code, which "
                    "resolves to the platform newline"
                )

    # Every C# writer must be wrapped, not just the first one.
    cs_path = root / CSHARP_WRITER_FILE
    if cs_path.is_file():
        created, wrapped = csharp_writer_counts(
            cs_path.read_text(encoding="utf-8", errors="replace")
        )
        if created == 0:
            failures.append(
                f"csharp ({CSHARP_WRITER_FILE}): no StreamWriter construction "
                "site in code; the gate has nothing to check"
            )
        elif created != wrapped:
            failures.append(
                f"csharp ({CSHARP_WRITER_FILE}): {created} StreamWriter "
                f"construction site(s) but {wrapped} wrapped in ForceLf; an "
                "unwrapped writer emits CRLF on Windows only"
            )

    # Every C++ ofstream must be binary, and the timing one must exist.
    for rel in CPP_FILES:
        path = root / rel
        if not path.is_file():
            failures.append(f"cpp: file not found: {rel}")
            continue
        source = path.read_text(encoding="utf-8", errors="replace")
        problems, _ = cpp_problems(rel, source)
        failures += problems
        if rel == CPP_WRITER:
            failures += cpp_writer_problems(rel, source)
        if rel == CPP_MAIN:
            code = strip_comments_and_strings(source, ".cpp")
            if not (
                _cpp_writes_timing(code) or _cpp_writes_timing_through_writer(code)
            ):
                failures.append(
                    f"cpp ({rel}): the --output-timing path ({CPP_TIMING_TARGET}) "
                    "reaches neither an ofstream nor writeOutput in code; the "
                    "timing file's mode cannot be checked"
                )

    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)
    root: Path = args.root

    failures = check(root)
    if failures:
        print(
            f"ERROR: {len(failures)} runtime newline issue(s):",
            file=sys.stderr,
        )
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        print(
            "\nThe contract pins LF for every output format. A runtime that "
            "relies on the platform default produces files that byte-differ "
            "on Windows, and a unit test on Linux/macOS cannot see it.",
            file=sys.stderr,
        )
        return 1

    created, wrapped = csharp_writer_counts(
        (root / CSHARP_WRITER_FILE).read_text(encoding="utf-8", errors="replace")
    )
    opened = sum(
        cpp_problems(rel, (root / rel).read_text(encoding="utf-8", errors="replace"))[1]
        for rel in CPP_FILES
    )
    print(
        f"OK: all {len(RUNTIMES) + 1} runtimes force LF in timing output "
        f"({wrapped}/{created} C# writers wrapped, {opened} C++ ofstream(s) binary)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
