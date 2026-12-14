#!/usr/bin/env python3
"""Detect numeric test-threshold relaxation in a diff (goalpost moving).

Background (2026-08-10; the full analysis is
docs/design/zero-shot-noise-root-cause-pqmf.md on the research branch
feat/zero-shot-v8-dataset-scaling):
    PR #320 introduced a PQMF filter bank whose reconstruction SNR should have
    been ~60 dB but measured 7-8 dB due to an implementation bug. Instead of
    comparing against a reference implementation, the acceptance criterion was
    relaxed from "-90 dB residual aliasing" to "SNR > 5 dB" and the measured
    value was documented as the "theoretical limit". The mislabeled threshold
    survived 15 months and every MB-iSTFT model trained since carries audible
    aliasing noise that only surfaces in multi-speaker zero-shot synthesis.

This gate makes that failure mode loud: whenever a diff *weakens* a numeric
assertion threshold in a Python test file, it fails unless the change carries
an explicit justification marker. The pre-commit hook checks the staged diff;
CI checks the pull request's diff with ``--base <base commit>``, so a commit
made without the hook is caught before merge.

Detected relaxation patterns (removed line vs added line in the same hunk,
matching once numbers, string literals, comments and the ``assert`` message
are masked out):

    assert snr > 50          ->  assert snr > 5          # lower floor
    assert err < 1e-6        ->  assert err < 1e-3       # higher ceiling
    pytest.approx(x, abs=1e-6) -> pytest.approx(x, abs=1e-2)   # wider tolerance
    assertAlmostEqual(..., places=7) -> places=3               # fewer places
    np.testing.assert_allclose(a, b, atol=1e-6) -> atol=1e-2  # wider tolerance
    torch.testing.assert_close / math.isclose / np.allclose  (same kwargs)
    assert_array_almost_equal(..., decimal=6) -> decimal=2     # fewer decimals
    self.assertLess(err, 1e-6) -> 1e-2 / assertGreater(snr, 50) -> 5
            atol=1e-4,       ->          atol=1e-1,      # kwarg on its own line
    tol = {"atol": 1e-6}     ->  tol = {"atol": 1e-3}    # dict-literal kwargs
    TOLERANCE_MS = 1e-6      ->  TOLERANCE_MS = 1.0      # tolerance constant
    MIN_SNR_DB = 60          ->  MIN_SNR_DB = 5          # floor constant

Lines checked: those naming an assertion (``assert``, ``assert_*``,
``assertXxx``, ``approx``, ``allclose``, ``isclose``), those carrying known
tolerance keywords, function-specific positional tolerance slots, and
threshold-like variables/constants. Generic ``threshold=`` / ``limit=``
arguments to unknown helpers are deliberately not interpreted because their
floor/ceiling meaning is ambiguous. Bare
``*_THRESHOLD`` direction is inferred from comparisons in the new file; if no
unique direction can be proven with an AST ``Compare`` and exact ``Name``, it
remains conservative and is not compared.

Removed assertions: when a hunk removes more assertion lines than it adds,
the removed ones without a counterpart are reported as a warning. Warnings do
not change the exit code.

Escape hatch (required justification):
    Add a comment on (or within 2 added/context lines above) the changed
    line:

        # threshold-relaxed: <why, including reference-implementation comparison>

    The justification must reference evidence, not convenience. Empty or
    whitespace-only justifications are rejected.

Scope: every Python file below ``tests/`` (including nested helper modules),
plus conventional ``test_*.py`` / ``*_test.py`` paths. Production code and
other languages remain out of scope.

Exit codes:
    0 -- no unjustified relaxation found (warnings may still be printed)
    1 -- at least one unjustified relaxation
    2 -- git diff failed (for example an unknown --base), so nothing was checked
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
from pathlib import Path


TEST_FILE_RE = re.compile(
    r"(^|/)tests?/.*\.py$|(^|/)test_[^/]*\.py$|(^|/)[^/]*_test\.py$"
)

# Comparison thresholds: capture (operator, number). Only numeric literals.
_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
CMP_RE = re.compile(rf"([<>]=?)\s*({_NUM})\b")
# Tolerance kwargs (also the ``"atol": 1e-6`` dict form): wider = relaxation.
_TOL_NAMES = r"abs|rel|atol|rtol|tol|delta|abs_tol|rel_tol|nulp|maxulp|max_ulp"
TOL_RE = re.compile(
    rf"(?<![\w.])[\"']?({_TOL_NAMES})[\"']?\s*(?:=|:)\s*({_NUM})(?![\w.])"
)
# Digit-count kwargs (assertAlmostEqual places, numpy decimal / significant):
# fewer = relaxation.
PLACES_RE = re.compile(
    rf"(?<![\w.])[\"']?(places|decimal|significant)[\"']?\s*(?:=|:)\s*({_NUM})(?![\w.])"
)
# unittest positional thresholds: the last number in the call.
ASSERT_CMP_CALL_RE = re.compile(r"\bassert(Less|Greater)(?:Equal)?\s*\(")
# Threshold-like variable assignment: ``NAME = N`` or ``name: float = N``.
CONST_RE = re.compile(
    rf"^\s*(_*[A-Za-z][A-Za-z0-9_]*)\s*(?::\s*[A-Za-z_][\w.]*)?\s*=\s*({_NUM})\s*$"
)

# Positional tolerance slots after the required value arguments. These are
# intentionally explicit: a number in an arbitrary helper call is not a test
# threshold merely because it happens to be positional.
POSITIONAL_TOLERANCE_SLOTS = {
    "approx": {1: "rel", 2: "abs"},
    "assert_allclose": {2: "rtol", 3: "atol"},
    "allclose": {2: "rtol", 3: "atol"},
    "isclose": {2: "rtol", 3: "atol"},
}

# Name tokens that say which way a constant is weaker.
_CEILING_TOKENS = {"TOL", "TOLERANCE", "ATOL", "RTOL", "EPS", "EPSILON",
                   "ERR", "ERROR", "MARGIN"}
_FLOOR_TOKENS = {"SNR", "PLACES", "DECIMAL", "DECIMALS"}
_THRESHOLD_TOKENS = {"THRESHOLD", "THRESH"}
_FLOOR_QUALIFIERS = {"MIN", "MINIMUM", "LOWER", "FLOOR"}
_CEILING_QUALIFIERS = {"MAX", "MAXIMUM", "UPPER", "CEIL", "CEILING"}

JUSTIFICATION_RE = re.compile(r"#\s*threshold-relaxed:\s*(\S.*)$")

# Lines that name an assertion or a closeness check.
ASSERT_HINT_RE = re.compile(r"assert|\bapprox\b|allclose|isclose")
# Lines that are an assertion (for the removed-assertion warning).
ASSERTION_RE = re.compile(r"(?<![\w.])assert\b|assert\w*\s*\(|\bapprox\s*\(")

_STRING_RE = re.compile(
    r"(?i:[rbfu]{0,2})(?:\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*')"
)


_KEPT_STRING_RE = re.compile(
    rf"(?:\"|')(?:{_TOL_NAMES}|places|decimal|significant)(?:\"|')"
)


def _empty_string(m: re.Match[str]) -> str:
    # Keep a bare tolerance name (the key of ``{"atol": 1e-6}``).
    return m.group(0) if _KEPT_STRING_RE.fullmatch(m.group(0)) else '""'


def _code(line: str) -> str:
    """The line with string literals emptied and the comment removed.

    Strings go first so a ``#`` inside a string is not taken for a comment,
    and so an assertion message or a number inside one is never compared.
    Comments go so adding any trailing comment (even an empty justification
    marker) does not change the pairing key.
    """
    code = _STRING_RE.sub(_empty_string, line)
    return re.sub(r"#.*$", "", code)


def _strip_assert_message(code: str) -> str:
    """``assert cond, msg`` -> ``assert cond`` (top-level comma only)."""
    stripped = code.lstrip()
    if not re.match(r"assert\b", stripped):
        return code
    depth = 0
    for i, ch in enumerate(stripped):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            return code[: len(code) - len(stripped) + i]
    return code


def _core(line: str) -> str:
    """What is compared: code without strings, comment or assert message."""
    return _strip_assert_message(_code(line))


def _mask_numbers(line: str) -> str:
    """Normalise a changed line so removed/added versions pair up."""
    code = re.sub(r"\s+", " ", _core(line).strip())
    code = code.replace("<=", "<").replace(">=", ">")
    return re.sub(_NUM, "§", code)


def _constant_direction(name: str) -> str | None:
    """'ceiling' (larger is weaker), 'floor' (smaller is weaker), or None."""
    tokens = set(name.strip("_").upper().split("_"))
    if tokens & _FLOOR_TOKENS:
        return "floor"
    if tokens & _CEILING_TOKENS:
        return "ceiling"
    if tokens & _THRESHOLD_TOKENS:
        if tokens & _FLOOR_QUALIFIERS:
            return "floor"
        if tokens & _CEILING_QUALIFIERS:
            return "ceiling"
    return None


def _split_call_args(text: str) -> list[str]:
    """Split one call's argument text at top-level commas."""
    args: list[str] = []
    start = 0
    depth = 0
    for index, char in enumerate(text):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "," and depth == 0:
            args.append(text[start:index].strip())
            start = index + 1
    args.append(text[start:].strip())
    return args


def _positional_tolerances(line: str) -> dict[str, float]:
    """Return numeric positional tolerance arguments in one source line."""
    result: dict[str, float] = {}
    code = _code(line)
    call = re.search(r"\b(assert_allclose|allclose|isclose|approx)\s*\((.*)\)", code)
    if not call:
        return result
    function = call.group(1)
    slots = POSITIONAL_TOLERANCE_SLOTS[function]
    for position, arg in enumerate(_split_call_args(call.group(2))):
        if position not in slots or "=" in arg:
            continue
        match = re.fullmatch(_NUM, arg.strip())
        if match:
            result[slots[position]] = float(match.group(0))
    return result


def _threshold_direction_from_source(name: str, source: str | None) -> str | None:
    """Infer a bare threshold's direction from comparisons in its new file."""
    direction = _constant_direction(name)
    if direction is not None:
        return direction
    if not source:
        return None
    directions: set[str] = set()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare) or len(node.ops) != 1:
            continue
        operator = node.ops[0]
        if isinstance(node.left, ast.Name) and node.left.id == name:
            if isinstance(operator, (ast.Gt, ast.GtE)):
                directions.add("ceiling")
            elif isinstance(operator, (ast.Lt, ast.LtE)):
                directions.add("floor")
        elif (
            len(node.comparators) == 1
            and isinstance(node.comparators[0], ast.Name)
            and node.comparators[0].id == name
        ):
            if isinstance(operator, (ast.Lt, ast.LtE)):
                directions.add("ceiling")
            elif isinstance(operator, (ast.Gt, ast.GtE)):
                directions.add("floor")
    return directions.pop() if len(directions) == 1 else None


def _is_candidate(line: str) -> bool:
    code = _code(line)
    if ASSERT_HINT_RE.search(code) or TOL_RE.search(code) or PLACES_RE.search(code):
        return True
    m = CONST_RE.match(code)
    if not m:
        return False
    tokens = set(m.group(1).strip("_").upper().split("_"))
    return bool(tokens & (_CEILING_TOKENS | _FLOOR_TOKENS | _THRESHOLD_TOKENS))


def _parse_hunks(diff_text: str):
    """Yield (file, [(kind, text), ...]) per hunk.

    kind is '-', '+', or ' ' (context). Line numbers are not tracked; hunk
    locality is all the pairing logic needs. A deleted file (``+++
    /dev/null``) is reported under its ``--- a/`` path.
    """
    current_file = None
    old_file = None
    # ``--- `` / ``+++ `` are file headers only before a file's first ``@@``;
    # inside a hunk they are a removed ``-- ...`` / added ``++ ...`` line.
    in_header = True
    hunk: list[tuple[str, str]] = []
    for raw in diff_text.splitlines():
        if raw.startswith("diff --git "):
            # Flush the previous file's trailing hunk BEFORE switching files —
            # otherwise its lines leak into the next file's first hunk and
            # violations get attributed to the wrong path.
            if current_file and hunk:
                yield current_file, hunk
            hunk = []
            current_file = None
            old_file = None
            in_header = True
        elif in_header and raw.startswith("--- "):
            old_file = raw[6:] if raw.startswith("--- a/") else None
        elif in_header and raw.startswith("+++ "):
            current_file = raw[6:] if raw.startswith("+++ b/") else old_file
        elif raw.startswith("@@"):
            if current_file and hunk:
                yield current_file, hunk
            hunk = []
            in_header = False
        elif not in_header and raw[:1] in ("-", "+", " "):
            if current_file is not None:
                hunk.append((raw[:1], raw[1:]))
    if current_file and hunk:
        yield current_file, hunk


def _last_number(code: str) -> float | None:
    nums = re.findall(rf"(?<![\w.]){_NUM}(?![\w.])", code)
    return float(nums[-1]) if nums else None


def _is_relaxed(old_line: str, new_line: str, source: str | None = None) -> bool:
    """True if new_line weakens any numeric threshold present in old_line."""
    old_code, new_code = _core(old_line), _core(new_line)
    old_c, new_c = CONST_RE.match(old_code), CONST_RE.match(new_code)
    if old_c and new_c and old_c.group(1) == new_c.group(1):
        direction = _threshold_direction_from_source(new_c.group(1), source)
        old_v, new_v = float(old_c.group(2)), float(new_c.group(2))
        if direction == "ceiling" and new_v > old_v:
            return True
        if direction == "floor" and new_v < old_v:
            return True
    old_call = ASSERT_CMP_CALL_RE.search(old_code)
    new_call = ASSERT_CMP_CALL_RE.search(new_code)
    if old_call and new_call and old_call.group(1) == new_call.group(1):
        old_v = _last_number(old_code[old_call.end():])
        new_v = _last_number(new_code[new_call.end():])
        if old_v is not None and new_v is not None:
            if old_call.group(1) == "Less" and new_v > old_v:
                return True
            if old_call.group(1) == "Greater" and new_v < old_v:
                return True
    old_positional = _positional_tolerances(old_code)
    new_positional = _positional_tolerances(new_code)
    for name, old_value in old_positional.items():
        new_value = new_positional.get(name)
        if new_value is not None and new_value > old_value:
            return True
    for pattern, direction in ((CMP_RE, "cmp"), (TOL_RE, "tol"), (PLACES_RE, "places")):
        old_m = pattern.findall(old_code)
        new_m = pattern.findall(new_code)
        if not old_m or len(old_m) != len(new_m):
            continue
        for om, nm in zip(old_m, new_m):
            if direction == "cmp":
                op_old, val_old = om
                op_new, val_new = nm
                if op_old[0] != op_new[0]:
                    continue
                old_v, new_v = float(val_old), float(val_new)
                # `x > N`: smaller N is weaker. `x < N`: larger N is weaker.
                if op_old[0] == ">" and new_v < old_v:
                    return True
                if op_old[0] == "<" and new_v > old_v:
                    return True
            elif om[0] != nm[0]:
                continue
            elif direction == "tol":
                if float(nm[1]) > float(om[1]):
                    return True
            elif direction == "places":
                if float(nm[1]) < float(om[1]):
                    return True
    return False


def _has_justification(hunk: list[tuple[str, str]], added_idx: int) -> str | None:
    """Return justification text if the added line (or up to 2 added/context
    lines directly above it; removed lines are skipped and not counted)
    carries a non-empty threshold-relaxed marker."""
    seen = 0
    for j in range(added_idx, -1, -1):
        kind, text = hunk[j]
        if kind == "-":
            continue
        m = JUSTIFICATION_RE.search(text)
        if m and m.group(1).strip():
            return m.group(1).strip()
        seen += 1
        if seen > 2:
            break
    return None


_MAX_WARNING_LINES = 5


def _exact(text: str) -> str:
    return re.sub(r"\s+", " ", _core(text).strip())


def _pair(removed, added):
    """Pair removed and added lines one to one within each masked key.

    Lines that are unchanged once strings, comments and messages are dropped
    cancel out first; the rest pair up in order. Without this, a hunk that
    moves ``< 0.1`` / ``< 0.5`` / ``< 2.0`` assertions of three different
    tests would pair ``< 0.1`` with ``< 2.0`` and report a relaxation that
    did not happen.
    """
    groups: dict[str, tuple[list, list]] = {}
    for item in removed:
        groups.setdefault(_mask_numbers(item[1]), ([], []))[0].append(item)
    for item in added:
        key = _mask_numbers(item[1])
        if key in groups:
            groups[key][1].append(item)
    for rs, as_ in groups.values():
        rs, as_ = list(rs), list(as_)
        for r in list(rs):
            match = next((a for a in as_ if _exact(a[1]) == _exact(r[1])), None)
            if match is not None:
                rs.remove(r)
                as_.remove(match)
        yield from zip(rs, as_)


def analyze_diff(
    diff_text: str, sources: dict[str, str] | None = None
) -> tuple[list[str], list[str]]:
    """Return (violations, warnings) for a unified diff."""
    violations: list[str] = []
    warnings: list[str] = []
    for path, hunk in _parse_hunks(diff_text):
        if not TEST_FILE_RE.search(path):
            continue
        removed = [
            (i, text) for i, (kind, text) in enumerate(hunk)
            if kind == "-" and _is_candidate(text)
        ]
        added = [
            (i, text) for i, (kind, text) in enumerate(hunk)
            if kind == "+" and _is_candidate(text)
        ]
        added_keys = {_mask_numbers(atext) for _, atext in added}
        source = (sources or {}).get(path)
        for (_, rtext), (ai, atext) in _pair(removed, added):
            if not _is_relaxed(rtext, atext, source):
                continue
            if _has_justification(hunk, ai):
                continue
            violations.append(
                f"{path}: threshold relaxed without justification:\n"
                f"    - {rtext.strip()}\n"
                f"    + {atext.strip()}"
            )

        removed_asserts = [
            text for kind, text in hunk
            if kind == "-" and ASSERTION_RE.search(_code(text))
        ]
        added_asserts = [
            text for kind, text in hunk
            if kind == "+" and ASSERTION_RE.search(_code(text))
        ]
        if len(removed_asserts) > len(added_asserts):
            unpaired = [
                text for text in removed_asserts
                if _mask_numbers(text) not in added_keys
            ]
            if unpaired:
                shown = "\n".join(
                    f"    - {text.strip()}" for text in unpaired[:_MAX_WARNING_LINES]
                )
                more = len(unpaired) - _MAX_WARNING_LINES
                if more > 0:
                    shown += f"\n    ... and {more} more"
                warnings.append(
                    f"{path}: {len(unpaired)} assertion(s) removed without a "
                    f"counterpart:\n{shown}"
                )
    return violations, warnings


def check_diff(diff_text: str, sources: dict[str, str] | None = None) -> list[str]:
    """Unjustified relaxations (these fail the gate)."""
    return analyze_diff(diff_text, sources)[0]


def check_diff_warnings(diff_text: str) -> list[str]:
    """Removed assertions without a counterpart (reported, never fail)."""
    return analyze_diff(diff_text)[1]


def _load_new_sources(paths: set[str], *, staged: bool) -> dict[str, str]:
    """Read the new side of changed files for source-context direction checks."""
    sources: dict[str, str] = {}
    for path in paths:
        if not TEST_FILE_RE.search(path):
            continue
        if staged:
            proc = subprocess.run(
                ["git", "show", f":{path}"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if proc.returncode == 0:
                sources[path] = proc.stdout
        else:
            try:
                sources[path] = Path(path).read_text(encoding="utf-8")
            except FileNotFoundError:
                # A deleted working-tree path has no new-side source context;
                # preserve the diff-direction check, but do not hide other
                # filesystem errors such as permissions or decoding failures.
                pass
    return sources


def diff_command(base: str | None) -> list[str]:
    """The staged diff, or with ``base`` the changes since its merge base."""
    cmd = ["git", "diff", "-U3", "--no-color"]
    return cmd + ([f"{base}...HEAD"] if base else ["--cached"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--base",
        help="check the changes since the merge base of BASE and HEAD instead "
        "of the staged diff (CI passes the pull request's base commit)",
    )
    args = parser.parse_args(argv)
    # encoding を明示: Windows の locale (cp932) では UTF-8 の diff (日本語
    # docstring 等) が UnicodeDecodeError になり stdout が None 化する
    proc = subprocess.run(
        diff_command(args.base),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        # An empty diff here would let every relaxation through unchecked.
        print(
            f"git diff failed ({proc.returncode}): {proc.stderr.strip()}",
            file=sys.stderr,
        )
        return 2
    paths = {path for path, _ in _parse_hunks(proc.stdout or "")}
    sources = _load_new_sources(paths, staged=args.base is None)
    violations, warnings = analyze_diff(proc.stdout or "", sources)
    for w in warnings:
        # A removed assertion weakens a test as surely as a relaxed one, but
        # moving or merging assertions is common, so this only warns.
        print(f"warning: {w}\n", file=sys.stderr)
        if os.environ.get("GITHUB_ACTIONS") == "true":
            first = w.splitlines()[0]
            print(f"::warning title=test-threshold-relaxation::{first}")
    if violations:
        print("Test-threshold relaxation detected (goalpost moving guard):\n")
        for v in violations:
            print(v + "\n")
        print(
            "A numeric test threshold is being weakened. This is how the PQMF\n"
            "aliasing bug survived 15 months (acceptance -90dB was relaxed to\n"
            ">5dB and mislabeled 'theoretical limit'; the analysis is\n"
            "docs/design/zero-shot-noise-root-cause-pqmf.md §4 on the research\n"
            "branch feat/zero-shot-v8-dataset-scaling).\n\n"
            "Before relaxing a threshold you MUST compare against a reference\n"
            "implementation or first-principles bound. If the relaxation is\n"
            "genuinely correct, add on (or just above) the assertion:\n\n"
            "    # threshold-relaxed: <evidence, e.g. 'canonical impl X also\n"
            "    #   measures N dB under condition Y'>\n"
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
