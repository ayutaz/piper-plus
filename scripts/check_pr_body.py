#!/usr/bin/env python3
"""Check a pull request body against .github/pull_request_template.md.

Run by the ``pr-body-validate`` step of ``.github/workflows/pr-metadata.yml``
(bot PRs and the ``skip-pr-body-validate`` label skip that step). It fails
when:

* the body is empty;
* ``## Test Plan`` is missing or holds only placeholder comments (PR #401);
* ``## Risk Level`` does not have exactly one ``- [x]``;
* ``## Affected Components`` or ``## Type`` has no ``- [x]``;
* ``## Runtime Coverage`` is missing, or neither has the box
  ``- [x] No runtime behavior change`` nor a table with a row for every
  runtime in ``RUNTIMES``. Each row's Status is one of ``changed`` (changed in
  this PR; the third column names the test file), ``n/a`` (the runtime has no
  such rule), ``unaffected`` (it has the rule; this change was checked not to
  affect it) or ``gap`` (a difference this PR leaves); the last three need a
  reason in the third column. Eight runtimes implement the same rules
  separately, and a checkbox list of components let a PR fix one runtime
  without saying anything about the others;
* the diff changes product code of a runtime (``RUNTIME_PREFIXES``; tests,
  fixtures, examples and Markdown excluded) while the body checks
  ``No runtime behavior change``, or while that runtime's row says ``n/a`` or
  ``unaffected``;
* a line of ``## Test Plan`` says something is not verified (未確認 / 未検証 /
  not verified / not yet verified / unverified). PRs #1345 and #1340 added
  jobs that run only on dev, merged with "未確認" / "Not verified yet" in the
  Test Plan, and the jobs failed on dev afterwards. Negations such as
  "未確認の項目はない" or "nothing is left unverified", inline code, fenced
  code blocks and HTML comments are not read.

The changed files come from git: ``merge-base(--base, --head)..--head``
without rename detection, so a file moved out of a runtime counts on both
sides. ``--changed-files`` reads a newline-separated list instead (tests).
Without either, the diff checks are skipped.

Usage::

    python3 scripts/check_pr_body.py --body-file body.md --base origin/dev --head <sha>
    python3 scripts/check_pr_body.py --body-file - < body.md
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath

# (key, row label in the template, regex on the lower-cased label without backticks)
RUNTIMES: list[tuple[str, str, str]] = [
    ("python-g2p", "Python G2P (`src/python/g2p`)", r"python[\s_-]*g2p"),
    ("python-runtime", "Python runtime (`src/python_run`)", r"python[\s_-]*run(time)?"),
    ("rust", "Rust (`piper-plus-g2p`, `piper-core`)", r"rust"),
    ("go", "Go (`src/go`)", r"go(lang)?\b"),
    ("csharp", "C# (`src/csharp`)", r"(c#|csharp)"),
    ("cpp", "C++ (`src/cpp`, C API)", r"(c\+\+|cpp|c api)"),
    ("wasm", "WASM/npm (`src/wasm`)", r"(wasm|npm|js\b|javascript)"),
    ("kotlin", "Kotlin (`android`)", r"(kotlin|android)"),
    ("swift", "Swift (`Sources`)", r"(swift|ios)"),
]

# Product code of each runtime, by path prefix.
RUNTIME_PREFIXES: list[tuple[str, str]] = [
    ("src/python/g2p/", "python-g2p"),
    ("src/python_run/", "python-runtime"),
    ("src/rust/", "rust"),
    ("src/go/", "go"),
    ("src/csharp/", "csharp"),
    ("src/cpp/", "cpp"),
    ("src/wasm/", "wasm"),
    ("android/", "kotlin"),
    ("Sources/", "swift"),
]

STATUSES = {"changed": "changed", "n/a": "n/a", "na": "n/a", "unaffected": "unaffected", "gap": "gap"}

_NON_PRODUCT_DIRS = {
    "tests",
    "test",
    "__tests__",
    "testdata",
    "fixtures",
    "examples",
    "example",
    "benches",
    "androidTest",
    "sharedTest",
    "docs",
}
_NON_PRODUCT_FILE = re.compile(
    r"^(test_.*\.py|conftest\.py|.*_test\.(py|go|rs|cpp|cc)|.*\.(test|spec)\.[cm]?[jt]sx?"
    r"|.*Tests?\.(cs|kt|swift)|.*\.(md|rst)|(README|CHANGELOG|LICENSE|NOTICE)([._-].*)?)$"
)

_PLACEHOLDER_DETAIL = {"", "-", "—", "–", "tbd", "todo", "...", "…", "?", "n/a", "none", "なし"}
_LOOKS_LIKE_FILE = re.compile(r"/|\.\w{1,6}\b")

_NO_RUNTIME_BOX = re.compile(r"^\s*[-*]\s+\[([ xX])\]\s+No runtime (?:behaviour|behavior) change", re.MULTILINE)
_CHECKED = re.compile(r"^- \[[xX]\] ", re.MULTILINE)
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_FENCE = re.compile(r"^\s*(```|~~~).*?^\s*\1[^\n]*$", re.DOTALL | re.MULTILINE)
_INLINE_CODE = re.compile(r"`[^`\n]*`")

_UNVERIFIED_TERM = r"(?:未確認|未検証|\bunverified\b|\bnot\s+(?:yet\s+)?(?:been\s+)?verified\b)"
_UNVERIFIED = re.compile(_UNVERIFIED_TERM, re.IGNORECASE)
_NEGATED = re.compile(
    # 未確認の項目はない / 未検証のものはありません / 未確認は残っていない
    r"未(?:確認|検証)(?:の|な)?(?:項目|もの|点|事項|箇所|テスト|手順)?(?:は|が|も)?"
    r"(?:一つも|ひとつも|何も)?(?:ない|無い|なし|無し|ありません|残っていない|残っていません|残らない)"
    # no unverified steps / nothing is left unverified / none are not verified
    r"|\b(?:no|nothing|none)\b(?:\s+\w+){0,3}?\s+"
    r"(?:unverified|not\s+(?:yet\s+)?(?:been\s+)?verified)\b",
    re.IGNORECASE,
)


@dataclass
class Row:
    label: str
    key: str
    status: str
    detail: str


@dataclass
class Coverage:
    no_runtime_box: str = "absent"  # "checked" / "unchecked" / "absent"
    rows: list[Row] = field(default_factory=list)


def section(body: str, name: str) -> str | None:
    """Text from the ``## <name>`` heading to the next ``## `` heading."""
    match = re.search(rf"^## {re.escape(name)}[^\n]*\n?", body, re.MULTILINE)
    if not match:
        return None
    rest = body[match.end() :]
    end = re.search(r"^## ", rest, re.MULTILINE)
    return rest[: end.start()] if end else rest


def _cell(text: str) -> str:
    return text.replace("`", "").replace("*", "").strip()


def parse_coverage(text: str | None) -> Coverage:
    coverage = Coverage()
    if text is None:
        return coverage
    text = _COMMENT.sub("", text)
    box = _NO_RUNTIME_BOX.search(text)
    if box:
        coverage.no_runtime_box = "unchecked" if box.group(1) == " " else "checked"
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if all(re.fullmatch(r":?-+:?", c) for c in cells if c):
            continue
        label = _cell(cells[0])
        normalized = label.lower()
        if normalized == "runtime":
            continue
        key = next((k for k, _, pattern in RUNTIMES if re.match(pattern, normalized)), None)
        if key is None:
            continue
        status = cells[1] if len(cells) > 1 else ""
        detail = "|".join(cells[2:]) if len(cells) > 2 else ""
        coverage.rows.append(Row(label=label, key=key, status=_cell(status).lower(), detail=detail.strip()))
    return coverage


def runtime_of(path: str) -> str | None:
    """The runtime key of ``path`` when it is product code, else None."""
    key = next((k for prefix, k in RUNTIME_PREFIXES if path.startswith(prefix)), None)
    if key is None:
        return None
    parts = PurePosixPath(path).parts
    if any(p in _NON_PRODUCT_DIRS or p.endswith(".Tests") for p in parts[:-1]):
        return None
    if _NON_PRODUCT_FILE.match(parts[-1]):
        return None
    return key


def unverified_lines(test_plan: str) -> list[str]:
    text = _FENCE.sub("", _COMMENT.sub("", test_plan))
    found = []
    for line in text.splitlines():
        stripped = _NEGATED.sub("", _INLINE_CODE.sub("", line))
        if _UNVERIFIED.search(stripped):
            found.append(line.strip())
    return found


def _count_checked(body: str, name: str) -> int:
    text = section(body, name)
    return len(_CHECKED.findall(_COMMENT.sub("", text))) if text is not None else 0


def _check_coverage(body: str, changed: list[str] | None) -> list[str]:
    errors: list[str] = []
    text = section(body, "Runtime Coverage")
    if text is None:
        return [
            "Missing required section: ## Runtime Coverage. Fill one row per runtime "
            "(changed / n/a / unaffected / gap), or check `- [x] No runtime behavior change`."
        ]
    coverage = parse_coverage(text)
    touched: dict[str, list[str]] = {}
    for path in changed or []:
        key = runtime_of(path)
        if key:
            touched.setdefault(key, []).append(path)

    if coverage.no_runtime_box == "checked":
        if touched:
            files = sorted(p for paths in touched.values() for p in paths)
            errors.append(
                "## Runtime Coverage checks `No runtime behavior change`, but this PR changes runtime "
                "product code: " + ", ".join(files) + ". Fill the table instead."
            )
        return errors

    display = {key: label for key, label, _ in RUNTIMES}
    present = {row.key for row in coverage.rows}
    for key, _, _ in RUNTIMES:
        if key not in present:
            errors.append(f"## Runtime Coverage has no row for {display[key]}.")
    for row in coverage.rows:
        status = STATUSES.get(row.status)
        where = f"## Runtime Coverage row '{row.label}'"
        if status is None:
            errors.append(f"{where}: Status must be one of changed / n/a / unaffected / gap (found '{row.status}').")
            continue
        detail = _cell(row.detail)
        empty = detail.lower() in _PLACEHOLDER_DETAIL
        if status == "changed":
            if empty or not _LOOKS_LIKE_FILE.search(detail):
                errors.append(f"{where}: Status changed needs the test file in Test / Reason (found '{detail}').")
        elif empty:
            errors.append(f"{where}: Status {status} needs a reason in Test / Reason.")
        if status in ("n/a", "unaffected") and row.key in touched:
            errors.append(
                f"{where} says {status}, but this PR changes its product code: "
                + ", ".join(sorted(touched[row.key]))
                + "."
            )
    return errors


def validate(body: str, changed: list[str] | None) -> list[str]:
    """Every problem of ``body``; ``changed`` is None when the diff is unknown."""
    if not body.strip():
        return ["PR body is empty. Please follow .github/pull_request_template.md."]
    errors: list[str] = []

    test_plan = section(body, "Test Plan")
    if test_plan is None:
        errors.append("Missing required section: ## Test Plan.")
    elif not _COMMENT.sub("", test_plan).strip():
        errors.append("## Test Plan section is empty (only placeholder comments). Describe how this change was tested.")
    else:
        lines = unverified_lines(test_plan)
        if lines:
            errors.append(
                "## Test Plan says some steps are not verified: "
                + " / ".join(lines)
                + ". Run them before merge, or say which job of this PR's CI verifies them "
                "(a job that runs only on dev after merge does not count)."
            )

    risk = _count_checked(body, "Risk Level")
    if risk != 1:
        errors.append(f"## Risk Level must have exactly 1 box checked (found {risk}).")
    affected = _count_checked(body, "Affected Components")
    if affected < 1:
        errors.append("## Affected Components must have at least 1 box checked (found 0).")
    types = _count_checked(body, "Type")
    if types < 1:
        errors.append("## Type must have at least 1 box checked (found 0).")

    errors += _check_coverage(body, changed)
    return errors


def changed_files_from_git(base: str, head: str) -> list[str]:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout

    merge_base = git("merge-base", base, head).strip()
    out = git("diff", "--name-only", "--no-renames", "-z", merge_base, head)
    return [p for p in out.split("\0") if p]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--body-file", required=True, help="PR body file, or - for stdin")
    parser.add_argument("--base", help="base ref (e.g. origin/dev)")
    parser.add_argument("--head", help="head commit of the PR")
    parser.add_argument("--changed-files", help="newline-separated list of changed paths (instead of git)")
    args = parser.parse_args(argv)

    if args.body_file == "-":
        body = sys.stdin.read()
    else:
        with open(args.body_file, encoding="utf-8") as fh:
            body = fh.read()

    changed: list[str] | None = None
    if args.changed_files:
        with open(args.changed_files, encoding="utf-8") as fh:
            changed = [line.strip() for line in fh if line.strip()]
    elif args.base or args.head:
        if not (args.base and args.head):
            parser.error("--base and --head go together")
        changed = changed_files_from_git(args.base, args.head)
    else:
        print("note: no --base/--head or --changed-files; the diff checks are skipped")

    errors = validate(body, changed)
    if errors:
        for error in errors:
            print(f"::error::{error}")
        print()
        print(f"PR body validation failed: {len(errors)} issue(s).")
        print("Edit the PR body in the GitHub UI (not via a new comment, per CONTRIBUTING.md),")
        print("or add the 'skip-pr-body-validate' label to bypass for trivial PRs.")
        return 1
    print("PR body validation OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
