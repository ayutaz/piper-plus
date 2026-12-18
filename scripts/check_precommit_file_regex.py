#!/usr/bin/env python3
"""Pre-commit config file: regex coverage gate.

Validates that each ``files:`` regex inside ``.pre-commit-config.yaml`` is
not silently mis-anchored. Two failure modes have been observed in past PRs:

  1. **basename-style alternation anchored at repo root** — PR #496 introduced
     a hook gated on ``^(CMakeLists\\.txt|...)$`` which only fires for
     repo-root files; every ``src/.../CMakeLists.txt`` slipped through.
     The fix was to prepend ``(^|/)``.
  2. **regex matches no tracked file** — the hook quietly never runs. Often a
     typo in the path (e.g. ``src/python_run/requirements.txt`` was missing
     from the ort-version-sync hook in PR #496).

This gate flags both classes by:

  - parsing each ``- id: ...`` block out of ``.pre-commit-config.yaml`` (text
    parse, no PyYAML dependency — the file uses unsafe-yaml-only features
    like ``!reference`` which PyYAML can't parse without ``--unsafe``)
  - extracting the ``files:`` regex (handles single-line and block forms)
  - running the regex against ``git ls-files`` output
  - reporting hooks whose regex matched zero files, and hooks that use
    basename alternation without a path-anchor escape
  - reporting each ``|`` branch, at any nesting depth, that no tracked file
    needs — so ``(voice|http_server|vocie)\\.py`` flags ``vocie`` even when
    the rest of the regex matches (see ``find_dead_branches``)
  - failing on allowlist entries that no longer excuse anything

Exit codes:
    0  -- all hook regexes appear well-anchored and match at least one path
    1  -- drift detected (printed report)

Usage:
    python scripts/check_precommit_file_regex.py

Known-good hooks that match zero files in the current tree can be
allowlisted in ``ALLOW_ZERO_MATCH`` below, and known-good branches that
match zero files in ``ALLOW_ZERO_ALTERNATIVE``, each with a reason.
"""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from platform_utils import force_utf8_output


force_utf8_output()

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / ".pre-commit-config.yaml"

# Hooks whose whole regex may match no tracked file. Only excuses a regex
# that matches nothing: once it matches something its branches are checked,
# and an entry for a hook that matches (or no longer exists) fails as stale.
ALLOW_ZERO_MATCH: set[str] = set()

# These alternatives intentionally describe files that are currently absent.
# Keep them in the hook so a future tracked lockfile or baseline starts the
# gate immediately, while documenting why the current tree has no match.
#
# Keys: a branch of the outermost alternation may use the historical
# ``^branch$`` form (the regex's own ``^`` / ``$`` around the branch). Any
# branch, at any depth, may use the branch text as written (verbose-mode
# whitespace and comments removed) — the `allowlist key` the gate prints.
# A branch-text key covers every identical branch of that hook. A key that
# excuses nothing (the branch matches now, or is gone) fails as stale.
_LOCKFILE_KINDS_REASON = (
    "the lockfile gate requires every tracked lockfile of these "
    "ecosystems; none is tracked today, and the hook must still fire "
    "the moment one is added"
)

ALLOW_ZERO_ALTERNATIVE: dict[str, dict[str, str]] = {
    "lockfile-consistency": {
        'poetry\\.lock': _LOCKFILE_KINDS_REASON,
        'npm-shrinkwrap\\.json': _LOCKFILE_KINDS_REASON,
        'yarn\\.lock': _LOCKFILE_KINDS_REASON,
        'pnpm-lock\\.yaml': _LOCKFILE_KINDS_REASON,
        'gradle\\.lockfile': _LOCKFILE_KINDS_REASON,
        'Package\\.resolved': _LOCKFILE_KINDS_REASON,
        'Podfile\\.lock': _LOCKFILE_KINDS_REASON,
    },
    "todo-age-check": {
        "tsx": (
            "the extension list names every source language the TODO scan "
            "covers; no .tsx source is tracked under src/ today"
        ),
    },
    "secret-path-reference": {
        "bash": (
            "mirrors EXECUTABLE_EXTENSIONS of the secret-path-reference "
            "gate; no .bash file is tracked"
        ),
        "zsh": (
            "mirrors EXECUTABLE_EXTENSIONS of the secret-path-reference "
            "gate; no .zsh file is tracked"
        ),
        "cjs": (
            "mirrors EXECUTABLE_EXTENSIONS of the secret-path-reference "
            "gate; no .cjs file is tracked"
        ),
    },
    "markdownlint-cli2": {
        "markdown": (
            "standard md/markdown extension pair; no .markdown file is tracked"
        ),
    },
    "shellcheck": {
        "bash": "standard sh/bash extension pair; no .bash file is tracked",
    },
    "lockfile-size-regression": {
        r"^src/wasm/g2p/package-lock\.json$": (
            "src/wasm/g2p/package-lock.json is intentionally gitignored; "
            "openjtalk-web is the tracked npm lockfile"
        ),
    },
    "benchmark-json-sanity": {
        r"^docs/spec/.*-baseline\.json$": (
            "benchmark baseline inputs live under tests/fixtures; docs/spec "
            "has no baseline JSON today"
        ),
    },
}


def list_tracked_files() -> list[str]:
    """Return git-tracked files as repo-relative paths."""
    out = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line for line in out.stdout.splitlines() if line.strip()]


def parse_hooks(config_text: str) -> list[tuple[str, str, int]]:
    """Yield (hook_id, files_regex, line_number) for each local hook.

    Handles two regex forms:
        files: ^(a|b)$
        files: |
          (?x)^(
            a |
            b
          )$

    Block-style continuation stops at the next key (``entry:`` / ``language:``
    / ``- id:``) at the same or shallower indentation.
    """
    hooks: list[tuple[str, str, int]] = []
    lines = config_text.splitlines()
    i = 0
    current_id: str | None = None
    current_id_line = 0

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        m_id = re.match(r"-\s+id:\s+([\w-]+)", stripped)
        if m_id:
            current_id = m_id.group(1)
            current_id_line = i + 1
            i += 1
            continue

        m_files = re.match(r"files:\s*(.*)", stripped)
        if m_files and current_id is not None:
            value = m_files.group(1).strip()
            if value in ("|", ">", "|-", ">-"):
                # block scalar — collect until indentation drops back to
                # the `files:` key's column (or shallower). Determine the
                # actual inner indent from the FIRST non-empty continuation
                # line rather than hard-coding `base_indent + 2` (4-space
                # styles, deeply nested hooks, or tab indentation made the
                # hard-coded slice produce mis-stripped fragments).
                base_indent = len(line) - len(line.lstrip())
                block: list[str] = []
                inner_indent: int | None = None
                i += 1
                while i < len(lines):
                    next_line = lines[i]
                    if not next_line.strip():
                        block.append("")
                        i += 1
                        continue
                    indent = len(next_line) - len(next_line.lstrip())
                    if indent <= base_indent:
                        break
                    if inner_indent is None:
                        inner_indent = indent
                    # Strip the detected inner indent (or whichever is smaller
                    # in case YAML mixes deeper nesting inside the block).
                    strip_n = min(inner_indent, indent)
                    block.append(next_line[strip_n:])
                    i += 1
                regex = "\n".join(line for line in block if line.strip()).strip()
                hooks.append((current_id, regex, current_id_line))
                continue

            # single-line — strip trailing comment / quotes
            value = re.sub(r"\s+#.*$", "", value)
            if value.startswith(("'", '"')) and value.endswith(value[0]):
                value = value[1:-1]
            hooks.append((current_id, value, current_id_line))

        i += 1

    return hooks


def regex_is_root_only_basename_alternation(regex: str) -> bool:
    """Return True for ``^(name1|name2)$``-style alternations missing ``(^|/)``.

    The pattern that triggered PR #496: an alternation of bare filenames
    anchored only to repo root (``^(...)$``). Such a regex never fires for
    ``src/.../CMakeLists.txt``, defeating the intent. Adding ``(^|/)`` (or
    ``(?:^|/)``) before the alternation fixes it.
    """
    # Compact whitespace; verbose form is fine to inspect this way too.
    compact = re.sub(r"\s+", "", regex)
    # Strip verbose-mode flag
    compact = compact.removeprefix("(?x)")
    m = re.match(r"^\^\(([^)]+)\)\$$", compact)
    if not m:
        return False
    alternatives = m.group(1).split("|")
    # If every alternative looks like a bare filename (no path separator,
    # no anchor), we likely intended (^|/) prefix.
    bare = [alt for alt in alternatives if "/" not in alt and "^" not in alt]
    return len(bare) == len(alternatives) and len(bare) >= 2


def test_regex(regex: str, tracked: list[str]) -> int:
    """Count matches for a hook regex against tracked files."""
    flags = 0
    pattern = regex.strip()
    if pattern.startswith("(?x)"):
        flags |= re.VERBOSE
        pattern = pattern[len("(?x)") :]
    try:
        compiled = re.compile(pattern, flags)
    except re.error as exc:
        print(f"  ! regex compile error: {exc}", file=sys.stderr)
        return -1
    return sum(1 for path in tracked if compiled.search(path))


def _split_top_level(pattern: str) -> list[str]:
    """Split a regex at unescaped, top-level ``|`` operators.

    Legacy helper: only used to derive the ``^...$`` allowlist keys of
    ``ALLOW_ZERO_ALTERNATIVE`` (see ``regex_alternatives``). The gate itself
    uses ``_scan_alternation_groups``, which walks every nesting level.
    """
    parts: list[str] = []
    start = 0
    depth = 0
    in_class = False
    escaped = False
    for index, char in enumerate(pattern):
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char == "[":
            in_class = True
        elif char == "]" and in_class:
            in_class = False
        elif not in_class and char == "(":
            depth += 1
        elif not in_class and char == ")" and depth:
            depth -= 1
        elif not in_class and depth == 0 and char == "|":
            parts.append(pattern[start:index])
            start = index + 1
    parts.append(pattern[start:])
    return parts


def regex_alternatives(regex: str) -> list[str]:
    """Return anchored patterns for each alternative in a simple path group.

    Legacy key format of ``ALLOW_ZERO_ALTERNATIVE``: the outermost
    alternatives wrapped in the regex's own ``^`` / ``$``. Kept so the
    existing allowlist keys keep working; ``find_dead_branches`` maps these
    onto the branches of the outermost alternation group.
    """
    pattern = regex.strip()
    if pattern.startswith("(?x)"):
        pattern = pattern[4:]
    starts = pattern.startswith("^")
    ends = pattern.endswith("$")
    body = pattern[int(starts) : len(pattern) - int(ends) or None]

    if body.startswith("(") and body.endswith(")"):
        prefix = "(?:" if body.startswith("(?:") else "("
        if prefix == "(?:":
            body = body[3:-1]
        else:
            body = body[1:-1]
    alternatives = _split_top_level(body)
    if len(alternatives) < 2:
        return []
    return [
        ("^" if starts else "") + alternative + ("$" if ends else "")
        for alternative in alternatives
    ]


# Leading global inline flags such as ``(?x)``. They stay in front of every
# variant so a verbose regex is still compiled as verbose.
_GLOBAL_FLAGS_RE = re.compile(r"(?:\(\?[aiLmsux]+\))+")
_INLINE_FLAGS_RE = re.compile(r"\(\?[aiLmsux]+\)")
# ``(?:``, ``(?i:``, ``(?-i:``, ``(?i-s:`` — a non-capturing group.
_SCOPED_FLAGS_RE = re.compile(r"\(\?[aiLmsux]*(?:-[imsx]+)?:")
# A branch made only of anchors and ``/`` marks a position, not a path: the
# ``(^|/)`` idiom means "at a path-component boundary", and either side may
# legitimately have no file today (no root CMakeLists.txt, say). A typo can
# not hide in such a branch, so it is never reported. An empty branch
# (``(a|)``) is the same: it makes the group optional.
_BOUNDARY_ONLY_RE = re.compile(r"(?:\^|\$|\\[AZbB]|/)*")


@dataclass(eq=False)
class _Group:
    """One parenthesised group (or the implicit top-level group)."""

    open_index: int  # index of ``(``; -1 for the implicit top-level group
    content_start: int
    opaque: bool  # inside a lookaround / conditional: never evaluated
    ancestors: tuple[_Group, ...]
    content_end: int = -1
    bars: list[int] = field(default_factory=list)  # direct ``|`` positions

    def branch_spans(self) -> list[tuple[int, int]]:
        starts = [self.content_start] + [bar + 1 for bar in self.bars]
        ends = [*self.bars, self.content_end]
        return list(zip(starts, ends, strict=True))


def _skip_char_class(pattern: str, index: int) -> int:
    """Return the index just past the ``[...]`` class opened at ``index``.

    ``|`` and ``(`` inside a class are literals, never alternation or
    grouping. A ``]`` right after ``[`` or ``[^`` is a literal too.
    """
    end = index + 1
    if end < len(pattern) and pattern[end] == "^":
        end += 1
    if end < len(pattern) and pattern[end] == "]":
        end += 1
    while end < len(pattern):
        if pattern[end] == "\\":
            end += 2
            continue
        if pattern[end] == "]":
            return end + 1
        end += 1
    return len(pattern)


def _open_group(pattern: str, index: int) -> tuple[str, int]:
    """Classify the group opened at ``pattern[index] == "("``.

    Returns ``(kind, content_start)``. Kinds:
      - ``group``: capturing, named, non-capturing, scoped-flag or atomic
        group — its branches are checked.
      - ``lookaround``: ``(?=`` ``(?!`` ``(?<=`` ``(?<!``. Branches here are
        not checked: a negative lookaround lists paths to *exclude*, so a
        branch that matches nothing is normal, and a lookaround consumes no
        path text, so "this branch matches some file" has no clear meaning.
      - ``conditional``: ``(?(id)yes|no)`` — the ``|`` picks yes/no rather
        than listing paths, so it is not checked either.
      - ``skip``: ``(?#comment)``, ``(?P=name)``, ``(?i)`` — no content.
    """
    rest = pattern[index + 1 :]
    if not rest.startswith("?"):
        return "group", index + 1
    if rest.startswith(("?=", "?!")):
        return "lookaround", index + 3
    if rest.startswith(("?<=", "?<!")):
        return "lookaround", index + 4
    if rest.startswith(("?#", "?P=")) or _INLINE_FLAGS_RE.match(pattern, index):
        return "skip", index + 1
    if rest.startswith("?P<"):
        close = pattern.find(">", index)
        return "group", len(pattern) if close == -1 else close + 1
    if rest.startswith("?("):
        close = pattern.find(")", index + 3)
        return "conditional", len(pattern) if close == -1 else close + 1
    scoped = _SCOPED_FLAGS_RE.match(pattern, index)
    if scoped:
        return "group", scoped.end()
    return "group", index + 3  # ``(?>`` atomic group


def _scan_alternation_groups(body: str, verbose: bool) -> list[_Group]:
    """Return every group with a direct ``|``, outermost first.

    The implicit top-level group counts. ``\\|`` and ``|`` inside a
    character class are literals, and in verbose mode a ``#`` comment runs
    to the end of the line (a ``|`` or ``(`` in a comment is ignored).
    Groups inside a lookaround or conditional are left out (see
    ``_open_group``). Scoped ``(?x:...)`` verbose groups are not handled;
    the config uses only a leading ``(?x)``.
    """
    top = _Group(open_index=-1, content_start=0, opaque=False, ancestors=())
    stack = [top]
    closed: list[_Group] = []
    index = 0
    while index < len(body):
        char = body[index]
        if char == "\\":
            index += 2
            continue
        if char == "[":
            index = _skip_char_class(body, index)
            continue
        if verbose and char == "#":
            newline = body.find("\n", index)
            index = len(body) if newline == -1 else newline + 1
            continue
        if char == "(":
            kind, content_start = _open_group(body, index)
            if kind == "skip":
                close = body.find(")", index)
                index = len(body) if close == -1 else close + 1
                continue
            stack.append(
                _Group(
                    open_index=index,
                    content_start=content_start,
                    opaque=stack[-1].opaque or kind != "group",
                    ancestors=tuple(stack),
                )
            )
            index = content_start
            continue
        if char == "|":
            stack[-1].bars.append(index)
        elif char == ")" and len(stack) > 1:
            group = stack.pop()
            group.content_end = index
            closed.append(group)
        index += 1
    top.content_end = len(body)
    groups = sorted([top, *closed], key=lambda group: group.open_index)
    return [group for group in groups if group.bars and not group.opaque]


def _enclosing_branch(group: _Group) -> tuple[int, int] | None:
    """Return ``(id(ancestor), branch_index)`` of the nearest alternation."""
    for ancestor in reversed(group.ancestors):
        if ancestor.bars:
            branch = sum(1 for bar in ancestor.bars if bar < group.open_index)
            return id(ancestor), branch
    return None


def _compact(text: str, verbose: bool) -> str:
    """Drop verbose-mode whitespace and ``#`` comments (outside classes)."""
    if not verbose:
        return text
    out: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\":
            out.append(text[index : index + 2])
            index += 2
        elif char == "[":
            end = _skip_char_class(text, index)
            out.append(text[index:end])
            index = end
        elif char == "#":
            newline = text.find("\n", index)
            index = len(text) if newline == -1 else newline + 1
        elif char.isspace():
            index += 1
        else:
            out.append(char)
            index += 1
    return "".join(out)


def _strip_anchors(text: str) -> str:
    return text.strip().removeprefix("^").removesuffix("$")


@dataclass(frozen=True)
class DeadBranch:
    """A branch of some alternation that no tracked file needs.

    ``branch`` is the branch text (verbose whitespace and comments removed);
    it is the allowlist key for any branch. Branches of the outermost
    alternation also accept ``legacy_key``, the ``^...$`` form that
    ``ALLOW_ZERO_ALTERNATIVE`` has always used.
    """

    branch: str
    variant: str
    legacy_key: str | None

    @property
    def keys(self) -> tuple[str, ...]:
        if self.legacy_key is None:
            return (self.branch,)
        return (self.legacy_key, self.branch)


def find_dead_branches(regex: str, tracked: list[str]) -> list[DeadBranch]:
    """Return branches, at any nesting depth, that no tracked file needs.

    For each group with a direct ``|`` (the top level included), the group's
    content is replaced by one branch while every other group stays as
    written. The branch is alive when some tracked file matches that
    variant but not the variant whose group content is ``(?!)`` (matches
    nothing). The second condition stops an optional group from hiding a
    typo: in ``README(_(DE|XX))?\\.md`` the XX-variant still matches
    ``README.md`` through the skipped group, and so does the ``(?!)``
    variant, so ``README.md`` does not keep XX alive. A branch that only
    duplicates another branch (every file it matches is matched without
    it) is reported as well — it contributes nothing to the hook.

    Once a branch is dead, the groups nested inside it are not checked:
    their branches are dead too and would only repeat the report (and
    an allowlist entry for the outer branch covers them).
    """
    pattern = regex.strip()
    flags = _GLOBAL_FLAGS_RE.match(pattern)
    prefix = flags.group(0) if flags else ""
    verbose = "x" in prefix
    body = pattern[len(prefix) :]
    try:
        whole = re.compile(pattern)
    except re.error:
        return []
    # A variant only shrinks the language, so only files the whole regex
    # matches can match a variant.
    candidates = [path for path in tracked if whole.search(path)]
    if not candidates:
        return []

    groups = _scan_alternation_groups(body, verbose)
    legacy = regex_alternatives(regex)
    dead: set[tuple[int, int]] = set()
    results: list[DeadBranch] = []
    for group in groups:
        if _enclosing_branch(group) in dead:
            continue
        head = prefix + body[: group.content_start]
        tail = body[group.content_end :]
        try:
            never: re.Pattern[str] | None = re.compile(head + "(?!)" + tail)
        except re.error:
            never = None
        spans = group.branch_spans()
        for branch_index, (start, end) in enumerate(spans):
            text = body[start:end]
            compact = _compact(text, verbose)
            if _BOUNDARY_ONLY_RE.fullmatch(compact):
                continue
            try:
                variant = re.compile(head + text + tail)
            except re.error:
                # e.g. a backreference to a group that lives in a sibling
                # branch; this branch can not be checked on its own.
                continue
            if any(
                variant.search(path) and not (never and never.search(path))
                for path in candidates
            ):
                continue
            dead.add((id(group), branch_index))
            # The legacy ``^...$`` key belongs to the outermost alternation
            # only. ``regex_alternatives`` mis-splits some shapes, so the key
            # is used only when it names this very branch.
            legacy_key = None
            if group is groups[0] and len(legacy) == len(spans):
                candidate_key = legacy[branch_index]
                if _strip_anchors(_compact(candidate_key, verbose)) == (
                    _strip_anchors(compact)
                ):
                    legacy_key = candidate_key
            results.append(
                DeadBranch(
                    branch=compact,
                    variant=prefix
                    + _compact(body[: group.content_start], verbose)
                    + compact
                    + _compact(tail, verbose),
                    legacy_key=legacy_key,
                )
            )
    return results


def check_allowlist_liveness(
    hook_ids: set[str],
    matched_hooks: set[str],
    used_alternative_keys: set[tuple[str, str]],
) -> list[str]:
    """Fail on allowlist entries that no longer excuse anything.

    A stale entry hides the next real typo: an ``ALLOW_ZERO_MATCH`` hook
    that matches again, or an ``ALLOW_ZERO_ALTERNATIVE`` key whose branch
    now matches (or whose branch / hook is gone), must be removed.
    """
    failures: list[str] = []
    for hook_id in sorted(ALLOW_ZERO_MATCH):
        if hook_id not in hook_ids:
            failures.append(
                f"  [{hook_id}]: stale ALLOW_ZERO_MATCH entry — no hook with "
                "this id in .pre-commit-config.yaml; remove the entry"
            )
        elif hook_id in matched_hooks:
            failures.append(
                f"  [{hook_id}]: stale ALLOW_ZERO_MATCH entry — the regex "
                "matches tracked files now; remove the entry"
            )
    for hook_id, entries in sorted(ALLOW_ZERO_ALTERNATIVE.items()):
        for key in entries:
            if (hook_id, key) not in used_alternative_keys:
                failures.append(
                    f"  [{hook_id}]: stale ALLOW_ZERO_ALTERNATIVE entry — no "
                    "zero-match branch of this hook has this key (it matches "
                    "now, or the branch or hook is gone); remove the entry\n"
                    f"    key: {key}"
                )
    return failures


def parse_exclude_blocks(config_text: str) -> list[tuple[str, str, int]]:
    r"""Yield (scope, regex, line_no) for each ``exclude:`` directive.

    scope is ``global`` if encountered at column 0 (top-level), otherwise
    the closest preceding ``- id: ...`` hook id. Both single-line and
    block-scalar (``exclude: |``) forms are handled.

    The aim is to catch:
        1. ``exclude:`` regex that fails ``re.compile`` (silently disables
           the hook on the entire repo when pre-commit treats the bad regex
           as "no exclusion").
        2. ``exclude:`` patterns with broken escaping (``\\.`` written as
           ``\.`` outside of a regex character class is fine, but typos like
           ``(?P<name>``)`` produce silent failures).
    """
    blocks: list[tuple[str, str, int]] = []
    lines = config_text.splitlines()
    i = 0
    current_id: str | None = None
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        m_id = re.match(r"-\s+id:\s+([\w-]+)", stripped)
        if m_id:
            current_id = m_id.group(1)
            i += 1
            continue
        m_excl = re.match(r"exclude:\s*(.*)", stripped)
        if m_excl:
            indent = len(line) - len(line.lstrip())
            scope = current_id if indent > 0 else "global"
            value = m_excl.group(1).strip()
            if value in ("|", ">", "|-", ">-"):
                base_indent = indent
                block: list[str] = []
                inner_indent: int | None = None
                i += 1
                while i < len(lines):
                    next_line = lines[i]
                    if not next_line.strip():
                        block.append("")
                        i += 1
                        continue
                    next_indent = len(next_line) - len(next_line.lstrip())
                    if next_indent <= base_indent:
                        break
                    if inner_indent is None:
                        inner_indent = next_indent
                    strip_n = min(inner_indent, next_indent)
                    block.append(next_line[strip_n:])
                    i += 1
                regex = "\n".join(ln for ln in block if ln.strip()).strip()
                if regex:
                    blocks.append((scope or "global", regex, i))
                continue
            value = re.sub(r"\s+#.*$", "", value)
            if value.startswith(("'", '"')) and value.endswith(value[0]):
                value = value[1:-1]
            if value:
                blocks.append((scope or "global", value, i + 1))
        i += 1
    return blocks


def check_exclude_compiles(
    blocks: list[tuple[str, str, int]],
) -> list[str]:
    """Compile each exclude regex; return failure messages."""
    failures: list[str] = []
    for scope, regex, line_no in blocks:
        flags = 0
        pattern = regex.strip()
        if pattern.startswith("(?x)"):
            flags |= re.VERBOSE
            pattern = pattern[len("(?x)") :]
        try:
            re.compile(pattern, flags)
        except re.error as exc:
            failures.append(
                f"  [exclude:{scope}] (line {line_no}): regex failed to compile: {exc}\n"
                f"    regex: {regex[:120]}{'...' if len(regex) > 120 else ''}"
            )
    return failures


def main() -> int:
    if not CONFIG_PATH.exists():
        print(f"error: {CONFIG_PATH} not found", file=sys.stderr)
        return 1

    config_text = CONFIG_PATH.read_text(encoding="utf-8")
    hooks = parse_hooks(config_text)
    excludes = parse_exclude_blocks(config_text)
    tracked = list_tracked_files()

    failures: list[str] = []
    warnings_: list[str] = []

    # exclude regex の compile 検証 (Wave 3)。 broken な exclude regex は
    # pre-commit が「no exclusion」 と扱い hook を repo 全体に適用する
    # 危険 silent failure を起こすため、 compile error を hard-fail にする。
    failures.extend(check_exclude_compiles(excludes))

    hook_ids = {hook_id for hook_id, _, _ in hooks}
    matched_hooks: set[str] = set()
    used_alternative_keys: set[tuple[str, str]] = set()
    for hook_id, regex, line_no in hooks:
        if not regex:
            continue
        if regex_is_root_only_basename_alternation(regex):
            failures.append(
                f"  [{hook_id}] (line {line_no}): basename alternation anchored "
                f"only at repo root — nested files will not match.\n"
                f"    regex: {regex}\n"
                f"    fix:   prepend `(^|/)` so `src/.../CMakeLists.txt` matches"
            )
        matches = test_regex(regex, tracked)
        if matches == -1:
            failures.append(f"  [{hook_id}] (line {line_no}): regex failed to compile")
            continue
        if matches == 0:
            if hook_id not in ALLOW_ZERO_MATCH:
                warnings_.append(
                    f"  [{hook_id}] (line {line_no}): regex matches ZERO tracked "
                    f"files\n    regex: {regex}"
                )
            continue
        # ALLOW_ZERO_MATCH excuses only a regex that matches nothing; once it
        # matches something, a typo in one of its branches is still a typo.
        matched_hooks.add(hook_id)
        allowed = ALLOW_ZERO_ALTERNATIVE.get(hook_id, {})
        for dead in find_dead_branches(regex, tracked):
            key = next((key for key in dead.keys if key in allowed), None)
            if key is not None:
                used_alternative_keys.add((hook_id, key))
                continue
            warnings_.append(
                f"  [{hook_id}] (line {line_no}): regex branch matches ZERO "
                f"tracked files\n"
                f"    branch:        {dead.branch}\n"
                f"    variant:       {dead.variant}\n"
                f"    allowlist key: {dead.keys[0]}"
            )

    failures.extend(
        check_allowlist_liveness(hook_ids, matched_hooks, used_alternative_keys)
    )

    if failures:
        print("file-path regex gate: errors", file=sys.stderr)
        for line in failures:
            print(line, file=sys.stderr)
    if warnings_:
        print("\nfile-path regex gate: zero-match warnings", file=sys.stderr)
        for line in warnings_:
            print(line, file=sys.stderr)
        print(
            "\nzero-match hooks never fire, and a zero-match branch is usually "
            "a typo. either delete it, fix the path, or allowlist it with a "
            "reason in ALLOW_ZERO_MATCH (whole hook) / ALLOW_ZERO_ALTERNATIVE "
            "(one branch, keyed by the `allowlist key` above) inside this "
            "script.",
            file=sys.stderr,
        )

    if failures or warnings_:
        return 1
    print(f"file-path regex gate OK: {len(hooks)} hook regex inspected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
