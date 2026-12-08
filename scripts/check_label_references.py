#!/usr/bin/env python3
"""GitHub label reference gate.

CI config names labels as bare strings. Nothing verified that those strings
correspond to labels that actually exist, so a reference to a label nobody
ever created failed silently — or, worse, loudly at the wrong time:

  * ``.github/dependabot.yml`` asked for ``dependencies`` / ``automated`` on
    every bot PR across 11 ecosystems. Neither label existed, so Dependabot
    posted an error comment on each PR and every bot PR shipped unlabelled.
  * ``.github/workflows/security-issue-routing.yml`` runs
    ``gh issue edit --add-label "needs-triage,roadmap"`` under
    ``set -euo pipefail``. ``gh`` errors on an unknown label, so the security
    routing step fails outright.
  * ``actions/stale`` was told to exempt ``help-wanted`` while the repository
    label is spelled ``help wanted``. The exemption never matched.
  * Issue #1045: the drift / verify-failure notification steps run
    ``gh issue create --label action-sha-drift`` (and ``rekor-verify-failure``,
    ``security:typosquatting``). None of those labels existed, so the
    notification would die with "label not found" the first time a drift was
    actually detected. This gate only read ``--add-label`` / ``--remove-label``
    and reported 43 OK. ISSUE_TEMPLATE ``labels:`` (five undeclared) were not
    read either; GitHub just leaves an unknown template label off the issue.

What is scanned:

  * ``.github/dependabot.yml`` ``labels:`` lists.
  * ``actions/stale`` label inputs in workflows.
  * ``--add-label`` / ``--remove-label`` anywhere in a workflow command.
  * ``--label`` / ``-l`` (``"a,b"``, ``'a'``, ``=a``, bare) inside a
    ``gh issue ...`` / ``gh pr ...`` command, following backslash line
    continuations. Outside a ``gh issue|pr`` command ``--label`` is something
    else (``docker build --label`` is OCI metadata) and is ignored.
  * The top-level ``labels:`` of ``.github/ISSUE_TEMPLATE/*.{yml,yaml}``
    issue forms and the front matter of ``*.md`` templates (flow list,
    block list, or comma-separated string).

Values that contain ``$`` are computed at run time and are skipped.

``.github/labels.yml`` already declared itself the source-of-truth for the
label catalogue. This gate makes that claim enforceable: every label named by
CI config must be declared there.

The repository side is not checked here (it needs a token and this gate runs
offline, on three OSes, with no install step). There is no ``gh label sync``
subcommand — ``.github/labels.yml`` used to document one, which is why the
catalogue was never applied to the repository. Emit real commands instead::

    python scripts/check_label_references.py --emit-create-commands

Extraction is a deliberate allowlist of known label-bearing keys rather than a
generic ``labels:`` sweep — ``docker-build.yml`` carries ``labels:`` keys that
hold OCI image metadata, not GitHub labels, and a gate that reports those
would be noise.

Exit codes:
    0 -- every referenced label is declared in .github/labels.yml
    1 -- undeclared label reference(s), or the scan found nothing to check
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from platform_utils import force_utf8_output


force_utf8_output()

REPO_ROOT = Path(__file__).resolve().parent.parent
LABELS_YML = REPO_ROOT / ".github" / "labels.yml"
DEPENDABOT_YML = REPO_ROOT / ".github" / "dependabot.yml"
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"
ISSUE_TEMPLATE_DIR = REPO_ROOT / ".github" / "ISSUE_TEMPLATE"

# `- name: <label>` at the top level of .github/labels.yml.
DECLARED_RE = re.compile(r"^- name:\s*(.+?)\s*$", re.MULTILINE)
# `  color: "RRGGBB"` on the line following a declaration.
COLOR_RE = re.compile(r'^[ ]+color:\s*"?([0-9A-Fa-f]{6})"?\s*$')

# `labels:` block in dependabot.yml, followed by `- "value"` items.
DEPENDABOT_LABELS_RE = re.compile(
    r"^(?P<indent>[ ]*)labels:[ ]*\n(?P<items>(?:[ ]*-[ ]*.+\n)+)", re.MULTILINE
)

# actions/stale inputs that take a single label name.
STALE_SINGLE_KEYS = (
    "stale-issue-label",
    "close-issue-label",
    "stale-pr-label",
    "close-pr-label",
)
# actions/stale inputs that take a comma-separated label list.
STALE_LIST_KEYS = (
    "exempt-issue-labels",
    "exempt-pr-labels",
    "only-labels",
    "any-of-labels",
)

# The value of a label flag: `=v`, ` "v"`, ` 'v'` or a bare word. A bare word
# stops at whitespace and shell punctuation, so `--label x --title y` yields
# `x` and a line-continuation backslash is never part of the value.
_FLAG_VALUE = (
    r"(?:=|[ \t]+)"
    r"(?:\"(?P<dq>[^\"\n]*)\"|'(?P<sq>[^'\n]*)'|(?P<bare>[^\s\"'\\|;&()<>`]+))"
)
# `gh issue|pr edit ... --add-label "a,b"` (also --remove-label). These flags
# only exist on gh, so they are read anywhere in a command.
GH_LABEL_FLAG_RE = re.compile(r"--(?:add|remove)-label" + _FLAG_VALUE)
# `gh issue create --label a`, `gh pr create -l a`, `gh issue list --label a`.
# `--label` / `-l` mean other things to other tools, so these are only read
# inside a `gh issue|pr` command segment.
GH_LABEL_RE = re.compile(r"(?:--label|(?<![\w-])-l)" + _FLAG_VALUE)
GH_ISSUE_PR_RE = re.compile(r"\bgh[ \t]+(?:issue|pr)\b")
# Shell command separators. A segment is one command of a pipeline / list.
SHELL_SEPARATOR_RE = re.compile(r"\|\||&&|[|;]")

# Top-level `labels:` of an issue template (no indentation).
TEMPLATE_LABELS_RE = re.compile(r"^labels:(?P<rest>.*)$")
TEMPLATE_ITEM_RE = re.compile(r"^[ ]*-[ ]+(?P<value>.+?)\s*$")


def _strip_scalar(raw: str) -> str:
    """Strip YAML quoting and trailing comments from a scalar value."""
    value = raw.strip()
    if value and value[0] in "\"'" and value[-1] == value[0] and len(value) >= 2:
        return value[1:-1]
    # An unquoted scalar may carry a trailing `# comment`.
    return value.split("#", 1)[0].strip()


def _split_list(raw: str) -> list[str]:
    return [part.strip() for part in _strip_scalar(raw).split(",") if part.strip()]


def declared_labels(path: Path) -> set[str]:
    if not path.exists():
        return set()
    text = path.read_text(encoding="utf-8")
    return {_strip_scalar(m.group(1)) for m in DECLARED_RE.finditer(text)}


def _from_dependabot(path: Path) -> list[tuple[str, str, int]]:
    """Return (label, source, line) for every dependabot `labels:` entry."""
    out: list[tuple[str, str, int]] = []
    if not path.exists():
        return out
    text = path.read_text(encoding="utf-8")
    rel = path.relative_to(REPO_ROOT).as_posix()
    for match in DEPENDABOT_LABELS_RE.finditer(text):
        base_line = text[: match.start("items")].count("\n") + 1
        for offset, item in enumerate(match.group("items").splitlines()):
            value = _strip_scalar(item.lstrip().lstrip("-"))
            if value:
                out.append((value, rel, base_line + offset))
    return out


def _from_workflow(path: Path) -> list[tuple[str, str, int]]:
    """Return (label, source, line) for label-bearing keys in one workflow."""
    out: list[tuple[str, str, int]] = []
    rel = path.relative_to(REPO_ROOT).as_posix()
    for lineno, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = line.strip()
        for key in STALE_SINGLE_KEYS:
            if stripped.startswith(f"{key}:"):
                value = _strip_scalar(stripped.split(":", 1)[1])
                if value and "${{" not in value:
                    out.append((value, rel, lineno))
        for key in STALE_LIST_KEYS:
            if stripped.startswith(f"{key}:"):
                raw = stripped.split(":", 1)[1]
                if "${{" in raw:
                    continue
                for value in _split_list(raw):
                    out.append((value, rel, lineno))
    out += _from_gh_commands(path.read_text(encoding="utf-8"), rel)
    return out


def _flag_values(match: re.Match[str]) -> list[str]:
    raw = next(
        group
        for group in (match.group("dq"), match.group("sq"), match.group("bare"))
        if group is not None
    )
    # `${{ ... }}` / `$VAR` / `$(...)`: computed at run time, not checkable.
    if "$" in raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def _logical_commands(text: str) -> list[tuple[str, list[int]]]:
    """Join backslash-continued lines into one command.

    Returns ``(command, line_of_char)`` pairs: ``line_of_char[i]`` is the
    1-based physical line of ``command[i]``, so a match inside a command that
    spans several lines is still reported at the line the flag sits on.
    Comment lines are dropped: prose that quotes ``gh issue create --label``
    is not a call.
    """
    out: list[tuple[str, list[int]]] = []
    chars: list[str] = []
    lines: list[int] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if line.lstrip().startswith("#"):
            if not chars:
                continue
            line = ""
        body = line.rstrip()
        continued = body.endswith("\\")
        if continued:
            body = body[:-1]
        chars.extend(body + " ")
        lines.extend([lineno] * (len(body) + 1))
        if not continued:
            out.append(("".join(chars), lines))
            chars, lines = [], []
    if chars:
        out.append(("".join(chars), lines))
    return out


def _from_gh_commands(text: str, rel: str) -> list[tuple[str, str, int]]:
    """Return (label, source, line) for gh label flags in shell commands."""
    out: list[tuple[str, str, int]] = []
    for command, line_of in _logical_commands(text):
        for match in GH_LABEL_FLAG_RE.finditer(command):
            for value in _flag_values(match):
                out.append((value, rel, line_of[match.start()]))
        start = 0
        for end in [m.start() for m in SHELL_SEPARATOR_RE.finditer(command)] + [
            len(command)
        ]:
            segment = command[start:end]
            if GH_ISSUE_PR_RE.search(segment):
                for match in GH_LABEL_RE.finditer(segment):
                    for value in _flag_values(match):
                        out.append((value, rel, line_of[start + match.start()]))
            start = end + 1
    return out


def _template_lines(path: Path) -> list[tuple[int, str]]:
    """Lines that may carry template metadata: all of a YAML form, or the
    front matter of a markdown template."""
    numbered = list(
        enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
    )
    if path.suffix != ".md":
        return numbered
    if not numbered or numbered[0][1].strip() != "---":
        return []
    front: list[tuple[int, str]] = []
    for lineno, line in numbered[1:]:
        if line.strip() == "---":
            return front
        front.append((lineno, line))
    return []  # unterminated front matter: GitHub does not read it either


def _from_issue_template(path: Path) -> list[tuple[str, str, int]]:
    """Return (label, source, line) for a template's top-level `labels:`."""
    out: list[tuple[str, str, int]] = []
    rel = path.relative_to(REPO_ROOT).as_posix()
    lines = _template_lines(path)
    for index, (lineno, line) in enumerate(lines):
        match = TEMPLATE_LABELS_RE.match(line)
        if not match:
            continue
        rest = match.group("rest").split(" #", 1)[0].strip()
        if rest.startswith("["):
            # Flow list: `labels: ["a", 'b', c]`.
            inner = rest[1:].rsplit("]", 1)[0]
            for item in inner.split(","):
                value = _strip_scalar(item)
                if value:
                    out.append((value, rel, lineno))
        elif rest:
            # String form GitHub also accepts: `labels: a, b`.
            for value in _split_list(rest):
                out.append((value, rel, lineno))
        else:
            # Block list on the following lines.
            for item_lineno, item_line in lines[index + 1 :]:
                if not item_line.strip() or item_line.lstrip().startswith("#"):
                    continue
                item = TEMPLATE_ITEM_RE.match(item_line)
                if not item:
                    break
                value = _strip_scalar(item.group("value"))
                if value:
                    out.append((value, rel, item_lineno))
    return out


def collect_references() -> list[tuple[str, str, int]]:
    refs = _from_dependabot(DEPENDABOT_YML)
    for workflow in sorted(WORKFLOWS_DIR.glob("*.yml")):
        refs += _from_workflow(workflow)
    if ISSUE_TEMPLATE_DIR.is_dir():
        for template in sorted(ISSUE_TEMPLATE_DIR.iterdir()):
            if template.suffix in (".yml", ".yaml", ".md") and template.is_file():
                refs += _from_issue_template(template)
    return refs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print every referenced label and its source, then exit 0.",
    )
    parser.add_argument(
        "--emit-create-commands",
        action="store_true",
        help=(
            "Print a `gh label create --force` line per declared label, then "
            "exit 0. There is no `gh label sync` subcommand, so this is how "
            "the catalogue gets applied to the repository."
        ),
    )
    return parser


def declared_colors(path: Path) -> dict[str, str]:
    """Return {label: RRGGBB} for declarations that carry a color."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    current: str | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        declared = DECLARED_RE.match(line)
        if declared:
            current = _strip_scalar(declared.group(1))
            continue
        color = COLOR_RE.match(line)
        if color and current:
            out[current] = color.group(1).upper()
            current = None
    return out


def emit_create_commands() -> int:
    colors = declared_colors(LABELS_YML)
    names = declared_labels(LABELS_YML)
    missing_color = sorted(names - set(colors))
    if missing_color:
        print(
            f"ERROR: no color declared for {missing_color}", file=sys.stderr
        )
        return 1
    print("# `--force` updates an existing label instead of failing, so these")
    print("# commands are safe to re-run. None of them deletes anything.")
    for name in sorted(names):
        print(f"gh label create {name!r} --color {colors[name]} --force")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.emit_create_commands:
        return emit_create_commands()

    declared = declared_labels(LABELS_YML)
    if not declared:
        print(
            f"ERROR: no labels declared in {LABELS_YML} — "
            "the catalogue is the source-of-truth and must not be empty.",
            file=sys.stderr,
        )
        return 1

    refs = collect_references()
    if not refs:
        # The same silent-zero failure this gate exists to prevent: an
        # extraction rule that stops matching must be loud, not green.
        print(
            "ERROR: scan found 0 label references — extraction rules are stale "
            "(dependabot.yml / workflows / ISSUE_TEMPLATE all changed?).",
            file=sys.stderr,
        )
        return 1

    if args.list:
        for label, source, line in sorted(refs):
            mark = "ok " if label in declared else "MISS"
            print(f"{mark} {label!r:28} {source}:{line}")
        return 0

    undeclared: dict[str, list[str]] = {}
    for label, source, line in refs:
        if label not in declared:
            undeclared.setdefault(label, []).append(f"{source}:{line}")

    print(
        f"Checked {len(refs)} label reference(s) against "
        f"{len(declared)} declared label(s) in .github/labels.yml"
    )

    if undeclared:
        print("\nERROR: labels referenced by CI config but not declared:", file=sys.stderr)
        for label in sorted(undeclared):
            sites = ", ".join(sorted(set(undeclared[label])))
            print(f"  - {label!r}\n      {sites}", file=sys.stderr)
        print(
            "\nAdd each label to .github/labels.yml (with a color and a "
            "description), then apply the catalogue to the repository:\n"
            "    python scripts/check_label_references.py "
            "--emit-create-commands\n"
            "If the reference itself is wrong, fix the spelling at the call "
            "site instead — GitHub label names are case- and space-sensitive "
            "('help wanted' is not 'help-wanted').",
            file=sys.stderr,
        )
        return 1

    print("OK every referenced label is declared")
    return 0


if __name__ == "__main__":
    sys.exit(main())
