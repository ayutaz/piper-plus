#!/usr/bin/env python3
"""Security floor gate for Python dependencies (Issue #709).

`docs/spec/dependency-floors.toml` lists, per package, the lowest version
outside the affected range of the advisories it was raised for. This gate
fails when:

  - a declaration of the package (pyproject.toml, requirements*.txt, or a
    workflow `pip install` / `uv add`) allows a version below the minimum.
    The declaration is parsed as a PEP 508 requirement and its specifier set
    must keep every version at or above the floor: `==3.9.1`, `~=3.8`,
    `==3.10.*`, `<4` and a bare name (no version at all) fail as well as
    `>=X` with X below the floor (#1057),
  - a uv.lock resolves the package below the minimum, or still records a
    member requirement whose specifier allows a version below it (the lock
    was not regenerated after the floor moved),
  - no declaration of the package is found (a gate that checks nothing must
    not pass), or
  - a workflow still suppresses one of the fixed advisories
    (`--ignore-vuln <id>` / `allow-ghsas: <id>`).

The last check exists because of #588: the floor `nltk>=3.9.4` sat inside the
affected range `<= 3.9.4`, and the pip-audit suppression kept the audit green
while a resolution could pick the vulnerable version.

Usage:
    python scripts/check_dependency_floors.py

Exit codes:
    0 -- every floor is satisfied
    1 -- a violation was found (each one is listed)
"""

from __future__ import annotations

import re
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version
from platform_utils import force_utf8_output


REPO_ROOT = Path(__file__).resolve().parent.parent
SPEC = REPO_ROOT / "docs" / "spec" / "dependency-floors.toml"

DECLARATION_FILE_RE = re.compile(
    r"(^|/)(pyproject\.toml|requirements[^/]*\.txt)$|^\.github/workflows/[^/]+\.ya?ml$",
)
LOCK_FILE_RE = re.compile(r"(^|/)uv\.lock$")
WORKFLOW_RE = re.compile(r"^\.github/workflows/[^/]+\.ya?ml$")
PYPROJECT_RE = re.compile(r"(^|/)pyproject\.toml$")
REQUIREMENTS_RE = re.compile(r"(^|/)requirements[^/]*\.txt$")

_OP = r"(?:===|==|~=|!=|<=|>=|<|>)"
_VER = r"[0-9A-Za-z.*+!_-]+"
# A comment: a `#` at the start of a line or after whitespace (YAML, TOML,
# shell and requirements files). History notes name old floors on purpose.
_COMMENT_RE = re.compile(r"(^|\s)#.*$")
# An install command in a workflow `run`. Its arguments are read as
# requirements so that a bare `pip install nltk` (no floor at all) is found.
_INSTALL_RE = re.compile(
    r"\b(?:pip3?|pipx|uv(?:\s+pip|\s+tool)?)\s+(?:install|add)\b(?P<args>.*)"
)
_SHELL_STOP_RE = re.compile(r"&&|\|\||[;|]")
# pyproject.toml tables that hold requirement strings.
_PYPROJECT_DEP_KEYS = (
    ("project", "dependencies"),
    ("build-system", "requires"),
    ("tool", "uv", "dev-dependencies"),
    ("tool", "uv", "override-dependencies"),
    ("tool", "uv", "constraint-dependencies"),
)
_PYPROJECT_DEP_TABLES = (
    ("project", "optional-dependencies"),
    ("dependency-groups",),
)


def load_floors(path: Path) -> list[dict]:
    with path.open("rb") as f:
        return tomllib.load(f)["floor"]


def collect_files(repo_root: Path) -> dict[str, str]:
    """Return {repo-relative path: text} for every tracked file the gate reads."""
    out = subprocess.run(
        ["git", "ls-files"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    files: dict[str, str] = {}
    for rel in out.splitlines():
        if DECLARATION_FILE_RE.search(rel) or LOCK_FILE_RE.search(rel):
            files[rel] = (repo_root / rel).read_text(encoding="utf-8")
    return files


def _name_pattern(package: str) -> str:
    # PEP 503: `-`, `_` and `.` are interchangeable, case is ignored.
    return r"[-_.]+".join(re.escape(part) for part in re.split(r"[-_.]+", package))


def _spec_re(package: str) -> re.Pattern[str]:
    """`<package>[extras] <op> <version>[, <op> <version>...]` anywhere on a line."""
    return re.compile(
        rf"(?<![\w.-]){_name_pattern(package)}(?:\s*\[[^\]]*\])?"
        rf"\s*{_OP}\s*{_VER}(?:\s*,\s*{_OP}\s*{_VER})*",
        re.IGNORECASE,
    )


def _live_lines(text: str) -> list[tuple[int, str]]:
    """(1-based line number, line without its comment) for every line."""
    return [
        (n, _COMMENT_RE.sub("", line)) for n, line in enumerate(text.splitlines(), 1)
    ]


def lower_bound_below(spec: SpecifierSet, minimum: Version) -> bool:
    """True when *spec* admits a version below *minimum*.

    The lower bound of a specifier set is the highest bound among `>=`, `>`,
    `~=` and `==` (a `==X.*` prefix counts as X). `<`, `<=` and `!=` bound
    nothing from below, so a set made only of them (or an empty set, a bare
    name) admits every version below the floor.
    """
    lower: Version | None = None
    for item in spec:
        if item.operator not in (">=", ">", "~=", "==", "==="):
            continue
        raw = item.version
        if raw.endswith(".*"):
            raw = raw[:-2]
        try:
            bound = Version(raw)
        except InvalidVersion:
            return True  # `===<arbitrary>`: cannot show it keeps the floor
        lower = bound if lower is None else max(lower, bound)
    return lower is None or lower < minimum


def _install_args(text: str) -> list[tuple[int, str]]:
    """(line, argument) for each argument of an install command in *text*.

    Lines continued with a backslash (shell) or a backtick (PowerShell) are
    joined; the line number is the one the command starts on.
    """
    lines = _live_lines(text)
    out: list[tuple[int, str]] = []
    i = 0
    while i < len(lines):
        start, line = lines[i]
        while re.search(r"[\\`]\s*$", line) and i + 1 < len(lines):
            i += 1
            line = re.sub(r"[\\`]\s*$", " ", line) + lines[i][1]
        i += 1
        for m in _INSTALL_RE.finditer(line):
            args = _SHELL_STOP_RE.split(m.group("args"), maxsplit=1)[0]
            try:
                tokens = shlex.split(args)
            except ValueError:
                tokens = args.split()
            out.extend((start, token) for token in tokens)
    return out


def _pyproject_requirements(text: str) -> list[str]:
    """Every requirement string in the dependency tables of a pyproject.toml."""
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return []

    def dig(keys: tuple[str, ...]):
        node = doc
        for key in keys:
            node = node.get(key) if isinstance(node, dict) else None
        return node

    values: list = []
    for keys in _PYPROJECT_DEP_KEYS:
        node = dig(keys)
        if isinstance(node, list):
            values.extend(node)
    for keys in _PYPROJECT_DEP_TABLES:
        node = dig(keys)
        if isinstance(node, dict):
            for group in node.values():
                if isinstance(group, list):
                    values.extend(group)
    return [v for v in values if isinstance(v, str)]


def _line_of_string(text: str, value: str) -> int:
    for n, line in _live_lines(text):
        if f'"{value}"' in line or f"'{value}'" in line:
            return n
    return 0


def find_declarations(rel: str, text: str, package: str) -> list[tuple[int, str]]:
    """(line, requirement text) for every declaration of *package* in a file.

    Versioned declarations are found anywhere on a non-comment line. A bare
    name (no specifier) is only a declaration where a requirement is
    expected: a requirements line, a pyproject dependency table, or an
    argument of a workflow install command.
    """
    canonical = canonicalize_name(package)
    found: list[tuple[int, str]] = []
    spec_re = _spec_re(package)
    for n, line in _live_lines(text):
        found.extend((n, m.group(0)) for m in spec_re.finditer(line))

    def bare(candidate: str) -> bool:
        try:
            req = Requirement(candidate)
        except InvalidRequirement:
            return False
        return canonicalize_name(req.name) == canonical and not req.specifier

    if REQUIREMENTS_RE.search(rel):
        for n, line in _live_lines(text):
            if bare(line.strip()):
                found.append((n, line.strip()))
    if PYPROJECT_RE.search(rel):
        for value in _pyproject_requirements(text):
            if bare(value):
                found.append((_line_of_string(text, value), value))
    if WORKFLOW_RE.search(rel):
        for n, token in _install_args(text):
            if not token.startswith(("-", "$")) and bare(token):
                found.append((n, token))
    return sorted(set(found))


def _lock_re(package: str) -> re.Pattern[str]:
    return re.compile(
        rf'^name = "{re.escape(package)}"\nversion = "([^"]+)"',
        re.MULTILINE,
    )


def _lock_specifier_re(package: str) -> re.Pattern[str]:
    # `requires-dist` records in uv.lock: { name = "nltk", specifier = ">=3.10.4" }
    return re.compile(
        rf'\{{ name = "{re.escape(package)}"(?:,[^}}\n]*)?, specifier = "([^"]*)"',
        re.MULTILINE,
    )


def _suppression_re(advisory: str) -> re.Pattern[str]:
    # Only live YAML / shell, not comments: the line must not start with `#`.
    return re.compile(
        rf"^(?!\s*#).*(--ignore-vuln\s+|allow-ghsas:.*)\b{re.escape(advisory)}\b",
        re.MULTILINE,
    )


def check(files: dict[str, str], floors: list[dict]) -> list[str]:
    errors: list[str] = []
    for floor in floors:
        package = floor["package"]
        minimum = Version(floor["minimum"])
        found = 0
        for rel, text in sorted(files.items()):
            if DECLARATION_FILE_RE.search(rel):
                for line, decl in find_declarations(rel, text, package):
                    found += 1
                    try:
                        spec = Requirement(decl).specifier
                    except InvalidRequirement:
                        errors.append(
                            f"{rel}:{line}: cannot parse `{decl}` as a requirement, "
                            f"so the {package} floor {minimum} cannot be checked "
                            f"(issue #{floor['issue']})",
                        )
                        continue
                    if lower_bound_below(spec, minimum):
                        why = (
                            "has no version floor"
                            if not spec
                            else "allows a version below"
                        )
                        errors.append(
                            f"{rel}:{line}: `{decl}` {why} the security floor "
                            f"{package}>={minimum} (issue #{floor['issue']})",
                        )
            if LOCK_FILE_RE.search(rel):
                for m in _lock_re(package).finditer(text):
                    if Version(m.group(1)) < minimum:
                        errors.append(
                            f"{rel}: resolves {package} {m.group(1)}, below the "
                            f"security floor {minimum} (issue #{floor['issue']})",
                        )
                for m in _lock_specifier_re(package).finditer(text):
                    try:
                        below = lower_bound_below(SpecifierSet(m.group(1)), minimum)
                    except InvalidSpecifier:
                        below = True
                    if below:
                        line = text.count("\n", 0, m.start()) + 1
                        errors.append(
                            f"{rel}:{line}: records {package}{m.group(1)}, which "
                            f"allows a version below the security floor {minimum}; "
                            f"regenerate the lock (issue #{floor['issue']})",
                        )
            if WORKFLOW_RE.search(rel):
                for advisory in floor.get("fixed_advisories", []):
                    for m in _suppression_re(advisory).finditer(text):
                        line = text.count("\n", 0, m.start()) + 1
                        errors.append(
                            f"{rel}:{line}: still suppresses {advisory}, which "
                            f"the {package}>={minimum} floor already fixes; "
                            f"remove the suppression",
                        )
        if found == 0:
            errors.append(
                f"no floor declaration of {package} was found; the spec lists "
                f"it, so a declaration was renamed or removed",
            )
    return errors


def main() -> int:
    force_utf8_output()
    errors = check(collect_files(REPO_ROOT), load_floors(SPEC))
    if errors:
        print("Dependency security floor violations:")
        for e in errors:
            print(f"  - {e}")
        print(f"\nSpec: {SPEC.relative_to(REPO_ROOT).as_posix()}")
        return 1
    print("All dependency security floors are satisfied.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
