#!/usr/bin/env python3
"""Detect legacy ``import piper`` / ``from piper import`` and retired
``piper_phonemize`` imports in sources.

Background:
    piper-plus v2.0 renamed the Python runtime module from ``piper`` to
    ``piper_plus`` (see ``docs/design/piper-plus-module-rename-v2.md`` §9,
    "co-install fallback risk", tracked in Issue #590). The bare top-level
    ``piper`` module now belongs to upstream ``piper-tts`` on PyPI. If our
    own sources still contain ``from piper import ...`` or ``import piper``
    while both packages are installed in the same environment, Python
    silently resolves the name to whichever wheel happens to win the
    ``sys.path`` race — most often upstream ``piper-tts``. The failure
    is silent, produces subtly different audio (different phonemizer,
    different Voice class), and only surfaces when users open a bug
    against us for behaviour that is actually upstream's.

    §9 of the rename design flags this as the highest-severity carryover
    risk from the rename. This gate is the static (compile-time) half of
    the mitigation; a runtime co-install detection test is planned in
    Phase 8.

Detection rule: the source is parsed with ``ast`` and every import is read,
wherever it is on the line. A line regex anchored at the start of the line
used to miss ``import os, piper_phonemize`` and ``__import__("...")``, and
notebooks were not scanned (#1060).

- Flags ``import piper`` / ``import piper.<submod>`` (also after a comma,
  after ``;``, or inside a block) but NOT ``import piper_train`` /
  ``import piper_plus`` / ``import piper_plus_g2p`` / ``import piper_wyoming``.
- Flags ``from piper import X`` and ``from piper.<submod> import X``
  but NOT ``from piper_train import ...`` or a relative ``from . import piper``.
- Flags ``import piper_phonemize`` and ``from piper_phonemize import X``.
  piper-plus retired the bundled package and the PyPI ``piper-phonemize``
  dependency (Issue #996, after training preprocessing moved to the
  in-house G2P in #995), so the module is no longer installed and an
  import of it can only fail or pull eSpeak NG (GPL) back in.
- Flags ``__import__("piper...")`` and ``importlib.import_module("piper...")``
  (or a bare ``import_module``) with a literal module name.
- Strings and comments are not code: a migration example in a docstring
  passes. A file that does not parse falls back to the old line regex.
- Scope: repo-wide ``*.py`` files and the code cells of ``*.ipynb``
  notebooks (read with ``nbformat`` when it is installed, else as JSON;
  IPython ``%`` / ``!`` lines are blanked first). Markdown cells, Markdown
  docs and TOML/JSON configs are exempt; they may legitimately quote
  ``import piper`` as prose (e.g., a migration guide showing the deprecated
  form).
- Skipped path prefixes: ``tests/fixtures/`` (synthetic parser fixtures).
  Gitignored trees (``.venv/``, ``target/``,
  ``build/``, ``node_modules/``, ``__pycache__/``, ``dist/``) are
  naturally excluded by ``git ls-files``.

Files that may need ALLOWLIST: tests that intentionally exercise co-install
detection (planned in Phase 8, ``tests/**/test_coinstall_*.py``). Add them
when introduced, not preemptively.

Exit codes:
    0  -- no legacy references found
    1  -- references found; offending file:line (or file:cell, line)
          printed to stderr

Override:
    Add the offending file to ALLOWLIST below with a justification.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path


# Local import: shared UTF-8 stdout/stderr reconfiguration for Windows consoles
# so gate output (arrows, dashes) doesn't UnicodeEncodeError on cp932/cp1252.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from platform_utils import force_utf8_output  # noqa: E402


try:
    import nbformat
except ImportError:  # the pre-commit env has no nbformat; read the JSON instead
    nbformat = None


REPO_ROOT = Path(__file__).resolve().parent.parent

# Line regexes, used only for a file that does not parse (see _line_hits).
# Two branches OR'd together.
#
# Branch 1: ``from piper import X`` and ``from piper.<submod> import X``.
#   ``piper`` must be followed by either ``.`` (submodule) or whitespace
#   before ``import`` — a following ``_`` would make it ``piper_train``
#   etc., which is what we want to ALLOW, so ``\s+`` (not ``\w``) after
#   the optional submodule tail rejects that case naturally.
#
# Branch 2: ``import piper`` (with optional ``as alias`` / ``, other`` /
#   comment / EOL).
#   Negative lookahead ``(?![A-Za-z0-9_])`` after literal ``piper``
#   rejects ``piper_train`` / ``piper_plus`` / ``piperclip`` / etc.
LEGACY_IMPORT_RE = re.compile(
    r"^\s*(?:"
    r"from\s+piper(?:\.[A-Za-z_][A-Za-z0-9_.]*)?\s+import\b"
    r"|"
    r"import\s+piper(?![A-Za-z0-9_])"
    r")"
)

# Retired module (Issue #996): ``piper_phonemize`` and its submodules.
# The lookahead keeps unrelated names such as ``piper_phonemizer_x`` legal.
RETIRED_IMPORT_RE = re.compile(
    r"^\s*(?:"
    r"from\s+piper_phonemize(?:\.[A-Za-z_][A-Za-z0-9_.]*)?\s+import\b"
    r"|"
    r"import\s+piper_phonemize(?![A-Za-z0-9_])"
    r")"
)

# Top-level modules that must not be imported. A submodule
# (``piper.voice``) counts as its top-level module.
LEGACY_MODULES: tuple[str, ...] = ("piper", "piper_phonemize")
# Calls that import a module named by a string argument.
DYNAMIC_IMPORT_FUNCS: frozenset[str] = frozenset({"__import__", "import_module"})

# Python file types that are scanned. Notebooks are read cell by cell.
SCANNED_SUFFIXES: frozenset[str] = frozenset({".py", ".ipynb"})

# Path prefixes (POSIX-normalized) that are exempt from the check.
# Add entries with a justification comment. Kept minimal on purpose —
# broad skip lists silently accumulate escape hatches.
SKIP_PREFIXES: tuple[str, ...] = (
    # Synthetic Python fixtures for parser/lint testing may contain
    # deliberately malformed or legacy import lines.
    "tests/fixtures/",
)

# Files explicitly allowed to keep the legacy import form. Document why
# each entry exists. Additions should require code review.
#
# NOTE: Empty at introduction time. The repo-wide `git grep` sweep at
# gate-authoring time returned zero hits, so no bootstrap entries were
# needed. Future entries are expected to fall into the categories listed
# in the module docstring under "False-positive risks".
ALLOWLIST: frozenset[str] = frozenset()


def _is_python_file(path: Path) -> bool:
    """Return True if ``path`` is a ``.py`` source file or a notebook."""
    return path.suffix in SCANNED_SUFFIXES


def _should_skip(rel_posix: str) -> bool:
    """Return True if ``rel_posix`` matches a SKIP_PREFIX or ALLOWLIST entry."""
    if rel_posix in ALLOWLIST:
        return True
    return any(rel_posix.startswith(p) for p in SKIP_PREFIXES)


def _legacy_module(name: str | None) -> str | None:
    """The legacy module ``name`` refers to, or None."""
    if not name:
        return None
    for module in LEGACY_MODULES:
        if name == module or name.startswith(module + "."):
            return module
    return None


def _ast_hits(source: str) -> list[tuple[int, str]]:
    """``(line_no, module)`` for each legacy import in ``source``.

    Reads every ``import`` / ``from ... import`` statement wherever it is
    (after a comma, after ``;``, inside a block) and ``__import__("...")`` /
    ``importlib.import_module("...")`` calls with a literal name. Strings and
    comments are not code, so a migration example in a docstring passes.
    Raises SyntaxError when ``source`` does not parse.
    """
    hits: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if module := _legacy_module(alias.name):
                    hits.append((node.lineno, module))
        elif isinstance(node, ast.ImportFrom):
            # A relative import (``from . import piper``) names a local module.
            if node.level == 0 and (module := _legacy_module(node.module)):
                hits.append((node.lineno, module))
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
            arg = node.args[0]
            if (
                name in DYNAMIC_IMPORT_FUNCS
                and isinstance(arg, ast.Constant)
                and isinstance(arg.value, str)
                and (module := _legacy_module(arg.value))
            ):
                hits.append((node.lineno, module))
    return sorted(set(hits))


def _line_hits(source: str) -> list[tuple[int, str]]:
    """Line-regex fallback for source that does not parse."""
    hits: list[tuple[int, str]] = []
    for i, line in enumerate(source.splitlines(), start=1):
        if RETIRED_IMPORT_RE.match(line):
            hits.append((i, "piper_phonemize"))
        elif LEGACY_IMPORT_RE.match(line):
            hits.append((i, "piper"))
    return hits


def _source_hits(source: str) -> list[tuple[int, str]]:
    try:
        return _ast_hits(source)
    except (SyntaxError, ValueError):
        # Not parsable by this Python (a template, or a NUL byte): keep the
        # old line scan rather than skip the file.
        return _line_hits(source)


def _without_magics(source: str) -> str:
    """Blank IPython magic and shell lines (``%pip``, ``!ls``) so the cell parses.

    The lines stay in place, so line numbers do not move.
    """
    return "\n".join(
        "" if line.lstrip().startswith(("%", "!")) else line
        for line in source.splitlines()
    )


def _notebook_code_cells(path: Path) -> list[str]:
    """Source of each code cell, in order; other cells are prose."""
    if nbformat is not None:
        notebook = nbformat.read(str(path), as_version=4)
        cells = notebook.cells
    else:
        cells = json.loads(path.read_text(encoding="utf-8")).get("cells", [])
    sources = []
    for cell in cells:
        if cell.get("cell_type") != "code":
            sources.append(None)
            continue
        source = cell.get("source", "")
        sources.append("".join(source) if isinstance(source, list) else source)
    return sources


def _check_file(path: Path) -> list[tuple[str, str, str]]:
    """Return ``(location, line, module)`` for each legacy import in ``path``.

    ``location`` is the line number in a ``.py`` file and ``cell N, line M``
    in a notebook (cells counted from 1, all cell types).
    """
    try:
        if path.suffix == ".ipynb":
            cells = _notebook_code_cells(path)
        else:
            cells = None
            text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        # Rare binary-ish .py (generated resource files) — skip, matching
        # the check_secret_path_reference.py convention.
        return []
    except Exception as exc:  # a notebook that is not valid JSON / nbformat
        return [("0", f"cannot read notebook: {exc}", "notebook")]

    hits: list[tuple[str, str, str]] = []
    if cells is None:
        lines = text.splitlines()
        for line_no, module in _source_hits(text):
            hits.append((str(line_no), lines[line_no - 1].rstrip(), module))
        return hits
    for index, source in enumerate(cells, start=1):
        if source is None:
            continue
        lines = source.splitlines()
        for line_no, module in _source_hits(_without_magics(source)):
            hits.append((f"cell {index}, line {line_no}", lines[line_no - 1].rstrip(), module))
    return hits


def _iter_repo_python_files() -> list[Path]:
    """Enumerate tracked ``*.py`` files via ``git ls-files``.

    Falls back to ``rglob`` with explicit ignore dirs when not in a git
    checkout (e.g., release tarball), mirroring
    ``scripts/check_secret_path_reference.py``.
    """
    try:
        tracked = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "ls-files", "-z"],
            capture_output=True,
            check=True,
        ).stdout.decode("utf-8", errors="replace")
        return [
            REPO_ROOT / p
            for p in tracked.split("\0")
            if p and Path(p).suffix in SCANNED_SUFFIXES
        ]
    except (OSError, subprocess.CalledProcessError):
        _IGNORE_DIRS = {
            "build",
            ".venv",
            "venv",
            "node_modules",
            "target",
            "dist",
            ".git",
            "__pycache__",
            ".mypy_cache",
        }
        return [
            p
            for p in REPO_ROOT.rglob("*")
            if p.suffix in SCANNED_SUFFIXES
            and p.is_file()
            and not _IGNORE_DIRS.intersection(p.relative_to(REPO_ROOT).parts)
        ]


def main(argv: list[str]) -> int:
    force_utf8_output()

    # pre-commit passes staged file paths as argv; if none given, do a
    # full-repo sweep (manual invocation / release-time audit).
    if argv:
        paths = [Path(p) for p in argv]
    else:
        paths = _iter_repo_python_files()

    failures: list[tuple[str, str, str, str]] = []
    scanned = 0
    for path in paths:
        if not path.is_file():
            continue
        if not _is_python_file(path):
            continue
        try:
            # as_posix() — forward slashes on every OS so SKIP_PREFIXES /
            # ALLOWLIST entries (which use "/") match on Windows too.
            rel = path.resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:
            rel = path.as_posix()
        if _should_skip(rel):
            continue
        scanned += 1
        for location, content, module in _check_file(path):
            failures.append((rel, location, content, module))

    if not failures:
        print(
            f"OK: scanned {scanned} *.py / *.ipynb file(s); no legacy `import piper` / "
            f"`from piper import` / retired `piper_phonemize` references found "
            f"({len(ALLOWLIST)} files allowlisted, "
            f"{len(SKIP_PREFIXES)} path prefix(es) skipped)."
        )
        return 0

    print(
        f"ERROR: {len(failures)} legacy `piper` / retired `piper_phonemize` "
        "import reference(s) found:",
        file=sys.stderr,
    )
    for rel, location, content, module in failures:
        print(f"  {rel}:{location}: [{module}] {content}", file=sys.stderr)
    if any(module == "piper_phonemize" for *_, module in failures):
        print(
            "\n`piper_phonemize` was retired in Issue #996: piper-plus no longer "
            "ships or depends on it, and training preprocessing uses the "
            "in-house G2P (#995). Use `piper_plus_g2p` instead. See "
            "docs/migration/piper-phonemize-retirement.md.",
            file=sys.stderr,
        )
    print(
        "\nWhy this fails: piper-plus v2.0 renamed the runtime module from "
        "`piper` to `piper_plus`. The bare top-level `piper` module now "
        "belongs to upstream `piper-tts` on PyPI. When both packages are "
        "installed in the same environment (co-install), `from piper "
        "import ...` silently resolves to whichever wheel wins the sys.path "
        "race — typically upstream — and users see subtly wrong behaviour "
        "that they attribute to piper-plus.",
        file=sys.stderr,
    )
    print(
        "\nSee: docs/design/piper-plus-module-rename-v2.md §9 "
        "(silent fallback to upstream `piper-tts` PiperVoice) and "
        "Issue #590.",
        file=sys.stderr,
    )
    print(
        "\nFix options:",
        file=sys.stderr,
    )
    print(
        "  - Rename to `piper_plus` (canonical): "
        "`from piper_plus import PiperVoice`, `import piper_plus`.",
        file=sys.stderr,
    )
    print(
        "  - If the file does not parse, the line regex was used: a "
        "string that starts a line with the import is flagged; fix the "
        "syntax or move the example to a Markdown file under `docs/`.",
        file=sys.stderr,
    )
    print(
        "  - If the file legitimately needs the legacy form (e.g., a "
        "co-install detection test), add its repo-relative POSIX path to "
        "ALLOWLIST in scripts/check_no_legacy_piper_imports.py with a "
        "justification comment.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
