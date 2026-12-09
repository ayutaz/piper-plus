#!/usr/bin/env python3
"""HF Space requirements must name every dependency of the vendored runtime.

The deploy workflow copies ``src/python_run/piper_plus`` and
``src/python/g2p/piper_plus_g2p`` into the Space as plain source trees, so
their own dependency declarations are never installed there. Only
``huggingface-space/requirements.txt`` is. A package the runtime declares but
the Space requirements omit is only present by luck (another package pulls it
in) or not at all.

#1098: ``piper_plus.phonemize.ssml`` started importing ``defusedxml`` (#985,
declared in ``src/python_run/requirements.txt``), the Space requirements did
not name it, and only ``nltk``'s own dependency on it kept the Space build
importable. This gate requires each one to be named directly.

Sources checked (package names only; version floors are not compared):

* ``src/python_run/requirements.txt`` -- the runtime's core dependencies.
* ``src/python_run/pyproject.toml`` extra ``cpu`` -- the ORT provider the
  Space uses (``gpu`` is not used on the Space).
* ``src/python/g2p/pyproject.toml`` extras for the languages the Space
  serves (``SPACE_LANGUAGES``). ``ko`` is not served (``g2pk2`` stays an
  optional comment in the Space requirements).

Usage:
    python scripts/check_hf_space_requirements.py

Exit codes:
    0 -- every required package is named in the Space requirements
    1 -- a package is missing, or a source file is missing
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
SPACE_REQUIREMENTS = Path("huggingface-space/requirements.txt")
RUNTIME_REQUIREMENTS = Path("src/python_run/requirements.txt")
RUNTIME_PYPROJECT = Path("src/python_run/pyproject.toml")
RUNTIME_EXTRAS = ("cpu",)
G2P_PYPROJECT = Path("src/python/g2p/pyproject.toml")
# The 6 languages the Space's models are trained on (see huggingface-space/app.py).
SPACE_LANGUAGES = ("ja", "en", "zh", "es", "fr", "pt")

_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def normalize(name: str) -> str:
    """PEP 503 name normalization."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _requirement_name(spec: str) -> str | None:
    spec = spec.split("#", 1)[0].strip()
    if not spec or spec.startswith("-"):
        return None
    match = _NAME.match(spec)
    return normalize(match.group(1)) if match else None


def requirements_file_names(path: Path) -> list[str]:
    names = []
    for line in path.read_text(encoding="utf-8").splitlines():
        name = _requirement_name(line)
        if name:
            names.append(name)
    return names


def _extras(path: Path, extras: tuple[str, ...]) -> list[str]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    optional = data.get("project", {}).get("optional-dependencies", {})
    names = []
    for extra in extras:
        for spec in optional.get(extra, []):
            name = _requirement_name(spec)
            if name:
                names.append(name)
    return names


def required_packages(repo: Path) -> dict[str, str]:
    """Map each required package name to the source that declares it."""
    required: dict[str, str] = {}
    sources = [
        (str(RUNTIME_REQUIREMENTS), requirements_file_names(repo / RUNTIME_REQUIREMENTS)),
        (
            f"{RUNTIME_PYPROJECT} [{', '.join(RUNTIME_EXTRAS)}]",
            _extras(repo / RUNTIME_PYPROJECT, RUNTIME_EXTRAS),
        ),
        (
            f"{G2P_PYPROJECT} [{', '.join(SPACE_LANGUAGES)}]",
            _extras(repo / G2P_PYPROJECT, SPACE_LANGUAGES),
        ),
    ]
    for source, names in sources:
        for name in names:
            required.setdefault(name, source)
    return required


def missing_requirements(repo: Path) -> list[tuple[str, str]]:
    """Return ``(package, declaring source)`` for every package not named."""
    declared = set(requirements_file_names(repo / SPACE_REQUIREMENTS))
    return [
        (name, source)
        for name, source in required_packages(repo).items()
        if name not in declared
    ]


def main() -> int:
    for path in (SPACE_REQUIREMENTS, RUNTIME_REQUIREMENTS, RUNTIME_PYPROJECT, G2P_PYPROJECT):
        if not (REPO_ROOT / path).is_file():
            print(f"FAIL missing file: {path}")
            return 1
    missing = missing_requirements(REPO_ROOT)
    if missing:
        print(f"FAIL {SPACE_REQUIREMENTS} does not name packages the vendored runtime needs:")
        for name, source in missing:
            print(f"  - {name} (declared in {source})")
        print(
            "The Space copies piper_plus / piper_plus_g2p as source, so only "
            f"{SPACE_REQUIREMENTS} is installed. Add each package there "
            "with the floor its source declares."
        )
        return 1
    count = len(required_packages(REPO_ROOT))
    print(f"OK {SPACE_REQUIREMENTS} names all {count} packages the vendored runtime needs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
