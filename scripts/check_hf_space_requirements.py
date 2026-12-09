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

Sources checked (package names and lower version floors):

* ``src/python_run/requirements.txt`` -- the runtime's core dependencies.
* ``src/python_run/pyproject.toml`` extra ``cpu`` -- the ORT provider the
  Space uses (``gpu`` is not used on the Space).
* ``src/python/g2p/pyproject.toml`` extras for the languages the Space
  serves (``SPACE_LANGUAGES``). ``ko`` is not served (``g2pk2`` stays an
  optional comment in the Space requirements).

Usage:
    python scripts/check_hf_space_requirements.py

Exit codes:
    0 -- every required package is named and meets its source floor
    1 -- a package is missing, has a lower floor, or a source file is missing
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.version import InvalidVersion, Version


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
    return [name for name, _requirement, _spec in _requirements_file(path)]


def _requirements_file(path: Path) -> list[tuple[str, Requirement, str]]:
    """Return parsed requirements, failing closed on malformed input."""
    parsed: list[tuple[str, Requirement, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        spec = line.split("#", 1)[0].strip()
        if not spec or spec.startswith("-"):
            continue
        try:
            requirement = Requirement(spec)
        except InvalidRequirement as exc:
            raise ValueError(f"{path}: invalid requirement {spec!r}") from exc
        parsed.append((normalize(requirement.name), requirement, spec))
    return parsed


def _extras(path: Path, extras: tuple[str, ...]) -> list[str]:
    return [req.name for req in _extra_requirements(path, extras)]


def _extra_requirements(path: Path, extras: tuple[str, ...]) -> list[Requirement]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    optional = data.get("project", {}).get("optional-dependencies", {})
    requirements: list[Requirement] = []
    for extra in extras:
        for spec in optional.get(extra, []):
            try:
                requirements.append(Requirement(spec))
            except InvalidRequirement as exc:
                raise ValueError(f"{path}: invalid requirement {spec!r}") from exc
    return requirements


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


def required_requirements(repo: Path) -> dict[str, list[tuple[Requirement, str]]]:
    """Map package names to each source requirement declaring them."""
    required: dict[str, list[tuple[Requirement, str]]] = {}
    sources = [
        (str(RUNTIME_REQUIREMENTS), _requirements_file(repo / RUNTIME_REQUIREMENTS)),
        (
            f"{RUNTIME_PYPROJECT} [{', '.join(RUNTIME_EXTRAS)}]",
            [
                (normalize(req.name), req, str(req))
                for req in _extra_requirements(repo / RUNTIME_PYPROJECT, RUNTIME_EXTRAS)
            ],
        ),
        (
            f"{G2P_PYPROJECT} [{', '.join(SPACE_LANGUAGES)}]",
            [
                (normalize(req.name), req, str(req))
                for req in _extra_requirements(repo / G2P_PYPROJECT, SPACE_LANGUAGES)
            ],
        ),
    ]
    for source, entries in sources:
        for name, requirement, _spec in entries:
            required.setdefault(name, []).append((requirement, source))
    return required


def _lower_floor(requirement: Requirement) -> tuple[Version, bool] | None:
    """Return (version, inclusive) for a requirement's strongest lower bound.

    ``==`` and ``~=`` are inclusive floors. Wildcard pins and requirements
    with no lower bound are ignored. A source requirement with no floor
    therefore imposes no floor on the Space; a Space requirement without a
    floor does not satisfy a source requirement that has one.
    """
    bounds: list[tuple[Version, bool]] = []
    for specifier in requirement.specifier:
        if specifier.operator not in {">=", ">", "==", "~="}:
            continue
        try:
            version = Version(specifier.version)
        except InvalidVersion:
            continue
        bounds.append((version, specifier.operator in {">=", "==", "~="}))
    if not bounds:
        return None
    version = max(version for version, _inclusive in bounds)
    inclusive = all(
        bound_inclusive
        for bound_version, bound_inclusive in bounds
        if bound_version == version
    )
    return version, inclusive


def missing_requirements(repo: Path) -> list[tuple[str, str]]:
    """Return ``(package, declaring source)`` for every package not named."""
    declared = set(requirements_file_names(repo / SPACE_REQUIREMENTS))
    return [
        (name, source)
        for name, source in required_packages(repo).items()
        if name not in declared
    ]


def version_floor_mismatches(repo: Path) -> list[tuple[str, str]]:
    """Return Space requirements whose lower floor is below the vendored one.

    Only unconditional requirements are compared. A marker-specific Space
    entry cannot satisfy an unconditional vendored floor for every Space
    environment; marker-specific source requirements likewise impose no
    unconditional floor here.
    """
    declared: dict[str, list[Requirement]] = {}
    for name, requirement, _spec in _requirements_file(repo / SPACE_REQUIREMENTS):
        declared.setdefault(name, []).append(requirement)

    mismatches: list[tuple[str, str]] = []
    for name, entries in required_requirements(repo).items():
        source_floors = [
            (floor, source)
            for requirement, source in entries
            if requirement.marker is None
            and (floor := _lower_floor(requirement)) is not None
        ]
        if not source_floors or name not in declared:
            continue
        required_floor, source = max(
            source_floors, key=lambda item: (item[0][0], not item[0][1])
        )
        space_floors = [
            floor
            for requirement in declared[name]
            if requirement.marker is None
            and (floor := _lower_floor(requirement)) is not None
        ]
        if not space_floors:
            mismatches.append(
                (name, f"Space has no lower bound; required by {source} (>= {required_floor[0]})")
            )
            continue
        space_floor = max(space_floors, key=lambda item: (item[0], not item[1]))
        lower_version = space_floor[0] < required_floor[0]
        equal_but_weaker = (
            space_floor[0] == required_floor[0]
            and not required_floor[1]
            and space_floor[1]
        )
        if lower_version or equal_but_weaker:
            mismatches.append(
                (
                    name,
                    f"Space floor {space_floor[0]} is below {source} floor {required_floor[0]}",
                )
            )
    return mismatches


def main() -> int:
    for path in (SPACE_REQUIREMENTS, RUNTIME_REQUIREMENTS, RUNTIME_PYPROJECT, G2P_PYPROJECT):
        if not (REPO_ROOT / path).is_file():
            print(f"FAIL missing file: {path}")
            return 1
    try:
        missing = missing_requirements(REPO_ROOT)
        mismatches = version_floor_mismatches(REPO_ROOT)
    except ValueError as exc:
        print(f"FAIL invalid requirement: {exc}")
        return 1
    if missing or mismatches:
        print(f"FAIL {SPACE_REQUIREMENTS} does not name packages the vendored runtime needs:")
        for name, source in missing:
            print(f"  - {name} (declared in {source})")
        for name, reason in mismatches:
            print(f"  - {name} ({reason})")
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
