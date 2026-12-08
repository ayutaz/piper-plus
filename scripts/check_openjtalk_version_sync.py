#!/usr/bin/env python3
"""Validate that the C++ OpenJTalk pin and the Python pyopenjtalk-plus
dependency reference the same upstream version.

Background:
    ``cmake/ExternalDeps.cmake`` downloads the OpenJTalk library + the JA
    dictionary directly from a pyopenjtalk-plus tarball URL with a hardcoded
    version (e.g., ``pyopenjtalk_plus-0.4.1.post7.tar.gz``). The Python
    runtime separately ``import pyopenjtalk`` from the installed package.
    The Python pin comes from two possible places:

      - ``pyproject.toml::project.dependencies`` (static list), or
      - ``pyproject.toml::dynamic = ["dependencies"]`` resolved by setup.py
        from a sibling ``requirements*.txt`` (the runtime package's pattern).

    If the pyproject/requirements pin and the cmake URL drift apart, then:

      - Training (Python) sees one OpenJTalk dictionary / behaviour.
      - Inference (C++) sees a different one.

    The drift can change accent-phrase rules (NJD), fullcontext labels, and
    in extreme cases phoneme output — silently making the pretrained model
    underperform on the C++ runtime.

Detection rules (Issue #1048 — every violation fails):

  1. Extract the version from the cmake URL.
  2. Every ``uv.lock`` in ``LOCK_FILES`` (root, ``environments/webui``,
     ``src/python/g2p``) must exist, must resolve ``pyopenjtalk-plus``, and
     every resolved version must equal the cmake version. This is the
     version Python actually installs; the specifiers below only bound it.
     Every sdist URL in ``SDIST_FILES`` (the Go build script) must name the
     cmake version too.
     ``docs/spec/openjtalk-version-known-drift.toml`` lists drift that is
     tracked in an issue (Issue #1075 decides which version to align on).
     An entry matches one file, one version, and only while cmake pins the
     version it names; an entry whose file already matches cmake fails as
     stale, and so does an entry for a file the gate does not check.
  3. Walk every ``pyproject.toml`` and every ``requirements*.txt`` in the
     repo and collect every spec mentioning ``pyopenjtalk-plus``. At least
     one must exist (a cmake pin with nothing to compare against fails).
  4. The cmake version must satisfy every constraint, range operators
     (``>=`` ``<=`` ``>`` ``<`` ``!=``) included. A constraint that cannot
     be parsed fails. A bare name (no constraint) is reported, not failed:
     the locks still pin the version.

Before #1048, (2) did not exist, a range violation was only a WARN, and no
reference at all exited 0. With every in-repo spec a range, the gate could
not fail: ``>=0.5.0`` against cmake post8, or a cmake URL moved to 0.3.0,
both passed, while cmake (post8) and the root ``uv.lock`` (post9) drifted.

Without ``packaging`` the gate compares with a small built-in subset of PEP
440 (release segments plus ``.postN``) and fails on anything outside it,
instead of only checking ``==`` / ``~=`` as it used to.

Exit codes:
    0 -- cmake, the locks and every constraint agree
    1 -- any drift, missing lock / reference, or unparseable constraint
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

from platform_utils import force_utf8_output


force_utf8_output()

REPO_ROOT = Path(__file__).resolve().parent.parent
CMAKE_FILE = REPO_ROOT / "cmake" / "ExternalDeps.cmake"
PACKAGE = "pyopenjtalk-plus"

# uv.lock files whose resolved pyopenjtalk-plus must equal the cmake version
# (POSIX paths relative to REPO_ROOT).
LOCK_FILES: tuple[str, ...] = (
    "uv.lock",
    "environments/webui/uv.lock",
    "src/python/g2p/uv.lock",
)

# Build scripts that download the pyopenjtalk-plus sdist themselves
# (POSIX paths relative to REPO_ROOT). The version in the URL must equal the
# cmake version.
SDIST_FILES: tuple[str, ...] = ("src/go/scripts/build-openjtalk.sh",)

# Drift that is tracked in an issue: which file, which version, against which
# cmake version, and why. Data, not code, so the exception and its reason are
# reviewed where they are declared (POSIX path relative to REPO_ROOT).
KNOWN_DRIFT_FILE = "docs/spec/openjtalk-version-known-drift.toml"
_ISSUE_RE = re.compile(r"^#\d+$")
_DRIFT_FIELDS = ("site", "cmake", "version", "issue", "reason")

try:
    from packaging.specifiers import SpecifierSet  # type: ignore[import-not-found]
    from packaging.version import Version  # type: ignore[import-not-found]

    HAS_PACKAGING = True
except ImportError:
    HAS_PACKAGING = False


def _find_pyprojects() -> list[Path]:
    return [
        p
        for p in REPO_ROOT.rglob("pyproject.toml")
        if not any(
            part in {".venv", "venv", "node_modules", "target", "build", ".tox"}
            for part in p.parts
        )
    ]


def _find_requirements() -> list[Path]:
    """Find requirements*.txt files (excluding common vendored locations)."""
    out: list[Path] = []
    for pattern in ("requirements*.txt",):
        for p in REPO_ROOT.rglob(pattern):
            if any(
                part in {".venv", "venv", "node_modules", "target", "build", ".tox"}
                for part in p.parts
            ):
                continue
            out.append(p)
    return out


_CMAKE_URL_RE = re.compile(r"pyopenjtalk_plus-(\d+\.\d+\.\d+(?:\.post\d+)?)\.tar\.gz")


def _extract_cmake_version(path: Path) -> str | None:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    m = _CMAKE_URL_RE.search(text)
    return m.group(1) if m else None


_PYOPENJTALK_NAME_RE = re.compile(r"^\s*(pyopenjtalk[a-zA-Z0-9_-]*)", re.IGNORECASE)


def _extract_constraint(spec: str) -> tuple[str, str]:
    """Split ``pyopenjtalk-plus>=0.4.1.post8`` into ``("pyopenjtalk-plus",
    ">=0.4.1.post8")``. Returns ``("", "")`` if not parseable.
    """
    s = spec.strip()
    # Strip environment markers like "pkg>=1; python_version >= '3.10'"
    s = s.split(";", 1)[0].strip()
    # Strip inline comments
    s = s.split("#", 1)[0].strip()
    if not s:
        return ("", "")
    m = _PYOPENJTALK_NAME_RE.match(s)
    if not m:
        return ("", "")
    name = m.group(1)
    constraint = s[len(m.group(0)) :].strip()
    # constraint may have square brackets for extras: pyopenjtalk-plus[foo]>=1
    constraint = re.sub(r"^\[[^\]]*\]", "", constraint).strip()
    return (name, constraint)


def _extract_pyproject_specs(pyproject: Path) -> list[tuple[str, str]]:
    """Return ``(spec_string, location_hint)`` for every pyopenjtalk-plus
    mention in a pyproject.toml file.
    """
    if not pyproject.exists():
        return []
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError:
        return []

    specs: list[tuple[str, str]] = []
    project = data.get("project", {})

    # Static dependencies (only present when dependencies is NOT in dynamic).
    for dep in project.get("dependencies", []):
        if "pyopenjtalk" in dep.lower():
            specs.append((dep, "project.dependencies"))

    for group, deps in (project.get("optional-dependencies") or {}).items():
        for dep in deps:
            if "pyopenjtalk" in dep.lower():
                specs.append((dep, f"project.optional-dependencies.{group}"))

    # dependency-groups (PEP 735)
    for group, deps in (data.get("dependency-groups") or {}).items():
        if isinstance(deps, list):
            for dep in deps:
                if isinstance(dep, str) and "pyopenjtalk" in dep.lower():
                    specs.append((dep, f"dependency-groups.{group}"))

    # tool.poetry.dependencies / tool.uv.dependencies (uncommon but possible)
    tool = data.get("tool", {})
    for tooltable_key in ("poetry", "uv"):
        tooltable = tool.get(tooltable_key, {})
        deps = tooltable.get("dependencies", {})
        if isinstance(deps, dict):
            for name, val in deps.items():
                if "pyopenjtalk" in name.lower():
                    specs.append(
                        (f"{name}{val!s}", f"tool.{tooltable_key}.dependencies")
                    )

    return specs


def _extract_requirements_specs(path: Path) -> list[tuple[str, str]]:
    """Return ``(spec_string, line_no_hint)`` for every pyopenjtalk-plus
    line in a requirements*.txt file.
    """
    if not path.exists():
        return []
    try:
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return []
    out: list[tuple[str, str]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        # `-r other.txt` inclusion is not recursed; treat as out of scope.
        if stripped.startswith("-"):
            continue
        if "pyopenjtalk" in stripped.lower():
            out.append((stripped, f"line {line_no}"))
    return out


def _normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _extract_lock_versions(path: Path) -> list[str]:
    """Return every resolved ``pyopenjtalk-plus`` version in a ``uv.lock``.

    uv can fork a resolution by environment marker, so a lock may carry the
    package more than once.
    """
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return [
        str(pkg.get("version", ""))
        for pkg in data.get("package", [])
        if _normalize_name(str(pkg.get("name", ""))) == PACKAGE
    ]


_FALLBACK_VERSION_RE = re.compile(r"^(\d+(?:\.\d+)*)(?:[.-]?post(\d+))?$")
_FALLBACK_SPEC_RE = re.compile(r"^(~=|==|!=|<=|>=|<|>)\s*(\S+)$")


def _fallback_parse(version: str) -> tuple[tuple[int, ...], int]:
    m = _FALLBACK_VERSION_RE.match(version.strip())
    if not m:
        raise ValueError(f"unsupported version {version!r}")
    release = tuple(int(x) for x in m.group(1).split("."))
    post = int(m.group(2)) if m.group(2) is not None else -1
    return release, post


def _fallback_key(
    release: tuple[int, ...], post: int, width: int
) -> tuple[tuple[int, ...], int]:
    return release + (0,) * (width - len(release)), post


def _fallback_contains(constraint: str, version: str) -> bool:
    """Evaluate ``constraint`` against ``version`` without ``packaging``.

    Covers the subset of PEP 440 this repository uses: release segments, an
    optional ``.postN``, the operators ``== != >= <= > < ~=`` and a trailing
    ``.*`` on ``==`` / ``!=``. Anything else raises ``ValueError`` so the
    caller fails instead of passing an unchecked constraint.
    """
    v_rel, v_post = _fallback_parse(version)
    for raw in constraint.split(","):
        clause = raw.strip()
        m = _FALLBACK_SPEC_RE.match(clause)
        if not m:
            raise ValueError(f"unsupported specifier {clause!r}")
        op, target = m.groups()
        if op in ("==", "!=") and target.endswith(".*"):
            prefix = tuple(int(x) for x in target[:-2].split("."))
            padded = v_rel + (0,) * max(0, len(prefix) - len(v_rel))
            ok = padded[: len(prefix)] == prefix
            if (op == "==") != ok:
                return False
            continue
        t_rel, t_post = _fallback_parse(target)
        width = max(len(v_rel), len(t_rel))
        v = _fallback_key(v_rel, v_post, width)
        t = _fallback_key(t_rel, t_post, width)
        if op == "==":
            ok = v == t
        elif op == "!=":
            ok = v != t
        elif op == ">=":
            ok = v >= t
        elif op == "<=":
            ok = v <= t
        elif op == "<":
            ok = v < t
        elif op == ">":
            # PEP 440: ``>V`` excludes post-releases of V unless V is one.
            ok = v > t and not (t_post == -1 and v[0] == t[0])
        else:  # ~=
            if len(t_rel) < 2:
                raise ValueError(f"~= needs two release segments: {clause!r}")
            ok = v >= t and v_rel[: len(t_rel) - 1] == t_rel[:-1]
        if not ok:
            return False
    return True


def _classify_drift(spec: str, cmake_version: str) -> tuple[str, str]:
    """Return ``(severity, detail)`` for a single spec.

    ``severity`` is one of:
      - ``"ok"``: cmake_version satisfies the constraint.
      - ``"unconstrained"``: no version constraint at all.
      - ``"error"``: the constraint (pin or range) excludes cmake_version.
      - ``"parse-error"``: could not interpret the constraint.
    """
    _, constraint = _extract_constraint(spec)
    if not constraint:
        return ("unconstrained", "")

    try:
        if HAS_PACKAGING:
            satisfied = Version(cmake_version) in SpecifierSet(constraint)
        else:
            satisfied = _fallback_contains(constraint, cmake_version)
    except Exception as e:  # noqa: BLE001
        return ("parse-error", f"could not parse {constraint!r}: {e}")

    if satisfied:
        return ("ok", "")
    return ("error", f"cmake {cmake_version} does not satisfy {constraint!r}")


def _load_known_drift() -> tuple[dict[str, dict[str, str]], list[str]]:
    """Read ``KNOWN_DRIFT_FILE``. Return ``({site: entry}, errors)``.

    The file needs ``[meta] spec_version = 1``. Every entry needs ``site``,
    ``cmake``, ``version``, ``issue`` (``#N``) and a non-empty ``reason``, and
    nothing else (``forward_compat_policy = "strict"``); a site may appear
    once. A missing or unreadable file is an error: with no drift left the
    file stays, with no entries.
    """
    path = REPO_ROOT / KNOWN_DRIFT_FILE
    if not path.exists():
        return {}, [f"{KNOWN_DRIFT_FILE}: missing (keep it, with no entries)"]
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, OSError) as e:
        return {}, [f"{KNOWN_DRIFT_FILE}: could not read: {e}"]
    errors: list[str] = []
    meta = data.get("meta")
    if not isinstance(meta, dict) or meta.get("spec_version") != 1:
        errors.append(f"{KNOWN_DRIFT_FILE}: [meta] spec_version must be 1")
    entries = data.get("drift", [])
    if not isinstance(entries, list):
        return {}, errors + [f"{KNOWN_DRIFT_FILE}: [[drift]] must be an array"]
    known: dict[str, dict[str, str]] = {}
    checked = set(LOCK_FILES) | set(SDIST_FILES)
    for n, entry in enumerate(entries, start=1):
        where = f"{KNOWN_DRIFT_FILE}: drift #{n}"
        if not isinstance(entry, dict):
            errors.append(f"{where}: must be a table")
            continue
        missing = [
            k
            for k in _DRIFT_FIELDS
            if not isinstance(entry.get(k), str) or not entry[k].strip()
        ]
        if missing:
            errors.append(f"{where}: missing or empty {', '.join(missing)}")
            continue
        unknown = sorted(set(entry) - set(_DRIFT_FIELDS))
        if unknown:
            errors.append(f"{where}: unknown field(s) {', '.join(unknown)}")
            continue
        site = entry["site"]
        if not _ISSUE_RE.match(entry["issue"]):
            errors.append(f"{where}: issue must look like '#1075'")
        if site not in checked:
            errors.append(
                f"{where}: site {site!r} is not a file the gate checks "
                "(LOCK_FILES / SDIST_FILES)"
            )
            continue
        if site in known:
            errors.append(f"{where}: site {site!r} is listed twice")
            continue
        known[site] = entry
    return known, errors


def _read_site_versions(rel: str) -> tuple[list[str] | None, str | None]:
    """Return ``(versions, error)`` for one lock file or sdist build script."""
    path = REPO_ROOT / rel
    if not path.exists():
        return None, (
            f"{rel}: file missing — cannot verify {PACKAGE} (if it moved, "
            "update LOCK_FILES / SDIST_FILES)"
        )
    if rel in LOCK_FILES:
        try:
            versions = _extract_lock_versions(path)
        except (tomllib.TOMLDecodeError, OSError) as e:
            return None, f"{rel}: could not read lock: {e}"
        if not versions:
            return None, f"{rel}: {PACKAGE} is not resolved in this lock"
        return versions, None
    versions = _CMAKE_URL_RE.findall(path.read_text(encoding="utf-8"))
    if not versions:
        return None, f"{rel}: no pyopenjtalk_plus-<version>.tar.gz URL found"
    return versions, None


def _check_sites(cmake_version: str) -> tuple[list[str], list[str]]:
    """Return ``(errors, notes)`` for the uv.lock / sdist comparison."""
    known_drift, errors = _load_known_drift()
    notes: list[str] = []
    for rel in (*LOCK_FILES, *SDIST_FILES):
        known = known_drift.get(rel)
        versions, error = _read_site_versions(rel)
        if error is not None:
            errors.append(error)
            continue
        assert versions is not None
        drift = sorted({v for v in versions if v != cmake_version})
        if not drift:
            if known is not None:
                errors.append(
                    f"{rel}: uses {cmake_version} like cmake, but "
                    f"{KNOWN_DRIFT_FILE} still lists it at {known['version']} "
                    f"({known['issue']}) — remove the stale entry"
                )
            else:
                notes.append(f"{rel}: {PACKAGE} == {cmake_version}")
            continue
        if (
            known is not None
            and known["cmake"] == cmake_version
            and drift == [known["version"]]
        ):
            notes.append(
                f"{rel}: {PACKAGE} == {drift[0]} (known drift from cmake "
                f"{cmake_version}, tracked in {known['issue']})"
            )
            continue
        errors.append(
            f"{rel}: uses {PACKAGE} {', '.join(drift)} but cmake pins "
            f"{cmake_version}"
            + (
                f" ({KNOWN_DRIFT_FILE} allows only {known['version']} while "
                f"cmake pins {known['cmake']})"
                if known
                else ""
            )
        )
    return errors, notes


def main() -> int:
    cmake_version = _extract_cmake_version(CMAKE_FILE)
    if cmake_version is None:
        print(
            f"ERROR: could not extract pyopenjtalk_plus version from "
            f"{CMAKE_FILE.relative_to(REPO_ROOT)}",
            file=sys.stderr,
        )
        return 1

    pyprojects = _find_pyprojects()
    reqfiles = _find_requirements()

    # Collect every (source, spec, location) tuple.
    all_specs: list[tuple[Path, str, str]] = []
    for p in pyprojects:
        for spec, loc in _extract_pyproject_specs(p):
            all_specs.append((p, spec, loc))
    for p in reqfiles:
        for spec, loc in _extract_requirements_specs(p):
            all_specs.append((p, spec, loc))

    errors: list[str] = []
    unconstrained: list[tuple[Path, str, str]] = []

    if not all_specs:
        errors.append(
            f"no {PACKAGE} reference in any pyproject.toml / requirements*.txt "
            f"({len(pyprojects)} + {len(reqfiles)} scanned) — the cmake pin "
            "has nothing to be compared against"
        )

    for p, spec, loc in all_specs:
        severity, detail = _classify_drift(spec, cmake_version)
        if severity == "ok":
            continue
        rel = p.relative_to(REPO_ROOT).as_posix()
        if severity == "unconstrained":
            unconstrained.append((p, spec, loc))
        else:  # error / parse-error
            errors.append(f"{rel}: [{loc}] {spec!r}\n    {detail}")

    lock_errors, lock_notes = _check_sites(cmake_version)
    errors.extend(lock_errors)

    print(f"INFO: cmake/ExternalDeps.cmake pins {PACKAGE} == {cmake_version}")
    print(
        f"INFO: scanned {len(all_specs)} reference(s) across "
        f"{len(pyprojects)} pyproject.toml + {len(reqfiles)} requirements*.txt"
    )
    if not HAS_PACKAGING:
        print(
            "INFO: `packaging` library not importable — using the built-in "
            "PEP 440 subset (unsupported syntax fails)."
        )
    for note in lock_notes:
        print(f"INFO: {note}")

    if unconstrained:
        print(f"\nINFO: {len(unconstrained)} unconstrained reference(s):")
        for p, spec, loc in unconstrained:
            print(f"  {p.relative_to(REPO_ROOT).as_posix()}: [{loc}] {spec!r}")

    if errors:
        print(
            f"\nERROR: {len(errors)} OpenJTalk version mismatch(es) against "
            f"cmake {cmake_version}:",
            file=sys.stderr,
        )
        for err in errors:
            print(f"  {err}", file=sys.stderr)
        print(
            "\nFix: align cmake/ExternalDeps.cmake (URL + SHA256), the uv.lock "
            "files, the sdist build scripts and every pyopenjtalk-plus "
            f"constraint on one version, or record tracked drift in "
            f"{KNOWN_DRIFT_FILE}.",
            file=sys.stderr,
        )
        return 1

    print(f"\nOK: locks and constraints agree with cmake {cmake_version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
