"""Audit the installed dependency closure, not just newly changed lock entries.

Run in a clean wheel consumer environment. Repeat --root to select extras,
for example --root 'piper-plus[cpu,http]' --root 'piper-plus-g2p[all]'.
Reports declared license metadata; it does not replace archive license review.

--overrides-from <pyproject.toml> reads `[tool.uv] override-dependencies`: a
version mismatch on an overridden package is accepted when the installed
version satisfies the override (environments/webui overrides gradio's
`pillow<13.0`).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import re
import tomllib
from pathlib import Path

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


FORBIDDEN_DISTRIBUTIONS = {"distance", "g2p-en"}
COPYLEFT = re.compile(
    r"\b(?:AGPL|LGPL|GPL)(?:\b|(?=v?\d))|GNU (?:LESSER |AFFERO )?GENERAL PUBLIC", re.I
)
# The whole License field is checked for COPYLEFT. Only its first line used to
# be checked when it was 300+ characters long, so GPL text further down passed
# (#1060). A distribution listed here had its long License text reviewed: the
# GPL is named only in bundled or historical text, not as the license of the
# distribution. Its License field is checked on the first line only, with
# License-Expression and the classifiers. Key: canonical name; value: why.
REVIEWED_LICENSE_TEXT: dict[str, str] = {
    "pandas": (
        "the License field bundles the PSF license text, whose release history "
        "table says 'GPL-compatible' and whose CNRI clause names the GNU "
        "General Public License; pandas itself is BSD-3-Clause"
    ),
    "numpy": (
        "the Linux and Windows wheels list the vendored GCC runtime "
        "(numpy.libs/libgfortran) under GPL-3.0-with-GCC-exception in the "
        "License field; the runtime library exception lets non-GPL programs "
        "link it, and numpy itself is BSD-3-Clause"
    ),
}


def load_overrides(pyproject: Path) -> list[str]:
    with pyproject.open("rb") as f:
        data = tomllib.load(f)
    return list(data.get("tool", {}).get("uv", {}).get("override-dependencies", []))


def audit(distributions, roots: list[str], overrides: list[str] = ()) -> dict:
    override_specs = {
        canonicalize_name(Requirement(o).name): Requirement(o).specifier
        for o in overrides
    }
    index = {}
    errors = []
    for dist in distributions:
        name = canonicalize_name(dist.metadata["Name"])
        if name in index:
            errors.append(f"Duplicate installed distribution: {name}")
        index[name] = dist
        if name in FORBIDDEN_DISTRIBUTIONS:
            errors.append(f"Forbidden installed distribution: {name}")

    queue = [(Requirement(root), "requested root") for root in roots]
    visited = set()
    packages = {}
    environment = default_environment()
    while queue:
        requirement, parent = queue.pop()
        name = canonicalize_name(requirement.name)
        if name not in index:
            errors.append(f"Missing dependency: {parent} -> {requirement}")
            continue
        dist = index[name]
        override = override_specs.get(name)
        overridden = override is not None and dist.version in override
        if (
            requirement.specifier
            and dist.version not in requirement.specifier
            and not overridden
        ):
            errors.append(
                f"Version mismatch: {parent} -> {requirement}; installed {dist.version}"
            )
        key = (name, tuple(sorted(requirement.extras)))
        if key in visited:
            continue
        visited.add(key)
        metadata = dist.metadata
        expression = metadata.get("License-Expression", "")
        license_text = metadata.get("License", "")
        classifiers = metadata.get_all("Classifier", [])
        license_classifiers = [c for c in classifiers if c.startswith("License ::")]
        declared = [
            expression,
            license_text if len(license_text) < 300 else license_text.splitlines()[0],
            *license_classifiers,
        ]
        if not any(s and s.upper() != "UNKNOWN" for s in declared):
            errors.append(f"Unreviewed license metadata: {name}")
        checked = (
            declared
            if name in REVIEWED_LICENSE_TEXT
            else [expression, license_text, *license_classifiers]
        )
        if any(COPYLEFT.search(s) for s in checked):
            errors.append(
                f"GPL/LGPL/AGPL license in dependency closure: {parent} -> {name}: {declared}"
            )
        packages[name] = {
            "version": dist.version,
            "license_expression": expression,
            "license": license_text[:300],
            "license_classifiers": license_classifiers,
        }
        for dependency in dist.requires or []:
            child = Requirement(dependency)
            contexts = {"", *requirement.extras}
            if child.marker and not any(
                child.marker.evaluate({**environment, "extra": extra})
                for extra in contexts
            ):
                continue
            queue.append((child, name))
    return {
        "roots": roots,
        "packages": dict(sorted(packages.items())),
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--overrides-from", type=Path)
    args = parser.parse_args()
    overrides = load_overrides(args.overrides_from) if args.overrides_from else []
    result = audit(importlib.metadata.distributions(), args.root, overrides)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for error in result["errors"]:
        print(f"ERROR: {error}")
    print(
        f"Audited {len(result['packages'])} installed runtime dependencies; {len(result['errors'])} errors"
    )
    return int(bool(result["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
