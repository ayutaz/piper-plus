#!/usr/bin/env python3
"""Read the one pyopenjtalk-plus version shared by the three uv locks."""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path


PACKAGE = "pyopenjtalk-plus"
LOCKFILES = ("uv.lock", "src/python/g2p/uv.lock", "environments/webui/uv.lock")
VERSION_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(?:\.post[0-9]+)?$")


def read_locked_version(root: Path) -> str:
    versions: list[tuple[str, str]] = []
    for relative in LOCKFILES:
        path = root / relative
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise ValueError(f"cannot read {relative}: {exc}") from exc
        matches = [
            package.get("version")
            for package in data.get("package", [])
            if package.get("name") == PACKAGE
        ]
        if (
            len(matches) != 1
            or not isinstance(matches[0], str)
            or not VERSION_RE.fullmatch(matches[0])
        ):
            raise ValueError(f"{relative}: expected exactly one locked {PACKAGE}")
        versions.append((relative, matches[0]))
    unique = {version for _, version in versions}
    if len(unique) != 1:
        details = ", ".join(f"{path}={version}" for path, version in versions)
        raise ValueError(f"the three locks disagree: {details}")
    return versions[0][1]


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    try:
        version = read_locked_version(root)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(version)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
