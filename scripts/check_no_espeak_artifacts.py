#!/usr/bin/env python3
"""Reject legacy phonemization files in a native piper-plus package."""

import argparse
import re
import sys
from pathlib import Path


LEGACY_NAME = re.compile(r"espeak[-_]?ng|libespeak|piper[-_]phonemize", re.I)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error(f"Artifact root is not a directory: {args.root}")

    paths = list(args.root.rglob("*"))
    if not any(path.is_file() for path in paths):
        print(f"Artifact root has no files: {args.root}", file=sys.stderr)
        return 1
    violations = sorted(
        str(path.relative_to(args.root))
        for path in paths
        if LEGACY_NAME.search(path.name)
    )
    if violations:
        for path in violations:
            print(f"Legacy phonemization artifact: {path}", file=sys.stderr)
        return 1
    print(f"No legacy phonemization artifacts in {args.root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
