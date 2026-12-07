#!/usr/bin/env python3
"""A WASM bundle must not ship or load eSpeak NG (#997).

The browser runtime phonemizes with the Rust WASM G2P and `@piper-plus/g2p`.
Before #997 the checkout still carried an eSpeak NG Emscripten build (GPL) in
`src/wasm/openjtalk-web/dist/espeak-ng/`, its download/build scripts, and demo
pages named `piper-espeak-*.html`. The Pages workflow copied
`test/multilingual-demo/*` wholesale, so two of those pages were published
although nothing linked to them.

This script fails on, under each directory given:

* a file or directory whose name contains "espeak" (any case);
* a text file that loads eSpeak NG: the library name `espeakng`
  (`espeakng.js`, `espeakng.worker.js`, the `eSpeakNG` constructor), a path
  or CDN package `espeak-ng/` / `espeak-ng@`, or a link to `piper-espeak*`.

Mentions that load nothing pass: "without eSpeak-ng", the upstream Piper
model-config field `"espeak": {"voice": ...}`, `createSpeakerFeeds`. Binary
files (WASM, ONNX, dictionaries) are not read.

Usage:  check_wasm_no_espeak.py <dir> [<dir> ...]
Exit:   0 = clean, 1 = at least one problem, 2 = bad usage
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

NAME = re.compile(r"espeak", re.IGNORECASE)
LOADS = (
    re.compile(r"espeakng", re.IGNORECASE),
    re.compile(r"espeak-ng[/@]", re.IGNORECASE),
    re.compile(r"piper-espeak", re.IGNORECASE),
)
TEXT_SUFFIXES = {
    ".cjs",
    ".css",
    ".htm",
    ".html",
    ".js",
    ".json",
    ".md",
    ".mjs",
    ".py",
    ".sh",
    ".toml",
    ".ts",
    ".txt",
    ".yaml",
    ".yml",
}


def check_file(path: Path, rel: str) -> list[str]:
    """Problems of one file, reported against ``rel``."""
    problems = []
    if NAME.search(rel):
        problems.append(f"{rel}: file name refers to eSpeak")
    if path.suffix.lower() not in TEXT_SUFFIXES:
        return problems
    try:
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return problems
    for lineno, line in enumerate(text.splitlines(), 1):
        for pattern in LOADS:
            match = pattern.search(line)
            if match:
                problems.append(f"{rel}:{lineno}: references {match.group(0)!r}")
    return problems


def check_tree(root: Path) -> list[str]:
    """Problems of every file under ``root``, with paths relative to it."""
    problems = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            problems += check_file(path, path.relative_to(root).as_posix())
    return problems


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__.strip().splitlines()[-2], file=sys.stderr)
        return 2
    problems = []
    for arg in argv:
        root = Path(arg)
        if not root.is_dir():
            print(f"not a directory: {arg}", file=sys.stderr)
            return 2
        problems += [f"{arg}/{p}" for p in check_tree(root)]
    if problems:
        print("eSpeak assets or references found (#997):")
        for problem in problems:
            print(f"  {problem}")
        return 1
    print(f"No eSpeak assets or references under: {', '.join(argv)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
