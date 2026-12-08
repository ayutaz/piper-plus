#!/usr/bin/env python3
"""Fail unless every given path is a nonempty, non-silent synthesized WAV.

A failed synthesis must not pass as an empty or placeholder file. Each path is
checked with the same rules as the ARM64 release smoke test
(``check_arm64_runtime.check_wav``): mono PCM16 at 22050 Hz, at least one frame,
and at least one nonzero sample.
"""

from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path

from check_arm64_runtime import check_wav


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wavs", nargs="+", type=Path)
    args = parser.parse_args()
    failed = False
    for path in args.wavs:
        try:
            result = check_wav(path)
        except (OSError, EOFError, ValueError, wave.Error) as exc:
            print(f"Invalid WAV {path}: {type(exc).__name__}: {exc}", file=sys.stderr)
            failed = True
            continue
        print(
            f"OK {path}: {result['frames']} frames, "
            f"{result['duration_seconds']:.2f} s, sha256 {result['sha256']}"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
