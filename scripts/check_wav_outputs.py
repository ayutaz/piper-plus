#!/usr/bin/env python3
"""Fail unless every given path is a nonempty, non-silent synthesized WAV.

A failed synthesis must not pass as an empty or placeholder file. Each path is
checked with the same rules as the ARM64 release smoke test
(``check_arm64_runtime.check_wav``): mono PCM16 at 22050 Hz, at least one frame,
and at least ``MIN_AUDIBLE_FRACTION`` of the frames at ``|s| >= AUDIBLE_LEVEL``.
One nonzero sample or 1-LSB noise is silent (#1060). ``--help`` prints the
values from ``check_arm64_runtime``.
"""

from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path

from check_arm64_runtime import AUDIBLE_LEVEL, MIN_AUDIBLE_FRACTION, check_wav


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Fail unless every given path is a nonempty, non-silent synthesized "
            "WAV: mono PCM16 at 22050 Hz with at least "
            f"{MIN_AUDIBLE_FRACTION:.0%} of its frames at |s| >= {AUDIBLE_LEVEL}."
        )
    )
    parser.add_argument(
        "--min-seconds",
        type=float,
        default=0.0,
        help="also fail a WAV shorter than this (default: no minimum)",
    )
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
        if result["duration_seconds"] < args.min_seconds:
            print(
                f"Invalid WAV {path}: {result['duration_seconds']:.2f} s is "
                f"shorter than --min-seconds {args.min_seconds:g}",
                file=sys.stderr,
            )
            failed = True
            continue
        print(
            f"OK {path}: {result['frames']} frames, "
            f"{result['duration_seconds']:.2f} s, sha256 {result['sha256']}"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
