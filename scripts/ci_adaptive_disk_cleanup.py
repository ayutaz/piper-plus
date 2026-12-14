#!/usr/bin/env python3
"""Clean the GitHub Actions runner only when a Trivy image needs it."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence


GIB = 1024**3

# Conservative starting points for the image build working set. The values are
# intentionally per-image because python-inference uses a CUDA base while the
# other security-audit images are smaller CPU images.
REQUIRED_FREE_GIB = {
    "python-inference": 40,
    "webui": 20,
    "wyoming": 20,
}

CLEANUP_PATHS = (
    "/usr/share/dotnet",
    "/usr/local/lib/android",
    "/opt/ghc",
    "/opt/hostedtoolcache/CodeQL",
)


def required_bytes(image: str) -> int:
    try:
        return REQUIRED_FREE_GIB[image] * GIB
    except KeyError as exc:
        known = ", ".join(sorted(REQUIRED_FREE_GIB))
        raise ValueError(f"unknown image {image!r}; expected one of {known}") from exc


def format_gib(value: int) -> str:
    return f"{value / GIB:.1f} GiB"


def cleanup_commands() -> tuple[tuple[str, ...], ...]:
    return (
        ("docker", "system", "prune", "-af"),
        ("sudo", "rm", "-rf", *CLEANUP_PATHS),
    )


def cleanup(
    image: str,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    disk_usage: Callable[..., shutil._ntuple_diskusage] = shutil.disk_usage,
) -> int:
    threshold = required_bytes(image)
    available = disk_usage("/").free
    if available >= threshold:
        print(
            f"{image}: {format_gib(available)} free, threshold "
            f"{format_gib(threshold)}; cleanup skipped"
        )
        return 0

    print(
        f"{image}: {format_gib(available)} free, below threshold "
        f"{format_gib(threshold)}; running cleanup"
    )
    for command in cleanup_commands():
        print("+", " ".join(command))
        result = runner(command, check=False, text=True)
        if result.returncode != 0:
            print(
                f"cleanup command failed with exit code {result.returncode}",
                file=sys.stderr,
            )
            return 1

    remaining = disk_usage("/").free
    print(f"{format_gib(remaining)} free after cleanup")
    if remaining < threshold:
        print(
            f"cleanup left {format_gib(remaining)} free, below threshold "
            f"{format_gib(threshold)}",
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", choices=sorted(REQUIRED_FREE_GIB), required=True)
    args = parser.parse_args(argv)
    return cleanup(args.image)


if __name__ == "__main__":
    raise SystemExit(main())
