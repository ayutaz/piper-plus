#!/usr/bin/env python3
"""Clean the GitHub Actions runner only when a Trivy image needs it."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence


GIB = 1024**3

# Conservative starting points for the image build working set. The values are
# intentionally per-image because python-inference uses a CUDA base while the
# other security-audit images are smaller CPU images.
REQUIRED_FREE_GIB = {
    "python-inference": 40,
    "webui": 20,
    "wyoming": 20,
    "cpp-inference": 30,
}

CLEANUP_PATHS = (
    "/usr/share/dotnet",
    "/usr/local/lib/android",
    "/opt/ghc",
    "/opt/hostedtoolcache/CodeQL",
)
CLEANUP_COMMANDS = (
    ("docker", "system", "prune", "-af"),
    ("sudo", "rm", "-rf", *CLEANUP_PATHS),
)


def required_bytes(image: str) -> int:
    try:
        return REQUIRED_FREE_GIB[image] * GIB
    except KeyError as exc:
        known = ", ".join(sorted(REQUIRED_FREE_GIB))
        raise ValueError(f"unknown image {image!r}; expected one of {known}") from exc


def format_gib(value: int) -> str:
    return f"{value / GIB:.1f} GiB"


def measured_free_bytes() -> int:
    return shutil.disk_usage("/").free


def report_check(image: str) -> int:
    available = measured_free_bytes()
    threshold = required_bytes(image)
    needs_cleanup = available < threshold
    print(
        f"{image}: {format_gib(available)} free, threshold "
        f"{format_gib(threshold)}; needs-cleanup={str(needs_cleanup).lower()}"
    )
    output_path = os.environ.get("GITHUB_OUTPUT")
    if output_path:
        with open(output_path, "a", encoding="utf-8") as output:
            output.write(f"needs-cleanup={str(needs_cleanup).lower()}\n")
    return 0


def verify_space(image: str) -> int:
    available = measured_free_bytes()
    threshold = required_bytes(image)
    print(f"{image}: {format_gib(available)} free after cleanup")
    if available < threshold:
        print(
            f"{image}: post-cleanup free space is below {format_gib(threshold)}",
            file=sys.stderr,
        )
        return 1
    return 0


def cleanup(image: str) -> int:
    threshold = required_bytes(image)
    available = measured_free_bytes()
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
    for command in CLEANUP_COMMANDS:
        print("+", " ".join(command))
        result = subprocess.run(command, check=False, text=True)
        if result.returncode != 0:
            print(
                f"cleanup command failed with exit code {result.returncode}",
                file=sys.stderr,
            )
            return 1

    remaining = measured_free_bytes()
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
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    if args.check_only and args.verify:
        parser.error("--check-only and --verify are mutually exclusive")
    if args.check_only:
        return report_check(args.image)
    if args.verify:
        return verify_space(args.image)
    return cleanup(args.image)


if __name__ == "__main__":
    raise SystemExit(main())
