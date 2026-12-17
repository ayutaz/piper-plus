#!/usr/bin/env python3
"""Fetch the archives the CMake build downloads, ahead of it, with retries.

CMake's own download retries only some curl errors (connect, DNS, timeout,
TLS handshake) and waits about 85 seconds in all. On Windows it also cannot
skip the certificate revocation check, so a CRYPT_E_REVOCATION_OFFLINE from
the revocation server failed the googletest fetch outright.

This script fetches the same pinned archives with urllib (standard library
only; it retries HTTP 408/429/5xx and network errors with exponential backoff,
and tries each mirror in turn) into DEST, and checks each hash. Pass DEST to
CMake as ``-DPIPER_DOWNLOAD_CACHE_DIR=DEST`` (cmake/DownloadCache.cmake):
CMake then reads the local copy first, still verifies its hash, and still
falls back to the network when a file is missing.

The pins below must match the CMake files; tests/scripts/
test_prefetch_cmake_deps.py fails when they drift.

Usage:
    prefetch_cmake_deps.py DEST [--with-onnxruntime] [--best-effort]
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Dep:
    file_name: str
    urls: tuple[str, ...]
    algorithm: str  # hashlib name: "sha256" / "sha512"
    digest: str
    cmake_file: str  # where CMake pins the same archive


DEPS: dict[str, Dep] = {
    "googletest": Dep(
        "googletest-1.14.0.zip",
        (
            "https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip",
            "https://codeload.github.com/google/googletest/zip/refs/tags/v1.14.0",
        ),
        "sha256",
        "1f357c27ca988c3f7c6b4bf68a9395005ac6761f034046e9dde0896e3aba00e4",
        "cmake/Testing.cmake",
    ),
    "fmt": Dep(
        "fmt-10.0.0.zip",
        (
            "https://github.com/fmtlib/fmt/archive/refs/tags/10.0.0.zip",
            "https://codeload.github.com/fmtlib/fmt/zip/refs/tags/10.0.0",
        ),
        "sha512",
        "e7c451e822bf4e5c1b7668e4e79785b3346459057b6b657d6fd2c7232dd5a429"
        "17c513bd976a11a67d83ed37a8e2251895ceefc61326f09c229dbc268d8da1d1",
        "cmake/ExternalDeps.cmake",
    ),
    "spdlog": Dep(
        "spdlog-1.12.0.zip",
        (
            "https://github.com/gabime/spdlog/archive/refs/tags/v1.12.0.zip",
            "https://codeload.github.com/gabime/spdlog/zip/refs/tags/v1.12.0",
        ),
        "sha512",
        "6a59a7fda59b81fc08921e06bac27f2b175a14560c25f85369987e976b907f93"
        "7089b0082f06baa8819ca6a04998ba9c1fcf982b8b33fd7fe9aafb793b9c1bb7",
        "cmake/ExternalDeps.cmake",
    ),
    "pyopenjtalk-plus": Dep(
        "pyopenjtalk_plus-0.4.1.post9.tar.gz",
        (
            "https://files.pythonhosted.org/packages/1a/e7/"
            "03cc1d971260ae90cc35370965d6d8e612cc8b8588d2f81db7cd2accf9ad/"
            "pyopenjtalk_plus-0.4.1.post9.tar.gz",
        ),
        "sha256",
        "cdcb0746659857554c6dad23956cad77e21f76c9f3dfa000ea2f8d4f0ba11d99",
        "cmake/ExternalDeps.cmake",
    ),
    # Opt-in (--with-onnxruntime): Linux / macOS CI passes ONNXRUNTIME_DIR
    # from ./.github/actions/ort-cache instead; Windows build-piper.yml reads
    # this copy in cmake/find_onnxruntime_windows.cmake.
    "onnxruntime-nuget": Dep(
        "microsoft.ml.onnxruntime.1.20.0.nupkg",
        (
            "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/"
            "1.20.0/microsoft.ml.onnxruntime.1.20.0.nupkg",
        ),
        "sha512",
        "f12216976b3762ddb49c98c18ed7447553684465a6cef9e02d115707dcaa0daa"
        "6c226c7692071e44466a29211c9404e4388996f441cb357d26064cc6cb304321",
        "cmake/OnnxRuntime.cmake",
    ),
}
DEFAULT_DEPS = ("googletest", "fmt", "spdlog", "pyopenjtalk-plus")

# Rate limiting and short outages; 403 / 404 are final.
RETRY_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
ATTEMPTS = 5
BACKOFF_SECONDS = 5  # waits 5, 10, 20, 40 s between the five rounds
TIMEOUT_SECONDS = 120


def file_digest(path: Path, algorithm: str) -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _fetch_once(url: str, target: Path) -> None:
    with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
        with target.open("wb") as output:
            for block in iter(lambda: response.read(1024 * 1024), b""):
                output.write(block)


def fetch(
    dep: Dep,
    dest: Path,
    *,
    attempts: int = ATTEMPTS,
    backoff: float = BACKOFF_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = lambda message: print(message, file=sys.stderr),
) -> Path:
    """Download ``dep`` into ``dest`` unless a verified copy is already there.

    Each round tries every URL in order; a round that fails on a transient
    error waits ``backoff * 2**(round - 1)`` seconds before the next one. A
    hash mismatch or a final HTTP status stops that URL for good.
    """
    target = dest / dep.file_name
    if target.is_file() and file_digest(target, dep.algorithm) == dep.digest:
        log(f"{dep.file_name}: already present")
        return target
    dest.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    live = list(dep.urls)
    failures: list[str] = []
    for attempt in range(1, attempts + 1):
        for url in list(live):
            try:
                _fetch_once(url, partial)
            except urllib.error.HTTPError as error:
                failures.append(f"{url}: HTTP {error.code}")
                if error.code not in RETRY_HTTP_CODES:
                    live.remove(url)
                continue
            except (OSError, http.client.HTTPException) as error:
                # URLError, timeouts, resets and truncated bodies.
                failures.append(f"{url}: {type(error).__name__}: {error}")
                continue
            actual = file_digest(partial, dep.algorithm)
            if actual == dep.digest:
                partial.replace(target)
                log(f"{dep.file_name}: fetched from {url}")
                return target
            failures.append(f"{url}: {dep.algorithm} mismatch ({actual})")
            live.remove(url)
        partial.unlink(missing_ok=True)
        if not live or attempt == attempts:
            break
        delay = backoff * 2 ** (attempt - 1)
        log(
            f"{dep.file_name}: {failures[-1]}; retrying in {delay:g} s ({attempt}/{attempts})"
        )
        sleep(delay)
    partial.unlink(missing_ok=True)
    raise RuntimeError(
        f"{dep.file_name}: every download failed:\n  " + "\n  ".join(failures)
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dest", type=Path, help="directory for the archives")
    parser.add_argument(
        "--with-onnxruntime",
        action="store_true",
        help="also fetch the ONNX Runtime NuGet package (Windows builds)",
    )
    parser.add_argument(
        "--best-effort",
        action="store_true",
        help="warn and exit 0 when a download fails; CMake then tries the network itself",
    )
    args = parser.parse_args(argv)

    names = list(DEFAULT_DEPS) + (
        ["onnxruntime-nuget"] if args.with_onnxruntime else []
    )
    failed = []
    for name in names:
        try:
            fetch(DEPS[name], args.dest)
        except RuntimeError as error:
            failed.append(name)
            prefix = "::warning::" if args.best_effort else "error: "
            print(f"{prefix}{error}", file=sys.stderr)
    if failed and not args.best_effort:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
