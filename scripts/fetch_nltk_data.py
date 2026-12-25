#!/usr/bin/env python3
"""Fetch the NLTK data the English G2P reads, from a pinned commit (#1076).

The English G2P takes its pronunciations from cmudict and its part-of-speech
tags (which pick between homograph readings such as "read") from the averaged
perceptron tagger. ``nltk.download`` fetches whatever the gh-pages branch of
nltk/nltk_data holds at that moment, and the vendored g2p_en downloads the
same way at import time when the zips are missing. Either way an upstream
change to the data would change the English phonemes, and the golden fixtures
with them, without any change in this repository.

This script fetches each zip from a fixed commit of nltk/nltk_data with urllib
(standard library only; network errors and HTTP 408/429/5xx are retried),
checks its sha256 and size, and only when every package matches places it the
way ``nltk.download`` does: ``DEST/<category>/<name>.zip`` (kept, because
g2p_en checks for the zip) unpacked next to it. A member that would land
outside DEST is refused. Point ``NLTK_DATA`` at DEST.

Every CI job, Docker image (``/usr/share/nltk_data``) and the HF Space that
reads NLTK data fetches it with this script;
tests/scripts/test_nltk_data_pin.py fails on a new ``nltk.download``.

To move to newer data: set NLTK_DATA_COMMIT to the new commit of the gh-pages
branch (``gh api repos/nltk/nltk_data/branches/gh-pages``), download each zip
from it, and write the new sha256 and size below (the ``sha256_checksum`` and
``size`` in that commit's index.xml should agree). New data can change the
English phonemes, so regenerate and review the G2P golden fixtures
(scripts/regenerate_g2p_golden_fixtures.py) in the same change.

Usage:
    fetch_nltk_data.py --dest DIR
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


# gh-pages of nltk/nltk_data as of 2026-07-01 (the branch nltk.download reads).
NLTK_DATA_COMMIT = "550b6625bcef1f2abff2ff770a5a0d272c9c6b2a"
_BASE = f"https://raw.githubusercontent.com/nltk/nltk_data/{NLTK_DATA_COMMIT}/packages"


@dataclass(frozen=True)
class Package:
    url: str
    sha256: str
    size: int


# Keyed by "<category>/<name>", the path nltk.data.find uses.
PACKAGES: dict[str, Package] = {
    "corpora/cmudict": Package(
        f"{_BASE}/corpora/cmudict.zip",
        "d07cca47fd72ad32ea9d8ad1219f85301eeaf4568f8b6b73747506a71fb5afd6",
        896069,
    ),
    # The vendored g2p_en looks for this zip at import time and downloads it
    # when it is missing.
    "taggers/averaged_perceptron_tagger": Package(
        f"{_BASE}/taggers/averaged_perceptron_tagger.zip",
        "e1f13cf2532daadfd6f3bc481a49859f0b8ea6432ccdcd83e6a49a5f19008de9",
        2526731,
    ),
    # nltk >= 3.9 pos_tag loads this one.
    "taggers/averaged_perceptron_tagger_eng": Package(
        f"{_BASE}/taggers/averaged_perceptron_tagger_eng.zip",
        "6025f530624335c67d6547d44757b357b4e79bae030a0383e9887a92c1718f0b",
        1539115,
    ),
}

# Rate limiting and short outages; 403 / 404 are final.
RETRY_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
# raw.githubusercontent.com answers 503 "Backend.max_conn reached" for
# minutes at a time when many jobs start at once; three attempts over 15 s
# failed CI jobs (PR #1435, 2026-12-25).
ATTEMPTS = 6
BACKOFF_SECONDS = 5  # waits 5, 10, 20, 40, then 60 s
MAX_BACKOFF_SECONDS = 60
TIMEOUT_SECONDS = 60


class FetchError(Exception):
    pass


def _log(message: str) -> None:
    print(message, file=sys.stderr)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _matches(path: Path, package: Package) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == package.size
        and _sha256(path) == package.sha256
    )


def _fetch_once(url: str, target: Path) -> None:
    with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
        with target.open("wb") as output:
            for block in iter(lambda: response.read(1024 * 1024), b""):
                output.write(block)


def _download(name: str, package: Package, target: Path) -> None:
    """Put a verified copy of ``package`` at ``target`` or raise FetchError.

    A transient failure is retried up to ATTEMPTS times; a final HTTP status or
    a hash mismatch is not, since the same commit serves the same bytes.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    try:
        for attempt in range(1, ATTEMPTS + 1):
            try:
                _fetch_once(package.url, partial)
            except urllib.error.HTTPError as error:
                if error.code not in RETRY_HTTP_CODES:
                    raise FetchError(
                        f"{name}: {package.url}: HTTP {error.code}"
                    ) from error
                failure = f"HTTP {error.code}"
            except (OSError, http.client.HTTPException) as error:
                # URLError, timeouts, resets and truncated bodies.
                failure = f"{type(error).__name__}: {error}"
            else:
                if _matches(partial, package):
                    partial.replace(target)
                    _log(f"{name}: fetched {package.url}")
                    return
                raise FetchError(
                    f"{name}: {package.url} does not match the pin "
                    f"(sha256 {_sha256(partial)}, {partial.stat().st_size} bytes; "
                    f"expected {package.sha256}, {package.size} bytes)"
                )
            if attempt == ATTEMPTS:
                raise FetchError(
                    f"{name}: {package.url}: {failure} (gave up after {ATTEMPTS} attempts)"
                )
            delay = min(BACKOFF_SECONDS * 2 ** (attempt - 1), MAX_BACKOFF_SECONDS)
            _log(f"{name}: {failure}; retrying in {delay} s ({attempt}/{ATTEMPTS})")
            time.sleep(delay)
    finally:
        partial.unlink(missing_ok=True)


def _check_members(name: str, archive: zipfile.ZipFile, root: Path) -> None:
    """Refuse a member whose path would land outside ``root``."""
    base = root.resolve()
    for member in archive.namelist():
        resolved = (base / member).resolve()
        if Path(member).is_absolute() or not resolved.is_relative_to(base):
            raise FetchError(f"{name}: zip member {member!r} points outside {root}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--dest",
        type=Path,
        required=True,
        help="NLTK data directory to fill (point NLTK_DATA here)",
    )
    args = parser.parse_args(argv)
    dest: Path = args.dest

    try:
        # Fetch and verify everything first, so a bad pin unpacks nothing.
        zips: dict[str, Path] = {}
        for name, package in PACKAGES.items():
            target = dest / f"{name}.zip"
            if _matches(target, package):
                _log(f"{name}: verified copy already in {dest}")
            else:
                _download(name, package, target)
            zips[name] = target

        opened = {name: zipfile.ZipFile(path) for name, path in zips.items()}
        try:
            for name, archive in opened.items():
                _check_members(name, archive, zips[name].parent)
            for name, archive in opened.items():
                archive.extractall(zips[name].parent)
                _log(f"{name}: unpacked into {zips[name].parent}")
        finally:
            for archive in opened.values():
                archive.close()
    except (FetchError, zipfile.BadZipFile) as error:
        print(f"::error::{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
