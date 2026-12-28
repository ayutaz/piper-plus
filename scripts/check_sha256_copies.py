#!/usr/bin/env python3
"""Compare every SHA-256 copy in the tree with model-sha256-manifest.toml.

Issue #1083 (items 1 and 7). The SHA-256 values pinned in
``docs/spec/model-sha256-manifest.toml`` are copied into workflows, tests of
each runtime, the WASM model manager, the HF Space, a notebook and contracts.
A copy can go wrong in two ways, and this gate catches both:

* **Near copy.** A hex run that shares its first or last ``NEAR`` characters
  with a pinned value but is not equal to it: a truncated, extended or
  mistyped copy. ``audio-mos-proxy.yml`` once recorded a 61-char
  ``config_sha256`` with ``f20`` dropped from the middle. Every tracked text
  file is checked, dated records included.
* **Stale copy.** When a model is republished the manifest gets a new value
  that shares nothing with the old one, so the near check cannot see the old
  value left in a copy. Every file that copies a pinned value is therefore
  registered in ``COPY_SITES``, and each 64-char hex value in a registered
  file must be pinned in the manifest or allowed for that file with a reason
  (a hash of something the manifest does not cover, such as a Whisper model).
  A file that copies a pinned value without being registered fails, so a new
  copy cannot slip past the stale check.

Dated records (``docs/design/``, the changelogs) and the manifest itself are
not copy sites: they record the value of their day and are not updated on a
republish.

Exit codes:
  0 -- every copy matches
  1 -- a near copy, an unregistered copy, or a stale copy
  2 -- the manifest is missing or unreadable
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

from platform_utils import force_utf8_output


force_utf8_output()

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_REL = "docs/spec/model-sha256-manifest.toml"

# Shared prefix or suffix length that marks a run as a copy of a pinned value.
# 12 hex chars (48 bits) do not collide by chance across the tree.
NEAR = 12

# 41+ hex chars: shorter runs are git commits (40) or ids, never a SHA-256.
HEX_RUN_RE = re.compile(r"(?<![0-9A-Za-z])[0-9A-Fa-f]{41,}(?![0-9A-Za-z])")
SHA256_RE = re.compile(r"[0-9a-f]{64}")

# Paths whose copies are records of a date, not values to keep current.
DATED_RECORD_PREFIXES = ("docs/design/",)
DATED_RECORD_FILES = {"CHANGELOG.md", "CHANGELOG-archive.md", MANIFEST_REL}

LOCKFILE_NAMES = {
    "Cargo.lock",
    "go.sum",
    "package-lock.json",
    "packages.lock.json",
    "Package.resolved",
    "pnpm-lock.yaml",
    "yarn.lock",
}
SKIP_DIRS = {".git", "node_modules", "target", "build", ".venv", "__pycache__"}
MAX_BYTES = 4 * 1024 * 1024

_WHISPER = (
    "whisper.cpp ggml model pinned by audio-mos-proxy.yml; not a piper-plus "
    "artifact"
)

# Files that copy a manifest SHA-256 -> {non-manifest 64-char value: reason}.
COPY_SITES: dict[str, dict[str, str]] = {
    ".github/actions/fetch-campplus/action.yml": {},
    ".github/workflows/audio-mos-proxy.yml": {
        "422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898": _WHISPER,
    },
    "ci/release_docker/run_public_runtime.py": {},
    "docs/guides/training/training-guide.md": {},
    "docs/reference/speaker-encoder-contract.md": {},
    "docs/spec/audio-parity-contract.toml": {},
    "docs/spec/checkpoint-compat-contract.toml": {},
    "huggingface-space/zero_shot.py": {},
    "notebooks/finetune.ipynb": {
        "4444f67b4f24e430a495c4c25c162fca0cda3a28829a031cb77d49c912dd0480": (
            "examples/prepare_single_speaker_finetune.py at the pinned repo "
            "commit; a script, not a model"
        ),
    },
    "scripts/public_base_runtime.py": {
        "b934863e39a6053e638784b516e859c047df55b4186b0bdf48019a1e4f6bf7fa": (
            "reference audio archive of the public base runtime check; not "
            "a model artifact"
        ),
        "a5a91abb7de0f104358a25aded480ddacf1ff0762886325886ec406a2e86aab3": (
            "upstream rhasspy/piper-voices en_US-amy-low.onnx at the v1.0.0 "
            "commit; not a piper-plus model, so not in the manifest"
        ),
        "2250a9a605b8dc35a116717fadc5056695dd809e34a15d02f72a0f52d53d3ebb": (
            "upstream rhasspy/piper-voices en_US-amy-low.onnx.json at the "
            "v1.0.0 commit; not a piper-plus model"
        ),
        "d6dab6f3b92db43ea3f78c7f20dc8eadb47a1f15d8a1c9d451cf3ccd201a2f66": (
            "upstream rhasspy/piper-voices en_GB-semaine-medium.onnx at the "
            "v1.0.0 commit; not a piper-plus model, so not in the manifest"
        ),
        "6425dcb878684043b77d772b173ae006d86a583b110303edda48b8438ecee5ee": (
            "upstream rhasspy/piper-voices en_GB-semaine-medium.onnx.json at "
            "the v1.0.0 commit; not a piper-plus model"
        ),
    },
    "scripts/tsukuyomi_release/publish_bundle.py": {},
    "src/csharp/PiperPlus.Core.Tests/CampplusParityTests.cs": {},
    "src/go/piperplus/campplus_parity_test.go": {},
    "src/rust/piper-core/tests/test_campplus_parity.rs": {},
    "src/wasm/openjtalk-web/src/model-manager.js": {},
    "src/wasm/openjtalk-web/test/browser/models.json": {},
    "src/wasm/openjtalk-web/test/browser/zero-shot-models.json": {},
    "src/wasm/openjtalk-web/test/multilingual-demo/index.html": {},
    "test/fixtures/zs_campplus_golden.json": {},
    "tests/scripts/test_check_model_sha256_manifest.py": {},
    "tests/scripts/test_check_sha256_copies.py": {
        "422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898": (
            "an unrelated value the tests use as a sample"
        ),
    },
}


def pinned_hashes(manifest: Path) -> set[str]:
    """Return the 64-char SHA-256 values of every manifest artifact."""
    data = tomllib.loads(manifest.read_text(encoding="utf-8"))
    pinned: set[str] = set()
    for model in data.get("models", []):
        for artifact in model.get("artifacts", []):
            value = str(artifact.get("sha256", ""))
            if SHA256_RE.fullmatch(value):
                pinned.add(value)
    return pinned


def _tracked_files(root: Path) -> list[str]:
    if (root / ".git").exists():
        out = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            check=True,
            capture_output=True,
        ).stdout
        return sorted(p for p in out.decode("utf-8").split("\0") if p)
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            files.append((Path(dirpath) / name).relative_to(root).as_posix())
    return sorted(files)


def _read_text(path: Path) -> str | None:
    name = path.name
    if name in LOCKFILE_NAMES or name.endswith(".lock"):
        return None
    try:
        if path.stat().st_size > MAX_BYTES:
            return None
        raw = path.read_bytes()
    except OSError:
        return None
    if b"\0" in raw[:8192]:
        return None
    return raw.decode("utf-8", errors="replace")


def _is_dated_record(rel: str) -> bool:
    return rel in DATED_RECORD_FILES or rel.startswith(DATED_RECORD_PREFIXES)


def _near_value(run: str, pinned: set[str]) -> str | None:
    for value in pinned:
        if run[:NEAR] == value[:NEAR] or run[-NEAR:] == value[-NEAR:]:
            return value
    return None


def check_tree(
    root: Path,
    *,
    copy_sites: dict[str, dict[str, str]] | None,
    manifest: Path | None = None,
) -> list[str]:
    """Return one message per problem; an empty list means the tree is clean.

    ``copy_sites=None`` runs only the near-copy check.
    """
    pinned = pinned_hashes(manifest or root / MANIFEST_REL)
    near_errors: list[str] = []
    site_errors: list[str] = []
    copying: set[str] = set()

    for rel in _tracked_files(root):
        text = _read_text(root / rel)
        if text is None:
            continue
        stale: list[str] = []
        seen_values: set[str] = set()
        for lineno, line in enumerate(text.splitlines(), start=1):
            for match in HEX_RUN_RE.finditer(line):
                run = match.group(0).lower()
                if run in pinned:
                    copying.add(rel)
                    continue
                near = _near_value(run, pinned)
                if near is not None:
                    near_errors.append(
                        f"{rel}:{lineno}: {match.group(0)} ({len(run)} chars) "
                        f"looks like a copy of manifest SHA-256 {near} but differs"
                    )
                    continue
                if len(run) == 64:
                    seen_values.add(run)
                    if copy_sites and rel in copy_sites and run not in copy_sites[rel]:
                        stale.append(
                            f"{rel}:{lineno}: {run} is not pinned in the manifest "
                            "(update the copy, or allow it in COPY_SITES with a "
                            "reason)"
                        )
        if copy_sites is not None and rel in copy_sites:
            site_errors.extend(stale)
            for value in sorted(copy_sites[rel]):
                if value not in seen_values:
                    site_errors.append(
                        f"{rel}: allowed value {value} no longer appears"
                    )

    if copy_sites is None:
        return near_errors
    for rel in sorted(copying):
        if rel not in copy_sites and not _is_dated_record(rel):
            site_errors.append(
                f"{rel}: copies a manifest SHA-256 but is not listed in COPY_SITES"
            )
    for rel in sorted(copy_sites):
        if not (root / rel).is_file():
            site_errors.append(f"{rel}: listed in COPY_SITES but does not exist")
        elif rel not in copying:
            site_errors.append(
                f"{rel}: listed in COPY_SITES but copies no manifest SHA-256"
            )
    return near_errors + site_errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--no-copy-sites",
        action="store_true",
        help="run only the near-copy check (for a tree with other copy sites)",
    )
    args = parser.parse_args(argv)
    root: Path = args.root.resolve()
    manifest = root / MANIFEST_REL
    if not manifest.is_file():
        print(f"ERROR: {manifest} not found", file=sys.stderr)
        return 2
    try:
        pinned = pinned_hashes(manifest)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        print(f"ERROR: cannot read {manifest}: {exc}", file=sys.stderr)
        return 2

    copy_sites = None if args.no_copy_sites else COPY_SITES
    errors = check_tree(root, copy_sites=copy_sites, manifest=manifest)
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        print(f"FAIL: {len(errors)} SHA-256 copy problem(s)", file=sys.stderr)
        return 1
    sites = "copy sites not checked" if copy_sites is None else (
        f"{len(copy_sites)} copy sites match"
    )
    print(f"OK: {len(pinned)} manifest SHA-256 values; {sites}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
