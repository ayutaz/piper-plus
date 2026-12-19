#!/usr/bin/env python3
"""Check that every distributed file is still served with its pinned bytes.

piper-plus tells users and builds to download files it does not host: model
files on Hugging Face, the pyopenjtalk-plus sdist on PyPI, and (through the
build script of jpreprocess-naist-jdic) a NAIST-JDIC tarball on GitHub. A
re-upload, a deleted revision or a moved tag changes what users get without
any change in this repository (Issue #1083: six URLs on the `main` branch had
returned 404). This script reads what the repository pins and asks the
servers whether they still serve exactly that.

Targets (nothing is listed here; every URL comes from a repository record):

* ``docs/spec/model-sha256-manifest.toml`` -- each artifact of a published
  entry that pins ``hf_mirror_repo`` + ``hf_revision`` (every entry with an
  ``hf_mirror_url`` is one), at its pinned revision.
* ``test/model_resolution_vectors.json`` ``voice_catalog`` -- the
  ``onnx_file`` / ``config_file`` each catalog entry downloads, at the
  catalog's ``revision`` (``main`` when it pins none), expected to carry the
  bytes the manifest pins for that repo path.
* ``DictionaryDownloader.kt`` ``POST9_URL`` / ``POST9_SHA256`` and
  ``dictionary-versions.toml`` ``[japanese.pyopenjtalk_plus]``
  ``sdist_url`` / ``sdist_sha256``.
* ``dictionary-versions.toml`` ``[japanese.jpreprocess.build_download]`` --
  the tarball the crate's build.rs fetches and the commit its tag names.
  The crate version recorded there must be the one ``src/rust/Cargo.lock``
  resolves, since another build.rs may fetch something else.

Checks:

* ``hf``: HEAD without following the redirect. 200 / 302 / 307 is alive.
  ``x-repo-commit`` must be the pinned revision (not checked for ``main``).
  For an LFS / Xet file ``x-linked-etag`` is the SHA-256 and
  ``x-linked-size`` the size; both must match the pin. A small non-LFS file
  (``config.json``; its ETag is a git blob hash) is downloaded and hashed.
* ``download``: HEAD (redirect allowed) must not be an error, then the file
  is downloaded and its SHA-256 (and size, where pinned) compared.
* ``git-tag``: ``git ls-remote`` must show the tag on the recorded commit.

A timeout, connection error, 5xx or 429 is retried (``--attempts``, with
backoff); a 404 / other 4xx, a hash or a size mismatch fails at once.

Exit codes: 0 = all targets OK, 1 = at least one target failed,
2 = the repository records could not be read (no network was used).

Usage::

    python scripts/check_distribution_urls.py           # check everything
    python scripts/check_distribution_urls.py --list    # print targets only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import socket
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_model_sha256_manifest import artifact_paths  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = Path("docs/spec/model-sha256-manifest.toml")
CATALOG = Path("test/model_resolution_vectors.json")
DICTIONARY_VERSIONS = Path("docs/spec/dictionary-versions.toml")
KOTLIN_DOWNLOADER = Path(
    "android/piper-plus-g2p/src/main/java/com/piperplus/g2p/DictionaryDownloader.kt"
)
CARGO_LOCK = Path("src/rust/Cargo.lock")

HF_HOST = "https://huggingface.co"
HF_DEFAULT_REVISION = "main"
# A non-LFS file on Hugging Face is served with its git blob hash as ETag,
# so it is downloaded to hash it. Only config-sized files are.
SMALL_FILE_LIMIT = 1 << 20
# Upper bound for a `download` target (the post9 sdist is ~25 MB, the
# NAIST-JDIC tarball ~19 MB).
DOWNLOAD_LIMIT = 128 << 20
TIMEOUT_SECONDS = 60
DEFAULT_ATTEMPTS = 4
BACKOFF_SECONDS = 5.0
USER_AGENT = "piper-plus-distribution-url-check"

SHA256_RE = re.compile(r"[0-9a-f]{64}")
HF_ALIVE = (200, 302, 307)
DOWNLOAD_ALIVE = (200, 301, 302, 303, 307, 308)


class CollectError(RuntimeError):
    """The repository records could not be turned into targets."""


class TransientError(RuntimeError):
    """A network failure worth retrying (timeout, reset, DNS, git failure)."""


class HttpStatusError(RuntimeError):
    def __init__(self, url: str, status: int) -> None:
        super().__init__(f"HTTP {status} for {url}")
        self.url = url
        self.status = status


@dataclass(frozen=True)
class HttpResult:
    status: int
    headers: dict[str, str]


@dataclass(frozen=True)
class Target:
    kind: str  # "hf" | "download" | "git-tag"
    url: str
    sources: tuple[str, ...]
    sha256: str | None = None
    bytes: int | None = None
    revision: str | None = None  # hf: commit x-repo-commit must name
    ref: str | None = None  # git-tag: refs/tags/<tag>
    commit: str | None = None  # git-tag: commit the tag must point at

    def key(self) -> tuple:
        return (self.kind, self.url, self.sha256, self.bytes, self.revision, self.ref, self.commit)


@dataclass
class Result:
    ok: bool
    detail: str
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------


def _read_toml(root: Path, rel: Path) -> dict:
    path = root / rel
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise CollectError(f"cannot read {rel}: {exc}") from exc


def _hf_url(repo: str, revision: str, path: str) -> str:
    return f"{HF_HOST}/{repo}/resolve/{revision}/{path}"


def _artifact_by_path(model: dict) -> dict[str, dict]:
    """Repo path -> artifact, with the same path rules as the manifest gate."""
    result: dict[str, dict] = {}
    paths = artifact_paths(model)
    for artifact in model.get("artifacts", []):
        filename = artifact.get("filename")
        if not isinstance(filename, str):
            continue
        matches = [p for p in paths if p == filename or p.endswith("/" + filename)]
        for path in matches:
            result.setdefault(path, artifact)
    return result


def _published_hf_models(manifest: dict) -> list[dict]:
    return [
        model
        for model in manifest.get("models", [])
        if model.get("publish_status") == "published"
        and isinstance(model.get("hf_mirror_repo"), str)
        and isinstance(model.get("hf_revision"), str)
    ]


def manifest_targets(manifest: dict) -> list[Target]:
    targets: list[Target] = []
    for model in _published_hf_models(manifest):
        repo, revision = model["hf_mirror_repo"], model["hf_revision"]
        for path, artifact in sorted(_artifact_by_path(model).items()):
            targets.append(
                Target(
                    kind="hf",
                    url=_hf_url(repo, revision, path),
                    sources=(f"{MANIFEST.name}:{model['name']}",),
                    sha256=artifact.get("sha256"),
                    bytes=artifact.get("bytes"),
                    revision=revision,
                )
            )
        url = model.get("hf_mirror_url")
        if url and url not in {t.url for t in targets}:
            raise CollectError(
                f"{MANIFEST}: {model['name']} hf_mirror_url {url} is not one of its "
                "artifacts (scripts/check_model_sha256_manifest.py rejects this too)"
            )
    return targets


def catalog_targets(manifest: dict, catalog: dict) -> list[Target]:
    targets: list[Target] = []
    published = _published_hf_models(manifest)
    for key, entry in catalog.get("voice_catalog", {}).items():
        if key.startswith("_") or not isinstance(entry, dict):
            continue
        repo = entry.get("repo_id")
        pinned = entry.get("revision")
        revision = pinned or HF_DEFAULT_REVISION
        for field_name in ("onnx_file", "config_file"):
            path = entry.get(field_name)
            if not (isinstance(repo, str) and isinstance(path, str)):
                raise CollectError(f"{CATALOG}: voice_catalog[{key}] lacks repo_id / {field_name}")
            pins = {
                (artifact.get("sha256"), artifact.get("bytes"))
                for model in published
                if model["hf_mirror_repo"] == repo
                and (pinned is None or model["hf_revision"] == pinned)
                for artifact_path, artifact in _artifact_by_path(model).items()
                if artifact_path == path
            }
            if len(pins) != 1:
                what = "no" if not pins else "conflicting"
                raise CollectError(
                    f"{CATALOG}: voice_catalog[{key}] downloads {repo}/{path} at "
                    f"{revision}, and {MANIFEST} has {what} pin for it"
                )
            ((sha256, size),) = pins
            targets.append(
                Target(
                    kind="hf",
                    url=_hf_url(repo, revision, path),
                    sources=(f"{CATALOG.name}:voice_catalog[{key}]",),
                    sha256=sha256,
                    bytes=size,
                    revision=pinned,
                )
            )
    return targets


def _kotlin_string_constant(text: str, name: str) -> str:
    match = re.search(
        rf"\bconst\s+val\s+{name}\s*=\s*((?:\"[^\"\n]*\"\s*\+?\s*)+)", text
    )
    if not match:
        raise CollectError(f"{KOTLIN_DOWNLOADER}: no `const val {name}` string literal")
    return "".join(re.findall(r"\"([^\"\n]*)\"", match.group(1)))


def kotlin_targets(root: Path) -> list[Target]:
    path = root / KOTLIN_DOWNLOADER
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CollectError(f"cannot read {KOTLIN_DOWNLOADER}: {exc}") from exc
    url = _kotlin_string_constant(text, "POST9_URL")
    sha256 = _kotlin_string_constant(text, "POST9_SHA256")
    return [
        Target(
            kind="download",
            url=url,
            sources=(f"{KOTLIN_DOWNLOADER.name}:POST9_URL",),
            sha256=sha256,
        )
    ]


def _table(data: dict, *keys: str) -> dict:
    node = data
    for key in keys:
        node = node.get(key) if isinstance(node, dict) else None
        if not isinstance(node, dict):
            raise CollectError(f"{DICTIONARY_VERSIONS}: no [{'.'.join(keys)}] table")
    return node


def _fields(table: dict, where: str, *names: str) -> list:
    missing = [name for name in names if name not in table]
    if missing:
        raise CollectError(f"{DICTIONARY_VERSIONS}: [{where}] lacks {', '.join(missing)}")
    return [table[name] for name in names]


def _locked_version(root: Path, crate: str) -> str:
    try:
        text = (root / CARGO_LOCK).read_text(encoding="utf-8")
    except OSError as exc:
        raise CollectError(f"cannot read {CARGO_LOCK}: {exc}") from exc
    versions = re.findall(
        rf'^name = "{re.escape(crate)}"\nversion = "([^"]+)"', text, re.MULTILINE
    )
    if len(versions) != 1:
        raise CollectError(f"{CARGO_LOCK}: expected one {crate} package, found {versions}")
    return versions[0]


def dictionary_targets(root: Path) -> list[Target]:
    spec = _read_toml(root, DICTIONARY_VERSIONS)
    targets: list[Target] = []

    where = "japanese.pyopenjtalk_plus"
    url, sha256 = _fields(_table(spec, "japanese", "pyopenjtalk_plus"), where, "sdist_url", "sdist_sha256")
    targets.append(
        Target(kind="download", url=url, sources=(f"{DICTIONARY_VERSIONS.name}:{where}",), sha256=sha256)
    )

    where = "japanese.jpreprocess.build_download"
    record = _table(spec, "japanese", "jpreprocess", "build_download")
    crate, crate_version, archive_url, archive_sha256, archive_bytes, git_url, tag, tag_commit = _fields(
        record,
        where,
        "crate",
        "crate_version",
        "archive_url",
        "archive_sha256",
        "archive_bytes",
        "git_url",
        "tag",
        "tag_commit",
    )
    locked = _locked_version(root, crate)
    if locked != crate_version:
        raise CollectError(
            f"{CARGO_LOCK} resolves {crate} {locked}, but [{where}] records what "
            f"{crate} {crate_version}'s build.rs downloads; re-read the new build.rs "
            "and update the record"
        )
    source = f"{DICTIONARY_VERSIONS.name}:{where}"
    targets.append(
        Target(kind="download", url=archive_url, sources=(source,), sha256=archive_sha256, bytes=archive_bytes)
    )
    targets.append(
        Target(kind="git-tag", url=git_url, sources=(source,), ref=f"refs/tags/{tag}", commit=tag_commit)
    )
    return targets


def _merge(targets: list[Target]) -> list[Target]:
    """One target per distinct expectation; the sources of duplicates merge."""
    merged: dict[tuple, Target] = {}
    for target in targets:
        known = merged.get(target.key())
        if known is None:
            merged[target.key()] = target
        else:
            sources = known.sources + tuple(s for s in target.sources if s not in known.sources)
            merged[target.key()] = Target(**{**known.__dict__, "sources": sources})
    return list(merged.values())


def collect_targets(root: Path = REPO_ROOT) -> list[Target]:
    manifest = _read_toml(root, MANIFEST)
    try:
        catalog = json.loads((root / CATALOG).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CollectError(f"cannot read {CATALOG}: {exc}") from exc

    from_manifest = manifest_targets(manifest)
    from_catalog = catalog_targets(manifest, catalog)
    if not from_manifest or not from_catalog:
        # The same silent-zero guard as the other gates: a parser that finds
        # nothing must not report "all OK".
        raise CollectError(
            f"collected {len(from_manifest)} manifest and {len(from_catalog)} catalog "
            "target(s); expected at least one of each"
        )
    targets = from_manifest + from_catalog + kotlin_targets(root) + dictionary_targets(root)
    for target in targets:
        if target.sha256 is not None and not SHA256_RE.fullmatch(target.sha256):
            raise CollectError(f"{target.url}: pinned sha256 {target.sha256!r} is not 64 hex chars")
    return _merge(targets)


# ---------------------------------------------------------------------------
# Network client (replaced by a fake in tests)
# ---------------------------------------------------------------------------


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        return None


class UrllibClient:
    def __init__(self, timeout: float = TIMEOUT_SECONDS) -> None:
        self.timeout = timeout
        self._no_redirect = urllib.request.build_opener(_NoRedirect)

    def _request(self, url: str, method: str) -> urllib.request.Request:
        return urllib.request.Request(url, method=method, headers={"User-Agent": USER_AGENT})

    def head(self, url: str) -> HttpResult:
        """HEAD without following redirects; any HTTP status is returned."""
        try:
            with self._no_redirect.open(self._request(url, "HEAD"), timeout=self.timeout) as resp:
                return HttpResult(resp.status, {k.lower(): v for k, v in resp.headers.items()})
        except urllib.error.HTTPError as exc:
            return HttpResult(exc.code, {k.lower(): v for k, v in exc.headers.items()})
        except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError) as exc:
            raise TransientError(f"{type(exc).__name__}: {exc}") from exc

    def get(self, url: str, max_bytes: int) -> bytes:
        """GET following redirects; non-2xx raises HttpStatusError."""
        try:
            with urllib.request.urlopen(self._request(url, "GET"), timeout=self.timeout) as resp:
                body = resp.read(max_bytes + 1)
        except urllib.error.HTTPError as exc:
            raise HttpStatusError(url, exc.code) from exc
        except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError) as exc:
            raise TransientError(f"{type(exc).__name__}: {exc}") from exc
        if len(body) > max_bytes:
            raise ValueError(f"{url} is larger than {max_bytes} bytes")
        return body

    def ls_remote(self, repo: str, ref: str) -> str | None:
        try:
            proc = subprocess.run(
                ["git", "ls-remote", repo, ref, f"{ref}^{{}}"],
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise TransientError(f"git ls-remote timed out: {exc}") from exc
        if proc.returncode != 0:
            raise TransientError(f"git ls-remote exit {proc.returncode}: {proc.stderr.strip()}")
        return parse_ls_remote(proc.stdout, ref)


def parse_ls_remote(output: str, ref: str) -> str | None:
    """Commit a tag names: the peeled ``^{}`` line for an annotated tag."""
    refs = {}
    for line in output.splitlines():
        sha, _, name = line.partition("\t")
        refs[name.strip()] = sha.strip()
    return refs.get(f"{ref}^{{}}") or refs.get(ref)


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def _is_transient_status(status: int) -> bool:
    return status == 429 or status >= 500


def _retry(call: Callable[[], object], attempts: int, sleep: Callable[[float], None]):
    """Run ``call``; retry TransientError and 5xx / 429 (as status or error)."""
    last: str = ""
    for attempt in range(1, attempts + 1):
        try:
            value = call()
        except TransientError as exc:
            last = str(exc)
        except HttpStatusError as exc:
            if not _is_transient_status(exc.status):
                raise
            last = str(exc)
        else:
            if isinstance(value, HttpResult) and _is_transient_status(value.status):
                last = f"HTTP {value.status}"
            else:
                return value
        if attempt < attempts:
            sleep(BACKOFF_SECONDS * 2 ** (attempt - 1))
    raise TransientError(f"gave up after {attempts} attempt(s): {last}")


def _strip_etag(value: str | None) -> str:
    value = (value or "").strip()
    if value.startswith("W/"):
        value = value[2:]
    return value.strip('"').lower()


def _int_header(headers: dict[str, str], name: str) -> int | None:
    try:
        return int(headers[name])
    except (KeyError, ValueError):
        return None


def _compare_bytes(target: Target, body: bytes) -> Result:
    actual = hashlib.sha256(body).hexdigest()
    if actual != target.sha256:
        return Result(False, f"sha256 {actual} (downloaded), pinned {target.sha256}")
    if target.bytes is not None and len(body) != target.bytes:
        return Result(False, f"size {len(body)} (downloaded), pinned {target.bytes}")
    return Result(True, f"sha256 matches ({len(body)} bytes downloaded)")


def _check_hf(target: Target, client, attempts: int, sleep) -> Result:
    response: HttpResult = _retry(lambda: client.head(target.url), attempts, sleep)
    if response.status not in HF_ALIVE:
        return Result(False, f"HEAD returned HTTP {response.status}")
    headers = response.headers
    commit = headers.get("x-repo-commit")
    if target.revision and commit != target.revision:
        return Result(False, f"x-repo-commit {commit}, pinned revision {target.revision}")
    size = _int_header(headers, "x-linked-size")
    if size is None and response.status == 200:
        size = _int_header(headers, "content-length")
    if target.bytes is not None and size is not None and size != target.bytes:
        return Result(False, f"size {size} (x-linked-size), pinned {target.bytes}")
    etag = _strip_etag(headers.get("x-linked-etag") or headers.get("etag"))
    at = f"HTTP {response.status}" + (f", commit {commit[:12]}" if commit else "")
    if SHA256_RE.fullmatch(etag):
        if etag != target.sha256:
            return Result(False, f"sha256 {etag} (x-linked-etag), pinned {target.sha256}")
        return Result(True, f"{at}, x-linked-etag/size match ({size} bytes)")
    # Not in LFS: the ETag is a git blob hash. Hash the file if it is small.
    expected_size = size if size is not None else target.bytes
    if expected_size is None or expected_size > SMALL_FILE_LIMIT:
        return Result(
            False,
            f"{at}, no SHA-256 ETag and size {expected_size} is above "
            f"{SMALL_FILE_LIMIT} bytes; cannot verify without a full download",
        )
    body: bytes = _retry(lambda: client.get(target.url, SMALL_FILE_LIMIT), attempts, sleep)
    result = _compare_bytes(target, body)
    result.detail = f"{at}, {result.detail}"
    return result


def _check_download(target: Target, client, attempts: int, sleep) -> Result:
    response: HttpResult = _retry(lambda: client.head(target.url), attempts, sleep)
    if response.status not in DOWNLOAD_ALIVE:
        return Result(False, f"HEAD returned HTTP {response.status}")
    body: bytes = _retry(lambda: client.get(target.url, DOWNLOAD_LIMIT), attempts, sleep)
    result = _compare_bytes(target, body)
    result.detail = f"HEAD HTTP {response.status}, {result.detail}"
    return result


def _check_git_tag(target: Target, client, attempts: int, sleep) -> Result:
    commit = _retry(lambda: client.ls_remote(target.url, target.ref), attempts, sleep)
    if commit is None:
        return Result(False, f"{target.ref} does not exist")
    if commit != target.commit:
        return Result(False, f"{target.ref} points at {commit}, recorded {target.commit}")
    return Result(True, f"{target.ref} -> {commit}")


CHECKS = {"hf": _check_hf, "download": _check_download, "git-tag": _check_git_tag}


def check_target(
    target: Target,
    client,
    *,
    attempts: int = DEFAULT_ATTEMPTS,
    sleep: Callable[[float], None] = time.sleep,
) -> Result:
    try:
        return CHECKS[target.kind](target, client, attempts, sleep)
    except HttpStatusError as exc:
        return Result(False, str(exc))
    except (TransientError, ValueError) as exc:
        return Result(False, str(exc))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _describe(target: Target) -> str:
    return f"[{target.kind}] {target.url}  <- {', '.join(target.sources)}"


def main(
    argv: list[str] | None = None,
    *,
    client=None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repository root")
    parser.add_argument("--list", action="store_true", help="print the targets; no network")
    parser.add_argument("--attempts", type=int, default=DEFAULT_ATTEMPTS)
    args = parser.parse_args(argv)

    try:
        targets = collect_targets(args.root)
    except CollectError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 2

    if args.list:
        for target in targets:
            print(_describe(target))
        print(f"{len(targets)} target(s)")
        return 0

    client = client or UrllibClient()
    failed = 0
    for target in targets:
        result = check_target(target, client, attempts=args.attempts, sleep=sleep)
        status = "OK  " if result.ok else "FAIL"
        print(f"{status} {_describe(target)}\n     {result.detail}", flush=True)
        if not result.ok:
            failed += 1
            print(f"::error::{target.url}: {result.detail}", file=sys.stderr)
    print(f"{len(targets)} target(s), {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
