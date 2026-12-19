"""Tests for scripts/check_distribution_urls.py (Issue #1083).

The script checks, on a weekly schedule, that every file piper-plus tells
users (or a build) to download is still served with the bytes the repository
pins. These tests never touch the network: the HTTP / git client is a fake
that replays scripted responses.

What is pinned here:

* the targets come from the repository's own records (the SHA-256 manifest,
  the voice catalog, the Kotlin dictionary downloader, dictionary-versions.toml)
  and not from a list inside the script;
* 404, a hash or a size mismatch fails at once; a timeout / 5xx / 429 is
  retried and only fails when every attempt does;
* the workflow runs only on schedule / workflow_dispatch, read-only, with a
  timeout, and dev-failure-notifier files an issue when it fails.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tomllib
from pathlib import Path

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_distribution_urls.py"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "distribution-url-check.yml"
NOTIFIER = REPO_ROOT / ".github" / "workflows" / "dev-failure-notifier.yml"

SHA_A = "a" * 64
SHA_B = "b" * 64
REV = "1" * 40
COMMIT = "c" * 40


@pytest.fixture(scope="module")
def mod():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("check_distribution_urls", SCRIPT_PATH)
    assert spec and spec.loader, f"{SCRIPT_PATH} is missing"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------
# A fake client: scripted responses per URL, every call recorded
# --------------------------------------------------------------------------


class FakeClient:
    def __init__(self, mod, *, head=None, get=None, ls_remote=None):
        self.mod = mod
        self.head_script = {k: list(v) for k, v in (head or {}).items()}
        self.get_script = {k: list(v) for k, v in (get or {}).items()}
        self.ls_script = {k: list(v) for k, v in (ls_remote or {}).items()}
        self.calls: list[tuple[str, str]] = []

    @staticmethod
    def _next(script, key):
        assert key in script, f"unexpected request for {key}"
        queue = script[key]
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, BaseException):
            raise item
        return item

    def head(self, url):
        self.calls.append(("head", url))
        status, headers = self._next(self.head_script, url)
        return self.mod.HttpResult(status, {k.lower(): v for k, v in headers.items()})

    def get(self, url, max_bytes):
        self.calls.append(("get", url))
        item = self._next(self.get_script, url)
        if isinstance(item, int):
            raise self.mod.HttpStatusError(url, item)
        return item

    def ls_remote(self, repo, ref):
        self.calls.append(("ls_remote", f"{repo} {ref}"))
        return self._next(self.ls_script, f"{repo} {ref}")


def _no_sleep(_seconds):
    return None


def _hf_target(mod, **overrides):
    values = dict(
        kind="hf",
        url=f"https://huggingface.co/o/r/resolve/{REV}/model.onnx",
        sources=("test",),
        sha256=SHA_A,
        bytes=100,
        revision=REV,
    )
    values.update(overrides)
    return mod.Target(**values)


def _lfs_headers(sha=SHA_A, size=100, commit=REV):
    return {
        "x-linked-etag": f'"{sha}"',
        "x-linked-size": str(size),
        "x-repo-commit": commit,
        "location": "https://cdn.example/blob",
    }


# --------------------------------------------------------------------------
# Targets come from the repository's records
# --------------------------------------------------------------------------


def _manifest_urls() -> dict[str, tuple[str, int]]:
    """URL -> (sha256, bytes) for every published HF-pinned manifest artifact."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from check_model_sha256_manifest import artifact_paths

    manifest = tomllib.loads(
        (REPO_ROOT / "docs/spec/model-sha256-manifest.toml").read_text(encoding="utf-8")
    )
    urls: dict[str, tuple[str, int]] = {}
    for model in manifest["models"]:
        if model.get("publish_status") != "published":
            continue
        repo, rev = model.get("hf_mirror_repo"), model.get("hf_revision")
        if not (repo and rev):
            continue
        by_path = {}
        for artifact in model["artifacts"]:
            by_path[artifact["filename"]] = artifact
        for path in artifact_paths(model):
            artifact = by_path.get(path) or by_path[path.rsplit("/", 1)[-1]]
            urls[f"https://huggingface.co/{repo}/resolve/{rev}/{path}"] = (
                artifact["sha256"],
                artifact["bytes"],
            )
    return urls


def test_every_published_manifest_artifact_is_a_target(mod):
    targets = {t.url: t for t in mod.collect_targets(REPO_ROOT) if t.kind == "hf"}
    expected = _manifest_urls()
    assert expected, "the manifest has no published HF artifact"
    for url, (sha, size) in expected.items():
        assert url in targets, f"{url} is not checked"
        assert (targets[url].sha256, targets[url].bytes) == (sha, size)
    # Every entry with an hf_mirror_url is among them (the URL itself too).
    manifest = tomllib.loads(
        (REPO_ROOT / "docs/spec/model-sha256-manifest.toml").read_text(encoding="utf-8")
    )
    for model in manifest["models"]:
        if "hf_mirror_url" in model:
            assert model["hf_mirror_url"] in targets


def test_every_voice_catalog_download_is_a_target(mod):
    catalog = json.loads(
        (REPO_ROOT / "test/model_resolution_vectors.json").read_text(encoding="utf-8")
    )["voice_catalog"]
    targets = {t.url: t for t in mod.collect_targets(REPO_ROOT)}
    entries = {k: v for k, v in catalog.items() if not k.startswith("_")}
    assert entries
    for key, entry in entries.items():
        revision = entry.get("revision") or "main"
        for name in (entry["onnx_file"], entry["config_file"]):
            url = f"https://huggingface.co/{entry['repo_id']}/resolve/{revision}/{name}"
            assert url in targets, f"voice_catalog[{key}] {url} is not checked"
            target = targets[url]
            assert target.sha256 and len(target.sha256) == 64
            assert any(f"voice_catalog[{key}]" in s for s in target.sources)


def test_kotlin_and_spec_post9_sdist_are_targets(mod):
    spec = tomllib.loads(
        (REPO_ROOT / "docs/spec/dictionary-versions.toml").read_text(encoding="utf-8")
    )["japanese"]["pyopenjtalk_plus"]
    downloads = [t for t in mod.collect_targets(REPO_ROOT) if t.kind == "download"]
    post9 = [t for t in downloads if t.url == spec["sdist_url"]]
    assert len(post9) == 1, "Kotlin and the spec pin the same sdist: one target"
    assert post9[0].sha256 == spec["sdist_sha256"]
    sources = " ".join(post9[0].sources)
    assert "DictionaryDownloader.kt" in sources
    assert "dictionary-versions.toml" in sources


def test_jpreprocess_naist_jdic_archive_and_tag_are_targets(mod):
    record = tomllib.loads(
        (REPO_ROOT / "docs/spec/dictionary-versions.toml").read_text(encoding="utf-8")
    )["japanese"]["jpreprocess"]["build_download"]
    targets = mod.collect_targets(REPO_ROOT)
    archive = [t for t in targets if t.kind == "download" and t.url == record["archive_url"]]
    assert len(archive) == 1
    assert archive[0].sha256 == record["archive_sha256"]
    assert archive[0].bytes == record["archive_bytes"]
    tags = [t for t in targets if t.kind == "git-tag"]
    assert len(tags) == 1
    assert tags[0].url == record["git_url"]
    assert tags[0].ref == f"refs/tags/{record['tag']}"
    assert tags[0].commit == record["tag_commit"]


def test_script_does_not_hard_code_distribution_urls():
    text = SCRIPT_PATH.read_text(encoding="utf-8")
    for needle in ("files.pythonhosted.org", "naist-jdic/archive", "resolve/main", "ayousanz/"):
        assert needle not in text, f"{needle!r} must come from the repository records"


# --------------------------------------------------------------------------
# Collection from a throwaway repository
# --------------------------------------------------------------------------


KOTLIN = """\
object DictionaryDownloader {
    internal const val POST9_URL =
        "https://files.example/pkg/" +
            "abc/" +
            "sdist.tar.gz"
    internal const val POST9_SHA256 =
        "%s"
}
"""


def _fake_repo(tmp_path: Path, *, catalog_repo="o/r", lock_version="0.9.1") -> Path:
    spec = tmp_path / "docs" / "spec"
    spec.mkdir(parents=True)
    (spec / "model-sha256-manifest.toml").write_text(
        f"""
[meta]
spec_version = "1.0"

[[models]]
name = "voice"
description = "d"
hf_mirror_repo = "o/r"
hf_revision = "{REV}"
hf_mirror_url = "https://huggingface.co/o/r/resolve/{REV}/model.onnx"
publish_status = "published"

[[models.artifacts]]
filename = "model.onnx"
sha256 = "{SHA_A}"
bytes = 100

[[models.artifacts]]
filename = "config.json"
role = "config"
sha256 = "{SHA_B}"
bytes = 10

[[models]]
name = "local-only"
description = "d"

[[models.artifacts]]
filename = "x.onnx"
sha256 = "<computed-on-publish>"
bytes = 0
""",
        encoding="utf-8",
    )
    (spec / "dictionary-versions.toml").write_text(
        f"""
[japanese.pyopenjtalk_plus]
sdist_url = "https://files.example/pkg/abc/sdist.tar.gz"
sdist_sha256 = "{SHA_A}"

[japanese.jpreprocess]
crates_io_version = "0.9.1"

[japanese.jpreprocess.build_download]
crate = "jpreprocess-naist-jdic"
crate_version = "0.9.1"
archive_url = "https://git.example/dic/archive/refs/tags/v1.tar.gz"
archive_sha256 = "{SHA_B}"
archive_bytes = 50
git_url = "https://git.example/dic"
tag = "v1"
tag_commit = "{COMMIT}"
""",
        encoding="utf-8",
    )
    test_dir = tmp_path / "test"
    test_dir.mkdir()
    (test_dir / "model_resolution_vectors.json").write_text(
        json.dumps(
            {
                "voice_catalog": {
                    "_comment": "x",
                    "voice": {
                        "repo_id": catalog_repo,
                        "onnx_file": "model.onnx",
                        "config_file": "config.json",
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    kt = tmp_path / "android/piper-plus-g2p/src/main/java/com/piperplus/g2p"
    kt.mkdir(parents=True)
    (kt / "DictionaryDownloader.kt").write_text(KOTLIN % SHA_A, encoding="utf-8")
    lock = tmp_path / "src" / "rust"
    lock.mkdir(parents=True)
    (lock / "Cargo.lock").write_text(
        f'[[package]]\nname = "jpreprocess-naist-jdic"\nversion = "{lock_version}"\n',
        encoding="utf-8",
    )
    return tmp_path


def test_collects_exactly_the_records_of_a_fake_repo(mod, tmp_path):
    root = _fake_repo(tmp_path)
    targets = {(t.kind, t.url): t for t in mod.collect_targets(root)}
    assert set(targets) == {
        ("hf", f"https://huggingface.co/o/r/resolve/{REV}/model.onnx"),
        ("hf", f"https://huggingface.co/o/r/resolve/{REV}/config.json"),
        ("hf", "https://huggingface.co/o/r/resolve/main/model.onnx"),
        ("hf", "https://huggingface.co/o/r/resolve/main/config.json"),
        ("download", "https://files.example/pkg/abc/sdist.tar.gz"),
        ("download", "https://git.example/dic/archive/refs/tags/v1.tar.gz"),
        ("git-tag", "https://git.example/dic"),
    }
    main = targets[("hf", "https://huggingface.co/o/r/resolve/main/config.json")]
    assert (main.sha256, main.bytes, main.revision) == (SHA_B, 10, None)
    pinned = targets[("hf", f"https://huggingface.co/o/r/resolve/{REV}/model.onnx")]
    assert pinned.revision == REV
    sdist = targets[("download", "https://files.example/pkg/abc/sdist.tar.gz")]
    assert sdist.sha256 == SHA_A and len(sdist.sources) == 2
    tag = targets[("git-tag", "https://git.example/dic")]
    assert (tag.ref, tag.commit) == ("refs/tags/v1", COMMIT)


def test_catalog_file_without_a_manifest_pin_is_a_collection_error(mod, tmp_path):
    root = _fake_repo(tmp_path, catalog_repo="o/unpinned")
    with pytest.raises(mod.CollectError, match="o/unpinned"):
        mod.collect_targets(root)


def test_kotlin_and_spec_disagreeing_sdist_hashes_stay_two_targets(mod, tmp_path):
    root = _fake_repo(tmp_path)
    kt = root / "android/piper-plus-g2p/src/main/java/com/piperplus/g2p/DictionaryDownloader.kt"
    kt.write_text(KOTLIN % SHA_B, encoding="utf-8")
    sdists = [
        t
        for t in mod.collect_targets(root)
        if t.url == "https://files.example/pkg/abc/sdist.tar.gz"
    ]
    assert sorted(t.sha256 for t in sdists) == [SHA_A, SHA_B]


def test_missing_kotlin_constant_is_a_collection_error(mod, tmp_path):
    root = _fake_repo(tmp_path)
    kt = root / "android/piper-plus-g2p/src/main/java/com/piperplus/g2p/DictionaryDownloader.kt"
    kt.write_text("object DictionaryDownloader {}\n", encoding="utf-8")
    with pytest.raises(mod.CollectError, match="POST9_URL"):
        mod.collect_targets(root)


def test_missing_build_download_record_is_a_collection_error(mod, tmp_path):
    root = _fake_repo(tmp_path)
    spec = root / "docs/spec/dictionary-versions.toml"
    text = spec.read_text(encoding="utf-8")
    spec.write_text(text.split("[japanese.jpreprocess.build_download]")[0], encoding="utf-8")
    with pytest.raises(mod.CollectError, match="build_download"):
        mod.collect_targets(root)


def test_cargo_lock_bump_of_the_dictionary_crate_is_a_collection_error(mod, tmp_path):
    """A new jpreprocess-naist-jdic may download from a different URL."""
    root = _fake_repo(tmp_path, lock_version="0.9.2")
    with pytest.raises(mod.CollectError, match="0.9.2"):
        mod.collect_targets(root)


def test_empty_manifest_is_a_collection_error(mod, tmp_path):
    root = _fake_repo(tmp_path)
    (root / "docs/spec/model-sha256-manifest.toml").write_text(
        '[meta]\nspec_version = "1.0"\n', encoding="utf-8"
    )
    (root / "test/model_resolution_vectors.json").write_text(
        '{"voice_catalog": {}}', encoding="utf-8"
    )
    with pytest.raises(mod.CollectError):
        mod.collect_targets(root)


# --------------------------------------------------------------------------
# Hugging Face checks
# --------------------------------------------------------------------------


def test_hf_lfs_file_with_matching_linked_etag_and_size_passes(mod):
    target = _hf_target(mod)
    client = FakeClient(mod, head={target.url: [(302, _lfs_headers())]})
    result = mod.check_target(target, client, sleep=_no_sleep)
    assert result.ok, result.detail
    assert client.calls == [("head", target.url)], "a pinned LFS file is not downloaded"


def test_hf_lfs_sha256_mismatch_fails(mod):
    target = _hf_target(mod)
    client = FakeClient(mod, head={target.url: [(302, _lfs_headers(sha=SHA_B))]})
    result = mod.check_target(target, client, sleep=_no_sleep)
    assert not result.ok
    assert SHA_B in result.detail


def test_hf_lfs_size_mismatch_fails(mod):
    target = _hf_target(mod)
    client = FakeClient(mod, head={target.url: [(302, _lfs_headers(size=101))]})
    result = mod.check_target(target, client, sleep=_no_sleep)
    assert not result.ok
    assert "101" in result.detail


def test_hf_pinned_revision_must_match_repo_commit(mod):
    target = _hf_target(mod)
    client = FakeClient(mod, head={target.url: [(302, _lfs_headers(commit="2" * 40))]})
    assert not mod.check_target(target, client, sleep=_no_sleep).ok


def test_hf_main_url_accepts_any_commit(mod):
    target = _hf_target(mod, url="https://huggingface.co/o/r/resolve/main/m.onnx", revision=None)
    client = FakeClient(mod, head={target.url: [(302, _lfs_headers(commit="2" * 40))]})
    assert mod.check_target(target, client, sleep=_no_sleep).ok


def test_hf_404_fails_without_retry(mod):
    target = _hf_target(mod)
    client = FakeClient(mod, head={target.url: [(404, {})]})
    result = mod.check_target(target, client, sleep=_no_sleep)
    assert not result.ok
    assert "404" in result.detail
    assert len(client.calls) == 1


@pytest.mark.parametrize("transient", [500, 502, 503, 429])
def test_hf_transient_status_is_retried(mod, transient):
    target = _hf_target(mod)
    client = FakeClient(mod, head={target.url: [(transient, {}), (302, _lfs_headers())]})
    result = mod.check_target(target, client, sleep=_no_sleep)
    assert result.ok, result.detail
    assert len(client.calls) == 2


def test_hf_network_error_is_retried_then_fails(mod):
    target = _hf_target(mod)
    client = FakeClient(mod, head={target.url: [mod.TransientError("timed out")]})
    result = mod.check_target(target, client, sleep=_no_sleep, attempts=3)
    assert not result.ok
    assert "timed out" in result.detail
    assert len(client.calls) == 3


def test_hf_small_non_lfs_file_is_downloaded_and_hashed(mod):
    body = b'{"audio": {}}'
    target = _hf_target(
        mod, sha256=hashlib.sha256(body).hexdigest(), bytes=len(body), url="https://h/c.json"
    )
    headers = {"x-linked-etag": '"' + "d" * 40 + '"', "x-linked-size": str(len(body)), "x-repo-commit": REV}
    client = FakeClient(mod, head={target.url: [(307, headers)]}, get={target.url: [body]})
    result = mod.check_target(target, client, sleep=_no_sleep)
    assert result.ok, result.detail
    assert ("get", target.url) in client.calls


def test_hf_small_non_lfs_file_with_other_bytes_fails(mod):
    body = b'{"audio": {}}'
    target = _hf_target(mod, sha256=SHA_A, bytes=len(body), url="https://h/c.json")
    headers = {"x-linked-etag": '"' + "d" * 40 + '"', "x-linked-size": str(len(body)), "x-repo-commit": REV}
    client = FakeClient(mod, head={target.url: [(307, headers)]}, get={target.url: [body]})
    result = mod.check_target(target, client, sleep=_no_sleep)
    assert not result.ok
    assert hashlib.sha256(body).hexdigest() in result.detail


def test_hf_large_file_without_a_sha256_etag_fails(mod):
    size = mod.SMALL_FILE_LIMIT + 1
    target = _hf_target(mod, bytes=size)
    headers = {"x-linked-etag": '"' + "d" * 40 + '"', "x-linked-size": str(size), "x-repo-commit": REV}
    client = FakeClient(mod, head={target.url: [(307, headers)]})
    result = mod.check_target(target, client, sleep=_no_sleep)
    assert not result.ok
    assert all(kind == "head" for kind, _ in client.calls)


def test_hf_unexpected_status_fails(mod):
    target = _hf_target(mod)
    client = FakeClient(mod, head={target.url: [(403, {})]})
    assert not mod.check_target(target, client, sleep=_no_sleep).ok


# --------------------------------------------------------------------------
# Plain downloads (PyPI sdist, GitHub tag archive)
# --------------------------------------------------------------------------


def _download_target(mod, body: bytes, *, sha=None, size=None):
    return mod.Target(
        kind="download",
        url="https://files.example/sdist.tar.gz",
        sources=("test",),
        sha256=sha or hashlib.sha256(body).hexdigest(),
        bytes=size,
    )


def test_download_alive_and_hash_matches(mod):
    body = b"sdist-bytes"
    target = _download_target(mod, body, size=len(body))
    client = FakeClient(
        mod,
        head={target.url: [(200, {"content-length": str(len(body))})]},
        get={target.url: [body]},
    )
    result = mod.check_target(target, client, sleep=_no_sleep)
    assert result.ok, result.detail


def test_download_follows_a_redirect_on_head(mod):
    body = b"tarball"
    target = _download_target(mod, body)
    client = FakeClient(
        mod,
        head={target.url: [(302, {"location": "https://codeload.example/x"})]},
        get={target.url: [body]},
    )
    assert mod.check_target(target, client, sleep=_no_sleep).ok


def test_download_hash_mismatch_fails(mod):
    target = _download_target(mod, b"x", sha=SHA_A)
    client = FakeClient(mod, head={target.url: [(200, {})]}, get={target.url: [b"other"]})
    result = mod.check_target(target, client, sleep=_no_sleep)
    assert not result.ok
    assert SHA_A in result.detail


def test_download_size_mismatch_fails(mod):
    body = b"abc"
    target = _download_target(mod, body, size=4)
    client = FakeClient(mod, head={target.url: [(200, {})]}, get={target.url: [body]})
    assert not mod.check_target(target, client, sleep=_no_sleep).ok


def test_download_404_fails_without_retry(mod):
    target = _download_target(mod, b"x")
    client = FakeClient(mod, head={target.url: [(404, {})]})
    result = mod.check_target(target, client, sleep=_no_sleep)
    assert not result.ok
    assert len(client.calls) == 1


def test_download_get_5xx_is_retried(mod):
    body = b"x"
    target = _download_target(mod, body)
    client = FakeClient(
        mod, head={target.url: [(200, {})]}, get={target.url: [503, body]}
    )
    assert mod.check_target(target, client, sleep=_no_sleep).ok


# --------------------------------------------------------------------------
# Git tag
# --------------------------------------------------------------------------


def _tag_target(mod):
    return mod.Target(
        kind="git-tag",
        url="https://git.example/dic",
        sources=("test",),
        ref="refs/tags/v1",
        commit=COMMIT,
    )


def test_git_tag_on_the_recorded_commit_passes(mod):
    target = _tag_target(mod)
    client = FakeClient(mod, ls_remote={f"{target.url} {target.ref}": [COMMIT]})
    assert mod.check_target(target, client, sleep=_no_sleep).ok


def test_git_tag_moved_fails(mod):
    target = _tag_target(mod)
    client = FakeClient(mod, ls_remote={f"{target.url} {target.ref}": ["d" * 40]})
    result = mod.check_target(target, client, sleep=_no_sleep)
    assert not result.ok
    assert "d" * 40 in result.detail


def test_git_tag_deleted_fails(mod):
    target = _tag_target(mod)
    client = FakeClient(mod, ls_remote={f"{target.url} {target.ref}": [None]})
    assert not mod.check_target(target, client, sleep=_no_sleep).ok


def test_git_ls_remote_network_error_is_retried(mod):
    target = _tag_target(mod)
    client = FakeClient(
        mod,
        ls_remote={f"{target.url} {target.ref}": [mod.TransientError("reset"), COMMIT]},
    )
    assert mod.check_target(target, client, sleep=_no_sleep).ok
    assert len(client.calls) == 2


def test_parse_ls_remote_prefers_the_peeled_commit(mod):
    out = (
        f"{'e' * 40}\trefs/tags/v1\n"
        f"{COMMIT}\trefs/tags/v1^{{}}\n"
    )
    assert mod.parse_ls_remote(out, "refs/tags/v1") == COMMIT
    assert mod.parse_ls_remote(f"{COMMIT}\trefs/tags/v1\n", "refs/tags/v1") == COMMIT
    assert mod.parse_ls_remote("", "refs/tags/v1") is None


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _all_ok_client(mod, targets):
    head, get, ls = {}, {}, {}
    for t in targets:
        if t.kind == "hf":
            head[t.url] = [(302, _lfs_headers(sha=t.sha256, size=t.bytes, commit=t.revision or REV))]
        elif t.kind == "download":
            head[t.url] = [(200, {})]
            get[t.url] = [b"payload"]
        else:
            ls[f"{t.url} {t.ref}"] = [t.commit]
    return FakeClient(mod, head=head, get=get, ls_remote=ls)


def test_main_exit_codes(mod, tmp_path, capsys, monkeypatch):
    root = _fake_repo(tmp_path)
    payload_sha = hashlib.sha256(b"payload").hexdigest()
    spec = root / "docs/spec/dictionary-versions.toml"
    text = spec.read_text(encoding="utf-8").replace(SHA_B, payload_sha)
    text = text.replace(f'sdist_sha256 = "{SHA_A}"', f'sdist_sha256 = "{payload_sha}"')
    text = text.replace("archive_bytes = 50", f"archive_bytes = {len(b'payload')}")
    spec.write_text(text, encoding="utf-8")
    kt = root / "android/piper-plus-g2p/src/main/java/com/piperplus/g2p/DictionaryDownloader.kt"
    kt.write_text(KOTLIN % payload_sha, encoding="utf-8")

    targets = mod.collect_targets(root)
    client = _all_ok_client(mod, targets)
    assert mod.main(["--root", str(root)], client=client, sleep=_no_sleep) == 0
    out = capsys.readouterr().out
    assert f"{len(targets)} target(s), 0 failed" in out

    bad = _all_ok_client(mod, targets)
    bad.head_script[f"https://huggingface.co/o/r/resolve/{REV}/model.onnx"] = [(404, {})]
    assert mod.main(["--root", str(root)], client=bad, sleep=_no_sleep) == 1
    assert "FAIL" in capsys.readouterr().out


def test_main_list_does_not_touch_the_network(mod, tmp_path, capsys):
    root = _fake_repo(tmp_path)
    client = FakeClient(mod)
    assert mod.main(["--root", str(root), "--list"], client=client) == 0
    assert client.calls == []
    assert "resolve/main/model.onnx" in capsys.readouterr().out


def test_main_collection_error_exits_two(mod, tmp_path):
    root = _fake_repo(tmp_path, catalog_repo="o/unpinned")
    assert mod.main(["--root", str(root)], client=FakeClient(mod)) == 2


# --------------------------------------------------------------------------
# Workflow shape
# --------------------------------------------------------------------------


def _workflow():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _on(document):
    return document.get("on", document.get(True))


def test_workflow_runs_only_on_schedule_and_dispatch():
    triggers = _on(_workflow())
    assert set(triggers) == {"schedule", "workflow_dispatch"}
    assert triggers["schedule"] and all("cron" in s for s in triggers["schedule"])


def test_workflow_is_read_only_with_timeouts():
    document = _workflow()
    assert document["permissions"] == {"contents": "read"}
    for name, job in document["jobs"].items():
        assert "timeout-minutes" in job, name
        assert job.get("permissions", {"contents": "read"}) == {"contents": "read"}


def test_workflow_runs_the_script():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "scripts/check_distribution_urls.py" in text


def test_dev_failure_notifier_lists_the_workflow():
    notifier = yaml.safe_load(NOTIFIER.read_text(encoding="utf-8"))
    listed = {w.replace("\\+", "+") for w in _on(notifier)["workflow_run"]["workflows"]}
    assert _workflow()["name"] in listed
