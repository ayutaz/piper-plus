"""New exports on the released runtimes (Issue #1442, R10).

``scripts/onnx_released_runtime.py`` resolves the latest published version of
each of the six runtimes from its own registry, records the version and the
hash of what it installed, runs the HEAD-exported models on it and judges each
(model, runtime) cell against the current Python runtime. A failure is an
existing gap only when ``[[released_known_gaps]]`` of the audio parity
contract names that runtime, model and version; any other failure fails, and a
runtime that could not be resolved, installed or run is unverified, never a
pass. The registries are faked here: no test reaches the network.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import struct
import tarfile
import wave
from pathlib import Path

import pytest
import yaml

from scripts import onnx_released_runtime as released


REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github/workflows/onnx-released-runtime.yml"


# --------------------------------------------------------------------------
# Fake registries
# --------------------------------------------------------------------------

SHA_WHEEL = "a" * 64
SHA_RUST = "b" * 64
SHA_CPP = "c" * 64
NUGET_SHA512 = base64.b64encode(b"\x01" * 64).decode()
NPM_INTEGRITY = "sha512-" + base64.b64encode(b"\x02" * 64).decode()
GO_COMMIT = "d" * 40


def _asset(name, sha):
    return {
        "name": name,
        "browser_download_url": f"https://github.com/ayutaz/piper-plus/releases/download/x/{name}",
        "digest": f"sha256:{sha}",
    }


def _release(tag, assets, *, draft=False, prerelease=False):
    return {"tag_name": tag, "draft": draft, "prerelease": prerelease, "assets": assets}


RELEASES = [
    # A draft newer than every published release: never picked.
    _release(
        "v2.1.1", [_asset("piper-plus-cpp-linux-x64.tar.gz", "0" * 64)], draft=True
    ),
    # Published after v2.1.0, but not a C++ release tag.
    _release("csharp-v0.6.1", [_asset("piper-plus-cli-linux-x64.tar.gz", "1" * 64)]),
    _release("v2.1.0", [_asset("piper-plus-cpp-linux-x64.tar.gz", SHA_CPP)]),
    _release(
        "v2.2.0-rc1",
        [_asset("piper-plus-cpp-linux-x64.tar.gz", "2" * 64)],
        prerelease=True,
    ),
    _release("v2.0.2", [_asset("piper-plus-cpp-linux-x64.tar.gz", "3" * 64)]),
    # A higher version without the Linux asset is skipped, not picked.
    _release("v1.99.0", []),
    _release("rust-v0.5.4", [_asset("piper-plus-rs-cli-linux-x64.tar.gz", SHA_RUST)]),
]


def _registration_leaf(version, listed=True):
    return {
        "catalogEntry": {
            "@id": f"https://api.nuget.org/v3/catalog0/data/x/piperplus.cli.{version}.json",
            "version": version,
            "listed": listed,
        },
        "packageContent": (
            f"https://api.nuget.org/v3-flatcontainer/piperplus.cli/{version}/"
            f"piperplus.cli.{version}.nupkg"
        ),
    }


def registry(overrides=None):
    """Return a fake ``fetch_json(url)`` with today's published versions."""
    data = {
        "https://pypi.org/pypi/piper-plus/json": {
            "info": {"version": "2.1.0"},
            "urls": [
                {
                    "filename": "piper_plus-2.1.0.tar.gz",
                    "packagetype": "sdist",
                    "url": "https://files/piper_plus-2.1.0.tar.gz",
                    "digests": {"sha256": "e" * 64},
                    "yanked": False,
                },
                {
                    "filename": "piper_plus-2.1.0-py3-none-any.whl",
                    "packagetype": "bdist_wheel",
                    "url": "https://files/piper_plus-2.1.0-py3-none-any.whl",
                    "digests": {"sha256": SHA_WHEEL},
                    "yanked": False,
                },
            ],
        },
        "https://crates.io/api/v1/crates/piper-plus-cli": {
            "crate": {"max_stable_version": "0.5.4", "newest_version": "0.6.0-alpha.1"}
        },
        "https://registry.npmjs.org/piper-plus": {
            "dist-tags": {"latest": "0.9.1", "next": "1.0.0-beta.1"},
            "versions": {
                "0.9.1": {
                    "dist": {
                        "tarball": "https://registry.npmjs.org/piper-plus/-/piper-plus-0.9.1.tgz",
                        "integrity": NPM_INTEGRITY,
                    },
                    "bin": {"piper-plus": "bin/piper-cli.js"},
                }
            },
        },
        "https://api.nuget.org/v3/registration5-semver1/piperplus.cli/index.json": {
            "items": [
                {
                    "@id": "page-1",
                    "items": [
                        _registration_leaf("0.6.0"),
                        _registration_leaf("0.6.1"),
                        # Unlisted and prerelease versions are never "latest".
                        _registration_leaf("0.7.0", listed=False),
                        _registration_leaf("0.8.0-preview.1"),
                    ],
                }
            ]
        },
        "https://api.nuget.org/v3/catalog0/data/x/piperplus.cli.0.6.1.json": {
            "packageHash": NUGET_SHA512,
            "packageHashAlgorithm": "SHA512",
        },
        "https://proxy.golang.org/github.com/ayutaz/piper-plus/src/go/@latest": {
            "Version": "v0.3.2",
            "Origin": {
                "VCS": "git",
                "Hash": GO_COMMIT,
                "Ref": "refs/tags/src/go/v0.3.2",
            },
        },
        "https://api.github.com/repos/ayutaz/piper-plus/releases?per_page=100": RELEASES,
        "https://api.github.com/repos/ayutaz/piper-plus/releases/tags/rust-v0.5.4": RELEASES[
            -1
        ],
    }
    data.update(overrides or {})

    def fetch_json(url):
        if url not in data:
            raise released.ResolveError(f"unexpected URL in test: {url}")
        value = data[url]
        if isinstance(value, Exception):
            raise value
        return value

    return fetch_json


# --------------------------------------------------------------------------
# Version resolution
# --------------------------------------------------------------------------


def test_resolves_the_latest_published_version_of_each_registry():
    got = released.resolve_all(fetch_json=registry())["runtimes"]

    assert set(got) == set(released.RUNTIMES)
    assert got["python"]["version"] == "2.1.0"
    assert got["python"]["registry"] == "pypi"
    assert got["python"]["artifact"]["sha256"] == SHA_WHEEL
    assert got["python"]["artifact"]["url"].endswith("-py3-none-any.whl")

    assert got["rust"]["version"] == "0.5.4"
    assert got["rust"]["registry"] == "crates.io"
    assert got["rust"]["artifact"]["sha256"] == SHA_RUST
    assert got["rust"]["artifact"]["name"] == "piper-plus-rs-cli-linux-x64.tar.gz"

    assert got["wasm"]["version"] == "0.9.1"
    assert got["wasm"]["registry"] == "npm"
    assert got["wasm"]["artifact"]["integrity"] == NPM_INTEGRITY

    assert got["csharp"]["version"] == "0.6.1"
    assert got["csharp"]["registry"] == "nuget"
    assert got["csharp"]["artifact"]["sha512"] == NUGET_SHA512
    assert got["csharp"]["artifact"]["url"].endswith("piperplus.cli.0.6.1.nupkg")

    assert got["go"]["version"] == "v0.3.2"
    assert got["go"]["registry"] == "proxy.golang.org"
    assert got["go"]["commit"] == GO_COMMIT

    assert got["cpp"]["version"] == "2.1.0"
    assert got["cpp"]["registry"] == "github-release"
    assert got["cpp"]["artifact"]["sha256"] == SHA_CPP
    assert got["cpp"]["artifact"]["name"] == "piper-plus-cpp-linux-x64.tar.gz"


def test_cpp_picks_the_highest_release_version_not_the_newest_release():
    # csharp-v0.6.1 was published after v2.1.0 and v2.1.1 is a draft: the
    # C++ release is the highest published vX.Y.Z with the Linux asset.
    got = released.resolve_cpp(registry())
    assert got["version"] == "2.1.0"
    assert got["source"] == "v2.1.0"


def test_rust_needs_the_release_binary_of_the_crates_version():
    fetch = registry(
        {
            "https://crates.io/api/v1/crates/piper-plus-cli": {
                "crate": {"max_stable_version": "0.5.5"}
            },
            "https://api.github.com/repos/ayutaz/piper-plus/releases/tags/rust-v0.5.5": _release(
                "rust-v0.5.5", []
            ),
        }
    )
    with pytest.raises(released.ResolveError, match=r"rust-v0\.5\.5"):
        released.resolve_rust(fetch)


def test_go_rejects_a_pseudo_version():
    fetch = registry(
        {
            "https://proxy.golang.org/github.com/ayutaz/piper-plus/src/go/@latest": {
                "Version": "v0.0.0-20261201000000-abcdefabcdef",
                "Origin": {"Hash": GO_COMMIT},
            }
        }
    )
    with pytest.raises(released.ResolveError, match="pseudo-version"):
        released.resolve_go(fetch)


def test_python_needs_a_wheel_that_is_not_yanked():
    data = registry()("https://pypi.org/pypi/piper-plus/json")
    data = json.loads(json.dumps(data))
    for item in data["urls"]:
        item["yanked"] = True
    fetch = registry({"https://pypi.org/pypi/piper-plus/json": data})
    with pytest.raises(released.ResolveError, match="wheel"):
        released.resolve_python(fetch)


def test_a_registry_that_fails_is_recorded_and_the_others_still_resolve():
    fetch = registry(
        {"https://registry.npmjs.org/piper-plus": released.ResolveError("HTTP 503")}
    )
    got = released.resolve_all(fetch_json=fetch)["runtimes"]
    assert "HTTP 503" in got["wasm"]["error"]
    assert "version" not in got["wasm"]
    assert got["python"]["version"] == "2.1.0"


def test_resolve_writes_the_versions_file(tmp_path):
    out = tmp_path / "versions.json"
    code = released.main(["resolve", "--out", str(out)], fetch_json=registry())
    assert code == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["schema"] == "onnx-released-versions/1"
    assert doc["runtimes"]["cpp"]["version"] == "2.1.0"
    assert doc["resolved_at"]


# --------------------------------------------------------------------------
# Install: the downloaded bytes must match the registry's hash
# --------------------------------------------------------------------------


def _tarball(path: Path, members: dict[str, bytes]) -> bytes:
    with tarfile.open(path, "w:gz") as tar:
        for name, body in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(body)
            info.mode = 0o755
            import io

            tar.addfile(info, io.BytesIO(body))
    return path.read_bytes()


def test_install_refuses_bytes_that_do_not_match_the_registry_hash(tmp_path):
    body = _tarball(tmp_path / "src.tar.gz", {"./piper-plus-cli": b"#!/bin/sh\n"})
    record = released.resolve_rust(registry())  # expects SHA_RUST

    def download(url, path):
        path.write_bytes(body)

    with pytest.raises(released.InstallError, match="sha256"):
        released.install(record, tmp_path / "rust", download=download, run=None)
    assert not (tmp_path / "rust" / "piper-plus-cli").exists()


def test_install_records_the_hash_and_the_command(tmp_path):
    body = _tarball(tmp_path / "src.tar.gz", {"./piper-plus-cli": b"#!/bin/sh\n"})
    record = released.resolve_rust(registry())
    record["artifact"]["sha256"] = hashlib.sha256(body).hexdigest()

    def download(url, path):
        assert url == record["artifact"]["url"]
        path.write_bytes(body)

    got = released.install(record, tmp_path / "rust", download=download, run=None)
    assert got["artifact_sha256"] == record["artifact"]["sha256"]
    assert got["command"] == [str(tmp_path / "rust" / "piper-plus-cli")]
    assert got["version"] == "0.5.4"


def test_install_checks_the_nuget_sha512(tmp_path):
    record = released.resolve_csharp(registry())

    def download(url, path):
        path.write_bytes(b"not the package")

    with pytest.raises(released.InstallError, match="sha512"):
        released.install(record, tmp_path / "csharp", download=download, run=None)


# The layout of piper-plus-cpp-linux-x64.tar.gz (v2.1.0, `tar -tzf`): the
# CLI in piper-plus/bin and the ONNX Runtime it links in piper-plus/lib. The
# binary does not find the library by itself (run 52248711945: "error while
# loading shared libraries: libonnxruntime.so.1").
CPP_TAR = {
    "piper-plus/bin/piper-plus": b"\x7fELF",
    "piper-plus/lib/libonnxruntime.so": b"so",
    "piper-plus/lib/libonnxruntime.so.1": b"so",
    "piper-plus/lib/libonnxruntime.so.1.20.0": b"so",
    "piper-plus/lib/libonnxruntime_providers_shared.so": b"so",
}


def _cpp_record(body: bytes) -> dict:
    record = released.resolve_cpp(registry())
    record["artifact"]["sha256"] = hashlib.sha256(body).hexdigest()
    return record


def test_cpp_install_puts_the_tar_lib_on_the_loader_path(tmp_path):
    body = _tarball(tmp_path / "cpp.tar.gz", CPP_TAR)

    def download(url, path):
        path.write_bytes(body)

    got = released.install(_cpp_record(body), tmp_path / "cpp", download=download, run=None)
    assert got["command"] == [str(tmp_path / "cpp" / "piper-plus" / "bin" / "piper-plus")]
    lib = tmp_path / "cpp" / "piper-plus" / "lib"
    assert got["env"] == {"LD_LIBRARY_PATH": str(lib)}
    assert (lib / "libonnxruntime.so.1").is_file()
    json.dumps(got)  # written to the installs file between the stages


def test_cpp_install_without_the_onnx_runtime_lib_fails(tmp_path):
    members = {k: v for k, v in CPP_TAR.items() if not k.startswith("piper-plus/lib/")}
    body = _tarball(tmp_path / "cpp.tar.gz", members)

    def download(url, path):
        path.write_bytes(body)

    with pytest.raises(released.InstallError, match="libonnxruntime.so.1"):
        released.install(_cpp_record(body), tmp_path / "cpp", download=download, run=None)


def test_run_all_hands_the_install_env_to_the_runtime_driver(tmp_path, monkeypatch):
    """The driver runs the CLI as its child and passes its own environment
    on (onnx_parity_driver.py case_env), so the lib path must reach it."""
    calls = []

    class Done:
        returncode = 0

    def fake_run(cmd, check=False, env=None, **_):
        calls.append((cmd, env))
        return Done()

    monkeypatch.setattr(released.subprocess, "run", fake_run)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/other")
    lib = str(tmp_path / "cpp" / "piper-plus" / "lib")
    installs = {
        "runtimes": {
            "cpp": {
                "runtime": "cpp",
                "version": "2.1.0",
                "command": [str(tmp_path / "cpp" / "piper-plus" / "bin" / "piper-plus")],
                "env": {"LD_LIBRARY_PATH": lib},
            },
            "rust": {"runtime": "rust", "version": "0.5.4", "command": ["/bin/true"]},
        }
    }
    codes = released.run_all(installs, "python3", tmp_path / "dumps", released.CASES)
    assert codes == {"reference": 0, "rust": 0, "cpp": 0}
    by_runtime = {cmd[cmd.index("--runtime") + 1] if "--runtime" in cmd else None: env
                  for cmd, env in calls[1:]}
    assert by_runtime["cpp"]["LD_LIBRARY_PATH"] == f"{lib}{os.pathsep}/opt/other"
    # The reference and a runtime without an install env keep the job's.
    assert calls[0][1] is None or calls[0][1].get("LD_LIBRARY_PATH") == "/opt/other"
    assert by_runtime["rust"] is None or by_runtime["rust"]["LD_LIBRARY_PATH"] == "/opt/other"


def test_install_all_keeps_going_after_one_runtime_fails(tmp_path):
    versions = released.resolve_all(fetch_json=registry())
    versions["runtimes"]["wasm"] = {"runtime": "wasm", "error": "HTTP 503"}

    def fake_install(record, dest, **_):
        if record["runtime"] == "rust":
            raise released.InstallError("tar: broken archive")
        return {
            "runtime": record["runtime"],
            "version": record["version"],
            "command": ["/bin/true"],
            "artifact_sha256": "f" * 64,
        }

    got = released.install_all(versions, tmp_path, install=fake_install)["runtimes"]
    assert got["python"]["command"] == ["/bin/true"]
    assert "broken archive" in got["rust"]["error"]
    assert "not resolved" in got["wasm"]["error"]


# --------------------------------------------------------------------------
# Known gaps
# --------------------------------------------------------------------------


def _gap(**fields):
    entry = {
        "id": "csharp-sid-with-embedding",
        "runtime": "csharp",
        "versions": ["0.6.1"],
        "model": "kinds/fixture-426-sid-mask",
        "scenarios": ["with_embedding"],
        "reason": "sid is dropped when a speaker embedding is given",
        "ref": "#1471",
    }
    entry.update(fields)
    return entry


def test_known_gaps_load_from_the_contract():
    assert released.load_known_gaps({}) == []
    gaps = released.load_known_gaps({"released_known_gaps": [_gap()]})
    assert gaps[0]["id"] == "csharp-sid-with-embedding"


@pytest.mark.parametrize(
    "bad",
    [
        {"reason": ""},
        {"runtime": "kotlin"},
        {"versions": []},
        {"versions": "0.6.1"},
        {"model": ""},
        {"ref": ""},
        {"scenarios": "with_embedding"},
        {"unexpected": 1},
    ],
)
def test_known_gaps_reject_an_incomplete_entry(bad):
    with pytest.raises(ValueError):
        released.load_known_gaps({"released_known_gaps": [_gap(**bad)]})


def test_known_gaps_reject_a_duplicate_id():
    with pytest.raises(ValueError, match="duplicate"):
        released.load_known_gaps({"released_known_gaps": [_gap(), _gap()]})


def test_the_repository_contract_known_gaps_load():
    contract = released.load_contract()
    for gap in released.load_known_gaps(contract):
        assert gap["runtime"] in released.RUNTIMES


# --------------------------------------------------------------------------
# Judging the cells
# --------------------------------------------------------------------------

RATE = 22050


def _write_wav(path: Path, samples: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def _tone(n=4096, phase=0.0, amp=8000):
    return [int(amp * math.sin(2 * math.pi * 220 * i / RATE + phase)) for i in range(n)]


FIXTURE_CASES = [
    {
        "key": "kinds-sid-mask-default",
        "group": "kinds",
        "model": "kinds/fixture-426-sid-mask",
        "scenario": "default",
        "cells": ["load", "fixed_ids"],
    },
    {
        "key": "kinds-sid-mask-with-embedding",
        "group": "kinds",
        "model": "kinds/fixture-426-sid-mask",
        "scenario": "with_embedding",
        "cells": ["speaker"],
    },
    {
        "key": "zero-shot-speaker",
        "group": "zero-shot",
        "model": "zero-shot-test",
        "scenario": None,
        "cells": ["fixed_ids", "speaker"],
    },
    # Only a sensitivity control reads it: not run on the released versions.
    {
        "key": "zero-shot-control-only",
        "group": "zero-shot",
        "model": "zero-shot-test",
        "scenario": None,
        "cells": [],
    },
    # The legacy HiFi-GAN model: its one ja case runs on the released versions.
    {
        "key": "lang-ja",
        "group": "lang",
        "model": "multilingual-test-medium",
        "scenario": None,
        "cells": ["fixed_ids"],
    },
    # The other cases of the lang group do not.
    {
        "key": "lang-en",
        "group": "lang",
        "model": "multilingual-test-medium",
        "scenario": None,
        "cells": ["fixed_ids"],
    },
]


def _fixture(tmp_path: Path) -> Path:
    path = tmp_path / "onnx_compat_cases.json"
    path.write_text(
        json.dumps(
            {"schema_version": 1, "models": {}, "cases": FIXTURE_CASES, "controls": []}
        ),
        encoding="utf-8",
    )
    return path


def _dump(root: Path, runtime: str, audio: dict, *, failed=(), version="x"):
    """Write an onnx-compat-dump/1 directory; ``audio`` maps case key -> samples."""
    root.mkdir(parents=True, exist_ok=True)
    cases = []
    for key, samples in audio.items():
        if key in failed:
            cases.append(
                {
                    "key": key,
                    "status": "failed",
                    "reason": "exit 1",
                    "wav": None,
                    "stderr_tail": "Invalid rank for input: sid",
                }
            )
            continue
        wav = root / key / "audio.wav"
        _write_wav(wav, samples)
        cases.append(
            {
                "key": key,
                "status": "ok",
                "reason": None,
                "wav": f"{key}/audio.wav",
                "sha256": hashlib.sha256(wav.read_bytes()).hexdigest(),
                "frames": len(samples),
                "sample_rate": RATE,
            }
        )
    report = {
        "schema": "onnx-compat-dump/1",
        "runtime": runtime,
        "runtime_version": version,
        "ort_version": None,
        "provider": "native CPU",
        "commit": "0123abc",
        "models": {
            "kinds/fixture-426-sid-mask": {"path": "m1.onnx", "sha256": "9" * 64},
            "zero-shot-test": {"path": "m2.onnx", "sha256": "8" * 64},
        },
        "cases": cases,
    }
    (root / "report.json").write_text(json.dumps(report), encoding="utf-8")
    return root


KEYS = [
    "kinds-sid-mask-default",
    "kinds-sid-mask-with-embedding",
    "zero-shot-speaker",
    "lang-ja",
]
MODELS = ("kinds/fixture-426-sid-mask", "zero-shot-test", "multilingual-test-medium")


@pytest.fixture
def setup(tmp_path):
    """Reference + every released runtime agreeing with it."""
    versions = released.resolve_all(fetch_json=registry())
    installs = {
        "schema": "onnx-released-installs/1",
        "runtimes": {
            rt: {
                "runtime": rt,
                "version": versions["runtimes"][rt]["version"],
                "command": ["x"],
                "artifact_sha256": f"{i:x}" * 64,
            }
            for i, rt in enumerate(released.RUNTIMES)
        },
    }
    dumps = tmp_path / "dumps"
    reference = {key: _tone() for key in KEYS}
    _dump(dumps / "reference", "python", reference, version="HEAD")
    for rt in released.RUNTIMES:
        _dump(dumps / rt, rt, reference, version=versions["runtimes"][rt]["version"])
    return {
        "versions": versions,
        "installs": installs,
        "dumps": dumps,
        "fixture": _fixture(tmp_path),
        "contract": released.load_contract(),
        "reference": reference,
    }


def _judge(s, gaps=()):
    contract = dict(s["contract"])
    contract["released_known_gaps"] = list(gaps)
    return released.judge(
        versions=s["versions"],
        installs=s["installs"],
        dumps_dir=s["dumps"],
        fixture_path=s["fixture"],
        contract=contract,
        commit="0123abc",
        event="push",
    )


def _cell(report, runtime, model):
    (cell,) = [
        c for c in report["cells"] if c["runtime"] == runtime and c["model"] == model
    ]
    return cell


def test_every_runtime_that_matches_the_current_runtime_passes(setup):
    report = _judge(setup)
    assert report["exit_code"] == 0
    statuses = {(c["runtime"], c["model"]): c["status"] for c in report["cells"]}
    assert set(statuses) == {(rt, m) for rt in released.RUNTIMES for m in MODELS}
    assert set(statuses.values()) == {"pass"}


def test_the_kinds_and_zero_shot_groups_and_lang_ja_run(setup):
    report = _judge(setup)
    assert {c["model"] for c in report["cells"]} == set(MODELS)
    assert report["case_keys"] == KEYS


def test_the_released_models_are_the_matrix_released_cells():
    import tomllib

    matrix = tomllib.loads(
        (REPO_ROOT / "docs/spec/onnx-compat-matrix.toml").read_text(encoding="utf-8")
    )
    fixture = json.loads(released.CASES.read_text(encoding="utf-8"))
    cells = {
        c["model"]
        for c in matrix["cells"]
        if c["check"] == released.CHECK and c["producer"] == released.PRODUCER
    }
    assert cells == {c["model"] for c in released._released_cases(fixture)}


def test_a_failure_not_in_the_known_gaps_fails(setup):
    _dump(
        setup["dumps"] / "csharp",
        "csharp",
        setup["reference"],
        failed={"kinds-sid-mask-with-embedding"},
        version="0.6.1",
    )
    report = _judge(setup)
    cell = _cell(report, "csharp", "kinds/fixture-426-sid-mask")
    assert cell["status"] == "fail"
    assert "kinds-sid-mask-with-embedding" in cell["reason"]
    assert report["exit_code"] == 1


def test_a_failure_in_the_known_gaps_for_that_version_is_an_existing_gap(setup):
    _dump(
        setup["dumps"] / "csharp",
        "csharp",
        setup["reference"],
        failed={"kinds-sid-mask-with-embedding"},
        version="0.6.1",
    )
    report = _judge(setup, gaps=[_gap()])
    cell = _cell(report, "csharp", "kinds/fixture-426-sid-mask")
    assert cell["status"] == "existing-gap"
    assert cell["known_gap"]["id"] == "csharp-sid-with-embedding"
    assert report["exit_code"] == 0


def test_a_known_gap_of_another_version_does_not_cover_the_failure(setup):
    _dump(
        setup["dumps"] / "csharp",
        "csharp",
        setup["reference"],
        failed={"kinds-sid-mask-with-embedding"},
    )
    report = _judge(setup, gaps=[_gap(versions=["0.6.0"])])
    assert _cell(report, "csharp", "kinds/fixture-426-sid-mask")["status"] == "fail"
    assert report["exit_code"] == 1


def test_a_known_gap_does_not_cover_a_failure_outside_its_scenarios(setup):
    _dump(
        setup["dumps"] / "csharp",
        "csharp",
        setup["reference"],
        failed={"kinds-sid-mask-default", "kinds-sid-mask-with-embedding"},
    )
    report = _judge(setup, gaps=[_gap()])
    cell = _cell(report, "csharp", "kinds/fixture-426-sid-mask")
    assert cell["status"] == "fail"
    assert "kinds-sid-mask-default" in cell["reason"]


def test_a_known_gap_that_now_passes_fails_so_the_entry_is_removed(setup):
    report = _judge(setup, gaps=[_gap()])
    cell = _cell(report, "csharp", "kinds/fixture-426-sid-mask")
    assert cell["status"] == "fail"
    assert "csharp-sid-with-embedding" in cell["reason"]
    assert report["exit_code"] == 1


def test_different_audio_fails(setup):
    audio = dict(setup["reference"])
    audio["zero-shot-speaker"] = _tone(phase=1.0)
    _dump(setup["dumps"] / "rust", "rust", audio, version="0.5.4")
    report = _judge(setup)
    cell = _cell(report, "rust", "zero-shot-test")
    assert cell["status"] == "fail"
    assert "zero-shot-speaker" in cell["reason"]


def test_different_frames_fail(setup):
    audio = dict(setup["reference"])
    audio["kinds-sid-mask-default"] = _tone(n=4096 + 256)
    _dump(setup["dumps"] / "cpp", "cpp", audio, version="2.1.0")
    report = _judge(setup)
    assert _cell(report, "cpp", "kinds/fixture-426-sid-mask")["status"] == "fail"


def test_a_runtime_without_a_dump_is_unverified_not_passed(setup):
    import shutil

    shutil.rmtree(setup["dumps"] / "go")
    report = _judge(setup)
    for model in ("kinds/fixture-426-sid-mask", "zero-shot-test"):
        assert _cell(report, "go", model)["status"] == "unverified"
    assert report["exit_code"] == 1
    assert "go" not in report["results"]["runtimes_ran"]


def test_a_runtime_that_did_not_install_is_unverified(setup):
    setup["installs"]["runtimes"]["wasm"] = {"runtime": "wasm", "error": "npm: E503"}
    report = _judge(setup)
    cell = _cell(report, "wasm", "zero-shot-test")
    assert cell["status"] == "unverified"
    assert "E503" in cell["reason"]
    assert report["exit_code"] == 1


def test_a_missing_reference_case_fails_the_cell(setup):
    reference = dict(setup["reference"])
    _dump(
        setup["dumps"] / "reference",
        "python",
        reference,
        failed={"zero-shot-speaker"},
        version="HEAD",
    )
    report = _judge(setup)
    assert _cell(report, "rust", "zero-shot-test")["status"] == "fail"
    assert report["exit_code"] == 1


# --------------------------------------------------------------------------
# What the report records
# --------------------------------------------------------------------------


def test_the_report_records_versions_hashes_and_the_reference(setup):
    report = _judge(setup)
    assert report["schema"] == "onnx-released-report/1"
    assert report["commit"] == "0123abc"
    assert report["quality_approval"] is False
    assert report["reference"]["runtime"] == "python"
    assert report["reference"]["commit"] == "0123abc"
    for i, rt in enumerate(released.RUNTIMES):
        got = report["versions"][rt]
        assert got["version"] == setup["versions"]["runtimes"][rt]["version"]
        assert got["registry"] == setup["versions"]["runtimes"][rt]["registry"]
        assert got["artifact_sha256"] == f"{i:x}" * 64
    assert report["versions"]["go"]["commit"] == GO_COMMIT
    assert report["models"]["zero-shot-test"]["sha256"] == "8" * 64


def test_the_results_follow_the_onnx_compat_results_schema(setup):
    _dump(
        setup["dumps"] / "csharp",
        "csharp",
        setup["reference"],
        failed={"kinds-sid-mask-with-embedding"},
        version="0.6.1",
    )
    results = _judge(setup, gaps=[_gap()])["results"]
    assert results["schema"] == "onnx-compat-results/1"
    assert results["producer"] == "onnx-released-runtime:report"
    assert results["runtimes_ran"] == list(released.RUNTIMES)
    assert results["models"]["kinds/fixture-426-sid-mask"]["sha256"] == "9" * 64
    rows = {(r["runtime"], r["model"]): r for r in results["results"]}
    assert len(rows) == 18
    assert {r["check"] for r in results["results"]} == {"released"}
    gap_row = rows[("csharp", "kinds/fixture-426-sid-mask")]
    assert gap_row["result"] == "fail"
    assert gap_row["known_gap"]["id"] == "csharp-sid-with-embedding"
    assert gap_row["known_gap"]["runtime_version"] == "0.6.1"
    ok_row = rows[("rust", "zero-shot-test")]
    assert ok_row["result"] == "pass"
    assert "known_gap" not in ok_row
    assert ok_row["evidence"]["runtime_version"] == "0.5.4"
    assert ok_row["evidence"]["artifact_sha256"]


def test_judge_cli_writes_the_files_and_returns_the_exit_code(setup, tmp_path):
    versions = tmp_path / "versions.json"
    installs = tmp_path / "installs.json"
    versions.write_text(json.dumps(setup["versions"]), encoding="utf-8")
    installs.write_text(json.dumps(setup["installs"]), encoding="utf-8")
    out = tmp_path / "out"
    _dump(
        setup["dumps"] / "rust",
        "rust",
        setup["reference"],
        failed={"zero-shot-speaker"},
    )
    code = released.main(
        [
            "judge",
            "--versions",
            str(versions),
            "--installs",
            str(installs),
            "--dumps",
            str(setup["dumps"]),
            "--cases",
            str(setup["fixture"]),
            "--report",
            str(out / "report.json"),
            "--results",
            str(out / "results.json"),
            "--markdown",
            str(out / "report.md"),
            "--commit",
            "0123abc",
            "--event",
            "schedule",
        ]
    )
    assert code == 1
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["event"] == "schedule"
    md = (out / "report.md").read_text(encoding="utf-8")
    assert "rust" in md and "fail" in md and "0.5.4" in md


# --------------------------------------------------------------------------
# The workflow
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def workflow():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _on(workflow):
    return workflow.get("on", workflow.get(True))


def test_workflow_runs_on_exporter_changes_schedule_and_dispatch(workflow):
    on = _on(workflow)
    exporter = {
        "src/python/piper_train/export_onnx.py",
        "src/python/piper_train/tools/convert_fp16.py",
        "src/python/piper_train/vits/**",
        "tests/fixtures/onnx_io_kinds/**",
        "docs/spec/onnx-io-signature.toml",
    }
    own = {
        ".github/workflows/onnx-released-runtime.yml",
        "scripts/onnx_released_runtime.py",
        "tests/scripts/test_onnx_released_runtime.py",
    }
    for event in ("pull_request", "push"):
        assert on[event]["branches"] == ["dev"]
        assert exporter | own <= set(on[event]["paths"]), event
    assert on["pull_request"]["paths"] == on["push"]["paths"]
    assert "workflow_dispatch" in on
    assert len(on["schedule"]) == 1


def test_workflow_is_one_linux_job_with_read_only_contents(workflow):
    assert workflow["permissions"] == {"contents": "read"}
    jobs = workflow["jobs"]
    assert len(jobs) == 1
    (job,) = jobs.values()
    assert job["runs-on"].startswith("ubuntu-")
    assert "continue-on-error" not in job
    for step in job["steps"]:
        assert "continue-on-error" not in step, step.get("name")


def test_workflow_regenerates_the_fixtures_with_the_head_exporter(workflow):
    (job,) = workflow["jobs"].values()
    runs = "\n".join(step.get("run", "") for step in job["steps"])
    assert "tests/fixtures/onnx_io_kinds/build_fixtures.py" in runs
    # Before the runtimes run, and before the judge.
    order = [
        i for i, s in enumerate(job["steps"]) if "build_fixtures.py" in s.get("run", "")
    ]
    judge = [
        i
        for i, s in enumerate(job["steps"])
        if "onnx_released_runtime.py judge" in s.get("run", "")
    ]
    assert order and judge and order[0] < judge[0]


def test_workflow_calls_each_stage_and_the_cell_report(workflow):
    (job,) = workflow["jobs"].values()
    runs = "\n".join(step.get("run", "") for step in job["steps"])
    for stage in ("resolve", "install", "run", "judge"):
        assert f"scripts/onnx_released_runtime.py {stage}" in runs, stage
    assert "scripts/onnx_compat_report.py" in runs
    assert "--producer onnx-released-runtime:report" in runs
    assert "GITHUB_STEP_SUMMARY" in runs
