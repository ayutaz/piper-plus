#!/usr/bin/env python3
"""Run the models the HEAD exporter writes on the released runtimes (Issue #1442).

The other ONNX checks run new models on the current runtimes. This one answers
the other half of "will a new export work for users": it installs the latest
published version of each of the six runtimes from its own registry and
synthesizes the HEAD-exported ``tests/fixtures/onnx_io_kinds`` models,
``test/models/zero-shot-test.onnx`` and one case of the legacy HiFi-GAN
``test/models/multilingual-test-medium.onnx`` with it (the ``kinds`` and
``zero-shot`` groups and ``lang-ja`` of
``tests/fixtures/audio-corpus/parity/onnx_compat_cases.json``).

Stages (``.github/workflows/onnx-released-runtime.yml`` runs them in order):

``resolve``
    The latest published version from each registry, never ``VERSION``:
    PyPI ``piper-plus`` (the py3 wheel and its sha256), crates.io
    ``piper-plus-cli`` (run from the ``rust-v<version>`` release binary,
    sha256 from the release asset), npm ``piper-plus`` (its sha512
    integrity), NuGet ``PiperPlus.Cli`` (listed, stable; sha512 from the
    catalog), the Go module proxy's ``@latest`` tag of ``src/go`` (and its
    commit), and the highest published ``vX.Y.Z`` release carrying the C++
    Linux asset. A registry that fails is recorded, not fatal.
``install``
    Downloads each artifact and refuses bytes whose hash differs from the
    registry's. Go is built by ``go install`` (verified by the checksum
    database). Records the command to run and the sha256 of what was
    installed.
``run``
    The HEAD Python runtime (the reference) and every installed runtime write
    an ``onnx-compat-dump/1`` directory: ``scripts/onnx_parity_driver.py run``
    for python / rust / go / csharp / cpp, and a small runner here for the
    released npm package's ``bin/piper-cli.js`` (the driver runs the HEAD
    WASM runner, not a released package).
``judge``
    One cell per (model, runtime), check ``released``: pass when every case of
    the model was synthesized, has the frames of the current runtime and meets
    the SNR of ``docs/spec/audio-parity-contract.toml``
    (``audio_parity.compare_pair``). A failure is an ``existing-gap`` only
    when ``[[released_known_gaps]]`` of that contract names the runtime, the
    version and the model (and, when it lists them, the scenarios or case
    keys). A known gap that now passes fails, so the entry is removed. A
    runtime that could not be resolved, installed or run is ``unverified``,
    never a pass. Writes ``onnx-compat-results/1`` for
    ``scripts/onnx_compat_report.py --producer onnx-released-runtime:report``,
    a report with every version and hash, and a Markdown table. Exit 1 on a
    ``fail`` or ``unverified`` cell.

The reference is the current Python runtime: runtime-parity-deep.yml holds the
six current runtimes to the same audio, so one current runtime stands for all
of them. Noise is 0 in every case (the fixture's defaults), so there is no
seed. Listening quality is not judged (``quality_approval: false``).
"""

from __future__ import annotations

import argparse
import base64
import datetime
import fnmatch
import hashlib
import http.client
import importlib.util
import inspect
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACT = REPO_ROOT / "docs/spec/audio-parity-contract.toml"
CASES = REPO_ROOT / "tests/fixtures/audio-corpus/parity/onnx_compat_cases.json"
DRIVER = REPO_ROOT / "scripts/onnx_parity_driver.py"
WASM_LOCK = REPO_ROOT / "src/wasm/openjtalk-web/package-lock.json"
WORKFLOW_FILE = "onnx-released-runtime.yml"

PRODUCER = "onnx-released-runtime:report"
CHECK = "released"
RUNTIMES = ("python", "rust", "go", "csharp", "cpp", "wasm")
# The fixture groups whose models the HEAD exporter writes (onnx_io_kinds)
# plus the zero-shot test model, and one case of the legacy HiFi-GAN model
# (test/models/multilingual-test-medium.onnx): the models of the ``released``
# cells of docs/spec/onnx-compat-matrix.toml.
GROUPS = ("kinds", "zero-shot")
EXTRA_KEYS = ("lang-ja",)
SEED_NOTE = "noise_scale = noise_w = 0: no random draw"

REPOSITORY = "ayutaz/piper-plus"
GITHUB_API = f"https://api.github.com/repos/{REPOSITORY}"
PYPI_URL = "https://pypi.org/pypi/piper-plus/json"
CRATES_URL = "https://crates.io/api/v1/crates/piper-plus-cli"
NPM_URL = "https://registry.npmjs.org/piper-plus"
NUGET_URL = "https://api.nuget.org/v3/registration5-semver1/piperplus.cli/index.json"
GO_MODULE = "github.com/ayutaz/piper-plus/src/go"
GO_PACKAGE = f"{GO_MODULE}/cmd/piper-plus"
GO_PROXY_URL = f"https://proxy.golang.org/{GO_MODULE}/@latest"
RUST_ASSET = "piper-plus-rs-cli-linux-x64.tar.gz"
CPP_ASSET = "piper-plus-cpp-linux-x64.tar.gz"
# A generic client name: no personal or project contact details.
USER_AGENT = "onnx-released-runtime-check"

RETRY_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
ATTEMPTS = 4
BACKOFF_SECONDS = 5

_VERSION = re.compile(r"v?(\d+)\.(\d+)\.(\d+)")
_GO_PSEUDO = re.compile(r"\d{14}-[0-9a-f]{12}$")


class ResolveError(RuntimeError):
    """A registry did not give a usable latest version."""


class InstallError(RuntimeError):
    """A released artifact could not be downloaded, verified or installed."""


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------


def _headers(url: str) -> dict:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    token = os.environ.get("GITHUB_TOKEN")
    if token and url.startswith("https://api.github.com/"):
        headers["Authorization"] = f"Bearer {token}"
        headers["Accept"] = "application/vnd.github+json"
    return headers


def _with_retries(url: str, action, *, error, sleep=time.sleep):
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return action()
        except urllib.error.HTTPError as exc:
            failure, retry = f"HTTP {exc.code}", exc.code in RETRY_HTTP_CODES
        except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
            failure, retry = f"{type(exc).__name__}: {exc}", True
        if not retry or attempt == ATTEMPTS:
            raise error(f"{failure} after {attempt} attempt(s): {url}")
        delay = BACKOFF_SECONDS * 2 ** (attempt - 1)
        print(f"warning: {url}: {failure}; retrying in {delay} s", file=sys.stderr)
        sleep(delay)
    raise AssertionError("unreachable")


def http_json(url: str):
    """GET ``url`` as JSON; transient errors are retried, a 404 is final."""

    def action():
        request = urllib.request.Request(url, headers=_headers(url))
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)

    return _with_retries(url, action, error=ResolveError)


def download_file(url: str, path: Path) -> None:
    """Stream ``url`` into ``path`` (via ``<name>.part``)."""
    partial = path.with_name(path.name + ".part")

    def action():
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with (
                urllib.request.urlopen(request, timeout=300) as response,
                partial.open("wb") as out,
            ):
                while block := response.read(1024 * 1024):
                    out.write(block)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        partial.replace(path)

    _with_retries(url, action, error=InstallError)


# --------------------------------------------------------------------------
# Resolve
# --------------------------------------------------------------------------


def _version_key(version: str):
    match = _VERSION.fullmatch(version or "")
    return tuple(int(part) for part in match.groups()) if match else None


def _release_asset(release: dict, name: str) -> dict:
    tag = release.get("tag_name")
    for asset in release.get("assets") or []:
        if asset.get("name") != name:
            continue
        digest = asset.get("digest") or ""
        if not digest.startswith("sha256:"):
            raise ResolveError(f"release {tag}: {name} has no sha256 digest")
        return {
            "name": name,
            "url": asset["browser_download_url"],
            "sha256": digest.removeprefix("sha256:"),
        }
    raise ResolveError(f"release {tag} has no {name}")


def resolve_python(fetch_json) -> dict:
    data = fetch_json(PYPI_URL)
    version = data["info"]["version"]
    wheels = [
        item
        for item in data.get("urls") or []
        if item.get("packagetype") == "bdist_wheel"
        and item.get("filename", "").endswith("-py3-none-any.whl")
        and not item.get("yanked")
    ]
    if not wheels:
        raise ResolveError(
            f"PyPI piper-plus {version}: no py3 wheel that is not yanked"
        )
    wheel = wheels[0]
    return {
        "runtime": "python",
        "registry": "pypi",
        "package": "piper-plus",
        "version": version,
        "source": PYPI_URL,
        "commit": None,
        "artifact": {
            "name": wheel["filename"],
            "url": wheel["url"],
            "sha256": wheel["digests"]["sha256"],
        },
    }


def resolve_rust(fetch_json) -> dict:
    version = fetch_json(CRATES_URL)["crate"].get("max_stable_version")
    if not version:
        raise ResolveError("crates.io piper-plus-cli has no stable version")
    tag = f"rust-v{version}"
    release = fetch_json(f"{GITHUB_API}/releases/tags/{tag}")
    return {
        "runtime": "rust",
        "registry": "crates.io",
        "package": "piper-plus-cli",
        "version": version,
        # The crate's own release binary: the same sources as the crate,
        # without a 10-minute cargo build.
        "source": tag,
        "commit": None,
        "artifact": _release_asset(release, RUST_ASSET),
    }


def resolve_wasm(fetch_json) -> dict:
    data = fetch_json(NPM_URL)
    version = data["dist-tags"]["latest"]
    meta = data["versions"][version]
    integrity = meta["dist"].get("integrity") or ""
    if not integrity.startswith("sha512-"):
        raise ResolveError(f"npm piper-plus {version} has no sha512 integrity")
    bin_path = (meta.get("bin") or {}).get("piper-plus", "bin/piper-cli.js")
    return {
        "runtime": "wasm",
        "registry": "npm",
        "package": "piper-plus",
        "version": version,
        "source": NPM_URL,
        "commit": None,
        "artifact": {
            "name": f"piper-plus-{version}.tgz",
            "url": meta["dist"]["tarball"],
            "integrity": integrity,
            "bin": bin_path,
        },
    }


def resolve_csharp(fetch_json) -> dict:
    index = fetch_json(NUGET_URL)
    leaves = []
    for page in index.get("items") or []:
        items = page.get("items")
        if items is None:  # a large registration pages its leaves
            items = fetch_json(page["@id"]).get("items") or []
        leaves.extend(items)
    candidates = [
        leaf
        for leaf in leaves
        if leaf["catalogEntry"].get("listed", True) is not False
        and _version_key(leaf["catalogEntry"]["version"]) is not None
    ]
    if not candidates:
        raise ResolveError("NuGet PiperPlus.Cli has no listed stable version")
    leaf = max(candidates, key=lambda x: _version_key(x["catalogEntry"]["version"]))
    version = leaf["catalogEntry"]["version"]
    catalog = fetch_json(leaf["catalogEntry"]["@id"])
    if catalog.get("packageHashAlgorithm") != "SHA512" or not catalog.get(
        "packageHash"
    ):
        raise ResolveError(f"NuGet PiperPlus.Cli {version} has no SHA512 package hash")
    return {
        "runtime": "csharp",
        "registry": "nuget",
        "package": "PiperPlus.Cli",
        "version": version,
        "source": NUGET_URL,
        "commit": None,
        "artifact": {
            "name": f"piperplus.cli.{version}.nupkg",
            "url": leaf["packageContent"],
            "sha512": catalog["packageHash"],
        },
    }


def resolve_go(fetch_json) -> dict:
    data = fetch_json(GO_PROXY_URL)
    version = data["Version"]
    if _GO_PSEUDO.search(version):
        raise ResolveError(
            f"Go proxy @latest of {GO_MODULE} is a pseudo-version: {version}"
        )
    origin = data.get("Origin") or {}
    return {
        "runtime": "go",
        "registry": "proxy.golang.org",
        "package": GO_PACKAGE,
        "version": version,
        "source": origin.get("Ref") or GO_PROXY_URL,
        "commit": origin.get("Hash"),
        # go install checks the module against sum.golang.org.
        "artifact": {"module": GO_MODULE, "package": GO_PACKAGE},
    }


def resolve_cpp(fetch_json) -> dict:
    releases = fetch_json(f"{GITHUB_API}/releases?per_page=100")
    candidates = []
    for release in releases:
        tag = release.get("tag_name", "")
        if release.get("draft") or release.get("prerelease") or not tag.startswith("v"):
            continue
        key = _version_key(tag)
        if key is None:
            continue
        if not any(a.get("name") == CPP_ASSET for a in release.get("assets") or []):
            continue
        candidates.append((key, release))
    if not candidates:
        raise ResolveError(f"no published vX.Y.Z release carries {CPP_ASSET}")
    _, release = max(candidates, key=lambda item: item[0])
    tag = release["tag_name"]
    return {
        "runtime": "cpp",
        "registry": "github-release",
        "package": CPP_ASSET,
        "version": tag.removeprefix("v"),
        "source": tag,
        "commit": None,
        "artifact": _release_asset(release, CPP_ASSET),
    }


RESOLVERS = {
    "python": resolve_python,
    "rust": resolve_rust,
    "go": resolve_go,
    "csharp": resolve_csharp,
    "cpp": resolve_cpp,
    "wasm": resolve_wasm,
}


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def resolve_all(runtimes=RUNTIMES, fetch_json=http_json) -> dict:
    out = {}
    for runtime in runtimes:
        try:
            out[runtime] = RESOLVERS[runtime](fetch_json)
        except (ResolveError, KeyError, TypeError, ValueError, IndexError) as exc:
            out[runtime] = {"runtime": runtime, "error": f"{type(exc).__name__}: {exc}"}
    return {
        "schema": "onnx-released-versions/1",
        "resolved_at": _now(),
        "runtimes": out,
    }


# --------------------------------------------------------------------------
# Install
# --------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sha512_b64(path: Path) -> str:
    with path.open("rb") as stream:
        return base64.b64encode(hashlib.file_digest(stream, "sha512").digest()).decode()


def _verify(path: Path, artifact: dict) -> None:
    checks = []
    if "sha256" in artifact:
        checks.append(("sha256", _sha256(path), artifact["sha256"]))
    if "sha512" in artifact:
        checks.append(("sha512", _sha512_b64(path), artifact["sha512"]))
    if "integrity" in artifact:
        checks.append(("sha512", "sha512-" + _sha512_b64(path), artifact["integrity"]))
    if not checks:
        raise InstallError(f"{artifact.get('name')}: the registry gave no hash")
    for algorithm, got, want in checks:
        if got != want:
            path.unlink(missing_ok=True)
            raise InstallError(
                f"{artifact.get('name')}: {algorithm} {got} does not match the "
                f"registry's {want}"
            )


def _run(cmd, *, env=None, attempts=1):
    for attempt in range(1, attempts + 1):
        completed = subprocess.run(
            [str(part) for part in cmd],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode == 0:
            return completed
        if attempt < attempts:
            time.sleep(15)
    raise InstallError(
        f"{shlex.join(str(p) for p in cmd)} exited {completed.returncode}: "
        f"{(completed.stderr or completed.stdout)[-2000:]}"
    )


def _extract(archive: Path, dest: Path) -> None:
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(dest, filter="data")


def onnxruntime_node_version(lock: Path = WASM_LOCK) -> str:
    """The onnxruntime-node version runtime-parity-deep.yml installs."""
    data = json.loads(lock.read_text(encoding="utf-8"))
    return data["packages"]["node_modules/onnxruntime-node"]["version"]


def install(record: dict, dest: Path, *, download=download_file, run=_run) -> dict:
    """Install one resolved runtime under ``dest``; return the command to run."""
    runtime = record["runtime"]
    version = record["version"]
    artifact = record["artifact"]
    dest.mkdir(parents=True, exist_ok=True)
    downloaded = None
    # Variables the runtime's CLI needs, for the driver that runs it.
    env: dict[str, str] = {}
    if runtime != "go":
        downloads = dest / "download"
        downloads.mkdir(exist_ok=True)
        downloaded = downloads / artifact["name"]
        download(artifact["url"], downloaded)
        _verify(downloaded, artifact)

    if runtime == "python":
        venv = dest / "venv"
        run(["uv", "venv", "--python", "3.13", venv])
        python = venv / "bin" / "python"
        run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                python,
                f"piper-plus[cpu] @ {downloaded.resolve().as_uri()}",
            ]
        )
        command = [str(python)]
    elif runtime == "rust":
        _extract(downloaded, dest)
        command = [str(dest / "piper-plus-cli")]
    elif runtime == "cpp":
        _extract(downloaded, dest)
        command = [str(dest / "piper-plus" / "bin" / "piper-plus")]
        # The tar holds the ONNX Runtime the CLI links in piper-plus/lib
        # (libonnxruntime.so.1 and the providers library), and the binary
        # does not find it by itself: the loader must be pointed there.
        lib = dest / "piper-plus" / "lib"
        if not (lib / "libonnxruntime.so.1").is_file():
            raise InstallError(
                f"{artifact['name']}: no piper-plus/lib/libonnxruntime.so.1 in the archive"
            )
        env = {"LD_LIBRARY_PATH": str(lib)}
    elif runtime == "csharp":
        feed = dest / "feed"
        feed.mkdir(exist_ok=True)
        downloaded.replace(feed / downloaded.name)
        downloaded = feed / downloaded.name
        run(
            [
                "dotnet",
                "tool",
                "install",
                "PiperPlus.Cli",
                "--version",
                version,
                "--tool-path",
                dest / "tool",
                "--add-source",
                feed,
            ]
        )
        command = [str(dest / "tool" / "piper-plus")]
    elif runtime == "go":
        go_env = dict(os.environ, GOBIN=str(dest), GOFLAGS="-mod=mod")
        run(["go", "install", f"{artifact['package']}@{version}"], env=go_env)
        downloaded = dest / "piper-plus"
        command = [str(downloaded)]
    elif runtime == "wasm":
        prefix = dest / "npm"
        prefix.mkdir(exist_ok=True)
        # bin/piper-cli.js loads onnxruntime-node, which the package does not
        # depend on; the version runtime-parity-deep.yml installs.
        run(
            [
                "npm",
                "install",
                "--prefix",
                prefix,
                "--no-save",
                "--no-package-lock",
                "--no-audit",
                "--no-fund",
                downloaded,
                f"onnxruntime-node@{onnxruntime_node_version()}",
            ],
            attempts=3,
        )
        command = [
            "node",
            str(prefix / "node_modules" / "piper-plus" / artifact["bin"]),
        ]
    else:
        raise InstallError(f"unknown runtime {runtime}")

    out = {
        "runtime": runtime,
        "version": version,
        "command": command,
        "artifact_sha256": _sha256(downloaded),
    }
    if env:
        out["env"] = env
    return out


def install_all(versions: dict, root: Path, *, install=install) -> dict:
    out = {}
    for runtime in RUNTIMES:
        record = versions["runtimes"].get(runtime) or {
            "error": "not in the versions file"
        }
        if "error" in record:
            out[runtime] = {
                "runtime": runtime,
                "error": f"not resolved: {record['error']}",
            }
            continue
        try:
            out[runtime] = install(record, root / runtime)
        except (InstallError, OSError, tarfile.TarError, KeyError) as exc:
            out[runtime] = {"runtime": runtime, "error": f"{type(exc).__name__}: {exc}"}
    return {
        "schema": "onnx-released-installs/1",
        "installed_at": _now(),
        "runtimes": out,
    }


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------


def _released_cases(fixture: dict, groups=GROUPS) -> list[dict]:
    return [
        c
        for c in fixture["cases"]
        if c.get("cells") and (c["group"] in groups or c["key"] in EXTRA_KEYS)
    ]


def _load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _child_env(extra: dict | None) -> dict | None:
    """The job's environment with an install's variables in front (a
    LD_LIBRARY_PATH the job already has stays after the install's)."""
    if not extra:
        return None
    env = dict(os.environ)
    for name, value in extra.items():
        if name == "LD_LIBRARY_PATH" and env.get(name):
            value = f"{value}{os.pathsep}{env[name]}"
        env[name] = value
    return env


def _driver(
    runtime: str, command: list[str], out: Path, cases: Path, keys, commit, env=None
):
    cmd = [
        sys.executable,
        str(DRIVER),
        "run",
        "--runtime",
        runtime,
        "--executable",
        shlex.join(command),
        "--out",
        str(out),
        "--cases",
        str(cases),
        "--keys",
        ",".join(keys),
    ]
    if commit:
        cmd += ["--commit", commit]
    # The driver runs the CLI as its child with its own environment
    # (onnx_parity_driver.py case_env), so the install's variables reach it.
    return subprocess.run(cmd, check=False, env=_child_env(env)).returncode


def _env(fixture: dict, case: dict) -> tuple[dict, dict]:
    passed = dict(fixture.get("defaults", {}).get("env") or {})
    passed.update(case.get("env") or {})
    env = dict(os.environ)
    for name, value in passed.items():
        if value is None:
            env.pop(name, None)
        else:
            env[name] = str(value)
    return env, {k: v for k, v in passed.items() if v is not None}


def _wav_info(path: Path) -> dict:
    with wave.open(str(path), "rb") as stream:
        return {"frames": stream.getnframes(), "sample_rate": stream.getframerate()}


def run_wasm_bin(command, version, out: Path, cases_path: Path, keys, commit) -> int:
    """The released npm package's bin/piper-cli.js on each fixed-ID case.

    Same flags as runtime-parity-deep.yml's WASM dump (the released bin has
    no --sentence-silence and writes no trailing silence for JSONL input).
    """
    fixture = _load_json(cases_path)
    out.mkdir(parents=True, exist_ok=False)
    by_key = {c["key"]: c for c in fixture["cases"]}
    models, rows, code = {}, [], 0
    for key in keys:
        case = by_key[key]
        model = fixture["models"][case["model"]]
        models[case["model"]] = {
            "path": model["model"],
            "sha256": _sha256(REPO_ROOT / model["model"]),
        }
        scales = {**fixture["defaults"]["scales"], **(case.get("scales") or {})}
        entry = {k: v for k, v in case["input"].items() if v is not None}
        wav = out / key / "audio.wav"
        wav.parent.mkdir(parents=True)
        cmd = [
            *command,
            "--model",
            str(REPO_ROOT / model["model"]),
            "--config",
            str(REPO_ROOT / model["config"]),
            "--json-input",
            "--output-file",
            str(wav),
            "--noise-scale",
            str(scales["noise_scale"]),
            "--noise-w",
            str(scales["noise_w"]),
            "--length-scale",
            str(scales["length_scale"]),
        ]
        env, passed = _env(fixture, case)
        start = time.monotonic()
        try:
            done = subprocess.run(
                cmd,
                input=json.dumps(entry) + "\n",
                text=True,
                capture_output=True,
                env=env,
                timeout=180,
                check=False,
            )
            returncode, stderr = done.returncode, done.stderr
        except subprocess.TimeoutExpired as exc:
            returncode, stderr = None, f"timeout after {exc.timeout} s"
        row = {
            "key": key,
            "command": cmd,
            "env": passed,
            "returncode": returncode,
            "seconds": round(time.monotonic() - start, 3),
            "stderr_tail": (stderr or "")[-2000:],
            "timing": None,
        }
        if returncode == 0 and wav.is_file():
            row.update(
                status="ok",
                reason=None,
                wav=f"{key}/audio.wav",
                sha256=_sha256(wav),
                **_wav_info(wav),
            )
        else:
            code = 1
            row.update(status="failed", reason=f"exit {returncode}", wav=None)
        rows.append(row)
    _write_json(
        out / "report.json",
        {
            "schema": "onnx-compat-dump/1",
            "runtime": "wasm",
            "runtime_version": f"piper-plus {version} (npm, bin/piper-cli.js)",
            "ort_version": onnxruntime_node_version(),
            "provider": f"onnxruntime-node {onnxruntime_node_version()}",
            "commit": commit,
            "fixture": str(cases_path.relative_to(REPO_ROOT))
            if cases_path.is_relative_to(REPO_ROOT)
            else str(cases_path),
            "fixture_sha256": _sha256(cases_path),
            "seed": None,
            "seed_note": SEED_NOTE,
            "models": models,
            "cases": rows,
        },
    )
    return code


def run_all(
    installs: dict, reference_python: str, out: Path, cases_path: Path, commit=None
) -> dict:
    """Dump the reference and every installed runtime; return the exit codes."""
    fixture = _load_json(cases_path)
    keys = [c["key"] for c in _released_cases(fixture)]
    if not DRIVER.is_file():
        raise SystemExit(f"{DRIVER.relative_to(REPO_ROOT)} is missing")
    codes = {
        "reference": _driver(
            "python", [reference_python], out / "reference", cases_path, keys, commit
        )
    }
    for runtime in RUNTIMES:
        record = installs["runtimes"].get(runtime) or {}
        if "command" not in record:
            print(
                f"{runtime}: not installed ({record.get('error')}); skipped",
                file=sys.stderr,
            )
            continue
        if runtime == "wasm":
            codes[runtime] = run_wasm_bin(
                record["command"],
                record["version"],
                out / runtime,
                cases_path,
                keys,
                commit,
            )
        else:
            codes[runtime] = _driver(
                runtime,
                record["command"],
                out / runtime,
                cases_path,
                keys,
                commit,
                env=record.get("env"),
            )
    return codes


# --------------------------------------------------------------------------
# Known gaps
# --------------------------------------------------------------------------

_GAP_REQUIRED = {
    "id": str,
    "runtime": str,
    "versions": list,
    "model": str,
    "reason": str,
    "ref": str,
}
_GAP_OPTIONAL = {"scenarios": list, "cases": list}
_GAP_ID = re.compile(r"[a-z0-9][a-z0-9._-]*")


def load_known_gaps(contract: dict) -> list[dict]:
    """``[[released_known_gaps]]`` of the audio parity contract, validated."""
    entries = contract.get("released_known_gaps", [])
    if not isinstance(entries, list):
        raise ValueError("released_known_gaps must be an array of tables")
    seen = set()
    for entry in entries:
        where = f"released_known_gaps {entry.get('id', '?')}"
        unknown = set(entry) - set(_GAP_REQUIRED) - set(_GAP_OPTIONAL)
        if unknown:
            raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
        for name, kind in _GAP_REQUIRED.items():
            value = entry.get(name)
            if not isinstance(value, kind) or not value:
                raise ValueError(f"{where}: {name} must be a non-empty {kind.__name__}")
        for name, kind in _GAP_OPTIONAL.items():
            if name in entry and (not isinstance(entry[name], kind) or not entry[name]):
                raise ValueError(f"{where}: {name} must be a non-empty {kind.__name__}")
        for name in ("versions", *_GAP_OPTIONAL):
            if any(not isinstance(v, str) or not v for v in entry.get(name, [])):
                raise ValueError(
                    f"{where}: every {name} item must be a non-empty string"
                )
        if not _GAP_ID.fullmatch(entry["id"]):
            raise ValueError(f"{where}: id must match {_GAP_ID.pattern}")
        if entry["runtime"] not in RUNTIMES:
            raise ValueError(f"{where}: runtime must be one of {RUNTIMES}")
        if entry["id"] in seen:
            raise ValueError(f"{where}: duplicate id")
        seen.add(entry["id"])
    return entries


def _gap_covers(gap: dict, case: dict) -> bool:
    if "cases" in gap and case["key"] not in gap["cases"]:
        return False
    return not ("scenarios" in gap and case.get("scenario") not in gap["scenarios"])


# --------------------------------------------------------------------------
# Judge
# --------------------------------------------------------------------------


def _audio_parity():
    spec = importlib.util.spec_from_file_location(
        "_audio_parity", REPO_ROOT / "scripts" / "audio_parity.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("_audio_parity", module)
    spec.loader.exec_module(module)
    return module


def load_contract(path: Path = CONTRACT) -> dict:
    return _audio_parity().load_contract(Path(path))


def _load_dump(path: Path):
    report = path / "report.json"
    if not report.is_file():
        return None, "no dump (the runtime did not run)"
    data = _load_json(report)
    if data.get("schema") != "onnx-compat-dump/1":
        return None, f"{report.name} is not onnx-compat-dump/1"
    return data, None


def _compare(ap, contract, model, ref_wav: Path, rel_wav: Path, runtime: str):
    a = ap.snapshot("reference", ref_wav)
    b = ap.snapshot(runtime, rel_wav)
    if "model" in inspect.signature(ap.compare_pair).parameters:
        result = ap.compare_pair(a, b, contract, model=model)
    else:
        result = ap.compare_pair(a, b, contract)
    detail = "; ".join(t.detail for t in result.tiers if not t.passed)
    return result.passed, detail or "; ".join(t.detail for t in result.tiers)


def _last_line(text) -> str:
    """The last error line of stderr (a stack frame says less), else the last line."""
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    errors = [
        line for line in lines if re.search(r"error|fatal|missing|invalid", line, re.I)
    ]
    return (errors or lines or [""])[-1][:300]


def judge(
    *,
    versions,
    installs,
    dumps_dir,
    fixture_path,
    contract,
    commit,
    event,
    fixture_drift=None,
) -> dict:
    fixture = _load_json(fixture_path)
    cases = _released_cases(fixture)
    models = list(dict.fromkeys(c["model"] for c in cases))
    gaps = load_known_gaps(contract)
    ap = _audio_parity()
    dumps_dir = Path(dumps_dir)

    reference, reference_missing = _load_dump(dumps_dir / "reference")
    ref_cases = {c["key"]: c for c in (reference or {}).get("cases", [])}

    cells, rows, runtimes_ran, version_table = [], [], [], {}
    for runtime in RUNTIMES:
        resolved = versions["runtimes"].get(runtime) or {}
        installed = installs["runtimes"].get(runtime) or {}
        version = resolved.get("version")
        artifact = resolved.get("artifact") or {}
        version_table[runtime] = {
            "version": version,
            "registry": resolved.get("registry"),
            "package": resolved.get("package"),
            "source": resolved.get("source"),
            "commit": resolved.get("commit"),
            "registry_digest": next(
                (
                    f"{k}:{artifact[k]}"
                    for k in ("sha256", "sha512", "integrity")
                    if k in artifact
                ),
                None,
            ),
            "artifact_sha256": installed.get("artifact_sha256"),
            "error": resolved.get("error") or installed.get("error"),
        }
        dump, missing = _load_dump(dumps_dir / runtime)
        unverified = None
        if "error" in resolved or not resolved:
            unverified = f"not resolved: {resolved.get('error', 'no record')}"
        elif "error" in installed or not installed:
            unverified = f"not installed: {installed.get('error', 'no record')}"
        elif dump is None:
            unverified = missing
        if unverified:
            for model in models:
                cells.append(
                    {
                        "model": model,
                        "runtime": runtime,
                        "check": CHECK,
                        "status": "unverified",
                        "reason": unverified,
                        "known_gap": None,
                    }
                )
            continue
        version_table[runtime]["runtime_version"] = dump.get("runtime_version")
        runtimes_ran.append(runtime)
        rel_cases = {c["key"]: c for c in dump.get("cases", [])}
        for model in models:
            model_cases = [c for c in cases if c["model"] == model]
            failures, evidence = {}, []
            for case in model_cases:
                key = case["key"]
                ref, rel = ref_cases.get(key), rel_cases.get(key)
                if reference is None:
                    failures[key] = f"reference (current python): {reference_missing}"
                elif ref is None or ref.get("status") != "ok":
                    failures[key] = (
                        "reference (current python) did not synthesize it: "
                        + ((ref or {}).get("reason") or "no result")
                    )
                elif rel is None:
                    failures[key] = "no result"
                elif rel.get("status") != "ok":
                    failures[key] = (
                        f"{rel.get('status')} ({rel.get('reason')}): "
                        f"{_last_line(rel.get('stderr_tail'))}"
                    )
                else:
                    passed, detail = _compare(
                        ap,
                        contract,
                        model,
                        dumps_dir / "reference" / ref["wav"],
                        dumps_dir / runtime / rel["wav"],
                        runtime,
                    )
                    if not passed:
                        failures[key] = detail
                evidence.append(
                    {
                        "key": key,
                        "passed": key not in failures,
                        "detail": failures.get(key),
                    }
                )
            applicable = [
                g
                for g in gaps
                if g["runtime"] == runtime
                and version in g["versions"]
                and fnmatch.fnmatchcase(model, g["model"])
            ]
            by_key = {c["key"]: c for c in model_cases}
            uncovered = {
                k: d
                for k, d in failures.items()
                if not any(_gap_covers(g, by_key[k]) for g in applicable)
            }
            known = None
            if not failures and not applicable:
                status, reason = "pass", None
            elif not failures:
                ids = ", ".join(g["id"] for g in applicable)
                status = "fail"
                reason = (
                    f"unexpected pass: {runtime} {version} now passes; remove "
                    f"[[released_known_gaps]] {ids}"
                )
            elif not uncovered:
                gap = next(
                    g
                    for g in applicable
                    if any(_gap_covers(g, by_key[k]) for k in failures)
                )
                status, reason = "existing-gap", gap["reason"]
                known = {
                    "id": gap["id"],
                    "runtime_version": version,
                    "reason": gap["reason"],
                    "ref": gap["ref"],
                }
            else:
                status = "fail"
                reason = "; ".join(f"{k}: {d}" for k, d in uncovered.items())
            cells.append(
                {
                    "model": model,
                    "runtime": runtime,
                    "check": CHECK,
                    "status": status,
                    "reason": reason,
                    "known_gap": known,
                }
            )
            row = {
                "model": model,
                "runtime": runtime,
                "check": CHECK,
                "result": "pass" if status == "pass" else "fail",
                "detail": reason
                or f"{len(model_cases)} case(s) match the current runtime",
                "evidence": {
                    "runtime_version": version,
                    "registry": resolved.get("registry"),
                    "artifact_sha256": installed.get("artifact_sha256"),
                    "commit": resolved.get("commit"),
                    "cases": evidence,
                },
            }
            if known:
                row["known_gap"] = known
            rows.append(row)

    model_hashes = {}
    for source in [reference] + [_load_dump(dumps_dir / r)[0] for r in runtimes_ran]:
        for key, value in ((source or {}).get("models") or {}).items():
            model_hashes.setdefault(
                key,
                {
                    "path": value.get("path"),
                    "sha256": value.get("sha256"),
                    "revision": None,
                },
            )
    summary = dict.fromkeys(("pass", "fail", "existing-gap", "unverified"), 0)
    for cell in cells:
        summary[cell["status"]] += 1
    exit_code = 1 if summary["fail"] or summary["unverified"] else 0
    ref_name = (
        os.environ.get("GITHUB_HEAD_REF") or os.environ.get("GITHUB_REF_NAME") or "dev"
    )
    results = {
        "schema": "onnx-compat-results/1",
        "producer": PRODUCER,
        "runtimes_ran": runtimes_ran,
        "models": {
            k: {"sha256": v["sha256"], "revision": None}
            for k, v in model_hashes.items()
        },
        "results": rows,
    }
    return {
        "schema": "onnx-released-report/1",
        "producer": PRODUCER,
        "commit": commit,
        "event": event,
        "rerun": f"gh workflow run {WORKFLOW_FILE} --ref {ref_name}",
        "fixture": str(fixture_path),
        "fixture_sha256": _sha256(Path(fixture_path)),
        "fixture_drift": fixture_drift,
        "seed": None,
        "seed_note": SEED_NOTE,
        "quality_approval": False,
        "reference": {
            "runtime": "python",
            "what": "the current Python runtime at this commit",
            "commit": commit,
            "runtime_version": (reference or {}).get("runtime_version"),
            "ort_version": (reference or {}).get("ort_version"),
            "error": reference_missing,
        },
        "versions": version_table,
        "models": model_hashes,
        "case_keys": [c["key"] for c in cases],
        "known_gaps": [g["id"] for g in gaps],
        "cells": cells,
        "summary": summary,
        "exit_code": exit_code,
        "results": results,
    }


def render_markdown(report: dict) -> str:
    lines = [
        "## New exports on the released runtimes",
        "",
        f"commit `{report['commit']}`, event `{report['event']}`. The reference is the "
        "current Python runtime. Listening quality is not judged.",
        "",
        "| runtime | registry | version | installed sha256 |",
        "|---|---|---|---|",
    ]
    for runtime, info in report["versions"].items():
        sha = (info.get("artifact_sha256") or "")[:12] or "-"
        version = info.get("version") or f"unresolved: {info.get('error')}"
        lines.append(
            f"| {runtime} | {info.get('registry') or '-'} | {version} | `{sha}` |"
        )
    lines += [
        "",
        "| model | " + " | ".join(RUNTIMES) + " |",
        "|---|" + "---|" * len(RUNTIMES),
    ]
    status = {(c["model"], c["runtime"]): c["status"] for c in report["cells"]}
    for model in dict.fromkeys(c["model"] for c in report["cells"]):
        cells = [status.get((model, r), "-") for r in RUNTIMES]
        cells = [
            "FAIL" if s == "fail" else "gap" if s == "existing-gap" else s
            for s in cells
        ]
        lines.append(f"| `{model}` | " + " | ".join(cells) + " |")
    notes = [c for c in report["cells"] if c["status"] != "pass"]
    if notes:
        lines += ["", "| model | runtime | status | reason |", "|---|---|---|---|"]
        for c in notes:
            reason = (c["reason"] or "").replace("|", "\\|")[:400]
            lines.append(
                f"| `{c['model']}` | {c['runtime']} | {c['status']} | {reason} |"
            )
    s = report["summary"]
    lines += [
        "",
        f"pass {s['pass']}, fail {s['fail']}, existing gap {s['existing-gap']}, "
        f"unverified {s['unverified']}. Rerun: `{report['rerun']}`.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _parse_runtimes(value):
    names = [v for v in (value or "").split(",") if v] or list(RUNTIMES)
    unknown = set(names) - set(RUNTIMES)
    if unknown:
        raise SystemExit(f"unknown runtimes: {sorted(unknown)}")
    return tuple(names)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="stage", required=True)

    p = sub.add_parser("resolve", help="latest published version of each runtime")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runtimes", help="comma-separated (default: all six)")

    p = sub.add_parser("install", help="download, verify and install each runtime")
    p.add_argument("--versions", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)

    p = sub.add_parser("run", help="dump the reference and every installed runtime")
    p.add_argument("--installs", type=Path, required=True)
    p.add_argument(
        "--reference-python",
        required=True,
        help="python of an environment with the current src/python_run",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cases", type=Path, default=CASES)
    p.add_argument("--commit")

    p = sub.add_parser("judge", help="cells, results and report")
    p.add_argument("--versions", type=Path, required=True)
    p.add_argument("--installs", type=Path, required=True)
    p.add_argument("--dumps", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--markdown", type=Path)
    p.add_argument("--cases", type=Path, default=CASES)
    p.add_argument("--contract", type=Path, default=CONTRACT)
    p.add_argument("--commit", default=os.environ.get("GITHUB_SHA"))
    p.add_argument("--event", default=os.environ.get("GITHUB_EVENT_NAME", "local"))
    p.add_argument(
        "--fixture-drift",
        type=Path,
        help="file listing the fixture files the HEAD exporter rewrote",
    )
    return parser


def main(argv=None, *, fetch_json=http_json) -> int:
    args = build_parser().parse_args(argv)
    if args.stage == "resolve":
        doc = resolve_all(_parse_runtimes(args.runtimes), fetch_json=fetch_json)
        _write_json(args.out, doc)
        for runtime, record in doc["runtimes"].items():
            print(f"{runtime}: {record.get('version') or 'ERROR ' + record['error']}")
        return 0
    if args.stage == "install":
        doc = install_all(_load_json(args.versions), args.dest)
        _write_json(args.out, doc)
        for runtime, record in doc["runtimes"].items():
            print(
                f"{runtime}: {shlex.join(record['command']) if 'command' in record else 'ERROR ' + record['error']}"
            )
        return 0
    if args.stage == "run":
        codes = run_all(
            _load_json(args.installs),
            args.reference_python,
            args.out,
            args.cases,
            args.commit,
        )
        print(json.dumps(codes))
        return 0
    drift = None
    if args.fixture_drift and args.fixture_drift.is_file():
        drift = [
            line
            for line in args.fixture_drift.read_text(encoding="utf-8").splitlines()
            if line
        ]
    report = judge(
        versions=_load_json(args.versions),
        installs=_load_json(args.installs),
        dumps_dir=args.dumps,
        fixture_path=args.cases,
        contract=load_contract(args.contract),
        commit=args.commit,
        event=args.event,
        fixture_drift=drift,
    )
    _write_json(args.results, report["results"])
    _write_json(args.report, report)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(report), encoding="utf-8")
    print(render_markdown(report))
    return report["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
