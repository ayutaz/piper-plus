"""scripts/prefetch_cmake_deps.py and the CMake / workflow side that reads it.

CI fetches the archives the CMake build downloads ahead of time, with retries,
and hands the directory to CMake as PIPER_DOWNLOAD_CACHE_DIR
(cmake/DownloadCache.cmake), which copies each archive into its download
directory so the download step finds it, checks the hash and skips the
network. These tests pin that the script fetches exactly what CMake would
(same file names, URLs and hashes), that its retry policy holds, and that the
C++ workflows wire it in together with the cached ORT.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import re
import shutil
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "prefetch_cmake_deps.py"
WORKFLOWS = ROOT / ".github" / "workflows"

_spec = importlib.util.spec_from_file_location("prefetch_cmake_deps", SCRIPT)
assert _spec and _spec.loader
prefetch = importlib.util.module_from_spec(_spec)
sys.modules["prefetch_cmake_deps"] = prefetch
_spec.loader.exec_module(prefetch)


def _expand_cmake(text: str) -> str:
    """Substitute ${VAR} with the values of plain set(VAR "value") lines."""
    values = dict(re.findall(r'set\(\s*(\w+)\s+"([^"]*)"\s*\)', text))

    def expand(s: str) -> str:
        for _ in range(4):
            s = re.sub(r"\$\{(\w+)\}", lambda m: values.get(m.group(1), m.group(0)), s)
        return s

    values = {name: expand(value) for name, value in values.items()}
    return expand(text)


# -- The pins match what CMake downloads --------------------------------------


@pytest.mark.parametrize("name", sorted(prefetch.DEPS))
def test_pins_match_the_cmake_file(name):
    dep = prefetch.DEPS[name]
    text = _expand_cmake((ROOT / dep.cmake_file).read_text(encoding="utf-8"))
    assert dep.digest in text, f"{dep.cmake_file}: {dep.algorithm} of {dep.file_name}"
    for url in dep.urls:
        assert url in text, f"{dep.cmake_file} does not download {url}"
    assert dep.file_name in _cache_lookups(text), (
        f"{dep.cmake_file} never reads {dep.file_name} from PIPER_DOWNLOAD_CACHE_DIR"
    )


def test_every_cmake_cache_lookup_has_a_pin():
    """A new piper_seed_download() / piper_local_download_url() needs a DEPS
    entry, or CI never fetches it ahead and the lookup is dead."""
    known = {dep.file_name for dep in prefetch.DEPS.values()}
    looked_up = set()
    for path in sorted((ROOT / "cmake").glob("*.cmake")):
        looked_up |= _cache_lookups(_expand_cmake(path.read_text(encoding="utf-8")))
    assert looked_up == known


def _ep_blocks(text: str) -> list[str]:
    """ExternalProject_Add / FetchContent_Declare calls, up to the closing paren."""
    blocks = []
    for match in re.finditer(r"(?:ExternalProject_Add|FetchContent_Declare)\(", text):
        depth, i = 1, match.end()
        while depth:
            depth += {"(": 1, ")": -1}.get(text[i], 0)
            i += 1
        blocks.append(text[match.start() : i])
    return blocks


def test_seeded_files_land_where_the_download_step_looks():
    """piper_seed_download(<dir> <name>) only helps when <dir>/<name> is the
    download step's own file: <PREFIX>/src (the default DOWNLOAD_DIR) or an
    explicit DOWNLOAD_DIR, and a DOWNLOAD_NAME (or URL basename) of <name>.
    The step checks URL_HASH, so every seeded download needs one."""
    for path in sorted((ROOT / "cmake").glob("*.cmake")):
        text = _expand_cmake(path.read_text(encoding="utf-8"))
        seeds = re.findall(r'piper_seed_download\(\s*"([^"]+)"\s+"([^"]+)"\s*\)', text)
        blocks = _ep_blocks(text)
        for directory, name in seeds:
            hits = []
            for block in blocks:
                prefix = re.search(r'PREFIX\s+"([^"]+)"', block)
                download_dir = re.search(r'DOWNLOAD_DIR\s+"([^"]+)"', block)
                where = download_dir.group(1) if download_dir else (
                    f"{prefix.group(1)}/src" if prefix else None
                )
                named = re.search(r'DOWNLOAD_NAME\s+"([^"]+)"', block)
                if where == directory and named and named.group(1) == name:
                    hits.append(block)
            assert len(hits) == 1, f"{path.name}: no download step reads {directory}/{name}"
            assert "URL_HASH" in hits[0], f"{path.name}: {name} has no URL_HASH"


def _cache_lookups(text: str) -> set[str]:
    return set(
        re.findall(
            r'piper_(?:seed_download\(\s*"[^"]+"|local_download_url\(\s*\w+)\s+"([^"]+)"',
            text,
        )
    )


def test_windows_ort_download_reads_the_cache_and_retries():
    text = (ROOT / "cmake/find_onnxruntime_windows.cmake").read_text(encoding="utf-8")
    assert "piper_local_download_url(PIPER_LOCAL_ORT_NUGET_URL" in text
    assert "foreach(_ort_round 1 2 3)" in text
    assert 'file(SHA512 "${ONNXRUNTIME_ZIP}.part" _ort_sha512)' in text


def test_external_project_has_no_download_tries_option():
    """ExternalProject_Add has no DOWNLOAD_TRIES keyword: it was appended to
    TLS_VERIFY ("ON;DOWNLOAD_TRIES;3"), which is not a true value."""
    for path in (ROOT / "cmake").glob("*.cmake"):
        code = "\n".join(
            line.split("#", 1)[0] for line in path.read_text(encoding="utf-8").splitlines()
        )
        assert "DOWNLOAD_TRIES" not in code, path.name


def test_googletest_download_is_hash_checked():
    text = (ROOT / "cmake/Testing.cmake").read_text(encoding="utf-8")
    assert f"URL_HASH SHA256={prefetch.DEPS['googletest'].digest}" in text


@pytest.mark.skipif(shutil.which("cmake") is None, reason="cmake not installed")
def test_cache_helpers_seed_and_resolve(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "present.zip").write_bytes(b"pinned")
    (tmp_path / "keep").mkdir()
    (tmp_path / "keep" / "present.zip").write_bytes(b"already there")
    script = tmp_path / "probe.cmake"
    script.write_text(
        f'include("{(ROOT / "cmake/DownloadCache.cmake").as_posix()}")\n'
        f'set(PIPER_DOWNLOAD_CACHE_DIR "{cache.as_posix()}")\n'
        f'piper_seed_download("{(tmp_path / "dl").as_posix()}" "present.zip")\n'
        f'piper_seed_download("{(tmp_path / "dl").as_posix()}" "absent.zip")\n'
        f'piper_seed_download("{(tmp_path / "keep").as_posix()}" "present.zip")\n'
        'piper_local_download_url(hit "present.zip")\n'
        'piper_local_download_url(miss "absent.zip")\n'
        'message("hit=[${hit}] miss=[${miss}]")\n',
        encoding="utf-8",
    )
    result = subprocess.run(
        ["cmake", "-P", str(script)], capture_output=True, text=True, check=True
    )
    assert (tmp_path / "dl" / "present.zip").read_bytes() == b"pinned"
    assert not (tmp_path / "dl" / "absent.zip").exists()
    assert (tmp_path / "keep" / "present.zip").read_bytes() == b"already there"
    hit = re.search(r"hit=\[(.*?)\] miss=\[(.*?)\]", result.stderr)
    assert hit, result.stderr
    assert hit.group(1).startswith("file://")
    assert hit.group(1).endswith("/present.zip")
    assert hit.group(2) == ""


# -- Retry policy ---------------------------------------------------------------


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _http_error(code):
    return urllib.error.HTTPError("https://x.example/a", code, "err", {}, None)


def _dep(body=b"archive", urls=("https://a.example/f.zip", "https://b.example/f.zip")):
    return prefetch.Dep("f.zip", urls, "sha256", hashlib.sha256(body).hexdigest(), "x")


def _serve(monkeypatch, outcomes):
    """outcomes: {url: [bytes | exception, ...]} popped per call."""
    calls = []

    def urlopen(url, timeout):
        calls.append(url)
        outcome = outcomes[url].pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return _Response(outcome)

    monkeypatch.setattr(prefetch.urllib.request, "urlopen", urlopen)
    return calls


def test_falls_back_to_the_second_url_in_the_same_round(tmp_path, monkeypatch):
    dep = _dep()
    a, b = dep.urls
    calls = _serve(monkeypatch, {a: [urllib.error.URLError("reset")], b: [b"archive"]})
    sleeps = []
    path = prefetch.fetch(dep, tmp_path, sleep=sleeps.append, log=lambda _: None)
    assert path.read_bytes() == b"archive"
    assert calls == [a, b] and sleeps == []


def test_retries_transient_errors_with_exponential_backoff(tmp_path, monkeypatch):
    dep = _dep(urls=("https://a.example/f.zip",))
    (url,) = dep.urls
    calls = _serve(
        monkeypatch,
        {url: [_http_error(503), _http_error(429), TimeoutError(), b"archive"]},
    )
    sleeps = []
    prefetch.fetch(dep, tmp_path, sleep=sleeps.append, log=lambda _: None)
    assert len(calls) == 4
    assert sleeps == [5, 10, 20]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["f.zip"]


def test_final_http_status_and_hash_mismatch_are_not_retried(tmp_path, monkeypatch):
    dep = _dep()
    a, b = dep.urls
    calls = _serve(monkeypatch, {a: [_http_error(404)], b: [b"tampered"]})
    sleeps = []
    with pytest.raises(RuntimeError, match="every download failed") as raised:
        prefetch.fetch(dep, tmp_path, sleep=sleeps.append, log=lambda _: None)
    assert "HTTP 404" in str(raised.value) and "sha256 mismatch" in str(raised.value)
    assert calls == [a, b] and sleeps == []
    assert list(tmp_path.iterdir()) == []


def test_gives_up_after_the_last_round(tmp_path, monkeypatch):
    dep = _dep(urls=("https://a.example/f.zip",))
    (url,) = dep.urls
    calls = _serve(monkeypatch, {url: [_http_error(502)] * prefetch.ATTEMPTS})
    sleeps = []
    with pytest.raises(RuntimeError):
        prefetch.fetch(dep, tmp_path, sleep=sleeps.append, log=lambda _: None)
    assert len(calls) == prefetch.ATTEMPTS == 5
    assert sleeps == [5, 10, 20, 40]
    assert list(tmp_path.iterdir()) == []


def test_a_verified_copy_is_not_fetched_again(tmp_path, monkeypatch):
    dep = _dep()
    (tmp_path / dep.file_name).write_bytes(b"archive")
    calls = _serve(monkeypatch, {})
    prefetch.fetch(dep, tmp_path, log=lambda _: None)
    assert calls == []


def test_best_effort_exits_zero_and_strict_exits_one(tmp_path, monkeypatch, capsys):
    def broken(dep, dest):
        raise RuntimeError(f"{dep.file_name}: every download failed")

    monkeypatch.setattr(prefetch, "fetch", broken)
    assert prefetch.main([str(tmp_path), "--best-effort"]) == 0
    assert "::warning::" in capsys.readouterr().err
    assert prefetch.main([str(tmp_path)]) == 1


def test_onnxruntime_is_opt_in(tmp_path, monkeypatch):
    fetched = []
    monkeypatch.setattr(prefetch, "fetch", lambda dep, dest: fetched.append(dep.file_name))
    prefetch.main([str(tmp_path)])
    assert not any("onnxruntime" in name for name in fetched)
    fetched.clear()
    prefetch.main([str(tmp_path), "--with-onnxruntime"])
    assert "microsoft.ml.onnxruntime.1.20.0.nupkg" in fetched


# -- Workflow wiring ------------------------------------------------------------


def _steps(workflow: str, job: str) -> list[dict]:
    data = yaml.safe_load((WORKFLOWS / workflow).read_text(encoding="utf-8"))
    return data["jobs"][job]["steps"]


@pytest.mark.parametrize(
    ("workflow", "job"), [("build-piper.yml", "build"), ("_build-test-cpp.yml", "build-and-test")]
)
def test_cpp_workflows_prefetch_and_pass_the_cached_ort(workflow, job):
    steps = _steps(workflow, job)
    names = [s.get("name", "") for s in steps]
    prefetch_at = names.index("Prefetch CMake dependencies")
    run = steps[prefetch_at]["run"]
    assert "scripts/prefetch_cmake_deps.py --best-effort" in run
    assert '"$RUNNER_TEMP/cmake-deps"' in run

    configure = "\n".join(
        str(s.get("run", "")) for s in steps if "cmake .." in str(s.get("run", "")) or "cmake -B build" in str(s.get("run", ""))
    )
    assert "PIPER_DOWNLOAD_CACHE_DIR=" in configure
    assert "-DONNXRUNTIME_DIR=$ORT_DIR" in configure
    ort_steps = [i for i, s in enumerate(steps) if "ort-cache" in str(s.get("uses", ""))]
    assert ort_steps and max(ort_steps) < prefetch_at
    # The ORT dir handed to CMake is the ort-cache output, not /usr/local.
    envs = [s.get("env", {}).get("ORT_DIR", "") for s in steps]
    assert any("steps.ort-linux.outputs.dir || steps.ort-macos.outputs.dir" in e for e in envs)


def test_build_test_cpp_no_longer_downloads_ort_on_unix():
    text = (WORKFLOWS / "_build-test-cpp.yml").read_text(encoding="utf-8")
    assert "install_onnxruntime_nuget.sh" not in text
