"""Reject the x64 SDK that previously reached the ARMv7 linker."""

import hashlib
import io
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]


def check_sdk(tmp_path, header):
    sdk = tmp_path / "sdk"
    library = sdk / "lib/libonnxruntime.so"
    library.parent.mkdir(parents=True)
    if header is not None:
        library.write_bytes(header)
    runner = tmp_path / "check.cmake"
    runner.write_text(
        f'include("{(ROOT / "cmake/OnnxRuntimeArmv7.cmake").as_posix()}")\n'
        f'piper_check_linux_armv7_ort("{sdk.as_posix()}")\n',
        encoding="utf-8",
    )
    return subprocess.run(
        ["cmake", "-P", str(runner)],
        capture_output=True,
        encoding="utf-8",
        check=False,
    )


def elf_header(bits=1, machine=40, endian=1):
    data = bytearray(20)
    data[:7] = b"\x7fELF" + bytes([bits, endian, 1])
    data[18:20] = machine.to_bytes(2, "little" if endian == 1 else "big")
    return data


@pytest.mark.parametrize("endian", [1, 2])
def test_arm32_sdk_is_accepted(tmp_path, endian):
    result = check_sdk(tmp_path, elf_header(endian=endian))
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "header",
    [None, b"", b"not an ELF library", elf_header(2, 62), elf_header(1, 3)],
)
def test_missing_or_wrong_architecture_sdk_is_rejected(tmp_path, header):
    result = check_sdk(tmp_path, header)
    assert result.returncode != 0
    assert "ARMv7" in result.stderr


def test_cmake_checks_armv7_before_prebuilt_download():
    text = (ROOT / "cmake/OnnxRuntime.cmake").read_text(encoding="utf-8")
    assert text.index("piper_check_linux_armv7_ort") < text.index("ExternalProject_Add")
    assert 'CMAKE_SYSTEM_NAME STREQUAL "Linux"' in text


def test_armv7_release_build_uses_source_sdk_and_real_runtime():
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/build-linux-armv7.yml").read_text(encoding="utf-8")
    )
    steps = workflow["jobs"]["build"]["steps"]
    source = next(
        s for s in steps if s.get("name") == "Build pinned ARMv7 ONNX Runtime"
    )
    assert "scripts/build_ort_armv7.sh" in source["run"]
    native = next(s for s in steps if s.get("name") == "Build in Docker")["run"]
    assert "bash -euo pipefail" in native
    assert "-DONNXRUNTIME_DIR=/workspace/ort-armv7" in native
    assert "cmake --install build" in native
    assert "piper-plus --version" in native
    assert "--output_file" in native
    assert native.index("--output_file") < native.index("tar czf")
    caller = yaml.safe_load(
        (ROOT / ".github/workflows/dev-build-all.yml").read_text(encoding="utf-8")
    )["jobs"]["build_linux_armv7"]
    assert caller["uses"] == "./.github/workflows/build-linux-armv7.yml"
    save = next(
        s for s in steps if s.get("uses", "").startswith("actions/cache/save@")
    )
    restore = next(s for s in steps if s.get("id") == "sdk-cache")
    assert restore["uses"].startswith("actions/cache/restore@")
    # Saved on dev only; PRs restore the dev entry (Issue #1099).
    assert "github.ref == 'refs/heads/dev'" in save["if"]
    assert save["uses"].split("@", 1)[1] == restore["uses"].split("@", 1)[1]
    assert save["with"] == restore["with"]
    fetch = next(s for s in steps if s.get("name") == "Fetch pinned synthesis model")
    assert steps.index(source) < steps.index(save) < steps.index(fetch)


def test_armv7_source_build_is_pinned_and_cross_compiles():
    script = (ROOT / "scripts/build_ort_armv7.sh").read_text(encoding="utf-8")
    assert "c4fb724e810bb496165b9015c77f402727392933" in script
    assert "--arm" in script
    assert "--build_shared_lib" in script
    assert "CMAKE_TOOLCHAIN_FILE=" in script
    assert "--skip_tests" in script
    assert "ThirdPartyNotices.txt" in script
    toolchain = (ROOT / "cmake/linux-armv7-toolchain.cmake").read_text(encoding="utf-8")
    assert "arm-linux-gnueabihf-gcc" in toolchain
    assert "arm-linux-gnueabihf-g++" in toolchain
    assert "-mfpu=neon" in toolchain


def test_armv7_regression_tests_are_required_on_every_pr():
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    )
    steps = workflow["jobs"]["release-contract"]["steps"]
    assert any("test_armv7_release.py" in s.get("run", "") for s in steps)


def test_eigen_uses_verified_upstream_dependency_commit():
    script = (ROOT / "scripts/build_ort_armv7.sh").read_text(encoding="utf-8")
    assert "--use_preinstalled_eigen" in script
    assert "--eigen_path" in script
    assert "$work/cmake/deps.txt" in script
    assert 'git -C "$work/eigen" fetch --depth 1 origin "$eigen_commit"' in script
    assert 'test "$(git -C "$work/eigen" rev-parse HEAD)" = "$eigen_commit"' in script


def test_armv7_fallback_is_pr_only_and_verifies_first_party_assets():
    script = (ROOT / "scripts/build_ort_armv7.sh").read_text(encoding="utf-8")
    workflow = (ROOT / ".github/workflows/build-linux-armv7.yml").read_text(
        encoding="utf-8"
    )
    assert "PIPER_PLUS_ARMV7_RELEASE_FALLBACK" in script
    assert "https://api.github.com/repos/microsoft/onnxruntime/commits/$commit" in script
    assert "404|410" in script
    assert "f042c01dfa5d46521d9fca2aafdb8b9fa7a1accd78b3358b952283adc5760c26" in script
    assert "f13c3170021f582a8345cdfe2969a8e10587ec4a53c088dd80f0a8d447a08aa4" in script
    assert "https://github.com/ayutaz/piper-plus/.github/workflows/cosign-release-artifacts.yml@refs/tags/v2.1.0" in script
    assert "https://token.actions.githubusercontent.com" in script
    assert "https://rekor.sigstore.dev" in script
    assert "--certificate-github-workflow-sha 8b0a1c0b07a42730ddc6a08f8b73cd9f51b1a3b8" in script
    assert "microsoft.ml.onnxruntime.1.20.0.nupkg" in script
    assert "f12216976b3762ddb49c98c18ed7447553684465a6cef9e02d115707dcaa0daa6c226c7692071e44466a29211c9404e4388996f441cb357d26064cc6cb304321" in script
    assert "unzip -p \"$nupkg\" '*.nuspec'" in script
    assert "commit=\"c4fb724e810bb496165b9015c77f402727392933\"" in script
    assert "build/native/include/*.h" in script
    assert "LICENSE ThirdPartyNotices.txt" in script
    assert "piper-plus/bin/piper-plus" not in script
    assert "github.event_name == 'pull_request' && '1' || '0'" in workflow
    assert "sigstore/cosign-installer@v3.10.1" in workflow
    assert "steps.build-sdk.outputs.used_fallback != 'true'" in workflow


def test_model_fetch_uses_published_config_and_verifies_bytes(tmp_path, monkeypatch):
    """Execute the CI downloader against the published model file layout."""
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/build-linux-armv7.yml").read_text(encoding="utf-8")
    )
    code = next(
        s["run"]
        for s in workflow["jobs"]["build"]["steps"]
        if s.get("name") == "Fetch pinned synthesis model"
    )
    payloads = {"voice.onnx": b"onnx model", "config.json": b'{"sample_rate":22050}'}
    manifest = tmp_path / "src/wasm/openjtalk-web/test/browser/models.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            [
                {
                    "key": "tsukuyomi",
                    "repo": "test/voice",
                    "revision": "pinned-commit",
                    "onnx": "voice.onnx",
                    "onnxSha256": hashlib.sha256(payloads["voice.onnx"]).hexdigest(),
                    "configSha256": hashlib.sha256(payloads["config.json"]).hexdigest(),
                }
            ]
        ),
        encoding="utf-8",
    )
    requests = []

    def fetch(url, timeout):
        requests.append(url)
        base = "https://huggingface.co/test/voice/resolve/pinned-commit/"
        assert url.startswith(base)
        return io.BytesIO(payloads[url.removeprefix(base)])

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("urllib.request.urlopen", fetch)
    exec(compile(code, "ARMv7 model fetch", "exec"), {})
    assert len(requests) == 2
    assert (tmp_path / "armv7-smoke/model.onnx").read_bytes() == payloads["voice.onnx"]
    assert (tmp_path / "armv7-smoke/model.onnx.json").read_bytes() == payloads[
        "config.json"
    ]
    payloads["config.json"] = b"tampered config"
    with pytest.raises(AssertionError):
        exec(compile(code, "ARMv7 model fetch", "exec"), {})


def _run_commit_check(tmp_path, status, token):
    """Run the real confirm_pinned_commit_unavailable() against a fake curl."""
    script = ROOT / "scripts/build_ort_armv7.sh"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    args_log = tmp_path / "curl-args"
    fake_curl = bin_dir / "curl"
    body = '{"message": "Not Found"}' if status in (404, 410) else '{"message": "rate limit"}'
    fake_curl.write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "$@" > "{args_log.as_posix()}"\n'
        'out=""; prev=""\n'
        'for a in "$@"; do [ "$prev" = "--output" ] && out="$a"; prev="$a"; done\n'
        f"printf '%s' '{body}' > \"$out\"\n"
        f"printf '{status}'\n",
        encoding="utf-8",
    )
    fake_curl.chmod(0o755)
    posix_bin = bin_dir.as_posix()
    bash = shutil.which("bash")
    if os.name == "nt":
        # Same Git Bash convention as test_release_publish_enforcement.py.
        bash = "C:/Program Files/Git/bin/bash.exe"
        posix_bin = "/" + posix_bin[0].lower() + posix_bin[2:]
    assert bash and Path(bash).is_file(), "Bash is required for this test"
    env = dict(os.environ)
    env.pop("GITHUB_TOKEN", None)
    env["PATH"] = posix_bin + os.pathsep + env["PATH"]
    if token is not None:
        env["GITHUB_TOKEN"] = token
    runner = (
        "set -euo pipefail\n"
        f"work={tmp_path.as_posix()}\n"
        "commit=c4fb724e810bb496165b9015c77f402727392933\n"
        f"eval \"$(sed -n '/^confirm_pinned_commit_unavailable()/,/^}}/p' '{script.as_posix()}')\"\n"
        "confirm_pinned_commit_unavailable\n"
    )
    result = subprocess.run(
        [bash, "-c", f'export PATH="{posix_bin}:$PATH"\n' + runner], env=env, capture_output=True, encoding="utf-8", check=False
    )
    args = args_log.read_text(encoding="utf-8").splitlines() if args_log.exists() else []
    return result, args


def test_commit_check_authenticates_with_github_token(tmp_path):
    # Unauthenticated API calls from shared Actions runners hit the rate limit
    # (HTTP 403) before the real 404 can be observed (PR #992 run 47735717569).
    result, args = _run_commit_check(tmp_path, 404, "test-token")
    assert result.returncode == 0, result.stderr
    assert "Authorization: Bearer test-token" in args


def test_commit_check_without_token_sends_no_authorization_header(tmp_path):
    result, args = _run_commit_check(tmp_path, 404, None)
    assert result.returncode == 0, result.stderr
    assert not any(a.startswith("Authorization:") for a in args)


@pytest.mark.parametrize("status", [200, 401, 403, 429, 500])
def test_commit_check_still_refuses_fallback_for_non_404(tmp_path, status):
    result, _ = _run_commit_check(tmp_path, status, "test-token")
    assert result.returncode != 0
    assert f"returned HTTP {status}; refusing fallback" in result.stderr


def test_armv7_workflow_passes_read_only_token_to_commit_check():
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/build-linux-armv7.yml").read_text(encoding="utf-8")
    )
    steps = [s for job in workflow["jobs"].values() for s in job.get("steps", [])]
    build = next(s for s in steps if s.get("id") == "build-sdk")
    assert build["env"]["GITHUB_TOKEN"] == "${{ github.token }}"


def test_armv7_waveform_uses_the_shared_audible_check():
    """The smoke WAV passes the ARM64 rule, not ``any(samples)`` (#1060)."""
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/build-linux-armv7.yml").read_text(encoding="utf-8")
    )
    steps = workflow["jobs"]["build"]["steps"]
    verify = next(
        s for s in steps if s.get("name") == "Verify actual synthesized waveform"
    )
    run = " ".join(verify["run"].split())
    assert "any(samples)" not in run
    assert "python3 scripts/check_wav_outputs.py" in run
    assert "--min-seconds 1" in run
    assert "armv7-smoke/output.wav" in run
    assert steps.index(next(s for s in steps if s.get("name") == "Build in Docker")) < steps.index(verify)
    # True is the YAML 1.1 reading of the ``on:`` key.
    paths = workflow[True]["pull_request"]["paths"]
    assert "scripts/check_wav_outputs.py" in paths
    assert "scripts/check_arm64_runtime.py" in paths
