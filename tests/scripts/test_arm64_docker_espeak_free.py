"""The ARM64 Docker build must not install eSpeak, and its TTS test must not hide failures.

The root Dockerfile used to install ``libespeak-ng-dev`` and probe the old
piper-phonemize build tree, although piper-plus no longer needs either. Its
multilingual test downloaded rhasspy models from a URL that returned 404; curl
saved the "Not Found" body, synthesis failed, and ``|| touch`` turned the
failure into an empty WAV that passed (Issue #993).
"""

import re
import struct
import subprocess
import sys
import wave
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = ROOT / "Dockerfile"
WORKFLOW = ROOT / ".github/workflows/test-arm64-multilingual.yml"
BUILD_CHECK = ROOT / "test/test_arm64_multilingual.sh"
WAV_CHECKER = ROOT / "scripts/check_wav_outputs.py"
MODEL = "test/models/multilingual-test-medium.onnx"
LEGACY = re.compile(r"espeak|piper[-_]phonemize", re.I)


def dockerfile_lines():
    return [
        line
        for line in DOCKERFILE.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    ]


def workflow():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def steps():
    return [s for job in workflow()["jobs"].values() for s in job.get("steps", [])]


def runs():
    return [s.get("run", "") for s in steps()]


def synthesis_runs():
    return [run for run in runs() if "--output_file" in run]


# ---------------------------------------------------------------- Dockerfile


def test_dockerfile_does_not_install_or_probe_legacy_phonemizers():
    violations = [
        line.strip()
        for line in dockerfile_lines()
        if LEGACY.search(line) and "check_no_espeak_artifacts.py" not in line
    ]
    assert not violations, "\n".join(violations)


def test_dockerfile_rejects_legacy_files_in_the_installed_package():
    checks = [
        line
        for line in dockerfile_lines()
        if "check_no_espeak_artifacts.py" in line and "/build/install" in line
    ]
    assert checks, "the builder must run the artifact checker on /build/install"
    assert not any("||" in line for line in checks)


def test_dockerfile_inspects_the_binary_cmake_installs():
    # CMake emits `piper-plus` (OUTPUT_NAME); `bin/piper` does not exist.
    text = "\n".join(dockerfile_lines())
    assert not re.search(r"bin/piper(?![-\w])", text)
    assert not re.search(r"build/piper(?![-\w])", text)


# ---------------------------------------------------------------- workflow


def test_workflow_does_not_use_upstream_rhasspy_models():
    assert "rhasspy" not in WORKFLOW.read_text(encoding="utf-8")


def test_every_curl_fails_on_http_errors():
    for run in runs():
        for line in run.splitlines():
            if re.search(r"\bcurl\b", line):
                assert re.search(r"(?<!\w)(-f|-\w*f\w*|--fail)(?!\w)", line), line


def test_synthesis_uses_the_repository_multilingual_model():
    synth = synthesis_runs()
    assert synth, "no step synthesizes audio"
    joined = "\n".join(synth)
    assert "multilingual-test-medium.onnx" in joined
    languages = set(re.findall(r"\bsynth (ja|en|zh|es|fr|pt)\b", joined))
    assert len(languages) >= 2, languages


@pytest.mark.parametrize("pattern", [r"\|\|", r"\btouch\b"])
def test_synthesis_failures_are_not_swallowed(pattern):
    for run in synthesis_runs():
        for line in run.splitlines():
            assert not re.search(pattern, line), line


def test_synthesis_runs_in_strict_shell():
    for run in synthesis_runs():
        assert "pipefail" in run and "-e" in run


def test_synthesized_wavs_are_validated_after_synthesis():
    all_runs = runs()
    synth_index = next(i for i, run in enumerate(all_runs) if "--output_file" in run)
    checks = [
        i
        for i, run in enumerate(all_runs)
        if "scripts/check_wav_outputs.py" in run and ".wav" in run
    ]
    assert checks and checks[-1] >= synth_index


def test_workflow_trigger_covers_its_checkers():
    on = workflow().get("on", workflow().get(True))
    paths = on["pull_request"]["paths"]
    for path in (
        "scripts/check_wav_outputs.py",
        "scripts/check_arm64_runtime.py",
        "scripts/check_no_espeak_artifacts.py",
    ):
        assert path in paths


def test_build_verification_fails_when_the_binary_cannot_start():
    text = BUILD_CHECK.read_text(encoding="utf-8")
    assert "expected in QEMU" not in text
    help_block = text.split("--help", 1)[1].split("fi", 1)[0]
    assert "exit 1" in help_block


# ---------------------------------------------------------------- WAV checker


def run_checker(*paths):
    return subprocess.run(
        [sys.executable, str(WAV_CHECKER), *map(str, paths)],
        capture_output=True,
        text=True,
        check=False,
    )


def write_wav(path, samples, rate=22050):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def test_checker_accepts_nonempty_audio(tmp_path):
    good = tmp_path / "ja.wav"
    write_wav(good, [0, 1200, -1200, 300] * 2000)
    result = run_checker(good)
    assert result.returncode == 0, result.stderr
    assert "ja.wav" in result.stdout


@pytest.mark.parametrize(
    "name, content",
    [
        ("empty.wav", b""),
        ("not_found.wav", b"Not Found"),
        ("header_only.wav", None),
        ("silent.wav", "silent"),
        # One loud sample in silence is not speech (#1060).
        ("one_sample.wav", [32767] + [0] * 7999),
        # Neither is 1-LSB noise, nonzero in every sample.
        ("lsb_noise.wav", [1, -1] * 4000),
    ],
)
def test_checker_rejects_broken_audio(tmp_path, name, content):
    good = tmp_path / "good.wav"
    write_wav(good, [0, 1200, -1200, 300] * 2000)
    bad = tmp_path / name
    if content is None:
        write_wav(bad, [])
    elif content == "silent":
        write_wav(bad, [0] * 8000)
    elif isinstance(content, list):
        write_wav(bad, content)
    else:
        bad.write_bytes(content)
    result = run_checker(good, bad)
    assert result.returncode == 1
    assert name in result.stderr


def test_checker_rejects_missing_file(tmp_path):
    result = run_checker(tmp_path / "missing.wav")
    assert result.returncode == 1
    assert "missing.wav" in result.stderr


def test_checker_requires_a_path():
    assert run_checker().returncode != 0


def test_checker_help_states_the_audible_threshold():
    """--help must give the rule check_wav applies, not "one nonzero sample"."""
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import check_arm64_runtime as runtime
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    result = subprocess.run(
        [sys.executable, str(WAV_CHECKER), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    text = " ".join(result.stdout.split())
    assert "nonzero sample" not in text
    assert f"|s| >= {runtime.AUDIBLE_LEVEL}" in text
    assert f"{runtime.MIN_AUDIBLE_FRACTION:.0%}" in text


def test_checker_min_seconds_rejects_short_audio(tmp_path):
    """--min-seconds keeps the ARMv7 smoke test's "longer than 1 s" check."""
    short = tmp_path / "short.wav"
    write_wav(short, [0, 1200, -1200, 300] * 2000)  # 8000 frames, 0.36 s
    assert run_checker(short).returncode == 0
    result = subprocess.run(
        [sys.executable, str(WAV_CHECKER), "--min-seconds", "1", str(short)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "short.wav" in result.stderr
    assert "1" in result.stderr
