"""Native C++ CI and packages must not require or ship legacy eSpeak assets."""
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = [
    "_build-test-cpp.yml",
    "build-piper.yml",
    "build-linux-armv7.yml",
    "test-multilingual-tts.yml",
]
LEGACY = re.compile(
    r"espeak[-_]ng|libespeak|ESPEAK_(?:NG_DATA|DATA_PATH)|piper_phonemize_external",
    re.I,
)


def steps(path):
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [step for job in document["jobs"].values() for step in job.get("steps", [])]


@pytest.mark.parametrize("workflow", WORKFLOWS)
def test_native_workflows_do_not_acquire_or_copy_legacy_assets(workflow):
    path = ROOT / ".github/workflows" / workflow
    violations = []
    for step in steps(path):
        for line in step.get("run", "").splitlines():
            if line.lstrip().startswith("#"):
                continue
            # The explicit negative artifact check must be allowed.
            if line.strip().startswith("python") and "check_no_espeak_artifacts.py" in line:
                continue
            if LEGACY.search(line):
                violations.append(line.strip())
    assert not violations, "\n".join(violations)


def test_arm64_checks_native_package_for_legacy_dependencies():
    path = ROOT / ".github/workflows/test-arm64-multilingual.yml"
    check = next(
        step for step in steps(path) if step.get("name") == "Verify no eSpeak NG dependency"
    )
    run = check["run"]
    assert "ldd" in run
    assert "not found" in run
    assert "espeak" in run.lower()
    assert "exit 1" in run


@pytest.mark.parametrize("workflow", ["build-piper.yml", "build-linux-armv7.yml"])
def test_native_release_artifacts_are_checked(workflow):
    path = ROOT / ".github/workflows" / workflow
    run = "\n".join(step.get("run", "") for step in steps(path))
    assert "check_no_espeak_artifacts.py" in run


CHECKER = ROOT / "scripts/check_no_espeak_artifacts.py"


@pytest.mark.parametrize(
    "name",
    [
        "share/espeak-ng-data/phontab",
        "lib/libespeak-ng.so.1",
        "bin/espeak-ng.dll",
        "bin/piper_phonemize.dll",
        "lib/libpiper_phonemize.so",
        "dist/espeakng.worker.js",
    ],
)
def test_legacy_artifact_is_rejected(tmp_path, name):
    artifact = tmp_path / name
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"fixture")
    result = subprocess.run(
        [sys.executable, str(CHECKER), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert artifact.name in result.stderr or "espeak-ng-data" in result.stderr


def test_native_artifact_is_accepted(tmp_path):
    (tmp_path / "piper-plus").write_bytes(b"fixture")
    (tmp_path / "libonnxruntime.so").write_bytes(b"fixture")
    result = subprocess.run([sys.executable, str(CHECKER), str(tmp_path)], check=False)
    assert result.returncode == 0


def test_missing_artifact_root_is_rejected(tmp_path):
    result = subprocess.run(
        [sys.executable, str(CHECKER), str(tmp_path / "missing")], check=False
    )
    assert result.returncode != 0


def test_empty_artifact_root_is_rejected(tmp_path):
    # A broken packaging step leaves an empty directory; that must not pass as clean.
    (tmp_path / "bin").mkdir()
    result = subprocess.run(
        [sys.executable, str(CHECKER), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "no files" in result.stderr.lower()
