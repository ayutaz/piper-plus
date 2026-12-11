"""The piper-train wheel must carry the data files its code opens at run time.

Issue #1033: ``src/python/pyproject.toml`` listed only ``VERSION`` under
``[tool.setuptools.package-data]``, so ``norm_audio/models/silero_vad.onnx``
was missing from the wheel and from the training Docker image (which installs
the source non-editable). ``make_silence_detector()`` opens it relative to
``__file__``, so ``--no-energy-vad``, ``filter_utterances`` and
``prepare_bilingual_dataset`` failed there. An editable checkout still has the
file next to the code, so neither CI nor local development noticed.

These tests build the wheel from the checkout and look inside it, then load
the package from the unpacked wheel (not from the source tree) and build the
Silero VAD detector from it.

The smoke test needs torch, torchaudio, librosa, soundfile and onnxruntime.
scripts-tests.yml does not install the training extras, so it skips there;
training-package.yml installs them and sets PIPER_TRAIN_WHEEL_SMOKE_REQUIRED=1,
which turns a missing dependency into a failure instead of a skip.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = ROOT / "src/python"
PKG_DIR = PKG_ROOT / "piper_train"
SILERO = "piper_train/norm_audio/models/silero_vad.onnx"

# Files under src/python/piper_train that are not needed by an installed
# package. Everything else (every module and every data file) must be in the
# wheel. A new data file therefore fails test_wheel_ships_every_package_file
# until it is added to package-data or listed here with a reason.
NOT_SHIPPED = {
    ".gitignore": "git configuration",
    ".isort.cfg": "linter configuration",
    "pylintrc": "linter configuration",
    "setup.cfg": "linter configuration (flake8 / isort / mypy sections)",
    "vits/monotonic_align/Makefile": "builds the optional Cython extension",
    "vits/monotonic_align/core.c": "Cython build source; core.py is the shipped fallback",
    "vits/monotonic_align/core.pyx": "Cython build source; core.py is the shipped fallback",
}

SMOKE_DEPENDENCIES = ("torch", "torchaudio", "librosa", "soundfile", "onnxruntime")


def _package_files() -> list[str]:
    """Return the tracked files of the package, relative to piper_train/."""
    result = subprocess.run(
        ["git", "ls-files", "-z", "--", "."],
        cwd=PKG_DIR,
        capture_output=True,
        check=False,
    )
    if result.returncode == 0 and result.stdout:
        names = [n for n in result.stdout.decode().split("\0") if n]
    else:  # source archive without .git
        names = [
            p.relative_to(PKG_DIR).as_posix()
            for p in PKG_DIR.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        ]
    return sorted(n for n in names if (PKG_DIR / n).is_file())


def _build_command(source: Path, out: Path) -> list[str]:
    if importlib.util.find_spec("pip") is not None:
        return [sys.executable, "-m", "pip", "wheel", "--no-deps", "-q", "-w", str(out), str(source)]
    uv = shutil.which("uv")
    if uv is not None:
        return [uv, "build", "--wheel", "-q", "--out-dir", str(out), str(source)]
    pytest.fail("building the wheel needs pip or uv in the test environment")


@pytest.fixture(scope="module")
def wheel(tmp_path_factory) -> Path:
    # Build from a copy so the in-tree build does not leave build/ and
    # *.egg-info/ in the checkout.
    work = tmp_path_factory.mktemp("piper_train_wheel")
    source = work / "source"
    source.mkdir()
    shutil.copy2(PKG_ROOT / "pyproject.toml", source / "pyproject.toml")
    shutil.copytree(
        PKG_DIR,
        source / "piper_train",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.so", "*.pyd"),
    )
    out = work / "dist"
    result = subprocess.run(
        _build_command(source.resolve(), out.resolve()),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"wheel build failed:\n{result.stdout}\n{result.stderr}"
    wheels = list(out.glob("piper_train-*.whl"))
    assert len(wheels) == 1, wheels
    return wheels[0]


@pytest.fixture(scope="module")
def wheel_names(wheel: Path) -> set[str]:
    with zipfile.ZipFile(wheel) as archive:
        return set(archive.namelist())


def test_wheel_contains_silero_vad_model(wheel_names: set[str]) -> None:
    assert SILERO in wheel_names


def test_wheel_silero_vad_model_matches_source(wheel: Path) -> None:
    with zipfile.ZipFile(wheel) as archive:
        assert SILERO in archive.namelist()
        shipped = archive.read(SILERO)
    assert shipped == (PKG_ROOT / SILERO).read_bytes()


def test_wheel_ships_every_package_file(wheel_names: set[str]) -> None:
    missing = [
        name
        for name in _package_files()
        if name not in NOT_SHIPPED and f"piper_train/{name}" not in wheel_names
    ]
    assert not missing, (
        "files under src/python/piper_train are missing from the wheel; add "
        "them to [tool.setuptools.package-data] in src/python/pyproject.toml "
        f"or to NOT_SHIPPED with a reason: {missing}"
    )


def test_not_shipped_entries_exist() -> None:
    # A stale entry would silently exempt a future file of the same name.
    files = set(_package_files())
    stale = sorted(name for name in NOT_SHIPPED if name not in files)
    assert not stale, f"NOT_SHIPPED names files that no longer exist: {stale}"


def test_make_silence_detector_from_installed_wheel(wheel: Path, tmp_path: Path) -> None:
    missing = [m for m in SMOKE_DEPENDENCIES if importlib.util.find_spec(m) is None]
    if missing:
        if os.environ.get("PIPER_TRAIN_WHEEL_SMOKE_REQUIRED") == "1":
            pytest.fail(f"smoke dependencies are not installed: {missing}")
        pytest.skip(f"training extras not installed: {missing}")

    # A pure-Python wheel installs by unpacking it. Putting the unpacked tree
    # first on sys.path makes it shadow an editable install of the source.
    site = tmp_path / "site"
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(site)

    script = textwrap.dedent(
        """
        import sys
        from pathlib import Path

        site = Path(sys.argv[1]).resolve()
        sys.path.insert(0, str(site))

        import numpy as np
        import piper_train
        from piper_train.norm_audio import make_silence_detector

        location = Path(piper_train.__file__).resolve()
        assert site in location.parents, f"imported from {location}, not the wheel"

        detector = make_silence_detector()
        probability = detector(np.zeros(512, dtype=np.float32))
        assert probability.shape == (1,), probability.shape
        assert 0.0 <= float(probability[0]) <= 1.0, probability
        print("ok", location)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(site)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert result.stdout.startswith("ok ")
