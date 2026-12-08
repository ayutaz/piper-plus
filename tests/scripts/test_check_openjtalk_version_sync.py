"""Unit tests for ``scripts/check_openjtalk_version_sync.py`` (Issue #1048).

The gate is meant to keep the pyopenjtalk-plus that the C++ build downloads
(``cmake/ExternalDeps.cmake``) and the one Python resolves (the ``uv.lock``
files) on the same version. Before #1048 it passed in every case that
mattered:

* it never read ``uv.lock``, so cmake post8 against a root lock of post9
  passed;
* every requirement in the repository is a range (``>=``), and a range
  violation was only a WARN: ``>=0.5.0`` with cmake post8 exited 0, as did a
  cmake URL moved to 0.3.0;
* no reference at all printed a WARN and exited 0.

Each test builds a throwaway repository so the real tree does not decide the
outcome, except ``test_real_repository_passes``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_openjtalk_version_sync.py"

CMAKE_VERSION = "0.4.1.post8"
LOCK_PATHS = ("uv.lock", "environments/webui/uv.lock", "src/python/g2p/uv.lock")


@pytest.fixture(scope="module")
def mod():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "check_openjtalk_version_sync", SCRIPT_PATH
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _cmake(version: str) -> str:
    return (
        'set(PYOPENJTALK_PLUS_URL "https://files.pythonhosted.org/packages/'
        f'8f/de/abc/pyopenjtalk_plus-{version}.tar.gz")\n'
    )


def _lock(version: str | None) -> str:
    body = 'version = 1\n\n[[package]]\nname = "numpy"\nversion = "2.0.0"\n'
    if version is not None:
        body += f'\n[[package]]\nname = "pyopenjtalk-plus"\nversion = "{version}"\n'
    return body


@pytest.fixture
def fake(tmp_path, mod, monkeypatch):
    """A consistent throwaway repository; tests break one thing each."""

    def write(rel: str, text: str) -> Path:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    write("cmake/ExternalDeps.cmake", _cmake(CMAKE_VERSION))
    write(
        "pyproject.toml",
        '[project]\nname = "x"\nversion = "0"\n'
        'dependencies = ["pyopenjtalk-plus>=0.4"]\n',
    )
    write("src/python_run/requirements.txt", "pyopenjtalk-plus>=0.4.1.post8\n")
    for rel in LOCK_PATHS:
        write(rel, _lock(CMAKE_VERSION))

    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(mod, "CMAKE_FILE", tmp_path / "cmake" / "ExternalDeps.cmake")
    # Each test decides the known drift it needs; the real table must not leak.
    monkeypatch.setattr(mod, "KNOWN_LOCK_DRIFT", {}, raising=False)
    return write


def _run(mod, capsys):
    rc = mod.main()
    captured = capsys.readouterr()
    return rc, captured.out + captured.err


def test_consistent_repository_passes(mod, fake, capsys):
    rc, out = _run(mod, capsys)
    assert rc == 0, out


@pytest.mark.parametrize("lock", LOCK_PATHS)
def test_lock_version_differs_from_cmake_fails(mod, fake, capsys, lock):
    """The #1048 case: cmake post8, a lock on post9."""
    fake(lock, _lock("0.4.1.post9"))
    rc, out = _run(mod, capsys)
    assert rc == 1, out
    assert lock in out
    assert "0.4.1.post9" in out


@pytest.mark.parametrize("lock", LOCK_PATHS)
def test_missing_lock_fails(mod, fake, capsys, lock):
    (mod.REPO_ROOT / lock).unlink()
    rc, out = _run(mod, capsys)
    assert rc == 1, out
    assert lock in out


def test_lock_without_pyopenjtalk_plus_fails(mod, fake, capsys):
    fake("environments/webui/uv.lock", _lock(None))
    rc, out = _run(mod, capsys)
    assert rc == 1, out
    assert "environments/webui/uv.lock" in out


def test_lock_with_two_resolutions_fails_if_one_differs(mod, fake, capsys):
    """uv can fork a resolution by marker; every resolved version counts."""
    fake(
        "uv.lock",
        _lock(CMAKE_VERSION)
        + '\n[[package]]\nname = "pyopenjtalk-plus"\nversion = "0.4.1.post10"\n',
    )
    rc, out = _run(mod, capsys)
    assert rc == 1, out
    assert "0.4.1.post10" in out


def test_range_violation_fails(mod, fake, capsys):
    """``>=0.5.0`` cannot be satisfied by cmake post8: an error, not a WARN."""
    fake("src/python_run/requirements.txt", "pyopenjtalk-plus>=0.5.0\n")
    rc, out = _run(mod, capsys)
    assert rc == 1, out
    assert ">=0.5.0" in out


def test_cmake_moved_below_range_fails(mod, fake, capsys):
    """cmake URL on 0.3.0 against ``>=0.4``: both the range and the locks
    disagree; the range violation alone must already fail."""
    fake("cmake/ExternalDeps.cmake", _cmake("0.3.0"))
    rc, out = _run(mod, capsys)
    assert rc == 1, out
    assert ">=0.4" in out


def test_upper_bound_violation_fails(mod, fake, capsys):
    fake("src/python_run/requirements.txt", "pyopenjtalk-plus>=0.3,<0.4.1\n")
    rc, out = _run(mod, capsys)
    assert rc == 1, out


def test_no_reference_fails(mod, fake, capsys):
    """The cmake pin with nothing on the Python side to compare against."""
    fake("pyproject.toml", '[project]\nname = "x"\nversion = "0"\n')
    (mod.REPO_ROOT / "src/python_run/requirements.txt").unlink()
    rc, out = _run(mod, capsys)
    assert rc == 1, out


def test_unparseable_constraint_fails(mod, fake, capsys):
    fake("src/python_run/requirements.txt", "pyopenjtalk-plus>=not-a-version\n")
    rc, out = _run(mod, capsys)
    assert rc == 1, out


def test_bare_name_is_allowed(mod, fake, capsys):
    """A bare name constrains nothing; the locks still pin the version."""
    fake("src/python_run/requirements.txt", "pyopenjtalk-plus\n")
    rc, out = _run(mod, capsys)
    assert rc == 0, out


# ---------------------------------------------------------------------------
# Fallback comparison when ``packaging`` is not importable. The gate must not
# degrade to "only == / ~= are checked" (the pre-#1048 behaviour).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("constraint", "version", "expected"),
    [
        (">=0.4", "0.4.1.post8", True),
        (">=0.4.1.post8", "0.4.1.post8", True),
        (">=0.4.1.post9", "0.4.1.post8", False),
        (">=0.3,<1", "0.4.1.post8", True),
        (">=0.5.0", "0.4.1.post8", False),
        ("<0.4.1", "0.4.1.post8", False),
        ("==0.4.1.post8", "0.4.1.post8", True),
        ("==0.4.1.post9", "0.4.1.post8", False),
        ("==0.4.*", "0.4.1.post8", True),
        ("!=0.4.1.post8", "0.4.1.post8", False),
        ("~=0.4.1", "0.4.1.post8", True),
        ("~=0.4.1", "0.5.0", False),
        (">0.4.1", "0.4.1.post8", False),
        (">0.4.0", "0.4.1.post8", True),
    ],
)
def test_fallback_specifier_matches_packaging(mod, constraint, version, expected):
    assert mod._fallback_contains(constraint, version) is expected
    packaging = pytest.importorskip("packaging.specifiers")
    assert (version in packaging.SpecifierSet(constraint)) is expected


def test_fallback_rejects_unknown_syntax(mod):
    with pytest.raises(ValueError):
        mod._fallback_contains(">=0.4rc1", "0.4.1")


def test_range_violation_fails_without_packaging(mod, fake, capsys, monkeypatch):
    monkeypatch.setattr(mod, "HAS_PACKAGING", False)
    fake("src/python_run/requirements.txt", "pyopenjtalk-plus>=0.5.0\n")
    rc, out = _run(mod, capsys)
    assert rc == 1, out


# ---------------------------------------------------------------------------
# Known drift (Issue #1075 decides the version; until then the current drift
# is listed explicitly and nothing else is tolerated).
# ---------------------------------------------------------------------------


def test_known_drift_is_tolerated_only_for_its_exact_version(
    mod, fake, capsys, monkeypatch
):
    monkeypatch.setattr(mod, "KNOWN_LOCK_DRIFT", {"uv.lock": (CMAKE_VERSION, "0.4.1.post9")})
    fake("uv.lock", _lock("0.4.1.post9"))
    rc, out = _run(mod, capsys)
    assert rc == 0, out
    assert "#1075" in out

    fake("uv.lock", _lock("0.4.1.post10"))
    rc, out = _run(mod, capsys)
    assert rc == 1, out


def test_known_drift_does_not_cover_other_locks(mod, fake, capsys, monkeypatch):
    monkeypatch.setattr(mod, "KNOWN_LOCK_DRIFT", {"uv.lock": (CMAKE_VERSION, "0.4.1.post9")})
    fake("src/python/g2p/uv.lock", _lock("0.4.1.post9"))
    rc, out = _run(mod, capsys)
    assert rc == 1, out


def test_known_drift_does_not_survive_a_cmake_change(
    mod, fake, capsys, monkeypatch
):
    """The exception names the cmake version it was written against; moving
    cmake (here to 0.3.0) must not keep tolerating the old lock drift."""
    monkeypatch.setattr(
        mod, "KNOWN_LOCK_DRIFT", {"uv.lock": (CMAKE_VERSION, "0.4.1.post9")}
    )
    fake("uv.lock", _lock("0.4.1.post9"))
    fake("cmake/ExternalDeps.cmake", _cmake("0.4.1.post7"))
    rc, out = _run(mod, capsys)
    assert rc == 1, out
    assert "uv.lock: resolves pyopenjtalk-plus 0.4.1.post9" in out


def test_stale_known_drift_fails(mod, fake, capsys, monkeypatch):
    """Once the lock matches cmake again the entry must be removed, so the
    exception cannot outlive the drift it describes."""
    monkeypatch.setattr(mod, "KNOWN_LOCK_DRIFT", {"uv.lock": (CMAKE_VERSION, "0.4.1.post9")})
    rc, out = _run(mod, capsys)
    assert rc == 1, out
    assert "KNOWN_LOCK_DRIFT" in out


def test_real_known_drift_targets_are_checked_locks(mod):
    real = importlib.util.spec_from_file_location("_oj_real", SCRIPT_PATH)
    assert real and real.loader
    fresh = importlib.util.module_from_spec(real)
    real.loader.exec_module(fresh)
    assert set(fresh.KNOWN_LOCK_DRIFT) <= set(fresh.LOCK_FILES)


def test_real_repository_passes():
    """Today's tree passes (with its listed known drift, if any)."""
    import subprocess

    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
