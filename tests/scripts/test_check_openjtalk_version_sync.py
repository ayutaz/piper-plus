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
GO_SCRIPT = "src/go/scripts/build-openjtalk.sh"
KNOWN_DRIFT = "docs/spec/openjtalk-version-known-drift.toml"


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


def _go_script(version: str) -> str:
    return (
        "#!/usr/bin/env bash\n"
        "url=https://files.pythonhosted.org/packages/82/4e/abc/"
        f"pyopenjtalk_plus-{version}.tar.gz\n"
        "sha256=555f\n"
    )


def _drift(*entries: dict[str, str]) -> str:
    """A known-drift TOML; each entry defaults to a complete #1075 record."""
    out = "[meta]\nspec_version = 1\nforward_compat_policy = \"strict\"\n"
    for entry in entries:
        full = {
            "cmake": CMAKE_VERSION,
            "issue": "#1075",
            "reason": "tracked",
            **entry,
        }
        out += "\n[[drift]]\n" + "".join(
            f'{k} = "{v}"\n' for k, v in full.items()
        )
    return out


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
    write(GO_SCRIPT, _go_script(CMAKE_VERSION))
    write(KNOWN_DRIFT, _drift())

    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(mod, "CMAKE_FILE", tmp_path / "cmake" / "ExternalDeps.cmake")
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


def test_go_sdist_differs_from_cmake_fails(mod, fake, capsys):
    """The Go build script downloads its own sdist (post7 on dev)."""
    fake(GO_SCRIPT, _go_script("0.4.1.post7"))
    rc, out = _run(mod, capsys)
    assert rc == 1, out
    assert GO_SCRIPT in out
    assert "0.4.1.post7" in out


def test_go_script_without_sdist_url_fails(mod, fake, capsys):
    fake(GO_SCRIPT, "#!/usr/bin/env bash\necho no url\n")
    rc, out = _run(mod, capsys)
    assert rc == 1, out
    assert GO_SCRIPT in out


def test_known_drift_is_tolerated_only_for_its_exact_version(mod, fake, capsys):
    fake(KNOWN_DRIFT, _drift({"site": "uv.lock", "version": "0.4.1.post9"}))
    fake("uv.lock", _lock("0.4.1.post9"))
    rc, out = _run(mod, capsys)
    assert rc == 0, out
    assert "#1075" in out

    fake("uv.lock", _lock("0.4.1.post10"))
    rc, out = _run(mod, capsys)
    assert rc == 1, out


def test_known_drift_covers_the_go_script(mod, fake, capsys):
    fake(KNOWN_DRIFT, _drift({"site": GO_SCRIPT, "version": "0.4.1.post7"}))
    fake(GO_SCRIPT, _go_script("0.4.1.post7"))
    rc, out = _run(mod, capsys)
    assert rc == 0, out

    fake(GO_SCRIPT, _go_script("0.4.1.post6"))
    rc, out = _run(mod, capsys)
    assert rc == 1, out


def test_known_drift_does_not_cover_other_sites(mod, fake, capsys):
    fake(KNOWN_DRIFT, _drift({"site": "uv.lock", "version": "0.4.1.post9"}))
    fake("src/python/g2p/uv.lock", _lock("0.4.1.post9"))
    rc, out = _run(mod, capsys)
    assert rc == 1, out


def test_known_drift_does_not_survive_a_cmake_change(mod, fake, capsys):
    """The entry names the cmake version it was written against; moving cmake
    must not keep tolerating the old drift."""
    fake(KNOWN_DRIFT, _drift({"site": "uv.lock", "version": "0.4.1.post9"}))
    fake("uv.lock", _lock("0.4.1.post9"))
    fake("cmake/ExternalDeps.cmake", _cmake("0.4.1.post7"))
    rc, out = _run(mod, capsys)
    assert rc == 1, out
    assert "uv.lock: uses pyopenjtalk-plus 0.4.1.post9" in out


def test_stale_known_drift_fails(mod, fake, capsys):
    """Once the site matches cmake again the entry must be removed, so the
    exception cannot outlive the drift it describes."""
    fake(KNOWN_DRIFT, _drift({"site": "uv.lock", "version": "0.4.1.post9"}))
    rc, out = _run(mod, capsys)
    assert rc == 1, out
    assert "stale" in out
    assert KNOWN_DRIFT in out


@pytest.mark.parametrize(
    ("text", "needle"),
    [
        (_drift({"site": "uv.lock", "version": "0.4.1.post9", "issue": ""}), "issue"),
        (_drift({"site": "uv.lock", "version": "0.4.1.post9", "reason": " "}), "reason"),
        (_drift({"site": "uv.lock", "version": "0.4.1.post9", "issue": "1075"}), "issue"),
        (_drift({"site": "Cargo.lock", "version": "0.4.1.post9"}), "Cargo.lock"),
        (
            _drift(
                {"site": "uv.lock", "version": "0.4.1.post9"},
                {"site": "uv.lock", "version": "0.4.1.post10"},
            ),
            "twice",
        ),
        (
            _drift({"site": "uv.lock", "version": "0.4.1.post9", "expires": "x"}),
            "unknown field",
        ),
        ("[meta]\nspec_version = 2\n", "spec_version"),
        ("", "spec_version"),
        ("[meta]\nspec_version = 1\n[[drift]\n", "could not read"),
    ],
)
def test_malformed_known_drift_fails(mod, fake, capsys, text, needle):
    """Every entry carries its version, issue and reason, for a file the gate
    checks; a broken file cannot silently tolerate anything."""
    fake("uv.lock", _lock("0.4.1.post9"))
    fake(KNOWN_DRIFT, text)
    rc, out = _run(mod, capsys)
    assert rc == 1, out
    assert needle in out


def test_missing_known_drift_file_fails(mod, fake, capsys):
    (mod.REPO_ROOT / KNOWN_DRIFT).unlink()
    rc, out = _run(mod, capsys)
    assert rc == 1, out
    assert KNOWN_DRIFT in out


def test_real_known_drift_lists_the_issue_1048_drift():
    """The data file records exactly the drift found on dev 7ab64fac, with
    versions and #1075, and nothing else."""
    import tomllib

    data = tomllib.loads((REPO_ROOT / KNOWN_DRIFT).read_text(encoding="utf-8"))
    got = {
        (e["site"], e["cmake"], e["version"], e["issue"]) for e in data["drift"]
    }
    assert got == {
        ("uv.lock", CMAKE_VERSION, "0.4.1.post9", "#1075"),
        ("environments/webui/uv.lock", CMAKE_VERSION, "0.4.1.post9", "#1075"),
        ("src/python/g2p/uv.lock", CMAKE_VERSION, "0.4.1.post9", "#1075"),
        (GO_SCRIPT, CMAKE_VERSION, "0.4.1.post7", "#1075"),
    }
    assert all(e["reason"].strip() for e in data["drift"])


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
