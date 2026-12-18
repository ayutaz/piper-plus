"""Meta-tests for scripts/check_ort_cache_concurrency.py.

The gate asserts that every implementation hands ORT a per-writer temp path,
publishes it by rename and has regression tests for that (issue #686). Each
test here copies the files the gate reads into a temp repository, applies one
change and runs the copied gate there.

Issue #1060: C# had no regression test the gate required, and a Python test
or idiom left only in a docstring or a string still passed.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
GATE = "scripts/check_ort_cache_concurrency.py"

FILES = [
    GATE,
    "scripts/gate_source.py",
    "docs/spec/ort-session-contract.toml",
    "src/python/piper_train/ort_utils.py",
    "src/python/tests/test_ort_utils.py",
    "src/python_run/piper_plus/voice.py",
    "src/python_run/tests/test_runtime.py",
    "src/csharp/PiperPlus.Core/Inference/SessionFactory.cs",
    "src/csharp/PiperPlus.Core.Tests/CacheStorageTests.cs",
    "src/rust/piper-core/src/engine.rs",
]

CSHARP_TEST = "src/csharp/PiperPlus.Core.Tests/CacheStorageTests.cs"
PY_TRAIN = "src/python/piper_train/ort_utils.py"
PY_TRAIN_TEST = "src/python/tests/test_ort_utils.py"
PY_RUNTIME = "src/python_run/piper_plus/voice.py"
CSHARP = "src/csharp/PiperPlus.Core/Inference/SessionFactory.cs"
RUST = "src/rust/piper-core/src/engine.rs"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    for rel in FILES:
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / rel, dest)
    return tmp_path


def _run(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(root / GATE)],
        capture_output=True,
        text=True,
        check=False,
    )


def _edit(root: Path, rel: str, old: str, new: str) -> None:
    path = root / rel
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, (rel, old)
    path.write_text(text.replace(old, new), encoding="utf-8")


def _prepend(root: Path, rel: str, block: str) -> None:
    """Put *block* at the top of the file, before any code the gate reads."""
    path = root / rel
    path.write_text(block + "\n" + path.read_text(encoding="utf-8"), encoding="utf-8")


def _fails(root: Path, *needles: str) -> None:
    result = _run(root)
    out = result.stdout + result.stderr
    assert result.returncode == 1, out
    for needle in needles:
        assert needle in out, (needle, out)


def test_the_repository_passes(repo: Path) -> None:
    result = _run(repo)
    assert result.returncode == 0, result.stdout + result.stderr


# ---- C# regression tests (Issue #1060: the gate required none) -------------


def test_deleting_the_csharp_regression_tests_fails(repo: Path) -> None:
    (repo / CSHARP_TEST).unlink()
    _fails(repo, "csharp")


def test_a_csharp_regression_test_without_its_fact_attribute_fails(repo: Path) -> None:
    _edit(
        repo,
        CSHARP_TEST,
        "    [Fact]\n    public void TempCachePath_DiffersBetweenWriters(",
        "    public void TempCachePath_DiffersBetweenWriters(",
    )
    _fails(repo, "TempCachePath_DiffersBetweenWriters")


def test_a_rust_regression_test_without_its_test_attribute_fails(repo: Path) -> None:
    _edit(
        repo,
        RUST,
        "    #[test]\n    fn temp_cache_paths_differ_between_writers(",
        "    fn temp_cache_paths_differ_between_writers(",
    )
    _fails(repo, "temp_cache_paths_differ_between_writers")


# ---- prose must not satisfy a required test or idiom -----------------------


@pytest.mark.parametrize(
    "prose",
    [
        '"""Covered by def test_two_writers_get_distinct_temp_paths(tmp_path)."""',
        "# def test_two_writers_get_distinct_temp_paths(",
        'COVERED = "def test_two_writers_get_distinct_temp_paths("',
    ],
    ids=["docstring", "comment", "string"],
)
def test_a_python_test_left_only_in_prose_fails(repo: Path, prose: str) -> None:
    _edit(
        repo,
        PY_TRAIN_TEST,
        "def test_two_writers_get_distinct_temp_paths(",
        "def two_writers_get_distinct_temp_paths(",
    )
    _prepend(repo, PY_TRAIN_TEST, prose)
    _fails(repo, "test_two_writers_get_distinct_temp_paths")


def test_a_python_rename_left_only_in_a_docstring_fails(repo: Path) -> None:
    _edit(
        repo,
        PY_RUNTIME,
        "os.replace(temp_cache_path, cache_path)",
        "shutil.move(temp_cache_path, cache_path)",
    )
    _prepend(
        repo,
        PY_RUNTIME,
        '"""Published with os.replace(temp_cache_path, cache_path)."""',
    )
    _fails(repo, "python-runtime", "atomic publish")


def test_a_python_temp_assign_left_only_in_a_docstring_fails(repo: Path) -> None:
    _edit(
        repo,
        PY_TRAIN,
        "opts.optimized_model_filepath = str(_temp_cache_path)",
        'setattr(opts, "optimized_model_filepath", str(_temp_cache_path))',
    )
    _prepend(
        repo,
        PY_TRAIN,
        '"""ORT gets opts.optimized_model_filepath = str(_temp_cache_path)."""',
    )
    _fails(repo, "python-train", "temp path")


def test_a_python_counter_left_only_in_a_string_fails(repo: Path) -> None:
    _edit(
        repo,
        PY_RUNTIME,
        "_TEMP_CACHE_SEQ = itertools.count()",
        "_TEMP_CACHE_SEQ = iter(range(2**63))",
    )
    _prepend(repo, PY_RUNTIME, '_NOTE = "_TEMP_CACHE_SEQ = itertools.count()"')
    _fails(repo, "python-runtime", "counter")


def test_a_csharp_rename_left_only_in_a_string_fails(repo: Path) -> None:
    _edit(
        repo,
        CSHARP,
        "File.Move(tempOptimizedPath, optimizedPath, overwrite: true);",
        "File.Copy(tempOptimizedPath, optimizedPath, overwrite: true);",
    )
    _edit(
        repo,
        CSHARP,
        "public static class SessionFactory\n{\n",
        "public static class SessionFactory\n{\n"
        '    private const string Note = "File.Move(tempOptimizedPath, optimizedPath, overwrite: true);";\n',
    )
    _fails(repo, "csharp", "atomic publish")


def test_a_csharp_rename_left_only_in_a_comment_fails(repo: Path) -> None:
    _edit(
        repo,
        CSHARP,
        "File.Move(tempOptimizedPath, optimizedPath, overwrite: true);",
        "// File.Move(tempOptimizedPath, optimizedPath, overwrite: true);",
    )
    _fails(repo, "csharp", "atomic publish")


# ---- banned unique sources: code fires, prose does not ---------------------


def test_a_banned_source_in_code_fails(repo: Path) -> None:
    _prepend(repo, PY_RUNTIME, "_SUFFIX = uuid.uuid4().hex[:8]")
    _fails(repo, "python-runtime", "uuid4().hex[:8]")


@pytest.mark.parametrize(
    "prose",
    [
        "# uuid4().hex[:8] collided 6 times in 200,000 draws",
        '"""uuid4().hex[:8] collided 6 times in 200,000 draws."""',
        '_WHY = "not uuid4().hex[:8]: it collided"',
    ],
    ids=["comment", "docstring", "string"],
)
def test_a_banned_source_named_in_prose_passes(repo: Path, prose: str) -> None:
    _prepend(repo, PY_RUNTIME, prose)
    result = _run(repo)
    assert result.returncode == 0, result.stdout + result.stderr
