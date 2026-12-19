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
PY_RUNTIME_TEST = "src/python_run/tests/test_runtime.py"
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


# ---- nothing may delete the shared cache or its sentinel -------------------
#
# Deleting ".opt.onnx without .ok" raced a peer between its rename and its
# sentinel write, which left only `.ok`; C# then took that for "already
# published" and never rebuilt the cache.

CONTRACT = "docs/spec/ort-session-contract.toml"


@pytest.mark.parametrize(
    ("rel", "anchor", "deletion", "impl"),
    [
        (PY_TRAIN, None, "cache_path.unlink(missing_ok=True)", "python-train"),
        (PY_TRAIN, None, "sentinel_path.unlink()", "python-train"),
        (PY_RUNTIME, None, "cache_path.unlink()", "python-runtime"),
        (
            CSHARP,
            "public static class SessionFactory\n{\n",
            "    private static void Purge(string optimizedPath) => File.Delete(optimizedPath);\n",
            "csharp",
        ),
        (
            RUST,
            None,
            "fn purge(optimized_path: &std::path::Path) { let _ = std::fs::remove_file(&optimized_path); }",
            "rust",
        ),
    ],
    ids=[
        "python-train-cache",
        "python-train-sentinel",
        "python-runtime",
        "csharp",
        "rust",
    ],
)
def test_deleting_the_shared_cache_fails(
    repo: Path, rel: str, anchor: str | None, deletion: str, impl: str
) -> None:
    if anchor is None:
        _prepend(repo, rel, deletion)
    else:
        _edit(repo, rel, anchor, anchor + deletion)
    _fails(repo, impl, "deletes the shared cache")


@pytest.mark.parametrize(
    "prose",
    [
        "# cache_path.unlink() raced a peer, so it was removed",
        '"""cache_path.unlink() raced a peer, so it was removed."""',
    ],
    ids=["comment", "docstring"],
)
def test_a_deletion_named_only_in_prose_passes(repo: Path, prose: str) -> None:
    _prepend(repo, PY_RUNTIME, prose)
    result = _run(repo)
    assert result.returncode == 0, result.stdout + result.stderr


def test_discarding_a_writers_own_temp_is_not_a_deletion(repo: Path) -> None:
    _prepend(repo, PY_TRAIN, "_temp_cache_path.unlink(missing_ok=True)")
    result = _run(repo)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "line",
    [
        'partial_cache_policy = "leave_in_place_and_replace_on_publish"',
        'skip_publish_when = "cache_and_sentinel_both_exist"',
        'on_load_failure = "keep_files_and_replace_on_publish"',
        'already_published_log_level = "debug"',
    ],
)
def test_a_contract_without_the_half_cache_rules_fails(repo: Path, line: str) -> None:
    _edit(repo, CONTRACT, line, "# " + line)
    _fails(repo, line.partition(" = ")[0])


@pytest.mark.parametrize(
    ("rel", "old", "name"),
    [
        (
            CSHARP_TEST,
            "    [Fact]\n    public void Create_OnlySentinelLeftBehind_PublishesCacheAndSentinel(",
            "Create_OnlySentinelLeftBehind_PublishesCacheAndSentinel",
        ),
        (
            RUST,
            "    #[test]\n    fn load_does_not_delete_a_cache_without_sentinel(",
            "load_does_not_delete_a_cache_without_sentinel",
        ),
    ],
    ids=["csharp", "rust"],
)
def test_a_half_cache_regression_test_without_its_attribute_fails(
    repo: Path, rel: str, old: str, name: str
) -> None:
    _edit(repo, rel, old, old.split("\n", 1)[1])
    _fails(repo, name)


@pytest.mark.parametrize(
    ("rel", "old", "name"),
    [
        (
            PY_RUNTIME_TEST,
            "def test_runtime_cache_load_failure_falls_back_and_replaces_the_cache(",
            "test_runtime_cache_load_failure_falls_back_and_replaces_the_cache",
        ),
        (
            PY_TRAIN_TEST,
            "def test_already_published_is_not_a_warning(",
            "test_already_published_is_not_a_warning",
        ),
    ],
    ids=["python-runtime-load-failure", "python-train-quiet-stand-down"],
)
def test_deleting_a_load_failure_or_log_level_test_fails(
    repo: Path, rel: str, old: str, name: str
) -> None:
    _edit(repo, rel, old, old.replace("def test_", "def _", 1))
    _fails(repo, name)


def test_a_csharp_load_failure_test_without_its_fact_fails(repo: Path) -> None:
    old = "    [Fact]\n    public void Create_UnreadablePublishedCache_IsReplacedWithAWorkingCache("
    _edit(repo, CSHARP_TEST, old, old.split("\n", 1)[1])
    _fails(repo, "Create_UnreadablePublishedCache_IsReplacedWithAWorkingCache")


def test_deleting_a_python_half_cache_test_fails(repo: Path) -> None:
    _edit(
        repo,
        PY_TRAIN_TEST,
        "def test_cache_without_sentinel_is_not_deleted_and_is_replaced(",
        "def cache_without_sentinel_is_not_deleted_and_is_replaced(",
    )
    _fails(repo, "test_cache_without_sentinel_is_not_deleted_and_is_replaced")
