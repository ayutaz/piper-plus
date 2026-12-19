#!/usr/bin/env python3
"""The ORT optimized-model cache must be published by rename (issue #686).

`docs/spec/ort-session-contract.toml` `[cache.concurrency]` requires every
implementation to point ORT at a per-writer TEMP path and then rename that onto
`.opt.onnx`, rather than letting ORT write the shared file directly.

All four implementations did the latter. Two sessions created concurrently for
the same model therefore asked ORT to write the same file at once; on Windows
the second open is denied and the session constructor throws:

    [ErrorCode:Fail] Load model from ...\\zero-shot-test.cpu.opt.onnx failed:
    system error number 13

xUnit runs test collections in parallel, so `csharp-tests (windows-latest)` hit
it in ZeroShotE2ETests while 1453 other tests passed -- which is why it read as
an intermittent flake for months rather than a defect.

This gate asserts, per implementation:

  1. ORT is pointed at a temp path, NOT at the shared cache path;
  2. the temp is published with an atomic rename;
  3. the sentinel is written AFTER the rename, never before -- writing it first
     would advertise a cache that is not there yet;
  4. the unique part of the temp name comes from a process-local COUNTER;
  5. no code deletes the shared cache path (`.opt.onnx`) or its sentinel.

Check 5 exists because deleting ".opt.onnx without .ok" raced a peer that
had just renamed its temp and was about to write `.ok`: the peer then wrote
`.ok` for a file that was gone, and C#, which took `.ok` alone for "already
published", never rebuilt the cache. A half cache is harmless (readers need
both files) and the next publish replaces it, so nothing deletes it.

Check 4 exists because the two obvious alternatives were measured to fail: a
nanosecond clock returned the same value for two consecutive calls (Rust), and
a 32-bit truncated UUID collided 6 times in 200,000 draws. Both would move the
race inside the process instead of removing it.

Every check reads code only (issue #1060). An idiom or a test declaration
that survives only in a comment, a docstring or a string literal does not
count: the gate matches against the source with comments and literals
removed, and the idiom is normalised the same way (``write_text("ok")``
becomes ``write_text("")`` on both sides). A banned unique source is likewise
reported only when code uses it, not when a comment, docstring or message
names it. A required test must also still be a test: ``#[test]`` in Rust,
``[Fact]`` / ``[Theory]`` in C#, a ``def test_*`` in Python.

Exit codes: 0 = every implementation publishes by rename, 1 = at least one
does not.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from gate_source import strip_comments, strip_comments_and_strings


REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT_REL = "docs/spec/ort-session-contract.toml"

# Per implementation:
#   temp_assign   -- ORT is handed the temp, with the variable named
#   rename        -- the atomic publish call, with both operands
#   counter       -- the process-local monotonic source
#   forbidden     -- handing ORT the shared cache path (the original defect)
#   forbidden_delete -- deleting the shared cache path or its sentinel
IMPLS: dict[str, dict[str, object]] = {
    "python-train": {
        "file": "src/python/piper_train/ort_utils.py",
        "temp_assign": "opts.optimized_model_filepath = str(_temp_cache_path)",
        "rename": "os.replace(_temp_cache_path, cache_path)",
        "counter": "_TEMP_CACHE_SEQ = itertools.count()",
        "forbidden": [
            "opts.optimized_model_filepath = str(cache_path)",
        ],
        "forbidden_delete": [
            "cache_path.unlink(",
            "sentinel_path.unlink(",
        ],
        "test_file": "src/python/tests/test_ort_utils.py",
        "tests": [
            "def test_ort_is_pointed_at_a_temp_not_the_cache_path(",
            "def test_two_writers_get_distinct_temp_paths(",
            "def test_sentinel_is_not_written_when_the_rename_fails(",
            "def test_sentinel_only_state_publishes_cache_and_sentinel(",
            "def test_cache_without_sentinel_is_not_deleted_and_is_replaced(",
            "def test_publish_skips_when_a_peer_already_published(",
            "def test_load_failure_does_not_delete_the_published_cache(",
            "def test_already_published_is_not_a_warning(",
            "def test_lost_rename_is_still_a_warning(",
        ],
    },
    "python-runtime": {
        "file": "src/python_run/piper_plus/voice.py",
        "temp_assign": "sess_options.optimized_model_filepath = str(temp_cache_path)",
        "rename": "os.replace(temp_cache_path, cache_path)",
        "counter": "_TEMP_CACHE_SEQ = itertools.count()",
        "forbidden": [
            "sess_options.optimized_model_filepath = str(cache_path)",
        ],
        "forbidden_delete": [
            "cache_path.unlink(",
            "sentinel_path.unlink(",
        ],
        "test_file": "src/python_run/tests/test_runtime.py",
        "tests": [
            "def test_runtime_cache_points_ort_at_a_temp_then_publishes(",
            "def test_runtime_cache_temp_paths_differ_between_writers(",
            "def test_runtime_cache_lost_rename_race_does_not_fail_the_load(",
            "def test_runtime_cache_sentinel_only_state_publishes_both(",
            "def test_runtime_cache_without_sentinel_is_not_deleted_and_is_replaced(",
            "def test_runtime_cache_publish_skips_when_a_peer_already_published(",
            "def test_runtime_cache_already_published_is_not_a_warning(",
            "def test_runtime_cache_lost_rename_is_still_a_warning(",
            "def test_runtime_cache_load_failure_falls_back_and_replaces_the_cache(",
        ],
    },
    "csharp": {
        "file": "src/csharp/PiperPlus.Core/Inference/SessionFactory.cs",
        "temp_assign": "options.OptimizedModelFilePath = tempOptimizedPath;",
        "rename": "File.Move(tempOptimizedPath, optimizedPath, overwrite: true);",
        "counter": "Interlocked.Increment(ref tempCacheSeq)",
        "forbidden": [
            "options.OptimizedModelFilePath = optimizedPath;",
        ],
        "forbidden_delete": [
            "File.Delete(optimizedPath)",
            "File.Delete(sentinelPath)",
        ],
        "test_file": "src/csharp/PiperPlus.Core.Tests/CacheStorageTests.cs",
        "tests": [
            "public void TempCachePath_IsNotTheSharedCachePath(",
            "public void TempCachePath_DiffersBetweenWriters(",
            "public void Create_ConcurrentWritersOnOneModel_AllLoadAndPublishOneCache(",
            "public void Create_RenameFails_WritesNoSentinelAndStillLoads(",
            "public void Create_OnlySentinelLeftBehind_PublishesCacheAndSentinel(",
            "public void Create_CacheWithoutSentinel_IsNotDeletedWhenTheLoadFails(",
            "public void Create_CacheWithoutSentinel_IsReplacedByThePublish(",
            "public void Create_UnreadablePublishedCache_IsReplacedWithAWorkingCache(",
            "public void Create_CacheAlreadyPublishedByAPeer_DoesNotLogAWarning(",
            "public void Create_RenameFails_StillLogsAWarning(",
        ],
    },
    "rust": {
        "file": "src/rust/piper-core/src/engine.rs",
        "temp_assign": "Some(&temp_optimized_path),",
        "rename": "std::fs::rename(&temp_optimized_path, &optimized_path)",
        "counter": "COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)",
        "forbidden": [
            "Some(&optimized_path),\n        )?;",
        ],
        "forbidden_delete": [
            "remove_file(&optimized_path)",
            "remove_file(&sentinel_path)",
        ],
        "test_file": "src/rust/piper-core/src/engine.rs",
        "tests": [
            "fn temp_cache_path_is_not_the_shared_cache_path(",
            "fn temp_cache_paths_differ_between_writers(",
            "fn temp_cache_path_carries_the_process_id(",
            "fn load_does_not_delete_a_cache_without_sentinel(",
            "fn load_does_not_delete_an_unloadable_published_cache(",
            "fn publish_after_sentinel_only_writes_cache_and_sentinel(",
            "fn publish_replaces_a_cache_without_sentinel(",
            "fn publish_skips_when_cache_and_sentinel_exist(",
            "fn publish_replaces_a_published_cache_after_load_failure(",
        ],
    },
}

CONTRACT_REQUIREMENTS = [
    "\n[cache.concurrency]\n",
    'unique_source = "process_local_monotonic_counter"',
    'on_rename_failure = "discard_temp_and_continue"',
    "rename_is_atomic_within_directory = true",
    'partial_cache_policy = "leave_in_place_and_replace_on_publish"',
    'skip_publish_when = "cache_and_sentinel_both_exist"',
    'on_load_failure = "keep_files_and_replace_on_publish"',
    'already_published_log_level = "debug"',
]

# A timestamp-derived unique part is specifically banned: it was measured to
# repeat within one process.
BANNED_UNIQUE_SOURCES = [
    ("subsec_nanos", "a nanosecond clock repeated for two consecutive calls"),
    ("uuid4().hex[:8]", "32 bits collided 6 times in 200,000 draws"),
    ('Guid.NewGuid().ToString("N")[..8]', "32 bits is too few"),
]


def _read_contract(root: Path) -> str | None:
    """The contract with its TOML comments removed (values keep their quotes)."""
    if not (root / CONTRACT_REL).is_file():
        return None
    return strip_comments((root / CONTRACT_REL).read_text(encoding="utf-8"), ".toml")


def _read_code(root: Path, rel: str) -> str | None:
    """Read a source file with comments AND string literals removed.

    Required in both directions here: a REQUIRED idiom must not be satisfied
    by a comment, docstring or message mentioning it, and a BANNED idiom must
    not be reported because a comment explains why it was rejected -- this
    gate's own `BANNED_UNIQUE_SOURCES` entries are named in the comments that
    document the measurements. Idioms are matched through `_norm`, which
    removes literals the same way, so a literal inside an idiom still lines up.
    """
    path = root / rel
    if not path.is_file():
        return None
    return strip_comments_and_strings(path.read_text(encoding="utf-8"), path.suffix)


def _norm(idiom: str, rel: str) -> str:
    """The idiom as it appears in `_read_code` output for a file like *rel*."""
    return strip_comments_and_strings(idiom, Path(rel).suffix)


def _sentinel_after_rename(
    source: str, rename: str, sentinel_markers: list[str]
) -> bool:
    """True when the sentinel write appears AFTER the rename in the same block."""
    try:
        rename_at = source.index(rename)
    except ValueError:
        return False
    for marker in sentinel_markers:
        at = source.find(marker, rename_at)
        if at != -1:
            return True
    return False


SENTINEL_MARKERS = [
    'sentinel_path.write_text("ok")',
    'File.WriteAllText(sentinelPath, "ok");',
    'std::fs::write(&sentinel_path, b"ok")',
]

# The attribute that makes a function a test, per suffix. Python needs none:
# pytest collects every `def test_*`, which the declarations already spell.
TEST_ATTRIBUTES: dict[str, re.Pattern[str]] = {
    ".rs": re.compile(r"#\[(?:tokio::)?test\]"),
    ".cs": re.compile(r"\[\s*(?:Fact|Theory)\b"),
}


def _declares_test(code: str, declaration: str, suffix: str) -> bool:
    """True when *declaration* is in code and is marked as a test.

    The attribute is looked for between the previous statement or block end
    and the declaration, which is where Rust and C# put it.
    """
    at = code.find(declaration)
    if at == -1:
        return False
    attribute = TEST_ATTRIBUTES.get(suffix)
    if attribute is None:
        return True
    head = code[:at]
    boundary = max(head.rfind("}"), head.rfind(";"), head.rfind("{"))
    return bool(attribute.search(head[boundary + 1 :]))


def check(root: Path) -> list[str]:
    """Return one message per violation; empty when every implementation holds."""
    failures: list[str] = []

    contract = _read_contract(root)
    if contract is None:
        failures.append(f"contract missing: {root / CONTRACT_REL}")
    else:
        for needle in CONTRACT_REQUIREMENTS:
            if needle not in contract:
                failures.append(
                    f"contract: [cache.concurrency] no longer declares "
                    f"{needle.strip()!r}"
                )

    for impl, spec in sorted(IMPLS.items()):
        rel = str(spec["file"])
        source = _read_code(root, rel)
        if source is None:
            failures.append(f"{impl}: file not found: {rel}")
            continue

        temp_assign = str(spec["temp_assign"])
        if _norm(temp_assign, rel) not in source:
            failures.append(
                f"{impl} ({rel}): ORT is not handed a temp path "
                f"(expected {temp_assign!r} in code)"
            )

        for forbidden in spec["forbidden"]:  # type: ignore[union-attr]
            if _norm(str(forbidden), rel) in source:
                failures.append(
                    f"{impl} ({rel}): ORT is pointed at the SHARED cache path "
                    f"({str(forbidden)!r}); a concurrent writer collides on it"
                )

        for deletion in spec["forbidden_delete"]:  # type: ignore[union-attr]
            # Not inside a longer name: `_temp_cache_path.unlink(` discards a
            # writer's own temp, which is required, not forbidden.
            pattern = r"(?<!\w)" + re.escape(_norm(str(deletion), rel))
            if re.search(pattern, source):
                failures.append(
                    f"{impl} ({rel}): deletes the shared cache ({str(deletion)!r}); "
                    "a peer that has just renamed its temp loses it and only "
                    "the sentinel is left -- leave a half cache for the next "
                    "publish to replace"
                )

        rename = str(spec["rename"])
        if _norm(rename, rel) not in source:
            failures.append(
                f"{impl} ({rel}): no atomic publish (expected {rename!r} in "
                "code); without the rename the temp is never promoted and the "
                "cache is never built"
            )
        elif not _sentinel_after_rename(
            source, _norm(rename, rel), [_norm(m, rel) for m in SENTINEL_MARKERS]
        ):
            failures.append(
                f"{impl} ({rel}): the sentinel is not written after the "
                "rename; writing it first advertises a cache that is not "
                "there, and the next run fails loading it"
            )

        counter = str(spec["counter"])
        if _norm(counter, rel) not in source:
            failures.append(
                f"{impl} ({rel}): the temp name's unique part does not come "
                f"from a process-local counter (expected {counter!r} in code)"
            )

        for banned, why in BANNED_UNIQUE_SOURCES:
            if _norm(banned, rel) in source:
                failures.append(f"{impl} ({rel}): temp name uses {banned!r} -- {why}")

        test_rel = spec["test_file"]
        if not test_rel or not spec["tests"]:
            failures.append(
                f"{impl}: no regression tests required (test_file / tests); "
                "a presence check alone lets the behaviour regress"
            )
            continue
        tests = _read_code(root, str(test_rel))
        if tests is None:
            failures.append(f"{impl}: test file not found: {test_rel}")
            continue
        suffix = Path(str(test_rel)).suffix
        for name in spec["tests"]:  # type: ignore[union-attr]
            if not _declares_test(tests, _norm(str(name), str(test_rel)), suffix):
                failures.append(
                    f"{impl} ({test_rel}): missing test {str(name)!r} (not "
                    "declared as a test in code); deleting it would reduce "
                    "this to a presence check"
                )

    # Anti-vacuity: the table itself must stay populated, and every pattern
    # must be specific enough that it cannot match a declaration.
    if len(IMPLS) < 4:
        failures.append(
            f"gate covers only {len(IMPLS)} implementations; all 4 must be listed"
        )
    for impl, spec in sorted(IMPLS.items()):
        if not spec.get("forbidden_delete"):
            failures.append(
                f"{impl}/forbidden_delete: empty, so a deletion of the shared "
                "cache would go unnoticed"
            )
        rename = str(spec["rename"])
        if not re.search(r"[(,]", rename):
            failures.append(
                f"{impl}/rename: pattern {rename!r} names no operands, so it "
                "could match something other than the publish call"
            )
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    failures = check(args.root)
    if failures:
        print("ORT cache concurrency: FAIL")
        for line in failures:
            print(f"  - {line}")
        print()
        print("Contract: docs/spec/ort-session-contract.toml [cache.concurrency]")
        return 1

    print(f"ORT cache concurrency: OK ({len(IMPLS)} implementations)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
