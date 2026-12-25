"""./.github/actions/build-cli: one cached CLI build for three workflows.

multi-runtime-rtf.yml, public-base-runtime.yml and cli-help-extract.yml each
compiled the rust / go / csharp / cpp CLIs on every run (15 s to 2.3 min per
runtime). The composite restores a binary built from byte-identical inputs, or
builds and (on dev) saves it, so the key must cover every input of the build.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
ACTION_PATH = ".github/actions/build-cli/action.yml"
ACTION = ROOT / ACTION_PATH
USES = "./.github/actions/build-cli"
CALLERS = {
    "multi-runtime-rtf.yml": "benchmark",
    "public-base-runtime.yml": "infer",
    "cli-help-extract.yml": "extract",
}
COMPILED = ("rust", "go", "csharp", "cpp")
DEV_ONLY = "${{ github.ref == 'refs/heads/dev' }}"
MISS = "steps.restore.outputs.cache-hit != 'true'"


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def steps() -> list[dict]:
    return _load(ACTION)["runs"]["steps"]


def _step(steps: list[dict], name: str) -> dict:
    return next(s for s in steps if s.get("name") == name)


def _hash_patterns(steps: list[dict]) -> dict[str, list[str]]:
    """runtime -> the hashFiles() patterns of its key."""
    expr = _step(steps, "Compute the cache key")["env"]["SRC_HASH"]
    found = re.findall(r"inputs\.runtime == '(\w+)' && hashFiles\(([^)]*)\)", expr)
    return {rt: re.findall(r"'([^']+)'", args) for rt, args in found}


def _glob(pattern: str) -> re.Pattern[str]:
    """hashFiles glob: `**` crosses directories, `*` does not."""
    parts = re.split(r"(\*\*/?|\*)", pattern)
    regex = "".join(
        ".*" if part.startswith("**") else "[^/]*" if part == "*" else re.escape(part)
        for part in parts
    )
    return re.compile(regex + r"\Z")


def _covered(path: str, patterns: list[str]) -> bool:
    included = any(_glob(p).match(path) for p in patterns if not p.startswith("!"))
    excluded = any(_glob(p[1:]).match(path) for p in patterns if p.startswith("!"))
    return included and not excluded


def test_every_compiled_runtime_has_a_key(steps):
    patterns = _hash_patterns(steps)
    assert set(patterns) == set(COMPILED)
    for runtime, globs in patterns.items():
        # A change to the build commands must not reuse an old binary.
        assert ACTION_PATH in globs, runtime
        assert "VERSION" in globs, runtime
    assert _covered("src/rust/piper-cli/src/main.rs", patterns["rust"])
    assert not _covered("src/rust/target/release/piper-plus-cli", patterns["rust"])
    assert _covered("src/go/cmd/piper-plus/main.go", patterns["go"])
    assert _covered("src/csharp/PiperPlus.Cli/Program.cs", patterns["csharp"])
    assert _covered("global.json", patterns["csharp"])
    assert not _covered("src/csharp/PiperPlus.Cli/obj/x.json", patterns["csharp"])
    for path in ("src/cpp/main.cpp", "CMakeLists.txt", "cmake/OnnxRuntime.cmake"):
        assert _covered(path, patterns["cpp"]), path


def test_rust_key_covers_files_embedded_from_outside_src_rust(steps):
    """piper-plus-g2p embeds the Python PUA table with include_str!; a change
    to it must rebuild the binary."""
    patterns = _hash_patterns(steps)["rust"]
    outside = set()
    sources = [
        source
        for crate in sorted((ROOT / "src/rust").iterdir())
        if crate.is_dir() and crate.name != "target"
        for source in crate.rglob("*.rs")
    ]
    for source in sources:
        text = source.read_text(encoding="utf-8")
        for rel in re.findall(r'include_(?:str|bytes)!\(\s*"([^"]+)"', text):
            target = (source.parent / rel).resolve()
            if not target.is_relative_to(ROOT / "src/rust"):
                outside.add(target.relative_to(ROOT).as_posix())
    assert outside, "expected the PUA table at least"
    assert all(_covered(path, patterns) for path in outside), outside


def test_the_key_holds_the_toolchain_version(steps):
    run = _step(steps, "Compute the cache key")["run"]
    for command in ("rustc -vV", "go version", "dotnet --version", "gcc -dumpfullversion"):
        assert command in run, command
    assert "${RUNNER_OS}-${ImageOS:-unknown}-${RUNNER_ARCH}" in run
    # Flags a caller passes through the environment are part of the key.
    for variable in ("RUSTFLAGS", "CARGO_", "CFLAGS", "CXXFLAGS", "GOFLAGS", "CGO_", "DOTNET_"):
        assert variable in run, variable
    assert 'printf \'%s\\n%s\' "$tool" "$build_env" | sha256sum' in run


@pytest.mark.skipif(
    sys.platform == "win32", reason="build-cli runs on Linux runners only (bash, env, grep)"
)
def test_the_key_leaves_out_secrets_in_the_build_environment(steps):
    """The build environment is printed to the log and hashed into the key, so
    a registry token or API key a caller sets (CARGO_REGISTRY_TOKEN,
    NUGET_API_KEY, ...) must not be part of it."""
    run = _step(steps, "Compute the cache key")["run"]
    line = next(x.strip() for x in run.splitlines() if x.strip().startswith("build_env=$("))
    script = line + '\nprintf "%s\\n" "$build_env"\n'
    env = {
        "PATH": os.environ["PATH"],
        "RUSTFLAGS": "-C target-cpu=x86-64-v2",
        "CARGO_INCREMENTAL": "0",
        "CARGO_REGISTRY_TOKEN": "cio-secret",
        "NUGET_API_KEY": "nuget-secret",
        "NUGET_AUTH_TOKEN": "nuget-token",
        "DOTNET_CLI_PASSWORD": "pw",
        "CMAKE_SECRET_VALUE": "s",
        "CGO_CREDENTIALS": "c",
    }
    out = subprocess.run(
        ["bash", "-c", script], env=env, capture_output=True, text=True, check=True
    ).stdout
    assert "RUSTFLAGS=-C target-cpu=x86-64-v2" in out
    assert "CARGO_INCREMENTAL=0" in out
    for secret in ("cio-secret", "nuget-secret", "nuget-token", "pw", "CMAKE_SECRET", "CGO_CREDENTIALS"):
        assert secret not in out, secret


def test_lock_files_are_inside_the_hashed_trees(steps):
    """Dependency versions (ORT included for Rust and C#) come from the lock
    files, so each must be covered by its runtime's key."""
    patterns = _hash_patterns(steps)
    for runtime, lock in (
        ("rust", "src/rust/Cargo.lock"),
        ("go", "src/go/go.sum"),
        ("csharp", "src/csharp/PiperPlus.Cli/packages.lock.json"),
        ("csharp", "src/csharp/PiperPlus.Core/packages.lock.json"),
        ("cpp", "cmake/OnnxRuntime.cmake"),
        ("cpp", "cmake/ExternalDeps.cmake"),
    ):
        assert (ROOT / lock).is_file(), lock
        assert _covered(lock, patterns[runtime]), (runtime, lock)


def test_restore_is_exact_and_save_is_dev_only(steps):
    restore = _step(steps, "Restore the CLI")
    assert restore["uses"].startswith("actions/cache/restore@")
    assert restore["with"]["key"] == "${{ steps.key.outputs.key }}"
    # A prefix match would hand out a binary of other sources.
    assert "restore-keys" not in restore["with"]
    save = _step(steps, "Save the CLI (dev only)")
    assert save["uses"].startswith("actions/cache/save@")
    assert save["if"] == f"github.ref == 'refs/heads/dev' && {MISS}"
    assert save["with"]["key"] == "${{ steps.restore.outputs.cache-primary-key }}"
    assert save["with"]["path"] == restore["with"]["path"]


def test_builds_run_on_a_miss_only(steps):
    builds = [s for s in steps if s.get("name", "").startswith("Build the ")]
    assert {s["name"] for s in builds} == {
        "Build the Rust CLI", "Build the Go CLI", "Build the C# CLI", "Build the C++ CLI"
    }
    for step in builds:
        assert step["if"].endswith(f"&& {MISS}"), step["name"]


def test_one_shared_rust_build_cache_saved_on_dev():
    """Swatinem/rust-cache puts the job id in its key unless shared-key is
    set; the three calling jobs read and refresh one entry."""
    caches = [s for s in _load(ACTION)["runs"]["steps"]
              if str(s.get("uses", "")).startswith("Swatinem/rust-cache@")]
    assert len(caches) == 1
    cache = caches[0]
    assert cache["if"] == f"inputs.runtime == 'rust' && {MISS}"
    assert cache["with"] == {
        "workspaces": "src/rust -> target",
        "shared-key": "piper-plus-cli-release",
        "save-if": DEV_ONLY,
    }


def test_csharp_entry_keeps_only_this_runners_natives(steps):
    run = _step(steps, "Build the C# CLI")["run"]
    assert 'find "$OUT/runtimes" -mindepth 1 -maxdepth 1 ! -name "$rid"' in run


def test_cpp_build_uses_the_shared_ort_and_prefetch(steps):
    ort = _step(steps, "Download ONNX Runtime for C++")
    assert ort["uses"] == "./.github/actions/ort-cache"
    run = _step(steps, "Build the C++ CLI")["run"]
    assert '-DONNXRUNTIME_DIR="$ORT_DIR"' in run
    assert "scripts/prefetch_cmake_deps.py --best-effort" in run
    assert "--target piper" in run
    report = _step(steps, "Report the CLI")["run"]
    assert 'LD_LIBRARY_PATH=$ORT_DIR/lib' in report


# -- Callers ------------------------------------------------------------------


@pytest.mark.parametrize(("workflow", "job"), CALLERS.items())
def test_callers_build_through_the_action_only(workflow, job):
    data = _load(ROOT / ".github/workflows" / workflow)
    steps = data["jobs"][job]["steps"]
    calls = [s for s in steps if s.get("uses") == USES]
    assert len(calls) == 1, workflow
    assert calls[0]["id"] == "build"
    assert calls[0]["if"] == "matrix.runtime != 'python' && matrix.runtime != 'wasm'"
    assert calls[0]["with"] == {"runtime": "${{ matrix.runtime }}"}
    runs = "\n".join(str(s.get("run", "")) for s in steps)
    for command in ("cargo build", "go build", "dotnet build", "cmake --build", "cmake -B"):
        assert command not in runs, f"{workflow}: {command}"
    for step in steps:
        assert not str(step.get("uses", "")).startswith("Swatinem/rust-cache@"), workflow


def _triggers(data: dict) -> dict:
    return data.get("on", data.get(True, {}))


def _runtime_filters(data: dict, job: str) -> dict[str, list[str]]:
    step = next(
        s for s in data["jobs"][job]["steps"] if "dorny/paths-filter" in s.get("uses", "")
    )
    filters = yaml.safe_load(step["with"]["filters"])
    return {
        rt: [p for item in pats for p in (item if isinstance(item, list) else [item])]
        for rt, pats in filters.items()
    }


@pytest.mark.parametrize("workflow", CALLERS)
def test_callers_run_when_the_action_changes(workflow):
    data = _load(ROOT / ".github/workflows" / workflow)
    triggers = _triggers(data)
    for event in ("pull_request", "push"):
        if event in triggers:
            assert ".github/actions/build-cli/**" in triggers[event]["paths"], (workflow, event)
    if workflow == "multi-runtime-rtf.yml":
        # No pull request trigger, so no per-runtime selection: every run
        # builds and measures all six runtimes.
        assert "pull_request" not in triggers
        return
    select = "prepare" if workflow == "public-base-runtime.yml" else "select"
    filters = _runtime_filters(data, select)
    for runtime in COMPILED:
        assert ".github/actions/build-cli/**" in filters[runtime], (workflow, runtime)
    for runtime in ("python", "wasm"):
        assert ".github/actions/build-cli/**" not in filters[runtime], (workflow, runtime)
