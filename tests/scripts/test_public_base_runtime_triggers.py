"""public-base-runtime.yml starts for every runtime input it builds and runs.

The workflow builds and runs six runtimes on the public zero-shot base
(Python, Rust, Go, C#, C++, WASM), but its ``paths`` listed only ``src/go``
and ``src/cpp``: a change to the Rust, C#, Python or WASM inference path never
ran it (Issue #1442). A pull request runs the ``infer`` job of the runtimes
whose files changed; a push to dev runs all six (docs/ci/pr-vs-dev-matrix.md).

The inputs are derived from the build files where they say it -- the path
dependencies of ``piper-plus-cli`` in Cargo, the project references and
embedded resources of ``PiperPlus.Cli.csproj`` -- and for each runtime every
tracked source file must start that runtime's ``infer`` job on a pull request
and on a push to dev. Tests, benchmarks and docs of the runtimes are not what
the CLIs run, so they must not start the workflow on their own.
"""

from __future__ import annotations

import fnmatch
import importlib.util
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ET
from functools import cache
from pathlib import Path, PurePosixPath

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "public-base-runtime.yml"
_SPEC = importlib.util.spec_from_file_location(
    "ci_job_matrix", ROOT / "scripts" / "ci_job_matrix.py"
)
assert _SPEC and _SPEC.loader
ci_job_matrix = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ci_job_matrix
_SPEC.loader.exec_module(ci_job_matrix)


@cache
def _tracked() -> tuple[str, ...]:
    out = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return tuple(out.stdout.split())


def _under(prefix: str) -> list[str]:
    prefix = prefix.rstrip("/") + "/"
    return [f for f in _tracked() if f.startswith(prefix)]


def _not_runtime_code(path: str) -> bool:
    """Tests, benchmarks and docs: the CLI does not run them."""
    parts = PurePosixPath(path).parts
    return (
        path.endswith(".md")
        or path.endswith("_test.go")
        or "tests" in parts
        or "testdata" in parts
        or "benches" in parts
        or any(p.endswith(".Tests") or p == "PiperPlus.Bench" for p in parts)
    )


def _rust_cli_crates() -> list[str]:
    """piper-plus-cli and every path dependency it builds, recursively."""
    seen: list[str] = []
    todo = [ROOT / "src/rust/piper-cli"]
    while todo:
        crate = todo.pop()
        rel = crate.resolve().relative_to(ROOT).as_posix()
        if rel in seen:
            continue
        seen.append(rel)
        manifest = tomllib.loads((crate / "Cargo.toml").read_text(encoding="utf-8"))
        tables = [
            manifest.get("dependencies", {}),
            manifest.get("build-dependencies", {}),
        ]
        tables += [
            t.get("dependencies", {}) for t in manifest.get("target", {}).values()
        ]
        for table in tables:
            for dep in table.values():
                if isinstance(dep, dict) and "path" in dep:
                    todo.append(crate / dep["path"])
    return seen


def _csharp_cli_inputs() -> list[str]:
    """PiperPlus.Cli, its project references, and the files they embed."""
    files: list[str] = []
    seen: set[Path] = set()
    todo = [ROOT / "src/csharp/PiperPlus.Cli/PiperPlus.Cli.csproj"]
    while todo:
        project = todo.pop().resolve()
        if project in seen:
            continue
        seen.add(project)
        files += _under(project.parent.relative_to(ROOT).as_posix())
        for item in ET.parse(project).getroot().iter():
            include = item.get("Include")
            if not include or item.tag not in {
                "ProjectReference",
                "EmbeddedResource",
                "Content",
                "Compile",
            }:
                continue
            target = (project.parent / include.replace("\\", "/")).resolve()
            if item.tag == "ProjectReference":
                todo.append(target)
            elif "*" not in include and target.is_file():
                files.append(target.relative_to(ROOT).as_posix())
    return files


def _cmake_inputs() -> list[str]:
    """CMake and the C++ sources the ``piper`` target builds.

    build-cli runs ``cmake --build --target piper`` and copies the binary, so
    the files cmake/Install.cmake names in install(FILES) are not read.
    """
    return ["CMakeLists.txt", *_under("cmake"), *_under("src/cpp")]


def _runtime_inputs() -> dict[str, list[str]]:
    rust = [f for crate in _rust_cli_crates() for f in _under(crate)]
    rust += ["src/rust/Cargo.toml", "src/rust/Cargo.lock"]
    return {
        "python": [*_under("src/python_run"), "VERSION"],
        "rust": rust,
        "go": _under("src/go"),
        "csharp": [*_csharp_cli_inputs(), "global.json"],
        "cpp": [*_cmake_inputs(), "VERSION"],
        "wasm": [
            *_under("src/wasm/openjtalk-web/src"),
            "src/wasm/openjtalk-web/package.json",
            *_under("src/wasm/g2p/src"),
            *_under("src/wasm/g2p/data"),
            "src/wasm/g2p/package.json",
        ],
    }


INPUTS = _runtime_inputs()


@cache
def _doc() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _infer_runtimes(event: str, files: list[str]) -> set[str] | None:
    """Runtimes whose ``infer`` job starts, or None when the workflow does not."""
    doc = _doc()
    if not ci_job_matrix.path_filter_passes(ci_job_matrix._triggers(doc)[event], files):
        return None
    warnings: list[str] = []
    jobs = ci_job_matrix._jobs_of(WORKFLOW, doc, event, {}, "", warnings, files)
    assert not warnings, warnings
    return {
        j.key.split("::infer (", 1)[1].rstrip(")") for j in jobs if "::infer (" in j.key
    }


def test_derived_inputs_reach_beyond_go_and_cpp():
    """The derivation itself found the crates and embedded files."""
    assert {
        "src/rust/piper-cli",
        "src/rust/piper-core",
        "src/rust/piper-plus-g2p",
    } <= set(_rust_cli_crates())
    assert "src/rust/piper-python" not in _rust_cli_crates()
    assert "src/rust/piper-plus-g2p/data/cmudict_data.json" in INPUTS["csharp"]
    assert any(f.startswith("src/csharp/PiperPlus.Core/") for f in INPUTS["csharp"])
    assert "cmake/PiperCommon.cmake" in INPUTS["cpp"]


@pytest.mark.parametrize("runtime", sorted(INPUTS))
@pytest.mark.parametrize("event", ["pull_request", "push"])
def test_every_runtime_input_starts_its_inference(runtime: str, event: str):
    missing = []
    for path in sorted(set(INPUTS[runtime])):
        if _not_runtime_code(path):
            continue
        started = _infer_runtimes(event, [path])
        if started is None or runtime not in started:
            missing.append(path)
    assert missing == [], (
        f"{event}: these {runtime} inputs do not start public-base-runtime.yml "
        f"infer ({runtime}); add them to on.{event}.paths"
        + (" and the dorny filter" if event == "pull_request" else "")
    )


@pytest.mark.parametrize("runtime", sorted(INPUTS))
def test_pull_request_runs_only_the_changed_runtime(runtime: str):
    """A runtime's own source does not start the other runtimes' inference."""
    own = [
        p
        for p in sorted(set(INPUTS[runtime]))
        if not _not_runtime_code(p)
        and not any(p in INPUTS[o] for o in INPUTS if o != runtime)
    ]
    assert own, runtime
    extra = {}
    for path in own:
        started = _infer_runtimes("pull_request", [path]) or set()
        if started - {runtime}:
            extra[path] = sorted(started - {runtime})
    assert extra == {}


def test_a_push_to_dev_runs_all_six():
    started = _infer_runtimes("push", ["src/rust/piper-core/src/lib.rs"])
    assert started == set(INPUTS)


@pytest.mark.parametrize(
    "path",
    [
        "src/python_run/tests/test_audio_result.py",
        "src/rust/piper-core/tests/test_streaming.rs",
        "src/csharp/PiperPlus.Core.Tests/PiperPlus.Core.Tests.csproj",
        "src/cpp/tests/CMakeLists.txt",
        "src/rust/piper-python/src/lib.rs",
        "src/wasm/openjtalk-web/test/js/test-audio-backend.js",
        "src/go/README.md",
    ],
)
def test_tests_and_unbuilt_code_do_not_start_the_workflow(path: str):
    assert (ROOT / path).exists(), path
    for event in ("pull_request", "push"):
        assert _infer_runtimes(event, [path]) is None, (event, path)


# ---------------------------------------------------------------------------
# Issue #1442: summarize compares the WAVs with scripts/audio_parity.py and
# hands its cells to scripts/onnx_compat_report.py; a push to dev and a
# dispatch also synthesize the pinned public models (a pull request only the
# base, as before).
# ---------------------------------------------------------------------------

SUMMARIZE_INPUTS = [
    "scripts/audio_parity.py",
    "docs/spec/audio-parity-contract.toml",
    "scripts/onnx_compat_report.py",
    "docs/spec/onnx-compat-matrix.toml",
]


def _steps(job: str) -> list[dict]:
    return _doc()["jobs"][job]["steps"]


def _step(job: str, needle: str) -> dict:
    found = [s for s in _steps(job) if needle in s.get("run", "")]
    assert len(found) == 1, (job, needle, found)
    return found[0]


@pytest.mark.parametrize("path", SUMMARIZE_INPUTS)
@pytest.mark.parametrize("event", ["pull_request", "push"])
def test_summarize_inputs_start_every_runtime(event: str, path: str):
    """summarize needs every runtime's WAVs, so its helpers are shared inputs."""
    assert _infer_runtimes(event, [path]) == set(INPUTS)


PUBLIC_ONLY_OUTSIDE_PR = "${{ github.event_name != 'pull_request' }}"


def test_prepare_fetches_the_public_models_outside_pull_requests():
    step = _step("prepare", "public_base_runtime.py prepare")
    assert step["env"]["PUBLIC_MODELS"] == PUBLIC_ONLY_OUTSIDE_PR
    assert 'if [ "$PUBLIC_MODELS" = true ]' in step["run"]
    assert "--public-models" in step["run"]


def test_every_public_model_signature_is_checked():
    step = _step("prepare", "check_onnx_inputs.py")
    assert "public_base_runtime.py variants" in step["run"]
    assert '--variant "$variant" "$model"' in step["run"]
    # Not piped: without pipefail a failing `variants` would check nothing.
    assert "variants.tsv" in step["run"] and "| while" not in step["run"]


def test_summarize_does_not_download_the_models():
    download = next(
        s
        for s in _steps("summarize")
        if s.get("uses", "").startswith("actions/download-artifact")
    )
    pattern = download["with"]["pattern"]
    assert not fnmatch.fnmatchcase("public-base-inputs", pattern)
    for runtime in INPUTS:
        assert fnmatch.fnmatchcase(f"public-base-{runtime}", pattern), runtime


def test_the_inputs_artifact_carries_the_public_models_once():
    upload = next(
        s
        for s in _steps("prepare")
        if s.get("uses", "").startswith("actions/upload-artifact")
    )
    assert "/tmp/public-base-inputs/public/" in upload["with"]["path"]
    # The runtimes download the models from this artifact, not from HF.
    infer_runs = " ".join(s.get("run", "") for s in _steps("infer"))
    assert "huggingface" not in infer_runs


def test_summarize_requires_the_public_models_outside_pull_requests():
    step = _step("summarize", "public_base_runtime.py summarize")
    assert step["env"]["PUBLIC_MODELS"] == PUBLIC_ONLY_OUTSIDE_PR
    assert "--public-models" in step["run"]
    assert "--results /tmp/onnx-compat-results.json" in step["run"]


def test_summarize_hands_its_cells_to_the_cell_report():
    step = _step("summarize", "scripts/onnx_compat_report.py")
    run = step["run"]
    assert "--producer public-base-runtime:summarize" in run
    assert "--extra-results /tmp/onnx-compat-results.json" in run
    assert '>> "$GITHUB_STEP_SUMMARY"' in run
    # The table is written even when summarize found a failure, and never
    # claims a cell on a pull request (the base only, often one runtime).
    assert step["if"] == ("${{ !cancelled() && github.event_name != 'pull_request' }}")
    assert "-f /tmp/onnx-compat-results.json" in run
    assert "--require-all" in run
    upload = [
        s
        for s in _steps("summarize")
        if s.get("uses", "").startswith("actions/upload-artifact")
    ]
    assert upload and "/tmp/onnx-compat-report.json" in upload[-1]["with"]["path"]
    assert upload[-1].get("if") == "always()"
