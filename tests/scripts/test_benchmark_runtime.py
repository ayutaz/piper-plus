"""Tests for scripts/benchmark_runtime.py and the multi-runtime-rtf workflow.

The wasm cell pointed at ``bin/piper-plus.js``, which does not exist, and the
benchmark step ended in ``|| echo "::warning::..."``: every wasm run failed
(6 of 6 measured) and every one was green. The Node bin
(``bin/piper-cli.js``) has no G2P and reads phoneme_ids JSONL only, so the
harness phonemizes the text for that runtime and pipes the ids.
"""

from __future__ import annotations

import fnmatch
import importlib.util
import json
import re
import shlex
import sys
from pathlib import Path

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "benchmark_runtime.py"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "multi-runtime-rtf.yml"
MODEL = REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx"
CONFIG = REPO_ROOT / "test" / "models" / "multilingual-test-medium.onnx.json"


def _load_module():
    spec = importlib.util.spec_from_file_location("benchmark_runtime", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["benchmark_runtime"] = module
    spec.loader.exec_module(module)
    return module


bench = _load_module()


def test_wasm_cell_pipes_phoneme_ids_on_stdin(tmp_path):
    payload = json.dumps({"phoneme_ids": [1, 8, 2], "language_id": 1})
    argv, stdin = bench._build_cmd(
        ["node", "bin/piper-cli.js"],
        "wasm",
        "model.onnx",
        "model.onnx.json",
        tmp_path / "out.wav",
        payload,
    )
    assert argv == [
        "node",
        "bin/piper-cli.js",
        "--model",
        "model.onnx",
        "--config",
        "model.onnx.json",
        "--output-file",
        str(tmp_path / "out.wav"),
        "--json-input",
    ]
    assert stdin == payload


def test_text_runtimes_still_receive_text(tmp_path):
    argv, stdin = bench._build_cmd(
        ["piper-plus-cli"], "rust", "m.onnx", "m.json", tmp_path / "o.wav", "Hi."
    )
    assert argv[-2:] == ["--text", "Hi."]
    assert stdin is None


def test_jsonl_runtime_requires_config():
    with pytest.raises(SystemExit, match="--config"):
        bench._phoneme_jsonl(str(MODEL), None, "Hello.")


def test_phoneme_jsonl_reads_the_text_as_english():
    pytest.importorskip("piper_plus")
    line = json.loads(bench._phoneme_jsonl(str(MODEL), str(CONFIG), "Hello there."))
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    assert line["language_id"] == config["language_id_map"]["en"]
    ids = line["phoneme_ids"]
    bos, eos = config["phoneme_id_map"]["^"][0], config["phoneme_id_map"]["$"][0]
    assert ids[0] == bos and ids[-1] == eos
    assert len(ids) > 10


def test_phoneme_jsonl_joins_every_sentence():
    """The Node bin writes each JSONL line to --output-file, so the last line
    would overwrite the others: one line carries every sentence."""
    pytest.importorskip("piper_plus")
    one = json.loads(bench._phoneme_jsonl(str(MODEL), str(CONFIG), "Hello there."))
    two = json.loads(
        bench._phoneme_jsonl(str(MODEL), str(CONFIG), "Hello there. Hello there.")
    )
    assert len(two["phoneme_ids"]) == 2 * len(one["phoneme_ids"])


def test_result_records_whether_g2p_is_timed():
    assert bench.RUNTIME_PROFILES["wasm"]["g2p_in_timing"] is False
    for runtime in ("python", "rust", "go", "csharp", "cpp"):
        assert bench.RUNTIME_PROFILES[runtime]["g2p_in_timing"] is True


def test_compiled_cells_build_their_cli_through_the_shared_action(workflow):
    """The rust / go / csharp / cpp cells take their CLI from
    ./.github/actions/build-cli (tests/scripts/test_build_cli_action.py),
    which public-base-runtime.yml and cli-help-extract.yml also use: one
    cached binary per set of sources instead of three builds."""
    steps = workflow["jobs"]["benchmark"]["steps"]
    build = next(s for s in steps if s.get("uses") == "./.github/actions/build-cli")
    assert build["id"] == "build"
    assert build["if"] == "matrix.runtime != 'python' && matrix.runtime != 'wasm'"
    assert build["with"]["runtime"] == "${{ matrix.runtime }}"
    cli = next(s for s in steps if s.get("id") == "cli")
    assert cli["env"]["BUILT_CLI"] == "${{ steps.build.outputs.command }}"
    for runtime in ("rust", "go", "csharp", "cpp"):
        assert _cli_commands(workflow["jobs"]["benchmark"])[runtime] == "$BUILT_CLI"
    runs = "\n".join(str(s.get("run", "")) for s in steps)
    for build_command in ("cargo build", "go build", "dotnet build", "cmake --build"):
        assert build_command not in runs, build_command


def test_only_the_python_and_wasm_cells_install_the_project(workflow):
    """The harness is stdlib-only; `uv sync --extra inference` pulls torch and
    took 0.4-0.8 min in every compiled-runtime job. The python cell runs
    piper_plus and the wasm cell phonemizes with it, so both keep it."""
    steps = workflow["jobs"]["benchmark"]["steps"]
    by_name = {s.get("name"): s for s in steps}
    project = "matrix.runtime == 'python' || matrix.runtime == 'wasm'"
    assert by_name["Install harness deps (inference + onnxruntime)"]["if"] == project
    assert by_name["Fetch pinned NLTK data"]["if"] == project
    resolve = next(s for s in steps if s.get("id") == "cli")["run"]
    assert 'python | wasm) echo "harness=uv run python"' in resolve
    assert '*) echo "harness=uv run --no-project python"' in resolve
    for step in steps:
        if step.get("name", "").startswith("Run benchmark"):
            assert step["run"].lstrip().startswith(
                "${{ steps.cli.outputs.harness }} scripts/benchmark_runtime.py"
            ), step["name"]
    # Nothing but the standard library at import time.
    tree = SCRIPT.read_text(encoding="utf-8")
    top_level = re.findall(r"^(?:import|from) (\w+)", tree, re.M)
    assert set(top_level) <= set(sys.stdlib_module_names) | {"__future__"}, top_level


# ---------------------------------------------------------------------------
# Workflow contract
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _cli_commands(job: dict) -> dict[str, str]:
    step = next(s for s in job["steps"] if s.get("id") == "cli")
    return dict(re.findall(r"^\s*(\w+)\)\s*\n\s*.*?echo \"cmd=([^\"]+)\"", step["run"], re.M | re.S))


def _workflow_triggers(workflow: dict) -> dict:
    # PyYAML 5/6 parses the YAML 1.1 key ``on`` as True.
    return workflow.get("on", workflow.get(True, {}))


def _path_filter_covers(path: str, filters: list[str]) -> bool:
    return any(fnmatch.fnmatch(path, pattern) for pattern in filters)


RTF_TRIGGER_PATHS = [
    "pyproject.toml",
    "uv.lock",
    "src/python/pyproject.toml",
    "src/python/g2p/piper_plus_g2p/__init__.py",
    "src/python_run/setup.py",
    "src/rust/Cargo.toml",
    "src/rust/Cargo.lock",
    "src/go/go.mod",
    "src/csharp/PiperPlus.sln",
    "src/cpp/piper.cpp",
    "src/wasm/openjtalk-web/package-lock.json",
    "CMakeLists.txt",
    "VERSION",
    "cmake/ExternalDeps.cmake",
    "scripts/benchmark_runtime.py",
    "scripts/install_onnxruntime_nuget.sh",
    "tests/fixtures/benchmark-texts.json",
    "tests/fixtures/multi-runtime-rtf-baseline.json",
    "test/models/multilingual-test-medium.onnx",
    "test/models/multilingual-test-medium.onnx.json",
    ".github/workflows/multi-runtime-rtf.yml",
]


def test_every_cell_command_points_at_a_file_that_exists(workflow):
    commands = _cli_commands(workflow["jobs"]["benchmark"])
    assert set(commands) == set(bench.RUNTIME_PROFILES)
    wasm = shlex.split(commands["wasm"])
    assert wasm[0] == "node"
    assert (REPO_ROOT / wasm[1]).is_file(), wasm[1]


def test_a_failed_cell_fails_the_job(workflow):
    """Regressions stay warn-only until the baseline is calibrated, but a
    cell that cannot run at all is a broken harness and must be red."""
    job = workflow["jobs"]["benchmark"]
    assert "continue-on-error" not in job
    for step in job["steps"]:
        assert "continue-on-error" not in step, step.get("name")
    # One step per text length; each must fail on its own.
    runs = {
        s["name"]: s["run"]
        for s in job["steps"]
        if s.get("name", "").startswith("Run benchmark")
    }
    assert sorted(runs) == [
        "Run benchmark (long)",
        "Run benchmark (medium)",
        "Run benchmark (short)",
    ]
    for name, run in runs.items():
        text = name.split("(")[1].rstrip(")")
        assert f"--text-key {text} " in run, name
        assert "|| echo" not in run, name
        assert "|| true" not in run, name


def test_rtf_triggers_cover_runtime_inputs_and_schedule(workflow):
    triggers = _workflow_triggers(workflow)
    # Warn-only, so it decides no merge: a push to dev, the schedule and
    # workflow_dispatch measure; pull requests do not
    # (docs/ci/pr-vs-dev-matrix.md, "PR では回さない workflow").
    assert "pull_request" not in triggers
    assert triggers["push"]["branches"] == ["dev"]
    assert triggers["schedule"] == [{"cron": "30 1 * * 1"}]
    assert "workflow_dispatch" in triggers

    filters = triggers["push"]["paths"]
    missing = [
        path
        for path in RTF_TRIGGER_PATHS
        if not _path_filter_covers(path, filters)
    ]
    assert not missing, f"push path filter misses {missing}"
    assert not _path_filter_covers("README.md", filters)


def test_rtf_measures_every_runtime_on_every_run(workflow):
    """No pull request run picks runtimes any more: every run measures all
    six, and the aggregate requires the four non-best-effort ones."""
    matrix = workflow["jobs"]["benchmark"]["strategy"]["matrix"]["runtime"]
    assert matrix == ["python", "rust", "go", "csharp", "cpp", "wasm"]
    assert "select" not in workflow["jobs"]
    aggregate = workflow["jobs"]["aggregate"]
    assert aggregate["if"] == "${{ !cancelled() }}"
    check = next(
        s for s in aggregate["steps"] if s.get("name") == "Check required runtime measurements"
    )
    assert 'REQUIRED = ["python", "rust", "go", "csharp"]' in check["run"]


def test_rtf_measurement_inputs_remain_fixed(workflow):
    benchmark_steps = [
        step["run"]
        for step in workflow["jobs"]["benchmark"]["steps"]
        if step.get("name", "").startswith("Run benchmark")
    ]
    assert len(benchmark_steps) == 3
    assert all("--runs 30" in run and "--warmup 5" in run for run in benchmark_steps)
    assert "tests/fixtures/multi-runtime-rtf-baseline.json" in " ".join(
        step.get("run", "") for step in workflow["jobs"]["aggregate"]["steps"]
    )


def test_rtf_pages_publish_on_dev_push_and_schedule_only(workflow):
    aggregate = workflow["jobs"]["aggregate"]
    html_step = next(
        step for step in aggregate["steps"] if step.get("name") == "Generate multi-runtime RTF HTML"
    )
    publish_step = next(
        step
        for step in aggregate["steps"]
        if step.get("name") == "Publish to gh-pages (dev/bench/multi-runtime/index.html)"
    )
    for step in (html_step, publish_step):
        condition = step["if"]
        assert "github.event_name == 'schedule'" in condition
        assert "github.event_name == 'push'" in condition
        assert "github.ref == 'refs/heads/dev'" in condition
        assert "workflow_dispatch" not in condition

    baseline_step = next(
        step
        for step in aggregate["steps"]
        if step.get("name") == "Initialize baseline (workflow_dispatch only)"
    )
    assert "github.event_name == 'workflow_dispatch'" in baseline_step["if"]
