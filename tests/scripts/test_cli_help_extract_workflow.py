"""The CLI help drift workflow captures every runtime and blocks drift (#813)."""

import sys
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/cli-help-extract.yml"


def _workflow():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _steps(job):
    return {step.get("name", ""): step for step in job["steps"]}


def test_cpp_help_is_built_and_captured():
    """The C++ step was a stub that wrote an empty file (CAPTURE_FAILED). The
    CLI comes from ./.github/actions/build-cli (built, or restored from the
    build of the same sources; tests/scripts/test_build_cli_action.py)."""
    steps = _steps(_workflow()["jobs"]["extract"])
    build = steps["Build the runtime CLI"]
    assert build["uses"] == "./.github/actions/build-cli"
    assert not build.get("continue-on-error", False)
    capture = steps["Capture C++ --help"]
    assert capture["env"]["CLI"] == "${{ steps.build.outputs.executable }}"
    run = capture["run"]
    # The usage line prints argv[0]; the canonical says ./build/piper-plus.
    assert 'ln -sf "$CLI" build/piper-plus' in run
    assert "./build/piper-plus --help" in run
    assert ": > /tmp/cli-help/cpp-raw.txt" not in run
    assert not capture.get("continue-on-error", False)
    sanitize = steps["Sanitize"]["run"]
    assert "cpp)    src='./build/piper-plus --help'" in sanitize


@pytest.mark.parametrize(("runtime", "name"), [("rust", "Rust"), ("csharp", "C#"), ("go", "Go")])
def test_compiled_runtimes_capture_the_built_cli(runtime, name):
    step = _steps(_workflow()["jobs"]["extract"])[f"Capture {name} --help"]
    assert step["if"] == f"matrix.runtime == '{runtime}'"
    assert step["env"]["CLI"] == "${{ steps.build.outputs.command }}"
    assert f"$CLI --help > /tmp/cli-help/{runtime}-raw.txt 2>&1" in step["run"]


def test_capture_uses_an_english_ui_culture():
    """A Japanese UI culture localized the C# help headings (#813)."""
    env = _workflow()["jobs"]["extract"].get("env", {})
    assert env.get("LC_ALL") == "C.UTF-8"
    assert env.get("LANG") == "C.UTF-8"


def test_canonical_format_tests_run_in_the_workflow():
    """test_sanitize_cli_help.py checked the canonical header, but no CI job
    ran it, so header-less canonicals were merged (#813)."""
    job = _workflow()["jobs"]["drift-check"]
    commands = "\n".join(step.get("run", "") for step in job["steps"])
    assert "tests/scripts/test_sanitize_cli_help.py" in commands
    assert "tests/scripts/test_cli_help_extract_workflow.py" in commands


def test_drift_fails_pull_requests():
    """Drift was only reported (continue-on-error), so it reached dev."""
    steps = _steps(_workflow()["jobs"]["drift-check"])
    gate = steps["Fail on drift (pull request)"]
    assert gate["if"] == (
        "github.event_name == 'pull_request' && steps.diff.outputs.diff_count != '0'"
    )
    assert "exit 1" in gate["run"]


# -- Pull requests capture the runtimes they changed --------------------------

RUNTIMES = ("python", "rust", "csharp", "go", "wasm", "cpp")


def _ci_job_matrix():
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "ci_job_matrix", ROOT / "scripts" / "ci_job_matrix.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _started(event, files):
    jobs, warnings = _ci_job_matrix().expand(event, files=files)
    assert not warnings or all("cli-help-extract" not in w for w in warnings)
    return {
        j.key.split("::", 1)[1]
        for j in jobs
        if j.key.startswith("cli-help-extract.yml::extract")
    }


def test_each_runtime_filter_holds_its_canonical():
    """A capture is compared with that runtime's canonical only, so a pull
    request that edits one canonical must capture that runtime."""
    job = _workflow()["jobs"]["select"]
    step = next(s for s in job["steps"] if "dorny/paths-filter" in s.get("uses", ""))
    filters = yaml.safe_load(step["with"]["filters"])
    assert set(filters) == set(RUNTIMES)
    for runtime, patterns in filters.items():
        flat = [p for item in patterns for p in (item if isinstance(item, list) else [item])]
        assert f"docs/reference/cli-help/{runtime}.txt" in flat, runtime
        assert ".github/workflows/cli-help-extract.yml" in flat, runtime
        assert "scripts/sanitize_cli_help.py" in flat, runtime


def test_pull_request_captures_only_the_runtimes_it_changed():
    assert _started("pull_request", ["src/rust/piper-cli/src/main.rs"]) == {"extract (rust)"}
    assert _started("pull_request", ["src/cpp/main.cpp"]) == {"extract (cpp)"}
    assert _started("pull_request", ["docs/reference/cli-help/go.txt"]) == {"extract (go)"}
    every = {f"extract ({rt})" for rt in RUNTIMES}
    assert _started("pull_request", ["scripts/sanitize_cli_help_rules.toml"]) == every
    assert _started("workflow_dispatch", None) == every


def test_schedule_and_dispatch_capture_every_runtime():
    outputs = _workflow()["jobs"]["select"]["outputs"]["runtimes"]
    assert "github.event_name == 'pull_request'" in outputs
    for runtime in RUNTIMES:
        assert f'"{runtime}"' in outputs.split("||", 1)[1]
    matrix = _workflow()["jobs"]["extract"]["strategy"]["matrix"]["runtime"]
    assert matrix == "${{ fromJSON(needs.select.outputs.runtimes) }}"


# The diff step runs on ubuntu-latest. On Windows, `bash` may be the WSL shim,
# which cannot read the C:\\ temp paths these tests pass to it.
needs_posix_bash = pytest.mark.skipif(
    sys.platform == "win32", reason="the drift-check step runs on Linux only"
)


def _run_diff(tmp_path, selected, captures):
    """Run the drift-check diff script with `captures` as the artifacts."""
    import json
    import shutil
    import subprocess

    step = next(s for s in _workflow()["jobs"]["drift-check"]["steps"] if s.get("id") == "diff")
    assert step["env"]["SELECTED"] == "${{ needs.select.outputs.runtimes }}"
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    for runtime, text in captures.items():
        (downloads / f"{runtime}.txt").write_text(text, encoding="utf-8")
    script = (
        step["run"]
        .replace("/tmp/cli-help-downloads", str(downloads))
        .replace("/tmp/cli-help-drift-report.md", str(tmp_path / "report.md"))
        .replace("/tmp/diff-", str(tmp_path / "diff-"))
    )
    output = tmp_path / "output"
    output.touch()
    bash = shutil.which("bash")
    assert bash
    subprocess.run(
        [bash, "-c", script],
        cwd=ROOT,
        check=True,
        capture_output=True,
        env={
            "PATH": "/usr/bin:/bin",
            "SELECTED": json.dumps(selected),
            "GITHUB_OUTPUT": str(output),
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        },
    )
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    return output.read_text(encoding="utf-8").strip(), report


def _canonical(runtime):
    return (ROOT / "docs/reference/cli-help" / f"{runtime}.txt").read_text(encoding="utf-8")


@needs_posix_bash
def test_unselected_runtimes_are_not_drift(tmp_path):
    out, report = _run_diff(tmp_path, ["rust"], {"rust": _canonical("rust")})
    assert out == "diff_count=0"
    assert "| `rust` | OK |" in report
    for runtime in set(RUNTIMES) - {"rust"}:
        assert f"| `{runtime}` | NOT_RUN |" in report


@needs_posix_bash
def test_selected_runtime_without_capture_or_with_drift_fails(tmp_path):
    out, report = _run_diff(
        tmp_path, ["rust", "go"], {"rust": _canonical("rust") + "extra\n"}
    )
    assert out == "diff_count=2"
    assert "| `rust` | **DRIFT** |" in report
    assert "| `go` | **CAPTURE_FAILED** |" in report
    assert "| `cpp` | NOT_RUN |" in report
