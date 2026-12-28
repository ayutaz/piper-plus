"""runtime-parity-deep.yml runs every case of the ONNX compatibility fixture
on six runtimes and judges the cells against the matrix (Issue #1442).

Until #1442 each dump job synthesized one fixed line of 70 phoneme IDs
(``deterministic_phoneme_ids.jsonl``) with one model, so the gate could not
see a runtime that dropped ``speaker_embedding``, ``sid`` or prosody, read a
streaming chunk wrong, or diverged in its G2P. Now every dump runs all cases
of ``tests/fixtures/audio-corpus/parity/onnx_compat_cases.json`` through
``scripts/onnx_parity_driver.py`` (WASM: the npm package's public API in
``src/wasm/openjtalk-web/scripts/onnx-parity-runtime.mjs``) and the compare
job judges every (model, runtime, check) cell of
``docs/spec/onnx-compat-matrix.toml`` with ``scripts/onnx_compat_report.py
--require-all``: a runtime without a dump is ``unverified`` and fails.

The scales come from the fixture (noise 0 for every case: the default noise
draws random numbers per runtime and leaves 0.19 dB SNR), so the workflow
must not pass its own. A same-repository pull request runs these jobs on
CircleCI (``bundle-cross-runtime``), which runs the same steps read from this
workflow, so the CircleCI job only needs the tools those steps expect.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from functools import cache
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "runtime-parity-deep.yml"
CIRCLE = ROOT / ".circleci" / "pr-offload.yml"
OFFLOAD = ROOT / ".circleci" / "offload.toml"

CASES = "tests/fixtures/audio-corpus/parity/onnx_compat_cases.json"
MATRIX = "docs/spec/onnx-compat-matrix.toml"
CONTRACT = "docs/spec/audio-parity-contract.toml"
DRIVER = "scripts/onnx_parity_driver.py"
REPORT = "scripts/onnx_compat_report.py"
WASM_RUNNER = "src/wasm/openjtalk-web/scripts/onnx-parity-runtime.mjs"
PRODUCER = "runtime-parity-deep:compare"

DRIVER_RUNTIMES = ("python", "rust", "go", "csharp", "cpp")
RUNTIMES = (*DRIVER_RUNTIMES, "wasm")
# go-ci.yml's `openjtalk` job builds OpenJTalk with this script and keeps it
# in the Actions cache under this key and path; the parity dumps restore the
# same entry (saved on dev only), so the build runs once for both workflows.
OPENJTALK_CACHE_KEY = (
    "openjtalk-${{ runner.os }}-${{ hashFiles('src/go/scripts/build-openjtalk.sh') }}"
)
OPENJTALK_CACHE_PATH = "${{ runner.temp }}/openjtalk"


@cache
def _doc() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _on() -> dict:
    doc = _doc()
    # PyYAML reads the bare key `on` as True.
    return doc.get("on", doc.get(True))


def _job(name: str) -> dict:
    return _doc()["jobs"][name]


def _steps(name: str) -> list[dict]:
    return _job(name)["steps"]


def _script(name: str) -> str:
    """Every `run:` of a job, with line continuations joined."""
    text = "\n".join(str(step.get("run", "")) for step in _steps(name))
    return re.sub(r"\\\n\s*", " ", text)


def _uses(name: str) -> list[str]:
    return [str(step["uses"]) for step in _steps(name) if "uses" in step]


def _commands(name: str, script: str) -> list[str]:
    """The command lines of a job that call ``script``."""
    return [line for line in _script(name).splitlines() if script in line]


# ---------------------------------------------------------------------------
# The six dumps run every case.
# ---------------------------------------------------------------------------


def test_workflow_has_a_dump_job_per_runtime_and_a_compare_job():
    jobs = set(_doc()["jobs"])
    assert {f"dump-{r}" for r in RUNTIMES} | {"compare"} == jobs


def test_cases_and_scripts_are_named_once_in_the_workflow_env():
    env = _doc()["env"]
    assert env["CASES"] == CASES
    # The single-line fixture of #1068 is lang-ja of the new fixture now.
    assert "FIXTURE" not in env
    assert "deterministic_phoneme_ids" not in WORKFLOW.read_text(encoding="utf-8")


@pytest.mark.parametrize("runtime", DRIVER_RUNTIMES)
def test_driver_dump_runs_every_case_of_the_fixture(runtime):
    lines = [
        line
        for line in _commands(f"dump-{runtime}", DRIVER)
        if re.search(rf"{re.escape(DRIVER)}\s+run\b", line)
    ]
    assert len(lines) == 1, lines
    line = lines[0]
    assert f"--runtime {runtime}" in line
    assert '--cases "$CASES"' in line
    assert f"--out /tmp/parity/{runtime}" in line
    assert "--executable" in line
    assert '--commit "$GITHUB_SHA"' in line
    # Every case: a dump that narrows the cases leaves cells unverified.
    for narrowing in ("--groups", "--keys", "--dry-run"):
        assert narrowing not in line, f"dump-{runtime} narrows the cases: {line}"


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_every_dump_validates_its_dump_against_the_schema(runtime):
    lines = [
        line
        for line in _commands(f"dump-{runtime}", DRIVER)
        if "validate-dump" in line
    ]
    assert lines, f"dump-{runtime} does not run {DRIVER} validate-dump"
    assert f"/tmp/parity/{runtime}" in lines[0]
    assert '--cases "$CASES"' in lines[0]


def test_wasm_dump_runs_the_npm_package_runner_not_the_bin():
    """bin/piper-cli.js reads JSONL only (no text, no streaming, no timing)
    and zero-filled speaker_embedding; the runner goes through the public
    API, as public-base-runtime.mjs does."""
    script = _script("dump-wasm")
    lines = [line for line in script.splitlines() if WASM_RUNNER in line]
    assert len(lines) == 1, lines
    line = lines[0]
    assert line.lstrip().startswith("node ")
    assert '--cases "$CASES"' in line
    assert "--out /tmp/parity/wasm" in line
    assert '--commit "$GITHUB_SHA"' in line
    assert "bin/piper-cli.js" not in script


def _step_index(name: str, predicate) -> int:
    (index,) = [i for i, step in enumerate(_steps(name)) if predicate(step)]
    return index


def test_wasm_dump_builds_the_rust_wasm_g2p_and_hands_it_to_the_runner():
    """Without --wasm-g2p the runner looks for dist/rust-wasm, which no step
    builds, and skips the Japanese and Chinese end-to-end cases (#1442). The
    job builds piper-wasm with the multilingual feature, as the multilingual
    variant of build-wasm-reusable.yml, and passes the output directory."""
    steps = _steps("dump-wasm")
    toolchain = [s for s in steps if str(s.get("uses", "")).startswith("dtolnay/rust-toolchain@")]
    assert len(toolchain) == 1
    assert "wasm32-unknown-unknown" in str(toolchain[0]["with"]["targets"])
    install = [s for s in steps if str(s.get("uses", "")).startswith("taiki-e/install-action@")]
    assert len(install) == 1
    assert install[0]["with"]["tool"] == "wasm-pack@0.15.0"
    (cache_step,) = [s for s in steps if str(s.get("uses", "")).startswith("Swatinem/rust-cache@")]
    assert cache_step["with"]["shared-key"] == "wasm-release"
    assert cache_step["with"]["save-if"] is False
    build = [s for s in steps if "wasm-pack build" in str(s.get("run", ""))]
    assert len(build) == 1
    assert build[0]["working-directory"] == "src/rust/piper-wasm"
    command = build[0]["run"]
    assert "--target web" in command and "--release" in command
    assert re.search(r"--\s+--features multilingual\b", command), command
    out = re.search(r"--out-dir (\S+)", command)
    assert out, command
    (line,) = _commands("dump-wasm", WASM_RUNNER)
    assert f"--wasm-g2p {out.group(1)}" in line
    built = _step_index("dump-wasm", lambda s: "wasm-pack build" in str(s.get("run", "")))
    synth = _step_index("dump-wasm", lambda s: WASM_RUNNER in str(s.get("run", "")))
    assert built < synth


def test_cpp_dump_builds_the_target_that_extracts_the_post9_dictionary():
    """`make piper` alone does not run openjtalk_dic_download (no target
    depends on it), and the synthesis step stops on a missing
    build/share/open_jtalk/dic/sys.dic (run 52248703971)."""
    cmake = (ROOT / "cmake/ExternalDeps.cmake").read_text(encoding="utf-8")
    assert "openjtalk_dic_download" in cmake
    assert '"${CMAKE_CURRENT_BINARY_DIR}/share/open_jtalk/dic"' in cmake
    (build,) = [s for s in _steps("dump-cpp") if s.get("name") == "cmake configure + build piper"]
    make = [line for line in build["run"].splitlines() if line.strip().startswith("make ")]
    assert len(make) == 1, make
    assert {"piper", "openjtalk_dic_download"} <= set(make[0].split()), make[0]


_FAKE_NODE = """#!/bin/sh
# Stands in for node: writes report.json with the statuses in FAKE_STATUSES
# to the --out directory and exits FAKE_RC.
out=""
while [ $# -gt 0 ]; do
  if [ "$1" = "--out" ]; then out="$2"; fi
  shift
done
if [ -n "$FAKE_STATUSES" ]; then
  mkdir -p "$out"
  python3 - "$out/report.json" "$FAKE_STATUSES" <<'PY'
import json, sys
statuses = sys.argv[2].split(",")
json.dump({"cases": [{"key": f"c{i}", "status": s} for i, s in enumerate(statuses)]},
          open(sys.argv[1], "w"))
PY
fi
exit "$FAKE_RC"
"""


def _run_the_wasm_synthesis_step(tmp_path, rc, statuses):
    (step,) = [
        s for s in _steps("dump-wasm") if WASM_RUNNER in str(s.get("run", ""))
    ]
    out = tmp_path / "parity-wasm"
    script = step["run"].replace("/tmp/parity/wasm", str(out))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    node = bin_dir / "node"
    node.write_text(_FAKE_NODE, encoding="utf-8")
    node.chmod(0o755)
    python = bin_dir / "python"
    python.symlink_to(sys.executable)
    step_file = tmp_path / "synthesize.sh"
    step_file.write_text(script, encoding="utf-8")
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        "CASES": CASES,
        "GITHUB_SHA": "0" * 40,
        "FAKE_RC": str(rc),
        "FAKE_STATUSES": statuses,
    }
    return subprocess.run(
        ["bash", "-e", str(step_file)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


@pytest.mark.skipif(os.name == "nt", reason="runs the step's bash script")
@pytest.mark.parametrize(
    ("rc", "statuses", "passes"),
    (
        (0, "ok,ok", True),
        # A case the API cannot run (speaker id 1): compare judges it.
        (1, "ok,skipped,skipped", True),
        (1, "ok,failed", False),
        (1, "ok,skipped,failed", False),
        # No report, or a non-zero exit with nothing skipped.
        (1, "", False),
        (1, "ok,ok", False),
    ),
)
def test_wasm_synthesis_step_fails_only_on_a_failed_case(tmp_path, rc, statuses, passes):
    """The runner exits 1 on a skipped case too (run 52248703971: the three
    speaker_id 1 cases); the step passes it on to compare and fails on a
    failed case or a missing report."""
    done = _run_the_wasm_synthesis_step(tmp_path, rc, statuses)
    assert (done.returncode == 0) is passes, done.stdout + done.stderr
    if passes and rc:
        assert "skipped, judged by compare" in done.stdout


def test_wasm_dump_runs_the_runner_tests_before_the_dump():
    """The runner's node:test file is run by this job (the orphan-test-files
    gate), before the runner writes the dump."""
    tested = _step_index(
        "dump-wasm",
        lambda s: "node --test test/js/test-onnx-parity-runtime.js" in str(s.get("run", "")),
    )
    synth = _step_index("dump-wasm", lambda s: WASM_RUNNER in str(s.get("run", "")))
    installed = _step_index("dump-wasm", lambda s: "npm ci" in str(s.get("run", "")))
    assert installed < tested < synth


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_scales_come_from_the_fixture(runtime):
    """noise 0, length 1 and no sentence silence are the fixture's defaults
    (length-ja alone uses 1.3); a flag here would override every case."""
    script = _script(f"dump-{runtime}")
    for flag in ("noise-scale", "noise_scale", "noise-w", "noise_w",
                 "length-scale", "length_scale", "sentence-silence",
                 "sentence_silence"):
        assert f"--{flag}" not in script, f"dump-{runtime} passes --{flag}"


def _load_driver():
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "onnx_parity_driver_for_workflow", ROOT / DRIVER
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("runtime", DRIVER_RUNTIMES)
def test_the_dump_command_runs_every_case_with_zero_noise(
    runtime, tmp_path, capsys
):
    """Default noise_scale / noise_w draw random numbers per runtime, so the
    outputs can never match. The dump command of the workflow passes noise 0,
    no sentence silence and the case's length scale to the CLI for every case
    of the fixture. The driver runs as written in the workflow, with an
    absent executable: each case fails to start, and report.json still
    records the command it would have run."""
    import json
    import shlex

    (line,) = [
        line
        for line in _commands(f"dump-{runtime}", DRIVER)
        if re.search(rf"{re.escape(DRIVER)}\s+run\b", line)
    ]
    line = (
        line.replace('"$CASES"', shlex.quote((ROOT / CASES).as_posix()))
        .replace('"$GITHUB_SHA"', "0" * 40)
        .replace("$GITHUB_WORKSPACE", ROOT.as_posix())
    )
    assert "$" not in line, line
    argv = shlex.split(line)
    argv = argv[argv.index(DRIVER) + 1 :]
    out = tmp_path / runtime
    argv[argv.index("--out") + 1] = str(out)
    argv[argv.index("--executable") + 1] = str(tmp_path / "absent-cli")

    assert _load_driver().main(argv) == 1
    capsys.readouterr()
    plan = json.loads((out / "report.json").read_text(encoding="utf-8"))["cases"]
    assert all(str(e["reason"]).startswith("could not start") for e in plan), plan
    cases = json.loads((ROOT / CASES).read_text(encoding="utf-8"))["cases"]
    assert [entry["key"] for entry in plan] == [case["key"] for case in cases]

    def flag(name: str) -> str:
        return "--" + (name if runtime == "cpp" else name.replace("_", "-"))

    for entry, case in zip(plan, cases):
        cmd = entry["command"]
        values = {
            name: float(cmd[cmd.index(flag(name)) + 1])
            for name in ("noise_scale", "noise_w", "length_scale", "sentence_silence")
        }
        assert values == {
            "noise_scale": 0.0,
            "noise_w": 0.0,
            "length_scale": case["scales"]["length_scale"],
            "sentence_silence": 0.0,
        }, (runtime, case["key"], cmd)


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_every_dump_uploads_its_dump_even_when_a_case_failed(runtime):
    """The driver writes report.json and exits 1 when a case failed; the
    compare job still needs that dump to report which cells failed."""
    uploads = [
        step for step in _steps(f"dump-{runtime}")
        if str(step.get("uses", "")).startswith("actions/upload-artifact@")
    ]
    assert len(uploads) == 1
    step = uploads[0]
    assert step.get("if") == "always()"
    assert step["with"]["name"] == f"onnx-compat-dump-{runtime}"
    assert step["with"]["path"] == f"/tmp/parity/{runtime}"


# ---------------------------------------------------------------------------
# The dictionaries of the E2E cases (text -> each runtime's G2P).
# ---------------------------------------------------------------------------


def test_python_dump_fetches_the_pinned_nltk_data_for_english():
    assert "./.github/actions/nltk-data" in _uses("dump-python")


def _restores_openjtalk(name: str) -> list[dict]:
    return [
        step for step in _steps(name)
        if str(step.get("uses", "")).startswith("actions/cache/restore@")
        and step["with"]["key"] == OPENJTALK_CACHE_KEY
        and step["with"]["path"] == OPENJTALK_CACHE_PATH
    ]


def test_go_dump_builds_the_japanese_engine_with_the_go_ci_openjtalk_cache():
    """Without the `openjtalk` build tag the Go CLI refuses Japanese text."""
    assert _restores_openjtalk("dump-go")
    script = _script("dump-go")
    assert "scripts/build-openjtalk.sh" in script
    assert re.search(r"go build -tags openjtalk\b", script)
    saves = [
        step for step in _steps("dump-go")
        if str(step.get("uses", "")).startswith("actions/cache/save@")
    ]
    assert saves and all(
        "github.ref == 'refs/heads/dev'" in str(step.get("if", "")) for step in saves
    )


def test_csharp_dump_reads_the_same_post9_dictionary():
    assert _restores_openjtalk("dump-csharp")
    assert "OPENJTALK_DICTIONARY_PATH" in _script("dump-csharp")


@pytest.mark.parametrize("runtime", ("go", "cpp"))
def test_go_and_cpp_find_the_canonical_cmudict_and_pinyin(runtime):
    """Go and C++ read cmudict_data.json / pinyin_*.json from disk (Rust and
    C# embed them); PIPER_PLUS_DICTIONARIES_PATH points at the canonical copy."""
    script = _script(f"dump-{runtime}")
    assert "PIPER_PLUS_DICTIONARIES_PATH" in script
    assert "src/rust/piper-plus-g2p/data" in script
    assert "OPENJTALK_DICTIONARY_PATH" in script


# ---------------------------------------------------------------------------
# compare judges every cell.
# ---------------------------------------------------------------------------


def test_compare_needs_all_six_dumps_and_runs_after_a_failed_one():
    job = _job("compare")
    assert sorted(job["needs"]) == sorted(f"dump-{r}" for r in RUNTIMES)
    assert "!cancelled()" in job["if"]


def test_compare_checks_the_matrix_before_reading_audio():
    lines = _commands("compare", REPORT)
    assert any("check-matrix" in line for line in lines), lines


def test_compare_judges_every_runtime_with_the_report_script():
    lines = [
        line for line in _commands("compare", REPORT) if "check-matrix" not in line
    ]
    assert len(lines) == 1, lines
    line = lines[0]
    assert "--require-all" in line
    assert "--runtimes" not in line
    assert f"--producer {PRODUCER}" in line
    assert '--cases "$CASES"' in line
    assert f"--matrix {MATRIX}" in line
    assert f"--contract {CONTRACT}" in line
    assert "--dumps" in line
    assert "--markdown" in line
    # The old one-WAV-per-runtime comparison is replaced, not run beside it.
    assert "audio_parity.py compare" not in _script("compare")


_STUB_REPORT = """\
printf '%s\\n' "$@" > "$STUB_ARGS"
while [ $# -gt 0 ]; do
  if [ "$1" = "--markdown" ]; then printf 'stub report\\n' > "$2"; fi
  shift
done
exit "$STUB_RC"
"""


def _run_the_judge_step(tmp_path: Path, rc: int, dumps: tuple[str, ...]):
    """Run the `run:` of the step that calls the report, as Actions does
    (bash -e), with the report replaced by a stub exiting ``rc`` and /tmp
    moved under ``tmp_path``."""
    import subprocess

    (step,) = [
        step for step in _steps("compare")
        if REPORT in str(step.get("run", ""))
        and "check-matrix" not in str(step["run"])
    ]
    script = str(step["run"])
    call = f"python {REPORT}"
    assert script.count(call) == 1, script
    script = script.replace(call, 'bash "$STUB_REPORT"')
    script = script.replace("/tmp/parity", f"{tmp_path.as_posix()}/parity")
    assert "/tmp/" not in script.replace(tmp_path.as_posix(), ""), script

    for runtime in dumps:
        dump = tmp_path / "parity-artifacts" / f"onnx-compat-dump-{runtime}"
        dump.mkdir(parents=True)
        (dump / "report.json").write_text("{}", encoding="utf-8")
    stub = tmp_path / "stub-report.sh"
    stub.write_text(_STUB_REPORT, encoding="utf-8")
    args = tmp_path / "stub-args.txt"
    step_file = tmp_path / "judge.sh"
    step_file.write_text(script, encoding="utf-8")
    env = {
        "PATH": os.environ.get("PATH", ""),
        **{k: str(v) for k, v in step.get("env", {}).items()},
        "CASES": CASES,
        "GITHUB_SHA": "0" * 40,
        "GITHUB_EVENT_NAME": "push",
        "STUB_REPORT": str(stub),
        "STUB_RC": str(rc),
        "STUB_ARGS": str(args),
    }
    done = subprocess.run(
        ["bash", "-e", str(step_file)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    passed = args.read_text(encoding="utf-8").splitlines() if args.exists() else None
    return done, passed


@pytest.mark.skipif(os.name == "nt", reason="runs the step's bash script")
@pytest.mark.parametrize("rc", (0, 1, 2))
def test_the_judge_step_fails_the_job_when_the_report_fails(tmp_path, rc):
    """The report exits 1 on a failed or unverified cell (a mismatch, or a
    runtime without a dump under --require-all) and 2 on a broken input.
    The step prints the markdown before it exits, and must exit with the
    report's code, not 0."""
    done, passed = _run_the_judge_step(tmp_path, rc, ("python", "rust"))
    assert done.returncode == rc, done.stdout + done.stderr
    assert "stub report" in done.stdout
    assert passed is not None
    dumps = passed[passed.index("--dumps") + 1 : passed.index("--producer")]
    assert [Path(d).name for d in dumps] == [
        "onnx-compat-dump-python",
        "onnx-compat-dump-rust",
    ]


@pytest.mark.skipif(os.name == "nt", reason="runs the step's bash script")
def test_the_judge_step_fails_when_no_runtime_dumped(tmp_path):
    done, passed = _run_the_judge_step(tmp_path, 0, ())
    assert done.returncode == 1, done.stdout + done.stderr
    assert passed is None


def test_compare_downloads_the_dumps_and_keeps_the_report():
    downloads = [
        step for step in _steps("compare")
        if str(step.get("uses", "")).startswith("actions/download-artifact@")
    ]
    assert len(downloads) == 1
    assert downloads[0]["with"]["pattern"] == "onnx-compat-dump-*"
    uploads = [
        step for step in _steps("compare")
        if str(step.get("uses", "")).startswith("actions/upload-artifact@")
    ]
    assert uploads and uploads[0].get("if") == "always()"
    assert "onnx-compat-report.json" in uploads[0]["with"]["path"]


def test_workflow_has_no_continue_on_error():
    """A red cell must fail the run; continue-on-error once hid it."""
    assert "continue-on-error" not in WORKFLOW.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Triggers: what the jobs read starts the workflow.
# ---------------------------------------------------------------------------

READ_BY_THE_JOBS = (
    CASES,
    MATRIX,
    CONTRACT,
    DRIVER,
    REPORT,
    "scripts/audio_parity.py",
    WASM_RUNNER,
    "test/models/multilingual-test-medium.onnx",
    "test/models/multilingual-test-medium.onnx.json",
    "test/models/zero-shot-test.onnx",
    "test/models/zero-shot-test.onnx.json",
    "tests/fixtures/onnx_io_kinds/zero-shot-multilingual-prosody.onnx",
    "tests/fixtures/onnx_io_kinds/zero-shot-multilingual-prosody.onnx.json",
    ".github/actions/nltk-data/action.yml",
    "scripts/fetch_nltk_data.py",
    "src/go/scripts/build-openjtalk.sh",
    "src/rust/piper-plus-g2p/data/cmudict_data.json",
    "src/rust/piper-plus-g2p/data/pinyin_single.json",
    # The E2E cases run the local @piper-plus/g2p in the WASM dump.
    "src/wasm/g2p/src/index.js",
    # dump-wasm builds the Rust WASM G2P and runs the runner's tests.
    "src/rust/piper-wasm/src/lib.rs",
    "src/rust/piper-wasm/Cargo.toml",
    "src/wasm/openjtalk-web/test/js/test-onnx-parity-runtime.js",
)


def _matches(path: str, patterns: list[str]) -> bool:
    from fnmatch import fnmatchcase

    def match(pattern: str) -> bool:
        regex = re.escape(pattern).replace(r"\*\*", ".*").replace(r"\*", "[^/]*")
        return re.fullmatch(regex, path) is not None or fnmatchcase(path, pattern)

    included = False
    for pattern in patterns:
        if pattern.startswith("!"):
            if match(pattern[1:]):
                included = False
        elif match(pattern):
            included = True
    return included


@pytest.mark.parametrize("event", ("pull_request", "push"))
@pytest.mark.parametrize("path", READ_BY_THE_JOBS)
def test_files_the_jobs_read_start_the_workflow(event, path):
    assert _matches(path, _on()[event]["paths"]), f"{event} paths miss {path}"


def test_push_runs_on_the_pull_request_paths():
    assert _on()["push"]["paths"] == _on()["pull_request"]["paths"]


# ---------------------------------------------------------------------------
# CircleCI (bundle-cross-runtime) runs the same steps.
# ---------------------------------------------------------------------------


def test_circleci_bundle_lists_every_job_of_the_workflow():
    import tomllib

    entries = tomllib.loads(OFFLOAD.read_text(encoding="utf-8"))["job"]
    mapped = {
        e["job"] for e in entries
        if e.get("workflow") == "Runtime Parity Deep"
        and e["circleci_job"] == "bundle-cross-runtime"
    }
    assert mapped == set(_doc()["jobs"])


def _circle_steps() -> list:
    return yaml.safe_load(CIRCLE.read_text(encoding="utf-8"))["jobs"][
        "bundle-cross-runtime"
    ]["steps"]


def test_circleci_bundle_installs_what_the_openjtalk_build_downloads_with():
    """build-openjtalk.sh fetches the post9 sdist with wget, which cimg/base
    lacks, when the CircleCI OpenJTalk entry misses."""
    steps = _circle_steps()
    prepare = [
        step["bundle-prepare"] for step in steps
        if isinstance(step, dict) and "bundle-prepare" in step
    ]
    assert len(prepare) == 1
    assert "wget" in prepare[0]["apt"].split()


@pytest.mark.parametrize(
    ("temp", "script"),
    (
        ("openjtalk", "src/go/scripts/build-openjtalk.sh"),
        ("nltk_data", "scripts/fetch_nltk_data.py"),
    ),
)
def test_circleci_bundle_keeps_the_dump_caches_under_the_exact_key(temp, script):
    """The OpenJTalk build (dump-go, dump-csharp) and the NLTK data
    (dump-python) sit in RUNNER_TEMP, as on Actions. The bundle keeps them
    between its jobs (KEEP_TEMP) and CircleCI keeps them between runs. The
    step runner takes a present path for a cache hit without reading the
    key, so the CircleCI key carries the script's checksum and has no prefix
    fallback: a changed script must not get the old entry back."""
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "run_offload_bundle", ROOT / "scripts" / "run_offload_bundle.py"
    )
    assert spec and spec.loader
    bundle = sys.modules.get(spec.name)
    if bundle is None:
        bundle = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = bundle
        spec.loader.exec_module(bundle)
    assert temp in bundle.KEEP_TEMP

    path = f"/tmp/run-steps/tmp/{temp}"
    steps = [s for s in _circle_steps() if isinstance(s, dict)]
    saves = [s["save_cache"] for s in steps if "save_cache" in s
             and path in s["save_cache"]["paths"]]
    assert len(saves) == 1, saves
    assert saves[0]["paths"] == [path]
    key = saves[0]["key"]
    assert f'{{{{ checksum "{script}" }}}}' in key
    restores = [s["restore_cache"]["keys"] for s in steps if "restore_cache" in s
                and key in s["restore_cache"]["keys"]]
    assert restores == [[key]]
