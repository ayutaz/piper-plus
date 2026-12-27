"""Every CLI writes its output files, and reports failing to, the same way.

Regression focus (B-4, dev 7918bd11): the six CLIs wrote --output-file six
ways. Python, Go and npm renamed a temporary file over a symlink, Rust seeked
back into /dev/stdout, C# truncated the file fd 1 pointed at, C++ exited 0
without writing, and the errors were tracebacks, unhandled exceptions and
ONNX Runtime log lines. docs/spec/output-file-contract.toml states the rule,
tests/fixtures/output_file/output_file_cases.json is the cases every CLI
test runs, and scripts/check_output_file_contract.py keeps them together.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import sys
import tomllib
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
GATE = REPO_ROOT / "scripts" / "check_output_file_contract.py"
GENERATOR = REPO_ROOT / "scripts" / "build_output_file_fixtures.py"
CONTRACT = "docs/spec/output-file-contract.toml"
FIXTURE = "tests/fixtures/output_file/output_file_cases.json"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def gate():
    return _load(GATE, "check_output_file_contract")


@pytest.fixture(scope="module")
def generator():
    return _load(GENERATOR, "build_output_file_fixtures")


@pytest.fixture(scope="module")
def fixture() -> dict:
    return json.loads((REPO_ROOT / FIXTURE).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def contract() -> dict:
    return tomllib.loads((REPO_ROOT / CONTRACT).read_text(encoding="utf-8"))


def _repo(tmp_path: Path) -> Path:
    """A copy of what the gate reads; the models are empty placeholders."""
    root = tmp_path / "repo"
    for rel in (
        CONTRACT,
        FIXTURE,
        ".pre-commit-config.yaml",
        "scripts/runtime_registry.py",
        "scripts/build_output_file_fixtures.py",
    ):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / rel, root / rel)
    data = json.loads((REPO_ROOT / FIXTURE).read_text(encoding="utf-8"))
    for spec in data["models"].values():
        for rel in spec.values():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_bytes(b"")
    return root


def _edit(root: Path, rel: str, old: str, new: str) -> None:
    path = root / rel
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{old!r} not in {rel}"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


# ----------------------------------------------------------------- the tree


def test_repository_passes(gate):
    assert gate.check(REPO_ROOT) == []


def test_committed_fixture_is_what_the_generator_writes(generator):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    assert generator.main(["--check"]) == 0


def test_run_error_model_loads_and_every_run_fails(generator):
    pytest.importorskip("onnxruntime")
    data = (REPO_ROOT / "tests/fixtures/output_file/run-error.onnx").read_bytes()
    assert generator.verify_run_error_model(data) is None


def test_run_error_model_has_the_signature_of_its_base(fixture):
    onnx = pytest.importorskip("onnx")

    def signature(rel: str):
        model = onnx.load(str(REPO_ROOT / rel))

        def io(values):
            return [
                (
                    v.name,
                    v.type.tensor_type.elem_type,
                    [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim],
                )
                for v in values
            ]

        return io(model.graph.input), io(model.graph.output)

    assert signature(fixture["models"]["run-error"]["model"]) == signature(
        fixture["models"]["ok"]["model"]
    )
    assert (REPO_ROOT / fixture["models"]["run-error"]["config"]).read_bytes() == (
        REPO_ROOT / fixture["models"]["ok"]["config"]
    ).read_bytes()


# ------------------------------------------------ the cases follow the rules


def test_error_cases_exit_one_and_success_cases_exit_zero(fixture):
    for case in fixture["cases"]:
        assert (case["expect"]["exit_code"] == 1) == (
            case["expect"]["error"] is not None
        ), case["id"]


def test_error_line_regex_matches_every_code_and_not_the_tensor_subsystem(fixture):
    regex = re.compile(fixture["error_line"]["regex"])
    for subsystem, codes in fixture["error_line"]["codes"].items():
        for code in codes:
            assert regex.match(f"piper-plus: {subsystem}: {code} (out/x.wav)")
            assert regex.match(
                f"piper-plus: {subsystem}: {code} (out/x.wav: No such file or directory)"
            )
    assert not regex.match("piper-plus: output: missing (no output named output)")
    assert not regex.match(
        "piper-plus: output-file: parent-missing"
    )  # the parentheses are required


def test_forbidden_patterns_catch_the_lines_seen_before_the_contract(fixture):
    seen = [
        "Traceback (most recent call last):",
        '  File "/x/piper_plus/__main__.py", line 1199, in main',
        "Unhandled exception. System.IO.DirectoryNotFoundException: Could not find a part of the path",
        "   at System.IO.FileStream..ctor(String path, FileMode mode)",
        "thread 'main' panicked at src/main.rs:10:5:",
        "goroutine 1 [running]:",
        "2026-12-27 17:29:58.634 python3[1:2] [E:onnxruntime:, sequential_executor.cc:677 ExecuteKernel] x",
        "2026-12-27T08:00:00Z  INFO ort::logging: Flushing denormal is disabled",
    ]
    # The Rust CLI's tracing line as it came out, colours and all.
    seen.append(
        "\x1b[2m2026-12-27T07:45:51.257833Z\x1b[0m \x1b[32m INFO\x1b[0m "
        "\x1b[2mort::logging\x1b[0m\x1b[2m:\x1b[0m Discovered OrtHardwareDevice {vendor_id:0x106b}"
    )
    ansi = re.compile(fixture["ansi_escape_regex"])
    seen = [ansi.sub("", line) for line in seen]
    patterns = [re.compile(p) for p in fixture["forbidden_stderr"]]
    for line in seen:
        assert any(p.search(line) for p in patterns), line
    allowed = [
        "piper-plus: output-file: parent-missing (missing/output.wav)",
        "[2026-12-27 08:00:00.000] [piper] [info] Loaded voice in 0.1 second(s)",
        "INFO:piper_plus:Wrote output.wav",
    ]
    for line in allowed:
        assert not any(p.search(line) for p in patterns), line


def test_posix_only_setups_are_not_run_on_windows(fixture):
    posix_only_ops = {"symlink", "hardlink", "fifo"}
    for case in fixture["cases"]:
        ops = {step["op"] for step in case["setup"]}
        uses_mode = any(
            "mode" in step and step["op"] == "dir" for step in case["setup"]
        )
        posix_stdout = case["stdout"]["kind"] in ("socket",) or (
            case["args"].get("output-file", "").startswith("/")
            and case["rule"] != "std_device.windows"
        )
        if ops & posix_only_ops or uses_mode or posix_stdout or case["umask"] == "077":
            assert case["platforms"] == ["posix"], case["id"]


def test_permission_cases_skip_as_root(fixture):
    for case in fixture["cases"]:
        if (
            case["expect"]["error"]
            and case["expect"]["error"]["code"] == "permission-denied"
        ):
            assert case["skip_as_root"], case["id"]


def test_path_classification_follows_the_std_device_lists(fixture):
    std = fixture["std_device_paths"]
    for row in fixture["path_classification"]:
        for platform in ("posix", "windows"):
            kind = row[platform]
            if kind == "regular":
                assert (
                    row["path"] not in std[platform]["stdout"] + std[platform]["stderr"]
                )
            else:
                assert row["path"] in std[platform][kind]
    named = {row["path"] for row in fixture["path_classification"]}
    for platform in std.values():
        assert set(platform["stdout"] + platform["stderr"]) <= named


def test_canonical_cases_write_output_wav_in_the_case_root(fixture):
    for case in fixture["cases"]:
        if case["canonical"]:
            assert case["args"] == {"output-file": "output.wav"}, case["id"]


def test_every_cli_has_a_consumers_row(contract):
    labels = set()
    for row in contract["consumers"]:
        labels |= set(
            row["runtime"] if isinstance(row["runtime"], list) else [row["runtime"]]
        )
    for key, cli in contract["cli"]["runtimes"].items():
        if cli["runtime"] != "piper_train.infer_onnx":
            assert cli["runtime"] in labels, key


# ------------------------------------------------------ the gate catches drift


def test_a_hand_edited_fixture_fails(gate, tmp_path):
    root = _repo(tmp_path)
    _edit(root, FIXTURE, '"exit_code": 0', '"exit_code": 2')
    errors = gate.check(root)
    assert any(
        "is not what scripts/build_output_file_fixtures.py writes" in e for e in errors
    ), errors


def test_contract_regex_that_differs_from_the_fixture_fails(gate, tmp_path):
    root = _repo(tmp_path)
    _edit(
        root,
        CONTRACT,
        "(output-file|output-dir|output-timing|inference)",
        "(output-file|output-dir|inference)",
    )
    errors = gate.check(root)
    assert any("regex differs" in e for e in errors), errors


def test_the_tensor_subsystem_output_is_refused(gate, tmp_path):
    root = _repo(tmp_path)
    _edit(
        root,
        CONTRACT,
        'subsystems = ["output-file", "output-dir", "output-timing", "inference"]',
        'subsystems = ["output-file", "output-dir", "output-timing", "inference", "output"]',
    )
    errors = gate.check(root)
    assert any("is the ONNX output tensor's" in e for e in errors), errors


def test_a_case_no_rule_cites_fails(gate, tmp_path):
    root = _repo(tmp_path)
    _edit(
        root,
        CONTRACT,
        'cases = ["output-dir-created", "output-dir-is-file"]',
        'cases = ["output-dir-created"]',
    )
    errors = gate.check(root)
    assert any("'output-dir-is-file' is cited by no rule" in e for e in errors), errors


def test_a_cited_case_the_fixture_lacks_fails(gate, tmp_path):
    root = _repo(tmp_path)
    _edit(
        root,
        CONTRACT,
        'cases = ["output-dir-created", "output-dir-is-file"]',
        'cases = ["output-dir-created", "output-dir-is-file", "nope"]',
    )
    errors = gate.check(root)
    assert any("cites case 'nope'" in e for e in errors), errors


def test_std_device_lists_that_differ_fail(gate, tmp_path):
    root = _repo(tmp_path)
    _edit(root, CONTRACT, 'stdout_windows = ["-"]', 'stdout_windows = ["-", "CON"]')
    errors = gate.check(root)
    assert any("stdout_windows" in e for e in errors), errors


def test_a_covered_row_must_list_the_cli_test(gate, tmp_path):
    root = _repo(tmp_path)
    old = 'runtime = "Go CLI"\nstatus = "gap"\n'
    _edit(
        root,
        CONTRACT,
        old,
        'runtime = "Go CLI"\nstatus = "covered"\ntest = "src/go/other_test.go"\nentry_points = ["main"]\n',
    )
    errors = gate.check(root)
    assert any(
        "does not list src/go/cmd/piper-plus/output_file_integration_test.go" in e
        for e in errors
    ), errors


def test_a_cli_test_must_name_the_fixture_in_code(gate, tmp_path):
    root = _repo(tmp_path)
    test = root / "src/python_run/tests/test_cli_output_file.py"
    test.parent.mkdir(parents=True)
    test.write_text(
        "# reads tests/fixtures/output_file/output_file_cases.json\n"
        "def test_cases():\n    assert True\n",
        encoding="utf-8",
    )
    errors = gate.check(root)
    assert any(
        "does not name output_file_cases.json as a path literal" in e for e in errors
    ), errors
    test.write_text(
        'CASES = "tests/fixtures/output_file/output_file_cases.json"\n'
        "def test_cases():\n    assert CASES\n",
        encoding="utf-8",
    )
    assert gate.check(root) == []


def test_a_cli_test_must_declare_a_test(gate, tmp_path):
    root = _repo(tmp_path)
    test = root / "src/rust/piper-cli/tests/test_cli_output_file.rs"
    test.parent.mkdir(parents=True)
    test.write_text(
        'const CASES: &str = "tests/fixtures/output_file/output_file_cases.json";\n',
        encoding="utf-8",
    )
    errors = gate.check(root)
    assert any("declares no test in code" in e for e in errors), errors


def test_a_path_the_hook_does_not_watch_fails(gate, tmp_path):
    root = _repo(tmp_path)
    _edit(
        root, ".pre-commit-config.yaml", r"|src/cpp/tests/test_cli_output_file\.cpp", ""
    )
    errors = gate.check(root)
    assert any(
        "src/cpp/tests/test_cli_output_file.cpp: not in the files:" in e for e in errors
    ), errors


def test_a_cli_with_an_unknown_runtime_label_fails(gate, tmp_path):
    root = _repo(tmp_path)
    _edit(root, CONTRACT, 'runtime = "Rust CLI"\nentry', 'runtime = "Rust cli"\nentry')
    errors = gate.check(root)
    assert any("'Rust cli' is not a label" in e for e in errors), errors


def test_a_missing_model_fails(gate, tmp_path):
    root = _repo(tmp_path)
    (root / "tests/fixtures/output_file/run-error.onnx").unlink()
    errors = gate.check(root)
    assert any("models.run-error.model" in e for e in errors), errors


def test_a_closed_stdout_is_not_an_error(fixture):
    closed = [c for c in fixture["cases"] if c["stdout"]["kind"] == "closed"]
    assert {c["args"]["output-file"] for c in closed} >= {"-", "/dev/stdout"}
    for case in closed:
        assert case["expect"]["exit_code"] == 0 and case["expect"]["error"] is None, (
            case["id"]
        )


def test_jsonl_cases_name_json_input(fixture):
    jsonl = [c for c in fixture["cases"] if c["input"] == "jsonl"]
    assert jsonl, "the Go CLI ignored --output-file for JSONL input; a case pins it"
    for case in jsonl:
        assert "json-input" in case["requires"], case["id"]
        assert {"path": "line_001.wav", "expect": "absent"} in case["expect"]["files"]
