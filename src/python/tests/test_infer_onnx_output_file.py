"""``python -m piper_train.infer_onnx --output-dir`` by the output-file contract.

Consumer test of ``docs/spec/output-file-contract.toml`` for the
training-side canonical (``[cli.runtimes.canonical]``): the cases marked
``canonical`` in ``tests/fixtures/output_file/output_file_cases.json`` run
with ``--output-dir <case root>`` in place of ``--output-file output.wav``
(the canonical writes ``<case root>/output.wav``), and an error the case
names ``output-file`` is an ``output-dir`` line. The fixture was written from
the contract's rules; this test pins that the canonical meets them through
its real entry point (a subprocess).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_HARNESS_PATH = Path(__file__).resolve().parent / "output_file_harness.py"
_spec = importlib.util.spec_from_file_location("output_file_harness", _HARNESS_PATH)
harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(harness)
harness.load(_REPO_ROOT / "tests/fixtures/output_file/output_file_cases.json")

pytest.importorskip("onnxruntime")


def _command(case: dict, root: Path, model: Path, config: Path):
    assert set(case["args"]) == {"output-file"}, case["args"]
    argv = [
        sys.executable,
        "-m",
        "piper_train.infer_onnx",
        "--model",
        str(model),
        "--config",
        str(config),
        "--output-dir",
        str(root),
        "--text",
        harness.FIXTURE["input"]["text"],
        "--language",
        harness.FIXTURE["input"]["language"],
    ]
    return argv, None


_CASES = harness.cases_for(set(), canonical=True)


@pytest.mark.parametrize("case", _CASES, ids=[c["id"] for c in _CASES])
def test_canonical_output_case(case: dict, tmp_path: Path) -> None:
    reason = harness.skip_reason(case)
    if reason:
        pytest.skip(reason)
    env = harness.python_env(_REPO_ROOT / "src" / "python")
    problems = harness.run_case(
        case, tmp_path, _command, env=env, output_dir_subsystem=True
    )
    assert not problems, f"{case['id']}: " + "; ".join(problems)


def _output_dir_command(case: dict, root: Path, model: Path, config: Path):
    assert set(case["args"]) == {"output-dir"}, case["args"]
    argv = [
        sys.executable,
        "-m",
        "piper_train.infer_onnx",
        "--model",
        str(model),
        "--config",
        str(config),
        "--output-dir",
        case["args"]["output-dir"],
        "--text",
        harness.FIXTURE["input"]["text"],
        "--language",
        harness.FIXTURE["input"]["language"],
    ]
    return argv, None


# The canonical's own flag ([cli.runtimes.canonical] flags = ["output-dir"]):
# the cases that need only --output-dir run with the path the case gives
# (output-dir-created, output-dir-is-file).
_OUTPUT_DIR_CASES = harness.cases_for({"output-dir"})


@pytest.mark.parametrize(
    "case", _OUTPUT_DIR_CASES, ids=[c["id"] for c in _OUTPUT_DIR_CASES]
)
def test_canonical_output_dir_case(case: dict, tmp_path: Path) -> None:
    reason = harness.skip_reason(case)
    if reason:
        pytest.skip(reason)
    env = harness.python_env(_REPO_ROOT / "src" / "python")
    problems = harness.run_case(case, tmp_path, _output_dir_command, env=env)
    assert not problems, f"{case['id']}: " + "; ".join(problems)
