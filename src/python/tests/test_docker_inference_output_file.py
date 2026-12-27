"""``inference.py --output`` writes its WAV by the output-file contract.

Consumer test of ``docs/spec/output-file-contract.toml`` for the docker CLI
(``[cli.runtimes.docker]``; ``--output`` is its ``--output-file``): every
case of ``tests/fixtures/output_file/output_file_cases.json`` that needs only
``output-file`` is run through ``python docker/python-inference/inference.py``
(a subprocess) and checked against the fixture's expectations.

It lives here, next to ``test_onnx_runtime_feed_kinds.py`` (which also runs
the docker inference.py), so the python-tests job runs it. The child gets
what the image has: piper_train and piper_plus_g2p, and the Dockerfiles'
copy of the runtime's text_splitter.py as ``piper_plus_text_splitter``, not
the piper_plus runtime.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest


pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_INFERENCE = _REPO_ROOT / "docker" / "python-inference" / "inference.py"
_HARNESS_PATH = Path(__file__).resolve().parent / "output_file_harness.py"
_spec = importlib.util.spec_from_file_location("output_file_harness", _HARNESS_PATH)
harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(harness)
harness.load(_REPO_ROOT / "tests/fixtures/output_file/output_file_cases.json")

FLAGS = {"output-file"}


def _command(case: dict, root: Path, model: Path, config: Path):
    argv = [
        sys.executable,
        str(_INFERENCE),
        "--model",
        str(model),
        "--config",
        str(config),
        "--text",
        harness.FIXTURE["input"]["text"],
        "--language",
        harness.FIXTURE["input"]["language"],
        "--device",
        "cpu",
    ]
    for flag, value in case["args"].items():
        assert flag == "output-file", flag
        argv += ["--output", value]
    return argv, None


def _image_env(tmp_path: Path) -> dict[str, str]:
    """PYTHONPATH as the image has it: piper_train, piper_plus_g2p and the
    Dockerfiles' COPY of text_splitter.py to piper_plus_text_splitter.py."""
    splitter_dir = tmp_path / "image-app"
    splitter_dir.mkdir()
    shutil.copyfile(
        _REPO_ROOT / "src" / "python_run" / "piper_plus" / "text_splitter.py",
        splitter_dir / "piper_plus_text_splitter.py",
    )
    return harness.python_env(
        _REPO_ROOT / "src" / "python",
        _REPO_ROOT / "src" / "python" / "g2p",
        splitter_dir,
    )


_CASES = harness.cases_for(FLAGS)


@pytest.mark.parametrize("case", _CASES, ids=[c["id"] for c in _CASES])
def test_output_file_case(case: dict, tmp_path: Path) -> None:
    reason = harness.skip_reason(case)
    if reason:
        pytest.skip(reason)
    env = _image_env(tmp_path)
    problems = harness.run_case(case, tmp_path, _command, env=env)
    assert not problems, f"{case['id']}: " + "; ".join(problems)


def test_wav_on_dev_stderr_is_all_of_stderr(tmp_path: Path) -> None:
    """``--output /dev/stderr``: stderr is exactly the WAV (contract
    [std_device] nothing_else_on_that_stream). The INFO log, the model usage
    notice and warnings are not printed; decided from the flags at start-up."""
    case = next(c for c in harness.FIXTURE["cases"] if c["id"] == "dev-stderr")
    reason = harness.skip_reason(case)
    if reason:
        pytest.skip(reason)
    env = _image_env(tmp_path)
    env["PIPER_PLUS_DISABLE_MODEL_NOTICE"] = ""
    problems = harness.run_case(
        case,
        tmp_path,
        _command,
        env=env,
        model_name="tsukuyomi.onnx",
        stderr_only="wav",
    )
    assert not problems, "; ".join(problems)
