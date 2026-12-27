"""``python -m piper_plus`` writes its output files by the output-file contract.

Consumer test of ``docs/spec/output-file-contract.toml`` for the Python
runtime CLI (``[cli.runtimes.python_runtime]``): every case of
``tests/fixtures/output_file/output_file_cases.json`` whose ``requires`` are
flags of this CLI is run through the real entry point (a subprocess) and
checked against the fixture's expectations. Also pins the library writer
``AudioResult.save`` (``[library]``).
"""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pytest


pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_HARNESS_PATH = _REPO_ROOT / "src" / "python" / "tests" / "output_file_harness.py"
_spec = importlib.util.spec_from_file_location("output_file_harness", _HARNESS_PATH)
harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(harness)
harness.load(_REPO_ROOT / "tests/fixtures/output_file/output_file_cases.json")

FLAGS = {"output-file", "output-dir", "output-timing", "json-input"}
_SPELLING = {
    "output-file": "--output-file",
    "output-dir": "--output-dir",
    "output-timing": "--output-timing",
}


def _command(case: dict, root: Path, model: Path, config: Path):
    argv = [
        sys.executable,
        "-m",
        "piper_plus",
        "--model",
        str(model),
        "--config",
        str(config),
    ]
    for flag, value in case["args"].items():
        argv += [_SPELLING[flag], value]
    if case["input"] == "jsonl":
        argv.append("--json-input")
        return argv, (harness.FIXTURE["input"]["jsonl"] + "\n").encode("utf-8")
    argv += [
        "--language",
        harness.FIXTURE["input"]["language"],
        harness.FIXTURE["input"]["text"],
    ]
    return argv, None


_CASES = harness.cases_for(FLAGS)


@pytest.mark.parametrize("case", _CASES, ids=[c["id"] for c in _CASES])
def test_output_file_case(case: dict, tmp_path: Path) -> None:
    reason = harness.skip_reason(case)
    if reason:
        pytest.skip(reason)
    env = harness.python_env(_REPO_ROOT / "src" / "python_run")
    problems = harness.run_case(case, tmp_path, _command, env=env)
    assert not problems, f"{case['id']}: " + "; ".join(problems)


# ------------------------------------- [std_device] nothing_else_on_that_stream


def _case(case_id: str) -> dict:
    return next(c for c in harness.FIXTURE["cases"] if c["id"] == case_id)


def _notice_env() -> dict[str, str]:
    # The model usage notice is on (the model is copied as tsukuyomi.onnx).
    env = harness.python_env(_REPO_ROOT / "src" / "python_run")
    env["PIPER_PLUS_DISABLE_MODEL_NOTICE"] = ""
    return env


def test_wav_on_dev_stderr_is_all_of_stderr(tmp_path: Path) -> None:
    """``-f /dev/stderr``: stderr is exactly the WAV. The log (the G2P's
    warnings at INFO level), the model usage notice and warnings are not
    printed; the decision is made from the flags at start-up."""
    case = _case("dev-stderr")
    reason = harness.skip_reason(case)
    if reason:
        pytest.skip(reason)
    problems = harness.run_case(
        case,
        tmp_path,
        _command,
        env=_notice_env(),
        model_name="tsukuyomi.onnx",
        stderr_only="wav",
    )
    assert not problems, "; ".join(problems)


def test_timing_on_dev_stderr_is_all_of_stderr(tmp_path: Path) -> None:
    """``--output-timing /dev/stderr``: stderr is exactly the timing."""
    case = json.loads(json.dumps(_case("timing-to-dev-stdout")))
    case["args"]["output-timing"] = "/dev/stderr"
    case["expect"]["stdout"] = "empty"
    reason = harness.skip_reason(case)
    if reason:
        pytest.skip(reason)
    problems = harness.run_case(
        case,
        tmp_path,
        _command,
        env=_notice_env(),
        model_name="tsukuyomi.onnx",
        stderr_only="timing",
    )
    assert not problems, "; ".join(problems)


# --------------------------------------------------------------- [library]


def _audio_result():
    from piper_plus.api.audio import AudioResult

    return AudioResult(audio=np.zeros(160, dtype=np.int16), sample_rate=16000)


@pytest.mark.skipif(os.name == "nt", reason="symlinks and modes are POSIX here")
def test_audio_result_save_follows_symlink_and_keeps_mode(tmp_path: Path) -> None:
    target = tmp_path / "target.wav"
    target.write_bytes(b"OLD CONTENT")
    os.chmod(target, 0o600)
    link = tmp_path / "out.wav"
    os.symlink("target.wav", link)

    _audio_result().save(link)

    assert link.is_symlink() and os.readlink(link) == "target.wav"
    assert target.read_bytes()[:4] == b"RIFF"
    assert stat.S_IMODE(os.stat(target).st_mode) == 0o600


@pytest.mark.skipif(os.name == "nt", reason="hard links and modes are POSIX here")
def test_audio_result_save_keeps_hard_link(tmp_path: Path) -> None:
    out = tmp_path / "out.wav"
    out.write_bytes(b"OLD CONTENT")
    alias = tmp_path / "alias.wav"
    os.link(out, alias)

    _audio_result().save(out)

    assert os.stat(out).st_ino == os.stat(alias).st_ino
    assert alias.read_bytes()[:4] == b"RIFF"


def test_audio_result_save_writes_std_device_name_as_a_path(
    tmp_path: Path, monkeypatch
) -> None:
    # [library] std_device = false: "-" is a file name for the library.
    monkeypatch.chdir(tmp_path)
    _audio_result().save("-")
    assert (tmp_path / "-").read_bytes()[:4] == b"RIFF"


def test_audio_result_save_creates_parent(tmp_path: Path) -> None:
    # [library]: AudioResult.save creates the parent directory.
    out = tmp_path / "a" / "b" / "out.wav"
    assert _audio_result().save(out) == out
    assert out.read_bytes()[:4] == b"RIFF"
