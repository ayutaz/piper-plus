"""The canonical's speaker encoder session and a run that fails in ONNX Runtime.

``docs/spec/output-file-contract.toml`` ``[ort_log]``: every ORT session a
CLI creates, the speaker encoder included, is created with log severity 4,
so ONNX Runtime's own ``[E:onnxruntime:...]`` lines never reach stderr, and a
run that fails is the CLI's one ``piper-plus: inference: run-failed (...)``
line with exit 1 and no traceback.

``python -m piper_train.infer_onnx --reference-audio ... --speaker-encoder-model
...`` is run in a subprocess (its real entry point) with a speaker encoder
built here that loads and fails on every run (a Gather with an index far out
of range over the input, so no constant folding at load reaches it).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest


pytestmark = pytest.mark.unit

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("torch")
from onnx import TensorProto, helper  # noqa: E402


_REPO_ROOT = Path(__file__).resolve().parents[3]
_FIXTURE = json.loads(
    (_REPO_ROOT / "tests/fixtures/output_file/output_file_cases.json").read_text(
        encoding="utf-8"
    )
)
_MODEL = _REPO_ROOT / "tests/fixtures/onnx_io_kinds/zero-shot-multilingual-prosody.onnx"


def _failing_encoder(path: Path) -> None:
    graph = helper.make_graph(
        [
            helper.make_node(
                "Constant",
                [],
                ["index"],
                value=helper.make_tensor("i", TensorProto.INT64, [1], [2**40]),
            ),
            helper.make_node("Gather", ["fbank", "index"], ["picked"], axis=1),
            helper.make_node("ReduceMean", ["picked"], ["embedding"], keepdims=0),
        ],
        "failing_speaker_encoder",
        [helper.make_tensor_value_info("fbank", TensorProto.FLOAT, [1, "T", 80])],
        [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [80])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def _reference_wav(path: Path) -> None:
    rng = np.random.default_rng(0)
    samples = (rng.standard_normal(16000) * 3000).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(samples.tobytes())


def test_speaker_encoder_run_failure_is_one_line(tmp_path: Path) -> None:
    model = tmp_path / "model.onnx"
    shutil.copyfile(_MODEL, model)
    shutil.copyfile(f"{_MODEL}.json", f"{model}.json")
    encoder = tmp_path / "encoder.onnx"
    _failing_encoder(encoder)
    reference = tmp_path / "ref.wav"
    _reference_wav(reference)
    out = tmp_path / "out"

    env = dict(os.environ, **_FIXTURE["env"])
    existing = env.get("PYTHONPATH")
    src = str(_REPO_ROOT / "src" / "python")
    env["PYTHONPATH"] = src + (os.pathsep + existing if existing else "")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "piper_train.infer_onnx",
            "--model",
            str(model),
            "--config",
            f"{model}.json",
            "--output-dir",
            str(out),
            "--text",
            _FIXTURE["input"]["text"],
            "--language",
            _FIXTURE["input"]["language"],
            "--reference-audio",
            str(reference),
            "--speaker-encoder-model",
            str(encoder),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        env=env,
        timeout=300,
        check=False,
    )

    lines = [
        re.sub(_FIXTURE["ansi_escape_regex"], "", line)
        for line in proc.stderr.decode("utf-8", "replace").splitlines()
    ]
    problems = [
        f"forbidden stderr line: {line[:200]!r}"
        for pattern in _FIXTURE["forbidden_stderr"]
        for line in lines
        if re.search(pattern, line)
    ]
    matches = [
        m
        for m in (re.match(_FIXTURE["error_line"]["regex"], line) for line in lines)
        if m
    ]
    if [(m.group(1), m.group(2)) for m in matches] != [("inference", "run-failed")]:
        problems.append(
            f"error lines {[m.group(0) for m in matches]}, expected one run-failed"
        )
    if proc.returncode != _FIXTURE["error_line"]["exit_code"]:
        problems.append(f"exit {proc.returncode}")
    if (out / "output.wav").exists():
        problems.append("a WAV was written")
    assert not problems, (
        "; ".join(problems) + " | stderr ends: " + " | ".join(lines[-4:])
    )
