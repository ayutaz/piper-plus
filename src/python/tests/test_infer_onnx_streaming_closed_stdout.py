"""``python -m piper_train.infer_onnx_streaming`` and a stdout closed early.

The streaming CLI writes raw PCM to stdout chunk by chunk. A reader that
closed the stream before the CLI finished (EPIPE, ``| head -c 10``) is not an
error: the CLI stops writing, prints nothing and exits 0, as
``docs/spec/output-file-contract.toml`` ``[std_device]`` ``broken_pipe``
says for every CLI's stdout (the same kind of write as ``--output-file -``).

The encoder / decoder are tiny graphs built here with the streaming
signature (``input`` / ``input_lengths`` / ``scales`` -> ``z`` / ``y_mask``;
``z`` / ``y_mask`` -> ``output``), so the real entry point runs end to end in
a subprocess.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest


pytestmark = pytest.mark.unit

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper  # noqa: E402


_REPO_ROOT = Path(__file__).resolve().parents[3]
_FIXTURE = json.loads(
    (
        _REPO_ROOT / "tests" / "fixtures" / "output_file" / "output_file_cases.json"
    ).read_text(encoding="utf-8")
)
_LINE = json.dumps({"phoneme_ids": [1, 0, 4, 0, 5, 0, 6, 0, 2]}) + "\n"


def _save(graph, path: Path) -> None:
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def _build_models(tmp_path: Path) -> tuple[Path, Path]:
    # encoder: z = y_mask = float(input)[:, None, :]  -> [1, 1, T]
    encoder = helper.make_graph(
        [
            helper.make_node("Cast", ["input"], ["as_float"], to=TensorProto.FLOAT),
            helper.make_node(
                "Constant",
                [],
                ["axis1"],
                value=helper.make_tensor("a", TensorProto.INT64, [1], [1]),
            ),
            helper.make_node("Unsqueeze", ["as_float", "axis1"], ["z"]),
            helper.make_node("Identity", ["z"], ["y_mask"]),
        ],
        "encoder",
        [
            helper.make_tensor_value_info("input", TensorProto.INT64, [1, "T"]),
            helper.make_tensor_value_info("input_lengths", TensorProto.INT64, [1]),
            helper.make_tensor_value_info("scales", TensorProto.FLOAT, [3]),
        ],
        [
            helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 1, "T"]),
            helper.make_tensor_value_info("y_mask", TensorProto.FLOAT, [1, 1, "T"]),
        ],
    )
    # decoder: output = tile(z * 0.001, 256) -> [1, 1, T * 256]
    decoder = helper.make_graph(
        [
            helper.make_node(
                "Constant",
                [],
                ["scale"],
                value=helper.make_tensor("s", TensorProto.FLOAT, [], [0.001]),
            ),
            helper.make_node("Mul", ["z", "scale"], ["quiet"]),
            helper.make_node(
                "Constant",
                [],
                ["reps"],
                value=helper.make_tensor("r", TensorProto.INT64, [3], [1, 1, 256]),
            ),
            helper.make_node("Tile", ["quiet", "reps"], ["output"]),
        ],
        "decoder",
        [
            helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 1, "T"]),
            helper.make_tensor_value_info("y_mask", TensorProto.FLOAT, [1, 1, "T"]),
        ],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, "S"])],
    )
    enc_path, dec_path = tmp_path / "encoder.onnx", tmp_path / "decoder.onnx"
    _save(encoder, enc_path)
    _save(decoder, dec_path)
    return enc_path, dec_path


def _run(tmp_path: Path, stdout) -> subprocess.CompletedProcess:
    enc, dec = _build_models(tmp_path)
    env = dict(os.environ, **_FIXTURE["env"])
    existing = env.get("PYTHONPATH")
    src = str(_REPO_ROOT / "src" / "python")
    env["PYTHONPATH"] = src + (os.pathsep + existing if existing else "")
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "piper_train.infer_onnx_streaming",
            "--encoder",
            str(enc),
            "--decoder",
            str(dec),
        ],
        input=_LINE.encode("utf-8"),
        stdout=stdout,
        stderr=subprocess.PIPE,
        env=env,
        timeout=300,
        check=False,
    )


def _stderr_problems(stderr: bytes) -> list[str]:
    lines = [
        re.sub(_FIXTURE["ansi_escape_regex"], "", line)
        for line in stderr.decode("utf-8", "replace").splitlines()
    ]
    problems = [
        f"forbidden stderr line: {line[:200]!r}"
        for pattern in _FIXTURE["forbidden_stderr"]
        for line in lines
        if re.search(pattern, line)
    ]
    problems += [
        f"error line: {line!r}"
        for line in lines
        if re.match(_FIXTURE["error_line"]["regex"], line)
    ]
    return problems


def test_pcm_reaches_an_open_stdout(tmp_path: Path) -> None:
    proc = _run(tmp_path, subprocess.PIPE)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")[-800:]
    assert proc.stdout, "no PCM on stdout"
    assert not _stderr_problems(proc.stderr)


@pytest.mark.skipif(os.name == "nt", reason="EPIPE on a closed pipe is POSIX here")
def test_stdout_closed_early_is_exit_0_and_silent(tmp_path: Path) -> None:
    read_end, write_end = os.pipe()
    os.close(read_end)
    try:
        proc = _run(tmp_path, write_end)
    finally:
        os.close(write_end)
    problems = _stderr_problems(proc.stderr)
    assert proc.returncode == 0 and not problems, (
        f"exit {proc.returncode}; {problems}; stderr ends: "
        + proc.stderr.decode("utf-8", "replace")[-600:]
    )
