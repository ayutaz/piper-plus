"""CPU smoke test of the whole training pipeline (Issue #1034).

preprocess -> a few training steps -> export_onnx -> infer_onnx, each run as
``python -m piper_train.<module>`` in a subprocess, the way a user runs them.
No test before this one ran ``__main__.main()`` or ``export_onnx.main()`` to
the end, and the modules involved are left out of the coverage gate, so a
broken CLI path went unseen (#1009, #1010, #1023).

The dataset is generated here: a few short Japanese sentences with synthetic
(sine) audio, single speaker. Nothing is meant to sound right; every stage
must only run and leave the files the next one reads.

The training run uses the defaults of the training templates (prosody-dim
16, medium quality, EMA) except where CPU needs otherwise: ``--accelerator
cpu``, ``--precision 32-true`` (bf16/16-mixed are GPU paths), ``--no-wavlm``
(would download WavLM), one epoch limited to two batches.

Run from the repository root (CI: ``.github/workflows/training-smoke.yml``)::

    python -m pytest src/python/smoke_tests --no-cov
"""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path

import pytest


pytestmark = [pytest.mark.integration, pytest.mark.training, pytest.mark.slow]

SAMPLE_RATE = 22050
LANGUAGE = "ja"
TEXTS = [
    "こんにちは。",
    "今日はいい天気です。",
    "ありがとうございます。",
    "おはようございます。",
    "さようなら。",
    "またね。",
]
# Training settings. 6 utterances, validation split 0.1 -> 0 validation,
# 2 test examples -> 4 training utterances = 2 batches of 2.
BATCH_SIZE = 2
TRAIN_BATCHES = 2
# A stage that hangs (#1010) must fail the test, not the CI job's timeout.
STAGE_TIMEOUT_S = 900


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            # wandb is installed with the train extras; the trainer creates a
            # WandbLogger whenever it can, which must not reach the network.
            "WANDB_MODE": "disabled",
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONUTF8": "1",
            # Keep the ORT session cache (.opt.onnx) out of the export.
            "PIPER_PLUS_DISABLE_CACHE": "1",
        }
    )
    return env


def _run(module: str, *args: str, cwd: Path) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", module, *args]
    start = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=STAGE_TIMEOUT_S,
        check=False,
    )
    elapsed = time.monotonic() - start
    print(f"[smoke] {module}: {elapsed:.1f}s (exit {proc.returncode})")
    if proc.returncode != 0:
        raise AssertionError(
            f"{module} failed with exit {proc.returncode}\n"
            f"cmd: {' '.join(cmd)}\n"
            f"--- stdout (tail) ---\n{proc.stdout[-6000:]}\n"
            f"--- stderr (tail) ---\n{proc.stderr[-6000:]}"
        )
    return proc


def _write_wav(path: Path, seconds: float, freq: float) -> None:
    """Mono 16-bit sine with a slow amplitude envelope (not pure silence)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(seconds * SAMPLE_RATE)
    frames = b"".join(
        struct.pack(
            "<h",
            int(
                6000
                * (0.6 + 0.4 * math.sin(2 * math.pi * 3 * i / SAMPLE_RATE))
                * math.sin(2 * math.pi * freq * i / SAMPLE_RATE)
            ),
        )
        for i in range(n)
    )
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(frames)


# ---------------------------------------------------------------------------
# Stages (module scope: each stage reads the output of the previous one)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def work_dir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("training_smoke")


@pytest.fixture(scope="module")
def dataset_dir(work_dir: Path) -> Path:
    in_dir = work_dir / "ljspeech"
    out_dir = work_dir / "dataset"
    lines = []
    for i, text in enumerate(TEXTS):
        name = f"utt{i:02d}"
        _write_wav(in_dir / "wavs" / f"{name}.wav", 1.5, 180.0 + 20 * i)
        lines.append(f"{name}|{text}\n")
    (in_dir / "metadata.csv").write_text("".join(lines), encoding="utf-8")

    _run(
        "piper_train.preprocess",
        "--input-dir",
        str(in_dir),
        "--output-dir",
        str(out_dir),
        "--language",
        LANGUAGE,
        "--sample-rate",
        str(SAMPLE_RATE),
        "--dataset-format",
        "ljspeech",
        "--single-speaker",
        "--max-workers",
        "2",
        cwd=work_dir,
    )
    return out_dir


@pytest.fixture(scope="module")
def checkpoint(dataset_dir: Path, work_dir: Path) -> Path:
    root = work_dir / "train"
    _run(
        "piper_train",
        "--dataset-dir",
        str(dataset_dir),
        "--accelerator",
        "cpu",
        "--devices",
        "1",
        "--precision",
        "32-true",
        "--max_epochs",
        "1",
        "--limit-train-batches",
        str(TRAIN_BATCHES),
        "--batch-size",
        str(BATCH_SIZE),
        "--checkpoint-epochs",
        "1",
        "--quality",
        "medium",
        "--prosody-dim",
        "16",
        "--no-wavlm",
        "--num-workers",
        "0",
        "--audio-log-epochs",
        "0",
        "--default_root_dir",
        str(root),
        cwd=work_dir,
    )
    ckpts = sorted((root / "checkpoints").glob("*.ckpt"))
    assert ckpts, f"no checkpoint under {root / 'checkpoints'}"
    last = root / "checkpoints" / "last.ckpt"
    return last if last.is_file() else ckpts[-1]


@pytest.fixture(scope="module")
def onnx_model(checkpoint: Path, work_dir: Path) -> Path:
    out = work_dir / "export" / "smoke.onnx"
    _run("piper_train.export_onnx", str(checkpoint), str(out), cwd=work_dir)
    return out


@pytest.fixture(scope="module")
def synthesized_wav(onnx_model: Path, dataset_dir: Path, work_dir: Path) -> Path:
    out_dir = work_dir / "infer"
    _run(
        "piper_train.infer_onnx",
        "--model",
        str(onnx_model),
        "--config",
        str(dataset_dir / "config.json"),
        "--output-dir",
        str(out_dir),
        "--text",
        "こんにちは。",
        "--language",
        LANGUAGE,
        "--device",
        "cpu",
        cwd=work_dir,
    )
    wavs = sorted(out_dir.glob("*.wav"))
    assert len(wavs) == 1, f"expected one WAV in {out_dir}, found {wavs}"
    return wavs[0]


# ---------------------------------------------------------------------------
# Checks, one per stage
# ---------------------------------------------------------------------------


def test_preprocess_writes_dataset(dataset_dir: Path):
    config = json.loads((dataset_dir / "config.json").read_text(encoding="utf-8"))
    assert config["num_symbols"] == len(config["phoneme_id_map"])
    assert config["num_speakers"] == 1
    assert config["audio"]["sample_rate"] == SAMPLE_RATE
    assert config["phoneme_type"] == "openjtalk"

    rows = [
        json.loads(line)
        for line in (dataset_dir / "dataset.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(rows) == len(TEXTS)
    for row in rows:
        assert row["phoneme_ids"], row
        assert max(row["phoneme_ids"]) < config["num_symbols"], row
        assert row["prosody_features"], row
        assert Path(row["audio_norm_path"]).is_file(), row
        assert Path(row["audio_spec_path"]).is_file(), row


def test_training_writes_checkpoint(checkpoint: Path, dataset_dir: Path):
    import torch  # noqa: PLC0415

    config = json.loads((dataset_dir / "config.json").read_text(encoding="utf-8"))
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert ckpt["global_step"] > 0, "no optimizer step was taken"
    assert ckpt["state_dict"], "empty state_dict"
    hparams = ckpt["hyper_parameters"]
    assert hparams["num_symbols"] == config["num_symbols"]
    assert hparams["num_speakers"] == 1
    assert hparams["sample_rate"] == SAMPLE_RATE
    assert "ema_generator_state" in ckpt, "EMA is on by default"


def test_export_onnx_inputs_outputs(onnx_model: Path):
    import onnxruntime  # noqa: PLC0415

    session = onnxruntime.InferenceSession(
        str(onnx_model), providers=["CPUExecutionProvider"]
    )
    inputs = [i.name for i in session.get_inputs()]
    outputs = [o.name for o in session.get_outputs()]
    # Single speaker, single language, prosody-dim 16: no speaker_embedding,
    # no lid, prosody_features present (export_onnx.main input order).
    assert inputs == ["input", "input_lengths", "scales", "prosody_features"]
    assert outputs == ["output", "durations"]


def test_infer_onnx_writes_audio(synthesized_wav: Path):
    with wave.open(str(synthesized_wav), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getframerate() == SAMPLE_RATE
        assert wav.getnframes() > 0
