"""CPU smoke test of the whole training pipeline (Issue #1034).

preprocess -> a few training steps -> export_onnx -> infer_onnx, each run as
``python -m piper_train.<module>`` in a subprocess, the way a user runs them.
Two more stages follow the run (Issue #987): resuming it from its checkpoint
(``--resume_from_checkpoint``) and fine-tuning a single speaker from a
multi-speaker checkpoint (``--resume-from-multispeaker-checkpoint``).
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

The fine-tuning base must be what ``load_multispeaker_checkpoint`` loads in
practice: a multi-speaker, multi-language checkpoint of the current format
(speaker conditioning through ``spk_proj`` from 192-dim speaker embeddings,
``emb_lang`` rows, conditioning layers of ``gin_channels`` 512 that the
single-speaker multi-language model also has). The single-speaker Japanese
checkpoint of the first run has none of that (``gin_channels`` 0, no
``emb_lang``, no ``spk_proj``), so fine-tuning from it would only copy every
weight and drop nothing. The test therefore preprocesses the same audio a
second time as two speakers with ``--language ja-en``, gives each speaker a
fixed unit vector as its speaker embedding (what
``piper_train.extract_speaker_embedding`` writes, without the CAM++
download), trains that for two batches, and fine-tunes a single-speaker
``ja-en`` dataset from it. The ``emb_g`` step of the loader (adding the
speaker-table mean to ``emb_lang``) applies to legacy checkpoints only: the
current model has no ``emb_g``.

The base trains with ``--seed 987`` and the fine-tune with ``--seed 1234``
so that "loaded from the base" and "left at a fresh initialization" are
told apart (with one seed the two coincide). The base is also resumed, and
the fine-tune is repeated from a copy of the base without the run's
optimizer / scheduler / loop / callback state, the shape a release ships.
The fine-tune's EMA starts from the loaded weights, not from the base's EMA.

``PIPER_PLUS_SMOKE_DEVICE=gpu`` runs the same stages on a CUDA machine
(``--accelerator gpu``, ``--precision`` from ``PIPER_PLUS_SMOKE_PRECISION``:
``bf16-mixed`` (default) or ``32-true``; inference with ``--device gpu``) and
adds the checks that torch and ONNX Runtime really use the GPU. CI never
sets it; see ``scripts/gpu_smoke_check.sh``.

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
from typing import NamedTuple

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
# The resumed run and the fine-tune each take one more batch.
RESUME_BATCHES = 1
FINETUNE_BATCHES = 1
# Manual optimization steps the generator and the discriminator optimizer
# once per batch (d_update_interval 1), and Lightning counts both steps in
# global_step.
OPTIMIZER_STEPS_PER_BATCH = 2
# Fine-tuning base: the same audio as two speakers, Japanese + English ids.
MULTI_LANGUAGE = "ja-en"
SPEAKERS = ("spk_a", "spk_b")
# Width of the speaker embeddings spk_proj takes (CAM++).
SPEAKER_EMBEDDING_DIM = 192
# Template B (single-speaker fine-tuning) learning rate.
FINETUNE_LR = "2e-5"
# The base and the fine-tune start from different random weights. With one
# seed for both (the --seed default 1234), the fresh generator of the
# fine-tune equals the base's own initial weights in 685 of 686 tensors, and
# two base steps move them less than WEIGHT_TOL: a fine-tune that loaded no
# generator weight would still look "taken from the base".
BASE_SEED = "987"
FINETUNE_SEED = "1234"
# One step of FINETUNE_LR (AdamW moves a weight by about the learning rate)
# stays far below this; independent random initializations do not.
WEIGHT_TOL = 1e-3
# A stage that hangs (#1010) must fail the test, not the CI job's timeout.
STAGE_TIMEOUT_S = 900

# CPU in CI; `gpu` on a CUDA machine (scripts/gpu_smoke_check.sh).
DEVICE = os.environ.get("PIPER_PLUS_SMOKE_DEVICE", "cpu").strip().lower()
if DEVICE not in ("cpu", "gpu"):
    raise ValueError(f"PIPER_PLUS_SMOKE_DEVICE must be cpu or gpu, got {DEVICE!r}")
ON_GPU = DEVICE == "gpu"
# bf16-mixed is the GPU path of the training templates; CPU trains in
# 32-true. 16-mixed is refused: its GradScaler starts at a scale of 65536
# and skips optimizer.step() whenever the scaled gradients overflow, which
# is expected in the first steps. The checks below count optimizer steps
# exactly and need the one fine-tune step to move the weights, so a skipped
# step would fail them without anything being wrong. On a GPU without bf16
# (sm_75 and older, e.g. T4) run the smoke test in 32-true;
# scripts/gpu_smoke_check.sh does that and uses 16-mixed only for its
# real-checkpoint stage.
PRECISION = (
    os.environ.get("PIPER_PLUS_SMOKE_PRECISION", "bf16-mixed") if ON_GPU else "32-true"
)
if PRECISION not in ("bf16-mixed", "32-true"):
    raise ValueError(
        f"PIPER_PLUS_SMOKE_PRECISION={PRECISION!r}: use bf16-mixed or 32-true "
        "(16-mixed can skip the first optimizer steps)"
    )


class Run(NamedTuple):
    """What a training stage leaves: its last checkpoint and its log."""

    checkpoint: Path
    log: str


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            # wandb is installed with the train extras; the trainer creates a
            # WandbLogger whenever it can, which must not reach the network.
            "WANDB_MODE": "disabled",
            "PYTHONUTF8": "1",
            # Keep the ORT session cache (.opt.onnx) out of the export.
            "PIPER_PLUS_DISABLE_CACHE": "1",
        }
    )
    if not ON_GPU:
        env["CUDA_VISIBLE_DEVICES"] = ""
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


def _write_ljspeech(in_dir: Path, speakers: tuple[str, ...] = ()) -> None:
    """LJSpeech layout; ``speakers`` adds the speaker column, round robin."""
    lines = []
    for i, text in enumerate(TEXTS):
        name = f"utt{i:02d}"
        _write_wav(in_dir / "wavs" / f"{name}.wav", 1.5, 180.0 + 20 * i)
        if speakers:
            lines.append(f"{name}|{speakers[i % len(speakers)]}|{text}\n")
        else:
            lines.append(f"{name}|{text}\n")
    (in_dir / "metadata.csv").write_text("".join(lines), encoding="utf-8")


def _preprocess(
    in_dir: Path, out_dir: Path, language: str, *, single_speaker: bool, cwd: Path
) -> None:
    _run(
        "piper_train.preprocess",
        "--input-dir",
        str(in_dir),
        "--output-dir",
        str(out_dir),
        "--language",
        language,
        "--sample-rate",
        str(SAMPLE_RATE),
        "--dataset-format",
        "ljspeech",
        *(["--single-speaker"] if single_speaker else []),
        "--max-workers",
        "2",
        cwd=cwd,
    )


def _train(
    dataset_dir: Path, root: Path, *extra: str, batches: int, max_epochs: int = 1
) -> Run:
    proc = _run(
        "piper_train",
        "--dataset-dir",
        str(dataset_dir),
        "--accelerator",
        DEVICE,
        "--devices",
        "1",
        "--precision",
        PRECISION,
        "--max_epochs",
        str(max_epochs),
        "--limit-train-batches",
        str(batches),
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
        *extra,
        cwd=root.parent,
    )
    log = proc.stdout + proc.stderr
    if ON_GPU:
        # Lightning prints the accelerator it picked; no run may train on CPU.
        assert "GPU available: True (cuda), used: True" in log, log[-4000:]
    ckpts = sorted((root / "checkpoints").glob("*.ckpt"))
    assert ckpts, f"no checkpoint under {root / 'checkpoints'}"
    last = root / "checkpoints" / "last.ckpt"
    return Run(last if last.is_file() else ckpts[-1], log)


def _finetune(base: Path, dataset_dir: Path, root: Path) -> Run:
    return _train(
        dataset_dir,
        root,
        "--resume-from-multispeaker-checkpoint",
        str(base),
        "--base_lr",
        FINETUNE_LR,
        "--disable_auto_lr_scaling",
        "--seed",
        FINETUNE_SEED,
        batches=FINETUNE_BATCHES,
    )


def _infer(onnx_model: Path, config: Path, out_dir: Path, language: str) -> Run:
    proc = _run(
        "piper_train.infer_onnx",
        "--model",
        str(onnx_model),
        "--config",
        str(config),
        "--output-dir",
        str(out_dir),
        "--text",
        "こんにちは。",
        "--language",
        language,
        "--device",
        DEVICE,
        cwd=out_dir.parent,
    )
    wavs = sorted(out_dir.glob("*.wav"))
    assert len(wavs) == 1, f"expected one WAV in {out_dir}, found {wavs}"
    return Run(wavs[0], proc.stdout + proc.stderr)


def _add_speaker_embeddings(dataset_dir: Path) -> None:
    """One fixed unit vector per speaker, referenced the way
    ``extract_speaker_embedding`` references its CAM++ output
    (``speaker_embeddings/<utterance>.npy``, relative to the dataset)."""
    import numpy as np  # noqa: PLC0415

    emb_dir = dataset_dir / "speaker_embeddings"
    emb_dir.mkdir()
    rng = np.random.default_rng(987)
    vectors = {}
    jsonl = dataset_dir / "dataset.jsonl"
    rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        speaker = row["speaker_id"]
        if speaker not in vectors:
            v = rng.standard_normal(SPEAKER_EMBEDDING_DIM).astype(np.float32)
            vectors[speaker] = v / np.linalg.norm(v)
        stem = Path(row["audio_norm_path"]).stem
        np.save(emb_dir / f"{stem}.npy", vectors[speaker])
        row["speaker_embedding_path"] = f"speaker_embeddings/{stem}.npy"
    assert len(vectors) == len(SPEAKERS), vectors.keys()
    jsonl.write_text(
        "".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _load(checkpoint: Path) -> dict:
    import torch  # noqa: PLC0415

    return torch.load(checkpoint, map_location="cpu", weights_only=False)


def _adam_steps(checkpoint: dict) -> list[int]:
    """The step counter of each optimizer (all its parameters share it)."""
    steps = []
    for opt in checkpoint["optimizer_states"]:
        counts = {int(s["step"]) for s in opt["state"].values()}
        assert len(counts) == 1, counts
        steps.append(counts.pop())
    return steps


def _fresh_state_dict(hparams: dict, seed: int) -> dict:
    """The weights a model with these hyperparameters starts from."""
    import torch  # noqa: PLC0415

    from piper_train.vits.lightning import VitsModel  # noqa: PLC0415

    torch.manual_seed(seed)
    return VitsModel(**{**hparams, "dataset": None}).state_dict()


def _assert_finite(checkpoint: dict) -> None:
    import torch  # noqa: PLC0415

    tensors = dict(checkpoint["state_dict"])
    for key in ("ema_generator_state", "ema_spk_proj_state"):
        ema = checkpoint.get(key) or {}
        tensors.update(
            {f"{key}.{k}": v for k, v in ema.get("shadow_params", {}).items()}
        )
    bad = [
        name
        for name, value in tensors.items()
        if value.is_floating_point() and not torch.isfinite(value).all()
    ]
    assert bad == [], f"non-finite tensors: {bad[:5]}"


def _assert_no_silent_fallback(log: str) -> None:
    # __main__.main falls back to a weights-only load and retrains from epoch
    # 0 with exit 0 when the full restore fails.
    assert "Graceful resume failed" not in log, log[-4000:]
    # training_step skips a batch whose loss is NaN / Inf (no optimizer step).
    assert "Non-finite loss" not in log, log[-4000:]


def _assert_onnx_runs_on_device(log: str) -> None:
    """infer_onnx logs the providers its session got; ``--device gpu`` falls
    back to CPU without an error when CUDA cannot be used."""
    line = next(
        (
            ln
            for ln in log.splitlines()
            if "Loaded model from" in ln and "providers" in ln
        ),
        None,
    )
    assert line is not None, log[-4000:]
    expected = "['CUDAExecutionProvider'" if ON_GPU else "['CPUExecutionProvider'"
    assert expected in line, line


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
    _write_ljspeech(in_dir)
    _preprocess(in_dir, out_dir, LANGUAGE, single_speaker=True, cwd=work_dir)
    return out_dir


@pytest.fixture(scope="module")
def training_run(dataset_dir: Path, work_dir: Path) -> Run:
    return _train(dataset_dir, work_dir / "train", batches=TRAIN_BATCHES)


@pytest.fixture(scope="module")
def checkpoint(training_run: Run) -> Path:
    return training_run.checkpoint


@pytest.fixture(scope="module")
def onnx_model(checkpoint: Path, work_dir: Path) -> Path:
    out = work_dir / "export" / "smoke.onnx"
    _run("piper_train.export_onnx", str(checkpoint), str(out), cwd=work_dir)
    return out


@pytest.fixture(scope="module")
def inference_run(onnx_model: Path, dataset_dir: Path, work_dir: Path) -> Run:
    return _infer(onnx_model, dataset_dir / "config.json", work_dir / "infer", LANGUAGE)


@pytest.fixture(scope="module")
def synthesized_wav(inference_run: Run) -> Path:
    return inference_run.checkpoint


@pytest.fixture(scope="module")
def resumed_run(checkpoint: Path, dataset_dir: Path, work_dir: Path) -> Run:
    """One more epoch of RESUME_BATCHES from the first run's last.ckpt.

    A separate root keeps the first run's checkpoint (read by the export)
    untouched."""
    return _train(
        dataset_dir,
        work_dir / "resume",
        "--resume_from_checkpoint",
        str(checkpoint),
        batches=RESUME_BATCHES,
        max_epochs=2,
    )


@pytest.fixture(scope="module")
def multispeaker_input_dir(work_dir: Path) -> Path:
    in_dir = work_dir / "ljspeech_multispeaker"
    _write_ljspeech(in_dir, SPEAKERS)
    return in_dir


@pytest.fixture(scope="module")
def multispeaker_dataset_dir(multispeaker_input_dir: Path, work_dir: Path) -> Path:
    out_dir = work_dir / "dataset_multispeaker"
    _preprocess(
        multispeaker_input_dir,
        out_dir,
        MULTI_LANGUAGE,
        single_speaker=False,
        cwd=work_dir,
    )
    _add_speaker_embeddings(out_dir)
    return out_dir


@pytest.fixture(scope="module")
def multispeaker_run(multispeaker_dataset_dir: Path, work_dir: Path) -> Run:
    return _train(
        multispeaker_dataset_dir,
        work_dir / "train_multispeaker",
        "--seed",
        BASE_SEED,
        batches=TRAIN_BATCHES,
    )


@pytest.fixture(scope="module")
def multispeaker_resumed_run(
    multispeaker_run: Run, multispeaker_dataset_dir: Path, work_dir: Path
) -> Run:
    """The multi-speaker run continued for RESUME_BATCHES: its state also
    carries spk_proj's EMA, the DINO teacher and the DINO center."""
    return _train(
        multispeaker_dataset_dir,
        work_dir / "resume_multispeaker",
        "--seed",
        BASE_SEED,
        "--resume_from_checkpoint",
        str(multispeaker_run.checkpoint),
        batches=RESUME_BATCHES,
        max_epochs=2,
    )


@pytest.fixture(scope="module")
def published_base_checkpoint(multispeaker_run: Run, work_dir: Path) -> Path:
    """The base as a release ships it: weights, hyperparameters and EMA,
    without the optimizer, scheduler, loop and callback state of the run.
    (Aligning a dataset's vocabulary with a released base,
    scripts/prepare_single_speaker_finetune.py, is not covered here.)"""
    import torch  # noqa: PLC0415

    ckpt = _load(multispeaker_run.checkpoint)
    for key in ("optimizer_states", "lr_schedulers", "loops", "callbacks"):
        ckpt.pop(key, None)
    out = work_dir / "published_base" / "base.ckpt"
    out.parent.mkdir()
    torch.save(ckpt, out)
    return out


@pytest.fixture(scope="module")
def finetune_dataset_dir(multispeaker_input_dir: Path, work_dir: Path) -> Path:
    """The same recordings as one speaker: the voice being fine-tuned."""
    out_dir = work_dir / "dataset_finetune"
    _preprocess(
        multispeaker_input_dir,
        out_dir,
        MULTI_LANGUAGE,
        single_speaker=True,
        cwd=work_dir,
    )
    return out_dir


@pytest.fixture(scope="module")
def finetune_run(
    multispeaker_run: Run, finetune_dataset_dir: Path, work_dir: Path
) -> Run:
    """Template B (single-speaker fine-tuning) on CPU, one batch."""
    return _finetune(
        multispeaker_run.checkpoint, finetune_dataset_dir, work_dir / "finetune"
    )


@pytest.fixture(scope="module")
def published_finetune_run(
    published_base_checkpoint: Path, finetune_dataset_dir: Path, work_dir: Path
) -> Run:
    return _finetune(
        published_base_checkpoint, finetune_dataset_dir, work_dir / "finetune_published"
    )


@pytest.fixture(scope="module")
def finetune_onnx(finetune_run: Run, work_dir: Path) -> Path:
    out = work_dir / "export_finetune" / "finetune.onnx"
    _run(
        "piper_train.export_onnx", str(finetune_run.checkpoint), str(out), cwd=work_dir
    )
    return out


@pytest.fixture(scope="module")
def finetune_inference_run(
    finetune_onnx: Path, finetune_dataset_dir: Path, work_dir: Path
) -> Run:
    return _infer(
        finetune_onnx,
        finetune_dataset_dir / "config.json",
        work_dir / "infer_finetune",
        MULTI_LANGUAGE,
    )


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


def test_training_writes_checkpoint(training_run: Run, dataset_dir: Path):
    config = json.loads((dataset_dir / "config.json").read_text(encoding="utf-8"))
    ckpt = _load(training_run.checkpoint)
    assert ckpt["global_step"] == TRAIN_BATCHES * OPTIMIZER_STEPS_PER_BATCH, (
        "every batch steps both optimizers"
    )
    assert ckpt["state_dict"], "empty state_dict"
    hparams = ckpt["hyper_parameters"]
    assert hparams["num_symbols"] == config["num_symbols"]
    assert hparams["num_speakers"] == 1
    assert hparams["sample_rate"] == SAMPLE_RATE
    assert "ema_generator_state" in ckpt, "EMA is on by default"
    _assert_no_silent_fallback(training_run.log)
    _assert_finite(ckpt)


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


def test_infer_onnx_writes_audio(inference_run: Run):
    with wave.open(str(inference_run.checkpoint), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getframerate() == SAMPLE_RATE
        assert wav.getnframes() > 0
    _assert_onnx_runs_on_device(inference_run.log)


def test_resume_restores_the_whole_training_state(resumed_run: Run, checkpoint: Path):
    """``--resume_from_checkpoint`` continues the run instead of restarting it:
    epoch, step counter, optimizer moments, LR schedule and EMA all carry on
    from the checkpoint (#987: loss, save and resume)."""
    _assert_no_silent_fallback(resumed_run.log)
    before = _load(checkpoint)
    after = _load(resumed_run.checkpoint)

    assert after["epoch"] == before["epoch"] + 1
    assert (
        after["global_step"]
        == before["global_step"] + RESUME_BATCHES * OPTIMIZER_STEPS_PER_BATCH
    )
    # AdamW moments came back from the checkpoint: a fresh optimizer would
    # count RESUME_BATCHES steps only.
    assert _adam_steps(after) == [s + RESUME_BATCHES for s in _adam_steps(before)]
    # The LR schedulers step once per epoch (on_train_epoch_end).
    assert [s["last_epoch"] for s in after["lr_schedulers"]] == [
        s["last_epoch"] + 1 for s in before["lr_schedulers"]
    ]
    # EMACallback.on_load_checkpoint restored the shadow weights and the
    # update count that the adaptive decay reads.
    assert (
        after["ema_generator_state"]["num_updates"]
        == before["ema_generator_state"]["num_updates"] + RESUME_BATCHES
    )
    assert after["hyper_parameters"]["freeze_dp"] is False
    _assert_finite(after)


def test_multispeaker_checkpoint_is_a_finetune_base(multispeaker_run: Run):
    """The base has what the single-speaker fine-tune drops (spk_proj and its
    DINO teacher) and keeps (emb_lang, gin_channels 512 conditioning)."""
    ckpt = _load(multispeaker_run.checkpoint)
    hparams = ckpt["hyper_parameters"]
    assert hparams["num_speakers"] == len(SPEAKERS)
    assert hparams["num_languages"] == 2
    assert hparams["gin_channels"] == 512
    state = ckpt["state_dict"]
    assert state["model_g.spk_proj.0.weight"].shape == (512, SPEAKER_EMBEDDING_DIM)
    assert state["model_g.emb_lang.weight"].shape == (2, 512)
    # Current format: speaker conditioning is spk_proj only (no emb_g table).
    assert "model_g.emb_g.weight" not in state
    _assert_no_silent_fallback(multispeaker_run.log)
    _assert_finite(ckpt)


def test_multispeaker_resume_carries_the_speaker_state(
    multispeaker_resumed_run: Run, multispeaker_run: Run
):
    """Resuming a multi-speaker run also restores what a single-speaker run
    does not have: spk_proj's EMA, the DINO teacher and center."""
    import torch  # noqa: PLC0415

    _assert_no_silent_fallback(multispeaker_resumed_run.log)
    before = _load(multispeaker_run.checkpoint)
    after = _load(multispeaker_resumed_run.checkpoint)
    assert after["epoch"] == before["epoch"] + 1
    assert (
        after["global_step"]
        == before["global_step"] + RESUME_BATCHES * OPTIMIZER_STEPS_PER_BATCH
    )
    assert _adam_steps(after) == [s + RESUME_BATCHES for s in _adam_steps(before)]
    for key in ("ema_generator_state", "ema_spk_proj_state"):
        assert after[key]["num_updates"] == before[key]["num_updates"] + RESUME_BATCHES
    # training_step_g moves the DINO teacher one EMA step towards the student
    # before the optimizer step: teacher' = 0.996 teacher + 0.004 student,
    # both from the checkpoint. A teacher that was not restored (or was
    # re-copied from the student) misses this by far more than float error.
    b_sd, a_sd = before["state_dict"], after["state_dict"]
    teacher = [k for k in b_sd if k.startswith("spk_proj_teacher.")]
    assert teacher
    off = [
        k
        for k in teacher
        if not torch.allclose(
            a_sd[k],
            0.996 * b_sd[k]
            + 0.004 * b_sd["model_g.spk_proj." + k.removeprefix("spk_proj_teacher.")],
            atol=1e-6,
        )
    ]
    assert off == [], f"DINO teacher not continued from the checkpoint: {off}"
    # The DINO center is a buffer of the same state_dict; it moves by
    # 0.004 x the batch's teacher mean, which the test cannot recompute (the
    # speaker embeddings get random noise), so only check it stayed usable.
    assert torch.isfinite(a_sd["dino_center"]).all()
    assert a_sd["dino_center"].abs().max() > 0
    _assert_finite(after)


# Base weights a single-speaker model has no place for.
SPEAKER_ONLY_PREFIXES = ("model_g.spk_proj.", "spk_proj_teacher.", "dino_center")


def _assert_finetuned_from(base: dict, run: Run, dataset_dir: Path) -> None:
    """What ``--resume-from-multispeaker-checkpoint`` must leave: freeze-dp
    on, the speaker conditioning dropped, every other weight from the base,
    and a fresh run (epoch 0, new optimizer, EMA from the loaded weights)."""
    import torch  # noqa: PLC0415

    _assert_no_silent_fallback(run.log)
    assert "Auto-enabled --freeze-dp" in run.log, run.log[-4000:]
    tuned = _load(run.checkpoint)
    hparams = tuned["hyper_parameters"]
    config = json.loads((dataset_dir / "config.json").read_text(encoding="utf-8"))
    assert config["num_speakers"] == 1
    assert hparams["num_speakers"] == 1
    assert hparams["num_languages"] == 2
    assert hparams["gin_channels"] == 512
    assert hparams["freeze_dp"] is True
    assert hparams["learning_rate"] == float(FINETUNE_LR)

    # A fresh run: the base's epoch, step counter and moments are not kept.
    assert tuned["epoch"] == 0
    assert tuned["global_step"] == FINETUNE_BATCHES * OPTIMIZER_STEPS_PER_BATCH
    assert _adam_steps(tuned) == [FINETUNE_BATCHES, FINETUNE_BATCHES]

    base_sd, tuned_sd = base["state_dict"], tuned["state_dict"]
    dropped = set(base_sd) - set(tuned_sd)
    assert dropped, "the base had speaker conditioning to drop"
    assert all(k.startswith(SPEAKER_ONLY_PREFIXES) for k in dropped), sorted(dropped)
    assert set(tuned_sd) - set(base_sd) == set()

    # The frozen Duration Predictor is the base's, bit for bit.
    dp_keys = [k for k in base_sd if k.startswith("model_g.dp.")]
    assert dp_keys
    changed = [k for k in dp_keys if not torch.equal(base_sd[k], tuned_sd[k])]
    assert changed == [], f"--freeze-dp did not freeze: {changed[:5]}"

    # Which tensors can tell "loaded from the base" from "left at the fresh
    # initialization": those whose fresh value (FINETUNE_SEED) is far from
    # the base. Deterministic initializations (LayerNorm gamma = 1 / beta =
    # 0, zero biases) cannot, and are left out of this precondition only.
    fresh = _fresh_state_dict(hparams, int(FINETUNE_SEED))
    telling = {
        k
        for k in tuned_sd
        if tuned_sd[k].is_floating_point()
        and not torch.allclose(fresh[k], base_sd[k], atol=10 * WEIGHT_TOL)
    }
    for part in ("model_g.enc_p.", "model_g.dec.", "model_g.flow.", "model_d."):
        n_part = sum(1 for k in tuned_sd if k.startswith(part))
        n_telling = sum(1 for k in telling if k.startswith(part))
        assert n_telling > n_part // 2, (
            f"{part}: only {n_telling} of {n_part} tensors differ between the "
            "base and a fresh model, so the check below could not see a "
            "missing load (same seed for both runs?)"
        )
    # Every weight (emb_lang included) starts from the base: one step of
    # FINETUNE_LR moves it far less than WEIGHT_TOL.
    far = [
        k
        for k in tuned_sd
        if tuned_sd[k].is_floating_point()
        and not torch.allclose(tuned_sd[k], base_sd[k], atol=WEIGHT_TOL)
    ]
    assert far == [], f"weights not taken from the base: {far[:5]}"
    # ...and training moved the weights that are not frozen.
    moved = [
        k
        for k in tuned_sd
        if k.startswith("model_g.dec.") and not torch.equal(tuned_sd[k], base_sd[k])
    ]
    assert moved, "no decoder weight changed: the fine-tune took no step"

    # The EMA of a fine-tune starts from the loaded (raw) decoder weights,
    # not from the base's EMA, and has counted this run's batches only.
    ema = tuned["ema_generator_state"]
    assert ema["num_updates"] == FINETUNE_BATCHES
    shadow = ema["shadow_params"]
    assert shadow
    off = [
        name
        for name, value in shadow.items()
        if not torch.allclose(value, base_sd[f"model_g.dec.{name}"], atol=WEIGHT_TOL)
    ]
    assert off == [], f"EMA not started from the loaded decoder: {off[:5]}"
    _assert_finite(tuned)


def test_finetune_from_multispeaker_checkpoint(
    finetune_run: Run, multispeaker_run: Run, finetune_dataset_dir: Path
):
    _assert_finetuned_from(
        _load(multispeaker_run.checkpoint), finetune_run, finetune_dataset_dir
    )


def test_finetune_from_published_base(
    published_finetune_run: Run,
    published_base_checkpoint: Path,
    finetune_dataset_dir: Path,
):
    """The same fine-tune from a base without the run's optimizer, scheduler,
    loop and callback state (the shape a release ships)."""
    base = _load(published_base_checkpoint)
    assert "optimizer_states" not in base and "loops" not in base
    _assert_finetuned_from(base, published_finetune_run, finetune_dataset_dir)


def test_finetune_exports_and_synthesizes(
    finetune_onnx: Path, finetune_inference_run: Run
):
    import onnxruntime  # noqa: PLC0415

    session = onnxruntime.InferenceSession(
        str(finetune_onnx), providers=["CPUExecutionProvider"]
    )
    # Single speaker, two languages: lid, no sid / speaker_embedding.
    assert [i.name for i in session.get_inputs()] == [
        "input",
        "input_lengths",
        "scales",
        "lid",
        "prosody_features",
    ]
    with wave.open(str(finetune_inference_run.checkpoint), "rb") as wav:
        assert wav.getframerate() == SAMPLE_RATE
        assert wav.getnframes() > 0
    _assert_onnx_runs_on_device(finetune_inference_run.log)
