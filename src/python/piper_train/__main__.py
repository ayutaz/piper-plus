import argparse
import json
import logging
import math
from pathlib import Path
from pickle import UnpicklingError

import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy

from .checkpoint_io import load_checkpoint, load_from_checkpoint_weights_only
from .vits.commons import (
    align_state_dict_keys,
    canonical_state_dict,
    load_state_dict_checked,
    normalize_checkpoint_state_dict,
    remap_weight_norm_keys,
)
from .vits.ema import EMACallback
from .vits.init_checkpoint import load_init_checkpoint
from .vits.lightning import VitsModel
from .vits.mb_istft import PQMF_BANK_OPTIONS
from .vits.train_scope import PHONEME_EMBEDDING, parse_embedding_rows


# NOTE: the pathlib safe-globals registration and the Windows PosixPath
# alias live in `piper_train._compat`, which `piper_train/__init__.py`
# imports eagerly — so they are already applied by the time this module
# runs. Do not re-add a copy here: the duplicate that used to sit at this
# spot drifted out of sync and registered the wrong keys under CPython
# 3.13 (see `_compat.py` for why the module spelling matters).

# Optional wandb integration
try:
    from pytorch_lightning.loggers import WandbLogger  # noqa: PLC0415

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


_LOGGER = logging.getLogger(__package__)


# NOTE: HiFi-GAN checkpoint detection and its migration message now live in
# `vits.commons`, applied via `normalize_checkpoint_state_dict`, so the
# training entry point, the ONNX exporter and the Lightning hook all share
# one implementation. Import them from there, not from this module.


def calculate_effective_batch_size(batch_size, num_gpus=1):
    """Calculate effective batch size for multi-GPU training."""
    return batch_size * num_gpus


def calculate_learning_rate(base_lr, effective_batch_size, base_batch_size=16):
    """Calculate learning rate with linear scaling for multi-GPU training."""
    return base_lr * (effective_batch_size / base_batch_size)


def configure_ddp_strategy(num_gpus, user_strategy=None, no_wavlm=False):
    """Configure DDP strategy for multi-GPU training.

    Args:
        num_gpus: Number of GPUs to use
        user_strategy: User-specified strategy (optional)
        no_wavlm: Whether WavLM is disabled (unused, kept for API compatibility).

    Returns:
        Strategy configuration or None
    """
    if user_strategy:
        _LOGGER.info(f"Using user-specified strategy: {user_strategy}")
        return user_strategy
    elif num_gpus >= 2:
        ddp_kwargs = {
            "find_unused_parameters": True,
            "gradient_as_bucket_view": True,
        }
        _LOGGER.info(
            "Using DDPStrategy with find_unused_parameters=True, gradient_as_bucket_view=True"
        )
        return DDPStrategy(**ddp_kwargs)
    return None


def _resolve_grad_clip(gradient_clip_val: float | None) -> float | None:
    """CLI --gradient-clip-val を VitsModel.grad_clip にマップする。

    VITS は ``automatic_optimization=False`` で動作するため、Lightning Trainer
    の自動 ``gradient_clip_val`` は使えない (MisconfigurationException)。代わりに
    ``VitsModel.on_before_optimizer_step`` (``opt.step()`` の中、16-mixed では
    GradScaler の unscale の後) で ``torch.nn.utils.clip_grad_norm_`` を呼ぶ
    実装になっており、その値は ``VitsModel.__init__(grad_clip=...)`` 経由で渡る。

    None / 0 以下は clipping 無効化として ``None`` を返す。
    """
    if gradient_clip_val is None or gradient_clip_val <= 0:
        return None
    return float(gradient_clip_val)


def _build_trainer(args, loggers, num_gpus, num_speakers):
    """Build a Trainer instance with callbacks and strategy from args.

    This is called both on the normal path and when falling back from a
    failed checkpoint resume (where a fresh Trainer is needed to clear
    the stale ckpt_path).
    """
    callbacks = []
    if args.checkpoint_epochs is not None:
        checkpoint_dir = Path(args.default_root_dir) / "checkpoints"
        callbacks.append(
            ModelCheckpoint(
                dirpath=str(checkpoint_dir),
                every_n_epochs=args.checkpoint_epochs,
                save_top_k=args.save_top_k,
                save_last=True,
                save_on_train_epoch_end=True,
            )
        )
        _LOGGER.debug(
            "Checkpoints will be saved every %s epoch(s) to %s",
            args.checkpoint_epochs,
            checkpoint_dir,
        )

    # EMA is enabled by default
    if not args.no_ema:
        callbacks.append(EMACallback(decay=args.ema_decay))
        _LOGGER.info("Using EMA with decay rate %s", args.ema_decay)
    else:
        _LOGGER.info("EMA disabled by user request")

    trainer_kwargs = {
        "accelerator": args.accelerator,
        "devices": args.devices,
        "precision": args.precision,
        "max_epochs": args.max_epochs,
        "callbacks": callbacks,
        "default_root_dir": args.default_root_dir,
        "logger": loggers,
        "check_val_every_n_epoch": args.val_every_n_epochs,
        "limit_val_batches": args.limit_val_batches,
    }

    # NOTE: VITS は automatic_optimization=False (manual optimization) のため
    # Trainer(gradient_clip_val=...) は使えない (Lightning が MisconfigurationException を投げる)。
    # 代わりに VitsModel.on_before_optimizer_step で torch.nn.utils.clip_grad_norm_ を
    # 呼ぶ (16-mixed では unscale 後の勾配を clip)。値は VitsModel(grad_clip=...) で渡される。

    # --limit-train-batches: テスト用に学習バッチ数を制限
    if getattr(args, "limit_train_batches", None) is not None:
        trainer_kwargs["limit_train_batches"] = args.limit_train_batches

    # Multi-GPU DDP optimization
    strategy = configure_ddp_strategy(num_gpus, args.strategy, no_wavlm=args.no_wavlm)
    if strategy:
        trainer_kwargs["strategy"] = strategy

    # When using SpeakerBalancedBatchSampler, disable Lightning's automatic distributed sampler
    if args.samples_per_speaker > 0 and num_speakers > 1:
        trainer_kwargs["use_distributed_sampler"] = False
        _LOGGER.info("Disabled distributed sampler for SpeakerBalancedBatchSampler")

    return Trainer(**trainer_kwargs)


def configure_cudnn_benchmark(args) -> None:
    """cuDNN kernel search: off by default, on with --cudnn-benchmark (#1521).

    VITS batches change sequence length every step, so with the search on cuDNN
    reruns it on the CPU for almost every step; --no-cudnn-benchmark is kept for
    existing scripts and means the default.
    """
    torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)


def _positive_int(value: str) -> int:
    """argparse type for options that only make sense as a positive count."""
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value}")
    return number


def _non_negative_float(value: str) -> float:
    """argparse type for a finite loss coefficient that may be 0."""
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError(f"must be a finite number >= 0, got {value}")
    return number


def _positive_float(value: str) -> float:
    """argparse type for a finite threshold that must be > 0."""
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError(f"must be a finite number > 0, got {value}")
    return number


# Used when --c-band-split-mrd is not given and no resumed run supplies one.
DEFAULT_C_BAND_SPLIT_MRD = 1.0


def create_parser():
    """Create the argument parser for piper_train.

    Extracted so that tests can import and reuse the canonical parser
    instead of duplicating argparse definitions.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-dir", required=True, help="Path to pre-processed dataset directory"
    )
    parser.add_argument(
        "--checkpoint-epochs",
        type=int,
        help="Save checkpoint every N epochs (default: 1)",
    )
    parser.add_argument(
        "--quality",
        default="medium",
        choices=("x-low", "medium", "high"),
        help="Quality/size of model (default: medium)",
    )
    parser.add_argument(
        "--resume_from_single_speaker_checkpoint",
        help="For multi-speaker models only. Converts a single-speaker checkpoint to multi-speaker and resumes training",  # noqa: E501
    )
    parser.add_argument(
        "--resume-from-multispeaker-checkpoint",
        help="For single-speaker fine-tuning. Loads a multi-speaker checkpoint with strict=False "
        "(emb_g is skipped), adds emb_g mean to all emb_lang rows for conditioning correction, "
        "and preserves original language embeddings. "
        "Optimizer state is reset (training starts from epoch 0). "
        "Automatically enables --freeze-dp unless --no-freeze-dp is given.",
    )
    parser.add_argument(
        "--pqmf-bank",
        choices=PQMF_BANK_OPTIONS,
        default="checkpoint",
        help="PQMF filter bank after loading a checkpoint (issue #1444). "
        "'checkpoint' (default) keeps the loaded bank, which is the legacy "
        "(pre-2026-08) bank for every published MB-iSTFT checkpoint. "
        "'canonical' replaces it with the fixed bank and records the switch in "
        "the saved checkpoints and exported ONNX metadata. The decoder was "
        "trained against the old bank: retrain it (e.g. "
        "python -m piper_train.tools.train_decoder_only) before using the model.",
    )
    parser.add_argument(
        "--save-top-k",
        type=int,
        default=-1,
        help="Save top k checkpoints (-1 to save all).",
    )
    parser.add_argument(
        "--no-ema",
        action="store_true",
        help="Disable EMA (Exponential Moving Average). EMA is enabled by default for training stability",
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=0.9995,
        help="EMA decay rate (default: 0.9995)",
    )
    parser.add_argument(
        "--auto_lr_scaling",
        action="store_true",
        default=True,
        help="Automatically scale learning rate for multi-GPU training (default: enabled)",
    )
    parser.add_argument(
        "--disable_auto_lr_scaling",
        action="store_true",
        help="Disable automatic learning rate scaling for multi-GPU training",
    )
    parser.add_argument(
        "--base_lr",
        type=float,
        default=2e-4,
        help="Base learning rate for single GPU training",
    )
    # WavLM Discriminator arguments (always enabled by default for improved audio quality)
    parser.add_argument(
        "--wavlm-model-name",
        default="microsoft/wavlm-base-plus",
        help="WavLM model name from HuggingFace (default: microsoft/wavlm-base-plus)",
    )
    parser.add_argument(
        "--c-wavlm",
        type=float,
        default=0.5,
        help="WavLM discriminator loss weight (default: 0.5)",
    )
    parser.add_argument(
        "--wavlm-every-n-steps",
        type=int,
        default=1,
        help="Compute WavLM loss every N steps (default: 1, higher = faster training)",
    )
    parser.add_argument(
        "--no-wavlm",
        action="store_true",
        help="Disable WavLM discriminator (faster training, slightly lower quality)",
    )
    # Band-split MRD (Issue #1446, opt-in)
    parser.add_argument(
        "--band-split-mrd",
        dest="use_band_split_mrd",
        action="store_true",
        default=False,
        help="Add a band-split multi-resolution spectrogram discriminator "
        "(DAC-style, STFT 2048/1024/512, 5 bands) to target high-band "
        "roughness. Training only; the exported ONNX is unchanged. "
        "Kept on automatically when --resume_from_checkpoint resumes a run "
        "trained with it.",
    )
    parser.add_argument(
        "--c-band-split-mrd",
        dest="c_band_split_mrd",
        type=_non_negative_float,
        default=None,
        help="Weight of the band-split MRD adversarial + feature-matching loss "
        f"(default: {DEFAULT_C_BAND_SPLIT_MRD}, or the resumed run's value). "
        "Has no effect without --band-split-mrd.",
    )
    parser.add_argument(
        "--freeze-dp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Freeze Duration Predictor parameters (and prosody_proj) during "
        "training. Use for fine-tuning to prevent duration prediction "
        "degradation. Default: on with --resume-from-multispeaker-checkpoint, "
        "or the resumed run's value with --resume_from_checkpoint; off "
        "otherwise. --no-freeze-dp trains the duration predictor in a "
        "multispeaker fine-tune too: with data in one language only, the "
        "other languages' durations drift (Issue #1447).",
    )
    # MB-iSTFT Generator options
    parser.add_argument(
        "--c-sub-stft",
        type=float,
        default=1.0,
        help="Sub-band STFT loss weight for MB-iSTFT training (default: 1.0)",
    )
    # Training-only prosody heads (Issue #1448). Off by default; off, training
    # is unchanged. Not used at inference and not exported.
    parser.add_argument(
        "--aux-f0",
        action="store_true",
        default=False,
        help="Train an auxiliary head that predicts log F0 (standardised per "
        "speaker on the training split) from the expanded prior. Needs F0 "
        "caches from preprocess --extract-f0 (dataset.jsonl f0_path).",
    )
    parser.add_argument(
        "--aux-vuv",
        action="store_true",
        default=False,
        help="Train an auxiliary voiced/unvoiced head. Needs F0 caches from "
        "preprocess --extract-f0.",
    )
    parser.add_argument(
        "--aux-energy",
        action="store_true",
        default=False,
        help="Train an auxiliary head that predicts the frame energy contour "
        "of the spectrogram (no F0 cache needed).",
    )
    parser.add_argument(
        "--c-aux-f0",
        type=float,
        default=1.0,
        help="Weight of the --aux-f0 loss (default: 1.0)",
    )
    parser.add_argument(
        "--c-aux-vuv",
        type=float,
        default=1.0,
        help="Weight of the --aux-vuv loss (default: 1.0)",
    )
    parser.add_argument(
        "--c-aux-energy",
        type=float,
        default=1.0,
        help="Weight of the --aux-energy loss (default: 1.0)",
    )
    # Pitch spread / pause losses (Issue #1449). Off by default; off, training
    # is unchanged. Training only: they add no parameters and nothing to the
    # exported ONNX.
    parser.add_argument(
        "--aux-pitch-spread",
        action="store_true",
        default=False,
        help="Add a loss on each utterance's spread (std) of log F0 over its "
        "voiced frames, the --aux-f0 head's prediction against the recording, "
        "so the contour is not flattened. Needs --aux-f0 (and its F0 caches).",
    )
    parser.add_argument(
        "--c-aux-pitch-spread",
        type=_non_negative_float,
        default=1.0,
        help="Weight of the --aux-pitch-spread loss (default: 1.0)",
    )
    parser.add_argument(
        "--pause-loss",
        action="store_true",
        default=False,
        help="Add a loss on the duration predictor's length of each pause "
        "candidate (punctuation, word boundary, Japanese pau) against the "
        "aligned frames; candidates whose silence is ambiguous are left out. "
        "Reads the phoneme_id_map of --dataset-dir; no F0 cache needed. "
        "Cannot be combined with --freeze-dp; with "
        "--resume-from-multispeaker-checkpoint, pass --no-freeze-dp.",
    )
    parser.add_argument(
        "--c-pause",
        type=_non_negative_float,
        default=1.0,
        help="Weight of the --pause-loss loss (default: 1.0)",
    )
    parser.add_argument(
        "--pause-silence-db",
        type=_positive_float,
        default=40.0,
        help="--pause-loss: a frame is silent this many dB below the "
        "utterance's loud level (95th percentile of its frames; default: 40)",
    )
    parser.add_argument(
        "--pause-min-ms",
        type=_positive_float,
        default=50.0,
        help="--pause-loss: shortest silence that counts as a pause; a "
        "candidate with less than half of it is 'no pause' and one in between "
        "is left out (default: 50)",
    )
    # Trainer arguments
    parser.add_argument("--accelerator", default="gpu", help="Accelerator to use")
    parser.add_argument("--devices", type=int, default=1, help="Number of devices")
    parser.add_argument(
        "--strategy", default=None, help="Training strategy (e.g., ddp)"
    )
    parser.add_argument(
        "--no-pin-memory",
        action="store_true",
        help="Disable pin_memory in DataLoader (reduces CPU RAM for 4+ GPUs)",
    )
    parser.add_argument(
        "--samples-per-speaker",
        type=int,
        default=0,
        help="Number of samples per speaker in each batch for multi-speaker models. "
        "When set > 0, enables speaker-balanced batch sampling to stabilize Duration Predictor training. "
        "Recommended: 4 (e.g., batch_size=32 with samples_per_speaker=4 → 8 speakers × 4 samples). "
        "Set to 0 to disable (default: 0).",
    )
    parser.add_argument(
        "--language-balanced-sampling",
        action="store_true",
        default=False,
        help="Force language-balanced sampling across multiple language groups "
        "(distributes batch slots equally per language, e.g. 6-language model gets ~16.7%% each). "
        "If not specified, auto-enabled when speaker count ratio between languages >= 3:1. "
        "Requires --samples-per-speaker > 0, num_speakers > 1, and num_languages > 1; "
        "single-speaker multilingual models bypass SpeakerBalancedBatchSampler entirely "
        "(this flag has no effect there).",
    )
    parser.add_argument(
        "--precision",
        default="bf16-mixed",
        choices=("32-true", "16-mixed", "bf16-mixed"),
        help="Floating point precision (default: bf16-mixed for faster training with minimal quality impact)",
    )
    parser.add_argument(
        "--val-every-n-epochs",
        type=int,
        default=5,
        help="Run validation every N epochs (default: 5). Training loss is monitored via WandB every step, "
        "so validation is only needed for quality trend checks.",
    )
    parser.add_argument(
        "--limit-val-batches",
        type=int,
        default=50,
        help="Limit validation to N batches per validation run (default: 50). "
        "50 batches (~1000 samples) is statistically sufficient for trend monitoring.",
    )
    parser.add_argument(
        "--limit-train-batches",
        type=int,
        default=None,
        help="Limit training to N batches per epoch (for testing). Default: None (no limit).",
    )
    parser.add_argument(
        "--max_epochs",
        type=int,
        default=100,
        help="Maximum number of epochs (default: 100)",
    )
    parser.add_argument(
        "--default_root_dir", default=None, help="Default path for logs and weights"
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        default=None,
        help="Path to checkpoint to resume from",
    )
    # Start a new run from a checkpoint's weights (no optimizer state needed,
    # e.g. the public zs-v1 base.ckpt) and restrict what it trains.
    parser.add_argument(
        "--init-from-checkpoint",
        default=None,
        metavar="PATH",
        help="Start a new run from the weights of PATH: generator, "
        "discriminators, DINO teacher/center and, when the checkpoint has it, "
        "the EMA state. Training starts at epoch 0 with a new optimizer. "
        "Every key and shape must match the model (see --init-allow-missing / "
        "--init-allow-unexpected). Cannot be combined with "
        "--resume_from_checkpoint, --resume_from_single_speaker_checkpoint or "
        "--resume-from-multispeaker-checkpoint.",
    )
    parser.add_argument(
        "--init-allow-missing",
        nargs="+",
        default=None,
        metavar="PATTERN",
        help="With --init-from-checkpoint: model keys (glob or module prefix, "
        "e.g. 'aux_head') that may be missing from the checkpoint; they keep "
        "their initial values.",
    )
    parser.add_argument(
        "--init-allow-unexpected",
        nargs="+",
        default=None,
        metavar="PATTERN",
        help="With --init-from-checkpoint: checkpoint keys (glob or module "
        "prefix) the model does not have; they are ignored.",
    )
    parser.add_argument(
        "--init-reset-ema",
        action="store_true",
        help="With --init-from-checkpoint: do not load the checkpoint's EMA "
        "state; the EMA starts from the loaded weights (num_updates 0). "
        "Cannot be combined with --no-ema.",
    )
    parser.add_argument(
        "--train-only",
        nargs="+",
        default=None,
        metavar="PATTERN",
        help="Train only the generator parameters whose name matches a "
        "pattern (glob or module prefix, e.g. model_g.emb_lang.weight or "
        "model_g.enc_p); the other generator parameters are frozen. The "
        "discriminators are not restricted. --freeze-dp still applies.",
    )
    parser.add_argument(
        "--train-embedding-rows",
        action="append",
        default=None,
        metavar="NAME=ROWS",
        help="Train only the given rows of a 2-D generator parameter, e.g. "
        "model_g.emb_lang.weight=5 or model_g.enc_p.emb.weight=3,10-12 "
        "(repeatable). The other rows get a zero gradient and the parameter "
        "gets a parameter group with weight_decay=0, so those rows stay "
        "bit-identical. Also trains the parameter when --train-only does not "
        "name it.",
    )
    parser.add_argument(
        "--train-phoneme-rows",
        nargs="+",
        default=None,
        metavar="SYMBOL",
        help=f"Like --train-embedding-rows {PHONEME_EMBEDDING}=ROWS, with the "
        "rows named by phoneme symbol (looked up in the dataset config's "
        "phoneme_id_map, e.g. ẽ õ dʒ).",
    )
    VitsModel.add_model_specific_args(parser)
    # Zero-shot speaker conditioning arguments
    parser.add_argument(
        "--spk-emb-noise-sigma",
        type=float,
        default=0.05,
        help="Gaussian noise sigma for speaker embedding perturbation during training "
        "(default: 0.05). Set to 0 to disable.",
    )
    parser.add_argument(
        "--d-update-interval",
        type=int,
        default=1,
        help="Discriminator update interval relative to generator (D:G ratio). "
        "Default: 1 (update D every G step, i.e. 1:1 ratio).",
    )
    # LR scheduler arguments
    parser.add_argument(
        "--lr-scheduler",
        choices=("cosine", "exponential"),
        default="cosine",
        help="Learning rate scheduler type (default: cosine). "
        "'cosine' uses CosineAnnealingLR with warmup; "
        "'exponential' uses the legacy ExponentialLR (gamma=lr_decay).",
    )
    parser.add_argument(
        "--lr-warmup-epochs",
        type=int,
        default=5,
        help="Number of linear warmup epochs for cosine scheduler (default: 5). "
        "Ignored when --lr-scheduler=exponential.",
    )
    parser.add_argument(
        "--lr-min",
        type=float,
        default=1e-5,
        help="Minimum learning rate for cosine annealing (default: 1e-5). "
        "Ignored when --lr-scheduler=exponential.",
    )
    # Speaker embedding dropout (deprecated)
    parser.add_argument(
        "--spk-emb-dropout",
        type=float,
        default=0.0,
        help="(deprecated, ignored) Speaker embedding dropout rate. "
        "This argument is kept for backward compatibility but has no effect.",
    )
    # Speaker encoder path
    parser.add_argument(
        "--speaker-encoder-path",
        type=str,
        default=None,
        help="Path to speaker encoder ONNX for embedding extraction "
        "(SCL now uses mel-domain loss).",
    )
    parser.add_argument(
        "--c-dino",
        type=float,
        default=0.5,
        help="DINO self-distillation loss weight (default: 0.5)",
    )
    parser.add_argument(
        "--kl-annealing-epochs",
        type=int,
        default=10,
        help="KL annealing epochs: linearly increase KL weight from 0.1 to 1.0 "
        "over this many epochs (default: 10, 0 to disable)",
    )
    parser.add_argument(
        "--max-spec-length",
        type=_positive_int,
        default=None,
        help="Exclude utterances whose spectrogram is longer than this many "
        "frames (read from the spec cache; at 22050 Hz and hop 256, 700 frames "
        "is about 8.1 s). Default: no limit. The excluded count is logged.",
    )
    cudnn_benchmark = parser.add_mutually_exclusive_group()
    cudnn_benchmark.add_argument(
        "--cudnn-benchmark",
        dest="cudnn_benchmark",
        action="store_true",
        default=False,
        help="Turn on cuDNN kernel search (off by default). VITS batches change sequence "
        "length every step, so the search reruns on the CPU for almost every new shape: "
        "a fine-tune on an RTX 4090 ran at 0.13 it/s with it and 3.5 it/s without, and it "
        "was no faster once every shape had been seen (#1521).",
    )
    cudnn_benchmark.add_argument(
        "--no-cudnn-benchmark",
        dest="cudnn_benchmark",
        action="store_false",
        help="Keep cuDNN kernel search off (the default; accepted for existing scripts).",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile() for potential training speedup (requires PyTorch 2.0+)",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        default=False,
        help="Disable torch.compile() (recommended for T4 GPUs where compile overhead is large)",
    )
    parser.add_argument(
        "--gradient-clip-val",
        type=float,
        default=1.0,
        help="Gradient norm clipping value to prevent NaN explosion (default: 1.0). Set 0 to disable.",
    )
    parser.add_argument("--seed", type=int, default=1234)
    return parser


def load_multispeaker_checkpoint(checkpoint_path: str, model: VitsModel) -> None:
    """Load a multispeaker checkpoint for single-speaker fine-tuning.

    Removes emb_g, adds emb_g mean to emb_lang rows, and loads with strict=False.

    Steps:
        1. Load checkpoint with ``strict=False`` (emb_g is automatically skipped).
        2. Add emb_g mean to all emb_lang rows for conditioning distribution correction.
        3. Preserve all emb_lang rows so the frozen Duration Predictor retains
           correct conditioning for every language.

    Optimizer state is discarded; training restarts from epoch 0.

    Args:
        checkpoint_path: Path to the multispeaker ``.ckpt`` file.
        model: A :class:`VitsModel` instance (single-speaker) to load weights into.
    """
    _LOGGER.info("Resuming from multispeaker checkpoint: %s", checkpoint_path)

    # 1. strict=False でロード（emb_g は自動スキップ）
    # weights_only=True; checkpoint_io maps the PosixPath / WindowsPath in
    # hparams, written on either OS, to a path of this OS.
    checkpoint = load_checkpoint(checkpoint_path, mmap=False)
    # Rejects HiFi-GAN checkpoints and migrates pre-FiLM decoders (issue #616).
    # canonical_state_dict: the fixups match on canonical key names, so a model
    # still wrapped by torch.compile must not hide its keys from them (#1030).
    normalized_sd, _ = normalize_checkpoint_state_dict(
        checkpoint["state_dict"],
        canonical_state_dict(model.state_dict()),
        checkpoint_path=checkpoint_path,
    )
    # Refuses a load that matches no key instead of training from random
    # weights with exit code 0 (issue #1030).
    missing, unexpected = load_state_dict_checked(
        model, normalized_sd, strict=False, source=checkpoint_path
    )
    _LOGGER.info(
        "Weights loaded (strict=False). Missing keys: %s. Unexpected keys: %s.",
        missing,
        unexpected,
    )
    # PQMF bank (issue #1444): the load restored the checkpoint's bank; keep
    # its recorded lineage and replace it only with --pqmf-bank canonical.
    model.restore_pqmf_record(checkpoint)
    model.apply_pqmf_bank_option(source_global_step=checkpoint.get("global_step"))

    # 2. emb_g 平均を emb_lang に加算（conditioning 分布補正）
    #    emb_g は平均ノルム ~0.68 でほぼゼロ中心のため影響は軽微だが、
    #    conceptual correctness のため実施する。
    saved_sd = checkpoint["state_dict"]
    emb_g_weight = saved_sd.get("model_g.emb_g.weight")
    if emb_g_weight is not None and hasattr(model.model_g, "emb_lang"):
        emb_g_mean = emb_g_weight.mean(dim=0)  # [gin_channels]
        _LOGGER.info(
            "emb_g mean norm: %.4f → adding to all emb_lang rows for conditioning correction",
            emb_g_mean.norm().item(),
        )
        with torch.no_grad():
            model.model_g.emb_lang.weight.add_(emb_g_mean.unsqueeze(0))
        _LOGGER.info("emb_g_mean added to emb_lang.")
    else:
        _LOGGER.info(
            "emb_g not found in checkpoint or model has no emb_lang; skipping conditioning correction."
        )

    # 3. All emb_lang rows are preserved with emb_g_mean correction.
    #    Previously emb_lang[0] (JA) was copied to emb_lang[1] (EN), but this
    #    caused the frozen Duration Predictor to lose EN conditioning, breaking
    #    English duration prediction. Keeping original embeddings + correction
    #    lets the DP predict correct duration patterns for all languages.
    if hasattr(model.model_g, "emb_lang") and model.model_g.n_languages > 1:
        _LOGGER.info(
            "All emb_lang rows preserved with emb_g_mean correction "
            "for correct duration prediction across languages."
        )

    _LOGGER.info(
        "Multispeaker → single-speaker transfer complete. "
        "Starting training from epoch 0 (optimizer state reset)."
    )


def transfer_single_speaker_checkpoint(checkpoint_path: str, model: VitsModel) -> None:
    """``--resume_from_single_speaker_checkpoint``: copy a single-speaker
    checkpoint's generator and discriminator weights into a multi-speaker
    model.

    Keys the single-speaker model lacks (e.g. the multi-speaker ``emb_g``)
    keep their initial values. The PQMF bank comes with the generator weights;
    ``--pqmf-bank canonical`` replaces it afterwards (issue #1444).
    """
    _LOGGER.debug("Resuming from single-speaker checkpoint: %s", checkpoint_path)
    model_single = load_from_checkpoint_weights_only(
        VitsModel, checkpoint_path, dataset=None
    )
    g_dict = model_single.model_g.state_dict()
    # NOTE: cond 層 (dec.cond, dp.cond, enc.cond_layer 等) は
    # single/multi-speaker どちらも gin_channels=512 で形状が同一のため
    # 除外不要。全重みを転移してよい。
    load_state_dict(model.model_g, g_dict)
    load_state_dict(model.model_d, model_single.model_d.state_dict())
    model.pqmf_lineage = dict(model_single.pqmf_lineage)
    model.apply_pqmf_bank_option(
        source_global_step=model_single.pqmf_loaded_global_step
    )
    _LOGGER.info("Successfully converted single-speaker checkpoint to multi-speaker")


def compile_submodules(model) -> None:
    """``torch.compile`` the generator and discriminator **in place**.

    ``nn.Module.compile()`` compiles the module's forward without wrapping it,
    so ``state_dict()`` keys keep their plain ``model_g.*`` / ``model_d.*``
    spelling. The ``torch.compile(module)`` wrapper used before renamed them to
    ``model_g._orig_mod.*``, which (issue #1030):

    * made the ``strict=False`` checkpoint loads match no key at all, so a
      fine-tune silently started from random weights;
    * made Lightning's strict ``trainer.fit(ckpt_path=...)`` restore fail on
      every key, pushing ``--resume_from_checkpoint`` into its weights-only
      fallback (epoch counter and optimizer state lost);
    * wrote checkpoints spelled differently from an uncompiled run's.

    Call this only after every weight transfer. The loaders accept either
    spelling now, but loading into the plain module is the path the rest of
    the code (EMA, freeze_dp, emb_lang correction) was written against.
    """
    _LOGGER.info(
        "Compiling model sub-modules in place with "
        "torch.compile(mode='reduce-overhead', dynamic=True)"
    )
    for name in ("model_g", "model_d"):
        submodule = getattr(model, name, None)
        if submodule is not None:
            submodule.compile(mode="reduce-overhead", dynamic=True)


# What Lightning needs in a checkpoint to continue a run (besides the weights).
RESUME_STATE_KEYS = ("optimizer_states", "lr_schedulers")


def resume_state_gap(checkpoint) -> list[str]:
    """Keys of :data:`RESUME_STATE_KEYS` the checkpoint lacks (or has empty)."""
    return [k for k in RESUME_STATE_KEYS if not checkpoint.get(k)]


def is_restore_error(exc: BaseException) -> bool:
    """Whether *exc* can only come from restoring a checkpoint.

    A strict ``load_state_dict`` mismatch (missing / unexpected keys, shapes)
    and an unpickling failure happen before the first training step. Any
    other error (OOM, NCCL, a bug in a step) must not restart the run.
    """
    if isinstance(exc, UnpicklingError):
        return True
    return isinstance(exc, RuntimeError) and str(exc).startswith(
        "Error(s) in loading state_dict"
    )


RESUME_OPTIONS = (
    ("resume_from_checkpoint", "--resume_from_checkpoint"),
    (
        "resume_from_single_speaker_checkpoint",
        "--resume_from_single_speaker_checkpoint",
    ),
    (
        "resume_from_multispeaker_checkpoint",
        "--resume-from-multispeaker-checkpoint",
    ),
)


def check_init_options(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    """Refuse option combinations --init-from-checkpoint does not support."""
    if getattr(args, "init_from_checkpoint", None):
        given = [flag for attr, flag in RESUME_OPTIONS if getattr(args, attr, None)]
        if given:
            parser.error(
                f"--init-from-checkpoint cannot be combined with {', '.join(given)}: "
                "it starts a new run from the weights only"
            )
        if getattr(args, "init_reset_ema", False) and getattr(args, "no_ema", False):
            parser.error(
                "--init-reset-ema cannot be combined with --no-ema: there is no "
                "EMA to start from the loaded weights"
            )
    else:
        if getattr(args, "init_allow_missing", None) or getattr(
            args, "init_allow_unexpected", None
        ):
            parser.error(
                "--init-allow-missing / --init-allow-unexpected need "
                "--init-from-checkpoint"
            )
        if getattr(args, "init_reset_ema", False):
            parser.error("--init-reset-ema needs --init-from-checkpoint")


def _phoneme_rows(symbols, phoneme_id_map: dict) -> list[int]:
    """Rows of the phoneme embedding for *symbols* (``map_token`` spelling too)."""
    try:
        from piper_plus_g2p.encode.pua import map_token  # noqa: PLC0415
    except ImportError:  # pragma: no cover - the g2p package ships with training

        def map_token(token):
            return token

    rows: set[int] = set()
    unknown = []
    for symbol in symbols:
        for key in (symbol, map_token(symbol)):
            if key in phoneme_id_map:
                rows.update(int(i) for i in phoneme_id_map[key])
                break
        else:
            unknown.append(symbol)
    if unknown:
        raise ValueError(
            f"--train-phoneme-rows: {unknown} not in the dataset config's phoneme_id_map"
        )
    return sorted(rows)


def resolve_train_scope_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace, config: dict
) -> None:
    """Turn --train-embedding-rows / --train-phoneme-rows into one mapping.

    ``args.train_embedding_rows`` becomes ``{name: [row, ...]}`` (or None),
    which is what VitsModel saves in its hparams.
    """
    try:
        rows = parse_embedding_rows(getattr(args, "train_embedding_rows", None) or [])
        symbols = getattr(args, "train_phoneme_rows", None)
        if symbols:
            id_map = config.get("phoneme_id_map")
            if not isinstance(id_map, dict) or not id_map:
                raise ValueError(
                    "--train-phoneme-rows needs a phoneme_id_map in the dataset config"
                )
            merged = set(rows.get(PHONEME_EMBEDDING, [])) | set(
                _phoneme_rows(symbols, id_map)
            )
            rows[PHONEME_EMBEDDING] = sorted(merged)
    except ValueError as exc:
        parser.error(str(exc))
    args.train_embedding_rows = rows or None


def apply_transfer_defaults(
    args: argparse.Namespace,
    num_speakers: int,
    num_languages: int,
) -> None:
    """Auto-set defaults before model creation for transfer learning.

    1. gin_channels: set to 512 for multi-speaker or multi-language models
       when not explicitly specified (value == 0).
    2. freeze_dp: auto-enable when --resume-from-multispeaker-checkpoint is
       used, unless --no-freeze-dp is given (Issue #1447).
    3. freeze_dp: keep the value of the run --resume_from_checkpoint resumes
       when neither --freeze-dp nor --no-freeze-dp is given; refuse a flag
       that contradicts it while the checkpoint holds an optimizer state,
       which only fits the same parameters. ``args.freeze_dp`` (None when
       neither flag is given) ends up a bool.
    4. band-split MRD: likewise keep it on (and its coefficient, unless
       --c-band-split-mrd is given) when the resumed run was trained with it,
       so its weights and optimizer state load strictly (Issue #1446).

    Mutates *args* in place.  Callers should use ``vars(args)`` afterward
    to obtain a dict view that reflects the updated values.
    """
    # gin_channels 自動設定
    # 768 は ONNX エクスポート時の数値精度低下を引き起こす
    # VitsModel.__init__ のフォールバック (512) と一致させる
    if (num_speakers > 1 or num_languages > 1) and getattr(
        args, "gin_channels", 0
    ) == 0:
        args.gin_channels = 512

    # freeze_dp: None = --freeze-dp も --no-freeze-dp も指定なし
    # モデル作成前に bool に決めないと save_hyperparameters() に反映されない
    freeze_dp = getattr(args, "freeze_dp", None)

    # freeze_dp 自動有効化 (--no-freeze-dp で外せる、Issue #1447)
    if getattr(args, "resume_from_multispeaker_checkpoint", None):
        if freeze_dp is None:
            freeze_dp = True
            _LOGGER.info(
                "Auto-enabled --freeze-dp for multispeaker→single-speaker transfer"
            )
        elif not freeze_dp:
            _LOGGER.warning(
                "--no-freeze-dp: the duration predictor is trained on the "
                "fine-tuning data; languages the data lacks may get wrong "
                "durations (Issue #1447)"
            )

    # freeze_dp を再開元の checkpoint から引き継ぐ
    # optimizer state は同じ parameter group にしか復元できない。FT run
    # (freeze_dp 自動有効) を --resume_from_checkpoint だけで再開すると DP の
    # parameter が optimizer に戻り、Lightning が ValueError で止まる。
    resume_from = getattr(args, "resume_from_checkpoint", None)
    saved: dict | None = None
    if resume_from:
        resumed = load_checkpoint(resume_from)
        saved = resumed.get("hyper_parameters", {})
        saved_freeze = saved.get("freeze_dp")
        if freeze_dp is None:
            if saved_freeze:
                freeze_dp = True
                _LOGGER.info(
                    "Enabled --freeze-dp: the checkpoint being resumed was "
                    "trained with it"
                )
        elif (
            saved_freeze is not None
            and bool(saved_freeze) != freeze_dp
            and not resume_state_gap(resumed)
        ):
            given, trained = (
                ("--freeze-dp", "without it")
                if freeze_dp
                else ("--no-freeze-dp", "with --freeze-dp")
            )
            raise ValueError(
                f"{given} contradicts the checkpoint being resumed "
                f"({resume_from}), which was trained {trained}: its optimizer "
                "state only fits the same parameters. Drop the flag to keep "
                "the run's value"
            )
        del resumed
    args.freeze_dp = bool(freeze_dp)

    # band-split MRD を再開元の checkpoint から引き継ぐ (Issue #1446)
    # 付け忘れると識別器の重みが strict に読めず、Lightning の再開が
    # weights-only の fallback (epoch 0、optimizer 初期化) に落ちる。
    use_bmrd = getattr(args, "use_band_split_mrd", False)
    c_bmrd = getattr(args, "c_band_split_mrd", None)
    if resume_from and (not use_bmrd or c_bmrd is None):
        if saved is None:
            saved = load_checkpoint(resume_from).get("hyper_parameters", {})
        if saved.get("use_band_split_mrd"):
            if not use_bmrd:
                args.use_band_split_mrd = True
                _LOGGER.info(
                    "Enabled --band-split-mrd: the checkpoint being resumed "
                    "was trained with it"
                )
            if c_bmrd is None and saved.get("c_band_split_mrd") is not None:
                args.c_band_split_mrd = float(saved["c_band_split_mrd"])
    # --train-only / --train-embedding-rows を再開元から引き継ぐ。optimizer の
    # parameter group の並びが学習範囲で決まるため、付け忘れると Lightning の
    # optimizer の復元が失敗する。どちらかを指定したときは指定を使う。
    if (
        resume_from
        and not getattr(args, "train_only", None)
        and not getattr(args, "train_embedding_rows", None)
    ):
        if saved is None:
            saved = load_checkpoint(resume_from).get("hyper_parameters", {})
        if saved.get("train_only") or saved.get("train_embedding_rows"):
            args.train_only = saved.get("train_only") or None
            args.train_embedding_rows = saved.get("train_embedding_rows") or None
            _LOGGER.info(
                "Kept the training scope of the checkpoint being resumed: "
                "--train-only %s, --train-embedding-rows %s",
                args.train_only,
                args.train_embedding_rows,
            )

    if getattr(args, "c_band_split_mrd", None) is None:
        args.c_band_split_mrd = DEFAULT_C_BAND_SPLIT_MRD
    if getattr(args, "use_band_split_mrd", False):
        _LOGGER.info(
            "Band-split MRD enabled: c_band_split_mrd=%s", args.c_band_split_mrd
        )
    elif c_bmrd is not None:
        _LOGGER.warning("--c-band-split-mrd has no effect without --band-split-mrd")


def main():
    logging.basicConfig(level=logging.DEBUG)

    parser = create_parser()
    args = parser.parse_args()
    _LOGGER.debug(args)
    check_init_options(parser, args)

    args.dataset_dir = Path(args.dataset_dir)

    # Set default values for Trainer arguments
    if not args.default_root_dir:
        args.default_root_dir = args.dataset_dir

    configure_cudnn_benchmark(args)
    # TF32 enable for Ampere+ (sm_80+: A100 / RTX 6000 Ada / RTX 5090). On
    # sm_75 (T4) and older, these settings are no-ops. Speeds up matmul and
    # conv by ~1.3-1.5x with negligible quality impact for TTS workloads.
    # Issue #527 / DR-007 (PR #569).
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)

    # Multi-GPU configuration
    num_gpus = (
        args.devices
        if isinstance(args.devices, int)
        else len(args.devices)
        if args.devices
        else 1
    )
    _LOGGER.info(f"Training with {num_gpus} GPU(s)")
    _LOGGER.info(f"Using precision: {args.precision}")

    # Log WavLM Discriminator status
    if args.no_wavlm:
        _LOGGER.info("WavLM Discriminator disabled by --no-wavlm flag")
    else:
        _LOGGER.info(
            f"WavLM Discriminator enabled: model={args.wavlm_model_name}, weight={args.c_wavlm}"
        )

    # Initialize scaled_lr
    scaled_lr = args.base_lr

    # Automatic learning rate scaling for multi-GPU training
    # Disable if --disable_auto_lr_scaling is set
    if args.disable_auto_lr_scaling:
        args.auto_lr_scaling = False

    if args.auto_lr_scaling and num_gpus > 1:
        original_lr = getattr(args, "learning_rate", args.base_lr)
        effective_batch_size = calculate_effective_batch_size(
            getattr(args, "batch_size", 16), num_gpus
        )
        scaled_lr = calculate_learning_rate(original_lr, effective_batch_size)
        args.learning_rate = scaled_lr
        _LOGGER.info(
            f"Auto-scaled learning rate from {original_lr} to {scaled_lr} for {num_gpus} GPUs"
        )
        _LOGGER.info(f"Effective batch size: {effective_batch_size}")

    config_path = args.dataset_dir / "config.json"
    dataset_path = args.dataset_dir / "dataset.jsonl"

    with open(config_path, encoding="utf-8") as config_file:
        # See preprocess.py for format
        config = json.load(config_file)
        num_symbols = int(config["num_symbols"])
        num_speakers = int(config["num_speakers"])
        num_languages = int(config.get("num_languages", 1))
        sample_rate = int(config["audio"]["sample_rate"])

    # Setup loggers (created once and reused across Trainer instances)
    loggers = []

    # TensorBoard logger (always enabled)
    tb_logger = TensorBoardLogger(
        save_dir=args.default_root_dir,
        name="lightning_logs",
    )
    loggers.append(tb_logger)

    # Wandb logger (if available)
    if WANDB_AVAILABLE:
        dataset_name = args.dataset_dir.name
        wandb_logger = WandbLogger(
            project="piper-tts",
            name=dataset_name,
            save_dir=args.default_root_dir,
            log_model=False,
        )
        loggers.append(wandb_logger)
        _LOGGER.info("Wandb logging enabled: project=piper-tts, name=%s", dataset_name)
    else:
        _LOGGER.info("Wandb not available, using TensorBoard only")

    trainer = _build_trainer(args, loggers, num_gpus, num_speakers)

    dict_args = vars(args)

    # CLI --gradient-clip-val (Trainer 用の名前) → VitsModel(grad_clip=...) にマップ
    dict_args["grad_clip"] = _resolve_grad_clip(getattr(args, "gradient_clip_val", 1.0))
    if dict_args["grad_clip"] is not None:
        _LOGGER.info(
            "Gradient clipping enabled in training_step: max_norm=%.2f (manual optimization)",
            dict_args["grad_clip"],
        )

    if args.no_wavlm:
        dict_args["use_wavlm_discriminator"] = False

    # Warn about deprecated --spk-emb-dropout
    if getattr(args, "spk_emb_dropout", 0.0) != 0.0:
        _LOGGER.warning(
            "--spk-emb-dropout is deprecated and ignored. Value %.2f will have no effect.",
            args.spk_emb_dropout,
        )

    # Log new training parameters
    _LOGGER.info("Speaker embedding noise sigma: %s", args.spk_emb_noise_sigma)
    _LOGGER.info("D:G update interval: %s", args.d_update_interval)
    _LOGGER.info(
        "LR scheduler: %s (warmup=%d epochs, min_lr=%.1e)",
        args.lr_scheduler,
        args.lr_warmup_epochs,
        args.lr_min,
    )

    # Set learning rate (either scaled or base)
    if hasattr(args, "auto_lr_scaling") and args.auto_lr_scaling and num_gpus > 1:
        dict_args["learning_rate"] = scaled_lr
    else:
        dict_args["learning_rate"] = getattr(args, "base_lr", 2e-4)

    # MB-iSTFT decoder is the only generator path. Total upsample factor is
    # 256x = upsample_rates(16x) * iSTFT_hop(4x) * PQMF_subbands(4x); the
    # quality preset adjusts resblock complexity and channel count, but not
    # the upsample structure.
    dict_args["upsample_rates"] = (4, 4)
    dict_args["upsample_kernel_sizes"] = (16, 16)

    if args.quality == "x-low":
        dict_args["hidden_channels"] = 96
        dict_args["inter_channels"] = 96
        dict_args["filter_channels"] = 384
    elif args.quality == "high":
        dict_args["resblock"] = "1"
        dict_args["resblock_kernel_sizes"] = (3, 7, 11)
        dict_args["resblock_dilation_sizes"] = (
            (1, 3, 5),
            (1, 3, 5),
            (1, 3, 5),
        )
        dict_args["upsample_initial_channel"] = 512

    resolve_train_scope_args(parser, args, config)
    try:
        apply_transfer_defaults(args, num_speakers, num_languages)
    except ValueError as exc:
        parser.error(str(exc))

    # num_workers自動調整機能を削除
    # ユーザー指定のnum_workersをそのまま使用する
    # 大規模マルチスピーカーモデルでは共有メモリ制約のため、
    # ユーザーが適切な値を設定する必要がある

    model = VitsModel(
        num_symbols=num_symbols,
        num_speakers=num_speakers,
        num_languages=num_languages,
        sample_rate=sample_rate,
        dataset=[dataset_path],
        **dict_args,
    )

    if args.resume_from_single_speaker_checkpoint:
        assert num_speakers > 1, (
            "--resume_from_single_speaker_checkpoint is only for multi-speaker models. Use --resume_from_checkpoint for single-speaker models."
        )  # noqa: E501

        transfer_single_speaker_checkpoint(
            args.resume_from_single_speaker_checkpoint, model
        )

    if args.resume_from_multispeaker_checkpoint:
        assert num_speakers == 1, (
            "--resume-from-multispeaker-checkpoint はシングルスピーカーモデル専用です。"
            "マルチスピーカーへの転移には --resume_from_single_speaker_checkpoint を使用してください。"
        )
        _LOGGER.info(
            "Resuming from multispeaker checkpoint: %s",
            args.resume_from_multispeaker_checkpoint,
        )

        # This used to be an inline copy of `load_multispeaker_checkpoint`,
        # which left the function itself unreachable — and the two had already
        # drifted apart (only the function rejected HiFi-GAN checkpoints, only
        # the inline copy remapped weight_norm keys). One implementation now.
        load_multispeaker_checkpoint(args.resume_from_multispeaker_checkpoint, model)

    if args.init_from_checkpoint:
        ema_callback = next(
            (cb for cb in trainer.callbacks if isinstance(cb, EMACallback)), None
        )
        load_init_checkpoint(
            args.init_from_checkpoint,
            model,
            allow_missing=args.init_allow_missing or (),
            allow_unexpected=args.init_allow_unexpected or (),
            ema_callback=ema_callback,
            reset_ema=args.init_reset_ema,
        )

    # After every weight transfer above, never before (issue #1030).
    if getattr(args, "no_compile", False):
        args.compile = False
    if args.compile:
        compile_submodules(model)

    if args.resume_from_checkpoint:
        resume_path = args.resume_from_checkpoint
        _LOGGER.debug("Resuming from checkpoint: %s", resume_path)
        # Decide from the checkpoint itself whether Lightning can continue the
        # run. The fallback below used to catch any RuntimeError from the
        # whole fit(), so an OOM or NCCL error in the middle of a resumed run
        # restarted it silently from the checkpoint's weights at epoch 0.
        gap = resume_state_gap(load_checkpoint(resume_path))
        fallback_reason = None
        if gap:
            fallback_reason = (
                f"the checkpoint has no {' / '.join(gap)}, so Lightning cannot "
                "continue the run"
            )
        else:
            try:
                trainer.fit(model, ckpt_path=resume_path)
            except (RuntimeError, UnpicklingError) as exc:
                # Only errors that come from restoring the checkpoint (before
                # the first step) fall back; everything else propagates.
                if not is_restore_error(exc):
                    raise
                fallback_reason = f"Lightning could not restore it: {exc}"
        if fallback_reason is not None:
            _LOGGER.warning(
                "--resume_from_checkpoint %s: %s. Loading its weights only "
                "(strict=False) and starting at epoch 0 with a new optimizer; "
                "the epoch counter, optimizer and LR schedule are NOT restored. "
                "To start a new run from a checkpoint's weights, use "
                "--init-from-checkpoint (it checks every key and keeps the EMA).",
                resume_path,
                fallback_reason,
            )

            # weights_only=True; checkpoint_io maps the PosixPath /
            # WindowsPath in hparams, written on either OS, to a path of this OS.
            checkpoint = load_checkpoint(resume_path, mmap=False)
            normalized_sd, _ = normalize_checkpoint_state_dict(
                checkpoint["state_dict"],
                canonical_state_dict(model.state_dict()),
                checkpoint_path=resume_path,
            )
            missing, unexpected = load_state_dict_checked(
                model,
                normalized_sd,
                strict=False,
                source=resume_path,
            )
            _LOGGER.warning(
                "Weights-only load of %s: %d missing key(s) %s, %d unexpected "
                "key(s) %s.",
                resume_path,
                len(missing),
                list(missing)[:20],
                len(unexpected),
                list(unexpected)[:20],
            )
            # The hook did not run on this path (issue #1444).
            model.restore_pqmf_record(checkpoint)
            model.apply_pqmf_bank_option(
                source_global_step=checkpoint.get("global_step")
            )

            # A new Trainer clears the stale ckpt_path.
            del vars(args)["resume_from_checkpoint"]
            trainer = _build_trainer(args, loggers, num_gpus, num_speakers)
            trainer.fit(model)
    else:
        # チェックポイントが指定されていない場合は、通常通り学習を開始
        trainer.fit(model)


def load_state_dict(model, saved_state_dict):
    state_dict = model.state_dict()
    # Both sides may carry torch.compile's `_orig_mod.` segment (a compiled
    # sub-module's own state_dict starts with it); line the keys up first, or
    # every key below falls through to "use initialized value" (issue #1030).
    saved_state_dict = align_state_dict_keys(saved_state_dict, state_dict.keys())
    saved_state_dict = remap_weight_norm_keys(saved_state_dict, state_dict)
    new_state_dict = {}
    matched = 0

    for k, v in state_dict.items():
        if k in saved_state_dict:
            # Use saved value
            new_state_dict[k] = saved_state_dict[k]
            matched += 1
        else:
            # Use initialized value
            _LOGGER.debug("%s is not in the checkpoint", k)
            new_state_dict[k] = v

    if matched == 0:
        raise RuntimeError(
            "Single-speaker checkpoint: no key matches the model, so no weight "
            "would be transferred and training would start from random values "
            f"(model keys, first 3: {sorted(state_dict)[:3]}; checkpoint keys, "
            f"first 3: {sorted(saved_state_dict)[:3]})."
        )

    model.load_state_dict(new_state_dict)


# -----------------------------------------------------------------------------


if __name__ == "__main__":
    main()
