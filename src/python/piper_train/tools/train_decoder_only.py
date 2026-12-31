"""Retrain only the MB-iSTFT decoder of a checkpoint (issue #1444).

Every published MB-iSTFT checkpoint was trained against the legacy
(pre-2026-08) PQMF bank, so swapping in the canonical bank alone makes the
audio worse: the decoder has to be retrained against it. This tool retrains
the decoder, and only the decoder, on top of the frozen rest of a checkpoint:

- input ``z``: the frozen posterior encoder ``enc_q`` applied to the real
  spectrogram, sampled as in training (the decoder renders the same latent
  space the flow produces at synthesis time, so the result can replace the
  decoder of the checkpoint without retraining anything else);
- condition ``g``: the frozen ``spk_proj`` / ``emb_lang`` of the checkpoint,
  from the dataset's speaker embeddings (with the training-time noise);
- losses: the decoder terms of ``VitsModel.training_step_g`` (mel L1, MPD
  adversarial + feature matching, sub-band STFT against ``pqmf.analysis(y)``)
  with the checkpoint's coefficients; the discriminator is the checkpoint's
  MPD, trained alongside;
- start: the checkpoint's EMA decoder and EMA ``spk_proj`` (what an export
  uses), the checkpoint's MPD, fresh AdamW states.

``--band-split-mrd`` (off by default) adds the band-split multi-resolution
discriminator of ``--band-split-mrd`` in full training
(``vits.band_split_discriminator``, issue #1446) next to the MPD: its
adversarial + feature-matching loss, times ``--c-band-split-mrd``, joins the
decoder loss, and it trains in the discriminator optimizer after the MPD.
It continues from the checkpoint's ``model_d_bmrd.*`` when the checkpoint
has them and starts fresh (seeded with ``--seed``) otherwise; the run file
keeps it for a resume. It is training-only: export-checkpoint writes the
base's ``model_d_bmrd.*`` as the base had them (none if it had none), and
the ONNX does not change. Off, the losses, the optimizers, the run file and
the export are those of the tool without the option.

``--pqmf-bank canonical`` replaces the checkpoint's bank before training
(``--pqmf-bank checkpoint`` keeps it, the control run: the same extra
training without the bank change). The switch is recorded in the run file and
in the exported checkpoint (``checkpoint["pqmf_bank"]``), which
``detect_pqmf_variant`` reports.

Sub-commands::

    train              train (resumes from <out>/last.pt when it exists)
    export-checkpoint  write a Lightning checkpoint: the base checkpoint with
                       the run's decoder (live weights in the state dict, EMA
                       in ``ema_generator_state``) and discriminator, for
                       export_onnx / infer / fine-tuning

The research version (branch ``feat/zero-shot-speaker-identity``,
``docs/design/zero-shot-decoder-p1-design-2026-10-29.md`` section 5) also had
a speaker-conditioned MRD, a full-band STFT loss, decoder variants,
prior-path latents and its own data preparation. Only what the bank
comparison and the band-split MRD need is kept here; it reads the normal
training dataset (``dataset.jsonl`` with cached audio, spectrograms
and speaker embeddings).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import math
import os
import time
from pathlib import Path

import torch
from torch.nn import functional as F


_LOGGER = logging.getLogger("piper_train.tools.train_decoder_only")
# As DEFAULT_C_BAND_SPLIT_MRD of piper_train.__main__ (full training).
DEFAULT_C_BAND_SPLIT_MRD = 1.0

RUN_SCHEMA = "piper-decoder-only-run/1"
BANK_CHOICES = ("canonical", "checkpoint")
# Settings that must not change when a run is resumed.
_RESUME_KEYS = (
    "pqmf_bank",
    "lr",
    "betas",
    "eps",
    "grad_clip",
    "ema_decay",
    "seed",
    "band_split_mrd",
    "c_band_split_mrd",
)
# Config fields written to the run file only when the band-split MRD is on,
# so a run without it writes the config the tool wrote before the option.
_BMRD_CONFIG_KEYS = ("band_split_mrd", "c_band_split_mrd")
# State-dict prefix of the band-split MRD in a Lightning checkpoint.
_BMRD_PREFIX = "model_d_bmrd."


@dataclasses.dataclass
class TrainConfig:
    pqmf_bank: str = "canonical"
    lr: float = 2e-4
    betas: tuple[float, float] = (0.8, 0.99)
    eps: float = 1e-9
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    bf16: bool = False
    seed: int = 0
    band_split_mrd: bool = False
    c_band_split_mrd: float = 1.0

    def __post_init__(self):
        if self.pqmf_bank not in BANK_CHOICES:
            raise ValueError(
                f"pqmf_bank must be one of {BANK_CHOICES}, got {self.pqmf_bank!r}"
            )
        self.betas = tuple(self.betas)
        c = float(self.c_band_split_mrd)
        if not (math.isfinite(c) and c >= 0.0):
            raise ValueError(f"c_band_split_mrd must be finite and >= 0, got {c!r}")
        self.c_band_split_mrd = c

    def to_dict(self) -> dict:
        """The config for the run file (without the MRD fields when it is off)."""
        out = dataclasses.asdict(self)
        if not self.band_split_mrd:
            for key in _BMRD_CONFIG_KEYS:
                del out[key]
        return out


def file_sha256(path: str | os.PathLike) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def load_base(checkpoint_path, *, pqmf_bank: str, apply_ema: bool = True):
    """``(VitsModel, raw checkpoint)`` with the requested bank.

    Built from the checkpoint's hyperparameters without the WavLM
    discriminator and the CAM++ loss encoder (neither trains the decoder
    here). Loaded with every compatibility fixup of ``on_load_checkpoint``;
    a generator weight the checkpoint lacks stops the load. With
    ``apply_ema`` the decoder and ``spk_proj`` take the checkpoint's EMA
    weights, as an export would.
    """
    from piper_train.checkpoint_io import load_checkpoint  # noqa: PLC0415
    from piper_train.export_onnx import apply_checkpoint_ema  # noqa: PLC0415
    from piper_train.vits.commons import load_state_dict_checked  # noqa: PLC0415
    from piper_train.vits.lightning import VitsModel  # noqa: PLC0415

    if pqmf_bank not in BANK_CHOICES:
        raise ValueError(f"pqmf_bank must be one of {BANK_CHOICES}, got {pqmf_bank!r}")
    ckpt = load_checkpoint(checkpoint_path, mmap=False)
    hparams = {
        **ckpt["hyper_parameters"],
        "dataset": None,
        "use_wavlm_discriminator": False,
        "speaker_encoder_path": None,
        "pqmf_bank": pqmf_bank,
    }
    model = VitsModel(**hparams)
    model.on_load_checkpoint(ckpt)
    missing, _unexpected = load_state_dict_checked(
        model, ckpt["state_dict"], strict=False, source=str(checkpoint_path)
    )
    missing = sorted(k for k in missing if k.startswith("model_g."))
    if missing:
        raise ValueError(
            f"{checkpoint_path} has no value for {len(missing)} generator "
            f"weight(s): {', '.join(missing[:10])}"
        )
    # Idempotent; on_load_checkpoint already replaced the bank.
    model.apply_pqmf_bank_option(source_global_step=ckpt.get("global_step"))
    if apply_ema:
        apply_checkpoint_ema(model.model_g, ckpt)
    return model, ckpt


def band_split_mrd_state(checkpoint: dict) -> dict | None:
    """The checkpoint's band-split MRD weights (``model_d_bmrd.*``), or None."""
    state = {
        key[len(_BMRD_PREFIX) :]: value
        for key, value in checkpoint["state_dict"].items()
        if key.startswith(_BMRD_PREFIX)
    }
    return state or None


def build_band_split_mrd(state: dict | None, *, seed: int):
    """``(discriminator, init)``: loaded from ``state``, or fresh from ``seed``.

    The fresh weights are drawn from a forked random stream seeded with
    ``seed``, so building the discriminator leaves the global stream (the
    speaker-embedding noise and the segment slices) as it is without it.
    """
    from piper_train.vits import band_split_discriminator as bsd  # noqa: PLC0415

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        bmrd = bsd.BandSplitSpectrogramDiscriminator()
    if state is None:
        return bmrd, "fresh"
    bmrd.load_state_dict(state)  # strict: another layout stops here
    return bmrd, "checkpoint"


class DecoderOnlyTrainer:
    """Train ``model.model_g.dec`` and ``model.model_d``; freeze the rest.

    With ``config.band_split_mrd`` the band-split MRD (``self.bmrd``) trains
    alongside the MPD; ``base_bmrd_state`` (``band_split_mrd_state`` of the
    base checkpoint) is where it starts, None for fresh weights.
    """

    def __init__(
        self,
        model,
        config: TrainConfig,
        *,
        device,
        base_sha256: str,
        base_bmrd_state: dict | None = None,
    ):
        from piper_train.vits.ema import ExponentialMovingAverage  # noqa: PLC0415

        if model.hparams.get("pqmf_bank", "checkpoint") != config.pqmf_bank:
            raise ValueError(
                f"model was loaded with pqmf_bank={model.hparams.get('pqmf_bank')!r}"
                f", config says {config.pqmf_bank!r}"
            )
        self.model = model
        self.config = config
        self.device = torch.device(device)
        self.base_sha256 = base_sha256
        self.hp = model.hparams
        torch.manual_seed(config.seed)

        model.to(self.device)
        model_g, dec = model.model_g, model.model_g.dec
        model_g.requires_grad_(False)
        dec.requires_grad_(True)
        model.model_d.requires_grad_(True)
        model_g.eval()  # frozen parts: no dropout in enc_q
        dec.train()
        model.model_d.train()
        if dec.pqmf is not model.pqmf:
            raise ValueError("decoder and sub-band loss must share one PQMF")

        self.bmrd = None
        self.bmrd_init = None
        if config.band_split_mrd:
            self.bmrd, self.bmrd_init = build_band_split_mrd(
                base_bmrd_state, seed=config.seed
            )
            self.bmrd.to(self.device).train()
            self.bmrd.requires_grad_(True)
            if self.bmrd_init == "checkpoint":
                _LOGGER.info(
                    "band-split MRD: continuing from the base checkpoint's "
                    "model_d_bmrd (c_band_split_mrd=%s)",
                    config.c_band_split_mrd,
                )
            else:
                _LOGGER.info(
                    "band-split MRD: the base checkpoint has none, starting "
                    "fresh (seed %d, c_band_split_mrd=%s)",
                    config.seed,
                    config.c_band_split_mrd,
                )

        self.dec_params = [p for p in dec.parameters() if p.requires_grad]
        # MPD first, then the band-split MRD (as VitsModel.discriminator_parameters).
        self.d_params = list(model.model_d.parameters())
        if self.bmrd is not None:
            self.d_params += list(self.bmrd.parameters())
        opt = {"lr": config.lr, "betas": config.betas, "eps": config.eps}
        self.opt_g = torch.optim.AdamW(self.dec_params, **opt)
        self.opt_d = torch.optim.AdamW(self.d_params, **opt)
        self.ema = ExponentialMovingAverage(dec, decay=config.ema_decay)
        self.global_step = 0
        self.segment_frames = self.hp.segment_size // self.hp.hop_length

    def _autocast(self):
        return torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.config.bf16
        )

    @torch.no_grad()
    def _inputs(self, batch):
        """``(z_slice, g, y, y_mel)`` from the frozen encoder, as in training."""
        from piper_train.vits.commons import (  # noqa: PLC0415
            rand_slice_segments,
            slice_segments,
        )
        from piper_train.vits.mel_processing import spec_to_mel_torch  # noqa: PLC0415

        hp, model_g = self.hp, self.model.model_g
        spec = batch.spectrograms.to(self.device)
        spec_lengths = batch.spectrogram_lengths.to(self.device)
        audio = batch.audios.to(self.device)
        lid = None if batch.language_ids is None else batch.language_ids.to(self.device)
        emb = batch.speaker_embeddings
        if emb is None and getattr(model_g, "spk_proj", None) is not None:
            raise ValueError(_MISSING_EMBEDDINGS)
        if emb is not None:
            emb = emb.to(self.device).float()
            # Same perturbation as VitsModel.training_step_g.
            sigma = getattr(hp, "spk_emb_noise_sigma", 0.05)
            emb = F.normalize(emb + torch.randn_like(emb) * sigma, p=2, dim=-1)
        g = model_g._get_global_conditioning(None, lid, speaker_embeddings=emb)
        z, _m_q, _logs_q, _mask = model_g.enc_q(spec, spec_lengths, g=g)
        z_slice, ids = rand_slice_segments(z, spec_lengths, self.segment_frames)
        mel = spec_to_mel_torch(
            spec,
            hp.filter_length,
            hp.mel_channels,
            hp.sample_rate,
            hp.mel_fmin,
            hp.mel_fmax,
        )
        y_mel = slice_segments(mel, ids, self.segment_frames)
        y = slice_segments(audio, ids * hp.hop_length, hp.segment_size).contiguous()
        return z_slice, g, y, y_mel

    def step(self, batch) -> dict[str, float]:
        from piper_train.vits.losses import (  # noqa: PLC0415
            discriminator_loss,
            feature_loss,
            generator_loss,
        )
        from piper_train.vits.mel_processing import (  # noqa: PLC0415
            mel_spectrogram_torch,
        )

        hp, model, cfg = self.hp, self.model, self.config
        z_slice, g, y, y_mel = self._inputs(batch)
        with self._autocast():
            y_hat, o_mb = model.model_g.dec(z_slice, g=g)
        y_hat = y_hat.float()

        # --- discriminator ---
        with self._autocast():
            d_real, d_fake, _, _ = model.model_d(y, y_hat.detach())
        with torch.autocast(self.device.type, enabled=False):
            loss_disc, _, _ = discriminator_loss(d_real, d_fake)
        loss_disc_all = loss_disc
        if self.bmrd is not None:
            with self._autocast():
                b_real, b_fake, _, _ = self.bmrd(y, y_hat.detach())
            with torch.autocast(self.device.type, enabled=False):
                loss_disc_bmrd, _, _ = discriminator_loss(b_real, b_fake)
            loss_disc_all = loss_disc + loss_disc_bmrd * cfg.c_band_split_mrd
        self.opt_d.zero_grad(set_to_none=True)
        loss_disc_all.backward()
        torch.nn.utils.clip_grad_norm_(self.d_params, cfg.grad_clip)
        self.opt_d.step()

        # --- decoder ---
        with self._autocast():
            _, d_fake, fmap_r, fmap_g = model.model_d(y, y_hat)
        with torch.autocast(self.device.type, enabled=False):
            y_hat_mel = mel_spectrogram_torch(
                y_hat.squeeze(1),
                hp.filter_length,
                hp.mel_channels,
                hp.sample_rate,
                hp.hop_length,
                hp.win_length,
                hp.mel_fmin,
                hp.mel_fmax,
            )
            loss_mel = F.l1_loss(y_mel, y_hat_mel) * hp.c_mel
            loss_gen, _ = generator_loss(d_fake)
            loss_fm = feature_loss(fmap_r, fmap_g)
            # The sub-band target goes through the same (switched) PQMF as
            # the decoder's synthesis.
            loss_sub_stft = (
                model.sub_stft_loss(o_mb.float(), model.pqmf.analysis(y))
                * hp.c_sub_stft
            )
            loss_gen_all = loss_gen + loss_fm + loss_mel + loss_sub_stft
        if self.bmrd is not None:
            with self._autocast():
                _, b_fake, b_fmap_r, b_fmap_g = self.bmrd(y, y_hat)
            with torch.autocast(self.device.type, enabled=False):
                loss_gen_bmrd, _ = generator_loss(b_fake)
                loss_fm_bmrd = feature_loss(b_fmap_r, b_fmap_g)
                loss_gen_all = (
                    loss_gen_all + (loss_gen_bmrd + loss_fm_bmrd) * cfg.c_band_split_mrd
                )
        self.opt_g.zero_grad(set_to_none=True)
        loss_gen_all.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.dec_params, cfg.grad_clip)
        self.opt_g.step()
        # The decoder's backward also filled the discriminator's grads; they
        # are discarded (zero_grad before the next discriminator step).
        for p in self.d_params:
            p.grad = None
        self.ema.update()
        self.global_step += 1
        logs = {
            "loss_gen_all": loss_gen_all,
            "loss_mel": loss_mel,
            "loss_gen": loss_gen,
            "loss_fm": loss_fm,
            "loss_sub_stft": loss_sub_stft,
            "loss_disc": loss_disc,
            "grad_norm_dec": grad_norm,
        }
        if self.bmrd is not None:
            logs["loss_gen_bmrd"] = loss_gen_bmrd
            logs["loss_fm_bmrd"] = loss_fm_bmrd
            logs["loss_disc_bmrd"] = loss_disc_bmrd
        return {k: float(v.detach()) for k, v in logs.items()}

    # --- run files ----------------------------------------------------------

    def state(self) -> dict:
        from piper_train.vits.mb_istft import PQMF_BANK_RECORD_KEY  # noqa: PLC0415

        model = self.model
        state = {
            "schema": RUN_SCHEMA,
            "config": self.config.to_dict(),
            "base_checkpoint_sha256": self.base_sha256,
            "global_step": self.global_step,
            PQMF_BANK_RECORD_KEY: model.pqmf_bank_record(),
            "dec": model.model_g.dec.state_dict(),
            "ema": self.ema.state_dict(),
            "model_d": model.model_d.state_dict(),
            "opt_g": self.opt_g.state_dict(),
            "opt_d": self.opt_d.state_dict(),
            "rng": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else [],
            },
        }
        if self.bmrd is not None:
            state["bmrd"] = self.bmrd.state_dict()
            state["bmrd_init"] = self.bmrd_init
        return state

    def save(self, path) -> None:
        path = Path(path)
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(self.state(), tmp)
        os.replace(tmp, path)

    def load(self, path) -> dict:
        run = torch.load(path, map_location="cpu", weights_only=True)
        if run.get("schema") != RUN_SCHEMA:
            raise ValueError(f"{path} is not a {RUN_SCHEMA} run file")
        if run["base_checkpoint_sha256"] != self.base_sha256:
            raise ValueError(
                f"{path} was trained from another base checkpoint "
                f"(sha256 {run['base_checkpoint_sha256']}, not {self.base_sha256})"
            )
        saved = TrainConfig(**run["config"])
        current = self.config
        for key in _RESUME_KEYS:
            if getattr(saved, key) != getattr(current, key):
                raise ValueError(
                    f"{path} was trained with {key}={getattr(saved, key)!r}, "
                    f"not {getattr(current, key)!r}"
                )
        model = self.model
        model.model_g.dec.load_state_dict(run["dec"])
        self.ema.load_state_dict(run["ema"])
        self.ema.to(self.device)
        model.model_d.load_state_dict(run["model_d"])
        if self.bmrd is not None:
            self.bmrd.load_state_dict(run["bmrd"])
            self.bmrd_init = run["bmrd_init"]
            _LOGGER.info(
                "band-split MRD: resumed from %s (first started %s)",
                path,
                self.bmrd_init,
            )
        self.opt_g.load_state_dict(run["opt_g"])
        self.opt_d.load_state_dict(run["opt_d"])
        torch.set_rng_state(run["rng"]["torch"].cpu())
        if run["rng"]["cuda"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in run["rng"]["cuda"]])
        self.global_step = int(run["global_step"])
        return run


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

_MISSING_EMBEDDINGS = (
    "this checkpoint is conditioned on speaker embeddings; the dataset has "
    "none (speaker_embedding_path in dataset.jsonl). Add them with "
    "python -m piper_train.extract_speaker_embedding --encoder <CAM++ ONNX> "
    "--dataset-dir <dataset> --per-utterance"
)


def make_loader(model, dataset_dir, *, batch_size, seed, step, num_workers):
    """The training dataset of ``dataset_dir``, shuffled with ``seed + step``.

    Reseeding with the step makes a resumed run deterministic (the order
    after a resume differs from an uninterrupted run, as in the research
    tool).
    """
    from piper_train.vits.dataset import PiperDataset, UtteranceCollate  # noqa: PLC0415

    hp = model.hparams
    dataset = PiperDataset(
        [Path(dataset_dir) / "dataset.jsonl"], filter_length=hp.filter_length
    )
    if len(dataset) < batch_size:
        raise ValueError(
            f"{dataset_dir}: {len(dataset)} utterance(s), fewer than one batch "
            f"of {batch_size}"
        )
    if getattr(model.model_g, "spk_proj", None) is not None and not any(
        utt.speaker_embedding_path is not None for utt in dataset.utterances
    ):
        raise ValueError(f"{dataset_dir}: {_MISSING_EMBEDDINGS}")
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        collate_fn=UtteranceCollate(
            # Speaker IDs are never read: a multi-speaker checkpoint is
            # conditioned on the speaker embeddings through spk_proj (as it
            # was trained and as it synthesizes), a single-speaker one on
            # emb_lang alone. Requiring IDs only refused single-speaker
            # datasets (preprocess --single-speaker writes none).
            is_multispeaker=False,
            segment_size=hp.segment_size,
            is_multilanguage=hp.num_languages > 1,
        ),
        generator=torch.Generator().manual_seed(seed + step),
    )


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def build_checkpoint(base_checkpoint, run: dict, run_path=None) -> dict:
    """A Lightning checkpoint: the base with the run's decoder and MPD.

    Everything outside the decoder and the MPD is the base checkpoint's own
    (non-EMA) state. The live decoder goes into ``state_dict`` and its EMA
    into ``ema_generator_state``, so ``export_onnx`` applies the EMA as it
    does for any checkpoint. Optimizer states are dropped (they belong to the
    base run); ``decoder_only`` records where the decoder came from.
    """
    import pytorch_lightning as pl  # noqa: PLC0415

    from piper_train.vits.mb_istft import PQMF_BANK_RECORD_KEY  # noqa: PLC0415

    config = TrainConfig(**run["config"])
    model, base = load_base(
        base_checkpoint, pqmf_bank=config.pqmf_bank, apply_ema=False
    )
    model.model_g.dec.load_state_dict(run["dec"])
    model.model_d.load_state_dict(run["model_d"])
    state_dict = model.state_dict()
    # Weights this model was built without (the WavLM discriminator) stay as
    # the base had them, so fine-tuning from the result can still use them.
    for key, value in base["state_dict"].items():
        if key not in state_dict and not key.startswith(
            ("model_g.", "model_d.", "pqmf.")
        ):
            state_dict[key] = value
    out = {
        "state_dict": state_dict,
        "hyper_parameters": {**base["hyper_parameters"], "pqmf_bank": config.pqmf_bank},
        "pytorch-lightning_version": base.get(
            "pytorch-lightning_version", pl.__version__
        ),
        "epoch": base.get("epoch", 0),
        "global_step": base.get("global_step", 0),
        "ema_generator_state": run["ema"],
        "decoder_only": {
            "schema": RUN_SCHEMA,
            "steps": int(run["global_step"]),
            "config": run["config"],
            "base_checkpoint_sha256": run["base_checkpoint_sha256"],
            "run": None if run_path is None else str(run_path),
            "run_sha256": None if run_path is None else file_sha256(run_path),
        },
    }
    if base.get("ema_spk_proj_state"):
        out["ema_spk_proj_state"] = base["ema_spk_proj_state"]
    model.on_save_checkpoint(out)
    if out[PQMF_BANK_RECORD_KEY] != run[PQMF_BANK_RECORD_KEY]:
        raise ValueError(
            f"bank record {out[PQMF_BANK_RECORD_KEY]} differs from the run's "
            f"{run[PQMF_BANK_RECORD_KEY]}"
        )
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _train(args) -> int:
    if args.c_band_split_mrd is not None and not args.band_split_mrd:
        _LOGGER.warning("--c-band-split-mrd has no effect without --band-split-mrd")
    config = TrainConfig(
        pqmf_bank=args.pqmf_bank,
        lr=args.lr,
        ema_decay=args.ema_decay,
        bf16=args.bf16,
        seed=args.seed,
        band_split_mrd=args.band_split_mrd,
        c_band_split_mrd=(
            DEFAULT_C_BAND_SPLIT_MRD
            if args.c_band_split_mrd is None
            else args.c_band_split_mrd
        ),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    base_sha256 = file_sha256(args.base_checkpoint)
    model, ckpt = load_base(args.base_checkpoint, pqmf_bank=args.pqmf_bank)
    base_bmrd_state = band_split_mrd_state(ckpt) if config.band_split_mrd else None
    del ckpt
    trainer = DecoderOnlyTrainer(
        model,
        config,
        device=args.device,
        base_sha256=base_sha256,
        base_bmrd_state=base_bmrd_state,
    )
    last = args.out / "last.pt"
    if last.exists():
        trainer.load(last)
        _LOGGER.info("resumed at step %d", trainer.global_step)
    meta = args.out / "run.json"
    if not meta.exists():
        record = {
            "schema": RUN_SCHEMA,
            "config": config.to_dict(),
            "base_checkpoint": str(args.base_checkpoint),
            "base_checkpoint_sha256": base_sha256,
            "pqmf_bank": model.pqmf_bank_record(),
            "dataset_dir": str(args.dataset_dir),
            "batch_size": args.batch_size,
            "steps": args.steps,
        }
        if trainer.bmrd is not None:
            record["band_split_mrd"] = {
                "init": trainer.bmrd_init,
                "c": config.c_band_split_mrd,
            }
        meta.write_text(
            json.dumps(
                record,
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
    loader = make_loader(
        model,
        args.dataset_dir,
        batch_size=args.batch_size,
        seed=args.seed,
        step=trainer.global_step,
        num_workers=args.num_workers,
    )
    window: list[dict] = []
    t0 = time.time()
    with open(args.out / "log.jsonl", "a", encoding="utf-8") as log:
        while trainer.global_step < args.steps:
            for batch in loader:
                logs = trainer.step(batch)
                if not all(math.isfinite(v) for v in logs.values()):
                    raise SystemExit(
                        f"non-finite loss at step {trainer.global_step}: {logs}"
                    )
                window.append(logs)
                step = trainer.global_step
                if step % args.log_every == 0 or step >= args.steps:
                    mean = {k: sum(w[k] for w in window) / len(window) for k in logs}
                    rate = len(window) / max(time.time() - t0, 1e-9)
                    log.write(json.dumps({"step": step, "steps_per_s": rate, **mean}))
                    log.write("\n")
                    log.flush()
                    _LOGGER.info(
                        "step %d %.2f it/s mel %.3f sub %.3f disc %.3f",
                        step,
                        rate,
                        mean["loss_mel"],
                        mean["loss_sub_stft"],
                        mean["loss_disc"],
                    )
                    window, t0 = [], time.time()
                if step % args.save_every == 0 or step >= args.steps:
                    trainer.save(last)
                    if step % args.keep_every == 0 or step >= args.steps:
                        trainer.save(args.out / f"step{step:07d}.pt")
                if step >= args.steps:
                    break
    return 0


def _export_checkpoint(args) -> int:
    run = torch.load(args.run, map_location="cpu", weights_only=True)
    if run.get("schema") != RUN_SCHEMA:
        raise SystemExit(f"{args.run} is not a {RUN_SCHEMA} run file")
    if run["base_checkpoint_sha256"] != file_sha256(args.base_checkpoint):
        raise SystemExit(f"{args.run} was not trained from {args.base_checkpoint}")
    out = build_checkpoint(args.base_checkpoint, run, run_path=args.run)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    torch.save(out, tmp)
    os.replace(tmp, args.out)
    _LOGGER.info("wrote %s (pqmf_bank %s)", args.out, out["pqmf_bank"])
    return 0


def _non_negative_float(text: str) -> float:
    value = float(text)
    if not (math.isfinite(value) and value >= 0.0):
        raise argparse.ArgumentTypeError(f"must be finite and >= 0, got {text!r}")
    return value


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def main_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m piper_train.tools.train_decoder_only",
        description=__doc__.splitlines()[0],
    )
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train the decoder (resumes from <out>/last.pt)")
    t.add_argument("--base-checkpoint", type=Path, required=True)
    t.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="directory with dataset.jsonl (the training format)",
    )
    t.add_argument("--out", type=Path, required=True, help="run directory")
    t.add_argument("--steps", type=_positive, required=True)
    t.add_argument(
        "--pqmf-bank",
        choices=BANK_CHOICES,
        required=True,
        help="canonical: replace the checkpoint's bank before training; "
        "checkpoint: keep it (control run)",
    )
    t.add_argument("--batch-size", type=_positive, default=16)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--ema-decay", type=float, default=0.999)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--bf16", action="store_true")
    t.add_argument(
        "--band-split-mrd",
        action="store_true",
        help="also train against the band-split multi-resolution "
        "discriminator of full training (STFT 2048/1024/512, 5 bands): from "
        "the base checkpoint's model_d_bmrd when it has one, fresh otherwise. "
        "Training only; export-checkpoint and the ONNX do not change",
    )
    t.add_argument(
        "--c-band-split-mrd",
        type=_non_negative_float,
        default=None,
        help="weight of its adversarial + feature-matching loss "
        f"(default {DEFAULT_C_BAND_SPLIT_MRD}); no effect without --band-split-mrd",
    )
    t.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    t.add_argument("--num-workers", type=int, default=2)
    t.add_argument("--log-every", type=_positive, default=100)
    t.add_argument("--save-every", type=_positive, default=1000)
    t.add_argument("--keep-every", type=_positive, default=10000)
    t.set_defaults(func=_train)

    e = sub.add_parser(
        "export-checkpoint",
        help="write a Lightning checkpoint with the run's decoder",
    )
    e.add_argument("--base-checkpoint", type=Path, required=True)
    e.add_argument("--run", type=Path, required=True, help="a run file (last.pt)")
    e.add_argument("--out", type=Path, required=True)
    e.set_defaults(func=_export_checkpoint)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO)
    args = main_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
