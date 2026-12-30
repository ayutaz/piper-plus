"""``--init-from-checkpoint``: start a new run from a checkpoint's weights.

``--resume_from_checkpoint`` continues a run: Lightning restores the
optimizer, the schedulers and the epoch. A checkpoint without that state
(the public zs-v1 ``base.ckpt``) makes the restore fail, and the entry point
then falls back to a ``strict=False`` weights-only load -- an error path that
also tolerates every missing or unexpected key. This is the explicit path:

* the whole ``VitsModel`` state_dict is loaded: generator, discriminators,
  and the DINO teacher (``spk_proj_teacher``) and center (``dino_center``);
* every model key must be in the checkpoint and the other way round, with
  the same shape, except keys named by ``allow_missing`` (keep their initial
  values) or ``allow_unexpected`` (ignored). A shape mismatch is always an
  error;
* the EMA state (``ema_generator_state`` / ``ema_spk_proj_state``) is
  restored into the ``EMACallback`` when the checkpoint has it, so the EMA
  continues from the checkpoint's averages (a decoder that the run keeps
  frozen exports the same averaged weights as the checkpoint); without it,
  or with ``reset_ema`` (``--init-reset-ema``), the EMA starts from the
  loaded weights: ``EMACallback.on_fit_start`` builds the shadows from the
  model's parameters when the fit starts, with ``num_updates`` 0;
* the epoch counter starts at 0 and the optimizer is new (built by
  ``configure_optimizers`` when the fit starts).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from ..checkpoint_io import load_checkpoint
from .commons import (
    align_state_dict_keys,
    canonical_state_dict,
    normalize_checkpoint_state_dict,
)
from .train_scope import pattern_matches


_LOGGER = logging.getLogger(__name__)

EMA_KEYS = ("ema_generator_state", "ema_spk_proj_state", "ema_discriminator_state")
_LIST_LIMIT = 20


def _allowed(key: str, patterns: Sequence[str]) -> bool:
    return any(pattern_matches(key, p) for p in patterns)


def _listing(keys: Sequence[str]) -> str:
    shown = ", ".join(keys[:_LIST_LIMIT])
    more = len(keys) - _LIST_LIMIT
    return shown + (f", ... ({more} more)" if more > 0 else "")


def load_init_checkpoint(
    path: str | Path,
    model,
    *,
    allow_missing: Sequence[str] = (),
    allow_unexpected: Sequence[str] = (),
    ema_callback=None,
    reset_ema: bool = False,
) -> dict:
    """Load *path*'s weights (and EMA state) into *model*; return the checkpoint.

    With *reset_ema* the checkpoint's EMA state is not used: the EMA starts
    from the loaded weights when the fit starts.

    Raises ``RuntimeError`` for a missing / unexpected key that the allow
    lists do not name, for a shape mismatch, and for an EMA state that does
    not fit the model.
    """
    allow_missing = list(allow_missing or ())
    allow_unexpected = list(allow_unexpected or ())
    source = str(path)
    # weights_only=True: a downloaded base never runs code pickled into it;
    # checkpoint_io maps the other OS's pathlib classes in hparams.
    checkpoint = load_checkpoint(path, mmap=False)
    state_dict = (
        checkpoint.get("state_dict") if isinstance(checkpoint, Mapping) else None
    )
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise RuntimeError(
            f"--init-from-checkpoint {source}: no state_dict in the checkpoint"
        )

    model_sd = model.state_dict()
    # Rejects HiFi-GAN checkpoints, migrates pre-FiLM decoders and DDP
    # weight-norm keys, like every other load path.
    normalized, _ = normalize_checkpoint_state_dict(
        state_dict, canonical_state_dict(model_sd), checkpoint_path=source
    )
    aligned = dict(align_state_dict_keys(normalized, model_sd.keys()))

    missing = [k for k in model_sd if k not in aligned]
    unexpected = [k for k in aligned if k not in model_sd]
    shape = [
        f"{k} (checkpoint {tuple(aligned[k].shape)}, model {tuple(model_sd[k].shape)})"
        for k in model_sd
        if k in aligned
        and torch.is_tensor(aligned[k])
        and tuple(aligned[k].shape) != tuple(model_sd[k].shape)
    ]
    bad_missing = [k for k in missing if not _allowed(k, allow_missing)]
    bad_unexpected = [k for k in unexpected if not _allowed(k, allow_unexpected)]
    for flag, patterns, keys in (
        ("--init-allow-missing", allow_missing, missing),
        ("--init-allow-unexpected", allow_unexpected, unexpected),
    ):
        for pattern in patterns:
            if not any(pattern_matches(k, pattern) for k in keys):
                _LOGGER.warning("%s %r matched no key", flag, pattern)
    if bad_missing or bad_unexpected or shape:
        parts = []
        if bad_missing:
            parts.append(
                f"{len(bad_missing)} model key(s) missing from the checkpoint: "
                f"{_listing(bad_missing)}"
            )
        if bad_unexpected:
            parts.append(
                f"{len(bad_unexpected)} unexpected checkpoint key(s) the model "
                f"does not have: {_listing(bad_unexpected)}"
            )
        if shape:
            parts.append(f"{len(shape)} shape mismatch(es): {_listing(shape)}")
        raise RuntimeError(
            f"--init-from-checkpoint {source} does not fit the model. "
            + "; ".join(parts)
            + ". Check that the dataset config (num_symbols, num_speakers, "
            "num_languages) and the model options (--quality, --no-wavlm, "
            "--band-split-mrd, --aux-*) match the checkpoint. Keys that may "
            "differ on purpose can be named with --init-allow-missing / "
            "--init-allow-unexpected (glob or module prefix); a shape mismatch "
            "cannot be allowed."
        )

    for key in unexpected:
        del aligned[key]
    model.load_state_dict(aligned, strict=not missing)
    _LOGGER.info(
        "--init-from-checkpoint %s: loaded %d tensor(s) (epoch %s, global_step %s "
        "in the checkpoint); training starts at epoch 0 with a new optimizer. "
        "Allowed missing: %s. Ignored unexpected: %s.",
        source,
        len(aligned),
        checkpoint.get("epoch", "?"),
        checkpoint.get("global_step", "?"),
        missing or "none",
        unexpected or "none",
    )

    # PQMF bank (issue #1444): keep the checkpoint's bank and its recorded
    # lineage; --pqmf-bank canonical replaces it.
    if hasattr(model, "restore_pqmf_record"):
        model.restore_pqmf_record(checkpoint)
        model.apply_pqmf_bank_option(source_global_step=checkpoint.get("global_step"))

    _restore_ema(checkpoint, model, ema_callback, source, reset=reset_ema)
    return checkpoint


def _check_shadow(name: str, shadow: Mapping, module) -> None:
    """Every shadow tensor must name a parameter of *module* with its shape.

    A shadow may cover only part of the module: the EMA tracks the parameters
    that required a gradient when it was built (a run that kept the decoder
    frozen saves an empty one), and the rest keep their raw weights.
    """
    expected = {n: tuple(p.shape) for n, p in module.named_parameters()}
    got = {n: tuple(t.shape) for n, t in shadow.items()}
    extra = sorted(set(got) - set(expected))
    shape = sorted(n for n in set(got) & set(expected) if got[n] != expected[n])
    if extra or shape:
        raise RuntimeError(
            f"--init-from-checkpoint: the checkpoint's EMA state {name} does not "
            f"fit the model (unexpected: {_listing(extra) or 'none'}; shape "
            f"mismatch: {_listing(shape) or 'none'})."
        )
    if len(got) < len(expected):
        _LOGGER.info(
            "--init-from-checkpoint: the EMA state %s covers %d of %d parameter(s); "
            "the others are not averaged",
            name,
            len(got),
            len(expected),
        )


def _restore_ema(
    checkpoint: Mapping, model, ema_callback, source: str, *, reset: bool = False
) -> None:
    states = {k: checkpoint.get(k) for k in EMA_KEYS if checkpoint.get(k)}
    if ema_callback is None:
        if states:
            _LOGGER.info(
                "--init-from-checkpoint: EMA is disabled (--no-ema); the "
                "checkpoint's EMA state is not used"
            )
        return
    if reset:
        # Drop any shadow built before the load, so on_fit_start builds every
        # shadow from the loaded weights (num_updates 0). The discriminator
        # EMA is only built from a checkpoint state, so it stays off.
        ema_callback.ema_generator = None
        ema_callback.ema_spk_proj = None
        ema_callback.ema_discriminator = None
        _LOGGER.info(
            "--init-from-checkpoint %s: --init-reset-ema, the checkpoint's EMA "
            "state (%s) is not used; the EMA starts from the loaded weights "
            "(num_updates=0)",
            source,
            ", ".join(states) or "none",
        )
        return
    if not states.get("ema_generator_state"):
        _LOGGER.info(
            "--init-from-checkpoint %s has no EMA state for the decoder: the EMA "
            "starts from the loaded weights",
            source,
        )
    if not states:
        return
    ema_callback.on_load_checkpoint(None, model, states)
    model_g = model.model_g
    if states.get("ema_generator_state") and ema_callback.ema_generator is not None:
        _check_shadow(
            "ema_generator_state", ema_callback.ema_generator.shadow_params, model_g.dec
        )
        _LOGGER.info(
            "--init-from-checkpoint: EMA state restored for the decoder "
            "(num_updates=%s); the EMA continues from it",
            ema_callback.ema_generator.num_updates,
        )
    if states.get("ema_spk_proj_state"):
        if ema_callback.ema_spk_proj is None:
            _LOGGER.warning(
                "--init-from-checkpoint: the checkpoint has an EMA state for "
                "spk_proj but the model has no spk_proj; it is not used"
            )
        else:
            _check_shadow(
                "ema_spk_proj_state",
                ema_callback.ema_spk_proj.shadow_params,
                model_g.spk_proj,
            )
    if (
        states.get("ema_discriminator_state")
        and ema_callback.ema_discriminator is not None
    ):
        _check_shadow(
            "ema_discriminator_state",
            ema_callback.ema_discriminator.shadow_params,
            model.model_d,
        )
