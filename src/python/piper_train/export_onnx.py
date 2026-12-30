#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from .checkpoint_io import load_from_checkpoint_weights_only
from .tools.convert_fp16 import convert_fp16
from .vits import commons
from .vits.commons import (
    migrate_prefilm_decoder_cond,
    normalize_checkpoint_state_dict,
    remap_weight_norm_keys,
)
from .vits.lightning import VitsModel


if TYPE_CHECKING:
    from .vits.models import SynthesizerTrn


# PosixPath/safe_globals shim moved to piper_train._compat (eagerly loaded by package __init__).


_LOGGER = logging.getLogger("piper_train.export_onnx")

OPSET_VERSION = 15


def build_infer_forward(
    model: SynthesizerTrn,
    *,
    stochastic: bool = True,
) -> callable:
    """Build an inference-only forward function for ONNX export.

    The returned callable replaces ``model.forward`` before
    ``torch.onnx.export()`` so that the exported graph contains only
    the inference path (no discriminator, no training loss).

    This is a thin wrapper around :meth:`SynthesizerTrn.infer` that
    handles scale unpacking, ``onnx_export_mode`` management, and
    return-value transformation.

    Parameters
    ----------
    model : SynthesizerTrn
        The generator model (``model_g``). Must already have
        ``remove_weight_norm()`` applied on ``model.dec``.
    stochastic : bool
        If True, sample z_p with noise (production default).
        If False, use the mean (deterministic / debug).

    Returns
    -------
    callable
        A forward function with signature::

            infer_forward(text, text_lengths, scales,
                sid=None, lid=None, prosody_features=None,
                speaker_embedding=None,
                speaker_embedding_mask=None)
            -> (audio: Tensor, durations: Tensor)
    """
    # Configure stochastic/deterministic mode ONCE at build time
    # (not inside forward, to avoid "state_dict changed during tracing" errors).
    # model.onnx_export_mode: controls noise injection (True = deterministic).
    # model.dp.onnx_export_mode: same for duration predictor.
    # model.dec.onnx_export_mode: makes the decoder return fullband only (always True for export).
    model.onnx_export_mode = not stochastic
    if hasattr(model, "dp"):
        model.dp.onnx_export_mode = not stochastic

    def infer_forward(
        text,
        text_lengths,
        scales,
        sid=None,
        lid=None,
        prosody_features=None,
        speaker_embedding=None,
    ):
        noise_scale = scales[0]
        length_scale = scales[1]
        noise_scale_w = scales[2]

        # model.infer() uses onnx_export_mode to decide whether to add noise:
        #   onnx_export_mode=True  → z_p = m_p          (deterministic)
        #   onnx_export_mode=False → z_p = m_p + noise   (stochastic)
        # We set it here to match the stochastic flag, restoring the
        # onnx_export_mode is set globally via set_export_mode() before
        # torch.onnx.export(). Do NOT toggle it here — changing module
        # attributes inside the traced forward causes
        # "state_dict changed after running the tracer" errors.
        audio, _attn, _y_mask, _latents, durations = model.infer(
            text,
            text_lengths,
            sid=sid,
            lid=lid,
            noise_scale=noise_scale,
            length_scale=length_scale,
            noise_scale_w=noise_scale_w,
            prosody_features=prosody_features,
            speaker_embeddings=speaker_embedding,
        )

        return audio, durations

    return infer_forward


def apply_ema_shadow_params(
    decoder: torch.nn.Module,
    shadow_params: dict,
) -> tuple[int, int]:
    """Apply pre-loaded EMA shadow parameters to the decoder module.

    This is the pure-logic function that copies shadow parameters into
    *decoder* **in-place** without any file I/O.  It can be unit-tested
    with in-memory dicts (no checkpoint files needed).

    IMPORTANT: This must be called BEFORE ``remove_weight_norm()``, because
    EMA shadow params use ``weight_g``/``weight_v`` keys. ``remove_weight_norm()``
    fuses them into a single ``weight`` tensor, making EMA keys unmatchable.

    Parameters
    ----------
    decoder : torch.nn.Module
        The decoder sub-module (``model_g.dec``) whose parameters will be
        overwritten with EMA shadow values.
    shadow_params : dict
        Mapping of parameter name → shadow tensor, typically from
        ``checkpoint["ema_generator_state"]["shadow_params"]``.

    Returns
    -------
    (applied, skipped) : tuple[int, int]
        Number of parameters applied and skipped.
    """
    applied = 0
    skipped = 0
    dec_params = dict(decoder.named_parameters())
    decoder_sd = decoder.state_dict()
    # Shadow params carry the checkpoint's own key format and shapes, so they
    # need the same fixups as the state_dict: weight_norm key remapping
    # (DDP parametrized <-> legacy), then the pre-FiLM widening. Without the
    # latter, `Tensor.copy_` cannot broadcast (256, 512, 1) onto
    # (512, 512, 1) and raises (issue #616). Both are no-ops for checkpoints
    # that are already in the current format.
    shadow_params = remap_weight_norm_keys(shadow_params, decoder_sd)
    shadow_params, _ = migrate_prefilm_decoder_cond(shadow_params, decoder_sd)
    with torch.no_grad():
        for name, shadow_param in shadow_params.items():
            if name in dec_params:
                dec_params[name].copy_(shadow_param)
                applied += 1
            else:
                skipped += 1

    if applied > 0:
        _LOGGER.info(
            "Applied EMA weights to decoder: %d parameters (skipped %d)",
            applied,
            skipped,
        )
    else:
        _LOGGER.warning("EMA state found but no matching decoder parameters")

    return applied, skipped


def apply_ema_weights(
    decoder: torch.nn.Module,
    checkpoint_path: str | Path,
) -> tuple[int, int]:
    """High-level convenience: load checkpoint and apply EMA shadow weights.

    Loads the checkpoint, extracts ``ema_generator_state.shadow_params``,
    and delegates to :func:`apply_ema_shadow_params`.

    Parameters
    ----------
    decoder : torch.nn.Module
        The decoder sub-module (``model_g.dec``) whose parameters will be
        overwritten with EMA shadow values.
    checkpoint_path : str | Path
        Path to the ``.ckpt`` file containing ``ema_generator_state``.

    Returns
    -------
    (applied, skipped) : tuple[int, int]
        Number of parameters applied and skipped.
        ``(0, 0)`` if no EMA state was found in the checkpoint.
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    ema_state = ckpt.get("ema_generator_state")

    if not ema_state or "shadow_params" not in ema_state:
        _LOGGER.info("No EMA state found in checkpoint, skipping EMA")
        del ckpt
        return 0, 0

    result = apply_ema_shadow_params(decoder, ema_state["shadow_params"])
    del ckpt
    return result


def apply_checkpoint_ema(model_g, ckpt: dict) -> None:
    """Apply the EMA weights in a loaded checkpoint to the decoder and spk_proj.

    Shared by ``export_onnx`` and ``export_onnx_streaming`` so both graphs get
    the same weights. Must run BEFORE ``model_g.dec.remove_weight_norm()``:
    the shadow params use ``weight_g``/``weight_v`` keys, which
    ``remove_weight_norm()`` fuses into ``weight``.
    """
    has_spk_proj = hasattr(model_g, "spk_proj")

    # --- EMA decoder ---
    ema_state = ckpt.get("ema_generator_state")
    if ema_state and "shadow_params" in ema_state:
        # Delegate to the shared helper rather than re-implementing the copy
        # loop: it owns the key remapping and the pre-FiLM migration, and a
        # second copy of that logic here is exactly how the two drifted apart.
        apply_ema_shadow_params(model_g.dec, ema_state["shadow_params"])
    else:
        _LOGGER.info("No EMA state found in checkpoint, skipping EMA")

    # --- EMA spk_proj ---
    ema_spk_proj_state = ckpt.get("ema_spk_proj_state")
    if ema_spk_proj_state and "shadow_params" in ema_spk_proj_state and has_spk_proj:
        applied = 0
        skipped = 0
        spk_proj_params = dict(model_g.spk_proj.named_parameters())
        shadow = remap_weight_norm_keys(
            ema_spk_proj_state["shadow_params"], spk_proj_params
        )
        for name, shadow_param in shadow.items():
            if name in spk_proj_params:
                spk_proj_params[name].data.copy_(shadow_param)
                applied += 1
            else:
                skipped += 1
        if applied > 0:
            _LOGGER.info(
                "Applied EMA weights to spk_proj: %d parameters (skipped %d)",
                applied,
                skipped,
            )
        else:
            _LOGGER.warning("EMA spk_proj state found but no matching parameters")
    elif has_spk_proj:
        _LOGGER.info("No EMA spk_proj state found in checkpoint, skipping")


def _strip_orig_mod(state_dict: dict) -> tuple[dict, int]:
    """Remove ``._orig_mod.`` inserted by ``torch.compile`` from state_dict keys.

    When a checkpoint is saved while ``torch.compile`` is active, parameter keys
    get an ``_orig_mod`` prefix (e.g. ``model_g.dec._orig_mod.conv_pre.weight``).
    ``load_from_checkpoint(strict=False)`` silently ignores these mismatched keys,
    leaving weights uninitialised.  This helper strips the prefix so the weights
    can be loaded correctly.

    Returns ``(cleaned_dict, n_stripped)``.  The original dict is not mutated.
    Only keys that actually contain ``._orig_mod.`` are renamed; others are
    passed through unchanged.
    """
    cleaned: dict = {}
    n_stripped = 0
    for key, value in state_dict.items():
        new_key = key.replace("._orig_mod.", ".")
        if new_key != key:
            n_stripped += 1
        cleaned[new_key] = value
    if n_stripped > 0:
        _LOGGER.info(
            "Stripped '_orig_mod' prefix from %d state_dict keys (torch.compile artifact)",
            n_stripped,
        )
    return cleaned, n_stripped


def should_unify_emb_lang(
    unify_flag: bool | None,
    num_speakers: int,
    num_languages: int,
) -> bool:
    """Determine whether emb_lang unification should be performed.

    Parameters
    ----------
    unify_flag : bool or None
        CLI flag value. None means auto-detect.
    num_speakers : int
        Number of speakers in the model.
    num_languages : int
        Number of languages in the model.

    Returns
    -------
    bool
        True if emb_lang should be unified.
    """
    if unify_flag is None:
        return (num_speakers <= 1) and (num_languages > 1)
    return unify_flag


def unify_emb_lang_weights(model_g, source: int = 0) -> None:
    """Copy emb_lang[source] to all other language embeddings.

    Parameters
    ----------
    model_g : SynthesizerTrn
        The generator model with emb_lang attribute.
    source : int
        Source language index to copy from.

    Raises
    ------
    ValueError
        If source is out of range.
    """
    num_languages = model_g.n_languages
    if source < 0 or source >= num_languages:
        raise ValueError(
            f"--unify-emb-lang-source must be 0..{num_languages - 1}, got {source}"
        )
    with torch.no_grad():
        emb_lang = model_g.emb_lang.weight  # [num_languages, gin_channels]
        source_emb = emb_lang[source].clone()
        for i in range(num_languages):
            if i != source:
                emb_lang[i].copy_(source_emb)
    _LOGGER.info(
        "Unified emb_lang: copied lang[%d] to all %d languages",
        source,
        num_languages,
    )


def simplify_onnx_model(
    onnx_path: Path,
    check_n: int = 3,
    input_data: dict[str, np.ndarray] | None = None,
) -> bool:
    """
    Simplify ONNX model using onnxsim-prebuilt with validation.

    Args:
        onnx_path: Path to ONNX model file
        check_n: Number of validation checks to perform
        input_data: Sample inputs for the validation checks. The exported
            graphs have dynamic axes, and onnxsim cannot make up values for a
            dynamic input (it stops with "The shape of input ... has dynamic
            size"), nor valid phoneme IDs; without this every check fails.
            Use zero noise scales so the comparison is deterministic.

    Returns:
        True if simplification succeeded, False otherwise
    """
    try:
        import onnx  # noqa: PLC0415
        from onnxsim import simplify  # noqa: PLC0415

        _LOGGER.info("Loading ONNX model for simplification: %s", onnx_path)
        original_model = onnx.load(str(onnx_path))
        original_size = onnx_path.stat().st_size

        _LOGGER.info("Simplifying ONNX model...")
        simplified_model, check_passed = simplify(
            original_model,
            check_n=check_n,
            perform_optimization=True,
            skip_fuse_bn=False,  # VITSには通常BatchNormがないので安全
            input_data=input_data,
        )

        if not check_passed:
            _LOGGER.error("ONNX model simplification failed validation")
            return False

        # Save simplified model
        onnx.save(simplified_model, str(onnx_path))
        new_size = onnx_path.stat().st_size
        reduction_percent = ((original_size - new_size) / original_size) * 100

        _LOGGER.info(
            "Model simplified successfully: %s (%.1f%% size reduction: %d -> %d bytes)",
            onnx_path,
            reduction_percent,
            original_size,
            new_size,
        )
        return True

    except ImportError:
        _LOGGER.warning(
            "onnxsim-prebuilt not installed. Install with: pip install onnxsim-prebuilt"
        )
        return False
    except Exception as e:
        _LOGGER.error("ONNX model simplification failed: %s", e)
        return False


def sample_feeds_for_graph(
    onnx_path: Path, phoneme_length: int = 50
) -> dict[str, np.ndarray]:
    """Sample inputs for an exported TTS graph, from its declared inputs.

    For ``--simplify-only``, which has no dummy input of its own. Phoneme IDs
    are BOS (1), 8 ..., EOS (2) as in the ORT warmup; scales are
    ``[0, 1, 0]`` (no noise) so onnxsim can compare outputs. Raises
    ``ValueError`` for an input it cannot make a value for (e.g. the
    ``z`` / ``y_mask`` of a streaming decoder).
    """
    import onnxruntime  # noqa: PLC0415

    session = onnxruntime.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    float_dtype = {"tensor(float)": np.float32, "tensor(float16)": np.float16}
    feeds: dict[str, np.ndarray] = {}
    for meta in session.get_inputs():
        name = meta.name
        if name == "input":
            ids = np.full((1, phoneme_length), 8, dtype=np.int64)
            ids[0, 0], ids[0, -1] = 1, 2
            feeds[name] = ids
        elif name == "input_lengths":
            feeds[name] = np.array([phoneme_length], dtype=np.int64)
        elif name == "scales":
            feeds[name] = np.array(
                [0.0, 1.0, 0.0], dtype=float_dtype.get(meta.type, np.float32)
            )
        elif name in ("sid", "lid"):
            feeds[name] = np.array([0], dtype=np.int64)
        elif name == "prosody_features":
            feeds[name] = np.zeros((1, phoneme_length, 3), dtype=np.int64)
        elif name == "speaker_embedding":
            dim = meta.shape[1] if isinstance(meta.shape[1], int) else 192
            feeds[name] = np.zeros(
                (1, dim), dtype=float_dtype.get(meta.type, np.float32)
            )
        elif name == "speaker_embedding_mask":
            feeds[name] = np.zeros((1, 1), dtype=np.int64)
        else:
            raise ValueError(
                f"cannot make a sample value for input {name!r} of {onnx_path}"
            )
    return feeds


def check_onnx_graph(onnx_path: Path) -> None:
    """onnx.checker + shape inference on an exported graph (export contract).

    Per docs/spec/onnx-export-contract.toml:
      1. onnx.checker.check_model() — corruption / opset / type validation
      2. onnx.shape_inference.infer_shapes() — downstream shape mismatch detection
    Raises ``onnx.checker.ValidationError`` on an invalid graph.
    """
    import onnx as _onnx_validator  # noqa: PLC0415

    _LOGGER.info("Validating exported ONNX model %s...", onnx_path)
    try:
        _model = _onnx_validator.load(str(onnx_path))
        _onnx_validator.checker.check_model(_model, full_check=False)
        _LOGGER.info("✓ onnx.checker.check_model passed")
        _inferred = _onnx_validator.shape_inference.infer_shapes(_model)
        _LOGGER.info(
            "✓ onnx.shape_inference.infer_shapes passed (output graph: %d nodes)",
            len(_inferred.graph.node),
        )
    except _onnx_validator.checker.ValidationError as e:
        _LOGGER.error("ONNX model validation FAILED: %s", e)
        raise


def load_model_for_export(checkpoint_path: Path) -> tuple[VitsModel, dict]:
    """Load a checkpoint for export: ``(VitsModel, raw checkpoint dict)``.

    ``strict=False`` so that keys the current model no longer has (the
    removed ``emb_g``, discriminator weights of another configuration) do not
    stop the export. Every compatibility fixup is applied
    (``normalize_checkpoint_state_dict``). A generator (``model_g.*``)
    weight or buffer the checkpoint has no value for would stay at its random
    initial value and be exported silently, so that stops the export with
    the missing keys listed. The raw dict is returned for the EMA weights.
    """
    # map_location="cpu": a checkpoint saved during GPU training would come
    # back on cuda:0 where a GPU is visible, while the export builds its dummy
    # inputs on the CPU (#987).
    # weights_only=True here and below: an export never runs code pickled
    # into the checkpoint, whatever TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD says.
    model = load_from_checkpoint_weights_only(
        VitsModel, checkpoint_path, dataset=None, strict=False, map_location="cpu"
    )

    # Load raw checkpoint for _orig_mod stripping, weight_norm remapping, and EMA.
    # Must happen early: fixes restore weights that load_from_checkpoint silently
    # missed, and EMA must be applied BEFORE remove_weight_norm().
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    raw_sd = ckpt.get("state_dict", {})
    model_sd = model.state_dict()

    # Apply every checkpoint compatibility fixup in the one order that works
    # (HiFi-GAN rejection, _orig_mod strip, weight_norm remap, pre-FiLM
    # decoder migration). See `normalize_checkpoint_state_dict` for why the
    # order matters.
    cleaned_sd, fixup_stats = normalize_checkpoint_state_dict(
        raw_sd, model_sd, checkpoint_path=checkpoint_path
    )
    if fixup_stats["stripped"] > 0 or cleaned_sd != raw_sd:
        model.load_state_dict(cleaned_sd, strict=False)

    missing = sorted(
        k for k in model_sd if k.startswith("model_g.") and k not in cleaned_sd
    )
    if missing:
        shown = ", ".join(missing[:10])
        more = f" (and {len(missing) - 10} more)" if len(missing) > 10 else ""
        raise SystemExit(
            f"piper_train export: {checkpoint_path} has no value for "
            f"{len(missing)} generator weight(s): {shown}{more}. "
            "Exporting would leave them at random initial values."
        )
    unexpected = sorted(k for k in cleaned_sd if k not in model_sd)
    if unexpected:
        _LOGGER.info(
            "Ignoring %d checkpoint key(s) the model does not have (e.g. %s)",
            len(unexpected),
            ", ".join(unexpected[:5]),
        )
    # The reload above restores the checkpoint's PQMF bank; a checkpoint
    # saved by a --pqmf-bank canonical run asks for the canonical one
    # (issue #1444). A no-op otherwise.
    model.apply_pqmf_bank_option(source_global_step=ckpt.get("global_step"))
    return model, ckpt


def write_pqmf_bank_metadata(onnx_path: Path, record: dict) -> None:
    """Store the PQMF bank record in the ONNX metadata (issue #1444).

    ``record`` is ``VitsModel.pqmf_bank_record()`` of the exported model, as
    JSON under ``PQMF_BANK_ONNX_METADATA_KEY``. The graph is not changed;
    runtimes ignore the entry. ``detect_pqmf_variant`` reports it, so a model
    moved to the canonical bank by ``--pqmf-bank canonical`` is told apart from
    one trained on it from the start.
    """
    import json  # noqa: PLC0415

    import onnx  # noqa: PLC0415

    from .vits.mb_istft import PQMF_BANK_ONNX_METADATA_KEY  # noqa: PLC0415

    onnx_path = Path(onnx_path)
    model = onnx.load(str(onnx_path))
    kept = [p for p in model.metadata_props if p.key != PQMF_BANK_ONNX_METADATA_KEY]
    del model.metadata_props[:]
    model.metadata_props.extend(kept)
    entry = model.metadata_props.add()
    entry.key = PQMF_BANK_ONNX_METADATA_KEY
    entry.value = json.dumps(record, sort_keys=True)
    tmp = onnx_path.with_suffix(onnx_path.suffix + ".meta_tmp")
    try:
        onnx.save(model, str(tmp))
        tmp.replace(onnx_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def set_export_mode(model: torch.nn.Module, mode: bool = True) -> None:
    """Set onnx_export_mode on all submodules that support it."""
    for m in model.modules():
        if hasattr(m, "onnx_export_mode"):
            m.onnx_export_mode = mode


def export_generator_graph(
    model_g,
    output: Path,
    *,
    stochastic: bool,
    use_zero_shot: bool,
) -> tuple[tuple, list[str], torch.Tensor]:
    """Trace ``model_g`` into the shipped TTS graph and write it to ``output``.

    ``model_g`` must already be in export mode with the decoder weight norm
    removed. The graph is FP32; ``main`` validates it and converts it to FP16.
    The same function serves ``piper_train.tools.measure_variant_cost``, so the
    variants it times have exactly the shipped inputs, outputs and operators.

    Returns ``(dummy_input, input_names, scales)`` for the validation feeds.
    """
    num_languages = getattr(model_g, "n_languages", 1)
    has_prosody = getattr(model_g, "prosody_dim", 0) > 0

    def infer_forward(
        text,
        text_lengths,
        scales,
        speaker_embedding=None,
        lid=None,
        prosody_features=None,
    ):
        """
        Efficient forward function that returns both audio and duration information.
        The duration predictor is called once to compute both durations and audio output.

        For multi-speaker models, speaker_embedding (float32 [batch, 192]) is used
        with spk_proj MLP to compute global conditioning.
        """
        # noise_scale = scales[0]  # unused in ONNX export (deterministic mode)
        length_scale = scales[1]
        noise_scale_w = scales[2]

        # 1. Global conditioning (must be computed before enc_p)
        # spk_proj-only: pass speaker_embedding through _get_global_conditioning
        # which uses spk_proj MLP instead of emb_g
        g = model_g._get_global_conditioning(
            sid=None, lid=lid, speaker_embeddings=speaker_embedding
        )

        # 2. Encoder (with global conditioning for cond_layer)
        x, m_p, logs_p, x_mask = model_g.enc_p(text, text_lengths, g=g)

        # 3. Duration Predictor (called only once)
        x_dp = model_g._prepare_prosody_input(x, x_mask, prosody_features, lid=lid)
        if model_g.use_sdp:
            logw = model_g.dp(
                x_dp, x_mask, g=g, reverse=True, noise_scale=noise_scale_w
            )
        else:
            logw = model_g.dp(x_dp, x_mask, g=g)

        w = torch.exp(logw) * x_mask * length_scale
        durations = w.squeeze(1)  # [batch, phoneme_length]

        # 4. Attention/Alignment
        w_ceil = torch.ceil(w)
        y_lengths = torch.clamp_min(torch.sum(w_ceil, [1, 2]), 1).long()
        y_mask = torch.unsqueeze(
            commons.sequence_mask(y_lengths, y_lengths.max()), 1
        ).type_as(x_mask)
        attn_mask = torch.unsqueeze(x_mask, 2) * torch.unsqueeze(y_mask, -1)
        attn = commons.generate_path(w_ceil, attn_mask)

        # 5. Expand prior
        m_p = torch.matmul(attn.squeeze(1), m_p.transpose(1, 2)).transpose(1, 2)
        logs_p = torch.matmul(attn.squeeze(1), logs_p.transpose(1, 2)).transpose(1, 2)

        # 6. Sample z_p
        if stochastic:
            noise_scale = scales[0]
            z_p = m_p + torch.randn_like(m_p) * torch.exp(logs_p) * noise_scale
        else:
            z_p = m_p

        # 7. Flow + Decoder
        z = model_g.flow(z_p, y_mask, g=g, reverse=True)
        o = model_g.dec((z * y_mask), g=g)

        return o, durations

    model_g.forward = infer_forward

    dummy_input_length = 50
    sequences = torch.randint(
        low=0, high=model_g.n_vocab, size=(1, dummy_input_length), dtype=torch.long
    )
    sequence_lengths = torch.LongTensor([sequences.size(1)])

    # Determine which optional inputs to include.
    # These flags control BOTH dummy_input and input_names so they stay in sync.
    include_speaker_embedding = use_zero_shot
    include_lid = num_languages > 1

    speaker_embedding: torch.Tensor | None = None
    if include_speaker_embedding:
        # Zero-shot: 192-dim speaker embedding from CAM++ encoder
        speaker_embedding = torch.zeros(1, 192, dtype=torch.float32)

    lid: torch.LongTensor | None = None
    if include_lid:
        lid = torch.LongTensor([0])

    # noise_scale, length_scale, noise_scale_w
    scales = torch.FloatTensor([0.4, 1.0, 0.5])

    # Prosody features [batch, phonemes, 3] - A1/A2/A3 values
    # Use int64 (long) so that .float() in models.py creates explicit Cast node in ONNX graph
    prosody_features: torch.Tensor | None = None
    if has_prosody:
        prosody_features = torch.zeros(1, dummy_input_length, 3, dtype=torch.long)

    # Build dummy input tuple and input_names using the same flags
    dummy_input_list: list = [sequences, sequence_lengths, scales]
    input_names = ["input", "input_lengths", "scales"]
    dynamic_axes = {
        "input": {0: "batch_size", 1: "phonemes"},
        "input_lengths": {0: "batch_size"},
        "output": {0: "batch_size", 2: "time"},
        "durations": {0: "batch_size", 1: "phonemes"},
    }

    if include_speaker_embedding:
        dummy_input_list.append(speaker_embedding)
        input_names.append("speaker_embedding")
        dynamic_axes["speaker_embedding"] = {0: "batch_size"}
    elif has_prosody or include_lid:
        # Placeholder for skipped speaker_embedding so that lid/prosody_features
        # are not bound to the wrong positional parameter in infer_forward.
        # torch.onnx.export ignores None entries in the args tuple.
        dummy_input_list.append(None)

    if include_lid:
        dummy_input_list.append(lid)
        input_names.append("lid")
        dynamic_axes["lid"] = {0: "batch_size"}
    elif has_prosody:
        # Placeholder for skipped lid so that prosody_features is not bound to
        # the lid positional parameter in infer_forward.
        dummy_input_list.append(None)

    if has_prosody:
        dummy_input_list.append(prosody_features)
        input_names.append("prosody_features")
        dynamic_axes["prosody_features"] = {0: "batch_size", 1: "phonemes"}
        _LOGGER.info(
            "Exporting model with prosody features support (prosody_dim=%d)",
            model_g.prosody_dim,
        )

    dummy_input = tuple(dummy_input_list)

    # Pre-run to trigger lazy module initialization (e.g. _ensure_spk_proj
    # creates nn.Linear on first forward). Without this, torch.jit.trace
    # detects state_dict changes and raises RuntimeError.
    with torch.no_grad():
        model_g(*dummy_input)

    # Export - always include durations output
    output_names = ["output", "durations"]

    torch.onnx.export(
        model=model_g,
        args=dummy_input,
        f=str(output),
        verbose=False,
        opset_version=OPSET_VERSION,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )

    return dummy_input, input_names, scales


def main() -> None:
    """Main entry point"""
    torch.manual_seed(1234)

    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", help="Path to model checkpoint (.ckpt)")
    parser.add_argument("output", help="Path to output model (.onnx)")

    parser.add_argument(
        "--debug", action="store_true", help="Print DEBUG messages to the console"
    )
    parser.add_argument(
        "--simplify",
        action="store_true",
        help="Apply ONNX model simplification after export",
    )
    parser.add_argument(
        "--simplify-only", help="Only simplify existing ONNX model (path to .onnx file)"
    )
    parser.add_argument(
        "--stochastic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable stochastic sampling (z_p = m_p + noise * noise_scale). "
        "Default: enabled. Use --no-stochastic for deterministic (debugging用).",
    )
    parser.add_argument(
        "--no-fp16",
        action="store_true",
        help="Disable FP16 conversion (default: FP16 enabled)",
    )
    parser.add_argument(
        "--unify-emb-lang",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Unify emb_lang embeddings for single-speaker multilingual models. "
        "Default: auto (enabled when num_speakers <= 1 and num_languages > 1). "
        "Use --no-unify-emb-lang to disable.",
    )
    parser.add_argument(
        "--unify-emb-lang-source",
        type=int,
        default=0,
        help="Source language index for emb_lang unification (default: 0).",
    )
    parser.add_argument(
        "--export-mode",
        choices=["auto", "zero-shot", "sid"],
        default="auto",
        help="Export mode. 'auto': auto-detect (zero-shot for multi-speaker). "
        "'zero-shot': speaker embedding input. "
        "'sid': DEPRECATED, falls back to zero-shot with warning. "
        "Default: auto.",
    )
    args = parser.parse_args()

    if args.debug:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)

    _LOGGER.debug(args)

    # Handle deprecated --export-mode sid
    if args.export_mode == "sid":
        warnings.warn(
            "--export-mode sid is deprecated (emb_g has been removed). "
            "Falling back to zero-shot mode. Use --export-mode auto or "
            "--export-mode zero-shot instead.",
            DeprecationWarning,
            stacklevel=1,
        )
        args.export_mode = "zero-shot"

    # -------------------------------------------------------------------------

    # Handle simplify-only mode
    if args.simplify_only:
        simplify_path = Path(args.simplify_only)
        if not simplify_path.exists():
            _LOGGER.error("ONNX file not found: %s", simplify_path)
            return
        try:
            feeds = sample_feeds_for_graph(simplify_path)
        except ValueError as e:
            raise SystemExit(f"piper_train.export_onnx: --simplify-only: {e}") from None
        if not simplify_onnx_model(simplify_path, input_data=feeds):
            raise SystemExit(
                f"piper_train.export_onnx: --simplify-only failed for {simplify_path}"
            )
        return

    args.checkpoint = Path(args.checkpoint)
    args.output = Path(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    model, ckpt = load_model_for_export(args.checkpoint)
    model_g = model.model_g
    pqmf_record = model.pqmf_bank_record()

    num_speakers = model_g.n_speakers
    num_languages = getattr(model_g, "n_languages", 1)

    # Determine if model has spk_proj (zero-shot capable)
    has_spk_proj = hasattr(model_g, "spk_proj")

    # Enable ONNX export mode for all compatible modules.
    # This makes the decoder emit fullband-only output and applies other
    # ONNX-specific behaviors. The stochastic/deterministic override on
    # model and duration predictor is applied later by build_infer_forward.
    set_export_mode(model_g, True)
    # --no-stochastic also drops the noise of the stochastic duration
    # predictor (it reads its own onnx_export_mode, which set_export_mode
    # leaves alone), as build_infer_forward(stochastic=False) does.
    if not args.stochastic and hasattr(model_g, "dp"):
        model_g.dp.onnx_export_mode = True
    _LOGGER.info("Export mode enabled (stochastic=%s)", args.stochastic)

    # Inference only
    model_g.eval()

    # Unify emb_lang embeddings for single-speaker multilingual models
    # Must be done BEFORE torch.onnx.export(); EMA does not affect emb_lang
    do_unify = should_unify_emb_lang(args.unify_emb_lang, num_speakers, num_languages)

    if do_unify and num_languages > 1:
        try:
            unify_emb_lang_weights(model_g, source=args.unify_emb_lang_source)
        except ValueError as e:
            parser.error(str(e))
    elif do_unify:
        # num_languages <= 1 implied by the if branch above; CodeQL flagged
        # the redundant `and num_languages <= 1` as always-true (py/redundant-comparison).
        _LOGGER.info(
            "Skipping emb_lang unification: model has only %d language(s)",
            num_languages,
        )

    # Apply EMA weights to decoder and spk_proj if available (always applied when present)
    # IMPORTANT: EMA must be applied BEFORE remove_weight_norm(), because EMA shadow
    # params use weight_g/weight_v keys. remove_weight_norm() fuses them into a single
    # "weight" tensor, making EMA keys unmatchable.

    apply_checkpoint_ema(model_g, ckpt)

    del ckpt

    with torch.no_grad():
        model_g.dec.remove_weight_norm()

    # Check if model uses prosody features
    has_prosody = getattr(model_g, "prosody_dim", 0) > 0

    # Determine zero-shot mode:
    # - auto: use zero-shot if multi-speaker AND spk_proj exists
    # - zero-shot: force zero-shot (requires spk_proj)
    if args.export_mode == "zero-shot":
        use_zero_shot = True
        if not has_spk_proj:
            _LOGGER.error(
                "Cannot use --export-mode zero-shot: model does not have spk_proj. "
                "This model may be an older architecture without speaker embedding support."
            )
            return
    else:
        # auto mode: zero-shot for multi-speaker models with spk_proj
        use_zero_shot = num_speakers > 1 and has_spk_proj

    if use_zero_shot:
        _LOGGER.info(
            "Zero-shot mode: model will accept speaker_embedding [batch, 192] input"
        )

    dummy_input, input_names, scales = export_generator_graph(
        model_g,
        args.output,
        stochastic=args.stochastic,
        use_zero_shot=use_zero_shot,
    )

    mode = "stochastic" if args.stochastic else "deterministic"
    export_type = "zero-shot" if use_zero_shot else "single-speaker"
    _LOGGER.info(
        "Exported model to %s (mode: %s, type: %s)", args.output, mode, export_type
    )

    check_onnx_graph(args.output)

    # Validate the exported artifact, not just source-code tokens. Use zero
    # stochastic scales so FP32/FP16 compare the same synthesis trajectory.
    from .onnx_validation import (  # noqa: PLC0415
        check_fp16_parity,
        export_kind,
        validate_export,
    )

    # The onnx-io-signature.toml kind this export must be (Issue #1442).
    kind = export_kind(
        zero_shot=use_zero_shot,
        multilingual=num_languages > 1,
        prosody=has_prosody,
    )

    validation_feeds = dict(
        zip(
            input_names,
            [
                value.detach().cpu().numpy()
                for value in dummy_input
                if value is not None
            ],
            strict=True,
        )
    )
    validation_feeds["scales"] = scales.detach().cpu().numpy().copy()
    validation_feeds["scales"][[0, 2]] = 0

    # Apply ONNX simplification if requested
    # Skip simplification for prosody models to avoid numerical precision issues
    if args.simplify:
        if has_prosody:
            _LOGGER.info(
                "Prosody features enabled (prosody_dim=%d) - skipping ONNX simplification to preserve numerical accuracy",
                model_g.prosody_dim,
            )
        elif not simplify_onnx_model(args.output, input_data=validation_feeds):
            raise SystemExit(
                f"piper_train.export_onnx: --simplify failed for {args.output}"
            )

    fp32_outputs = validate_export(args.output, validation_feeds, signature=kind)

    # Apply FP16 conversion (default: enabled)
    # Uses a temporary file for atomic replacement to avoid data corruption
    if not args.no_fp16:
        fp32_size = args.output.stat().st_size
        tmp_fp16 = args.output.with_suffix(".onnx.fp16_tmp")
        try:
            convert_fp16(args.output, tmp_fp16)
            converted_outputs = validate_export(
                tmp_fp16, validation_feeds, signature=kind
            )
            check_fp16_parity(fp32_outputs, converted_outputs)
            tmp_fp16.replace(args.output)
        except Exception:
            tmp_fp16.unlink(missing_ok=True)
            raise
        fp16_size = args.output.stat().st_size
        reduction_pct = (
            ((fp32_size - fp16_size) / fp32_size) * 100 if fp32_size > 0 else 0
        )
        _LOGGER.info(
            "FP16 conversion: %.1f MB -> %.1f MB (%.1f%% reduction)",
            fp32_size / (1024 * 1024),
            fp16_size / (1024 * 1024),
            reduction_pct,
        )

    write_pqmf_bank_metadata(args.output, pqmf_record)
    _LOGGER.info("PQMF bank: %s", pqmf_record)


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    main()
