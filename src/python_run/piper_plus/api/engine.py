"""piper-plus inference engine -- standalone ONNX inference without piper_train dependency.

This module provides the core ONNX inference pipeline used by both the
``PiperPlus`` high-level API and the Wyoming adapter.  It depends only on
``numpy``, ``onnxruntime``, and the Python standard library -- no
``piper_train`` imports.

Session settings follow ``docs/spec/ort-session-contract.toml``.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ..config import (
    SPEAKER_EMBEDDING_DIM_KEY,
    resolve_hop_size,
    resolve_scales,
    resolve_speaker_embedding_dim,
    session_speaker_embedding_dim,
)
from ..util import audio_float_to_int16 as _voice_audio_float_to_int16

# PiperVoice's session, warmup and short-text steps, so this engine (and the
# PiperPlus API and Wyoming built on it) behaves like PiperVoice (issue #1078).
from ..voice import (
    _JA_SENTENCE_END_MARKERS,
    _create_session_with_cache,
    _get_env_intra_thread_limit,
    _pad_phoneme_ids,
    _rms_trim_range,
    _short_text_noise_scales,
    _trim_eos_region,
    _trim_padding_by_durations,
    _warmup_session,
)


logger = logging.getLogger(__name__)

# VITS is a small model (15-75 MB); more than 4 intra-op threads adds
# synchronization overhead that exceeds the parallelism benefit.
MAX_INTRA_THREADS = 4


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def audio_float_to_int16(
    audio: np.ndarray, max_wav_value: float = 32767.0, volume: float = 1.0
) -> np.ndarray:
    """Convert float audio to int16 PCM the way ``PiperVoice`` does.

    ``piper_plus.util.audio_float_to_int16``: the peak is scaled to
    *max_wav_value* (quiet audio at most by ``1 / 0.01``), then *volume* is
    applied and the result clipped (issue #1078). Empty audio stays empty.
    """
    audio = np.asarray(audio)
    if audio.size == 0:
        return np.array([], dtype=np.int16)
    return _voice_audio_float_to_int16(
        audio, max_wav_value=max_wav_value, volume=volume
    )


def load_config(config_path: str | Path) -> dict:
    """Load a model ``config.json`` file."""
    with open(config_path, encoding="utf-8") as f:
        return json.load(f)


def get_sample_rate(config: dict) -> int:
    """Return the audio sample rate from a config dict (default 22050)."""
    return config.get("audio", {}).get("sample_rate", 22050)


def get_language_id_map(config: dict) -> dict[str, int]:
    """Return the language-to-ID mapping from a config dict."""
    return config.get("language_id_map", {})


def get_speaker_id_map(config: dict) -> dict[str, int]:
    """Return the speaker name-to-ID mapping from a config dict."""
    return config.get("speaker_id_map", {})


# ---------------------------------------------------------------------------
# ORT session creation
# ---------------------------------------------------------------------------


def _get_logical_core_count() -> int:
    """Return logical core count, respecting Docker/cgroup CPU limits."""
    try:
        return len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        return os.cpu_count() or 2


def _get_providers(device: str = "cpu") -> list[str | tuple[str, dict]]:
    """Return ONNX Runtime execution providers for *device*.

    *device* may be ``"cpu"``, ``"gpu"``, ``"cuda"``, ``"cuda:N"``, or
    ``"auto"``.
    """
    if device == "cpu":
        return ["CPUExecutionProvider"]

    providers: list[str | tuple[str, dict]] = []

    if device.startswith("cuda"):
        device_id = "0"
        if ":" in device:
            device_id = device.split(":", 1)[1]
        providers.append(("CUDAExecutionProvider", {"device_id": device_id}))
    elif device in ("gpu", "auto"):
        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")

    providers.append("CPUExecutionProvider")
    return providers


def create_ort_session(
    model_path: str | Path,
    *,
    device: str = "cpu",
    intra_threads: int | None = None,
) -> ort.InferenceSession:
    """Create an optimized ORT inference session.

    Settings follow ``docs/spec/ort-session-contract.toml``:

    * ``graph_optimization_level``: ``ORT_ENABLE_ALL``
    * ``execution_mode``: ``ORT_SEQUENTIAL``
    * ``intra_op_num_threads``: ``min(logical_cores // 2, 4)``
    * ``inter_op_num_threads``: ``1``
    * Memory arena, pattern and reuse: enabled
    * The ``.{device}.opt.onnx`` cache of ``PiperVoice`` (``[cache]``);
      ``PIPER_PLUS_DISABLE_CACHE=1`` turns it off

    The environment variable ``PIPER_PLUS_INTRA_THREADS`` overrides
    *intra_threads* and auto-detection. It is capped at 4, or at 8 for a CPU
    session on macOS arm64 (the same cap as ``piper_train.ort_utils``).

    Args:
        model_path: Path to ``.onnx`` model file.
        device: ``"cpu"``, ``"gpu"``, ``"cuda"``, ``"cuda:N"``, or ``"auto"``.
        intra_threads: Override for intra-op thread count.
    """
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    # Thread settings -- priority: env > arg > auto-detect
    env_threads = os.environ.get("PIPER_PLUS_INTRA_THREADS")
    resolved_threads: int | None = None
    if env_threads is not None:
        try:
            # Apple Silicon CPU sessions may opt in to 8 threads, like
            # piper_train.ort_utils.create_session_options; other platforms
            # and GPU sessions keep the cap of 4.
            max_threads = (
                _get_env_intra_thread_limit() if device == "cpu" else MAX_INTRA_THREADS
            )
            resolved_threads = max(1, min(int(env_threads), max_threads))
        except ValueError:
            logger.warning(
                "Ignoring invalid PIPER_PLUS_INTRA_THREADS=%r; using auto-detected value",
                env_threads,
            )

    if resolved_threads is None and intra_threads is not None:
        resolved_threads = max(1, intra_threads)

    if resolved_threads is None:
        logical_cores = _get_logical_core_count()
        resolved_threads = min(logical_cores // 2 or 1, MAX_INTRA_THREADS)

    opts.intra_op_num_threads = resolved_threads
    opts.inter_op_num_threads = 1

    opts.enable_cpu_mem_arena = True
    opts.enable_mem_pattern = True
    opts.enable_mem_reuse = True

    # Dynamic block sizing -- reduce latency variance across runs.
    opts.add_session_config_entry("session.dynamic_block_base", "4")

    providers = _get_providers(device)

    return _create_session_with_cache(
        model_path, opts, providers, device_label=_cache_device_label(providers)
    )


def _cache_device_label(providers: list[str | tuple[str, dict]]) -> str:
    """``cpu`` or ``cuda{device_id}`` for the cache file name (``[cache]``).

    Taken from the first provider, so a CUDA session never loads a graph that
    was optimized for the CPU provider, nor the reverse.
    """
    first = providers[0]
    name, options = first if isinstance(first, tuple) else (first, {})
    if name == "CUDAExecutionProvider":
        return f"cuda{options.get('device_id', '0')}"
    return "cpu"


# ---------------------------------------------------------------------------
# Optional input filling (cross-runtime parity with src/python_run/piper_plus/voice.py)
# ---------------------------------------------------------------------------


def speaker_embedding_dim(
    session: ort.InferenceSession, config: dict | None
) -> int | None:
    """Width of *session*'s ``speaker_embedding`` input for *config*.

    The graph's static width, checked against the config's optional
    ``speaker_embedding_dim``; for a dynamic width the config value
    (:func:`piper_plus.config.resolve_speaker_embedding_dim`). ``None`` when
    the model has no such input. Raises ``ValueError`` with
    ``piper-plus: speaker_embedding: <code>`` when it cannot be resolved.
    """
    return resolve_speaker_embedding_dim(
        session_speaker_embedding_dim(session),
        (config or {}).get(SPEAKER_EMBEDDING_DIM_KEY),
    )


def _fill_speaker_embedding_inputs(
    session: ort.InferenceSession,
    input_names: set[str],
    feed: dict,
    config: dict | None = None,
    speaker_embedding: np.ndarray | None = None,
) -> None:
    """Fill ``speaker_embedding`` / ``speaker_embedding_mask`` with zeros + mask=0
    when the model declares them but the caller is not doing voice cloning.

    With a *speaker_embedding* the model gets it with mask=1 (the zero-shot
    branch), as ``PiperVoice`` feeds it; a model without the input ignores it.

    The 6lang multilingual checkpoint declares these inputs (forward-compat hook
    from export_onnx.py) but the trained ``spk_proj`` is never exercised. Feeding
    zeros + mask=0 makes the ``torch.where`` branch in ``models.py:VitsModel.infer``
    fall back to ``speaker_id`` / ``lid`` conditioning. Without this filling, the
    ONNX session raises:
        ValueError: Required inputs (['speaker_embedding', 'speaker_embedding_mask'])
        are missing from input feed (['input', 'input_lengths', 'scales', 'lid', ...])

    The width is :func:`speaker_embedding_dim` of *session* and *config*, as
    in ``PiperVoice._synthesize_ids_core``. When changing this, keep both
    paths in sync (the Wyoming smoke test will catch drift).
    """
    if "speaker_embedding" not in input_names:
        return
    if speaker_embedding is not None:
        feed["speaker_embedding"] = np.asarray(
            speaker_embedding, dtype=np.float32
        ).reshape(1, -1)
        if "speaker_embedding_mask" in input_names:
            feed["speaker_embedding_mask"] = np.array([[1]], dtype=np.int64)
        return
    emb_dim = speaker_embedding_dim(session, config)
    feed["speaker_embedding"] = np.zeros((1, emb_dim), dtype=np.float32)
    feed["speaker_embedding_mask"] = np.array([[0]], dtype=np.int64)


# ---------------------------------------------------------------------------
# Warmup
# ---------------------------------------------------------------------------

WARMUP_PHONEME_LENGTH = 100
DEFAULT_WARMUP_RUNS = 2


def warmup_session(
    session: ort.InferenceSession,
    config: dict | None = None,
    *,
    runs: int = DEFAULT_WARMUP_RUNS,
) -> None:
    """Run *runs* dummy inferences to eliminate JIT cold-start latency.

    The warmup of ``PiperVoice`` (``[warmup]`` of
    ``docs/spec/ort-session-contract.toml``). Set
    ``PIPER_PLUS_DISABLE_WARMUP=1`` to skip. A ``speaker_embedding`` input
    gets the width :func:`speaker_embedding_dim` resolves from *config*.
    """
    _warmup_session(
        session,
        runs=runs,
        phoneme_length=WARMUP_PHONEME_LENGTH,
        speaker_embedding_dim=speaker_embedding_dim(session, config),
    )


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------


def _ids_have_bos_eos(phoneme_ids: list[int], config: dict | None) -> bool:
    """Whether ``phoneme_ids`` starts with BOS and ends with an EOS ID.

    Strategy A pads after the first ID and before the last, and the trims cut
    the audio of both as BOS / EOS, so they run only on IDs in the training
    layout. The EOS is ``$`` or the marker that ends a Japanese question
    (``?``, and the PUA of ``?!`` / ``?.`` / ``?~``), as in PiperVoice and
    ``piper_train.infer_onnx.ids_have_bos_eos``. Without a
    ``phoneme_id_map`` in *config* the layout is unknown: no padding, no trim.
    """
    id_map = (config or {}).get("phoneme_id_map") or {}
    bos = id_map.get("^")
    if len(phoneme_ids) < 2 or not bos or phoneme_ids[0] != bos[0]:
        return False
    eos_ids = {
        ids[0]
        for marker in _JA_SENTENCE_END_MARKERS
        if len(ids := id_map.get(marker) or []) == 1
    }
    return phoneme_ids[-1] in eos_ids


def _prosody_rows(
    prosody_features: list[dict | None] | None, seq_len: int
) -> np.ndarray:
    """``(seq_len, 3)`` A1/A2/A3 rows; ``None`` entries and the rest are 0."""
    rows = np.zeros((seq_len, 3), dtype=np.int64)
    for i, pf in enumerate((prosody_features or [])[:seq_len]):
        if pf is not None:
            rows[i] = [pf.get("a1", 0), pf.get("a2", 0), pf.get("a3", 0)]
    return rows


def _synthesize_short_text_aware(
    session: ort.InferenceSession,
    phoneme_ids: list[int],
    *,
    config: dict | None,
    speaker_id: int,
    language_id: int | None,
    noise_scale: float | None,
    length_scale: float | None,
    noise_w: float | None,
    prosody_features: list[dict | None] | None,
    convert,
    speaker_embedding: np.ndarray | None = None,
) -> np.ndarray:
    """One inference with PiperVoice's short-text steps.

    *convert* turns the model's float audio into the output samples (int16
    or float32). It runs on the whole output before the trims, as in
    PiperVoice, so the peak normalization of the int16 path sees the same
    samples PiperVoice's does.

    ``docs/spec/short-text-contract.toml``: Strategy B always, Strategy A
    and the trims when the IDs are bracketed by BOS / EOS
    (:func:`_ids_have_bos_eos`). The trims cut by the model's ``durations``
    output and ``audio.hop_size`` of *config*; a padded input of a model
    without ``durations`` falls back to the RMS trim.
    """
    input_names = {inp.name for inp in session.get_inputs()}

    noise_scale, length_scale, noise_w = resolve_scales(
        (config or {}).get("inference"),
        noise_scale=noise_scale,
        length_scale=length_scale,
        noise_w=noise_w,
    )

    # Strategy B uses the length before padding.
    noise_scale, noise_w = _short_text_noise_scales(
        len(phoneme_ids), noise_scale, noise_w
    )

    prosody = _prosody_rows(prosody_features, len(phoneme_ids))
    has_bos_eos = _ids_have_bos_eos(phoneme_ids, config)
    if has_bos_eos:
        phoneme_ids, was_padded, front_pad, back_pad = _pad_phoneme_ids(
            phoneme_ids, pad_id=0
        )
    else:
        was_padded, front_pad, back_pad = False, 0, 0
    if was_padded:
        # Zero rows for the pad IDs, the same fill as PiperVoice.
        prosody = np.concatenate(
            [
                prosody[:1],
                np.zeros((front_pad, 3), dtype=np.int64),
                prosody[1:-1],
                np.zeros((back_pad, 3), dtype=np.int64),
                prosody[-1:],
            ]
        )

    seq_len = len(phoneme_ids)
    feed: dict[str, np.ndarray] = {
        "input": np.array([phoneme_ids], dtype=np.int64),
        "input_lengths": np.array([seq_len], dtype=np.int64),
        "scales": np.array([noise_scale, length_scale, noise_w], dtype=np.float32),
    }

    if "sid" in input_names:
        feed["sid"] = np.array([speaker_id], dtype=np.int64)

    if "lid" in input_names and language_id is not None:
        feed["lid"] = np.array([language_id], dtype=np.int64)

    if "prosody_features" in input_names:
        feed["prosody_features"] = prosody.reshape(1, seq_len, 3)

    _fill_speaker_embedding_inputs(
        session, input_names, feed, config, speaker_embedding
    )

    outputs = session.run(None, feed)
    output_names = [o.name for o in session.get_outputs()]
    audio_idx = output_names.index("output") if "output" in output_names else 0
    raw_audio = np.asarray(outputs[audio_idx]).reshape(-1)
    audio = convert(raw_audio)

    if not has_bos_eos:
        return audio

    durations = None
    if "durations" in output_names:
        dur_idx = output_names.index("durations")
        if dur_idx < len(outputs):
            durations = np.asarray(outputs[dur_idx]).reshape(-1)
    hop_size = resolve_hop_size(config)

    if was_padded:
        if durations is not None:
            return _trim_padding_by_durations(
                audio, durations, front_pad, back_pad, hop_size
            )
        # The RMS trim decides on the peak-normalised int16 samples, as
        # PiperVoice does, for the float output too (#1084): scaling the
        # clipped float by 32768 skipped the peak normalisation, so a quiet
        # model's speech read as silence.
        start, end = _rms_trim_range(_voice_audio_float_to_int16(raw_audio))
        return audio[start:end]
    if durations is not None:
        # Issue #499: the EOS frames carry decoder leakage.
        return _trim_eos_region(audio, durations, hop_size)
    return audio


def _clip_float(audio: np.ndarray) -> np.ndarray:
    """float32 audio clipped to [-1, 1] (the output of :func:`synthesize_float`)."""
    return np.clip(audio, -1.0, 1.0).astype(np.float32)


def synthesize(
    session: ort.InferenceSession,
    phoneme_ids: list[int],
    *,
    config: dict | None = None,
    speaker_id: int = 0,
    language_id: int | None = None,
    noise_scale: float | None = None,
    length_scale: float | None = None,
    noise_w: float | None = None,
    prosody_features: list[dict | None] | None = None,
    speaker_embedding: np.ndarray | None = None,
) -> np.ndarray:
    """Run ONNX inference and return **int16** PCM audio samples.

    Applies the short-text steps of ``PiperVoice``
    (``docs/spec/short-text-contract.toml``, issue #1078): Strategy B
    always; Strategy A, its trim and the EOS trim (issue #499) when
    *phoneme_ids* start with BOS and end with EOS per
    ``config["phoneme_id_map"]``.

    Args:
        session: ORT inference session created by :func:`create_ort_session`.
        phoneme_ids: List of phoneme IDs (including BOS/EOS).
        config: Model config dict. ``phoneme_id_map`` tells BOS / EOS and
            ``audio.hop_size`` (default 256) sizes the trims; without it
            only Strategy B applies.
        speaker_id: Speaker ID for multi-speaker models.
        language_id: Language ID for multilingual models.
        noise_scale: Audio variation control.
        length_scale: Speaking speed (smaller = faster).
        noise_w: Phoneme duration variation.
            A scale left ``None`` comes from ``config["inference"]``, else
            0.4 / 1.0 / 0.5 (:func:`piper_plus.config.resolve_scales`).
        prosody_features: Per-phoneme ``{"a1": int, "a2": int, "a3": int}``
            dicts (or *None* entries).  Padded/truncated to match
            *phoneme_ids* length.
        speaker_embedding: Speaker embedding for a zero-shot model (fed with
            ``speaker_embedding_mask`` = 1); *None* feeds zeros with mask 0.

    Returns:
        1-D ``int16`` numpy array of PCM audio samples, peak-normalized as
        in ``PiperVoice`` (:func:`audio_float_to_int16`).
    """
    if not phoneme_ids:
        return np.array([], dtype=np.int16)

    return _synthesize_short_text_aware(
        session,
        phoneme_ids,
        config=config,
        speaker_id=speaker_id,
        language_id=language_id,
        noise_scale=noise_scale,
        length_scale=length_scale,
        noise_w=noise_w,
        prosody_features=prosody_features,
        convert=audio_float_to_int16,
        speaker_embedding=speaker_embedding,
    )


def synthesize_float(
    session: ort.InferenceSession,
    phoneme_ids: list[int],
    *,
    config: dict | None = None,
    speaker_id: int = 0,
    language_id: int | None = None,
    noise_scale: float | None = None,
    length_scale: float | None = None,
    noise_w: float | None = None,
    prosody_features: list[dict | None] | None = None,
) -> np.ndarray:
    """Like :func:`synthesize` but return **float32** audio in [-1, 1].

    Useful when the caller needs to do further DSP before final conversion.
    """
    if not phoneme_ids:
        return np.array([], dtype=np.float32)

    return _synthesize_short_text_aware(
        session,
        phoneme_ids,
        config=config,
        speaker_id=speaker_id,
        language_id=language_id,
        noise_scale=noise_scale,
        length_scale=length_scale,
        noise_w=noise_w,
        prosody_features=prosody_features,
        convert=_clip_float,
    )
