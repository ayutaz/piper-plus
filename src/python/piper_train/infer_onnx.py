#!/usr/bin/env python3
import argparse
import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

from .ort_utils import create_session_with_cache, warmup_onnx_session
from .vits.utils import audio_float_to_int16
from .vits.wavfile import write as write_wav


_LOGGER = logging.getLogger("piper_train.infer_onnx")

# --- Short-text synthesis quality constants ---
# Minimum phoneme_ids length below which padding/scale adjustment is applied.
# See docs/spec/short-text-contract.toml and issue #356 for rationale (was 40,
# empirically tuned to 15 to avoid Strategy A firing on already-stable inputs).
MIN_PHONEME_IDS = 15

# Strategy B: noise floor multipliers for short sequences. Named constants
# so scripts/check_short_text_contract.py can drift-check against
# [scales] in docs/spec/short-text-contract.toml.
NOISE_SCALE_MIN_RATIO = 0.5
NOISE_W_MIN_RATIO = 0.4


def parse_jsonl_stream(stream) -> list[dict]:
    """Parse a JSONL stream into a list of utterance dicts.

    Canonical implementation of the JSONL stdin input path used by
    ``piper_train.infer_onnx``. Empty lines (including pure whitespace)
    are skipped; remaining lines are parsed via ``json.loads``. Errors
    are propagated to the caller. Exposed at module scope so unit tests
    in ``test_infer_onnx_jsonl.py`` can exercise the canonical loop
    without copying it.
    """
    utterances: list[dict] = []
    for line in stream:
        line = line.strip()
        if line:
            utterances.append(json.loads(line))
    return utterances


_PROSODY_ERROR_PREFIX = "piper-plus: prosody_features: "
_PROSODY_KEYS = ("a1", "a2", "a3")


def _is_json_int(value) -> bool:
    # JSON true/false decode to bool, which is an int subclass in Python.
    return isinstance(value, int) and not isinstance(value, bool)


def _decode_prosody_element(index: int, element) -> list[int]:
    if element is None:
        return [0, 0, 0]
    if isinstance(element, dict):
        missing = [k for k in _PROSODY_KEYS if k not in element]
        if missing:
            raise ValueError(
                f"{_PROSODY_ERROR_PREFIX}invalid-element (element {index} lacks "
                f"{', '.join(missing)})"
            )
        values = [element[k] for k in _PROSODY_KEYS]
    elif isinstance(element, list):
        if len(element) != 3:
            raise ValueError(
                f"{_PROSODY_ERROR_PREFIX}wrong-shape-feature-dim (element "
                f"{index} has {len(element)} items, expected 3)"
            )
        values = list(element)
    else:
        raise ValueError(
            f"{_PROSODY_ERROR_PREFIX}invalid-element (element {index} is "
            f"{type(element).__name__}; expected an object, [a1, a2, a3] or null)"
        )
    for value in values:
        if not _is_json_int(value):
            raise ValueError(
                f"{_PROSODY_ERROR_PREFIX}invalid-element (element {index} has "
                f"non-integer value {value!r})"
            )
    return values


def parse_jsonl_prosody_features(utt: dict) -> list[list[int]] | None:
    """Decode an utterance's ``prosody_features`` into ``[a1, a2, a3]`` rows.

    Spec: ``docs/spec/inference-input-contract.toml``
    ``[prosody_features.jsonl]`` (Issue #1086). Each element is an object
    ``{"a1", "a2", "a3"}`` (other keys ignored), an array ``[a1, a2, a3]`` of
    integers, or ``null`` (= ``[0, 0, 0]``); the forms may be mixed. Returns
    one row per phoneme id, or ``None`` when the field is absent or ``null``
    (no prosody) or the utterance has no ``phoneme_ids``. The runtime twin is
    ``piper_plus.jsonl_input.parse_prosody_features``.

    Raises ``ValueError`` whose message starts with
    ``piper-plus: prosody_features: `` and holds the contract code
    (``not-a-list`` / ``wrong-shape-time-dim`` / ``wrong-shape-feature-dim`` /
    ``invalid-element``).
    """
    if "phoneme_ids" not in utt:
        return None
    field = utt.get("prosody_features")
    if field is None:
        return None
    if not isinstance(field, list):
        raise ValueError(
            f"{_PROSODY_ERROR_PREFIX}not-a-list (got {type(field).__name__}; "
            "expected an array with one element per phoneme id, or null)"
        )
    num_ids = len(utt["phoneme_ids"])
    if len(field) != num_ids:
        raise ValueError(
            f"{_PROSODY_ERROR_PREFIX}wrong-shape-time-dim ({len(field)} "
            f"elements for {num_ids} phoneme_ids)"
        )
    return [_decode_prosody_element(i, e) for i, e in enumerate(field)]


# Minimum body length (excluding BOS/EOS) for Strategy A to apply.
# Bodies smaller than this would have padding ratio so high that pad-token
# audio dominates over actual content; raw VITS output is preferable.
MIN_BODY_FOR_STRATEGY_A = 3
# RMS threshold for silence trimming (float audio range)
TRIM_THRESHOLD_RMS = 0.01
# Minimum audio samples to keep after trimming (22050 Hz * 0.1s)
TRIM_MIN_SAMPLES = 2205
# Number of EOS frames retained after Strategy A padding when the durations-
# based trim is in use. Defaults to 0 — VITS predicts an inflated EOS under
# the padded context that emits an audible artifact otherwise (issue #356).
TRIM_EOS_MAX_FRAMES = 0
# Default hop length when config.json does not declare audio.hop_size.
DEFAULT_HOP_SIZE = 256

# Speaker embedding dimension for CAM++ models
_SPK_EMBED_DIM = 192


def _pad_phoneme_ids(
    phoneme_ids: list[int],
    prosody_features: list | None,
) -> tuple[list[int], list | None, bool, int, int]:
    """Strategy A: Pad short phoneme_ids with silence tokens.

    Inserts pause tokens (ID=0, blank/pad) evenly after BOS and before EOS
    until the sequence reaches MIN_PHONEME_IDS length.

    Skips padding when the body (= phoneme_ids excluding BOS/EOS) has fewer
    than MIN_BODY_FOR_STRATEGY_A IDs — pad tokens would otherwise overwhelm
    the actual content (issue #356).

    Returns:
        (padded_phoneme_ids, padded_prosody_features, was_padded,
         front_pad, back_pad)

        ``front_pad`` / ``back_pad`` are the numbers of pad tokens inserted
        after BOS and before EOS respectively (both 0 when no padding
        occurred). They are needed for the durations-based post-trim.
    """
    n = len(phoneme_ids)
    body_len = n - 2  # exclude BOS / EOS
    if body_len < MIN_BODY_FOR_STRATEGY_A:
        return phoneme_ids, prosody_features, False, 0, 0
    if n >= MIN_PHONEME_IDS:
        return phoneme_ids, prosody_features, False, 0, 0

    pad_total = MIN_PHONEME_IDS - n
    pad_front = pad_total // 2
    pad_back = pad_total - pad_front

    # Insert after BOS (index 1) and before EOS (last element)
    # BOS is typically phoneme_ids[0], EOS is phoneme_ids[-1]
    bos = phoneme_ids[:1]
    eos = phoneme_ids[-1:]
    middle = phoneme_ids[1:-1] if n > 1 else []

    padded = bos + [0] * pad_front + middle + [0] * pad_back + eos

    # Pad prosody_features correspondingly (None = zero row)
    padded_prosody: list | None = None
    if prosody_features is not None:
        p_bos = prosody_features[:1]
        p_eos = prosody_features[-1:] if len(prosody_features) > 1 else []
        p_middle = prosody_features[1:-1] if len(prosody_features) > 1 else []
        padded_prosody = (
            p_bos + [None] * pad_front + p_middle + [None] * pad_back + p_eos
        )
    elif prosody_features is None:
        padded_prosody = None

    _LOGGER.debug(
        "Strategy A: padded phoneme_ids from %d to %d tokens (+%d front, +%d back)",
        n,
        len(padded),
        pad_front,
        pad_back,
    )
    return padded, padded_prosody, True, pad_front, pad_back


def _trim_padding_by_durations(
    audio: np.ndarray,
    durations: np.ndarray,
    front_pad: int,
    back_pad: int,
    hop_size: int,
    eos_max_frames: int = TRIM_EOS_MAX_FRAMES,
) -> np.ndarray:
    """Strategy A post-trim using model durations (precise method).

    Mirrors :func:`piper_plus.voice._trim_padding_by_durations` so the runtime and
    training paths share the same trimming behaviour. The padded sequence
    layout is::

        [BOS, pad×front_pad, ...body..., pad×back_pad, EOS]

    ``durations[i]`` is the frame count VITS assigned to phoneme ``i``;
    multiplying the pad-token frame counts by ``hop_size`` gives the exact
    number of audio samples generated for the padding. The conversion uses
    ``int(...)`` (truncation) to match the cross-runtime contract — every
    runtime must clip frame totals the same way for byte-equal output.

    Trimming policy (issue #356):

    * **BOS + front padding**: stripped completely.
    * **Back padding**: stripped completely.
    * **EOS**: keep only the first ``eos_max_frames`` frames (default
      ``TRIM_EOS_MAX_FRAMES`` = 0, i.e. drop the entire EOS region).

    Returns ``audio`` unchanged when inputs are inconsistent.
    """
    if front_pad <= 0 and back_pad <= 0:
        return audio
    if durations is None or hop_size <= 0:
        return audio

    durations_1d = np.asarray(durations).reshape(-1)
    expected_len = 1 + front_pad + back_pad + 1  # BOS + pads + EOS
    if durations_1d.size < expected_len:
        return audio

    # BOS + front padding samples (stripped). Truncation matches the
    # cross-runtime contract.
    front_samples = (
        int(durations_1d[0 : 1 + front_pad].sum() * hop_size) if front_pad > 0 else 0
    )

    # Back padding samples + EOS excess (over eos_max_frames) samples.
    back_pad_samples = (
        int(durations_1d[-(1 + back_pad) : -1].sum() * hop_size) if back_pad > 0 else 0
    )
    eos_frames = float(durations_1d[-1])
    eos_excess_frames = max(0.0, eos_frames - float(eos_max_frames))
    back_samples = back_pad_samples + int(eos_excess_frames * hop_size)

    start = max(0, front_samples)
    end = max(start, len(audio) - back_samples)
    if start >= len(audio) or end <= 0 or start >= end:
        return audio
    return audio[start:end]


def _trim_eos_region(
    audio: np.ndarray,
    durations: np.ndarray,
    hop_size: int,
    eos_max_frames: int = TRIM_EOS_MAX_FRAMES,
) -> np.ndarray:
    """Trim the EOS region from the tail of an audio buffer (Issue #499).

    Mirrors :func:`piper_plus.voice._trim_eos_region` so the runtime and
    training paths share the same EOS-region trimming behaviour. See
    that function for the rationale; in short: ``VitsModel.infer()``
    expands attention with ``ceil(w)`` but exposes raw float ``w`` as
    ``durations``, so the EOS frame(s) under ``ceil`` carry decoder
    leakage that sounds like the final syllable was repeated. Strategy
    A drops EOS only when short-text padding was applied; this helper
    applies the same drop to every other inference path so long-text
    outputs do not retain the audible doubled tail.

    Returns ``audio`` unchanged when inputs are inconsistent.
    """
    if hop_size <= 0:
        return audio
    durations_1d = np.asarray(durations).reshape(-1)
    if durations_1d.size == 0:
        return audio
    eos_ceil = int(np.ceil(float(durations_1d[-1])))
    eos_excess = max(0, eos_ceil - int(eos_max_frames))
    if eos_excess <= 0:
        return audio
    trim_samples = eos_excess * hop_size
    if trim_samples >= len(audio):
        return audio
    return audio[:-trim_samples]


def _trim_silence(
    audio: np.ndarray,
    sample_rate: int = 22050,
) -> np.ndarray:
    """Trim leading and trailing silence from int16 audio.

    Uses a sliding RMS window of 256 samples. Keeps at least
    TRIM_MIN_SAMPLES to avoid producing empty audio.
    """
    window_size = 256
    n = len(audio)

    if n <= window_size:
        return audio

    # Convert to float for RMS calculation
    audio_f = audio.astype(np.float32) / 32768.0

    # Compute RMS for each window position
    # Use a cumulative sum approach for efficiency
    sq = audio_f**2
    cumsum = np.concatenate([[0.0], np.cumsum(sq)])
    num_windows = n - window_size + 1
    if num_windows <= 0:
        return audio

    window_sums = cumsum[window_size:] - cumsum[:num_windows]
    rms_values = np.sqrt(window_sums / window_size)

    # Find first window above threshold (start of non-silence)
    above = np.where(rms_values > TRIM_THRESHOLD_RMS)[0]
    if len(above) == 0:
        # Entire audio is silence -- keep minimum
        return audio[:TRIM_MIN_SAMPLES] if n > TRIM_MIN_SAMPLES else audio

    start = above[0]
    end = above[-1] + window_size  # include the last non-silent window

    # Enforce minimum length
    trimmed_len = end - start
    if trimmed_len < TRIM_MIN_SAMPLES:
        # Centre the minimum window around the detected content
        centre = (start + end) // 2
        half = TRIM_MIN_SAMPLES // 2
        start = max(0, centre - half)
        end = min(n, start + TRIM_MIN_SAMPLES)
        start = max(0, end - TRIM_MIN_SAMPLES)

    trimmed = audio[start:end]
    _LOGGER.debug(
        "Strategy A post-trim: %d -> %d samples (%.3fs -> %.3fs)",
        n,
        len(trimmed),
        n / sample_rate,
        len(trimmed) / sample_rate,
    )
    return trimmed


def _adjust_scales_for_short_input(
    phoneme_ids: list[int],
    noise_scale: float,
    noise_scale_w: float,
    length_scale: float,
    *,
    original_len: int | None = None,
) -> tuple[float, float, float]:
    """Strategy B: Reduce noise scales for short inputs.

    For inputs shorter than MIN_PHONEME_IDS, attenuate noise_scale and
    noise_scale_w proportionally while keeping length_scale unchanged.

    Args:
        phoneme_ids: The phoneme ID sequence (used for length if original_len
            is not provided).
        noise_scale: Base noise scale.
        noise_scale_w: Base noise scale w.
        length_scale: Base length scale (returned unchanged).
        original_len: If provided, use this as the sequence length instead of
            ``len(phoneme_ids)``.  This is required when Strategy A (padding)
            has already been applied, so that the ratio is computed from the
            *pre-padding* length rather than the padded length.

    Returns:
        (adjusted_noise_scale, adjusted_length_scale, adjusted_noise_scale_w)
        in the same order as the scales array [noise_scale, length_scale, noise_w].
    """
    n = original_len if original_len is not None else len(phoneme_ids)
    if n >= MIN_PHONEME_IDS:
        return noise_scale, length_scale, noise_scale_w

    ratio = max(0.0, min(n / MIN_PHONEME_IDS, 1.0))
    adj_noise = noise_scale * max(NOISE_SCALE_MIN_RATIO, ratio)
    adj_noise_w = noise_scale_w * max(NOISE_W_MIN_RATIO, ratio)

    _LOGGER.debug(
        "Strategy B: ratio=%.3f  noise_scale %.3f->%.3f  noise_w %.3f->%.3f",
        ratio,
        noise_scale,
        adj_noise,
        noise_scale_w,
        adj_noise_w,
    )
    return adj_noise, length_scale, adj_noise_w


class _DominantLanguageDetector:
    """Cached wrapper around UnicodeLanguageDetector for dominant-language detection.

    The detector is instantiated once per unique set of languages and reused
    across calls to avoid repeated object construction overhead.
    """

    _cache: "dict[tuple[tuple[str, int], ...], _DominantLanguageDetector]" = {}

    def __init__(self, language_id_map: dict[str, int]):
        from piper_plus_g2p import UnicodeLanguageDetector  # noqa: PLC0415

        self._language_id_map = language_id_map
        languages = list(language_id_map.keys())
        self._detector = UnicodeLanguageDetector(languages, default_latin_language="en")

    @classmethod
    def get(cls, language_id_map: dict[str, int]) -> "_DominantLanguageDetector":
        """Return a cached instance for this language_id_map."""
        key = tuple(sorted(language_id_map.items()))
        if key not in cls._cache:
            cls._cache[key] = cls(language_id_map)
        return cls._cache[key]

    def detect(self, text: str) -> int:
        """Return the language_id for the dominant language in text."""
        context_has_kana = self._detector.has_kana(text)
        counts: dict[str, int] = {}
        for ch in text:
            lang = self._detector.detect_char(ch, context_has_kana=context_has_kana)
            if lang is not None:
                counts[lang] = counts.get(lang, 0) + 1
        if not counts:
            return self._language_id_map.get("en", 0)
        dominant = max(counts, key=lambda k: counts[k])

        return self._language_id_map.get(dominant, 0)


def _detect_dominant_language(text: str, language_id_map: dict[str, int]) -> int:
    """Detect the dominant language in text using Unicode ranges.

    Returns the language_id for the most common script in the text.
    Uses a cached UnicodeLanguageDetector instance for efficiency.
    """
    return _DominantLanguageDetector.get(language_id_map).detect(text)


def _extract_speaker_embedding_from_audio(
    audio_path: str | Path,
    encoder_path: str | Path,
) -> np.ndarray:
    """Extract speaker embedding from reference audio using CAM++ ONNX encoder.

    Args:
        audio_path: Path to reference WAV file.
        encoder_path: Path to CAM++ ONNX model.

    Returns:
        Speaker embedding, shape [192], float32, L2-normalized.
    """
    import onnxruntime  # noqa: PLC0415

    from .extract_speaker_embedding import (  # noqa: PLC0415
        extract_embedding,
        preprocess_audio,
    )

    encoder_session = onnxruntime.InferenceSession(
        str(encoder_path),
        providers=["CPUExecutionProvider"],
    )
    fbank = preprocess_audio(audio_path)
    embedding = extract_embedding(encoder_session, fbank)
    _LOGGER.info(
        "Extracted speaker embedding from %s (norm=%.4f)",
        audio_path,
        np.linalg.norm(embedding),
    )
    return embedding


def _find_speaker_encoder(model_path: Path) -> Path | None:
    """Search for campplus.onnx near the model file.

    Search order:
      1. Same directory as model
      2. Parent directory
      3. Parent's 'models' subdirectory

    Returns:
        Path to campplus.onnx if found, else None.
    """
    candidates = [
        model_path.parent / "campplus.onnx",
        model_path.parent.parent / "campplus.onnx",
        model_path.parent.parent / "models" / "campplus.onnx",
    ]
    for p in candidates:
        if p.exists():
            _LOGGER.info("Auto-detected speaker encoder: %s", p)
            return p
    return None


def _resolve_speaker_embedding(
    *,
    speaker_audio: str | None,
    speaker_encoder: str | None,
    speaker_embedding_path: str | None,
    speaker_id: int | None,
    model_path: Path,
    dataset_dir: Path | None,
) -> np.ndarray | None:
    """Resolve speaker embedding from the various input sources.

    Priority:
      1. --speaker-embedding (pre-computed .npy file)
      2. --speaker-audio + --speaker-encoder (extract at runtime)
      3. --speaker-id (look up pre-computed per-speaker embedding)

    Returns:
        np.ndarray of shape [192] or None if no embedding can be resolved.
    """
    # 1. Direct .npy file
    if speaker_embedding_path is not None:
        emb_path = Path(speaker_embedding_path)
        if not emb_path.exists():
            _LOGGER.error("Speaker embedding file not found: %s", emb_path)
            sys.exit(1)
        emb = np.load(str(emb_path)).astype(np.float32)
        if emb.shape != (_SPK_EMBED_DIM,):
            _LOGGER.error(
                "Speaker embedding has wrong shape: %s (expected (%d,))",
                emb.shape,
                _SPK_EMBED_DIM,
            )
            sys.exit(1)
        _LOGGER.info("Loaded speaker embedding from %s", emb_path)
        return emb

    # 2. Extract from reference audio
    if speaker_audio is not None:
        audio_path = Path(speaker_audio)
        if not audio_path.exists():
            _LOGGER.error("Speaker audio file not found: %s", audio_path)
            sys.exit(1)
        # Resolve encoder path
        if speaker_encoder is not None:
            encoder_path = Path(speaker_encoder)
        else:
            encoder_path = _find_speaker_encoder(model_path)
        if encoder_path is None or not encoder_path.exists():
            _LOGGER.error(
                "Speaker encoder (campplus.onnx) not found. "
                "Specify --speaker-encoder or place campplus.onnx near the model."
            )
            sys.exit(1)
        return _extract_speaker_embedding_from_audio(audio_path, encoder_path)

    # 3. Look up by speaker_id in pre-computed embeddings
    if speaker_id is not None:
        # Search locations for per-speaker embeddings
        search_dirs: list[Path] = []
        if dataset_dir is not None:
            search_dirs.append(dataset_dir)
        search_dirs.append(model_path.parent)

        for search_dir in search_dirs:
            npy_path = search_dir / f"speaker_{speaker_id}.npy"
            if npy_path.exists():
                emb = np.load(str(npy_path)).astype(np.float32)
                if emb.ndim != 1 or emb.shape[0] != _SPK_EMBED_DIM:
                    emb = emb.reshape(_SPK_EMBED_DIM)
                _LOGGER.info(
                    "Loaded per-speaker embedding for speaker_id=%d from %s",
                    speaker_id,
                    npy_path,
                )
                return emb

        # speaker_id given but no per-speaker embedding found
        warnings.warn(
            f"--speaker-id {speaker_id} specified but no pre-computed embedding "
            f"(speaker_{speaker_id}.npy) found. For zero-shot models, use "
            f"--speaker-audio or --speaker-embedding instead.",
            stacklevel=2,
        )
        return None

    return None


def text_to_phoneme_ids_and_prosody(
    text: str,
    phoneme_id_map: dict[str, list[int]],
    language: str = "ja",
    language_id_map: dict[str, int] | None = None,
) -> tuple[list[int], list[dict | None]]:
    """Convert text to phoneme IDs and prosody features.

    Args:
        text: Input text
        phoneme_id_map: Mapping from phoneme symbols to IDs
        language: Language code dispatched via piper_plus_g2p.get_phonemizer().
            Supported: ja/en/zh/ko/es/pt (BR)/pt-PT (EU)/fr/sv. Multi-language
            inputs (e.g. "ja-en-zh-es-fr-pt") auto-promote to MultilingualPhonemizer.
        language_id_map: Language-to-ID mapping from config. When provided
            and the model supports multiple languages, a single language
            code (e.g. "ja") is auto-promoted to a multilingual phonemizer
            so that intersperse padding is applied correctly.

    Returns:
        tuple of (phoneme_ids, prosody_features)
        - phoneme_ids: List of phoneme IDs
        - prosody_features: List of {"a1": int, "a2": int, "a3": int} or None
    """
    from piper_plus_g2p import get_phonemizer  # noqa: PLC0415

    # For multilingual models with JA input, auto-promote to multilingual
    # phonemizer so that intersperse padding is applied correctly.
    # JA is the only language whose post_process_ids() is a no-op (BOS/EOS
    # are added inline during phonemization), so only JA needs promotion.
    # Other languages (EN/ZH/ES/FR/PT) already get correct padding from
    # their base-class post_process_ids().  Promoting them would cause
    # UnicodeLanguageDetector to misroute Latin-script text to English.
    effective_language = language
    if (
        language_id_map
        and "-" not in language
        and len(language_id_map) > 1
        and language == "ja"
    ):
        effective_language = "-".join(sorted(language_id_map.keys()))
        _LOGGER.debug(
            "Auto-promoting language '%s' to multilingual '%s'",
            language,
            effective_language,
        )

    phonemizer = get_phonemizer(effective_language)
    phonemes, prosody_info_list = phonemizer.phonemize_with_prosody(text)

    from piper_plus_g2p.encode.encoder import PiperEncoder  # noqa: PLC0415

    encoder = PiperEncoder(phoneme_id_map)

    # JA-only models (no language_id_map or single language) do NOT get
    # BOS/EOS/padding from PiperEncoder -- the JA phonemizer already
    # includes these inline. Only multilingual / non-JA paths use the encoder.
    if language == "ja" and (not language_id_map or len(language_id_map) <= 1):
        # JA-only: convert tokens to IDs directly (no encoder wrapping)
        phoneme_ids: list[int] = []
        prosody_features: list[dict | None] = []
        from piper_plus_g2p.encode.pua import map_token  # noqa: PLC0415

        for phoneme, prosody_info in zip(phonemes, prosody_info_list, strict=True):
            mapped = map_token(phoneme)
            for ch in mapped:
                if ch in phoneme_id_map:
                    ids = phoneme_id_map[ch]
                    phoneme_ids.extend(ids)
                    for _ in ids:
                        if prosody_info is not None:
                            prosody_features.append(
                                {
                                    "a1": prosody_info.a1,
                                    "a2": prosody_info.a2,
                                    "a3": prosody_info.a3,
                                }
                            )
                        else:
                            prosody_features.append(None)
                else:
                    _LOGGER.warning("Unknown phoneme: %s", ch)
        return phoneme_ids, prosody_features

    # All other languages / multilingual: use PiperEncoder for BOS/EOS/padding
    result_ids, result_prosody = encoder.encode_with_prosody(
        phonemes, prosody_info_list
    )
    # Convert ProsodyInfo objects to dicts for JSON compatibility
    prosody_features_out: list[dict | None] = []
    for p in result_prosody:
        if p is not None:
            prosody_features_out.append({"a1": p.a1, "a2": p.a2, "a3": p.a3})
        else:
            prosody_features_out.append(None)

    return result_ids, prosody_features_out


def resolve_speaker_id(
    speaker_id: int | None,
    has_sid: bool,
) -> "np.ndarray | None":
    """Resolve speaker_id into an ONNX-compatible numpy array.

    Parameters
    ----------
    speaker_id : int or None
        Explicit speaker ID from the utterance / CLI argument.
    has_sid : bool
        Whether the ONNX model has a ``sid`` input tensor.

    Returns
    -------
    numpy.ndarray or None
        - ``np.array([speaker_id], dtype=np.int64)`` if *speaker_id* is not None
        - ``np.array([0], dtype=np.int64)`` if *speaker_id* is None and *has_sid* is True
          (single-speaker multilingual models require sid even though there is only 1 speaker)
        - ``None`` if *has_sid* is False and *speaker_id* is None
    """
    if speaker_id is not None:
        return np.array([speaker_id], dtype=np.int64)
    if has_sid:
        return np.array([0], dtype=np.int64)
    return None


def resolve_config_path(model: str, config: str | None) -> Path:
    """Resolve the config.json path for a given model.

    Fallback order:
      1. If *config* is explicitly given, use that path directly.
      2. Try ``{model}.json`` (e.g. ``model.onnx.json`` -- C++ CLI convention).
      3. Fall back to ``{model_dir}/config.json``.

    Returns the resolved :class:`Path`.  The caller is responsible for
    checking whether the returned path actually exists.
    """
    if config:
        return Path(config)

    model_path = Path(model)
    onnx_json = model_path.with_suffix(model_path.suffix + ".json")
    if onnx_json.exists():
        return onnx_json
    return model_path.parent / "config.json"


def _merge_speaker_source_aliases(args) -> None:
    """Merge --reference-audio / --speaker-encoder-model into the canonical fields.

    The documented voice-cloning pair (--reference-audio +
    --speaker-encoder-model) has separate argparse dests from the canonical
    fields consumed by _resolve_speaker_embedding (--speaker-audio +
    --speaker-encoder). Without this merge the documented flags are silently
    ignored and zero-shot models fall back to a zero embedding (observed on
    v8 local verification, 2026-08-09). Explicit canonical flags win on
    conflict.
    """
    if args.reference_audio is not None and args.speaker_audio is None:
        args.speaker_audio = args.reference_audio
    if args.speaker_encoder_model is not None and args.speaker_encoder is None:
        args.speaker_encoder = args.speaker_encoder_model


def main():
    """Main entry point"""
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(prog="piper_train.infer_onnx")
    parser.add_argument("--model", help="Path to model (.onnx) or model name/alias")
    parser.add_argument("--output-dir", help="Path to write WAV files")
    parser.add_argument(
        "--list-models",
        nargs="?",
        const="",
        default=None,
        metavar="LANG",
        help="List available voice models (optionally filter by language code)",
    )
    parser.add_argument(
        "--download-model",
        default=None,
        metavar="NAME",
        help="Download a model by name or alias",
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Model download/search directory",
    )
    parser.add_argument("--sample-rate", type=int, default=22050)
    parser.add_argument(
        "--hop-size",
        type=int,
        default=DEFAULT_HOP_SIZE,
        help=(
            "Audio frames per VITS hop. Used to convert duration outputs "
            "into sample positions during Strategy A post-trim. "
            "Defaults to 256."
        ),
    )
    parser.add_argument("--noise-scale", type=float, default=0.4)
    parser.add_argument("--noise-scale-w", type=float, default=0.5)
    parser.add_argument("--length-scale", type=float, default=1.0)
    # Text input options
    parser.add_argument(
        "--text",
        help="Text to synthesize (alternative to JSONL stdin input)",
    )
    parser.add_argument(
        "--config",
        help="Path to config.json with phoneme_id_map (required with --text). "
        "If not specified, looks for config.json next to the model.",
    )
    parser.add_argument(
        "--language",
        default="ja",
        help="Language for --text mode. Single (ja, en, zh, ko, es, pt, fr, sv) "
        "or multilingual combo (ja-en, ja-en-zh-ko-sv, etc.) (default: ja)",
    )
    parser.add_argument(
        "--speaker-id",
        type=int,
        default=None,
        help="Speaker ID. For legacy sid-based models, passed directly as sid tensor. "
        "For zero-shot models (speaker_embedding input), used to look up "
        "pre-computed per-speaker embedding (speaker_{id}.npy).",
    )
    parser.add_argument(
        "--speaker-audio",
        default=None,
        help="Path to reference WAV file for zero-shot speaker cloning. "
        "Speaker embedding is extracted at runtime using CAM++ encoder.",
    )
    parser.add_argument(
        "--speaker-encoder",
        default=None,
        help="Path to CAM++ ONNX speaker encoder model. "
        "If not specified, searches for campplus.onnx near the model file.",
    )
    parser.add_argument(
        "--speaker-embedding",
        default=None,
        help="Path to pre-computed speaker embedding .npy file (192-dim float32).",
    )
    parser.add_argument(
        "--dataset-dir",
        default=None,
        help="Dataset directory to search for per-speaker embeddings "
        "(speaker_{id}.npy) when using --speaker-id with zero-shot models.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "gpu"],
        default="auto",
        help="Device to run inference on (default: auto)",
    )
    parser.add_argument(
        "--reference-audio",
        "--encode-speaker",
        default=None,
        dest="reference_audio",
        metavar="AUDIO_PATH",
        help="Path to a reference audio file. Extracts speaker embedding "
        "on-the-fly using the speaker encoder ONNX model.",
    )
    parser.add_argument(
        "--speaker-encoder-model",
        "--encode-speaker-model",
        default=None,
        dest="speaker_encoder_model",
        metavar="ONNX_PATH",
        help="Path to the speaker encoder ONNX model "
        "(required with --reference-audio).",
    )
    args = parser.parse_args()

    # Emit deprecation warnings for old option names
    _raw_argv = sys.argv[1:]
    if "--encode-speaker" in _raw_argv:
        import warnings  # noqa: PLC0415

        warnings.warn(
            "--encode-speaker is deprecated, use --reference-audio instead.",
            DeprecationWarning,
            stacklevel=1,
        )
    if "--encode-speaker-model" in _raw_argv:
        import warnings  # noqa: PLC0415

        warnings.warn(
            "--encode-speaker-model is deprecated, use --speaker-encoder-model instead.",
            DeprecationWarning,
            stacklevel=1,
        )

    _merge_speaker_source_aliases(args)

    # Lazy import: model_manager is optional (not available in HF Space environment)
    try:
        from .model_manager import (  # noqa: PLC0415
            download_model,
            list_models,
            print_model_notice,
            resolve_model_path,
        )
    except ImportError:
        list_models = None  # type: ignore[assignment]
        download_model = None  # type: ignore[assignment]
        print_model_notice = None  # type: ignore[assignment]
        resolve_model_path = None  # type: ignore[assignment]

    # Handle --list-models (early exit)
    if args.list_models is not None:
        if list_models is None:
            print("Error: model_manager is not available.", file=sys.stderr)
            sys.exit(1)
        list_models(args.list_models if args.list_models else None)
        return

    # Handle --download-model (early exit)
    if args.download_model is not None:
        if download_model is None:
            print("Error: model_manager is not available.", file=sys.stderr)
            sys.exit(1)
        success = download_model(args.download_model, args.model_dir)
        sys.exit(0 if success else 1)

    # Validate required args for inference mode
    if args.model is None:
        print(
            "Error: --model is required for inference. "
            "Use --list-models to see available models.",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.output_dir is None:
        if args.text:
            # --text mode: default to "output.wav" in current directory
            args.output_dir = "."
        else:
            print("Error: --output-dir is required for inference.", file=sys.stderr)
            sys.exit(1)

    # Resolve model name/alias to file path
    model_arg = args.model
    resolved = (
        resolve_model_path(args.model, args.model_dir) if resolve_model_path else None
    )
    if resolved:
        args.model = resolved
    elif not os.path.exists(args.model):
        print(f"Error: Model not found: {args.model}", file=sys.stderr)
        print(
            "Use --list-models to see available models, "
            "or --download-model to download one.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Usage notice for models with terms (docs/reference/model-resolution.md §9)
    if print_model_notice is not None:
        print_model_notice(model_arg, args.model)

    args.output_dir = Path(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    _LOGGER.debug("Loading model from %s", args.model)
    model = create_session_with_cache(args.model, device=args.device)
    _LOGGER.info(
        "Loaded model from %s (providers: %s)", args.model, model.get_providers()
    )
    warmup_onnx_session(model)

    # Check which optional inputs the ONNX model accepts
    input_names = [inp.name for inp in model.get_inputs()]
    has_prosody = "prosody_features" in input_names
    has_sid = "sid" in input_names
    has_spk_emb = "speaker_embedding" in input_names
    has_spk_emb_mask = "speaker_embedding_mask" in input_names
    has_lid = "lid" in input_names
    if has_prosody:
        _LOGGER.info("Model supports prosody features (A1/A2/A3)")
    if has_sid:
        _LOGGER.info("Model supports multi-speaker (sid input, legacy mode)")
    if has_spk_emb:
        _LOGGER.info("Model supports speaker embedding (zero-shot mode)")
    if has_lid:
        _LOGGER.info("Model supports multi-language (lid input)")

    # Resolve speaker embedding for zero-shot models
    # This is done once and reused for all utterances in --text mode
    model_path = Path(args.model)
    resolved_spk_emb: np.ndarray | None = None
    if has_spk_emb:
        dataset_dir = Path(args.dataset_dir) if args.dataset_dir else None

        resolved_spk_emb = _resolve_speaker_embedding(
            speaker_audio=args.speaker_audio,
            speaker_encoder=args.speaker_encoder,
            speaker_embedding_path=args.speaker_embedding,
            speaker_id=args.speaker_id,
            model_path=model_path,
            dataset_dir=dataset_dir,
        )
        if resolved_spk_emb is None and (
            args.speaker_audio is not None or args.speaker_embedding is not None
        ):
            # Explicit speaker source was given but resolution failed
            _LOGGER.error("Failed to resolve speaker embedding")
            sys.exit(1)
        if resolved_spk_emb is None:
            _LOGGER.warning(
                "Zero-shot model but no speaker embedding provided. "
                "Using zero embedding (output quality will be poor). "
                "Use --speaker-audio, --speaker-embedding, or --speaker-id."
            )
            resolved_spk_emb = np.zeros(_SPK_EMBED_DIM, dtype=np.float32)
    elif args.speaker_audio is not None or args.speaker_embedding is not None:
        _LOGGER.warning(
            "Model does not have speaker_embedding input. "
            "--speaker-audio/--speaker-embedding will be ignored. "
            "Using sid-based speaker conditioning instead."
        )

    # For legacy sid models, default speaker_id to 0 if not specified
    if has_sid and args.speaker_id is None:
        args.speaker_id = 0

    # Handle --text mode: convert text to phoneme_ids and prosody_features
    phoneme_id_map = None
    if args.text:
        # Load config.json for phoneme_id_map
        config_path = resolve_config_path(args.model, args.config)

        if not config_path.exists():
            _LOGGER.error(
                "config.json not found at %s. Use --config to specify path.",
                config_path,
            )
            sys.exit(1)

        with open(config_path, encoding="utf-8") as f:
            config = json.load(f)

        phoneme_id_map = config.get("phoneme_id_map")
        if not phoneme_id_map:
            _LOGGER.error("phoneme_id_map not found in config.json")
            sys.exit(1)

        # If --hop-size was left at the default and config supplies it,
        # honour the config value so durations-based trim has the right
        # sample/frame conversion (issue #356, cross-runtime contract).
        config_hop_size = config.get("audio", {}).get("hop_size")
        if config_hop_size and args.hop_size == DEFAULT_HOP_SIZE:
            args.hop_size = int(config_hop_size)

        _LOGGER.info("Loaded phoneme_id_map from %s", config_path)

        # Load language_id_map (needed for multilingual auto-promotion)
        language_id_map = config.get("language_id_map", {}) if has_lid else {}

        # Convert text to phoneme_ids and prosody_features
        phoneme_ids, prosody_features_data = text_to_phoneme_ids_and_prosody(
            args.text,
            phoneme_id_map,
            language=args.language,
            language_id_map=language_id_map,
        )
        _LOGGER.info(
            "Converted text to %d phoneme IDs: %s",
            len(phoneme_ids),
            args.text[:50] + "..." if len(args.text) > 50 else args.text,
        )

        # Determine language_id from config
        language_id = 0  # default
        if has_lid:
            language_id_map = config.get("language_id_map", {})
            if args.language in language_id_map:
                language_id = language_id_map[args.language]
            elif "-" in args.language:
                # Multilingual mode: detect dominant language from text
                language_id = _detect_dominant_language(args.text, language_id_map)
            _LOGGER.info(
                "Using language_id=%d for language=%s", language_id, args.language
            )

        # Create single utterance
        utt_data: dict = {
            "phoneme_ids": phoneme_ids,
            "language_id": language_id if has_lid else None,
            "prosody_features": prosody_features_data,
        }
        if has_sid:
            utt_data["speaker_id"] = (
                args.speaker_id if args.speaker_id is not None else 0
            )
        utterances = [utt_data]
    else:
        # Read from stdin (JSONL mode)
        utterances = parse_jsonl_stream(sys.stdin)

    # prosody_features is validated for every line before any synthesis,
    # before padding and whether or not the model declares the input
    # (Issue #1086, docs/spec/inference-input-contract.toml).
    prosody_rows: list[list[list[int]] | None] = []
    for line_number, utt in enumerate(utterances, start=1):
        try:
            prosody_rows.append(parse_jsonl_prosody_features(utt))
        except ValueError as e:
            raise SystemExit(f"{e} [JSONL line {line_number}]") from None

    for i, utt in enumerate(utterances):
        utt_id = str(i)
        phoneme_ids = utt["phoneme_ids"]
        speaker_id = utt.get("speaker_id")
        # [a1, a2, a3] rows checked above; Strategy A padding inserts None.
        prosody_features_data = prosody_rows[i]

        # Save original length before padding for Strategy B
        original_len = len(phoneme_ids)

        # --- Strategy A: Silence Padding for short inputs ---
        (
            phoneme_ids,
            prosody_features_data,
            was_padded,
            front_pad,
            back_pad,
        ) = _pad_phoneme_ids(phoneme_ids, prosody_features_data)

        # --- Strategy B: Dynamic Scales Adjustment for short inputs ---
        # Use original_len (pre-padding) so the ratio is based on the actual
        # input length, not the padded length (which is always MIN_PHONEME_IDS).
        adj_noise, adj_length, adj_noise_w = _adjust_scales_for_short_input(
            phoneme_ids,
            args.noise_scale,
            args.noise_scale_w,
            args.length_scale,
            original_len=original_len,
        )

        text = np.expand_dims(np.array(phoneme_ids, dtype=np.int64), 0)
        text_lengths = np.array([text.shape[1]], dtype=np.int64)
        scales = np.array(
            [adj_noise, adj_length, adj_noise_w],
            dtype=np.float32,
        )

        # Build input dictionary
        inputs = {
            "input": text,
            "input_lengths": text_lengths,
            "scales": scales,
        }

        # Handle speaker conditioning: feed each declared input independently.
        # Modern zero-shot models declare `speaker_embedding`; legacy models
        # declare `sid`; Issue #426 compat models declare BOTH (sid drives
        # emb_g fallback when speaker_embedding_mask=0). Mutual exclusion
        # via if/elif was wrong — caused `Required inputs (['sid']) are
        # missing` when both inputs were required.
        if has_spk_emb:
            # Per-utterance embedding from JSONL overrides the CLI-resolved one
            utt_spk_emb = utt.get("speaker_embedding")
            if utt_spk_emb is not None:
                spk_emb = np.array(utt_spk_emb, dtype=np.float32)
            else:
                spk_emb = resolved_spk_emb
            inputs["speaker_embedding"] = np.expand_dims(spk_emb, 0)  # [1, 192]
            if has_spk_emb_mask:
                # Shape [1, 1] (rank-2) to match the ONNX export contract;
                # matches voice.py:_warmup_session and python_run feed path.
                inputs["speaker_embedding_mask"] = np.ones((1, 1), dtype=np.int64)
        if has_sid:
            sid = None
            if speaker_id is not None:
                sid = np.array([speaker_id], dtype=np.int64)
            # Default sid to 0 for models that require it (e.g. single-speaker multilingual)
            if sid is None:
                sid = np.array([0], dtype=np.int64)
            inputs["sid"] = sid

        # Handle language ID if model supports it
        if has_lid:
            language_id = utt.get("language_id", 0)
            inputs["lid"] = np.array([language_id], dtype=np.int64)

        # Handle prosody features if model supports them
        if has_prosody:
            if prosody_features_data is not None:
                # Rows are [a1, a2, a3] from parse_jsonl_prosody_features;
                # None marks a Strategy A pad token (zero row).
                prosody_array = [
                    [0, 0, 0] if pf is None else pf for pf in prosody_features_data
                ]
                prosody_features = np.expand_dims(
                    np.array(prosody_array, dtype=np.int64), 0
                )
            else:
                # No prosody data provided - use zeros (int64)
                prosody_features = np.zeros((1, text.shape[1], 3), dtype=np.int64)
            inputs["prosody_features"] = prosody_features

        start_time = time.perf_counter()
        outputs = model.run(None, inputs)
        audio = outputs[0].squeeze(0)
        # durations output is available for phoneme timing (e.g., lip-sync, karaoke)
        durations = outputs[1] if len(outputs) > 1 else None
        audio = audio_float_to_int16(audio.squeeze())

        # --- Strategy A: Post-trim silence introduced by padding ---
        # Prefer the durations-based precise trim when the model exposes
        # ``durations`` (cross-runtime contract — issue #356). Falls back to
        # the legacy RMS-based trim for older exports without durations.
        if was_padded:
            if durations is not None:
                durations_1d = np.asarray(durations).reshape(-1)
                audio = _trim_padding_by_durations(
                    audio,
                    durations_1d,
                    front_pad,
                    back_pad,
                    args.hop_size,
                )
            else:
                audio = _trim_silence(audio, sample_rate=args.sample_rate)
        elif durations is not None:
            # Tier 1 workaround for Issue #499: VITS expands attention with
            # ceil(w) but exposes raw w as durations, so the EOS frame(s)
            # carry decoder leakage that sounds like the final syllable was
            # repeated. The Strategy A branch above already handles this for
            # short-text padding; this branch applies the same EOS-region
            # drop to long-text outputs.
            durations_1d = np.asarray(durations).reshape(-1)
            audio = _trim_eos_region(audio, durations_1d, args.hop_size)

        end_time = time.perf_counter()

        audio_duration_sec = audio.shape[-1] / args.sample_rate
        infer_sec = end_time - start_time
        real_time_factor = (
            infer_sec / audio_duration_sec if audio_duration_sec > 0 else 0.0
        )

        _LOGGER.debug(
            "Real-time factor for %s: %0.2f (infer=%0.2f sec, audio=%0.2f sec)",
            i + 1,
            real_time_factor,
            infer_sec,
            audio_duration_sec,
        )

        # Log phoneme durations if available (useful for debugging/timing)
        if durations is not None:
            _LOGGER.debug("Phoneme durations shape: %s", durations.shape)

        if args.text:
            output_path = args.output_dir / "output.wav"
        else:
            output_path = args.output_dir / f"{utt_id}.wav"
        write_wav(str(output_path), args.sample_rate, audio)
        _LOGGER.info("Wrote: %s", output_path)


if __name__ == "__main__":
    main()
