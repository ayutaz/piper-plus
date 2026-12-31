#!/usr/bin/env python3
import argparse
import io
import json
import logging
import os
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .ort_utils import (
    INT64_MAX,
    SPEAKER_EMBEDDING_ERROR_PREFIX,
    build_conditioning_feed,
    check_flag_minimum,
    check_scales,
    check_speaker_embedding_dim,
    check_speaker_id,
    config_num_speakers,
    config_num_symbols,
    create_session_with_cache,
    load_config_json,
    load_onnx_session,
    missing_config_error,
    parse_phoneme_type,
    parse_speaker_embedding_values,
    resolve_scales,
    resolve_session_speaker_embedding_dim,
    run_and_read_outputs,
    short_repr,
    warmup_onnx_session,
)
from .output_file import (
    ErrorLine,
    ensure_output_dir,
    ort_run_failures,
    write_output,
)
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


def iter_jsonl_lines(stream):
    """``(line_number, utterance)`` for each non-blank line of a JSONL stream.

    ``line_number`` is the physical line, counted from 1 with blank lines
    included, as every ``[JSONL line N]`` of this CLI and of
    ``infer_onnx_streaming`` is. Empty lines (including pure whitespace) are
    skipped. ``stream`` yields ``str`` or ``bytes`` lines; pass the binary
    stream (``sys.stdin.buffer``) so a line that is not UTF-8 is named.

    Raises ``ValueError`` with one line ending in ``[JSONL line N]``:
    ``piper-plus: jsonl: invalid-utf8 (<reason>)`` for bytes that are not
    UTF-8, ``piper-plus: jsonl: invalid-json (<reason>)`` for a line that is
    not JSON, ``piper-plus: jsonl: wrong-dtype (the line is <type>, expected
    an object)`` for one that is JSON but not an object. A text stream that
    cannot decode its bytes raises ``invalid-utf8`` for the line after the
    last one read.
    """
    line_number = 0
    lines = iter(stream)
    while True:
        try:
            raw = next(lines)
        except StopIteration:
            return
        except UnicodeDecodeError as e:
            raise ValueError(
                f"piper-plus: jsonl: invalid-utf8 ({e}) [JSONL line {line_number + 1}]"
            ) from None
        line_number += 1
        if isinstance(raw, bytes):
            try:
                raw = raw.decode("utf-8")
            except UnicodeDecodeError as e:
                raise ValueError(
                    f"piper-plus: jsonl: invalid-utf8 ({e}) [JSONL line {line_number}]"
                ) from None
        line = raw.strip()
        if line:
            yield line_number, parse_jsonl_line(line, f"JSONL line {line_number}")


def parse_jsonl_stream(stream) -> list[dict]:
    """Parse a JSONL stream into a list of utterance dicts.

    Canonical implementation of the JSONL stdin input path used by
    ``piper_train.infer_onnx`` (:func:`iter_jsonl_lines` without the line
    numbers). Empty lines (including pure whitespace) are skipped;
    remaining lines are parsed via ``json.loads``. Exposed at module scope
    so unit tests in ``test_infer_onnx_jsonl.py`` can exercise the
    canonical loop without copying it. Errors as :func:`iter_jsonl_lines`.
    """
    return [utt for _, utt in iter_jsonl_lines(stream)]


def _json_type_name(value) -> str:
    return "null" if value is None else type(value).__name__


def parse_jsonl_line(line: str, where: str) -> dict:
    """One non-blank JSONL line as a dict (see :func:`parse_jsonl_stream`)."""
    try:
        utt = json.loads(line)
    except json.JSONDecodeError as e:
        raise ValueError(f"piper-plus: jsonl: invalid-json ({e}) [{where}]") from None
    if not isinstance(utt, dict):
        raise ValueError(
            f"piper-plus: jsonl: wrong-dtype (the line is {_json_type_name(utt)}, "
            f"expected an object) [{where}]"
        )
    return utt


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
        if not -INT64_MAX - 1 <= value <= INT64_MAX:
            # The prosody_features tensor is int64.
            raise ValueError(
                f"{_PROSODY_ERROR_PREFIX}out-of-range (element {index} has value "
                f"{value}; must be within int64)"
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


def parse_jsonl_id(utt: dict, key: str) -> int | None:
    """``speaker_id`` / ``language_id`` of one JSONL utterance.

    docs/spec/onnx-io-signature.toml ``[runtime_feed.jsonl_ids]``: a JSON
    integer >= 0. ``null`` or a missing key is "not given" (``None``; the
    feed then gets 0 when the graph declares the input). A string (``"1"``),
    a float, a boolean or any other type raises ``ValueError`` starting with
    ``piper-plus: <key>: wrong-dtype``, a negative integer or one past int64
    (2^63 and above: the sid / lid tensors are int64) one starting with
    ``piper-plus: <key>: out-of-range``.
    """
    value = utt.get(key)
    if value is None:
        return None
    if not _is_json_int(value):
        raise ValueError(
            f"piper-plus: {key}: wrong-dtype (got {type(value).__name__} "
            f"{short_repr(value)}; expected a JSON integer >= 0)"
        )
    if value < 0:
        raise ValueError(f"piper-plus: {key}: out-of-range (got {value}; must be >= 0)")
    if value > INT64_MAX:
        raise ValueError(
            f"piper-plus: {key}: out-of-range (got {value}; must be <= {INT64_MAX})"
        )
    return value


def parse_jsonl_phoneme_ids(utt: dict, num_symbols: int | None = None) -> list[int]:
    """``phoneme_ids`` of one JSONL utterance: an array of JSON integers.

    Each error is a ``ValueError`` starting with ``piper-plus: phoneme_ids:``:

    * ``missing``: no ``phoneme_ids`` key, or ``null``;
    * ``wrong-dtype``: a value that is not an array (``"abc"``, ``5``,
      ``{}``) or an element that is not a JSON integer (``"a"``, ``4.5``,
      ``null``, ``true``; a float is never truncated to an id);
    * ``empty``: ``[]`` (the encoder needs at least one id);
    * ``out-of-range``: an element outside int64 (the ``input`` tensor is
      int64), a negative id, or (when ``num_symbols`` is given,
      :func:`~piper_train.ort_utils.config_num_symbols`) an id
      ``>= num_symbols``: the encoder's embedding has no row for it (ONNX
      Runtime's Gather would fail, or read a negative id from the end).
    """
    value = utt.get("phoneme_ids")
    if value is None:
        raise ValueError(
            "piper-plus: phoneme_ids: missing (the line has no phoneme_ids; "
            "expected an array of JSON integers)"
        )
    if not isinstance(value, list):
        raise ValueError(
            f"piper-plus: phoneme_ids: wrong-dtype (got {type(value).__name__} "
            f"{short_repr(value)}; expected an array of JSON integers)"
        )
    if not value:
        raise ValueError(
            "piper-plus: phoneme_ids: empty (the line has no phoneme ids; "
            "expected at least one)"
        )
    for index, element in enumerate(value):
        if not _is_json_int(element):
            raise ValueError(
                f"piper-plus: phoneme_ids: wrong-dtype (element {index} is "
                f"{type(element).__name__} {short_repr(element)}; expected a "
                "JSON integer)"
            )
        if not -INT64_MAX - 1 <= element <= INT64_MAX:
            raise ValueError(
                f"piper-plus: phoneme_ids: out-of-range (element {index} is "
                f"{element}; must be within int64)"
            )
    for index, element in enumerate(value):
        if element < 0:
            raise ValueError(
                f"piper-plus: phoneme_ids: out-of-range (element {index} is "
                f"{element}; must be >= 0)"
            )
        if num_symbols is not None and element >= num_symbols:
            raise ValueError(
                f"piper-plus: phoneme_ids: out-of-range (element {index} is "
                f"{element}; the model has {num_symbols} symbols, ids "
                f"0..{num_symbols - 1})"
            )
    return value


def parse_jsonl_speaker_embedding(utt: dict) -> np.ndarray | None:
    """``speaker_embedding`` of one JSONL utterance, checked for type.

    ``null`` or a missing key is "not given" (``None``). Anything else must
    be a flat array of finite JSON numbers (not bool), else ``ValueError``
    ``piper-plus: speaker_embedding: wrong-dtype``
    (:func:`~piper_train.ort_utils.parse_speaker_embedding_values`). Checked
    whether or not the model declares the input; the width is checked
    against the model afterwards (an empty array is ``wrong-dim`` there).
    """
    value = utt.get("speaker_embedding")
    if value is None:
        return None
    return parse_speaker_embedding_values(value)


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


def resolve_hop_size(config: dict | None) -> int:
    """The hop length of *config*: ``audio.hop_size`` when it is a positive
    JSON integer, else :data:`DEFAULT_HOP_SIZE`.

    A missing, zero or negative value falls back to the default in every
    runtime (docs/spec/short-text-contract.toml ``[trim] default_hop_size``,
    shared cases ``trim.hop_size_cases`` of
    tests/fixtures/short_text/contract.json). A value that is not an integer
    (``"256"``, ``256.0``) stops the load of config.json with
    ``piper-plus: config: wrong-dtype`` (ort_utils.check_config_dtypes), so
    it does not reach here from a loaded config.
    """
    audio = (config or {}).get("audio")
    hop = audio.get("hop_size") if isinstance(audio, dict) else None
    if isinstance(hop, int) and not isinstance(hop, bool) and hop > 0:
        return hop
    return DEFAULT_HOP_SIZE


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
    # cross-runtime contract. No `front_pad > 0` gate: durations[0:1] is the
    # BOS even at front_pad == 0 and every runtime cuts it (#688); with the
    # gate the docker server, the WebUI and infer_onnx kept it (#1447).
    front_samples = int(durations_1d[0 : 1 + front_pad].sum() * hop_size)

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

    Same rule as the canonical ``_trim_silence`` of
    ``src/python_run/piper_plus/voice.py`` (``docs/spec/short-text-contract.toml``
    ``[trim]``, checked against ``tests/fixtures/short_text/rms_trim_cases.json``,
    #1084): the windows are the ``len // 256`` non-overlapping blocks from 0
    and the remainder is never measured; a window is sound when the RMS of
    ``s / 32768`` is above TRIM_THRESHOLD_RMS. At least TRIM_MIN_SAMPLES
    (a constant, whatever ``sample_rate`` is) are kept. This used a sliding
    window, so it cut at other sample positions than every other runtime.
    ``sample_rate`` is only used in the debug log.
    """
    window_size = 256
    n = len(audio)

    if n <= TRIM_MIN_SAMPLES:
        return audio

    n_windows = n // window_size
    audio_f = audio[: n_windows * window_size].astype(np.float32) / 32768.0
    rms_values = np.sqrt(np.mean(audio_f.reshape(n_windows, window_size) ** 2, axis=1))

    above = np.where(rms_values > TRIM_THRESHOLD_RMS)[0]
    if len(above) == 0:
        # Entire audio is silence -- keep minimum
        return audio[:TRIM_MIN_SAMPLES]

    start = int(above[0]) * window_size
    end = min((int(above[-1]) + 1) * window_size, n)

    # Enforce minimum length
    if end - start < TRIM_MIN_SAMPLES:
        # Centre the minimum window around the detected content
        centre = (start + end) // 2
        start = max(0, centre - TRIM_MIN_SAMPLES // 2)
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


def ids_have_bos_eos(
    phoneme_ids: list[int], phoneme_id_map: dict[str, list[int]]
) -> bool:
    """Whether ``phoneme_ids`` starts with the BOS ID and ends with an EOS ID.

    Strategy A pads after BOS and before EOS, and both trims cut the audio of
    the first and last IDs as if they were BOS/EOS. The EOS is ``$``, or the
    question marker that ends a Japanese question (``?``, and for openjtalk
    models ``?!`` / ``?.`` / ``?~``), as :func:`encode_phonemes` writes.
    A sequence that is not bracketed by them (a caller that maps G2P tokens
    without the training layout) must skip both, or the first and last
    phonemes are cut.
    """
    bos = phoneme_id_map.get("^")
    eos = phoneme_id_map.get("$")
    if not phoneme_ids or not bos or not eos:
        return False
    eos_ids = {eos[0]}
    for marker in _JA_SENTENCE_END_TOKENS - {"$"}:
        marker_ids = _token_ids_quiet(marker, phoneme_id_map)
        if len(marker_ids) == 1:
            eos_ids.add(marker_ids[0])
    return (
        len(phoneme_ids) >= 2
        and phoneme_ids[0] == bos[0]
        and (phoneme_ids[-1] in eos_ids)
    )


def _token_ids_quiet(token: str, phoneme_id_map: dict[str, list[int]]) -> list[int]:
    """:func:`_token_ids` without the warning for a token the map lacks."""
    ids = phoneme_id_map.get(token)
    if ids is not None:
        return list(ids)
    from piper_plus_g2p.encode.pua import map_token  # noqa: PLC0415

    mapped = map_token(token)
    return list(phoneme_id_map.get(mapped, [])) if len(mapped) == 1 else []


@dataclass(frozen=True)
class ShortTextPlan:
    """Inputs for one inference after Strategies A and B, and how to trim it.

    Built by :func:`prepare_short_text_input`; pass it to
    :func:`trim_short_text_output` with the model outputs.
    """

    phoneme_ids: list[int]
    prosody_features: list[dict | None] | None
    noise_scale: float
    length_scale: float
    noise_scale_w: float
    was_padded: bool
    front_pad: int
    back_pad: int
    has_bos_eos: bool


def prepare_short_text_input(
    phoneme_ids: list[int],
    prosody_features: list[dict | None] | None,
    *,
    noise_scale: float,
    length_scale: float,
    noise_scale_w: float,
    has_bos_eos: bool = True,
) -> ShortTextPlan:
    """Apply Strategy A (padding) and Strategy B (scales) to one utterance.

    The same steps as :class:`piper_plus.PiperVoice` and the
    ``infer_onnx`` CLI (``docs/spec/short-text-contract.toml``), shared with
    the docker inference server and the WebUI (issue #1078). Strategy B uses
    the length before padding. ``has_bos_eos=False`` skips Strategy A (see
    :func:`ids_have_bos_eos`) and keeps Strategy B.
    """
    original_len = len(phoneme_ids)
    was_padded, front_pad, back_pad = False, 0, 0
    if has_bos_eos:
        (
            phoneme_ids,
            prosody_features,
            was_padded,
            front_pad,
            back_pad,
        ) = _pad_phoneme_ids(phoneme_ids, prosody_features)
    adj_noise, adj_length, adj_noise_w = _adjust_scales_for_short_input(
        phoneme_ids,
        noise_scale,
        noise_scale_w,
        length_scale,
        original_len=original_len,
    )
    return ShortTextPlan(
        phoneme_ids=phoneme_ids,
        prosody_features=prosody_features,
        noise_scale=adj_noise,
        length_scale=adj_length,
        noise_scale_w=adj_noise_w,
        was_padded=was_padded,
        front_pad=front_pad,
        back_pad=back_pad,
        has_bos_eos=has_bos_eos,
    )


def trim_short_text_output(
    audio: np.ndarray,
    durations: np.ndarray | None,
    plan: ShortTextPlan,
    *,
    hop_size: int,
    sample_rate: int,
) -> np.ndarray:
    """Trim the int16 ``audio`` of one inference run with ``plan``.

    Padded input: drop the padding (by ``durations`` when the model outputs
    them, else by RMS). Other input with ``durations``: drop the EOS region
    (issue #499). Nothing is trimmed when the IDs had no BOS/EOS.
    """
    if not plan.has_bos_eos:
        return audio
    if plan.was_padded:
        if durations is not None:
            return _trim_padding_by_durations(
                audio,
                np.asarray(durations).reshape(-1),
                plan.front_pad,
                plan.back_pad,
                hop_size,
            )
        return _trim_silence(audio, sample_rate=sample_rate)
    if durations is not None:
        return _trim_eos_region(audio, np.asarray(durations).reshape(-1), hop_size)
    return audio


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


# The Portuguese codes of docs/spec/pt-dialect-contract.toml [language_codes]
# and the dialect each one selects. All five are read with the model's "pt"
# language id; the dialect only picks the G2P (Issue #1399). Other spellings
# (``PT-pt`` ...) are not language codes of the contract.
PT_DIALECT_CODES: dict[str, str] = {
    "pt": "pt",
    "pt-BR": "pt",
    "pt-br": "pt",
    "pt-PT": "pt-PT",
    "pt-pt": "pt-PT",
}


LANGUAGE_ID_ERROR_PREFIX = "piper-plus: language_id: "
UNKNOWN_LANGUAGE_CODE_ERROR = f"{LANGUAGE_ID_ERROR_PREFIX}unknown-language-code"
LANGUAGE_ID_OUT_OF_RANGE_ERROR = f"{LANGUAGE_ID_ERROR_PREFIX}out-of-range"


class LanguageNotInModelError(ValueError):
    """A language code or id the model does not have.

    The message is one line starting with ``piper-plus: language_id:
    unknown-language-code`` (a code the ``language_id_map`` lacks) or
    ``piper-plus: language_id: out-of-range`` (a numeric id the model does
    not have).
    """


def split_language_codes(language: str) -> list[str]:
    """The language codes of ``language``, a code or a ``-`` combination.

    ``ja-en`` is ``ja`` and ``en``. A Portuguese code of
    :data:`PT_DIALECT_CODES` is one language (Issue #1399 rule 9):
    ``ja-pt-PT`` is ``ja`` and ``pt-PT``, not ``ja``, ``pt`` and ``PT``.
    """
    parts = language.split("-")
    codes: list[str] = []
    i = 0
    while i < len(parts):
        pair = "-".join(parts[i : i + 2])
        if i + 1 < len(parts) and pair in PT_DIALECT_CODES:
            codes.append(pair)
            i += 2
        else:
            codes.append(parts[i])
            i += 1
    return codes


def _available_languages(language_id_map: dict[str, int]) -> str:
    return ", ".join(
        code for code, _ in sorted(language_id_map.items(), key=lambda kv: kv[1])
    )


def resolve_language_id(
    language: str, language_id_map: dict[str, int] | None
) -> int | None:
    """The ``language_id_map`` id of a language code (Issues #1399, #1019).

    * A code of the map gives its id. The five Portuguese codes of
      :data:`PT_DIALECT_CODES` give the id of ``"pt"``.
    * ``None`` for ``""`` (no language, as when none is given), when the
      model has no map (the caller warns that the code cannot select a
      language id and goes on), or for a multilingual combination such as
      ``ja-en-zh`` or ``ja-pt-PT`` whose languages are all in the map (the
      caller detects the language from the text, as before). A pt dialect
      code in a combination is one language (:func:`split_language_codes`).

    Raises :class:`LanguageNotInModelError` (a :class:`ValueError`) naming
    the code (and, for a combination, the language the map lacks) and the
    available codes for any other value.
    """
    # The message is written out here (not UNKNOWN_LANGUAGE_CODE_ERROR):
    # docker/webui/test_app.py runs this function's source on its own.
    if not language or not language_id_map:
        return None
    key = "pt" if language in PT_DIALECT_CODES else language
    if key in language_id_map:
        return int(language_id_map[key])
    codes = split_language_codes(language)
    if len(codes) > 1:
        missing = [
            code
            for code in codes
            if ("pt" if code in PT_DIALECT_CODES else code) not in language_id_map
        ]
        if not missing:
            return None
        raise LanguageNotInModelError(
            "piper-plus: language_id: unknown-language-code "
            f"(language {language!r}: {missing[0]!r} is not in this model's "
            f"language_id_map; available: {_available_languages(language_id_map)})"
        )
    raise LanguageNotInModelError(
        "piper-plus: language_id: unknown-language-code "
        f"(language {language!r} is not in this model's language_id_map; "
        f"available: {_available_languages(language_id_map)})"
    )


def g2p_language_codes() -> list[str]:
    """The single language codes a G2P of ``piper_plus_g2p`` reads.

    The registered languages (``ko`` only with its extra installed) and the
    five Portuguese codes of :data:`PT_DIALECT_CODES`.
    """
    from piper_plus_g2p import available_languages  # noqa: PLC0415

    codes = {
        code
        for code in available_languages()
        if "-" not in code or code in PT_DIALECT_CODES
    }
    codes.update(PT_DIALECT_CODES)
    return sorted(codes)


def check_text_language_without_map(language: str) -> None:
    """Refuse a ``--language`` no G2P reads, for a model without a map.

    docs/spec/cli-flag-contract.toml ``[language_resolution]``
    ``no_map_unknown_text_code``: without a ``language_id_map`` the code is
    not checked against the model, but text input still needs a G2P for it.
    A code (or one code of a ``-`` combination) that no G2P reads raises
    :class:`LanguageNotInModelError` (``piper-plus: language_id:
    unknown-language-code (...)``), before the G2P and the inference; the
    model's ``phoneme_type`` does not matter (an ``openjtalk`` model reads the
    text as Japanese, but ``xx`` is still no language).
    """
    known = g2p_language_codes()
    unknown = [code for code in split_language_codes(language) if code not in known]
    if unknown:
        raise LanguageNotInModelError(
            f"{UNKNOWN_LANGUAGE_CODE_ERROR} (language {language!r}: "
            f"{unknown[0]!r} is not a language the G2P reads, and the model "
            f"config has no language_id_map; G2P languages: {', '.join(known)})"
        )


def resolve_jsonl_language_ids(
    utterances: list[dict],
    language_id_map: dict[str, int] | None,
    line_numbers: list[int] | None = None,
) -> list[int | None]:
    """The ``lid`` of each JSONL line (Issue #1019 rule 5).

    A line's ``language_id`` must be an id of the map; a line's ``language``
    is one language code, read like ``--language`` (a pt dialect code takes
    the id of ``pt``; a combination such as ``ja-en`` names no single id and
    is not a code of the map). ``language_id`` wins when a line has both.
    ``None`` for a line with neither, with ``"language": ""`` (no language,
    rule 8), or, for a model without a map, a line with a ``language``: the
    caller warns once and the line keeps its default id. Raises
    :class:`LanguageNotInModelError` naming the line, the value and the
    available codes. A ``language_id`` that is not a JSON integer >= 0
    raises a plain ``ValueError`` (``piper-plus: language_id: wrong-dtype``
    / ``out-of-range``, :func:`parse_jsonl_id`); ``null`` is "not given".
    ``line_numbers`` are the stdin lines of ``utterances`` (1, 2, ... when
    not given) for the ``[JSONL line N]`` of each error.
    """
    if line_numbers is None:
        line_numbers = list(range(1, len(utterances) + 1))
    ids: list[int | None] = []
    for line_number, utt in zip(line_numbers, utterances, strict=True):
        where = f"JSONL line {line_number}"
        if utt.get("language_id") is not None:
            # wrong-dtype / out-of-range first ([runtime_feed.jsonl_ids]);
            # null is "not given" and falls through to ``language``.
            try:
                value = parse_jsonl_id(utt, "language_id")
            except ValueError as e:
                raise ValueError(f"{e} [{where}]") from None
            if language_id_map and value not in language_id_map.values():
                raise LanguageNotInModelError(
                    f"{LANGUAGE_ID_OUT_OF_RANGE_ERROR} (language_id {value!r} is "
                    "not in this model's language_id_map; available: "
                    f"{_available_languages(language_id_map)}) [{where}]"
                )
            ids.append(value)
            continue
        language = utt.get("language")
        if not language:
            ids.append(None)
            continue
        if not language_id_map:
            ids.append(None)
            continue
        language = str(language)
        if len(split_language_codes(language)) > 1:
            raise LanguageNotInModelError(
                f"{UNKNOWN_LANGUAGE_CODE_ERROR} (language {language!r} is not in "
                "this model's language_id_map; available: "
                f"{_available_languages(language_id_map)}) [{where}]"
            )
        try:
            ids.append(resolve_language_id(language, language_id_map))
        except LanguageNotInModelError as e:
            raise LanguageNotInModelError(f"{e} [{where}]") from None
    return ids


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
        Speaker embedding (the encoder's width, 192 for CAM++), float32,
        L2-normalized.
    """
    import onnxruntime  # noqa: PLC0415

    from .extract_speaker_embedding import (  # noqa: PLC0415
        extract_embedding,
        preprocess_audio,
    )

    # Log severity 4 (fatal only), as the model's session: ONNX Runtime's
    # own lines stay off stderr, and a run that fails is the CLI's one
    # "piper-plus: inference: run-failed" line, exit 1
    # (docs/spec/output-file-contract.toml [ort_log]).
    encoder_options = onnxruntime.SessionOptions()
    encoder_options.log_severity_level = 4
    encoder_session = onnxruntime.InferenceSession(
        str(encoder_path),
        sess_options=encoder_options,
        providers=["CPUExecutionProvider"],
    )
    fbank = preprocess_audio(audio_path)
    try:
        with ort_run_failures():
            embedding = extract_embedding(encoder_session, fbank)
    except ErrorLine as e:
        raise SystemExit(e.line) from None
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


_SPK_EMB_ERROR_PREFIX = SPEAKER_EMBEDDING_ERROR_PREFIX


def _check_embedding_dim(emb: np.ndarray, dim: int, source: str) -> None:
    """Exit with ``piper-plus: speaker_embedding: wrong-dim`` on a width mismatch."""
    try:
        check_speaker_embedding_dim(emb, dim, source)
    except ValueError as e:
        raise SystemExit(str(e)) from None


def _load_config_or_exit(path: Path) -> dict:
    """config.json, or exit with ``piper-plus: config: invalid-json (...)``
    when it is not a JSON object (:func:`~piper_train.ort_utils.load_config_json`)."""
    try:
        return load_config_json(path)
    except ValueError as e:
        raise SystemExit(str(e)) from None


def _load_config(path: Path) -> dict:
    """Read config.json and check ``phoneme_type`` (Issue #1082)."""
    config = _load_config_or_exit(path)
    try:
        parse_phoneme_type(config)
    except ValueError as e:
        raise SystemExit(f"{e} [{path}]") from None
    return config


def _load_speaker_embedding_file(emb_path: Path) -> np.ndarray:
    """A ``.npy`` speaker embedding as a flat float32 array.

    docs/spec/inference-input-contract.toml [speaker_embedding]: a path that
    does not exist is ``file-not-found``; one that is not a regular file, a
    file numpy cannot read as ``.npy`` (magic / version / header / dtype /
    truncated, a pickled object) and a file that holds no values are
    ``unreadable``. Each exits with one line before any synthesis.
    """
    if not emb_path.exists():
        raise SystemExit(f"{_SPK_EMB_ERROR_PREFIX}file-not-found ({emb_path})")
    if not emb_path.is_file():
        raise SystemExit(
            f"{_SPK_EMB_ERROR_PREFIX}unreadable ({emb_path}: not a regular file)"
        )
    try:
        loaded = np.load(str(emb_path), allow_pickle=False)
        if not isinstance(loaded, np.ndarray):
            # An .npz archive loads as a mapping, not as one array.
            raise ValueError(f"not a .npy array ({type(loaded).__name__})")
        emb = np.asarray(loaded, dtype=np.float32).reshape(-1)
    except (EOFError, OSError, TypeError, ValueError) as e:
        raise SystemExit(
            f"{_SPK_EMB_ERROR_PREFIX}unreadable ({emb_path}: {e})"
        ) from None
    if emb.size == 0:
        raise SystemExit(
            f"{_SPK_EMB_ERROR_PREFIX}unreadable ({emb_path}: the file holds no values)"
        )
    return emb


def _resolve_speaker_embedding(
    *,
    speaker_audio: str | None,
    speaker_encoder: str | None,
    speaker_embedding_path: str | None,
    speaker_id: int | None,
    model_path: Path,
    dataset_dir: Path | None,
    embedding_dim: int,
) -> np.ndarray | None:
    """Resolve speaker embedding from the various input sources.

    Priority:
      1. --speaker-embedding (pre-computed .npy file)
      2. --speaker-audio + --speaker-encoder (extract at runtime)
      3. --speaker-id (look up pre-computed per-speaker embedding)

    ``embedding_dim`` is the width resolved when the model was loaded
    (``resolve_session_speaker_embedding_dim``: the graph's static width,
    else config.json ``speaker_embedding_dim``); an embedding of another
    width fails with ``wrong-dim``.

    Returns:
        np.ndarray of shape [embedding_dim] or None if no embedding can be
        resolved.
    """
    # 1. Direct .npy file
    if speaker_embedding_path is not None:
        emb_path = Path(speaker_embedding_path)
        emb = _load_speaker_embedding_file(emb_path)
        _check_embedding_dim(emb, embedding_dim, str(emb_path))
        _LOGGER.info("Loaded speaker embedding from %s", emb_path)
        return emb

    # 2. Extract from reference audio
    if speaker_audio is not None:
        audio_path = Path(speaker_audio)
        if not audio_path.exists():
            raise SystemExit(f"piper-plus: speaker_audio: missing ({audio_path})")
        # Resolve encoder path
        if speaker_encoder is not None:
            encoder_path = Path(speaker_encoder)
            if not encoder_path.exists():
                raise SystemExit(
                    f"piper-plus: speaker_encoder: missing ({encoder_path})"
                )
        else:
            encoder_path = _find_speaker_encoder(model_path)
            if encoder_path is None or not encoder_path.exists():
                raise SystemExit(
                    "piper-plus: speaker_encoder: missing (no campplus.onnx near "
                    f"{model_path}; use --speaker-encoder)"
                )
        emb = np.asarray(
            _extract_speaker_embedding_from_audio(audio_path, encoder_path),
            dtype=np.float32,
        ).reshape(-1)
        _check_embedding_dim(emb, embedding_dim, f"the embedding of {audio_path}")
        return emb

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
                emb = _load_speaker_embedding_file(npy_path)
                _check_embedding_dim(emb, embedding_dim, str(npy_path))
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


# The sentence-end markers the Japanese G2P emits. ``piper_train.preprocess``
# (``_phonemize_batch_multilingual_impl``) strips them from the tokens and
# ends the IDs with the last one; an openjtalk model ends a question with it.
_JA_SENTENCE_END_TOKENS = frozenset({"$", "?", "?!", "?.", "?~"})


@dataclass(frozen=True)
class EncodedPhonemes:
    """Phoneme IDs in the training layout, with what each ID came from.

    ``id_tokens[i]`` is the G2P token of ``phoneme_ids[i]``, or ``"^"`` /
    ``"_"`` / the EOS token for the IDs the layout adds.
    """

    phoneme_ids: list[int]
    prosody_features: list[dict | None]
    id_tokens: list[str]


def _token_ids(token: str, phoneme_id_map: dict[str, list[int]]) -> list[int]:
    """IDs of one G2P token: the token itself if it is a key of the map (maps
    written before the PUA mapping), else its PUA symbol(s)."""
    ids = phoneme_id_map.get(token)
    if ids is not None:
        return list(ids)
    from piper_plus_g2p.encode.pua import map_token  # noqa: PLC0415

    out: list[int] = []
    for ch in map_token(token):
        if ch in phoneme_id_map:
            out.extend(phoneme_id_map[ch])
        else:
            _LOGGER.warning("Unknown phoneme: %s", ch)
    return out


def _uses_openjtalk_layout(
    phoneme_type: str | None,
    language: str,
    language_id_map: dict[str, int] | None,
) -> bool:
    """Whether the model takes ``BOS, id..., EOS`` with no PAD.

    ``phoneme_type`` of config.json decides. Without it (older callers), a
    Japanese model with at most one language is taken for an openjtalk model.
    """
    if phoneme_type:
        return phoneme_type == "openjtalk"
    return language == "ja" and (not language_id_map or len(language_id_map) <= 1)


def encode_phonemes(
    tokens: list[str],
    prosody_list: list,
    phoneme_id_map: dict[str, list[int]],
    *,
    openjtalk: bool,
    japanese: bool,
) -> EncodedPhonemes:
    """G2P tokens to the IDs the model was trained on (issues #1068, #1078).

    * ``openjtalk``: ``BOS, id..., EOS`` with no PAD (``piper_train.preprocess``
      writes ``^`` + the tokens). A question ends with its marker; a
      statement ends with ``$``, as before #300 and in every runtime.
    * otherwise: ``BOS, PAD, (id, PAD)..., EOS``, with no extra PAD after an
      ID that is itself PAD, through ``PiperEncoder`` (the layout of
      ``prepare_multilingual_dataset._post_process_ids``). For ``japanese``
      text the sentence-end markers are stripped and the last one is the EOS,
      as ``piper_train.preprocess`` does: a question ends with ``?``.

    The same layout as ``PiperVoice.phonemes_to_ids`` and the C++ runtime
    (``src/cpp/tests/test_phoneme_ids_layout.cpp``).
    """
    from piper_plus_g2p.encode.encoder import PiperEncoder  # noqa: PLC0415

    def to_dict(prosody) -> dict | None:
        if prosody is None:
            return None
        if isinstance(prosody, dict):
            return prosody
        return {"a1": prosody.a1, "a2": prosody.a2, "a3": prosody.a3}

    pairs = list(zip(tokens, prosody_list, strict=True))
    if pairs and pairs[0][0] == "^":
        pairs = pairs[1:]

    bos_ids = list(phoneme_id_map.get("^", []))
    eos_token = "$"
    if openjtalk:
        if pairs and pairs[-1][0] in _JA_SENTENCE_END_TOKENS:
            eos_token = pairs.pop()[0]
        eos_ids = _token_ids(eos_token, phoneme_id_map) if eos_token != "$" else []
        if not eos_ids:
            eos_token = "$"
            eos_ids = list(phoneme_id_map.get("$", []))
        ids = list(bos_ids)
        prosody_out: list[dict | None] = [None] * len(bos_ids)
        id_tokens = ["^"] * len(bos_ids)
        for token, prosody in pairs:
            token_ids = _token_ids(token, phoneme_id_map)
            ids.extend(token_ids)
            prosody_out.extend([to_dict(prosody)] * len(token_ids))
            id_tokens.extend([token] * len(token_ids))
        ids.extend(eos_ids)
        prosody_out.extend([None] * len(eos_ids))
        id_tokens.extend([eos_token] * len(eos_ids))
        return EncodedPhonemes(ids, prosody_out, id_tokens)

    if japanese:
        kept = []
        for token, prosody in pairs:
            if token in _JA_SENTENCE_END_TOKENS:
                eos_token = token
            else:
                kept.append((token, prosody))
        pairs = kept
    elif pairs and pairs[-1][0] == "$":
        pairs = pairs[:-1]

    raw_ids: list[int] = []
    raw_prosody: list[dict | None] = []
    raw_tokens: list[str] = []
    for token, prosody in pairs:
        token_ids = _token_ids(token, phoneme_id_map)
        raw_ids.extend(token_ids)
        raw_prosody.extend([to_dict(prosody)] * len(token_ids))
        raw_tokens.extend([token] * len(token_ids))

    # PiperEncoder carries the "prosody" list through the layout and puts None
    # where it adds BOS / PAD / EOS: pass the index of each raw ID instead, to
    # know where every output ID came from.
    ids, sources = PiperEncoder(phoneme_id_map)._post_process(
        raw_ids, list(range(len(raw_ids))), eos_token
    )
    # PiperEncoder falls back to "$" for an EOS that is not a key of the map
    # ("?!" and the other compound markers, as in piper_train.preprocess).
    eos_name = eos_token if eos_token in phoneme_id_map else "$"
    prosody_out = []
    id_tokens = []
    for i, source in enumerate(sources):
        if source is not None:
            prosody_out.append(raw_prosody[source])
            id_tokens.append(raw_tokens[source])
            continue
        prosody_out.append(None)
        if i == 0 and bos_ids:
            id_tokens.append("^")
        elif i == len(sources) - 1:
            id_tokens.append(eos_name)
        else:
            id_tokens.append("_")
    return EncodedPhonemes(ids, prosody_out, id_tokens)


def phonemizer_language(
    language: str,
    language_id_map: dict[str, int] | None,
    phoneme_type: str | None = None,
) -> str:
    """The language code to build the G2P with.

    An openjtalk model (``phoneme_type`` of config.json) reads the whole text
    with the Japanese G2P, whatever its ``language_id_map`` and the requested
    language are, as ``PiperVoice`` does (``docs/spec/inference-input-contract.toml``
    ``[phoneme_type]``).

    For multilingual models a Japanese text goes through the multilingual G2P
    of all the model's languages, as in ``piper_train.preprocess``, so that
    Latin-script words in it are read in their own language. Other languages
    keep their own G2P: promoting them would let ``UnicodeLanguageDetector``
    send Latin-script text to English.
    """
    if phoneme_type == "openjtalk":
        return "ja"
    if (
        language_id_map
        and "-" not in language
        and len(language_id_map) > 1
        and language == "ja"
    ):
        return "-".join(sorted(language_id_map.keys()))
    return language


# The Latin-script language a combination reads Latin text with, in the
# order of piper_plus_g2p.registry (en > es > pt > fr), then sv.
_LATIN_DEFAULT_ORDER = ("en", "es", "pt", "pt-PT", "fr", "sv")


def get_text_phonemizer(
    language: str,
    language_id_map: dict[str, int] | None,
    phoneme_type: str | None = None,
):
    """The G2P for ``language`` (see :func:`phonemizer_language`).

    An openjtalk ``phoneme_type`` reads the whole text with the Japanese G2P
    (Issue #1082), whatever the language code is.

    A combination with a pt dialect code (``ja-pt-PT``) reads Portuguese
    with that dialect (Issue #1399 rule 9); ``piper_plus_g2p``'s registry
    would split ``pt-PT`` into ``pt`` and ``PT``, so the multilingual G2P is
    built here from the canonical codes.
    """
    from piper_plus_g2p import get_phonemizer  # noqa: PLC0415

    code = phonemizer_language(language, language_id_map, phoneme_type)
    codes = split_language_codes(code)
    if len(codes) > 1 and any(c in PT_DIALECT_CODES for c in codes if c != "pt"):
        from piper_plus_g2p.multilingual import (  # noqa: PLC0415
            MultilingualPhonemizer,
        )

        g2p_codes = sorted({PT_DIALECT_CODES.get(c, c) for c in codes})
        latin = next((c for c in _LATIN_DEFAULT_ORDER if c in g2p_codes), g2p_codes[0])
        return MultilingualPhonemizer(g2p_codes, default_latin_language=latin)
    return get_phonemizer(code)


def encode_text(
    text: str,
    phoneme_id_map: dict[str, list[int]],
    phonemizer,
    *,
    language: str = "ja",
    language_id_map: dict[str, int] | None = None,
    phoneme_type: str | None = None,
) -> EncodedPhonemes:
    """Run ``phonemizer`` on ``text`` and encode it with :func:`encode_phonemes`.

    When ``language`` is one Latin-script language (``en``, ``es``, ...), the
    phonemizer is that language's own G2P, not ``MultilingualPhonemizer``, so
    the CJK punctuation rewrite of ``docs/spec/cjk-punctuation-contract.toml``
    is applied here: "Hello，world" is read as "Hello,world", as the Python
    runtime reads it, instead of "helloworld".
    """
    from piper_plus_g2p.multilingual import (  # noqa: PLC0415
        normalize_cjk_punctuation_for_language,
    )

    tokens, prosody_list = phonemizer.phonemize_with_prosody(
        normalize_cjk_punctuation_for_language(text, language)
    )
    return encode_phonemes(
        tokens,
        prosody_list,
        phoneme_id_map,
        openjtalk=_uses_openjtalk_layout(phoneme_type, language, language_id_map),
        japanese=language == "ja",
    )


def text_to_phoneme_ids_and_prosody(
    text: str,
    phoneme_id_map: dict[str, list[int]],
    language: str = "ja",
    language_id_map: dict[str, int] | None = None,
    phoneme_type: str | None = None,
) -> tuple[list[int], list[dict | None]]:
    """Convert text to phoneme IDs and prosody features.

    The IDs are in the layout the model was trained on (see
    :func:`encode_phonemes`): ``BOS ... EOS``, with a PAD between the IDs
    except for openjtalk models.

    Args:
        text: Input text
        phoneme_id_map: Mapping from phoneme symbols to IDs
        language: Language code dispatched via piper_plus_g2p.get_phonemizer().
            Supported: ja/en/zh/ko/es/pt (BR)/pt-PT (EU)/fr/sv. Multi-language
            inputs (e.g. "ja-en-zh-es-fr-pt") auto-promote to MultilingualPhonemizer.
        language_id_map: Language-to-ID mapping from config. When a
            multilingual model has more than one language, Japanese text goes
            through the multilingual phonemizer (see :func:`phonemizer_language`).
        phoneme_type: ``phoneme_type`` of config.json. ``"openjtalk"`` selects
            the Japanese phonemizer for any ``language`` and the layout
            without PAD, whatever ``language_id_map`` holds. When ``None``, a
            Japanese model with at most one language is taken for an
            openjtalk model.

    Returns:
        tuple of (phoneme_ids, prosody_features)
        - phoneme_ids: List of phoneme IDs
        - prosody_features: List of {"a1": int, "a2": int, "a3": int} or None
    """
    encoded = encode_text(
        text,
        phoneme_id_map,
        get_text_phonemizer(language, language_id_map, phoneme_type),
        language=language,
        language_id_map=language_id_map,
        phoneme_type=phoneme_type,
    )
    return encoded.phoneme_ids, encoded.prosody_features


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


def takes_unmapped_language_ids(config: dict) -> bool:
    """Whether a config without a ``language_id_map`` takes a JSONL line's
    numeric ``language_id`` at all.

    docs/spec/cli-flag-contract.toml ``[language_resolution]``, as the
    runtime CLIs read it: a config without a map and ``num_languages`` <= 1
    (or none) treats an explicit language, a code or a numeric id, as
    ``no_map`` (one warning, no id: a graph that declares ``lid`` gets 0).
    One without a map but ``num_languages`` > 1 takes the ids
    ``[0, num_languages)`` (:func:`check_unmapped_language_id`).
    """
    num_languages = config.get("num_languages", 1)
    return (
        isinstance(num_languages, int)
        and not isinstance(num_languages, bool)
        and num_languages > 1
    )


def check_unmapped_language_id(config: dict, value: int) -> int | None:
    """The ``lid`` for a JSONL line's integer ``language_id`` on a model
    whose config has no ``language_id_map``.

    docs/spec/cli-flag-contract.toml ``[language_resolution]``, case table
    ``tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json``:

    - ``num_languages`` absent or <= 1: ``None`` (no_map: the caller warns
      once and the graph's ``lid`` gets 0).
    - ``num_languages`` N > 1: the id when it is in ``[0, N)``; outside it
      raises :class:`LanguageNotInModelError` (unknown_code: "a numeric id
      outside the model's languages is the same error"), before inference.
    """
    if not takes_unmapped_language_ids(config):
        return None
    num_languages = config["num_languages"]
    if value >= num_languages:
        raise LanguageNotInModelError(
            f"{LANGUAGE_ID_OUT_OF_RANGE_ERROR} (language_id {value!r} is outside "
            f"this model's languages [0, {num_languages}); the config has no "
            "language_id_map)"
        )
    return value


def _no_map_warning(what: str) -> str:
    return (
        f"JSONL {what}: the model config has no language_id_map, so no "
        "language id is selected"
    )


def apply_jsonl_languages(
    utterances: list[dict],
    model_config: dict,
    line_numbers: list[int] | None = None,
) -> str | None:
    """Set each JSONL line's ``language_id`` against ``model_config``.

    docs/spec/cli-flag-contract.toml ``[language_resolution]`` (cases:
    ``tests/fixtures/onnx_io_kinds/jsonl_language_id_cases.json``). The
    model's languages are the ``language_id_map``'s values when it has one
    (``{}`` is no map; ``num_languages`` is not read), else ``[0, N)`` when
    ``num_languages`` N > 1, else none. A line's ``language_id`` outside them
    stops the run, as does a ``language`` code the map lacks
    (:func:`resolve_jsonl_language_ids`); without a map, a code (a phoneme_ids
    line needs no G2P) and an id of a model with no languages drop the line's
    id (``lid`` gets 0). Returns the warning for those lines (the first one;
    the caller logs it once), ``None`` when there is nothing to warn about.
    Every error is a ``SystemExit`` with one line ending in ``[JSONL line N]``,
    raised before any synthesis.
    """
    if line_numbers is None:
        line_numbers = list(range(1, len(utterances) + 1))
    language_id_map = model_config.get("language_id_map") or None
    try:
        ids = resolve_jsonl_language_ids(utterances, language_id_map, line_numbers)
    except ValueError as e:
        # piper-plus: language_id: wrong-dtype / out-of-range /
        # unknown-language-code (...) [JSONL line N]
        raise SystemExit(str(e)) from None
    for utt, language_id in zip(utterances, ids, strict=True):
        if language_id is not None:
            utt["language_id"] = language_id
    if language_id_map is not None:
        return None
    warning = None
    for line_number, utt in zip(line_numbers, utterances, strict=True):
        if utt.get("language_id") is not None:
            try:
                kept = check_unmapped_language_id(model_config, utt["language_id"])
            except LanguageNotInModelError as e:
                raise SystemExit(f"{e} [JSONL line {line_number}]") from None
            if kept is None:
                warning = warning or _no_map_warning(
                    f"language_id {utt['language_id']}"
                )
                utt["language_id"] = None
        elif utt.get("language"):
            warning = warning or _no_map_warning(f"language {utt['language']!r}")
    return warning


def _resolve_jsonl_languages(
    utterances: list[dict],
    model: str,
    config: str | None,
    line_numbers: list[int] | None = None,
) -> None:
    """Set each JSONL line's ``language_id`` from its ``language`` code.

    The lines are checked against the config's ``language_id_map`` before
    any synthesis (Issue #1019 rule 5, :func:`apply_jsonl_languages`): a
    code or id the model lacks stops the run; a model without a map warns
    once for the lines that name a language. Without a config, a line's
    numeric ``language_id`` goes to the model unchecked, as before, and a
    ``language`` code is an error (nothing to resolve it with).
    ``line_numbers``: the stdin line of each utterance (1, 2, ... when not
    given), for ``[JSONL line N]``.
    """
    if line_numbers is None:
        line_numbers = list(range(1, len(utterances) + 1))
    named = [
        u for u in utterances if u.get("language") or u.get("language_id") is not None
    ]
    if not named:
        return
    config_path = resolve_config_path(model, config)
    if not config_path.exists():
        if any(u.get("language") and u.get("language_id") is None for u in named):
            raise SystemExit(
                str(
                    missing_config_error(
                        config_path,
                        "not found; a line's language code needs the model's "
                        "language_id_map (use --config)",
                    )
                )
            )
        return
    model_config = _load_config_or_exit(config_path)
    warning = apply_jsonl_languages(utterances, model_config, line_numbers)
    if warning is not None:
        _LOGGER.warning(warning)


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
    # No argparse default: an omitted flag takes config.json's ``inference``
    # section, then 0.4 / 1.0 / 0.5 (ort_utils.resolve_scales, Issue #1071).
    parser.add_argument(
        "--noise-scale",
        type=float,
        default=None,
        help="Noise scale (default: config.json inference.noise_scale, else 0.4)",
    )
    parser.add_argument(
        "--noise-scale-w",
        type=float,
        default=None,
        help="Noise width (default: config.json inference.noise_w, else 0.5)",
    )
    parser.add_argument(
        "--length-scale",
        type=float,
        default=None,
        help="Length scale (default: config.json inference.length_scale, else 1.0)",
    )
    # Text input options
    parser.add_argument(
        "--text",
        help="Text to synthesize (alternative to JSONL stdin input)",
    )
    parser.add_argument(
        "--config",
        help="Path to config.json with phoneme_id_map (required with --text). "
        "If not specified, looks for config.json next to the model. Read in "
        "JSONL mode too when present (inference scales, phoneme_type, "
        "speaker_embedding_dim).",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Language for --text mode. Single (ja, en, zh, ko, es, pt, fr, sv; "
        "pt / pt-BR / pt-br read Brazilian and pt-PT / pt-pt European "
        "Portuguese, all with the model's pt language id) or multilingual "
        "combo (ja-en, ja-pt-PT, ja-en-zh-ko-sv, etc.; a pt dialect code is "
        "one language). It is an error if the model's language_id_map has no "
        "such language (or lacks one language of a combo); a model without a "
        "language_id_map warns and goes on. An empty value is the same as "
        "none (default: ja)",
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
        help="Path to pre-computed speaker embedding .npy file (float32) as wide "
        "as the model's speaker_embedding input (the graph's width, else "
        "config.json speaker_embedding_dim); another width is an error.",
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

    # Integer flags before anything is read or written (one line, exit 1).
    try:
        check_flag_minimum("--sample-rate", args.sample_rate, 1)
    except ValueError as e:
        raise SystemExit(str(e)) from None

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
        # One line, exit 1 (docs/spec/inference-input-contract.toml).
        raise SystemExit(
            f"piper-plus: model: missing ({args.model}: no such file and not a "
            "known model name; see --list-models or --download-model)"
        )

    # Usage notice for models with terms (docs/reference/model-resolution.md §9)
    if print_model_notice is not None:
        print_model_notice(model_arg, args.model)

    args.output_dir = Path(args.output_dir)
    # Created with its parents; a path that is not a directory is one
    # "piper-plus: output-dir: not-a-directory" line, exit 1
    # (docs/spec/output-file-contract.toml [output_dir]).
    try:
        ensure_output_dir(args.output_dir)
    except ErrorLine as e:
        raise SystemExit(e.line) from None

    # config.json: required with --text, optional for JSONL input (it then
    # supplies the inference scales and speaker_embedding_dim). An explicit
    # --config must exist.
    config_path = resolve_config_path(args.model, args.config)
    config: dict | None = None
    if config_path.exists():
        config = _load_config(config_path)
    elif args.text or args.config:
        # --text needs the phoneme_id_map; an explicit --config must exist.
        raise SystemExit(
            str(missing_config_error(config_path, "not found (use --config)"))
        )

    # --speaker-id before any inference: negative, past int64, or >=
    # num_speakers when the config's num_speakers is > 1 is out-of-range
    # (also in JSONL mode, where a line without speaker_id takes it).
    num_speakers = config_num_speakers(config)
    if args.speaker_id is not None:
        try:
            check_speaker_id(args.speaker_id, num_speakers)
        except ValueError as e:
            raise SystemExit(f"{e} [--speaker-id]") from None

    # Explicit flags > config.json "inference" > 0.4 / 1.0 / 0.5 (Issue #1071),
    # then the contract ranges (docs/spec/inference-input-contract.toml
    # [scales]): a value outside them stops the run before the model loads.
    noise_scale, length_scale, noise_scale_w = resolve_scales(
        config.get("inference") if config else None,
        noise_scale=args.noise_scale,
        length_scale=args.length_scale,
        noise_w=args.noise_scale_w,
    )
    try:
        check_scales(noise_scale, length_scale, noise_scale_w)
    except ValueError as e:
        raise SystemExit(str(e)) from None

    _LOGGER.debug("Loading model from %s", args.model)
    try:
        # A file ONNX Runtime cannot load: piper-plus: model: invalid-onnx.
        model = load_onnx_session(
            lambda: create_session_with_cache(args.model, device=args.device),
            args.model,
        )
    except ValueError as e:
        raise SystemExit(str(e)) from None
    _LOGGER.info(
        "Loaded model from %s (providers: %s)", args.model, model.get_providers()
    )
    # Width of the speaker_embedding input, fixed at load (the rule of PR
    # #1418, docs/spec/inference-input-contract.toml
    # [speaker_embedding.resolution]): the graph's static width, checked
    # against config.json speaker_embedding_dim; a dynamic axis needs that
    # key (dim-unknown otherwise, no 192 / 256 is guessed).
    try:
        spk_emb_dim = resolve_session_speaker_embedding_dim(model, config)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    # A non-float32 audio output only logs a warning here; the synthesis
    # below exits with "piper-plus: output: wrong-dtype".
    warmup_onnx_session(model, speaker_embedding_dim=spk_emb_dim)

    _LOGGER.info(
        "Scales: noise_scale=%s length_scale=%s noise_w=%s",
        noise_scale,
        length_scale,
        noise_scale_w,
    )

    # Check which optional inputs the ONNX model accepts
    input_names = [inp.name for inp in model.get_inputs()]
    has_prosody = "prosody_features" in input_names
    has_sid = "sid" in input_names
    has_spk_emb = "speaker_embedding" in input_names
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
            embedding_dim=spk_emb_dim,
        )
        if resolved_spk_emb is None and (
            args.speaker_audio is not None or args.speaker_embedding is not None
        ):
            # Explicit speaker source was given but resolution failed
            _LOGGER.error("Failed to resolve speaker embedding")
            sys.exit(1)
        if resolved_spk_emb is None:
            # Left as None: the feed gets zeros of the graph width and,
            # when the graph declares it, speaker_embedding_mask=0.
            _LOGGER.warning(
                "Zero-shot model but no speaker embedding provided. "
                "Using zero embedding (output quality will be poor). "
                "Use --speaker-audio, --speaker-embedding, or --speaker-id."
            )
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
        assert config is not None  # checked when the model loaded
        phoneme_id_map = config.get("phoneme_id_map")
        if not phoneme_id_map:
            raise SystemExit(
                f"piper-plus: config: missing-field (phoneme_id_map; {config_path} "
                "has none and --text needs it)"
            )

        # If --hop-size was left at the default, take the config's hop so
        # the durations-based trim has the right sample/frame conversion
        # (issue #356, cross-runtime contract).
        if args.hop_size == DEFAULT_HOP_SIZE:
            args.hop_size = resolve_hop_size(config)

        _LOGGER.info("Loaded phoneme_id_map from %s", config_path)

        # --language through the config's language_id_map, before the G2P
        # (Issues #1399, #1019): a code the map lacks is an error; a model
        # without a map warns once when --language is given and goes on.
        # Without --language (or with --language "", rule 8) the text is
        # read as Japanese, as before.
        if not args.language:
            args.language = None
        language = args.language if args.language is not None else "ja"
        config_language_id_map = config.get("language_id_map") or {}
        requested_language_id: int | None = config_language_id_map.get("ja")
        if args.language is not None:
            try:
                requested_language_id = resolve_language_id(
                    language, config_language_id_map
                )
            except LanguageNotInModelError as e:
                # One line, exit 1 (piper-plus: language_id:
                # unknown-language-code (...)).
                print(f"{e} [--language]", file=sys.stderr)
                sys.exit(1)
        if args.language is not None and not config_language_id_map:
            # Without a map a code no G2P reads stops the run here, before
            # the G2P (it raised a traceback there before B-3).
            try:
                check_text_language_without_map(language)
            except LanguageNotInModelError as e:
                print(f"{e} [--language]", file=sys.stderr)
                sys.exit(1)
            _LOGGER.warning(
                "--language %r: the model config has no language_id_map, so no "
                "language id is selected; the text is read as %r",
                args.language,
                args.language,
            )

        # Load language_id_map (needed for multilingual auto-promotion)
        language_id_map = config_language_id_map if has_lid else {}

        # Convert text to phoneme_ids and prosody_features
        phoneme_ids, prosody_features_data = text_to_phoneme_ids_and_prosody(
            args.text,
            phoneme_id_map,
            language=language,
            language_id_map=language_id_map,
            phoneme_type=parse_phoneme_type(config),
        )
        _LOGGER.info(
            "Converted text to %d phoneme IDs: %s",
            len(phoneme_ids),
            args.text[:50] + "..." if len(args.text) > 50 else args.text,
        )

        # Determine language_id from config
        language_id = 0  # default
        if has_lid:
            if requested_language_id is not None:
                language_id = requested_language_id
            elif "-" in language and config_language_id_map:
                # Multilingual mode: detect dominant language from text
                language_id = _detect_dominant_language(
                    args.text, config_language_id_map
                )
            _LOGGER.info("Using language_id=%d for language=%s", language_id, language)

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
        line_numbers = [1]  # unused: --text errors carry no line
    else:
        # Read from stdin (JSONL mode)
        # The binary stream, so bytes that are not UTF-8 name their line.
        try:
            numbered = list(iter_jsonl_lines(getattr(sys.stdin, "buffer", sys.stdin)))
        except ValueError as e:
            # piper-plus: jsonl: invalid-utf8 / invalid-json / wrong-dtype (...)
            # [JSONL line N]
            raise SystemExit(str(e)) from None
        line_numbers = [n for n, _ in numbered]
        utterances = [utt for _, utt in numbered]
        _resolve_jsonl_languages(utterances, args.model, args.config, line_numbers)

    # Every line is checked before any synthesis, so no output file is
    # written for a run that fails: phoneme_ids (JSON integers);
    # prosody_features, before padding and whether or not the model declares
    # the input (Issue #1086, docs/spec/inference-input-contract.toml);
    # speaker_id / language_id, a JSON integer >= 0, null or absent
    # (docs/spec/onnx-io-signature.toml [runtime_feed.jsonl_ids]), and the
    # speaker_id below the config's num_speakers when that is > 1;
    # speaker_embedding, a flat array of finite numbers whether or not the
    # model declares the input, then the model's width.
    prosody_rows: list[list[list[int]] | None] = []
    line_ids: list[tuple[int | None, int | None]] = []
    line_embeddings: list[np.ndarray | None] = []
    num_symbols = config_num_symbols(config)
    for line_number, utt in zip(line_numbers, utterances, strict=True):
        try:
            parse_jsonl_phoneme_ids(utt, num_symbols)
            prosody_rows.append(parse_jsonl_prosody_features(utt))
            line_speaker_id = parse_jsonl_id(utt, "speaker_id")
            if line_speaker_id is not None:
                check_speaker_id(line_speaker_id, num_speakers)
            line_ids.append((line_speaker_id, parse_jsonl_id(utt, "language_id")))
            line_embeddings.append(parse_jsonl_speaker_embedding(utt))
        except ValueError as e:
            where = "" if args.text else f" [JSONL line {line_number}]"
            raise SystemExit(f"{e}{where}") from None
        if has_spk_emb and line_embeddings[-1] is not None:
            try:
                build_conditioning_feed(
                    model,
                    speaker_embedding=line_embeddings[-1],
                    speaker_embedding_dim=spk_emb_dim,
                )
            except ValueError as e:
                where = "" if args.text else f" [JSONL line {line_number}]"
                raise SystemExit(f"{e}{where}") from None

    for i, utt in enumerate(utterances):
        utt_id = str(i)
        phoneme_ids = utt["phoneme_ids"]
        speaker_id, language_id = line_ids[i]
        # [a1, a2, a3] rows checked above; Strategy A padding inserts None.
        prosody_features_data = prosody_rows[i]

        # Strategy A (padding) + Strategy B (scales) for short inputs.
        plan = prepare_short_text_input(
            phoneme_ids,
            prosody_features_data,
            noise_scale=noise_scale,
            length_scale=length_scale,
            noise_scale_w=noise_scale_w,
        )
        phoneme_ids = plan.phoneme_ids
        prosody_features_data = plan.prosody_features

        text = np.expand_dims(np.array(phoneme_ids, dtype=np.int64), 0)
        text_lengths = np.array([text.shape[1]], dtype=np.int64)
        scales = np.array(
            [plan.noise_scale, plan.length_scale, plan.noise_scale_w],
            dtype=np.float32,
        )

        # Build input dictionary
        inputs = {
            "input": text,
            "input_lengths": text_lengths,
            "scales": scales,
        }

        # Speaker / language conditioning: each input the graph declares,
        # independently (docs/spec/onnx-io-signature.toml [runtime_feed]).
        # Issue #426 compat models declare BOTH sid and speaker_embedding
        # (sid drives emb_g when speaker_embedding_mask=0). The embedding is
        # the per-utterance JSONL one, else the CLI-resolved one, else zeros
        # of the graph width with mask 0.
        spk_emb = None
        if has_spk_emb:
            # The line's embedding (checked above: numbers of the graph width,
            # never fitted to the model) wins; null / absent takes the CLI's.
            utt_spk_emb = line_embeddings[i]
            spk_emb = utt_spk_emb if utt_spk_emb is not None else resolved_spk_emb
        if speaker_id is None:
            speaker_id = args.speaker_id
        try:
            inputs.update(
                build_conditioning_feed(
                    model,
                    speaker_id=speaker_id,
                    language_id=language_id,
                    speaker_embedding=spk_emb,
                    speaker_embedding_dim=spk_emb_dim,
                )
            )
        except ValueError as e:
            raise SystemExit(f"{e} [utterance {i + 1}]") from None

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
        # Outputs by name ("output" / "durations"); a non-float32 audio
        # output raises "piper-plus: output: wrong-dtype".
        # A run that fails inside ONNX Runtime is one "piper-plus:
        # inference: run-failed" line (output-file contract [ort_log]).
        try:
            with ort_run_failures():
                audio, durations = run_and_read_outputs(model, inputs)
        except ErrorLine as e:
            raise SystemExit(e.line) from None
        except ValueError as e:
            raise SystemExit(str(e)) from None
        audio = audio_float_to_int16(audio.squeeze())

        # Strategy A post-trim (durations-based when the model exposes
        # ``durations``, issue #356) or the EOS-region trim (issue #499).
        audio = trim_short_text_output(
            audio,
            durations,
            plan,
            hop_size=args.hop_size,
            sample_rate=args.sample_rate,
        )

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
        _write_output_wav(output_path, args.sample_rate, audio)
        _LOGGER.info("Wrote: %s", output_path)


def _write_output_wav(output_path: Path, sample_rate: int, audio: np.ndarray) -> None:
    """Write one WAV of ``--output-dir`` by the output-file contract.

    The bytes are made in memory, then the path is opened, truncated and
    written (symlink followed, mode and hard links kept, no rename). A path
    that cannot be written is one ``piper-plus: output-dir: <code>
    (<path>...)`` line with exit 1, no traceback
    (docs/spec/output-file-contract.toml).
    """
    buffer = io.BytesIO()
    write_wav(buffer, sample_rate, audio)
    try:
        write_output(output_path, buffer.getvalue(), "output-dir")
    except ErrorLine as e:
        raise SystemExit(e.line) from None


if __name__ == "__main__":
    main()
