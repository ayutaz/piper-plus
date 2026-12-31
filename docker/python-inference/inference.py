#!/usr/bin/env python3
"""
Inference script for piper-plus.
CLI and FastAPI server modes supported.

Server mode exposes:
- Native endpoint: ``GET /synthesize`` for direct piper-plus usage
- OpenAI-compatible endpoints (PR #321): ``POST /v1/audio/speech``,
    ``GET /v1/models``, ``GET /v1/audio/speech/languages`` so existing OpenAI
    clients can drop in unchanged
- ``POST /api/phoneme-timing`` — phoneme timing JSON output (parity with
    ``piper_plus.http_server``; available when the ONNX model exposes a
    ``durations`` output tensor)
- ``GET /health`` for orchestrator health checks

Streaming
---------
``POST /v1/audio/speech`` accepts ``stream=true`` (request body) to receive a
chunked WAV response: a streaming-WAV header (placeholder ``0xFFFFFFFF`` for
RIFF/data sizes) followed by per-sentence PCM frames. ``stream=false`` (the
default) preserves the original behaviour of buffering the full WAV in a
single response — keeps existing OpenAI SDK clients working unchanged.

Uses ``piper_plus_g2p.registry`` for text-to-phoneme conversion (8 languages:
JA/EN/ZH/KO/ES/FR/PT/SV) and ONNX Runtime for inference (CPU, no PyTorch
required).
"""

import argparse
import io
import logging
import math
import os
import re
import struct
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


# isort: split
# pyopenjtalk (under piper_plus_g2p) imports onnxruntime on its own; ort_utils
# imports it first, the way that keeps ONNX Runtime's start-up lines off
# stderr (docs/spec/output-file-contract.toml [ort_log]).
from piper_train.ort_utils import (
    SPEAKER_ID_ERROR_PREFIX,
    build_conditioning_feed,
    check_flag_minimum,
    check_scales,
    check_speaker_id,
    config_num_speakers,
    create_session_with_cache,
    load_config_json,
    load_onnx_session,
    parse_phoneme_type,
    resolve_scales,
    resolve_session_speaker_embedding_dim,
    run_and_read_outputs,
    short_repr,
    warmup_onnx_session,
)


# isort: split
from piper_plus_g2p.base import Phonemizer
from piper_plus_g2p.ssml import SSMLParser, is_ssml_envelope
from piper_train.infer_onnx import (
    EncodedPhonemes,
    LanguageNotInModelError,
    ShortTextPlan,
    check_text_language_without_map,
    encode_text,
    get_text_phonemizer,
    ids_have_bos_eos,
    prepare_short_text_input,
    resolve_hop_size,
    resolve_language_id,
    trim_short_text_output,
)
from piper_train.model_manager import print_model_notice
from piper_train.output_file import (
    ErrorLine,
    carries_stderr,
    exit_quietly_on_closed_stream,
    is_std_stream,
    ort_run_failures,
    silence_diagnostics,
    write_output,
)


# The image installs piper_train + piper_plus_g2p but not the piper_plus
# runtime, so the Dockerfiles copy ``piper_plus/text_splitter.py`` (it has no
# dependencies) next to this file. Outside the image the package is imported.
try:
    from piper_plus.text_splitter import split_sentences
except ImportError:
    from piper_plus_text_splitter import split_sentences


def _check_ssml_input(text: str) -> None:
    """Raise :class:`SSMLInputError` for SSML the parser rejects (size limit)."""
    cleaned = _strip_control_chars(text)
    if not SSMLParser.is_ssml(cleaned):
        return
    try:
        SSMLParser.parse(cleaned)
    except ValueError as exc:
        raise SSMLInputError(str(exc)) from exc


def _strip_control_chars(text: str) -> str:
    """Strip control characters (docs/spec/input-sanitize-contract.toml).

    The phonemizer strips them too, but only per sentence: the streaming
    entry point strips first, so the sentence splitter and the SSML envelope
    check read the text that is spoken (``"\x1c<speak>A. B.</speak>"`` is
    one SSML unit, as in ``PiperVoice``). The image has piper_plus_g2p, whose
    ``Phonemizer._strip_control_chars`` implements the rule and uses no
    instance state.
    """
    return Phonemizer._strip_control_chars(None, text)  # type: ignore[arg-type]


_LOGGER = logging.getLogger(__name__)

# Silence after an SSML document: PiperVoice's default sentence_silence
# (docs/spec/ssml-contract.toml [synthesis]); this server has no
# sentence_silence argument. ``PiperInferenceEngine.ssml_sentence_silence``
# carries it so tests can run the fixture's synthesis_cases.
SSML_SENTENCE_SILENCE = 0.2

# Silence after every sentence of plain text, the last included
# (docs/spec/streaming-api-contract.toml [non_streaming]): PiperVoice's
# default sentence_silence. ``PiperInferenceEngine.sentence_silence`` carries
# it; trunc(sentence_silence * sample_rate) zero samples per sentence.
SENTENCE_SILENCE = 0.2


class SSMLInputError(ValueError):
    """SSML input the server rejects with HTTP 400 (over the size limit)."""


# Used when config.json has no ``audio`` section (all shipped models are
# 22050 Hz; the hop comes from resolve_hop_size).
DEFAULT_SAMPLE_RATE = 22050


def _sanitize_for_log(value: str) -> str:
    # Strip CR/LF from user-controlled values before logging to prevent
    # log forging via line-break injection (CWE-117). Used at the HTTP
    # request boundaries `/synthesize` and `/v1/audio/speech`.
    return value.replace("\r", "").replace("\n", " ")


def _split_sentences(text: str) -> list[str]:
    """Sentence-level split for streaming synthesis, the same as ``PiperVoice``.

    Plain text goes through ``piper_plus.text_splitter.split_sentences`` (no
    copy here: issue #1078), so "3.14", "３．５" and "e.g." stay inside one
    sentence and are read the same as in ``PiperVoice``. SSML is one unit: the
    phonemizer parses it downstream and it must not be torn across chunks.
    SSML here is the SSML envelope of #1080 (``is_ssml_envelope``: leading
    Unicode White_Space, then ``<speak`` followed by White_Space, ``>`` or
    ``/``), the same check as ``PiperVoice``.
    """
    if is_ssml_envelope(text):
        stripped = text.strip()
        return [stripped] if stripped else []
    return split_sentences(text)


# Streaming WAV constants (mirrors piper_plus.http_server).
_WAV_CHANNELS = 1
_WAV_BIT_DEPTH = 16


def _build_streaming_wav_header(
    sample_rate: int,
    channels: int = _WAV_CHANNELS,
    bit_depth: int = _WAV_BIT_DEPTH,
) -> bytes:
    """Build a WAV header with placeholder sizes (``0xFFFFFFFF``).

    Browsers, ``ffmpeg``, and ``soundfile`` accept ``0xFFFFFFFF`` as the
    conventional "unknown length" sentinel for chunked WAV streams.
    Mirrors ``piper_plus.http_server._build_streaming_wav_header``.
    """
    byte_rate = sample_rate * channels * bit_depth // 8
    block_align = channels * bit_depth // 8
    return (
        b"RIFF"
        + struct.pack("<I", 0xFFFFFFFF)
        + b"WAVE"
        + b"fmt "
        + struct.pack("<I", 16)
        + struct.pack("<H", 1)
        + struct.pack("<H", channels)
        + struct.pack("<I", sample_rate)
        + struct.pack("<I", byte_rate)
        + struct.pack("<H", block_align)
        + struct.pack("<H", bit_depth)
        + b"data"
        + struct.pack("<I", 0xFFFFFFFF)
    )


# FastAPI (optional)
try:
    import uvicorn  # noqa: F401

    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False


# PAD / BOS / EOS: the phoneme timing walk advances over them but emits no
# entry (docs/spec/phoneme-timing-contract.toml [calculation.special_ids]).
_TIMING_SPECIAL_IDS = frozenset({0, 1, 2})


def _front_trim_samples(
    n_before: int,
    n_after: int,
    durations: np.ndarray | None,
    plan: ShortTextPlan,
    hop_size: int,
) -> int:
    """Samples the post-trim cut from the START of one sentence's audio.

    ``docs/spec/phoneme-timing-contract.toml`` ``[calculation.post_trim_offset]``:
    only the durations-based trim of padded input cuts the front (BOS and
    the front pads, ``int(sum(d[0 : 1 + front_pad]) * hop)`` in
    ``piper_plus.voice._post_trim_front_samples``); the EOS-region trim and
    the back cut shorten the tail, and the RMS trim runs only without
    durations, where there is no timing.

    The cut is what :func:`trim_short_text_output` removed (``n_before`` ->
    ``n_after`` samples) less its back cut (the back pads and the EOS
    region, ``int(sum(d[-(1 + back_pad) : -1]) * hop) + int(d[-1] * hop)``,
    summed in the model's dtype as the trim sums them), so the timing
    follows the audio this server sends whatever the trim of
    ``piper_train.infer_onnx`` cuts (it kept the BOS at ``front_pad == 0``
    until Issue #1447).
    """
    if not plan.was_padded or durations is None or n_after >= n_before:
        return 0
    d = np.asarray(durations).reshape(-1)
    back_pad = plan.back_pad
    back = int(d[-(1 + back_pad) : -1].sum() * hop_size) if back_pad > 0 else 0
    back += int(max(0.0, float(d[-1])) * hop_size)
    return min(max(0, n_before - n_after - back), n_before)


def _walk_unit_timing(
    durations: np.ndarray,
    phoneme_ids: list[int],
    tokens: list[str],
    frame_time_ms: float,
    offset_ms: float,
) -> list[dict]:
    """One inference's timing entries, shifted by ``offset_ms``.

    ``durations[i]`` is paired with ``phoneme_ids[i]`` / ``tokens[i]`` (the
    IDs the model was fed). Each duration is clamped to 0 (with a warning)
    and then ceil'd to the frames the decoder allocates
    (``[calculation.negative_handling]`` / ``[calculation.frame_quantization]``,
    as ``piper_plus.timing.durations_to_timing``). PAD / BOS / EOS advance
    the cursor and get no entry; on a length mismatch every entry is kept
    (``[calculation.special_ids]``).
    """
    n = min(len(durations), len(tokens))
    skip_special = len(durations) == len(phoneme_ids)
    entries: list[dict] = []
    cursor_ms = 0.0
    for i in range(n):
        dur = float(durations[i])
        if dur < 0:
            _LOGGER.warning(
                "negative phoneme duration clamped to 0: index=%d, phoneme=%r, "
                "value=%s",
                i,
                tokens[i],
                dur,
            )
        # Clamp first, then ceil: ceil(-2.0) is -2 (order = "clamp_then_ceil").
        duration_ms = math.ceil(max(dur, 0.0)) * frame_time_ms
        start_ms = cursor_ms
        end_ms = cursor_ms + duration_ms
        cursor_ms = end_ms
        if skip_special and phoneme_ids[i] in _TIMING_SPECIAL_IDS:
            continue
        entries.append(
            {
                "phoneme": tokens[i],
                "start_ms": start_ms + offset_ms,
                "end_ms": end_ms + offset_ms,
                "duration_ms": duration_ms,
            }
        )
    return entries


def _encode(
    text: str,
    phoneme_id_map: dict[str, list[int]],
    language: str,
    language_id_map: dict[str, int] | None,
    phoneme_type: str | None,
) -> EncodedPhonemes:
    """Text to the IDs the model was trained on (issue #1078).

    The same encoder as ``piper_train.infer_onnx`` (``BOS ... EOS`` with a
    PAD between the IDs, or ``BOS, id..., EOS`` for openjtalk models), so
    the short-text padding and trims of ``synthesize`` apply.
    """
    # openjtalk: the Japanese G2P for any language (phonemizer_language).
    # get_text_phonemizer also reads a combination with a pt dialect code
    # (ja-pt-PT) with that dialect (Issue #1399 rule 9).
    phonemizer = get_text_phonemizer(language, language_id_map, phoneme_type)
    return encode_text(
        text,
        phoneme_id_map,
        phonemizer,
        language=language,
        language_id_map=language_id_map,
        phoneme_type=phoneme_type,
    )


def text_to_phoneme_ids_and_prosody(
    text: str,
    phoneme_id_map: dict[str, list[int]],
    language: str = "ja",
    language_id_map: dict[str, int] | None = None,
    phoneme_type: str | None = None,
) -> tuple[list[int], list[dict | None]]:
    """Convert text to phoneme IDs (training layout) and prosody features."""
    encoded = _encode(text, phoneme_id_map, language, language_id_map, phoneme_type)
    return encoded.phoneme_ids, encoded.prosody_features


def audio_float_to_int16(
    audio: np.ndarray, max_wav_value: float = 32767.0
) -> np.ndarray:
    """Normalize audio and convert to int16 range.

    Empty input returns an empty array, as every runtime does
    (``tests/fixtures/int16_conversion/cases.json`` ``empty``); numpy's
    ``max`` has no value for it, so an empty model output answered 500.
    """
    if np.size(audio) == 0:
        return np.array([], dtype=np.int16)
    audio_norm = audio * (max_wav_value / max(0.01, np.max(np.abs(audio))))
    audio_norm = np.clip(audio_norm, -max_wav_value, max_wav_value)
    return audio_norm.astype("int16")


class PiperInferenceEngine:
    """Wraps ONNX model loading and synthesis."""

    def __init__(
        self,
        model_path: str,
        config_path: str,
        sample_rate: int | None = None,
        device: str = "auto",
        *,
        config: dict | None = None,
    ):
        # config.json, read before the model is used: a file that is not
        # there, cannot be read or is not a JSON object raises ValueError
        # "piper-plus: config: missing / unreadable / invalid-json (<path>:
        # ...)" (docs/spec/inference-input-contract.toml [config_file]).
        # ``config`` is the dict the CLI already read from config_path.
        if config is None:
            config = load_config_json(config_path)
        phoneme_id_map = config.get("phoneme_id_map")
        if not phoneme_id_map:
            # The server and the CLI read text: no IDs without the map.
            raise ValueError(
                f"piper-plus: config: missing-field (phoneme_id_map; {config_path} "
                "has none and text input needs it)"
            )
        self.phoneme_id_map = phoneme_id_map
        # Bounds a speaker id when > 1 (docs/spec/inference-input-contract.toml
        # [speaker_id]); 1 or absent sets no bound.
        self.num_speakers: int | None = config_num_speakers(config)
        # Selects the ID layout (openjtalk: no PAD between the IDs). An
        # unsupported value (espeak, text, ...) fails the load (Issue #1082).
        self.phoneme_type: str = parse_phoneme_type(config)
        # Scales a request does not give come from here (Issue #1071).
        self.inference: dict | None = config.get("inference")

        # The model's own audio settings (issue #1078). ``sample_rate`` is an
        # explicit override; otherwise the WAV header and the phoneme timing
        # use the rate the model was trained at. load_config_json has
        # checked the types ([config_file.wrong_dtype] of
        # docs/spec/inference-input-contract.toml): ``audio`` is an object
        # and ``sample_rate`` an integer of at least 1, or either is absent
        # or null, which is the same as absent (DEFAULT_SAMPLE_RATE).
        audio_config = config.get("audio") or {}
        configured_rate = audio_config.get("sample_rate")
        if sample_rate is None:
            sample_rate = (
                DEFAULT_SAMPLE_RATE if configured_rate is None else configured_rate
            )
        self.sample_rate: int = int(sample_rate)
        # Frame hop used to convert durations to milliseconds. config.json
        # names it ``hop_size`` like every other runtime
        # (``docs/spec/phoneme-timing-contract.toml``).
        self.hop_size: int = resolve_hop_size(config)

        # Load ONNX model with optimized session options + cache. A file ONNX
        # Runtime cannot load raises "piper-plus: model: invalid-onnx".
        self.model = load_onnx_session(
            lambda: create_session_with_cache(model_path, device=device), model_path
        )
        # Width of speaker_embedding, fixed at load (the rule of PR #1418,
        # docs/spec/inference-input-contract.toml
        # [speaker_embedding.resolution]): the graph's static axis, checked
        # against config.json speaker_embedding_dim; a dynamic axis needs
        # that key (no 192 / 256 is guessed). Raises ValueError
        # "piper-plus: speaker_embedding: dim-unknown / config-dim-mismatch /
        # invalid-config-dim".
        self.speaker_emb_dim: int | None = resolve_session_speaker_embedding_dim(
            self.model, config
        )
        warmup_onnx_session(self.model, speaker_embedding_dim=self.speaker_emb_dim)

        active_providers = self.model.get_providers()
        _LOGGER.info("ONNX Runtime providers: %s", active_providers)

        input_names = [inp.name for inp in self.model.get_inputs()]
        self.has_prosody = "prosody_features" in input_names
        self.has_sid = "sid" in input_names
        self.has_lid = "lid" in input_names
        # speaker_embedding_mask is optional: the current zero-shot exports
        # declare speaker_embedding without it, the v1.12 voice-cloning and
        # Issue #426 exports declare both. Each is fed only when declared
        # (docs/spec/onnx-io-signature.toml [runtime_feed]).
        self.has_speaker_embedding = "speaker_embedding" in input_names
        # A null map is no map ([config_file.wrong_dtype]).
        self.language_id_map = config.get("language_id_map") or {}
        # A model without a language_id_map warns once that a requested
        # language cannot select a language id (Issue #1019).
        self._warned_no_language_map = False

        # Detect whether the ONNX graph exposes a ``durations`` output tensor.
        # MB-iSTFT-VITS2 exports emit it by default (PR #320); older HiFi-GAN
        # exports do not. Required for /api/phoneme-timing — when absent the
        # endpoint returns 400 instead of synthesizing pointlessly.
        output_names = [o.name for o in self.model.get_outputs()]
        self.has_durations: bool = "durations" in output_names

        _LOGGER.info(
            "Model loaded: %s (prosody=%s, sid=%s, lid=%s, speaker_embedding=%s, durations=%s)",
            model_path,
            self.has_prosody,
            self.has_sid,
            self.has_lid,
            f"dim={self.speaker_emb_dim}" if self.has_speaker_embedding else False,
            self.has_durations,
        )

    def resolve_scales(
        self,
        noise_scale: float | None = None,
        length_scale: float | None = None,
        noise_scale_w: float | None = None,
    ) -> tuple[float, float, float]:
        """Given values > config.json ``inference`` > 0.4 / 1.0 / 0.5 (Issue #1071)."""
        return resolve_scales(
            self.inference,
            noise_scale=noise_scale,
            length_scale=length_scale,
            noise_w=noise_scale_w,
        )

    def validate_speaker_id(self, speaker_id) -> int:
        """``speaker_id`` as an int, refused before any run.

        docs/spec/inference-input-contract.toml [speaker_id]: not an integer
        (a bool, a string, a float) raises ``ValueError`` "piper-plus:
        speaker_id: wrong-dtype"; a negative id, one past int64, or one >=
        config.json ``num_speakers`` when that is > 1 (also on a graph
        without sid) "piper-plus: speaker_id: out-of-range". onnxruntime's
        Gather would read a negative id from the end of the speaker table.
        """
        return check_speaker_id(speaker_id, self.num_speakers)

    def check_request(
        self,
        speaker_id,
        noise_scale: float | None = None,
        length_scale: float | None = None,
        noise_scale_w: float | None = None,
    ) -> int:
        """The speaker id and the scales of one call, before anything runs.

        The scales the call gives, filled from config.json, must be in the
        [scales] ranges of docs/spec/inference-input-contract.toml ("piper-plus:
        scales: <code>"; NaN and infinities are out of range). Values derived
        later (an SSML rate, Strategy B) are not checked again. Returns the
        speaker id as an int.
        """
        speaker_id = self.validate_speaker_id(speaker_id)
        check_scales(*self.resolve_scales(noise_scale, length_scale, noise_scale_w))
        return speaker_id

    def _build_inputs(
        self,
        phoneme_ids: list[int],
        prosody_features_data: list[dict | None],
        language_id: int,
        speaker_id: int,
        noise_scale: float,
        length_scale: float,
        noise_scale_w: float,
    ) -> dict[str, np.ndarray]:
        """Pack ORT input feed dict. Extracted so both ``synthesize`` and the
        timing path share the exact same input contract (single source of truth
        for the PR #320 ``speaker_embedding`` fallback rules)."""
        text_input = np.expand_dims(np.array(phoneme_ids, dtype=np.int64), 0)
        text_lengths = np.array([text_input.shape[1]], dtype=np.int64)
        scales = np.array([noise_scale, length_scale, noise_scale_w], dtype=np.float32)

        inputs: dict[str, np.ndarray] = {
            "input": text_input,
            "input_lengths": text_lengths,
            "scales": scales,
        }

        if self.has_prosody:
            if prosody_features_data:
                prosody_array = []
                for pf in prosody_features_data:
                    if pf is None:
                        prosody_array.append([0, 0, 0])
                    else:
                        prosody_array.append([pf["a1"], pf["a2"], pf["a3"]])
                prosody_np = np.expand_dims(np.array(prosody_array, dtype=np.int64), 0)
            else:
                prosody_np = np.zeros((1, text_input.shape[1], 3), dtype=np.int64)
            inputs["prosody_features"] = prosody_np

        # sid / lid whenever the graph declares them; the HTTP API takes no
        # embedding, so speaker_embedding is zeros of the width resolved at
        # load and speaker_embedding_mask (only when declared) is 0, which
        # routes the Issue #426 models to emb_g(sid) (`vits/models.py`,
        # `use_se = mask >= 1`). docs/spec/onnx-io-signature.toml [runtime_feed].
        inputs.update(
            build_conditioning_feed(
                self.model,
                speaker_id=speaker_id,
                language_id=language_id,
                speaker_embedding_dim=self.speaker_emb_dim,
            )
        )

        return inputs

    ssml_sentence_silence: float = SSML_SENTENCE_SILENCE
    sentence_silence: float = SENTENCE_SILENCE

    def language_id(self, language: str | None) -> int:
        """The ``lid`` for a requested language code (Issues #1399, #1019).

        ``None`` or ``""`` (no language requested, Issue #1019 rule 8) reads
        the text as Japanese with the id of ``ja`` (0 when the map has
        none), as before. The five Portuguese codes of
        ``docs/spec/pt-dialect-contract.toml`` use the id of ``pt``; a
        multilingual combination whose languages are all in the map
        (``ja-en``, ``ja-pt-PT``) gets 0; one with a language the map lacks,
        or any other code the model's ``language_id_map`` lacks, raises
        :class:`LanguageNotInModelError` naming the available codes. A model
        with no ``language_id_map`` warns once and gets 0, unless no G2P
        reads the code (``xx``): that raises
        :class:`LanguageNotInModelError` too.
        """
        if not language:
            # No language, or "" (Issue #1019 rule 8).
            return int(self.language_id_map.get("ja", 0))
        language_id = resolve_language_id(language, self.language_id_map)
        if not self.language_id_map:
            # docs/spec/cli-flag-contract.toml [language_resolution]
            # no_map_unknown_text_code: the text still needs a G2P for the
            # code (raises unknown-language-code for one no G2P reads).
            check_text_language_without_map(language)
        if not self.language_id_map and not self._warned_no_language_map:
            self._warned_no_language_map = True
            _LOGGER.warning(
                "language %r: the model config has no language_id_map, so no "
                "language id is selected; the text is read as %r",
                _sanitize_for_log(language),
                _sanitize_for_log(language),
            )
        return 0 if language_id is None else language_id

    def synthesize(
        self,
        text: str,
        language: str | None = None,
        speaker_id: int = 0,
        noise_scale: float | None = None,
        length_scale: float | None = None,
        noise_scale_w: float | None = None,
    ) -> np.ndarray:
        """Synthesize text (plain or SSML) to an int16 audio array.

        Control characters are stripped first. SSML (``SSMLParser.is_ssml``)
        is rendered by :meth:`_synthesize_ssml` as one unit. Plain text is
        split into sentences (``_split_sentences``, text-splitter contract)
        and each sentence is synthesized once by :meth:`_synthesize_plain`
        (its own Strategy A / B and trims), followed by
        ``trunc(sentence_silence * sample_rate)`` zero samples, the last
        sentence included (``docs/spec/streaming-api-contract.toml``
        ``[non_streaming]``, Issue #1503). Raises :class:`SSMLInputError` for
        SSML over the size limit. The speaker id, the scales and the language
        are checked first (:meth:`check_request`, :meth:`language_id`).
        """
        speaker_id = self.check_request(
            speaker_id, noise_scale, length_scale, noise_scale_w
        )
        if language:
            # An unknown code fails on SSML too, even one with no text to
            # read (Issue #1399), as on plain text.
            self.language_id(language)
        text = _strip_control_chars(text)
        kwargs = {
            "language": language,
            "speaker_id": speaker_id,
            "noise_scale": noise_scale,
            "length_scale": length_scale,
            "noise_scale_w": noise_scale_w,
        }
        if SSMLParser.is_ssml(text):
            return self._synthesize_ssml(text, **kwargs)
        silence = np.zeros(
            int(self.sentence_silence * self.sample_rate), dtype=np.int16
        )
        parts: list[np.ndarray] = []
        for sentence in _split_sentences(text):
            parts.append(
                np.asarray(self._synthesize_plain(sentence, **kwargs), dtype=np.int16)
            )
            parts.append(silence)
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)

    def _synthesize_ssml(
        self,
        text: str,
        *,
        length_scale: float | None = None,
        **kwargs,
    ) -> np.ndarray:
        """Render SSML by the rules of ``PiperVoice._render_ssml`` (#1080).

        ``docs/spec/ssml-contract.toml`` ``[synthesis]``: the document is
        parsed by ``piper_plus_g2p.ssml.SSMLParser``; each segment's text is
        synthesized at ``length_scale * rate`` (no per-segment Strategy C), a
        ``<break>`` adds ``round(sample_rate * ms / 1000)`` zero samples
        (half to even), and when anything was output
        ``round(ssml_sentence_silence * sample_rate)`` zero samples end the
        document. A ``length_scale`` left ``None`` is config.json's
        ``inference`` value (#1071), resolved before the rate multiplies it.
        """
        try:
            segments = SSMLParser.parse(text)
        except ValueError as exc:
            raise SSMLInputError(str(exc)) from exc
        _, length_scale, _ = self.resolve_scales(length_scale=length_scale)
        parts: list[np.ndarray] = []
        for segment in segments:
            if segment.text:
                parts.append(
                    np.asarray(
                        self._synthesize_plain(
                            segment.text,
                            length_scale=length_scale * segment.rate,
                            short_text=False,
                            **kwargs,
                        ),
                        dtype=np.int16,
                    )
                )
            if segment.break_ms > 0:
                parts.append(
                    np.zeros(
                        round(self.sample_rate * segment.break_ms / 1000),
                        dtype=np.int16,
                    )
                )
        if parts and self.ssml_sentence_silence > 0:
            parts.append(
                np.zeros(
                    round(self.ssml_sentence_silence * self.sample_rate),
                    dtype=np.int16,
                )
            )
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)

    def _synthesize_plain(
        self,
        text: str,
        language: str | None = None,
        speaker_id: int = 0,
        noise_scale: float | None = None,
        length_scale: float | None = None,
        noise_scale_w: float | None = None,
        short_text: bool = True,
    ) -> np.ndarray:
        """Synthesize plain text (one utterance) to an int16 audio array.

        ``short_text=False`` feeds the IDs and scales unchanged, for SSML
        segments (``[synthesis] short_text_padding_per_segment = false``).

        Applies the short-text steps of ``PiperVoice``
        (``docs/spec/short-text-contract.toml``, issue #1078): Strategy B
        always, Strategy A and the post-trims when the IDs are bracketed by
        BOS/EOS (see ``piper_train.infer_onnx.ids_have_bos_eos``), which the
        training layout always is. A scale left ``None`` comes from
        config.json's ``inference`` section, else 0.4 / 1.0 / 0.5.

        ``language`` is a language code (see :meth:`language_id`); ``None``
        reads the text as Japanese.
        """
        noise_scale, length_scale, noise_scale_w = self.resolve_scales(
            noise_scale, length_scale, noise_scale_w
        )
        language_id = self.language_id(language)
        phoneme_ids, prosody_features_data = text_to_phoneme_ids_and_prosody(
            text,
            self.phoneme_id_map,
            language=language or "ja",
            language_id_map=self.language_id_map,
            phoneme_type=self.phoneme_type,
        )
        if not short_text:
            if not phoneme_ids:
                # An SSML segment no ID can be made for (punctuation only, as
                # in <speak>Hello<break/>.</speak>) adds no audio; its break
                # and the document silence stay. PiperVoice._render_ssml never
                # fails on such a segment.
                return np.zeros(0, dtype=np.int16)
            return self._run_model(
                phoneme_ids,
                prosody_features_data,
                language_id,
                speaker_id,
                noise_scale,
                length_scale,
                noise_scale_w,
            )
        start = time.perf_counter()
        audio, _durations, _plan, _front_trim = self._run_short_text(
            phoneme_ids,
            prosody_features_data,
            language_id,
            speaker_id,
            noise_scale,
            length_scale,
            noise_scale_w,
        )
        elapsed = time.perf_counter() - start

        duration_sec = len(audio) / self.sample_rate
        rtf = elapsed / duration_sec if duration_sec > 0 else 0.0
        _LOGGER.info(
            "Synthesized %.2fs audio in %.2fs (RTF=%.2f)", duration_sec, elapsed, rtf
        )

        return audio

    def _run_short_text(
        self,
        phoneme_ids: list[int],
        prosody_features,
        language_id: int,
        speaker_id: int,
        noise_scale: float,
        length_scale: float,
        noise_scale_w: float,
    ):
        """One sentence's inference with Strategy A / B and the post-trims.

        Returns ``(int16 audio, durations or None, ShortTextPlan,
        front_trim_samples)``: the audio as :meth:`synthesize` emits it for
        the sentence, the durations of the IDs actually fed
        (``plan.phoneme_ids``), and the samples the post-trim cut from the
        start of the model's audio (:func:`_front_trim_samples`).
        """
        plan = prepare_short_text_input(
            phoneme_ids,
            prosody_features,
            noise_scale=noise_scale,
            length_scale=length_scale,
            noise_scale_w=noise_scale_w,
            has_bos_eos=ids_have_bos_eos(phoneme_ids, self.phoneme_id_map),
        )
        inputs = self._build_inputs(
            plan.phoneme_ids,
            plan.prosody_features,
            language_id,
            speaker_id,
            plan.noise_scale,
            plan.length_scale,
            plan.noise_scale_w,
        )
        # Outputs by name; a non-float32 audio output raises
        # "piper-plus: output: wrong-dtype".
        audio, durations = run_and_read_outputs(self.model, inputs)
        audio = audio_float_to_int16(audio.squeeze())
        model_samples = len(audio)
        audio = trim_short_text_output(
            audio,
            durations,
            plan,
            hop_size=self.hop_size,
            sample_rate=self.sample_rate,
        )
        front_trim = _front_trim_samples(
            model_samples, len(audio), durations, plan, self.hop_size
        )
        return audio, durations, plan, front_trim

    def _run_model(
        self,
        phoneme_ids: list[int],
        prosody_features,
        language_id: int,
        speaker_id: int,
        noise_scale: float,
        length_scale: float,
        noise_scale_w: float,
    ) -> np.ndarray:
        """One inference with the IDs and scales as given (no short-text steps)."""
        inputs = self._build_inputs(
            phoneme_ids,
            prosody_features,
            language_id,
            speaker_id,
            noise_scale,
            length_scale,
            noise_scale_w,
        )
        # Outputs by name, with the checks of the plain path: no "output"
        # raises "piper-plus: output: missing", a non-float32 one
        # "piper-plus: output: wrong-dtype"; a non-float32 durations output
        # logs "piper-plus: durations: wrong-dtype" (no trim reads it here).
        audio, _durations = run_and_read_outputs(self.model, inputs)
        return audio_float_to_int16(audio.squeeze())

    def synthesize_with_timing(
        self,
        text: str,
        language: str | None = None,
        speaker_id: int = 0,
        noise_scale: float | None = None,
        length_scale: float | None = None,
        noise_scale_w: float | None = None,
    ) -> dict | None:
        """Synthesize and return phoneme timing metadata.

        Returns ``None`` when the model has no ``durations`` output (so the
        caller can map that to HTTP 400). The returned dict matches the
        cross-runtime ``TimingResult`` shape: ``{phonemes, total_duration_ms,
        sample_rate}`` with millisecond timestamps computed from
        ``hop_length / sample_rate * 1000``.

        Plain text is read sentence by sentence as :meth:`synthesize` reads
        it (the same split, Strategy A / B and trims, Issue #1503). Each
        sentence's entries are shifted by the samples emitted before it: the
        earlier sentences' audio plus ``trunc(sentence_silence *
        sample_rate)`` after each (``docs/spec/phoneme-timing-contract.toml``
        ``[concatenation]``), as ``PiperVoice.synthesize_with_timing`` does.
        Inside one sentence the walk runs over the IDs fed (a padded
        sentence's PAD / BOS / EOS advance the cursor and get no entry),
        counts ``ceil(max(d, 0))`` frames per ID
        (``[calculation.frame_quantization]``), and moves back by the samples
        the sentence's trim cut from its start
        (``[calculation.post_trim_offset]``, :func:`_front_trim_samples`).
        SSML is one unit read as before (no trim). ``total_duration_ms`` is
        the length of the audio :meth:`synthesize` sends for plain text: every
        sentence and the silence after each, the last included
        (``[calculation.total_duration_ms]``).

        The request is checked first, as in :meth:`synthesize`: an invalid
        speaker id, scale or language raises ``ValueError`` even for a model
        without durations.
        """
        speaker_id = self.check_request(
            speaker_id, noise_scale, length_scale, noise_scale_w
        )
        language_id = self.language_id(language)
        if not self.has_durations:
            return None
        noise_scale, length_scale, noise_scale_w = self.resolve_scales(
            noise_scale, length_scale, noise_scale_w
        )
        text = _strip_control_chars(text)
        is_ssml = bool(SSMLParser.is_ssml(text))
        units = [text] if is_ssml else _split_sentences(text)
        frame_time_ms = (self.hop_size / self.sample_rate) * 1000.0
        silence_samples = int(self.sentence_silence * self.sample_rate)

        phonemes_out: list[dict] = []
        emitted_samples = 0
        for unit in units:
            encoded = _encode(
                unit,
                self.phoneme_id_map,
                language or "ja",
                self.language_id_map,
                self.phoneme_type,
            )
            phoneme_ids = list(encoded.phoneme_ids)
            token_for_id = list(encoded.id_tokens)
            if is_ssml:
                # SSML: one unit, the IDs and scales as given (as before).
                inputs = self._build_inputs(
                    phoneme_ids,
                    encoded.prosody_features,
                    language_id,
                    speaker_id,
                    noise_scale,
                    length_scale,
                    noise_scale_w,
                )
                # Outputs by name, with the same checks as synthesize(): no
                # "output" raises "piper-plus: output: missing", a non-float32
                # audio output "piper-plus: output: wrong-dtype". A
                # non-float32 durations output comes back as None with a
                # "piper-plus: durations: wrong-dtype" warning and is treated
                # like a graph without durations (400).
                audio, durations = run_and_read_outputs(self.model, inputs)
                unit_samples = len(np.asarray(audio).reshape(-1))
                front_trim = 0
            else:
                audio, durations, plan, front_trim = self._run_short_text(
                    phoneme_ids,
                    encoded.prosody_features,
                    language_id,
                    speaker_id,
                    noise_scale,
                    length_scale,
                    noise_scale_w,
                )
                unit_samples = len(audio)
                if plan.was_padded:
                    # The IDs fed: [BOS, PAD x front, body, PAD x back, EOS].
                    token_for_id = (
                        token_for_id[:1]
                        + ["_"] * plan.front_pad
                        + token_for_id[1:-1]
                        + ["_"] * plan.back_pad
                        + token_for_id[-1:]
                    )
                phoneme_ids = list(plan.phoneme_ids)
            if durations is None:
                return None
            durations = durations.reshape(-1)

            # The walk starts at the model's first sample; the trim cut
            # front_trim samples from there ([calculation.post_trim_offset]).
            # If durations length disagrees with phoneme_ids (unusual but
            # possible with non-conventional exports), the shorter length is
            # walked and every entry is kept.
            unit_offset_ms = (emitted_samples - front_trim) / self.sample_rate * 1000.0
            phonemes_out.extend(
                _walk_unit_timing(
                    durations, phoneme_ids, token_for_id, frame_time_ms, unit_offset_ms
                )
            )
            emitted_samples += unit_samples + silence_samples

        return {
            "phonemes": phonemes_out,
            # The audio the caller gets, not the cursor
            # ([calculation.total_duration_ms]).
            "total_duration_ms": emitted_samples / self.sample_rate * 1000.0,
            "sample_rate": self.sample_rate,
        }

    def synthesize_stream_pcm(
        self,
        text: str,
        language: str | None = None,
        speaker_id: int = 0,
        noise_scale: float | None = None,
        length_scale: float | None = None,
        noise_scale_w: float | None = None,
    ) -> Iterator[bytes]:
        """Yield raw PCM (int16, little-endian) per sentence.

        Splits *text* via ``_split_sentences`` and runs one ONNX inference per
        sentence, emitting PCM bytes immediately. The caller prepends a WAV
        header so the wire format is ``header + concat(pcm_chunks)``. Each
        plain-text chunk is :meth:`synthesize` of its sentence, so it ends
        with the sentence silence and the chunks joined are the
        non-streaming audio (as ``PiperVoice.synthesize_stream_raw``).

        SSML is treated as a single chunk (the phonemizer parses it
        end-to-end), so callers that pass ``<speak>...</speak>`` still get a
        valid response, just not a low-latency one. Control characters are
        stripped before splitting (``_strip_control_chars``). Each sentence
        goes through :meth:`synthesize`, which checks the speaker id and the
        scales before it runs, so an invalid request fails on the first
        chunk (the HTTP handler takes it before it sends the header).
        """
        if language:
            # An unknown code fails before the first chunk is sent.
            self.language_id(language)
        sentences = _split_sentences(_strip_control_chars(text))
        if not sentences:
            return
        for sentence in sentences:
            audio = self.synthesize(
                sentence,
                language=language,
                speaker_id=speaker_id,
                noise_scale=noise_scale,
                length_scale=length_scale,
                noise_scale_w=noise_scale_w,
            )
            # int16 little-endian — matches WAV PCM format declared by the
            # header. ``.tobytes()`` is contiguous in C order, which is LE on
            # all platforms we ship to (x86_64 / arm64).
            yield audio.astype("<i2", copy=False).tobytes()


def _language_arg(value: str) -> str | None:
    """``--language``: ``""`` is no language (Issue #1019 rule 8)."""
    return value or None


def _check_cli_language(
    language: str | None, language_codes: list[str], config: dict
) -> None:
    """``--language`` before the model loads: a code this CLI does not read,
    or one the model's ``language_id_map`` lacks, is one line
    ``piper-plus: language_id: unknown-language-code (...) [--language]``
    and exit 1 (docs/spec/inference-input-contract.toml
    [language_id.error_codes]). A model without a map takes any of the
    codes (it warns when it synthesizes)."""
    if language is None:
        return
    if language not in language_codes:
        raise SystemExit(
            "piper-plus: language_id: unknown-language-code "
            f"({language!r} is not a language this CLI reads; choices: "
            f"{', '.join(language_codes)}) [--language]"
        )
    language_id_map = config.get("language_id_map")
    try:
        resolve_language_id(
            language, language_id_map if isinstance(language_id_map, dict) else {}
        )
    except LanguageNotInModelError as e:
        raise SystemExit(f"{e} [--language]") from None


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="piper-plus Inference")
    parser.add_argument(
        "--model", help="Path to ONNX model (required for CLI/server mode)"
    )
    parser.add_argument("--config", help="Path to config.json (default: next to model)")
    parser.add_argument("--text", help="Text to synthesize")
    parser.add_argument("--output", default="output.wav", help="Output WAV path")
    parser.add_argument("--speaker-id", type=int, default=0, help="Speaker ID")
    language_arg = parser.add_argument(
        "--language",
        default=None,
        # The 6 languages of the 6lang model, plus the pt dialect codes of
        # docs/spec/pt-dialect-contract.toml [language_codes].
        # scripts/check_language_parity.py compares the primary subtags with
        # the WebUI and the API test.
        choices=[
            "ja",
            "en",
            "zh",
            "es",
            "fr",
            "pt",
            "pt-BR",
            "pt-br",
            "pt-PT",
            "pt-pt",
            # --language "" is no --language (Issue #1019 rule 8): type
            # turns it into None. Not a language code, so not a string here
            # (scripts/check_language_parity.py reads the strings).
            None,
        ],
        type=_language_arg,
        metavar="{ja,en,zh,es,fr,pt,pt-BR,pt-br,pt-PT,pt-pt}",
        help="Language code of the text: a code of the model's "
        "language_id_map (pt / pt-BR / pt-br read Brazilian and pt-PT / pt-pt "
        "European Portuguese, all with the pt language id). It is an error if "
        "the model has no such language; a model without a language_id_map "
        "warns and goes on (default: ja)",
    )
    # A code outside these choices is a language error of the input, one line
    # "piper-plus: language_id: unknown-language-code" with exit 1
    # (docs/spec/cli-flag-contract.toml [language_resolution], B-2 D8 / D9),
    # not argparse's usage text with exit 2: the list stays for the help and
    # scripts/check_language_parity.py, and main() checks it.
    language_codes = [code for code in language_arg.choices if code is not None]
    language_arg.choices = None
    # No argparse default: an omitted flag takes config.json's ``inference``
    # section, then 0.4 / 1.0 / 0.5 (Issue #1071).
    parser.add_argument(
        "--noise-scale",
        type=float,
        default=None,
        help="Noise scale (default: config.json inference.noise_scale, else 0.4)",
    )
    parser.add_argument(
        "--length-scale",
        type=float,
        default=None,
        help="Length scale (default: config.json inference.length_scale, else 1.0)",
    )
    parser.add_argument(
        "--noise-w",
        type=float,
        default=None,
        help="Noise width (default: config.json inference.noise_w, else 0.5)",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=None,
        help="Override the output sample rate (default: audio.sample_rate in "
        "config.json, else 22050)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "gpu"],
        help="Device for inference (default: auto)",
    )
    parser.add_argument("--server", action="store_true", help="Run as FastAPI server")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    parser.add_argument(
        "--webui",
        action="store_true",
        help="Run Gradio WebUI (also enabled by PIPER_PLUS_WEBUI=1 env var)",
    )
    parser.add_argument(
        "--model-dir",
        default="/app/models",
        help="Directory containing ONNX models (WebUI mode)",
    )
    parser.add_argument(
        "--output-dir",
        default="/app/output",
        help="Directory for output files (WebUI mode)",
    )
    parser.add_argument(
        "--webui-port", type=int, default=7860, help="Gradio WebUI port"
    )
    args = parser.parse_args()

    # Check for WebUI mode (flag or env var)
    webui_mode = args.webui or os.environ.get("PIPER_PLUS_WEBUI", "").strip() in (
        "1",
        "true",
    )
    if webui_mode:
        _run_webui(args)
        return

    # Each error of the input, the model or its config below is one
    # "piper-plus: <field>: <code> (...)" line on stderr and exit 1, before
    # the model loads (docs/spec/onnx-io-signature.toml [runtime_feed.cli]).
    # --model is required for CLI and server modes.
    if not args.model:
        raise SystemExit(
            "piper-plus: model: missing (--model is required for CLI and server modes)"
        )
    if not os.path.exists(args.model):
        raise SystemExit(f"piper-plus: model: missing ({args.model}: no such file)")
    if args.sample_rate is not None:
        try:
            check_flag_minimum("--sample-rate", args.sample_rate, 1)
        except ValueError as e:
            raise SystemExit(str(e)) from None

    # Resolve config path: {model}.json -> {dir}/config.json
    if args.config:
        config_path = args.config
    else:
        candidate = Path(f"{args.model}.json")
        if candidate.exists():
            config_path = str(candidate)
        else:
            config_path = str(Path(args.model).parent / "config.json")

    # When --output names stderr (CLI mode), stderr carries the WAV and
    # nothing else but the error line of a failed run: no log, no warning,
    # no model usage notice (docs/spec/output-file-contract.toml
    # [std_device] nothing_else_on_that_stream). Decided from the start-up
    # flags, as the Go and Rust CLIs do.
    diag = sys.stderr
    if not args.server and carries_stderr(args.output):
        diag = silence_diagnostics()

    # Usage notice for models with terms (docs/reference/model-resolution.md §9)
    print_model_notice(args.model, stream=diag)

    # config.json that is missing, unreadable or not a JSON object
    # (docs/spec/inference-input-contract.toml [config_file]).
    try:
        config = load_config_json(config_path)
    except ValueError as e:
        raise SystemExit(str(e)) from None

    if not args.server:
        # The request of the CLI, checked against the config before the
        # model loads: the speaker id ([speaker_id]: negative, or >=
        # num_speakers when that is > 1), the language and the scales.
        try:
            check_speaker_id(args.speaker_id, config_num_speakers(config))
        except ValueError as e:
            raise SystemExit(f"{e} [--speaker-id]") from None
        _check_cli_language(args.language, language_codes, config)
        try:
            check_scales(
                *resolve_scales(
                    config.get("inference"),
                    noise_scale=args.noise_scale,
                    length_scale=args.length_scale,
                    noise_w=args.noise_w,
                )
            )
        except ValueError as e:
            raise SystemExit(str(e)) from None

    # A model that cannot be loaded as given (not an ONNX file, a config
    # without phoneme_id_map, the speaker_embedding width,
    # docs/spec/inference-input-contract.toml [speaker_embedding.resolution])
    # is one "piper-plus: ..." line on stderr and exit 1, in CLI and server
    # mode alike.
    try:
        engine = PiperInferenceEngine(
            args.model,
            config_path,
            sample_rate=args.sample_rate,
            device=args.device,
            config=config,
        )
    except ValueError as e:
        if str(e).startswith("piper-plus: "):
            raise SystemExit(str(e)) from None
        raise

    if args.server:
        if not FASTAPI_AVAILABLE:
            print("FastAPI not installed. Install with: pip install fastapi uvicorn")
            sys.exit(1)
        _run_server(engine, args)
    else:
        if not args.text:
            print("--text is required in CLI mode")
            sys.exit(1)
        # The output file is written only after the synthesis succeeded; a
        # "piper-plus: ..." error (output missing / wrong-dtype, ...) is one
        # line on stderr with a non-zero exit, no stack trace and no file
        # (docs/spec/onnx-io-signature.toml [runtime_feed.cli]).
        try:
            with ort_run_failures():
                audio = engine.synthesize(
                    args.text,
                    language=args.language,
                    speaker_id=args.speaker_id,
                    noise_scale=args.noise_scale,
                    length_scale=args.length_scale,
                    noise_scale_w=args.noise_w,
                )
        except LanguageNotInModelError as e:
            # "piper-plus: language_id: unknown-language-code (...)", exit 1.
            raise SystemExit(f"{e} [--language]") from None
        except ErrorLine as e:
            raise SystemExit(e.line) from None
        except ValueError as e:
            if str(e).startswith("piper-plus: "):
                raise SystemExit(str(e)) from None
            raise
        _write_cli_output(args.output, audio, engine.sample_rate)


def _write_cli_output(path: str, audio: np.ndarray, sample_rate: int) -> None:
    """``--output``: the WAV, made in memory, written by the output-file contract.

    ``--output`` is this CLI's ``--output-file``
    (``docs/spec/output-file-contract.toml``): the path is opened and
    truncated (symlink followed, mode kept, no parent made, no rename), a
    name of stdout / stderr (``-``, ``/dev/stdout``, ...) goes to that fd,
    and a path that cannot be written is one ``piper-plus: output-file:
    <code> (<path>...)`` line with exit 1. Nothing else goes to stdout; a
    stdout reader that went away ends the run with exit 0 and no message.
    """
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
    try:
        write_output(path, buf.getvalue(), "output-file")
    except ErrorLine as e:
        raise SystemExit(e.line) from None
    except BrokenPipeError:
        exit_quietly_on_closed_stream()
    if not is_std_stream(path):
        _LOGGER.info("Audio saved to: %s", path)


def _parse_api_keys(raw: str | None) -> set[str]:
    """Parse PIPER_PLUS_API_KEYS env var (comma-separated).

    Empty / unset → empty set (auth disabled). Whitespace and empty entries
    are stripped so trailing commas don't accidentally allow blank tokens.
    """
    if not raw:
        return set()
    return {k.strip() for k in raw.split(",") if k.strip()}


_LINE_PREFIX = "piper-plus: "
# Fields of a contract line that name the request's input: HTTP 400. Any
# other line (the model's "output: missing" / "output: wrong-dtype", a
# config or load error) is 500 (docs/spec/onnx-io-signature.toml
# [runtime_feed.http]).
_HTTP_INPUT_FIELDS = frozenset(
    {
        "speaker_id",
        "language_id",
        "speaker_embedding",
        "scales",
        "phoneme_ids",
        "prosody_features",
    }
)
# A query value that is an integer (ASCII digits, an optional minus sign).
_QUERY_INTEGER = re.compile(r"-?[0-9]+")


def _http_status_of_line(line: str) -> int:
    """400 for a line about the request's input, else 500."""
    field = line[len(_LINE_PREFIX) :].split(":", 1)[0]
    return 400 if field in _HTTP_INPUT_FIELDS else 500


def _env_flag(name: str, default: bool) -> bool:
    """Parse a boolean env var. Accepts 1/true/yes/on (case-insensitive)."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def create_app(engine: PiperInferenceEngine, model_path: str):
    """Create the FastAPI application with all endpoints.

    Auth (optional bearer token):
        Set ``PIPER_PLUS_API_KEYS`` to a comma-separated list of accepted tokens.
        If unset/empty, auth is disabled and all requests pass (backward
        compatible). ``/health`` is always exempt for load-balancer probes.

    Rate limiting (slowapi, per-IP):
        ``PIPER_PLUS_RATE_LIMIT_ENABLED`` (default ``true``) — master switch.
        ``PIPER_PLUS_RATE_LIMIT_SPEECH`` (default ``30/minute``) — heavy synth
        endpoints.
        ``PIPER_PLUS_RATE_LIMIT_LIGHT`` (default ``600/minute``) — metadata
        endpoints (``/v1/models``, ``/v1/audio/speech/languages``).
        ``/health`` is never rate-limited.

    Note: CORS is intentionally untouched in this PR; tightening allow-origins
    is tracked separately so we don't accidentally break embedded browser
    clients that depend on ``*``.
    """
    from fastapi import (  # noqa: PLC0415
        Depends,
        FastAPI,
        Header,
        HTTPException,
        Query,
        Request,
        status,
    )
    from fastapi.middleware.cors import CORSMiddleware  # noqa: PLC0415
    from fastapi.responses import StreamingResponse  # noqa: PLC0415
    from pydantic import BaseModel, Field  # noqa: PLC0415
    from slowapi import Limiter  # noqa: PLC0415
    from slowapi.errors import RateLimitExceeded  # noqa: PLC0415
    from slowapi.util import get_remote_address  # noqa: PLC0415
    from starlette.responses import JSONResponse  # noqa: PLC0415

    # The OpenAPI schema of a speaker_id field (the field itself takes any
    # JSON value so that the handler, not pydantic, refuses the wrong type).
    _SPEAKER_ID_SCHEMA = {"type": "integer", "minimum": 0}

    class SpeechRequest(BaseModel):
        """OpenAI-compatible TTS request schema."""

        model: str = "piper-plus"
        input: str
        voice: str = "default"
        response_format: str = "wav"
        # Omitted speed / noise_scale / noise_w take config.json's
        # ``inference`` section, then 0.4 / 1.0 / 0.5 (Issue #1071).
        speed: float | None = Field(default=None, gt=0.0, le=4.0)
        # piper-plus extensions. A JSON integer >= 0; anything else is 400
        # "piper-plus: speaker_id: wrong-dtype" from the handler, not
        # pydantic's 422 (docs/spec/onnx-io-signature.toml [runtime_feed.http]).
        speaker_id: Any = Field(default=0, json_schema_extra=_SPEAKER_ID_SCHEMA)
        # A code of the model's language_id_map (or a pt dialect code);
        # unset reads the text as Japanese. Unknown codes get 400.
        language: str | None = None
        noise_scale: float | None = None
        noise_w: float | None = None
        # ``stream=true`` (piper-plus extension) → chunked WAV response: a
        # streaming WAV header followed by per-sentence PCM frames. Defaults
        # to ``false`` so the response is a buffered WAV (original behaviour),
        # which keeps existing OpenAI SDK clients working unchanged.
        stream: bool = False

    class PhonemeTimingRequest(BaseModel):
        """Phoneme-timing request schema (parity with ``piper_plus.http_server``).

        ``voice`` is accepted for OpenAI-style symmetry but currently ignored:
        the server is bound to a single model at startup, so cross-voice
        timing is out of scope until multi-model wiring lands.
        """

        text: str
        language: str | None = None
        voice: str = "default"
        # As SpeechRequest.speaker_id.
        speaker_id: Any = Field(default=0, json_schema_extra=_SPEAKER_ID_SCHEMA)
        # Omitted scales take config.json's ``inference`` section, then
        # 0.4 / 1.0 / 0.5 (Issue #1071).
        noise_scale: float | None = None
        length_scale: float | None = None
        noise_w: float | None = None

    # --- Auth / rate-limit configuration (resolved at app-build time) ---
    api_keys: set[str] = _parse_api_keys(os.environ.get("PIPER_PLUS_API_KEYS"))
    auth_enabled: bool = bool(api_keys)
    rate_limit_enabled: bool = _env_flag("PIPER_PLUS_RATE_LIMIT_ENABLED", default=True)
    speech_limit: str = os.environ.get("PIPER_PLUS_RATE_LIMIT_SPEECH", "30/minute")
    light_limit: str = os.environ.get("PIPER_PLUS_RATE_LIMIT_LIGHT", "600/minute")

    if auth_enabled:
        _LOGGER.info("Bearer auth enabled (%d key(s) configured)", len(api_keys))
    else:
        _LOGGER.info(
            "Bearer auth disabled (PIPER_PLUS_API_KEYS unset). Set the env var to "
            "enable per-key authentication."
        )

    # slowapi: when rate_limit_enabled=False we still construct the Limiter
    # but pass `enabled=False` so the decorators become no-ops. This keeps a
    # single code path and lets tests flip the switch via env vars.
    limiter = Limiter(key_func=get_remote_address, enabled=rate_limit_enabled)
    if rate_limit_enabled:
        _LOGGER.info(
            "Rate limit enabled (speech=%s, light=%s, per-IP via slowapi)",
            speech_limit,
            light_limit,
        )
    else:
        _LOGGER.info("Rate limit disabled (PIPER_PLUS_RATE_LIMIT_ENABLED=false)")

    def verify_api_key(
        authorization: str | None = Header(default=None),
    ) -> None:
        """FastAPI dependency: enforce Bearer auth when PIPER_PLUS_API_KEYS is set.

        - No keys configured: no-op (backward compatible).
        - Keys configured: require ``Authorization: Bearer <key>``;
            401 on missing / malformed header or unknown key.
        """
        if not auth_enabled:
            return
        if not authorization:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing Authorization header",
                headers={"WWW-Authenticate": "Bearer"},
            )
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid Authorization header (expected 'Bearer <key>')",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if token not in api_keys:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid API key",
                headers={"WWW-Authenticate": "Bearer"},
            )

    app = FastAPI(title="piper-plus API")
    app.state.limiter = limiter

    def _check_language(language: str | None) -> None:
        """400 for a language code the model does not have (Issue #1019)."""
        try:
            engine.language_id(language)
        except LanguageNotInModelError as e:
            raise HTTPException(status_code=400, detail=str(e)) from None

    def _request_speaker_id(value) -> int:
        """A JSON body's speaker_id: 400 unless a JSON integer >= 0.

        ``null`` is not given (speaker 0). The type and the sign are checked
        here; the engine checks the num_speakers bound before it runs (400
        through :func:`_contract_error`).
        """
        if value is None:
            return 0
        try:
            return check_speaker_id(value)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from None

    def _query_speaker_id(value: str | None) -> int:
        """``?speaker_id=``: 400 unless the text is an integer >= 0."""
        if value is None:
            return 0
        if not _QUERY_INTEGER.fullmatch(value):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"{SPEAKER_ID_ERROR_PREFIX}wrong-dtype (got {short_repr(value)}; "
                    "expected an integer >= 0)"
                ),
            )
        return _request_speaker_id(int(value))

    def _contract_error(e: Exception, generic: str) -> HTTPException:
        """The response for an exception of a synthesis
        (docs/spec/onnx-io-signature.toml [runtime_feed.http]): a contract
        line "piper-plus: <field>: ..." is the error text, with 400 for the
        request's input and 500 for the model; anything else is the generic
        500 (no onnxruntime text in the response)."""
        if isinstance(e, ValueError) and str(e).startswith(_LINE_PREFIX):
            line = " ".join(str(e).splitlines())
            return HTTPException(status_code=_http_status_of_line(line), detail=line)
        _LOGGER.error("%s", generic, exc_info=e)
        return HTTPException(status_code=500, detail=generic)

    def _rate_limit_handler(request: Request, exc: RateLimitExceeded):
        # slowapi's default handler returns plain text; emit JSON with a
        # Retry-After header so OpenAI-compatible clients can back off
        # automatically.
        retry_after = getattr(exc, "retry_after", None) or 60
        headers = {"Retry-After": str(int(retry_after))}
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={
                "detail": f"Rate limit exceeded: {exc.detail}",
            },
            headers=headers,
        )

    app.add_exception_handler(RateLimitExceeded, _rate_limit_handler)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    try:
        model_created = int(Path(model_path).stat().st_mtime)
    except OSError:
        model_created = int(time.time())

    # /health is intentionally outside auth + rate limit so external load
    # balancers and k8s liveness probes never get 401/429 (would mark the
    # container unhealthy and trigger a restart loop).
    @app.get("/health")
    def health_check():
        return {"status": "healthy"}

    def _is_short_text(text: str, threshold: int = 10) -> bool:
        """Check if text is short (excluding whitespace); SSML never is.

        SSML is what ``SSMLParser.is_ssml`` detects, as in ``PiperVoice``
        (#1092 / #1080): ``<speaker>`` and a bare ``<speak`` are plain text.
        """
        if SSMLParser.is_ssml(text):
            return False
        return sum(1 for c in text if not c.isspace()) <= threshold

    @app.get("/synthesize", dependencies=[Depends(verify_api_key)])
    @limiter.limit(speech_limit)
    def synthesize(
        request: Request,
        text: str = Query(...),
        # Read as text: a value that is not an integer is 400 "piper-plus:
        # speaker_id: wrong-dtype", not FastAPI's 422.
        speaker_id: str | None = Query(None),
        language: str | None = Query(None),
        # Omitted scales take config.json's ``inference`` section, then
        # 0.4 / 1.0 / 0.5 (Issue #1071).
        noise_scale: float | None = Query(None),
        length_scale: float | None = Query(None),
        noise_w: float | None = Query(None),
    ):
        sid = _query_speaker_id(speaker_id)
        _check_language(language)
        try:
            audio = engine.synthesize(
                text,
                language=language,
                speaker_id=sid,
                noise_scale=noise_scale,
                length_scale=length_scale,
                noise_scale_w=noise_w,
            )
            buf = io.BytesIO()
            sf.write(buf, audio, engine.sample_rate, format="WAV")
            buf.seek(0)
            headers = {}
            if _is_short_text(text):
                headers["X-Piper-Plus-Warning"] = "short-text-input"
                _LOGGER.warning(
                    "Short text input detected (%d chars excl. spaces): %r",
                    len(text.replace(" ", "").replace("\u3000", "").strip()),
                    _sanitize_for_log(text),
                )
            return StreamingResponse(buf, media_type="audio/wav", headers=headers)
        except SSMLInputError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            raise _contract_error(e, "Synthesis failed") from None

    # --- OpenAI-compatible endpoints ---

    @app.post("/v1/audio/speech", dependencies=[Depends(verify_api_key)])
    @limiter.limit(speech_limit)
    def openai_speech(request: Request, req: SpeechRequest):
        if not req.input or not req.input.strip():
            raise HTTPException(status_code=400, detail="input is required")
        if req.response_format != "wav":
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported response_format: {req.response_format}. Only 'wav' is supported.",
            )

        length_scale = 1.0 / req.speed if req.speed is not None else None
        speaker_id = _request_speaker_id(req.speaker_id)
        _check_language(req.language)

        headers: dict[str, str] = {}
        if _is_short_text(req.input):
            headers["X-Piper-Plus-Warning"] = "short-text-input"
            _LOGGER.warning(
                "Short text input detected (%d chars excl. spaces): %r",
                len(req.input.replace(" ", "").replace("\u3000", "").strip()),
                _sanitize_for_log(req.input),
            )

        if req.stream:
            # SSML over the size limit must be a 400, which is no longer
            # possible once the WAV header is sent: check it first.
            try:
                _check_ssml_input(req.input)
            except SSMLInputError as e:
                raise HTTPException(status_code=400, detail=str(e)) from None
            # True streaming: emit a streaming-WAV header (placeholder sizes)
            # followed by per-sentence PCM frames. Clients that concatenate
            # the chunks get a valid WAV with ``0xFFFFFFFF`` size fields,
            # accepted by browsers / ffmpeg / soundfile.
            sample_rate = engine.sample_rate
            chunks = engine.synthesize_stream_pcm(
                req.input,
                language=req.language,
                speaker_id=speaker_id,
                noise_scale=req.noise_scale,
                length_scale=length_scale,
                noise_scale_w=req.noise_w,
            )
            # The first sentence is synthesized before the header is sent, so
            # that an invalid request (400) or the model's error (500) is
            # still a status with the contract line
            # (docs/spec/onnx-io-signature.toml [runtime_feed.http]).
            try:
                first = next(chunks, None)
            except SSMLInputError as e:
                raise HTTPException(status_code=400, detail=str(e)) from None
            except Exception as e:
                raise _contract_error(e, "Synthesis failed") from None

            def _iter_chunks() -> Iterator[bytes]:
                try:
                    yield _build_streaming_wav_header(sample_rate)
                    if first is not None:
                        yield first
                    yield from chunks
                except Exception:
                    # Headers have already been sent \u2014 we can no longer return
                    # 500. Log so operators can diagnose client truncation.
                    _LOGGER.exception("Streaming synthesis failed for /v1/audio/speech")
                    raise

            return StreamingResponse(
                _iter_chunks(), media_type="audio/wav", headers=headers
            )

        try:
            audio = engine.synthesize(
                req.input,
                language=req.language,
                speaker_id=speaker_id,
                noise_scale=req.noise_scale,
                length_scale=length_scale,
                noise_scale_w=req.noise_w,
            )
            buf = io.BytesIO()
            sf.write(buf, audio, engine.sample_rate, format="WAV")
            buf.seek(0)
            return StreamingResponse(buf, media_type="audio/wav", headers=headers)
        except SSMLInputError as e:
            raise HTTPException(status_code=400, detail=str(e)) from None
        except Exception as e:
            raise _contract_error(e, "Synthesis failed") from None

    @app.get("/v1/models", dependencies=[Depends(verify_api_key)])
    @limiter.limit(light_limit)
    def openai_models(request: Request):
        return {
            "object": "list",
            "data": [
                {
                    "id": "piper-plus",
                    "object": "model",
                    "created": model_created,
                    "owned_by": "piper-plus",
                }
            ],
        }

    @app.get("/v1/audio/speech/languages", dependencies=[Depends(verify_api_key)])
    @limiter.limit(light_limit)
    def speech_languages(request: Request):
        # The model's codes, plus the Portuguese dialect codes of
        # docs/spec/pt-dialect-contract.toml [language_codes] a client can
        # send for a model with pt (canonical spellings: pt-BR, pt-PT).
        codes = set(engine.language_id_map or {})
        if "pt" in codes:
            codes |= {"pt-BR", "pt-PT"}
        return {"languages": sorted(codes)}

    # --- Phoneme timing endpoint ---
    #
    # Parity with the ``piper_plus.http_server`` endpoint of the same name (see
    # ``src/python_run/piper_plus/http_server.py``). Returns the
    # cross-runtime-canonical TimingResult shape (matches Rust / Go / C++ /
    # C# byte-for-byte: ``(hop_length / sample_rate) * 1000`` ms per frame).
    # Falls back to 400 when the model has no ``durations`` output — older
    # HiFi-GAN exports — so callers don't silently get zeros.

    @app.post("/api/phoneme-timing")
    def phoneme_timing(req: PhonemeTimingRequest):
        if not req.text or not req.text.strip():
            raise HTTPException(status_code=400, detail="text is required")
        speaker_id = _request_speaker_id(req.speaker_id)
        _check_language(req.language)

        try:
            result = engine.synthesize_with_timing(
                req.text,
                language=req.language,
                speaker_id=speaker_id,
                noise_scale=req.noise_scale,
                length_scale=req.length_scale,
                noise_scale_w=req.noise_w,
            )
        except Exception as e:
            raise _contract_error(e, "Phoneme timing failed") from None

        if result is None:
            # 400 (not 500) — the model is just missing the optional
            # ``durations`` output. The endpoint contract documents this.
            raise HTTPException(
                status_code=400,
                detail="Model does not support duration output",
            )
        return result

    return app


def _run_server(engine: PiperInferenceEngine, args):
    """Run FastAPI server."""
    import uvicorn  # noqa: PLC0415

    app = create_app(engine, args.model)
    uvicorn.run(app, host="0.0.0.0", port=args.port)


def _run_webui(args):
    """Launch the Gradio WebUI."""
    try:
        from webui import create_ui  # noqa: PLC0415
    except ImportError:
        try:
            # Fallback: try absolute import path
            import importlib.util  # noqa: PLC0415

            script_dir = Path(__file__).resolve().parent
            webui_path = script_dir / "webui.py"
            if webui_path.exists():
                spec = importlib.util.spec_from_file_location("webui", webui_path)
                webui_mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(webui_mod)
                create_ui = webui_mod.create_ui
            else:
                print("WebUI not available. Ensure webui.py is in the same directory.")
                sys.exit(1)
        except Exception as e:
            print(f"Failed to import WebUI: {e}")
            sys.exit(1)

    host = "0.0.0.0"
    port = args.webui_port
    model_dir = args.model_dir
    output_dir = args.output_dir

    _LOGGER.info("Starting Gradio WebUI on %s:%d (model_dir=%s)", host, port, model_dir)
    demo = create_ui(model_dir, output_dir)
    demo.launch(server_name=host, server_port=port)


if __name__ == "__main__":
    main()
