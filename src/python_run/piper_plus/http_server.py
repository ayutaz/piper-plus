#!/usr/bin/env python3
"""FastAPI HTTP server for Piper TTS.

Endpoints
---------
- ``GET/POST /`` — synthesize text, return ``audio/wav`` (optional streaming).
- ``GET/POST /api/phoneme-timing`` — return phoneme timing as JSON or TSV.

Streaming
---------
Pass ``?streaming=true`` (or ``true|1|yes``) on ``/`` to receive a chunked
WAV response. The server emits a WAV header with placeholder sizes
(``0xFFFFFFFF``) followed by raw PCM frames per sentence — compatible with
browsers, ``ffmpeg`` and most media players.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import io
import json
import logging
import re
import struct
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from . import PiperVoice
from .const import DEFAULT_SENTENCE_SILENCE
from .download import (
    data_dirs_with_cwd,
    ensure_voice_exists,
    find_voice,
    get_voices,
    print_model_notice,
)
from .inference_config import (
    LanguageNotInModelError,
    check_text_language_without_map,
    model_languages_without_map,
    resolve_language,
)
from .input_checks import (
    LANGUAGE_ID_ERROR_PREFIX,
    LANGUAGE_ID_OUT_OF_RANGE_ERROR,
    SPEAKER_EMBEDDING_WRONG_DTYPE_ERROR,
    check_speaker_id,
    default_config_path,
    load_config_json,
    parse_speaker_embedding_values,
)
from .phonemize.ssml import SSMLInputError, SSMLParser
from .scales import check_scale_args
from .text_sanitize import strip_control_chars
from .timing import timing_to_json, timing_to_tsv
from .voice import SPEAKER_EMBEDDING_WRONG_DIM_ERROR


_LOGGER = logging.getLogger(__name__)
_INTERNAL_ERROR_MESSAGE = "Internal server error"
# docs/spec/onnx-io-signature.toml [runtime_feed.http] (B-2 D10): a
# "piper-plus: " ValueError of the request's input is 400, one of the model's
# output 500; the response's error is the one line. Other exceptions stay the
# generic 500 (no onnxruntime text in the response).
_ERROR_LINE_PREFIX = "piper-plus: "
_MODEL_ERROR_PREFIXES = ("piper-plus: output: ",)
# A ?language_id= value read as an id: decimal digits, a leading "-" (then
# out-of-range). int() alone would also take " 1", "+1" and "1_0".
_INTEGER_QUERY = re.compile(r"-?[0-9]+")


def _sanitize_for_log(value: str) -> str:
    # Strip CR/LF from user-controlled values before logging to prevent
    # log forging via line-break injection (CWE-117).
    return value.replace("\r", "").replace("\n", " ")


# Default channel/bit-depth assumptions match `PiperVoice.synthesize` output.
_WAV_CHANNELS = 1
_WAV_BIT_DEPTH = 16

# Generous text body cap. Practical Piper utterances are well under 10 KiB;
# 1 MiB stays out of the way of legitimate batched requests while preventing
# memory blow-up from a single client.
MAX_TEXT_BYTES = 1 * 1024 * 1024


def _build_streaming_wav_header(
    sample_rate: int,
    channels: int = _WAV_CHANNELS,
    bit_depth: int = _WAV_BIT_DEPTH,
) -> bytes:
    """Build a WAV header with placeholder sizes for chunked streaming.

    Uses ``0xFFFFFFFF`` for the RIFF and data chunk sizes — the conventional
    "unknown length" sentinel accepted by browsers and ``ffmpeg``.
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


def _resolve_language_id(
    voice: Any,
    language_id_raw: str | None,
    language: str | None,
) -> int | None:
    """Resolve query parameters to an integer language id.

    ``?language=`` is a language code (Issue #1019 / #1399): a code of the
    model's ``language_id_map`` or a Portuguese code of
    ``docs/spec/pt-dialect-contract.toml`` (``pt-PT`` etc. take the id of
    ``pt``). ``?language=`` with no value is no language (rule 8). A code
    the map does not have raises :class:`LanguageNotInModelError` (the
    routes answer 400); a model without a map gets ``None``.

    ``?language_id=`` wins over it and follows
    ``docs/spec/cli-flag-contract.toml``
    ``[language_resolution.http_language_id]`` (the JSONL rules): a
    negative id is out-of-range in every case; with a map, an id outside
    the map's values is out-of-range; without one, ``num_languages`` N > 1
    takes ``[0, N)`` and refuses an id outside it, and N <= 1 (or absent)
    logs the voice's no_map warning (once per voice) and gets ``None``
    (``lid`` 0). A value that is not a decimal integer (``abc``, ``1.5``,
    ``1_0``) is ``piper-plus: language_id: wrong-dtype``; an empty value is
    not given (as ``?language=``). Without a map, a ``?language=`` code no
    G2P reads is ``unknown-language-code``. Each error is a
    :class:`LanguageNotInModelError` with one line, the routes' 400.
    """
    lmap = getattr(voice.config, "language_id_map", None) or None
    # Checked even when ?language_id= wins: the code also selects the G2P.
    selection = resolve_language(language, lmap) if language else None
    if selection is not None and lmap is None:
        # no_map_unknown_text_code: the text needs a G2P for the code.
        check_text_language_without_map(language)

    if language_id_raw:
        if not _INTEGER_QUERY.fullmatch(language_id_raw):
            # not_an_integer: as a JSONL line's string id.
            raise LanguageNotInModelError(
                f"{LANGUAGE_ID_ERROR_PREFIX}wrong-dtype (language id "
                f"{_sanitize_for_log(language_id_raw)[:40]!r}; expected an "
                "integer >= 0)"
            )
        language_id = int(language_id_raw)
        if lmap is not None:
            if language_id not in set(lmap.values()):
                available = ", ".join(
                    code for code, _ in sorted(lmap.items(), key=lambda kv: kv[1])
                )
                raise LanguageNotInModelError(
                    f"{LANGUAGE_ID_OUT_OF_RANGE_ERROR} (language id {language_id} "
                    f"is not in this model's language_id_map; available: {available})"
                )
            return language_id
        if language_id < 0:
            # Without a map too (a map's values hold none): onnxruntime's
            # Gather would read a negative id from the end of the table.
            raise LanguageNotInModelError(
                f"{LANGUAGE_ID_OUT_OF_RANGE_ERROR} (language id {language_id}; "
                "must be >= 0)"
            )
        count = model_languages_without_map(
            getattr(voice.config, "num_languages", None)
        )
        if count is not None:
            if language_id >= count:
                raise LanguageNotInModelError(
                    f"{LANGUAGE_ID_OUT_OF_RANGE_ERROR} (language id {language_id} "
                    f"is not in this model's languages [0, {count}); no "
                    "language_id_map in the config)"
                )
            return language_id
        warn = getattr(voice, "_warn_no_language_map", None)
        message = (
            f"language id {language_id}: the model config has no "
            "language_id_map; the model gets no language id"
        )
        if callable(warn):
            warn(message)
        else:
            _LOGGER.warning("%s", message)
        return None

    if selection is not None:
        return selection.language_id

    return None


async def _read_text(request: Request, query_text: str | None) -> str:
    """Read text from POST body or GET ``?text=`` query, with a size cap.

    POST bodies are read as a stream and aborted once ``MAX_TEXT_BYTES`` is
    exceeded, so chunked / Content-Length-less uploads cannot blow up memory.
    The same cap is applied to GET ``?text=`` (UTF-8 byte length).
    """
    if request.method == "POST":
        cl = request.headers.get("content-length")
        if cl is not None:
            try:
                if int(cl) > MAX_TEXT_BYTES:
                    raise _RequestTooLarge()
            except ValueError:
                pass
        chunks: list[bytes] = []
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > MAX_TEXT_BYTES:
                raise _RequestTooLarge()
            chunks.append(chunk)
        text = b"".join(chunks).decode("utf-8", errors="replace")
    else:
        text = query_text or ""
        if len(text.encode("utf-8", errors="replace")) > MAX_TEXT_BYTES:
            raise _RequestTooLarge()
    return text.strip()


class _RequestTooLarge(Exception):
    """Internal sentinel for body-size enforcement."""


class _InvalidRequest(Exception):
    """An input of the request the contract refuses with 400 (*message* is
    the one ``piper-plus: <field>: <code> (...)`` line)."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


# The former name (a speaker_embedding of the wrong width or type).
_InvalidEmbedding = _InvalidRequest


def _voice_embedding_dim(voice: Any) -> int | None:
    """The width ``PiperVoice`` resolved for its ``speaker_embedding`` input
    when it loaded (the graph's width, else config.json's
    ``speaker_embedding_dim``); ``None`` when the model has no such input."""
    dim = getattr(voice, "speaker_embedding_dim", None)
    return dim if isinstance(dim, int) and not isinstance(dim, bool) else None


def _parse_speaker_embedding(value: Any, expected_dim: int | None) -> np.ndarray:
    """Parse a speaker_embedding payload (list[float] or base64 str) to ndarray.

    *expected_dim* is the loaded model's width (graph axis, or the config's
    ``speaker_embedding_dim``); ``None`` (no ``speaker_embedding`` input)
    skips the size check. Raises ``_InvalidRequest`` with one contract line:
    ``piper-plus: speaker_embedding: wrong-dtype`` for a value that is not a
    flat list of finite numbers (``123``, ``{}``, ``"0.5"`` / ``true`` /
    ``null`` / nested elements, NaN) or a string that is not base64 of
    finite float32 values (B-2 D1), ``piper-plus: speaker_embedding:
    wrong-dim`` when the size differs.
    """
    if isinstance(value, str):
        try:
            raw = base64.b64decode(value, validate=True)
            values = np.frombuffer(raw, dtype=np.float32).copy()
        except (binascii.Error, ValueError, TypeError) as exc:
            raise _InvalidRequest(
                f"{SPEAKER_EMBEDDING_WRONG_DTYPE_ERROR} (speaker_embedding must be a "
                "flat list of finite numbers or base64-encoded float32 data)"
            ) from exc
    else:
        values = value
    try:
        emb = parse_speaker_embedding_values(values)
    except ValueError:
        # A fixed detail: the request's values are not echoed back.
        raise _InvalidRequest(
            f"{SPEAKER_EMBEDDING_WRONG_DTYPE_ERROR} (speaker_embedding must be a "
            "flat list of finite numbers or base64-encoded float32 data)"
        ) from None

    if expected_dim is not None and emb.shape[-1] != expected_dim:
        raise _InvalidEmbedding(
            f"{SPEAKER_EMBEDDING_WRONG_DIM_ERROR} (speaker_embedding must "
            f"contain {expected_dim} float32 values, got {emb.shape[-1]})"
        )
    return emb


async def _parse_json_body(
    request: Request,
    expected_dim: int | None = None,
    num_speakers: Any = None,
) -> tuple[str | None, np.ndarray | None, int | None]:
    """Parse a JSON POST body for ``text``, ``speaker_embedding``, ``speaker_id``.

    Returns ``(None, None, None)`` when the request is not JSON or body is empty.
    Raises ``_RequestTooLarge`` / ``_InvalidRequest`` as appropriate:
    ``speaker_id`` must be a JSON integer (a bool, a string or a float is
    ``piper-plus: speaker_id: wrong-dtype``), >= 0, within int64 and, when
    *num_speakers* (config.json) is > 1, below it (``out-of-range``), checked
    before any synthesis (``inference-input-contract.toml`` ``[speaker_id]``).
    """
    if request.method != "POST":
        return None, None, None
    ctype = (request.headers.get("content-type") or "").lower()
    if "application/json" not in ctype:
        return None, None, None

    cl = request.headers.get("content-length")
    if cl is not None:
        try:
            if int(cl) > MAX_TEXT_BYTES:
                raise _RequestTooLarge()
        except ValueError:
            pass
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > MAX_TEXT_BYTES:
            raise _RequestTooLarge()
        chunks.append(chunk)
    raw = b"".join(chunks)
    if not raw:
        return None, None, None
    try:
        payload = json.loads(raw.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return None, None, None
    if not isinstance(payload, dict):
        return None, None, None

    text = payload.get("text")
    if text is not None and not isinstance(text, str):
        text = str(text)

    emb: np.ndarray | None = None
    if "speaker_embedding" in payload and payload["speaker_embedding"] is not None:
        emb = _parse_speaker_embedding(payload["speaker_embedding"], expected_dim)

    sid = payload.get("speaker_id")
    if sid is not None:
        try:
            sid = check_speaker_id(sid, num_speakers)
        except ValueError as exc:
            raise _InvalidRequest(str(exc).splitlines()[0]) from None

    return text, emb, sid


def _parse_bool_flag(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in ("1", "true", "yes", "on")


def _error_response(status_code: int, message: str) -> JSONResponse:
    """FastAPI compatible ``{"error": ...}`` JSON error body (matches the legacy Flask shape)."""
    return JSONResponse(status_code=status_code, content={"error": message})


def _contract_error_response(exc: BaseException) -> JSONResponse | None:
    """The response of a synthesis exception carrying a contract line.

    A ``ValueError`` whose text starts with ``piper-plus: `` is answered
    with its first line: 500 for the model's output errors
    (``piper-plus: output: missing`` / ``wrong-dtype``), 400 for the
    request's input (speaker_id, language_id, speaker_embedding, scales).
    ``None`` for any other exception (the caller answers the generic 500).
    """
    if not isinstance(exc, ValueError):
        return None
    message = str(exc)
    if not message.startswith(_ERROR_LINE_PREFIX):
        return None
    line = message.splitlines()[0]
    status = 500 if line.startswith(_MODEL_ERROR_PREFIXES) else 400
    return _error_response(status, line)


def create_app(voice: Any, synthesize_args: dict[str, Any]) -> FastAPI:
    """Build a FastAPI app wired to the loaded voice."""
    # speaker_embedding payloads are checked against the width the voice
    # resolved when it loaded (no check for a model without the input).
    embedding_dim = _voice_embedding_dim(voice)
    # The speaker id bound of config.json (num_speakers > 1 sets one).
    num_speakers = getattr(getattr(voice, "config", None), "num_speakers", None)
    app = FastAPI(
        title="Piper TTS HTTP Server",
        description="Synthesize speech and return WAV audio.",
    )

    @app.api_route("/", methods=["GET", "POST"])
    async def app_synthesize(
        request: Request,
        text: str | None = Query(None),
        language: str | None = Query(None),
        language_id: str | None = Query(None),
        streaming: str | None = Query(None),
    ) -> Response:
        """Synthesize speech and return ``audio/wav``.

        Text comes from the POST body or ``?text=`` query (cap: ``MAX_TEXT_BYTES``).
        Pass ``?streaming=true`` to receive a chunked WAV (placeholder header +
        per-sentence PCM frames via ``synthesize_stream_raw``); otherwise the
        full WAV is buffered and returned in one response. ``?language=`` /
        ``?language_id=`` route through the loaded voice's language map.
        """
        request_speaker_embedding: np.ndarray | None = None
        request_speaker_id: int | None = None
        body_text: str | None = None
        try:
            json_text, json_emb, json_sid = await _parse_json_body(
                request, embedding_dim, num_speakers
            )
        except _RequestTooLarge:
            return _error_response(413, f"Request body exceeds {MAX_TEXT_BYTES} bytes")
        except _InvalidRequest as exc:
            return _error_response(400, exc.message)

        if json_text is not None or json_emb is not None or json_sid is not None:
            body_text = (json_text or "").strip()
            request_speaker_embedding = json_emb
            request_speaker_id = json_sid
        else:
            try:
                body_text = await _read_text(request, text)
            except _RequestTooLarge:
                return _error_response(
                    413, f"Request body exceeds {MAX_TEXT_BYTES} bytes"
                )

        if not body_text:
            return _error_response(400, "No text provided")

        ssml_text = strip_control_chars(body_text)
        is_ssml = SSMLParser.is_ssml(ssml_text)
        if is_ssml:
            body_text = ssml_text

        try:
            resolved_language_id = _resolve_language_id(voice, language_id, language)
        except LanguageNotInModelError as exc:
            return _error_response(400, exc.public_message)
        is_streaming = _parse_bool_flag(streaming)

        per_request_kwargs: dict[str, Any] = dict(synthesize_args)
        if language:
            # The code selects the G2P rules (pt-PT: European Portuguese).
            per_request_kwargs["language"] = language
        if request_speaker_embedding is not None:
            per_request_kwargs["speaker_embedding"] = request_speaker_embedding
        if request_speaker_id is not None:
            per_request_kwargs["speaker_id"] = request_speaker_id
        _LOGGER.debug(
            "Synthesizing text: %s (language_id=%s, streaming=%s)",
            _sanitize_for_log(body_text),
            resolved_language_id,
            is_streaming,
        )

        if is_streaming:
            sample_rate = voice.config.sample_rate

            if is_ssml:

                def _prefetch_ssml() -> bytes:
                    stream = iter(
                        voice.synthesize_stream_raw(
                            body_text,
                            **per_request_kwargs,
                            language_id=resolved_language_id,
                        )
                    )
                    return next(stream, b"")

                try:
                    ssml_chunk = await run_in_threadpool(_prefetch_ssml)
                except SSMLInputError as exc:
                    return _error_response(400, exc.public_message)
                except Exception as exc:
                    contract = _contract_error_response(exc)
                    if contract is not None:
                        return contract
                    _LOGGER.exception("Streaming synthesis failed before headers")
                    return _error_response(500, _INTERNAL_ERROR_MESSAGE)

                return StreamingResponse(
                    iter((_build_streaming_wav_header(sample_rate), ssml_chunk)),
                    media_type="audio/wav",
                )

            # The first sentence is synthesized before the headers, so an
            # error it raises (an input the voice refuses, the model's output
            # error) is still a status code and one line.
            def _prefetch() -> tuple[Any, bytes | None]:
                chunks = iter(
                    voice.synthesize_stream_raw(
                        body_text,
                        **per_request_kwargs,
                        language_id=resolved_language_id,
                    )
                )
                return chunks, next(chunks, None)

            try:
                stream, first_chunk = await run_in_threadpool(_prefetch)
            except SSMLInputError as exc:
                return _error_response(400, exc.public_message)
            except Exception as exc:
                contract = _contract_error_response(exc)
                if contract is not None:
                    return contract
                _LOGGER.exception("Streaming synthesis failed before headers")
                return _error_response(500, _INTERNAL_ERROR_MESSAGE)

            def _iter_wav():
                try:
                    yield _build_streaming_wav_header(sample_rate)
                    if first_chunk is not None:
                        yield first_chunk
                        yield from stream
                except Exception:
                    # Headers have already been sent — we cannot return 500.
                    # Log so operators can diagnose silent client truncation.
                    _LOGGER.exception("Streaming synthesis failed")
                    raise

            return StreamingResponse(_iter_wav(), media_type="audio/wav")

        def _do_synth() -> bytes:
            with io.BytesIO() as wav_io:
                with wave.open(wav_io, "wb") as wav_file:
                    # Preconfigure the writer so an SSMLInputError raised
                    # before PiperVoice writes frames cannot be masked by
                    # wave.Wave_write.close() while unwinding the context.
                    wav_file.setframerate(voice.config.sample_rate)
                    wav_file.setsampwidth(2)
                    wav_file.setnchannels(1)
                    voice.synthesize(
                        body_text,
                        wav_file,
                        **per_request_kwargs,
                        language_id=resolved_language_id,
                    )
                return wav_io.getvalue()

        try:
            wav_bytes = await run_in_threadpool(_do_synth)
        except SSMLInputError as exc:
            return _error_response(400, exc.public_message)
        except Exception as exc:
            contract = _contract_error_response(exc)
            if contract is not None:
                return contract
            _LOGGER.exception("Synthesis failed")
            return _error_response(500, _INTERNAL_ERROR_MESSAGE)
        return Response(content=wav_bytes, media_type="audio/wav")

    @app.api_route("/api/phoneme-timing", methods=["GET", "POST"])
    async def app_phoneme_timing(
        request: Request,
        text: str | None = Query(None),
        fmt: str = Query("json", alias="format"),
        language: str | None = Query(None),
        language_id: str | None = Query(None),
    ) -> Response:
        """Return phoneme timing as JSON or TSV.

        Calls ``PiperVoice.synthesize_with_timing`` (audio is discarded; only
        timing metadata is returned). ``?format=json`` (default) or ``tsv``.
        Returns 400 if the model lacks ``durations`` output. Compatible with
        Rust/Go/C++/C# implementations (byte-for-byte timing values).
        """
        request_speaker_embedding: np.ndarray | None = None
        request_speaker_id: int | None = None
        body_text: str | None = None
        try:
            json_text, json_emb, json_sid = await _parse_json_body(
                request, embedding_dim, num_speakers
            )
        except _RequestTooLarge:
            return _error_response(413, f"Request body exceeds {MAX_TEXT_BYTES} bytes")
        except _InvalidRequest as exc:
            return _error_response(400, exc.message)

        if json_text is not None or json_emb is not None or json_sid is not None:
            body_text = (json_text or "").strip()
            request_speaker_embedding = json_emb
            request_speaker_id = json_sid
        else:
            try:
                body_text = await _read_text(request, text)
            except _RequestTooLarge:
                return _error_response(
                    413, f"Request body exceeds {MAX_TEXT_BYTES} bytes"
                )

        if not body_text:
            return _error_response(400, "No text provided")

        fmt_lower = fmt.lower()
        if fmt_lower not in ("json", "tsv"):
            return _error_response(
                400, f"Unsupported format: {fmt_lower}. Use 'json' or 'tsv'."
            )

        try:
            resolved_language_id = _resolve_language_id(voice, language_id, language)
        except LanguageNotInModelError as exc:
            return _error_response(400, exc.public_message)

        per_request_kwargs: dict[str, Any] = dict(synthesize_args)
        if language:
            per_request_kwargs["language"] = language
        if request_speaker_embedding is not None:
            per_request_kwargs["speaker_embedding"] = request_speaker_embedding
        if request_speaker_id is not None:
            per_request_kwargs["speaker_id"] = request_speaker_id

        def _do_timing():
            return voice.synthesize_with_timing(
                body_text,
                **per_request_kwargs,
                language_id=resolved_language_id,
            )

        try:
            _, timing_result = await run_in_threadpool(_do_timing)
        except SSMLInputError as exc:
            return _error_response(400, exc.public_message)
        except Exception as exc:
            contract = _contract_error_response(exc)
            if contract is not None:
                return contract
            _LOGGER.exception("Timing synthesis failed")
            return _error_response(500, _INTERNAL_ERROR_MESSAGE)

        if timing_result is None:
            return _error_response(400, "Model does not support duration output")

        if fmt_lower == "tsv":
            return PlainTextResponse(
                content=timing_to_tsv(timing_result),
                media_type="text/tab-separated-values",
            )

        return Response(
            content=timing_to_json(timing_result),
            media_type="application/json",
        )

    return app


def _warn_if_public_bind(host: str) -> None:
    """Log a startup warning when binding to a non-loopback address."""
    if host in ("0.0.0.0", "::", ""):
        _LOGGER.warning(
            "Binding to %s with no authentication. "
            "Anyone able to reach this port can synthesize audio. "
            "Pass --host 127.0.0.1 to restrict to localhost.",
            host or "0.0.0.0",
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0", help="HTTP server host")
    parser.add_argument("--port", type=int, default=5000, help="HTTP server port")
    parser.add_argument("-m", "--model", required=True, help="Path to Onnx model file")
    parser.add_argument("-c", "--config", help="Path to model config file")
    parser.add_argument("-s", "--speaker", type=int, help="Id of speaker (default: 0)")
    parser.add_argument(
        "--length-scale",
        "--length_scale",
        type=float,
        help=(
            "Phoneme length (default: the model config's inference.length_scale, "
            "else 1.0)"
        ),
    )
    parser.add_argument(
        "--noise-scale",
        "--noise_scale",
        type=float,
        help=(
            "Generator noise (default: the model config's inference.noise_scale, "
            "else 0.4)"
        ),
    )
    parser.add_argument(
        "--noise-w",
        "--noise_w",
        type=float,
        help=(
            "Phoneme width noise (default: the model config's inference.noise_w, "
            "else 0.5)"
        ),
    )
    parser.add_argument("--cuda", action="store_true", help="Use GPU")
    parser.add_argument(
        "--sentence-silence",
        "--sentence_silence",
        type=float,
        default=DEFAULT_SENTENCE_SILENCE,
        help=f"Seconds of silence after each sentence (default: {DEFAULT_SENTENCE_SILENCE})",
    )
    parser.add_argument(
        "--data-dir",
        "--data_dir",
        action="append",
        help="Data directory to check for downloaded models (default: current directory)",
    )
    parser.add_argument(
        "--download-dir",
        "--download_dir",
        help="Directory to download voices into (default: first data dir)",
    )
    parser.add_argument(
        "--update-voices",
        action="store_true",
        help="Download latest voices.json during startup",
    )
    parser.add_argument(
        "--debug", action="store_true", help="Print DEBUG messages to console"
    )
    args = parser.parse_args()
    check_scale_args(parser, args)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)
    _LOGGER.debug(args)

    _warn_if_public_bind(args.host)

    model_arg = args.model
    model_path = Path(args.model)
    if not model_path.exists():
        # The working directory is read only here, when a voice is looked up,
        # and not as a parse-time default, so that --help works from a
        # deleted one (#784).
        args.data_dir = data_dirs_with_cwd(args.data_dir)
        if not args.download_dir:
            args.download_dir = args.data_dir[0]
        voices_info = get_voices(args.download_dir, update_voices=args.update_voices)
        aliases_info: dict[str, Any] = {}
        for voice_info in voices_info.values():
            for voice_alias in voice_info.get("aliases", []):
                aliases_info[voice_alias] = {"_is_alias": True, **voice_info}
        voices_info.update(aliases_info)
        ensure_voice_exists(args.model, args.data_dir, args.download_dir, voices_info)
        args.model, args.config = find_voice(args.model, args.data_dir)

    # Usage notice for models with terms (docs/reference/model-resolution.md §9)
    print_model_notice(model_arg, args.model)

    try:
        try:
            voice = PiperVoice.load(
                args.model, config_path=args.config, use_cuda=args.cuda
            )
        except (OSError, ValueError) as exc:
            if isinstance(exc, ValueError) and str(exc).startswith("piper-plus: "):
                raise
            # As ``python -m piper_plus``: a config.json that is missing,
            # unreadable or not JSON is named by its one line
            # (inference-input-contract.toml [config_file]); anything else
            # is raised as it is.
            load_config_json(args.config or default_config_path(args.model))
            raise
    except ValueError as exc:
        # A load error such as ``piper-plus: speaker_embedding: dim-unknown``
        # is one stderr line and exit 1, as in ``python -m piper_plus``.
        message = str(exc)
        if not message.startswith("piper-plus: "):
            raise
        print(message.splitlines()[0], file=sys.stderr)
        sys.exit(1)
    if args.speaker is not None:
        # --speaker before serving: negative, past int64 or >= num_speakers
        # (num_speakers > 1) is one line and exit 1 ([speaker_id]).
        try:
            check_speaker_id(args.speaker, voice.config.num_speakers)
        except ValueError as exc:
            print(f"{exc} [--speaker]", file=sys.stderr)
            sys.exit(1)
    synthesize_args: dict[str, Any] = {
        "speaker_id": args.speaker,
        "length_scale": args.length_scale,
        "noise_scale": args.noise_scale,
        "noise_w": args.noise_w,
        "sentence_silence": args.sentence_silence,
    }

    app = create_app(voice, synthesize_args)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
