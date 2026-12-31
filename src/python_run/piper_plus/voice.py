import io
import itertools
import json
import logging
import os
import platform
import sys
import wave
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .ort_import import import_onnxruntime


try:
    onnxruntime = import_onnxruntime()
except ImportError as exc:
    raise ImportError(
        'Select an ONNX Runtime provider: install "piper-plus[cpu]" or "piper-plus[gpu]" in a clean environment.'
    ) from exc

from .config import (
    DEFAULT_LENGTH_SCALE,
    DEFAULT_NOISE_SCALE,
    DEFAULT_NOISE_W,
    SPEAKER_EMBEDDING_ERROR_PREFIX,
    PhonemeType,
    PiperConfig,
    resolve_speaker_embedding_dim,
    session_speaker_embedding_dim,
)
from .const import BOS, DEFAULT_SENTENCE_SILENCE, EOS, PAD
from .inference_config import (
    NO_LANGUAGE_MAP_WARNING_ATTR,
    check_text_language_without_map,
    resolve_language,
)
from .inline_phonemes import (
    assemble_inline_phonemes,
    has_inline_phonemes,
    parse_inline_phonemes,
)
from .input_checks import (
    check_language_id,
    check_loaded_config,
    check_speaker_id,
    parse_speaker_embedding_values,
)
from .phonemize.prosody import ProsodyPhonemes, ProsodyRow, prosody_of
from .phonemize.ssml import SSMLParser, is_ssml_envelope
from .phonemize.token_mapper import FIXED_PUA_MAPPING
from .scales import validate_scales
from .text_sanitize import strip_control_chars
from .timing import (
    SPECIAL_PHONEME_IDS as _SPECIAL_PHONEME_IDS,
    PhonemeTimingInfo,
    TimingResult,
    build_phoneme_id_reverse_map,
    durations_to_timing,
)
from .util import audio_float_to_int16


_LOGGER = logging.getLogger(__name__)

_MAX_INTRA_THREADS = 4
_MAX_MACOS_ARM64_INTRA_THREADS = 8


def _get_env_intra_thread_limit() -> int:
    """Return the explicit CPU thread limit for the current platform."""
    if sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
        return _MAX_MACOS_ARM64_INTRA_THREADS
    return _MAX_INTRA_THREADS


# Languages written in Latin script; one of them reads all Latin text.
_LATIN_LANGUAGES = frozenset({"en", "es", "fr", "pt", "sv"})

# Short-text mitigation constants (keep in sync with other runtimes — see
# docs/spec/short-text-contract.toml).
#
# Threshold note (issue #356): docs originally claimed VITS becomes unstable
# below ~40 phoneme IDs. Empirical measurements on the tsukuyomi 6lang
# model show a much lower true threshold — synthesis is stable at 8 IDs and
# weakens only below ~7. Setting MIN_PHONEME_IDS too high triggers Strategy
# A on already-stable inputs (e.g. 「こんにちは。」= 22 IDs), and the pad
# tokens leak as audible artifacts that post-trim cannot fully remove. We
# pick 15 as a conservative middle ground: roughly 2× the measured stable
# minimum, still well below typical short utterances like 「こんにちは。」.
# 16-bit mono PCM: the WAV writer is configured with setsampwidth(2) /
# setnchannels(1), so one sample is two bytes on every path here.
_BYTES_PER_SAMPLE = 2

MIN_PHONEME_IDS = 15

# Minimum body length (excluding BOS/EOS) for Strategy A to kick in.
# When the body is shorter than this (e.g. 「あ。」 with body of 2 IDs),
# padding-to-body ratio explodes and the pad tokens dominate over the
# actual content even with durations-based trim — bypassing Strategy A
# entirely produces a more natural single-phoneme utterance than padding
# does. The raw VITS output for tiny inputs is degraded but bounded;
# users invoking such inputs presumably accept that limitation.
MIN_BODY_FOR_STRATEGY_A = 3

SHORT_TEXT_CHARS = 10
SILENCE_PAD_MS = 300

# Monotonic sequence for optimized-model cache temp names.
#
# Uniqueness needs two parts: the pid separates processes, this counter
# separates writers WITHIN one process. Neither a timestamp nor a truncated
# UUID is sufficient on its own -- a nanosecond clock returned the same value
# for two consecutive calls in the Rust port (measured), and uuid4().hex[:8] is
# only 32 bits, which collided 6 times in 200_000 draws. `next()` on
# itertools.count is atomic.
_TEMP_CACHE_SEQ = itertools.count()

TRIM_THRESHOLD_RMS = 0.01
TRIM_MIN_SAMPLES = 2205  # 22050 Hz * 0.1 s

# Phase 1 of issue #383: parallelize G2P across sentences. The ORT inference
# itself is unchanged — only the per-sentence phonemize() call is run in a
# ThreadPoolExecutor when there are 2+ sentences. The benchmark in
# tools/benchmark/issue-383/ shows G2P accounts for 19~26% of total cold-cache
# latency on multi-sentence inputs, so this is the dominant low-risk win.
#
# Auto cap is 4 because (a) the process-level ORT session uses ~4 intra-op
# threads which we do not want to oversubscribe, and (b) most G2P backends
# wrap C code (pyopenjtalk-plus, pypinyin) where 2~4 threads already saturate
# the available work given GIL handoffs around C calls. Setting
# ``PIPER_PLUS_G2P_PARALLELISM=1`` restores the pre-issue-383 strictly-serial path
# for users who hit a thread-safety issue in a third-party G2P backend.
_G2P_AUTO_PARALLELISM_CAP = 4

# Strategy B: noise floor multipliers for short sequences. The contract gate
# (scripts/check_short_text_contract.py) requires named constants so the
# values can be drift-checked against [scales] in
# docs/spec/short-text-contract.toml; do not inline.
NOISE_SCALE_MIN_RATIO = 0.5
NOISE_W_MIN_RATIO = 0.4


def _resolve_g2p_parallelism(n_sentences: int) -> int:
    """Resolve effective G2P parallelism for phonemize().

    Returns ``1`` to take the strictly-serial path (zero ThreadPoolExecutor
    overhead). Returns ``>= 2`` to use ``ThreadPoolExecutor.map`` with the
    given worker count.

    Resolution order:
        * ``PIPER_PLUS_G2P_PARALLELISM=1``: force serial.
        * ``PIPER_PLUS_G2P_PARALLELISM=N`` (N >= 2): force N workers (capped at
        ``n_sentences``).
        * Otherwise (auto): ``min(n_sentences, max(2, cores // 2),
        _G2P_AUTO_PARALLELISM_CAP)``. Falls back to 1 when ``n_sentences <= 1``.
    """
    raw = os.environ.get("PIPER_PLUS_G2P_PARALLELISM", "").strip()
    if raw:
        try:
            n = int(raw)
        except ValueError:
            _LOGGER.warning(
                "Ignoring invalid PIPER_PLUS_G2P_PARALLELISM=%r; falling back to auto",
                raw,
            )
        else:
            if n <= 1:
                return 1
            return max(1, min(n, n_sentences))

    if n_sentences <= 1:
        return 1

    try:
        cores = len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        cores = os.cpu_count() or 2

    return max(1, min(n_sentences, max(2, cores // 2), _G2P_AUTO_PARALLELISM_CAP))


def _map_sentences(
    fn,
    sentences: list[str],
    parallelism: int,
):
    """Apply ``fn`` to each sentence, optionally in parallel.

    Uses ``ThreadPoolExecutor.map`` for parallelism>=2 to preserve sentence
    order in the output. Returns a list with one result per sentence.
    """
    if parallelism <= 1 or len(sentences) <= 1:
        return [fn(s) for s in sentences]

    from concurrent.futures import ThreadPoolExecutor  # local import: cheap

    with ThreadPoolExecutor(max_workers=parallelism) as pool:
        return list(pool.map(fn, sentences))


def is_short_text(text: str) -> bool:
    """Return True iff ``text`` qualifies for Strategy C silence padding.

    Mirror of the inline check in :py:meth:`PiperVoice.synthesize_stream_raw`.
    Exposed at module scope so tests can exercise the canonical decision
    without re-implementing the rule (see test_short_text_mitigation.py:
    ``TestShortTextDetection``). SSML payloads always bypass Strategy C: an
    input is SSML here when :meth:`SSMLParser.is_ssml` detects it (leading
    Unicode White_Space, then ``<speak`` followed by White_Space or ``>``;
    #1092 / #1080). ``<speaker>`` and a bare ``<speak`` are plain text.
    Empty and whitespace-only text is short (#1084).
    """
    if SSMLParser.is_ssml(text):
        return False
    non_space = sum(1 for c in text if not c.isspace())
    return non_space <= SHORT_TEXT_CHARS


# Optional: use shared ORT utilities when piper_train is available. The
# warmup is always the inline one below, which feeds the speaker_embedding
# width resolved from the config (Issue #1082).
try:
    from piper_train.ort_utils import (
        create_session_with_cache as _shared_create_session_with_cache,
    )

    _HAS_SHARED_ORT_UTILS = True
except (ImportError, OSError):
    # OSError: piper_train imports torch, whose import fails with
    # FileNotFoundError from a deleted working directory (inspect resolves a
    # relative module path with getcwd). The inline session is used then, so
    # the runtime still starts there (#784).
    _HAS_SHARED_ORT_UTILS = False

# Multi-character phoneme to PUA character mapping — derived from token_mapper
# to guarantee consistency across the codebase.
MULTI_CHAR_TO_PUA = {k: chr(v) for k, v in FIXED_PUA_MAPPING.items()}


# docs/spec/onnx-io-signature.toml [runtime_feed] audio_dtype_error,
# audio_missing_error, durations_dtype_warning and
# speaker_embedding_width_error.
OUTPUT_WRONG_DTYPE_ERROR = "piper-plus: output: wrong-dtype"
OUTPUT_MISSING_ERROR = "piper-plus: output: missing"
DURATIONS_WRONG_DTYPE_WARNING = "piper-plus: durations: wrong-dtype"
SPEAKER_EMBEDDING_WRONG_DIM_ERROR = f"{SPEAKER_EMBEDDING_ERROR_PREFIX}wrong-dim"

# The audio and durations outputs, read by name ([runtime_feed]
# read_outputs_by_name).
AUDIO_OUTPUT_NAME = "output"
DURATIONS_OUTPUT_NAME = "durations"


def _graph_input_names(session: Any) -> set[str]:
    return {inp.name for inp in session.get_inputs()}


def fill_declared_inputs(
    session: Any,
    feed: dict[str, np.ndarray],
    *,
    speaker_id: int | None = None,
    language_id: int | None = None,
    speaker_embedding: np.ndarray | None = None,
    input_names: set[str] | None = None,
    speaker_embedding_dim: int | None = None,
    num_speakers: int | None = None,
) -> None:
    """Add ``sid`` / ``lid`` / ``speaker_embedding`` / mask as the graph declares.

    ``docs/spec/onnx-io-signature.toml`` ``[runtime_feed]``:

    - ``sid`` whenever declared (also with an embedding): *speaker_id*, else 0.
      Not gated on the config's ``num_speakers``.
    - ``lid`` whenever declared: *language_id*, else 0.
    - ``speaker_embedding`` when declared: *speaker_embedding*, else zeros of
      the width. The width is *speaker_embedding_dim*, resolved when the
      voice loaded (graph axis, else config.json's ``speaker_embedding_dim``:
      :func:`piper_plus.config.resolve_speaker_embedding_dim`); without it,
      the graph's static width (a dynamic axis then raises ``piper-plus:
      speaker_embedding: dim-unknown``).
    - ``speaker_embedding_mask`` only when declared: 1 with a caller
      embedding, 0 for the zero fallback. Current zero-shot exports do not
      declare it and never get it.

    A caller embedding whose size is not that width raises ``ValueError``
    starting with ``piper-plus:
    speaker_embedding: wrong-dim`` before the session runs (one that is not
    a flat array of finite numbers, ``piper-plus: speaker_embedding:
    wrong-dtype``); a graph without ``speaker_embedding`` ignores the
    embedding.

    The ids are checked before the session runs, whether or not the graph
    declares ``sid`` / ``lid`` (``inference-input-contract.toml``
    ``[speaker_id]``): a negative or past-int64 *speaker_id*, or one
    ``>= num_speakers`` when *num_speakers* (config.json's) is > 1, raises
    ``piper-plus: speaker_id: out-of-range``; a negative *language_id*
    ``piper-plus: language_id: out-of-range`` (onnxruntime's Gather would
    read a negative id from the end of the table).
    """
    names = input_names if input_names is not None else _graph_input_names(session)
    if speaker_id is not None:
        speaker_id = check_speaker_id(speaker_id, num_speakers)
    if language_id is not None:
        language_id = check_language_id(language_id)
    if "sid" in names:
        feed["sid"] = np.array(
            [speaker_id if speaker_id is not None else 0], dtype=np.int64
        )
    if "lid" in names:
        feed["lid"] = np.array(
            [language_id if language_id is not None else 0], dtype=np.int64
        )
    if "speaker_embedding" in names:
        dim = speaker_embedding_dim
        if dim is None:
            dim = resolve_speaker_embedding_dim(
                session_speaker_embedding_dim(session), None
            )
        if speaker_embedding is not None:
            feed["speaker_embedding"] = check_speaker_embedding_width(
                speaker_embedding, dim
            ).reshape(1, -1)
        else:
            feed["speaker_embedding"] = np.zeros((1, dim), dtype=np.float32)
    if "speaker_embedding_mask" in names:
        # Its own check, as piper_train.ort_utils feeds it: a graph that
        # declares the mask without speaker_embedding still gets it (1 only
        # for a caller embedding the graph takes).
        mask = int(speaker_embedding is not None and "speaker_embedding" in names)
        feed["speaker_embedding_mask"] = np.array([[mask]], dtype=np.int64)


def check_speaker_embedding_width(speaker_embedding: Any, width: int) -> np.ndarray:
    """*speaker_embedding* as flat float32, refused unless it has *width* values.

    *width* is the model's ``speaker_embedding`` width, resolved when the
    voice loaded.
    Raises ``ValueError`` starting with ``piper-plus: speaker_embedding:
    wrong-dim`` (``docs/spec/inference-input-contract.toml``
    ``[speaker_embedding.error_codes]``) instead of leaving the mismatch to
    onnxruntime; values that are not finite numbers (a string, a bool,
    ``None``, NaN, a nested list) raise ``piper-plus: speaker_embedding:
    wrong-dtype`` first.
    """
    emb = parse_speaker_embedding_values(speaker_embedding)
    if emb.size != width:
        raise ValueError(
            f"{SPEAKER_EMBEDDING_WRONG_DIM_ERROR} "
            f"(got {emb.size}, model expects {width})"
        )
    return emb


def check_audio_output_declared(output_names: Sequence[str]) -> None:
    """Raise ``piper-plus: output: missing`` when no output is named ``output``.

    No other output is read as the audio (``[runtime_feed]``
    ``audio_missing_error``).
    """
    if AUDIO_OUTPUT_NAME not in output_names:
        declared = ", ".join(output_names) or "none"
        raise ValueError(
            f"{OUTPUT_MISSING_ERROR}: the model has no output named "
            f"'{AUDIO_OUTPUT_NAME}' (outputs: {declared})"
        )


def read_audio_and_durations(
    output_names: Sequence[str],
    outputs: Sequence[Any],
    *,
    warn_durations: bool = True,
) -> "tuple[np.ndarray, np.ndarray | None]":
    """The ``output`` (audio) and ``durations`` tensors, read by name.

    ``docs/spec/onnx-io-signature.toml`` ``[runtime_feed]``:

    - no output named ``output``: ``ValueError`` starting with
      ``piper-plus: output: missing`` (no other output is read as the audio).
    - the audio must be float32; any other dtype raises ``ValueError``
      starting with ``piper-plus: output: wrong-dtype`` instead of
      reinterpreting the values (an FP16 output is not used as is).
    - ``durations`` is optional. One that is not float32 does not fail the
      synthesis: it is returned as ``None`` (no timing, no duration-based
      trim, as for a graph without durations) and, with *warn_durations*,
      a warning starting with ``piper-plus: durations: wrong-dtype`` is
      logged.
    """
    names = list(output_names)
    check_audio_output_declared(names)
    audio = np.asarray(outputs[names.index(AUDIO_OUTPUT_NAME)])
    if audio.dtype != np.float32:
        raise ValueError(
            f"{OUTPUT_WRONG_DTYPE_ERROR}: the audio output '{AUDIO_OUTPUT_NAME}' "
            f"is {audio.dtype}, expected float32"
        )
    durations = None
    if DURATIONS_OUTPUT_NAME in names:
        dur_idx = names.index(DURATIONS_OUTPUT_NAME)
        if dur_idx < len(outputs):
            durations = np.asarray(outputs[dur_idx])
            if durations.dtype != np.float32:
                if warn_durations:
                    _LOGGER.warning(
                        "%s: the durations output is %s, expected float32; "
                        "synthesizing without durations (no phoneme timing, "
                        "no duration-based trim)",
                        DURATIONS_WRONG_DTYPE_WARNING,
                        durations.dtype,
                    )
                durations = None
    return audio, durations


def _warmup_session(
    session: onnxruntime.InferenceSession,
    runs: int = 2,
    phoneme_length: int = 100,
    *,
    speaker_embedding_dim: int | None = None,
) -> None:
    """Inline warmup for python_run (cannot import piper_train.ort_utils).

    Keep in sync with piper_train.ort_utils.warmup_onnx_session().
    *speaker_embedding_dim* is the width resolved when the voice loaded
    (:func:`piper_plus.config.resolve_speaker_embedding_dim`); without it
    the graph's static width is used, and a dynamic width with no config
    value fails the (non-fatal) warmup.
    """
    if os.environ.get("PIPER_PLUS_DISABLE_WARMUP", "").lower() in ("1", "true", "yes"):
        return
    if runs <= 0:
        return
    try:
        phoneme_ids = np.full((1, phoneme_length), 8, dtype=np.int64)
        phoneme_ids[0, 0] = 1  # BOS
        phoneme_ids[0, -1] = 2  # EOS
        input_lengths = np.array([phoneme_length], dtype=np.int64)
        scales = np.array(
            [DEFAULT_NOISE_SCALE, DEFAULT_LENGTH_SCALE, DEFAULT_NOISE_W],
            dtype=np.float32,
        )

        input_names = _graph_input_names(session)
        inputs = {
            "input": phoneme_ids,
            "input_lengths": input_lengths,
            "scales": scales,
        }
        if "prosody_features" in input_names:
            inputs["prosody_features"] = np.zeros(
                (1, phoneme_length, 3), dtype=np.int64
            )
        # sid / lid = 0, a zero embedding of the resolved width and mask = 0
        # only when declared ([runtime_feed] of onnx-io-signature.toml).
        fill_declared_inputs(
            session,
            inputs,
            input_names=input_names,
            speaker_embedding_dim=speaker_embedding_dim,
        )

        output_names = [o.name for o in session.get_outputs()]
        # A graph without an "output" output, or a non-float32 audio output,
        # is logged below as a warmup failure (as the shared warmup does);
        # the model still loads and the first synthesis raises the error.
        check_audio_output_declared(output_names)
        for i in range(runs):
            results = session.run(output_names, inputs)
            if i == 0:
                read_audio_and_durations(output_names, results, warn_durations=False)

        _LOGGER.info("Warmup completed (%d runs)", runs)
    except Exception as e:
        _LOGGER.warning("Warmup failed (non-fatal): %s", e)


def _load_session_inline(
    model_path: str | Path,
    *,
    use_cuda: bool = False,
) -> onnxruntime.InferenceSession:
    """Create an InferenceSession using inline logic (no piper_train dependency).

    This is the fallback used when piper_train.ort_utils is not available.
    Keep in sync with piper_train.ort_utils.create_session_with_cache().
    """
    providers: list[str | tuple[str, dict[str, Any]]]
    if use_cuda:
        providers = [
            (
                "CUDAExecutionProvider",
                {"cudnn_conv_algo_search": "HEURISTIC"},
            )
        ]
    else:
        providers = ["CPUExecutionProvider"]

    # Keep in sync with piper_train.ort_utils.create_session_options()
    sess_options = onnxruntime.SessionOptions()
    sess_options.graph_optimization_level = (
        onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    sess_options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
    # ONNX Runtime's own log lines stay off stderr (fatal only): a run that
    # fails reaches the user once, as the CLI's "piper-plus: inference:
    # run-failed" line (docs/spec/output-file-contract.toml [ort_log]).
    sess_options.log_severity_level = 4

    # Thread settings: env var > auto-detect (sched_getaffinity > cpu_count)
    env_threads = os.environ.get("PIPER_PLUS_INTRA_THREADS")
    intra_threads: int | None = None
    if env_threads is not None:
        try:
            max_threads = (
                _get_env_intra_thread_limit() if not use_cuda else _MAX_INTRA_THREADS
            )
            intra_threads = max(1, min(int(env_threads), max_threads))
        except ValueError:
            _LOGGER.warning(
                "Ignoring invalid PIPER_PLUS_INTRA_THREADS=%r; using auto-detected thread count",
                env_threads,
            )

    if intra_threads is None:
        try:
            logical_cores = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            logical_cores = os.cpu_count() or 2
        intra_threads = min(logical_cores // 2 or 1, 4)

    sess_options.intra_op_num_threads = intra_threads
    sess_options.inter_op_num_threads = 1

    sess_options.enable_cpu_mem_arena = True
    sess_options.enable_mem_pattern = True
    sess_options.enable_mem_reuse = True

    # Dynamic block sizing: reduce latency variance (keep in sync with ort_utils)
    sess_options.add_session_config_entry("session.dynamic_block_base", "4")

    return _create_session_with_cache(
        model_path,
        sess_options,
        providers,
        device_label="cuda0" if use_cuda else "cpu",
    )


def _create_session_with_cache(
    model_path: str | Path,
    sess_options: onnxruntime.SessionOptions,
    providers: Sequence[str | tuple[str, dict[str, Any]]],
    *,
    device_label: str,
) -> onnxruntime.InferenceSession:
    """Create the session through the ``.{device_label}.opt.onnx`` cache.

    Shared by :func:`_load_session_inline` and ``piper_plus.api.engine``
    (issue #1078), so both honour ``PIPER_PLUS_DISABLE_CACHE`` and the
    ``[cache]`` rules of ``docs/spec/ort-session-contract.toml``.
    """
    # === Model cache logic: Keep in sync with piper_train.ort_utils.create_session_with_cache() ===
    _disable_cache = os.environ.get("PIPER_PLUS_DISABLE_CACHE", "").lower() in (
        "1",
        "true",
        "yes",
    )

    # resolve(strict=True) canonicalises the user-provided model_path and
    # rejects '..' traversal payloads early — also acts as a CodeQL
    # py/path-injection sanitiser barrier so downstream cache_path operations
    # are not flagged. Keep in sync with piper_train.ort_utils._build_cache_paths.
    model_p = Path(model_path).resolve(strict=True)
    cache_path = model_p.with_suffix(f".{device_label}.opt.onnx")
    sentinel_path = Path(str(cache_path) + ".ok")
    # Set when the published cache failed to load: the rebuild must replace it
    # even though both files are there (contract: on_load_failure).
    replace_published = False
    # Set only on the optimizing path below; bound here so the publish guard
    # cannot depend on `and` short-circuiting to stay defined.
    temp_cache_path: Path | None = None

    if _disable_cache:
        _LOGGER.info("Model cache disabled via PIPER_PLUS_DISABLE_CACHE")
        return onnxruntime.InferenceSession(
            str(model_path),
            sess_options=sess_options,
            providers=list(providers),
        )

    if cache_path.exists() and sentinel_path.exists():
        _LOGGER.info("Loading pre-optimized model from %s", cache_path)
        optimization_level = sess_options.graph_optimization_level
        sess_options.graph_optimization_level = (
            onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        )
        try:
            return onnxruntime.InferenceSession(
                str(cache_path),
                sess_options=sess_options,
                providers=list(providers),
            )
        except Exception as exc:
            # Do not delete the cache: another writer may have just published
            # it, and deleting it would race that writer. Load the original
            # model instead and publish the rebuilt cache over this one.
            _LOGGER.warning(
                "Could not load cached model %s: %s (loading the original model)",
                cache_path,
                exc,
            )
            sess_options.graph_optimization_level = optimization_level
            replace_published = True

    # A .opt.onnx without .ok is left alone. It may be a crashed write, but it
    # may also be another writer between its rename and its sentinel write;
    # deleting it then would leave a lone .ok. Readers only use the cache when
    # both files exist, and the publish below replaces the file by rename.
    #
    # Point ORT at a per-writer TEMP path, never at cache_path itself. Two
    # sessions created concurrently for the same model would otherwise ask ORT
    # to write the same file at once; on Windows the second open is denied and
    # the constructor throws (issue #686). The sentinel cannot help, because it
    # is written AFTER the file and so cannot protect the file while it is
    # being produced. Contract: [cache.concurrency].
    temp_cache_path = Path(
        f"{cache_path}.{os.getpid()}.{next(_TEMP_CACHE_SEQ):08x}.tmp"
    )
    try:
        sess_options.optimized_model_filepath = str(temp_cache_path)
    except Exception as exc:
        _LOGGER.warning(
            "Could not set optimized model path %s: %s (continuing without cache)",
            temp_cache_path,
            exc,
        )
        temp_cache_path = None

    session = onnxruntime.InferenceSession(
        str(model_path),
        sess_options=sess_options,
        providers=list(providers),
    )

    # Publish the cache: rename the temp onto cache_path, then write the
    # sentinel. Rename within one directory is atomic on POSIX and on Windows,
    # so a concurrent reader sees either the old complete file or the new
    # complete one, never a partial write. Stand down only when another writer
    # has already published a complete cache (both files) and this writer is
    # not replacing one that failed to load; a lone .ok or a lone .opt.onnx is
    # overwritten so the pair heals.
    if temp_cache_path is not None and temp_cache_path.exists():
        if not replace_published and cache_path.exists() and sentinel_path.exists():
            # Normal under concurrent loads, so not a warning: a reader may
            # hold the published file open, and replacing it is what denies
            # that reader on Windows.
            _LOGGER.debug(
                "Optimized model cache %s is already published; "
                "discarding this writer's copy",
                cache_path,
            )
            _discard_temp_cache(temp_cache_path)
        else:
            try:
                os.replace(temp_cache_path, cache_path)
                sentinel_path.write_text("ok")
                _LOGGER.info("Cache sentinel written: %s", sentinel_path)
            except OSError as exc:
                # Losing the race is not an error: another writer holds the
                # destination open (Windows denies the replace). The session
                # in hand was built from the original model and is correct
                # either way.
                _LOGGER.warning(
                    "Could not publish optimized model cache %s: %s (continuing)",
                    cache_path,
                    exc,
                )
                _discard_temp_cache(temp_cache_path)

    return session


def _discard_temp_cache(temp_cache_path: Path) -> None:
    """Remove this writer's own temp; never the shared cache."""
    try:
        temp_cache_path.unlink()
    except OSError:
        # Best effort: a temp left behind only wastes disk. It is never read
        # (readers need .opt.onnx and .ok), and losing it must not fail a
        # session that already loaded.
        pass


_PUA_TO_TOKEN = {pua: token for token, pua in MULTI_CHAR_TO_PUA.items()}

# The Japanese G2P ends a sentence with one of these (``$`` for a statement,
# a question marker for a question). For openjtalk models it is the last ID,
# the EOS; ``piper_train.preprocess`` also ends a question with its marker.
_JA_SENTENCE_END_MARKERS = frozenset(
    {EOS, "?"} | {MULTI_CHAR_TO_PUA[m] for m in ("?!", "?.", "?~")}
)
# Compound question markers whose second character is not a sentence
# terminator. The splitter keeps a run of terminators ("?!", "？。") in one
# sentence (Issue #1079), but still ends the sentence before the "~" of
# "?~", so the merge below joins it. A marker that starts with "～" never
# meets a boundary at all.
_JA_COMPOUND_QUESTION_MARKERS = frozenset({"?~", "？～"})


def _has_japanese_kana(text: str) -> bool:
    """Return whether ``text`` contains Japanese kana script characters."""
    return any(
        "\u3040" <= char <= "\u30ff"
        or "\u31f0" <= char <= "\u31ff"
        or "\uff65" <= char <= "\uff9f"
        for char in text
    )


def _merge_japanese_compound_markers(
    config: PiperConfig,
    text: str,
    sentences: list[str],
    language_id: int | None,
) -> list[str]:
    """Keep Japanese compound question markers in one G2P sentence.

    The shared text splitter ends a sentence at a run of terminators, so
    ``?!`` and ``？。`` already stay in one sentence (Issue #1079). ``~``
    is not a terminator, so ``?~`` and ``？～`` are still split after the
    question mark, while Japanese G2P reads them as one EOS token. Merge
    only for multilingual and bilingual voices, leaving the cross-runtime
    splitter contract intact.
    """
    if config.phoneme_type not in (
        PhonemeType.MULTILINGUAL,
        PhonemeType.BILINGUAL,
    ):
        return sentences

    is_japanese = _has_japanese_kana(text)
    language_id_map = config.language_id_map or {}
    if not is_japanese and language_id is not None:
        is_japanese = any(
            code == "ja" and lid == language_id for code, lid in language_id_map.items()
        )
    if not is_japanese:
        return sentences

    spans: list[tuple[int, int]] = []
    search_from = 0
    for sentence in sentences:
        start = text.find(sentence, search_from)
        if start < 0:
            return sentences
        end = start + len(sentence)
        spans.append((start, end))
        search_from = end

    merged: list[str] = []
    for index, sentence in enumerate(sentences):
        if (
            merged
            and sentence
            and merged[-1]
            and _has_japanese_kana(merged[-1])
            and spans[index - 1][1] == spans[index][0]
            and merged[-1][-1] + sentence[0] in _JA_COMPOUND_QUESTION_MARKERS
        ):
            # Consume only the adjacent marker. The splitter puts the
            # text after it in the same chunk, because ``~`` is not a
            # terminator (for example ``?~Next.``).
            merged[-1] += sentence[0]
            if len(sentence) > 1:
                merged.append(sentence[1:])
        else:
            merged.append(sentence)
    return merged


class _CoreSynthesis(tuple):
    """``(audio_bytes, durations, original_phoneme_ids)`` of one inference.

    A plain 3-tuple to callers that unpack it, with what the phoneme timing
    also needs as attributes (``docs/spec/phoneme-timing-contract.toml``
    ``[calculation.post_trim_offset]``):

    - ``ids_fed``: the ids the model was fed (after Strategy A padding);
      ``durations`` has one value per entry.
    - ``front_trim_samples``: samples the post-trim cut from the start of the
      model's audio.
    """

    ids_fed: list[int]
    front_trim_samples: int

    def __new__(
        cls,
        audio_bytes: bytes,
        durations: "np.ndarray | None",
        original_phoneme_ids: list[int],
        ids_fed: list[int],
        front_trim_samples: int,
    ) -> "_CoreSynthesis":
        obj = super().__new__(cls, (audio_bytes, durations, original_phoneme_ids))
        obj.ids_fed = ids_fed
        obj.front_trim_samples = front_trim_samples
        return obj


def _intersperse_phoneme_ids(
    phoneme_ids: list[int], id_map: dict[str, list[int]], eos_token: str = EOS
) -> list[int]:
    """``BOS, PAD, (id, PAD)..., EOS``: the multilingual training layout.

    An ID that is itself PAD (the pause ``_``) gets no extra PAD. Same rule
    as ``_post_process_ids`` in
    ``src/python/piper_train/tools/prepare_multilingual_dataset.py`` and
    ``PiperEncoder._post_process`` in ``piper_plus_g2p``, which the runtime
    does not depend on; ``src/python/tests/test_runtime_phoneme_ids_parity.py``
    gives them and this function the same phonemes (Issue #1068).
    ``eos_token`` is looked up as ``PiperEncoder`` does: a token that is not
    in the map falls back to ``$``.
    """
    pad_ids = id_map.get(PAD, [0])
    bos_ids = id_map.get(BOS)
    eos_ids = id_map.get(eos_token, id_map.get(EOS))

    ids: list[int] = []
    for phoneme_id in phoneme_ids:
        ids.append(phoneme_id)
        if phoneme_id not in pad_ids:
            ids.extend(pad_ids)

    if bos_ids:
        ids = list(bos_ids) + [pad_ids[0]] + ids
    if eos_ids:
        ids = ids + list(eos_ids)
    return ids


def _lookup_phoneme_ids_and_rows(
    phonemes: list[str],
    rows: "Sequence[ProsodyRow]",
    id_map: dict[str, list[int]],
) -> tuple[list[int], list[ProsodyRow]]:
    """Phonemes to their ids, and the prosody row of each id.

    A phoneme missing from the map is dropped with its row; a phoneme with
    several ids gives its row to each, as
    ``piper_train.tools.prepare_multilingual_dataset`` (the 6-language
    training data) and the C++ / C# runtimes do.
    """
    ids: list[int] = []
    id_rows: list[ProsodyRow] = []
    for phoneme, row in zip(phonemes, rows, strict=True):
        if phoneme not in id_map:
            _LOGGER.warning("Missing phoneme from id map: %s", phoneme)
            continue
        ids.extend(id_map[phoneme])
        id_rows.extend([row] * len(id_map[phoneme]))
    return ids, id_rows


def _intersperse_rows(
    phoneme_ids: list[int],
    rows: "Sequence[ProsodyRow]",
    id_map: dict[str, list[int]],
    eos_token: str = EOS,
) -> list[ProsodyRow]:
    """The rows of :func:`_intersperse_phoneme_ids`: None on BOS, PAD, EOS."""
    pad_ids = id_map.get(PAD, [0])
    bos_ids = id_map.get(BOS)
    eos_ids = id_map.get(eos_token, id_map.get(EOS))

    out: list[ProsodyRow] = []
    for phoneme_id, row in zip(phoneme_ids, rows, strict=True):
        out.append(row)
        if phoneme_id not in pad_ids:
            out.extend([None] * len(pad_ids))

    if bos_ids:
        out = [None] * (len(bos_ids) + 1) + out
    if eos_ids:
        out = out + [None] * len(eos_ids)
    return out


def _phonemes_to_ids_and_rows(
    config: PiperConfig, phonemes: list[str]
) -> tuple[list[int], list[list[int]] | None]:
    """``PiperVoice.phonemes_to_ids`` and the ``prosody_features`` rows of the ids.

    The rows are the A1/A2/A3 the G2P gave each phoneme (the ``prosody`` of
    a :class:`~piper_plus.phonemize.prosody.ProsodyPhonemes`), on every id of
    the phoneme. BOS, PAD, EOS and phonemes without a value get
    ``[0, 0, 0]``: the layout of the training data. ``None`` when
    ``phonemes`` carries no prosody; the model then reads zeros.
    """
    id_map = config.phoneme_id_map
    japanese_eos = getattr(phonemes, "eos", EOS)
    body = list(phonemes)
    rows = prosody_of(phonemes)
    body_rows: list[ProsodyRow] = list(rows) if rows is not None else [None] * len(body)
    if body and body[0] == BOS:
        body = body[1:]
        body_rows = body_rows[1:]

    if config.phoneme_type == PhonemeType.OPENJTALK:
        body_ids, id_rows = _lookup_phoneme_ids_and_rows(body, body_rows, id_map)
        ids = list(id_map[BOS]) + body_ids
        id_rows = [None] * len(id_map[BOS]) + id_rows
        ends_with_eos = (
            bool(body) and body[-1] in _JA_SENTENCE_END_MARKERS and body[-1] in id_map
        )
        if not ends_with_eos:
            ids.extend(id_map[EOS])
            id_rows.extend([None] * len(id_map[EOS]))
    else:
        if body and body[-1] == EOS:
            body = body[:-1]
            body_rows = body_rows[:-1]
        # piper_train.preprocess looks the EOS up before the PUA mapping:
        # "?!", "?." and "?~" are not keys of the id map, so those
        # questions end with "$" there (the marker is dropped); only "?"
        # is the EOS.
        eos_token = _PUA_TO_TOKEN.get(japanese_eos, japanese_eos)
        body_ids, body_id_rows = _lookup_phoneme_ids_and_rows(body, body_rows, id_map)
        ids = _intersperse_phoneme_ids(body_ids, id_map, eos_token)
        id_rows = _intersperse_rows(body_ids, body_id_rows, id_map, eos_token)

    if rows is None:
        return ids, None
    return ids, [[0, 0, 0] if row is None else list(row) for row in id_rows]


def _short_text_noise_scales(
    n_ids: int, noise_scale: float, noise_w: float
) -> tuple[float, float]:
    """Strategy B: lower ``noise_scale`` / ``noise_w`` for ``n_ids`` < MIN_PHONEME_IDS.

    ``n_ids`` is the length before Strategy A padding. ``length_scale`` is
    never changed (``docs/spec/short-text-contract.toml`` ``[scales]``).
    """
    if n_ids >= MIN_PHONEME_IDS:
        return noise_scale, noise_w
    ratio = max(0.0, min(n_ids / MIN_PHONEME_IDS, 1.0))
    return (
        noise_scale * max(NOISE_SCALE_MIN_RATIO, ratio),
        noise_w * max(NOISE_W_MIN_RATIO, ratio),
    )


def _pad_phoneme_ids(
    phoneme_ids: list[int],
    pad_id: int,
    min_length: int = MIN_PHONEME_IDS,
    min_body: int = MIN_BODY_FOR_STRATEGY_A,
) -> tuple[list[int], bool, int, int]:
    """Pad short phoneme_ids with silence tokens after BOS and before EOS.

    Returns ``(padded_ids, was_padded, front_pad, back_pad)`` where
    ``front_pad`` / ``back_pad`` are the numbers of pad tokens inserted
    after BOS and before EOS respectively (both 0 when no padding occurred).

    Skips padding entirely when the body (i.e. ``phoneme_ids`` excluding
    BOS/EOS) has fewer than ``min_body`` IDs. With such tiny bodies the
    padding-to-body ratio becomes so high that pad-token audio dominates
    the actual content; raw VITS output is preferable in that regime.
    """
    body_len = len(phoneme_ids) - 2  # exclude BOS / EOS
    if body_len < min_body:
        return phoneme_ids, False, 0, 0
    if len(phoneme_ids) >= min_length:
        return phoneme_ids, False, 0, 0

    needed = min_length - len(phoneme_ids)
    front = needed // 2
    back = needed - front

    # phoneme_ids: [BOS, ...phonemes..., EOS]
    bos = phoneme_ids[:1]
    body = phoneme_ids[1:-1]
    eos = phoneme_ids[-1:]

    padded = bos + [pad_id] * front + body + [pad_id] * back + eos
    return padded, True, front, back


# Maximum EOS duration (in frames) preserved during Strategy A trim.
# VITS tends to predict an inflated EOS duration under the padded context
# and emits an audible artifact ("こんにちはだぁ" instead of "こんにちは" —
# kun432 氏 issue #356 試聴フィードバック). Empirically, even modest
# clamping (6 frames) leaves a recognisable tail. Default to 0 so the
# entire EOS region is dropped along with the back padding; the unpadded
# PyPI 1.11.0 path keeps a similar tail but with no audible artifact, so
# losing it here is acceptable.
TRIM_EOS_MAX_FRAMES = 0


def _padding_trim_range(
    n_samples: int,
    durations: np.ndarray | None,
    front_pad: int,
    back_pad: int,
    hop_size: int,
    eos_max_frames: int = TRIM_EOS_MAX_FRAMES,
) -> tuple[int, int] | None:
    """``(start, end)`` of the samples :func:`_trim_padding_by_durations` keeps.

    ``None`` when the trim does not apply (no padding, no durations, a
    non-positive hop, too few durations, or a range that would keep
    nothing) and the audio is returned unchanged. ``start`` is what the
    trim cuts from the front, which the phoneme timing of the unit is
    shifted by (``docs/spec/phoneme-timing-contract.toml``
    ``[calculation.post_trim_offset]``).
    """
    if front_pad <= 0 and back_pad <= 0:
        return None
    if durations is None or hop_size <= 0:
        return None

    durations_1d = np.asarray(durations).reshape(-1)
    expected_len = 1 + front_pad + back_pad + 1  # BOS + pads + EOS
    if durations_1d.size < expected_len:
        return None

    # BOS + front padding samples (stripped).
    #
    # No `front_pad > 0` gate: the slice is durations[0 : 1 + front_pad],
    # which is durations[0:1] = BOS even at front_pad == 0, so the BOS region
    # comes off either way. C++ / Rust / Go / C# all run their loop once and
    # remove it; gating here made Python the only runtime that kept it, which
    # the C++ comment ("so every runtime produces byte-equal output")
    # explicitly denied (issue #688).
    front_samples = int(durations_1d[0 : 1 + front_pad].sum() * hop_size)

    # Back padding samples + EOS excess (over eos_max_frames) samples.
    back_pad_samples = (
        int(durations_1d[-(1 + back_pad) : -1].sum() * hop_size) if back_pad > 0 else 0
    )
    eos_frames = float(durations_1d[-1])
    eos_excess_frames = max(0.0, eos_frames - float(eos_max_frames))
    back_samples = back_pad_samples + int(eos_excess_frames * hop_size)

    start = max(0, front_samples)
    end = max(start, n_samples - back_samples)
    if start >= n_samples or end <= 0 or start >= end:
        return None
    return start, end


def _trim_padding_by_durations(
    audio: np.ndarray,
    durations: np.ndarray,
    front_pad: int,
    back_pad: int,
    hop_size: int,
    eos_max_frames: int = TRIM_EOS_MAX_FRAMES,
) -> np.ndarray:
    """Trim Strategy A padding using model durations (precise method).

    The padded sequence layout is::

        [BOS, pad×front_pad, ...body..., pad×back_pad, EOS]

    Each ``durations[i]`` is the frame count VITS assigned to phoneme ``i``.
    Multiplying the pad-token frame counts by ``hop_size`` gives the exact
    number of audio samples generated for the padding, which can be sliced
    off without relying on RMS thresholds.

    Trimming policy (issue #356):

    * **BOS + front padding**: stripped completely. VITS produces an
        audible "あ" at the start under the padded context.
    * **Back padding**: stripped completely.
    * **EOS**: keep only the first ``eos_max_frames`` frames (default
        ``TRIM_EOS_MAX_FRAMES`` = 0, i.e. drop the entire EOS region).
        0 was chosen empirically because even modest clamping (6 frames)
        left an audible "だぁ"-like tail under the padded context. Callers
        can pass a larger value to preserve a natural utterance tail.

    Returns ``audio`` unchanged when inputs are inconsistent.
    """
    kept = _padding_trim_range(
        len(audio), durations, front_pad, back_pad, hop_size, eos_max_frames
    )
    if kept is None:
        return audio
    return audio[kept[0] : kept[1]]


def _trim_eos_region(
    audio: np.ndarray,
    durations: np.ndarray,
    hop_size: int,
    eos_max_frames: int = TRIM_EOS_MAX_FRAMES,
) -> np.ndarray:
    """Trim the EOS region from the tail of an audio buffer (Issue #499).

    Why: ``VitsModel.infer()`` expands attention using ``ceil(w)`` but
    exposes the raw float ``w`` as the ``durations`` output. The EOS
    frame(s) generated under the ``ceil`` expansion carry decoder leakage
    that sounds like the final syllable was repeated — clearly audible on
    fine-tuned models such as ``piper-plus-tsukuyomi-chan`` (Issue #499).

    ``_trim_padding_by_durations`` already drops the EOS region when
    Strategy A short-text padding was applied. This helper applies the
    same drop to **every** inference path so long-text outputs are not
    left with the audible doubled tail.

    How to apply: trims ``max(0, ceil(durations[-1]) - eos_max_frames)
    * hop_size`` samples from the end of ``audio``. With the default
    ``TRIM_EOS_MAX_FRAMES = 0`` the entire EOS region is dropped.

    Returns ``audio`` unchanged when inputs are inconsistent (empty
    durations, non-positive ``hop_size``, or the trim would consume the
    whole buffer).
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


def _rms_trim_range(
    audio: np.ndarray,
    threshold_rms: float = TRIM_THRESHOLD_RMS,
    window: int = 256,
    min_samples: int = TRIM_MIN_SAMPLES,
) -> tuple[int, int]:
    """``(start, end)`` of the samples :func:`_trim_silence` keeps.

    The canonical RMS trim of ``docs/spec/short-text-contract.toml``
    ``[trim]`` (``rms_window = "non_overlapping_drop_remainder"``): *audio*
    is the peak-normalised int16 audio, read as ``s / 32768``; the windows
    are the ``len // window`` non-overlapping blocks from 0 (the remainder
    is never measured); a window is sound when its RMS is above
    *threshold_rms*. Every runtime matches the cases of
    ``tests/fixtures/short_text/rms_trim_cases.json`` (#1084).
    """
    n = len(audio)
    if n <= min_samples:
        return 0, n

    float_audio = np.asarray(audio).astype(np.float32) / 32768.0
    n_windows = n // window

    if n_windows == 0:
        return 0, n

    # Compute per-window RMS
    truncated = float_audio[: n_windows * window].reshape(n_windows, window)
    rms = np.sqrt(np.mean(truncated**2, axis=1))

    # Find first and last window above threshold
    above = np.where(rms > threshold_rms)[0]
    if len(above) == 0:
        return 0, min_samples

    start_sample = int(above[0]) * window
    end_sample = min((int(above[-1]) + 1) * window, n)

    length = end_sample - start_sample
    if length < min_samples:
        center = (start_sample + end_sample) // 2
        start_sample = max(0, center - min_samples // 2)
        end_sample = min(n, start_sample + min_samples)
        start_sample = max(0, end_sample - min_samples)

    return start_sample, end_sample


def _apply_post_trim(
    audio: np.ndarray,
    durations: np.ndarray | None,
    was_padded: bool,
    front_pad: int,
    back_pad: int,
    hop_size: int,
) -> np.ndarray:
    """Strategy A / issue #499 post-trim of the peak-normalised int16 audio.

    The audio is normalised over the whole model output first and cut
    afterwards, so a peak in the cut part still sets the level of the kept
    part (docs/spec/short-text-contract.toml ``[trim]``; shared cases:
    tests/fixtures/short_text/post_trim_cases.json).

    * Padded input: the durations-based trim, or the RMS trim when the model
      has no durations output (older VITS exports).
    * Unpadded input with durations: the EOS-region trim. VITS expands
      attention with ceil(w) but exposes raw w as durations, so the EOS
      frame(s) carry decoder leakage that sounds like the final syllable was
      repeated (Tier 1 workaround for issue #499).
    """
    if was_padded:
        if durations is not None:
            return _trim_padding_by_durations(
                audio, durations, front_pad, back_pad, hop_size
            )
        return _trim_silence(audio)
    if durations is not None:
        return _trim_eos_region(audio, durations, hop_size)
    return audio


def _post_trim_front_samples(
    n_samples: int,
    durations: np.ndarray | None,
    was_padded: bool,
    front_pad: int,
    back_pad: int,
    hop_size: int,
) -> int:
    """Samples :func:`_apply_post_trim` cuts from the START of the audio.

    Only the durations-based trim of padded input cuts the front (BOS and
    the front pads). The EOS-region trim and the back cut shorten the tail;
    the RMS trim runs only without durations, where there is no timing.
    ``docs/spec/phoneme-timing-contract.toml`` ``[calculation.post_trim_offset]``.
    """
    if not was_padded or durations is None:
        return 0
    kept = _padding_trim_range(n_samples, durations, front_pad, back_pad, hop_size)
    return 0 if kept is None else kept[0]


def _trim_silence(
    audio: np.ndarray,
    threshold_rms: float = TRIM_THRESHOLD_RMS,
    window: int = 256,
    min_samples: int = TRIM_MIN_SAMPLES,
) -> np.ndarray:
    """Trim leading/trailing silence from int16 audio using windowed RMS.

    Fallback used when model durations are unavailable. Note that VITS pad
    tokens often produce voiced-looking audio (RMS > threshold), so this
    method is unreliable for Strategy A trimming; prefer
    :func:`_trim_padding_by_durations` whenever durations are present.
    The kept range is :func:`_rms_trim_range`.
    """
    start, end = _rms_trim_range(audio, threshold_rms, window, min_samples)
    return audio[start:end]


def _select_language(
    voice: "PiperVoice", language_id: int | None, language: str | None
) -> tuple[int | None, str | None]:
    """:meth:`PiperVoice._select_language`, a no-op without ``language``.

    A function so the paths without a code do not touch the voice (tests
    drive the methods with a stand-in ``self``).
    """
    if language_id is not None:
        # The public entry points refuse a negative id (or one that is not an
        # integer) before anything runs, with a map or without
        # (``piper-plus: language_id: out-of-range`` / ``wrong-dtype``).
        language_id = check_language_id(language_id)
    if not language:
        return language_id, None
    return voice._select_language(language_id, language)


def _phonemizer(
    voice: "PiperVoice", language_id: int | None, phonemizer_language: str | None
):
    """``voice._phonemize_one_factory`` for an id and a code's G2P language."""
    if phonemizer_language is None:
        return voice._phonemize_one_factory(language_id)
    return voice._phonemize_one_factory(
        language_id, phonemizer_language=phonemizer_language
    )


@dataclass
class PiperVoice:
    session: onnxruntime.InferenceSession
    config: PiperConfig
    speaker_embedding_dim: int | None = field(default=None, init=False)
    """Width of the model's ``speaker_embedding`` input, resolved from the
    graph and the config's ``speaker_embedding_dim`` when the voice is built
    (``None`` when the model has no such input)."""
    _warned_no_language_map: bool = field(default=False, init=False, repr=False)
    """Whether the no_map warning was logged (once per voice)."""

    def __post_init__(self) -> None:
        # Resolved once, when the voice is built: a dynamic width without a
        # config value, a config value that disagrees with the graph, or one
        # that is not a positive integer fails here (``piper-plus:
        # speaker_embedding: dim-unknown`` / ``config-dim-mismatch`` /
        # ``invalid-config-dim``) rather than at the first synthesis.
        if self.session is not None:
            self.speaker_embedding_dim = resolve_speaker_embedding_dim(
                session_speaker_embedding_dim(self.session),
                self.config.speaker_embedding_dim,
            )

    @staticmethod
    def load(
        model_path: str | Path,
        config_path: str | Path | None = None,
        use_cuda: bool = False,
    ) -> "PiperVoice":
        """Load an ONNX model and config.

        A config.json value of the wrong JSON type, or an integer outside its
        range, fails the load before the model is read: ``ValueError``
        ``piper-plus: config: wrong-dtype (<keypath> is <type>, expected
        <type>) [<config path>]`` / ``out-of-range (...) [<config path>]``
        (docs/spec/inference-input-contract.toml
        ``[config_file.wrong_dtype]``). A top level that is not an object is
        ``piper-plus: config: invalid-json (...)``.
        """
        if config_path is None:
            candidate = Path(f"{model_path}.json")
            if candidate.exists():
                config_path = candidate
            else:
                config_path = Path(model_path).parent / "config.json"

        with open(config_path, encoding="utf-8") as config_file:
            config_dict = json.load(config_file)
        check_loaded_config(config_dict, config_path)

        # Parsed before the session is built, so an unsupported phoneme_type
        # fails the load without loading the model (Issue #1082).
        config = PiperConfig.from_dict(config_dict)

        if _HAS_SHARED_ORT_UTILS and not use_cuda:
            # CPU: use shared ORT utilities (avoids code duplication)
            session = _shared_create_session_with_cache(model_path, device="cpu")
        else:
            # CUDA or standalone: use inline implementation
            # (preserves cudnn_conv_algo_search=HEURISTIC for CUDA EP)
            # Keep in sync with piper_train.ort_utils
            session = _load_session_inline(model_path, use_cuda=use_cuda)

        # Building the voice resolves the speaker_embedding width (and fails
        # the load when it cannot); the warmup then feeds that width.
        voice = PiperVoice(config=config, session=session)
        _warmup_session(session, speaker_embedding_dim=voice.speaker_embedding_dim)
        return voice

    def _split_sentences(self, text: str) -> list[str]:
        """Split ``text`` into sentences using the same rules as :meth:`phonemize`.

        Returns an empty list for empty / whitespace-only input. SSML markup
        (``<speak>...``, see :func:`is_ssml_envelope`) is returned as a
        single-element list to preserve markup structure.
        """
        from .text_splitter import split_sentences

        if is_ssml_envelope(text):
            return [text]
        if not text.strip():
            return []
        return split_sentences(text) or [text]

    def _latin_language(
        self,
        language_id: int | None,
        languages: list[str],
        phonemizer_language: str | None = None,
    ) -> str:
        """Language that reads Latin-script text for ``language_id``.

        The requested language when it is a Latin-script language the
        phonemizer supports, otherwise English. Training data was phonemized
        with each utterance's own language, so Spanish text must be read with
        the Spanish rules, not the English ones (the C API picks its Latin
        default from ``languageId`` the same way).

        ``phonemizer_language`` (from a language code, see
        :meth:`_select_language`) wins when it is one of ``languages``: it
        carries the Portuguese dialect (``pt-PT``), which the id of ``pt``
        does not, and selects the rules of a model without a map.
        """
        if phonemizer_language is not None and phonemizer_language in languages:
            return phonemizer_language
        if language_id is None or not self.config.language_id_map:
            return "en"
        for code, lid in self.config.language_id_map.items():
            if lid == language_id:
                if code in _LATIN_LANGUAGES and code in languages:
                    return code
                break
        return "en"

    def _multilingual_languages(
        self, phonemizer_language: str | None = None
    ) -> list[str]:
        """Languages the multilingual phonemizer segments text into.

        Swedish is added only when the model's ``language_id_map`` has ``sv``:
        with ``sv`` among the languages, the per-word Swedish LID re-reads
        Latin words such as "och" with the Swedish rules, which a model
        trained without Swedish has no use for (the released 6-language
        models). A model with ``sv`` gets the Latin-script languages the
        training-side golden is generated with (``tools/generate_g2p_golden.py``).
        """
        if self.config.phoneme_type == PhonemeType.BILINGUAL:
            return ["ja", "en"]
        languages = ["ja", "en", "zh", "es", "fr", "pt"]
        if (self.config.language_id_map and "sv" in self.config.language_id_map) or (
            phonemizer_language == "sv"
        ):
            languages.append("sv")
        if phonemizer_language == "pt-PT":
            # The EU rules read Portuguese in place of the BR ones
            # (docs/spec/pt-dialect-contract.toml).
            languages[languages.index("pt")] = "pt-PT"
        return languages

    def _needs_prosody(self) -> bool:
        """Whether the model reads A1/A2/A3 (``prosody_features`` input).

        The G2P computes the rows only then. A voice without a usable
        session (built from a config to inspect the G2P) gets them too.
        """
        try:
            return any(
                inp.name == "prosody_features" for inp in self.session.get_inputs()
            )
        except (AttributeError, TypeError):
            return True

    def _phonemize_one_factory(
        self, language_id: int | None = None, phonemizer_language: str | None = None
    ):
        """Return a callable that phonemizes a single sentence.

        The G2P of :meth:`_text_phonemize_one_factory`, plus the
        ``[[ phonemes ]]`` inline notation (Issue #1087): a sentence with a
        ``[[ ]]`` block is phonemized segment by segment
        (:meth:`_phonemize_inline`); any other sentence goes to the G2P as is.
        """
        phonemize_text = (
            self._text_phonemize_one_factory(language_id)
            if phonemizer_language is None
            else self._text_phonemize_one_factory(
                language_id, phonemizer_language=phonemizer_language
            )
        )

        def _phonemize_one(sentence: str, language_hint: str | None = None):
            if not has_inline_phonemes(sentence):
                if language_hint is None:
                    return phonemize_text(sentence)
                return phonemize_text(sentence, language_hint=language_hint)
            return self._phonemize_inline(sentence, phonemize_text, language_hint)

        return _phonemize_one

    def _phonemize_inline(
        self,
        sentence: str,
        phonemize_text,
        language_hint: str | None = None,
    ) -> list[str]:
        """Phonemes of one sentence with ``[[ phonemes ]]`` blocks.

        Text segments go through ``phonemize_text``; a block's phonemes are
        read with :func:`~piper_plus.inline_phonemes.resolve_inline_phonemes`.
        The result has the shape the G2P returns, so :meth:`phonemes_to_ids`
        frames it in the model's layout: openjtalk ``["^", ..., EOS]`` (a
        block ending with ``$``, ``?`` or a question marker ends the
        sentence with it), multilingual / bilingual a
        :class:`~piper_plus.phonemize.multilingual.SentencePhonemes` with
        its ``eos``. The EOS is that of the last text segment when the
        sentence ends with text, otherwise ``$``.
        """
        openjtalk = self.config.phoneme_type == PhonemeType.OPENJTALK
        body, eos = assemble_inline_phonemes(
            parse_inline_phonemes(sentence),
            lambda text: (
                phonemize_text(text)
                if language_hint is None
                else phonemize_text(text, language_hint=language_hint)
            ),
            self.config.phoneme_id_map,
            end_markers=_JA_SENTENCE_END_MARKERS if openjtalk else frozenset({EOS}),
            marker_ends_utterance=openjtalk,
        )
        rows = prosody_of(body)
        if openjtalk:
            tokens = [BOS, *body] + ([eos] if eos is not None else [])
            if rows is None:
                return tokens
            return ProsodyPhonemes(
                tokens, [None, *rows] + ([None] if eos is not None else [])
            )
        try:
            from .phonemize.multilingual import SentencePhonemes
        except ImportError:
            return body
        return SentencePhonemes(body, eos=eos or EOS, prosody=rows)

    def _text_phonemize_one_factory(
        self, language_id: int | None = None, phonemizer_language: str | None = None
    ):
        """Return the G2P of a single sentence of plain text.

        Selecting the per-language backend once (here) lets both the
        list-returning :meth:`phonemize` (Phase 1) and the streaming
        pipeline in :meth:`synthesize_stream_raw` (Phase 2) submit each
        sentence to a thread pool without re-running the dispatch logic.

        ``language_id`` selects the language that reads Latin-script text
        (see :meth:`_latin_language`); other scripts are detected per
        character as before. ``phonemizer_language`` (from a language code)
        overrides it, e.g. ``pt-PT`` for the European Portuguese rules.
        """
        # NOTE: PhonemeType.BILINGUAL is a legacy compatibility branch for
        # v3/v4 JA+EN datasets that predate the 6-language multilingual model
        # (PR #218, v1.7). Modern models use MULTILINGUAL exclusively.
        if self.config.phoneme_type in (
            PhonemeType.MULTILINGUAL,
            PhonemeType.BILINGUAL,
        ):
            try:
                from .phonemize.multilingual import MultilingualPhonemizer
            except ImportError:
                _LOGGER.warning(
                    "MultilingualPhonemizer unavailable; falling back to JA phonemizer"
                )
            else:
                languages = self._multilingual_languages(phonemizer_language)
                mp = MultilingualPhonemizer(
                    languages=languages,
                    default_latin_language=self._latin_language(
                        language_id, languages, phonemizer_language
                    ),
                    with_prosody=self._needs_prosody(),
                )
                # MultilingualPhonemizer instances are immutable after init
                # (regex patterns, language sets) so concurrent .phonemize()
                # calls are safe. The downstream per-language backends are
                # also free of mutable shared state.
                if _LOGGER.isEnabledFor(logging.DEBUG):

                    def _multi_one_debug(
                        sentence: str, language_hint: str | None = None
                    ) -> list[str]:
                        result = mp.phonemize(sentence, language_hint=language_hint)
                        # Strip CR/LF from user-supplied input so it cannot
                        # forge or split log lines (CodeQL py/log-injection).
                        # The sanitised value is only used for logging — the
                        # original `sentence` is still passed to phonemize.
                        safe_sentence = sentence.replace("\n", "\\n").replace(
                            "\r", "\\r"
                        )
                        _LOGGER.debug(
                            "MultilingualPhonemizer: '%s' -> %s", safe_sentence, result
                        )
                        return result

                    return _multi_one_debug
                return mp.phonemize

        if self.config.phoneme_type in (
            PhonemeType.OPENJTALK,
            PhonemeType.MULTILINGUAL,
            PhonemeType.BILINGUAL,
        ):
            from .phonemize.japanese import (
                get_default_dictionary,
                phonemize_japanese,
            )

            custom_dict = get_default_dictionary()

            # phonemize_japanese returns a ProsodyPhonemes: its A1/A2/A3 rows
            # come from the same OpenJTalk call. The dictionary rewrites the
            # text before G2P, so the rows are those of the rewritten text.
            def _ja_one(sentence: str, language_hint: str | None = None) -> list[str]:
                if custom_dict:
                    return phonemize_japanese(sentence, custom_dict=custom_dict)
                return phonemize_japanese(sentence)

            return _ja_one

        raise ValueError(f"Unsupported phoneme type: {self.config.phoneme_type}")

    def _select_language(
        self, language_id: int | None, language: str | None
    ) -> tuple[int | None, str | None]:
        """``(language_id, phonemizer_language)`` for a ``language`` code.

        ``language`` is a code of the config's ``language_id_map``, one of
        the Portuguese codes of ``docs/spec/pt-dialect-contract.toml``
        (``pt`` / ``pt-BR`` / ``pt-br`` BR, ``pt-PT`` / ``pt-pt`` EU, all
        with the id of ``pt``) or a numeric id
        (:func:`~piper_plus.inference_config.resolve_language`). Raises
        :class:`~piper_plus.inference_config.LanguageNotInModelError` (a
        ``ValueError``) for a language the map does not have. A model without
        a map gets no id and one warning per voice; the code still selects
        the G2P rules, and a code no G2P reads (``xx``) raises
        ``unknown-language-code`` too. An explicit
        ``language_id`` is kept. ``""`` is no language (Issue #1019 rule 8).
        """
        if not language:
            return language_id, None
        selection = resolve_language(
            language,
            self.config.language_id_map,
            getattr(self.config, "num_languages", None),
        )
        if selection.warning is not None:
            # No map: the text still needs a G2P for the code
            # ([language_resolution] no_map_unknown_text_code); a code no G2P
            # reads raises unknown-language-code before the warning.
            check_text_language_without_map(language)
            self._warn_no_language_map(selection.warning)
        if language_id is None:
            language_id = selection.language_id
        return language_id, selection.phonemizer_language

    def _warn_no_language_map(self, message: str) -> None:
        """Log the no_map warning once per voice.

        ``docs/spec/cli-flag-contract.toml`` ``[language_resolution]``
        ``library_no_map_warning``: a language (a code, or an HTTP numeric
        id) given to a model without a ``language_id_map`` selects no id; the
        voice says so once, as the docker server, Go, npm and the C API do.
        The record carries ``NO_LANGUAGE_MAP_WARNING_ATTR`` so the CLI, which
        prints its own line, can drop it.
        """
        if getattr(self, "_warned_no_language_map", False):
            return
        self._warned_no_language_map = True
        _LOGGER.warning("%s", message, extra={NO_LANGUAGE_MAP_WARNING_ATTR: True})

    def phonemize(
        self,
        text: str,
        language_id: int | None = None,
        *,
        language: str | None = None,
    ) -> list[list[str]]:
        """Text to phonemes grouped by sentence.

        ``language_id`` (an id from the config's ``language_id_map``) selects
        the language that reads Latin-script text in multilingual models,
        as in :meth:`synthesize`. Without it, Latin text is read as English.
        ``language`` is a language code instead (see :meth:`_select_language`;
        ``pt-PT`` reads European Portuguese); a code the model's
        ``language_id_map`` does not have raises ``ValueError``.

        Plain text is split at sentence boundaries (`.`, `!`, `?`, `。`,
        `！`, `？`, `．`, including trailing closing punctuation) so callers
        such as :meth:`synthesize_stream_raw` can yield audio incrementally.
        SSML markup (``<speak>...``) is treated as a single unit to preserve
        its structure.

        Empty or whitespace-only input returns ``[]`` (no sentences) so
        callers do not waste cycles synthesizing a BOS/EOS-only chunk.

        Control characters are stripped first
        (:func:`piper_plus.text_sanitize.strip_control_chars`).
        """
        language_id, phonemizer_language = _select_language(self, language_id, language)
        text = strip_control_chars(text)
        sentences = self._split_sentences(text)
        sentences = _merge_japanese_compound_markers(
            self.config, text, sentences, language_id
        )
        if not sentences:
            return []
        fn = _phonemizer(self, language_id, phonemizer_language)
        parallelism = _resolve_g2p_parallelism(len(sentences))
        return _map_sentences(fn, sentences, parallelism)

    def phonemes_to_ids(self, phonemes: list[str]) -> list[int]:
        """Phonemes to ids, in the layout the model was trained on (Issue #1068).

        * multilingual / bilingual: ``BOS, PAD, (id, PAD)..., EOS``; an id
          that is itself PAD (the pause ``_``) gets no extra PAD. EOS is
          ``$``, except a Japanese question ending in ``?`` (``eos`` of the
          :class:`~piper_plus.phonemize.multilingual.SentencePhonemes` that
          :meth:`phonemize` returns), which ends with ``?`` as in
          ``piper_train.preprocess``. A ``?`` in other languages is a
          phoneme, followed by PAD and ``$``.
        * openjtalk: ``BOS, id..., EOS`` with no PAD. A sentence-final
          question marker (``?``, ``?!``, ``?.``, ``?~``) is the EOS.

        A leading ``^`` and a trailing ``$`` in ``phonemes`` (the Japanese
        G2P returns them) are that wrapper and are not added a second time.
        """
        ids, _rows = _phonemes_to_ids_and_rows(self.config, phonemes)
        return ids

    def _phonemes_to_ids_and_prosody(
        self, phonemes: list[str]
    ) -> tuple[list[int], list[list[int]] | None]:
        """:meth:`phonemes_to_ids` and the ``prosody_features`` rows of the ids.

        The rows are the A1/A2/A3 the G2P gave each phoneme (see
        :func:`_phonemes_to_ids_and_rows`); :meth:`phonemize` returns them
        when the model declares the ``prosody_features`` input. The ids are
        those of :meth:`phonemes_to_ids` (which a caller may replace); when
        they are not the ids the rows were laid out on, or ``phonemes``
        carries no prosody, the rows are ``None`` and the model reads zeros.
        """
        ids = self.phonemes_to_ids(phonemes)
        layout_ids, rows = _phonemes_to_ids_and_rows(self.config, phonemes)
        if rows is None or layout_ids != ids:
            return ids, None
        return ids, rows

    def synthesize(
        self,
        text: str,
        wav_file: wave.Wave_write,
        speaker_id: int | None = None,
        length_scale: float | None = None,
        noise_scale: float | None = None,
        noise_w: float | None = None,
        sentence_silence: float = DEFAULT_SENTENCE_SILENCE,
        volume: float = 1.0,
        language_id: int | None = None,
        speaker_embedding: np.ndarray | None = None,
        *,
        language: str | None = None,
    ):
        """Synthesize WAV audio from text.

        ``language`` is a language code (see :meth:`phonemize`); it is
        checked against the model before any audio is written.

        Multi-sentence input is split at sentence boundaries by
        :meth:`phonemize` and rendered chunk-by-chunk via
        :meth:`synthesize_stream_raw`. The chunks are concatenated into a
        single WAV file. SSML markup (``<speak>...``) is treated as a
        single unit.

        Examples
        --------
        Loading a real ONNX model has heavyweight side effects (file I/O,
        ORT session creation), so the doctest is SKIP-marked to document
        the canonical call shape without exercising it:

        >>> import wave  # doctest: +SKIP
        >>> voice = PiperVoice.load("model.onnx")  # doctest: +SKIP
        >>> with wave.open("out.wav", "wb") as wav:  # doctest: +SKIP
        ...     voice.synthesize("Hello world.", wav)
        """
        # Raises for an unknown code before the WAV is touched.
        _select_language(self, language_id, language)
        wav_file.setframerate(self.config.sample_rate)
        wav_file.setsampwidth(2)  # 16-bit
        wav_file.setnchannels(1)  # mono

        for audio_bytes in self.synthesize_stream_raw(
            text,
            speaker_id=speaker_id,
            length_scale=length_scale,
            noise_scale=noise_scale,
            noise_w=noise_w,
            sentence_silence=sentence_silence,
            volume=volume,
            language_id=language_id,
            speaker_embedding=speaker_embedding,
            language=language,
        ):
            wav_file.writeframes(audio_bytes)

    def _check_scales(
        self,
        length_scale: float | None,
        noise_scale: float | None,
        noise_w: float | None,
    ) -> None:
        """Check the caller's scales (``None`` = the config value) once.

        ``docs/spec/inference-input-contract.toml`` ``[scales]``. Values
        derived later (SSML ``<prosody rate>``, Strategy B) are not checked.
        """
        validate_scales(
            noise_scale=self.config.noise_scale if noise_scale is None else noise_scale,
            length_scale=(
                self.config.length_scale if length_scale is None else length_scale
            ),
            noise_w=self.config.noise_w if noise_w is None else noise_w,
        )

    def _synthesize_ssml_segments(
        self,
        text: str,
        *,
        speaker_id: int | None,
        length_scale: float | None,
        noise_scale: float | None,
        noise_w: float | None,
        sentence_silence: float,
        volume: float,
        language_id: int | None,
        speaker_embedding: np.ndarray | None,
        phonemizer_language: str | None = None,
    ) -> Iterable[bytes]:
        """Render parsed SSML as one chunk without per-fragment padding."""
        base_length_scale = (
            self.config.length_scale if length_scale is None else length_scale
        )

        def synthesize_segment(
            _text: str, phoneme_ids: list[int], prosody, segment_length_scale: float
        ) -> bytes:
            return self.synthesize_ids_to_raw(
                phoneme_ids,
                prosody_features=prosody,
                speaker_id=speaker_id,
                length_scale=segment_length_scale,
                noise_scale=noise_scale,
                noise_w=noise_w,
                volume=volume,
                language_id=language_id,
                speaker_embedding=speaker_embedding,
            )

        # process_ssml always returns at least one segment, so an SSML input
        # always yields one chunk (empty when nothing was rendered).
        yield self._render_ssml(
            text,
            synthesize_segment=synthesize_segment,
            base_length_scale=base_length_scale,
            language_id=language_id,
            sentence_silence=sentence_silence,
            phonemizer_language=phonemizer_language,
        )

    def _render_ssml(
        self,
        text: str,
        *,
        synthesize_segment,
        base_length_scale: float,
        language_id: int | None,
        sentence_silence: float,
        phonemizer_language: str | None = None,
    ) -> bytes:
        """Render SSML to 16-bit PCM by the ``[synthesis]`` rules (#1080).

        ``docs/spec/ssml-contract.toml`` ``[synthesis]``: each segment's text
        is synthesized at ``base_length_scale * rate`` with no short-text
        padding; a ``<break>`` adds ``round(sample_rate * ms / 1000)`` zero
        samples (half to even); when anything was output and
        ``sentence_silence > 0``, ``round(sentence_silence * sample_rate)``
        zero samples end the document. ``synthesize_segment(text, phoneme_ids,
        prosody_rows, length_scale)`` returns the PCM of one segment, so the
        public ``PiperPlus`` API renders SSML with these rules over its own
        inference. ``phonemizer_language`` (from a language code, see
        :meth:`_select_language`) selects the G2P as on the plain-text path,
        so ``pt-PT`` reads European Portuguese inside SSML too. Raises
        :class:`~piper_plus.phonemize.ssml.SSMLInputError` for input over the
        size limit.
        """
        from .phonemize.multilingual import UnicodeLanguageDetector
        from .phonemize.ssml import process_ssml

        segments = process_ssml(text)
        phonemize_one = _phonemizer(self, language_id, phonemizer_language)
        language_map = self.config.language_id_map or {}
        language_by_id = {value: key for key, value in language_map.items()}
        context_language = language_by_id.get(language_id)
        explicit_han_language = (
            context_language if context_language in {"ja", "zh"} else None
        )
        output_parts: list[bytes] = []

        for segment in segments:
            segment_text = segment.phoneme_text
            if segment_text:
                if UnicodeLanguageDetector._RE_KANA.search(segment_text):
                    context_language = "ja"
                elif UnicodeLanguageDetector._RE_HANGUL.search(segment_text):
                    context_language = "ko"
                has_han = bool(UnicodeLanguageDetector._RE_CJK.search(segment_text))
                language_hint = (
                    explicit_han_language
                    if has_han and explicit_han_language is not None
                    else context_language
                    if has_han and context_language in {"ja", "zh"}
                    else None
                )
                if language_hint is not None:
                    phonemes = phonemize_one(segment_text, language_hint=language_hint)
                else:
                    phonemes = phonemize_one(segment_text)
                phoneme_ids, prosody = self._phonemes_to_ids_and_prosody(phonemes)
                output_parts.append(
                    synthesize_segment(
                        segment_text,
                        phoneme_ids,
                        prosody,
                        base_length_scale * segment.length_scale,
                    )
                )
            if segment.silence_ms:
                output_parts.append(
                    bytes(
                        round(self.config.sample_rate * segment.silence_ms / 1000) * 2
                    )
                )

        if sentence_silence and output_parts:
            output_parts.append(
                bytes(round(sentence_silence * self.config.sample_rate) * 2)
            )
        return b"".join(output_parts)

    def synthesize_stream_raw(
        self,
        text: str,
        speaker_id: int | None = None,
        length_scale: float | None = None,
        noise_scale: float | None = None,
        noise_w: float | None = None,
        sentence_silence: float = DEFAULT_SENTENCE_SILENCE,
        volume: float = 1.0,
        language_id: int | None = None,
        speaker_embedding: np.ndarray | None = None,
        *,
        language: str | None = None,
    ) -> Iterable[bytes]:
        """Synthesize raw audio per sentence from text.

        ``language`` is a language code (see :meth:`phonemize`).

        Yields one PCM 16-bit mono audio chunk per sentence. Sentence
        boundaries are detected by :func:`piper_plus.text_splitter.split_sentences`
        (mirrors the Rust / C# / Go / C++ implementations) so a single call
        with multi-sentence input produces multiple chunks suitable for
        streaming clients (e.g. HTTP ``?streaming=true``).

        SSML input (``<speak>...``) is yielded as a single chunk to preserve
        the markup structure.

        Each chunk is wrapped with ``sentence_silence`` worth of trailing
        silence; very short plain-text inputs additionally receive
        Strategy C silence padding around every chunk.
        """
        language_id, phonemizer_language = _select_language(self, language_id, language)
        # Strip control characters first, so the short-text check, SSML
        # detection and sentence splitting read the text that is spoken.
        text = strip_control_chars(text)
        self._check_scales(length_scale, noise_scale, noise_w)
        if SSMLParser.is_ssml(text):
            yield from self._synthesize_ssml_segments(
                text,
                speaker_id=speaker_id,
                length_scale=length_scale,
                noise_scale=noise_scale,
                noise_w=noise_w,
                sentence_silence=sentence_silence,
                volume=volume,
                language_id=language_id,
                speaker_embedding=speaker_embedding,
                phonemizer_language=phonemizer_language,
            )
            return
        # Strategy C: auto-inject silence padding for very short plain text
        is_short = is_short_text(text)

        # Phase 2 (issue #383): G2P-ORT pipeline. Submit every sentence's G2P
        # to a thread pool up-front so that while the ORT inference of
        # sentence i runs, the G2P of sentences i+1, i+2, ... is already in
        # flight. The first chunk's TTFB drops from
        # ``G2P_total + ORT_first`` (Phase 1) down to
        # ``G2P_first + ORT_first`` (Phase 2) — useful for streaming clients
        # that play audio as it arrives.
        sentences = self._split_sentences(text)
        sentences = _merge_japanese_compound_markers(
            self.config, text, sentences, language_id
        )
        if not sentences:
            return

        phonemize_one = _phonemizer(self, language_id, phonemizer_language)
        parallelism = _resolve_g2p_parallelism(len(sentences))

        # 16-bit mono
        num_silence_samples = int(sentence_silence * self.config.sample_rate)
        silence_bytes = bytes(num_silence_samples * 2)

        # Pre-compute break silence for Strategy C
        if is_short:
            break_samples = int(self.config.sample_rate * SILENCE_PAD_MS / 1000)
            break_bytes = bytes(break_samples * 2)
        else:
            break_bytes = b""

        if parallelism <= 1 or len(sentences) <= 1:
            # Strictly serial path — zero ThreadPoolExecutor overhead. Used
            # for SSML / single-sentence input and when the user sets
            # PIPER_PLUS_G2P_PARALLELISM=1.
            phonemes_iter: Iterable[list[str]] = (phonemize_one(s) for s in sentences)
            yield from self._stream_phonemes_to_audio(
                phonemes_iter,
                break_bytes,
                silence_bytes,
                speaker_id=speaker_id,
                length_scale=length_scale,
                noise_scale=noise_scale,
                noise_w=noise_w,
                volume=volume,
                language_id=language_id,
                speaker_embedding=speaker_embedding,
            )
            return

        from collections import deque
        from concurrent.futures import ThreadPoolExecutor

        # try/finally with explicit shutdown(wait=False, cancel_futures=True)
        # is used instead of ``with ThreadPoolExecutor`` so that an early
        # break on the consumer side (or any other generator abandonment)
        # cancels still-queued G2P tasks instead of waiting for them. The
        # plain context-manager exit defaults to ``wait=True`` which would
        # add up to ``G2P_total - G2P_first`` of useless latency to caller's
        # ``break``.
        pool = ThreadPoolExecutor(max_workers=parallelism)
        try:
            # Bounded pipeline: keep at most ``2 * parallelism`` G2P futures
            # in flight at any time. ``parallelism`` of them are actively
            # running on the pool's worker threads; the remaining
            # ``parallelism`` are queued and act as a small prefetch buffer
            # so an ORT inference does not stall waiting for the next G2P.
            # This bounds memory/queue growth at O(parallelism) rather than
            # O(n_sentences) — important for very long inputs (books, etc.)
            # while keeping the G2P/ORT overlap that motivates this path.
            max_in_flight = 2 * parallelism
            sentence_iter = iter(sentences)
            in_flight: deque = deque()
            for _ in range(max_in_flight):
                try:
                    s = next(sentence_iter)
                except StopIteration:
                    break
                in_flight.append(pool.submit(phonemize_one, s))

            def _phoneme_iter() -> Iterable[list[str]]:
                while in_flight:
                    future = in_flight.popleft()
                    phonemes = future.result()
                    # Top up the pipeline as soon as a slot frees up so the
                    # worker pool stays busy while the consumer drains.
                    try:
                        nxt = next(sentence_iter)
                    except StopIteration:
                        pass
                    else:
                        in_flight.append(pool.submit(phonemize_one, nxt))
                    yield phonemes

            yield from self._stream_phonemes_to_audio(
                _phoneme_iter(),
                break_bytes,
                silence_bytes,
                speaker_id=speaker_id,
                length_scale=length_scale,
                noise_scale=noise_scale,
                noise_w=noise_w,
                volume=volume,
                language_id=language_id,
                speaker_embedding=speaker_embedding,
            )
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def _stream_phonemes_to_audio(
        self,
        phonemes_iter: "Iterable[list[str]]",
        break_bytes: bytes,
        silence_bytes: bytes,
        *,
        speaker_id: int | None,
        length_scale: float | None,
        noise_scale: float | None,
        noise_w: float | None,
        volume: float,
        language_id: int | None,
        speaker_embedding: np.ndarray | None,
    ) -> Iterable[bytes]:
        """Run ORT inference per sentence and yield the wrapped audio chunk."""
        for phonemes in phonemes_iter:
            phoneme_ids, prosody = self._phonemes_to_ids_and_prosody(phonemes)
            audio_bytes = self.synthesize_ids_to_raw(
                phoneme_ids,
                prosody_features=prosody,
                speaker_id=speaker_id,
                length_scale=length_scale,
                noise_scale=noise_scale,
                noise_w=noise_w,
                volume=volume,
                language_id=language_id,
                speaker_embedding=speaker_embedding,
            )
            yield break_bytes + audio_bytes + break_bytes + silence_bytes

    def _synthesize_ids_core(
        self,
        phoneme_ids: list[int],
        speaker_id: int | None = None,
        length_scale: float | None = None,
        noise_scale: float | None = None,
        noise_w: float | None = None,
        volume: float = 1.0,
        language_id: int | None = None,
        speaker_embedding: np.ndarray | None = None,
        prosody_features: Sequence[Sequence[int]] | np.ndarray | None = None,
    ) -> "_CoreSynthesis":
        """Core synthesis returning ``(audio_bytes, durations, original_phoneme_ids)``.

        Internal method that runs the full synthesis pipeline:

        1. Applies short-text mitigation (Strategy A padding + Strategy B
            noise scale adjustment) for inputs shorter than ``MIN_PHONEME_IDS``.
        2. Runs ONNX inference with the configured parameters.
        3. Trims silence introduced by padding (when applicable).

        Parameters
        ----------
        phoneme_ids : list[int]
            Phoneme IDs including BOS (first) and EOS (last) tokens.
            Saved as ``original_phoneme_ids`` before any padding is applied.
        speaker_id, length_scale, noise_scale, noise_w, volume, language_id
            See :meth:`synthesize_with_timing` for parameter descriptions.
        speaker_embedding : np.ndarray or None, optional
            Speaker embedding for zero-shot models: ``speaker_embedding_dim``
            float32 values (``(dim,)`` or ``(1, dim)``; the graph's width,
            else config.json's ``speaker_embedding_dim``); another size raises
            ``piper-plus: speaker_embedding: wrong-dim``.
        prosody_features : sequence of ``[a1, a2, a3]`` or None, optional
            Per-phoneme A1/A2/A3 values, one row per entry of ``phoneme_ids``
            (``docs/spec/inference-input-contract.toml`` ``[prosody_features]``).
            Fed only when the model declares a ``prosody_features`` input;
            ``None`` feeds zeros. Strategy A padding gets zero rows.

        Returns
        -------
        tuple[bytes, np.ndarray | None, list[int]]
            A 3-tuple of:

            - ``audio_bytes`` : PCM 16-bit mono audio (silence trimmed if padded).
            - ``durations`` : 1-D float32 array of frame counts per phoneme,
                or ``None`` if the model has no ``durations`` output.
                Length matches the *padded* phoneme sequence (the ids the
                model was fed), not ``original_phoneme_ids``; timing pairs it
                with ``ids_fed`` (an attribute of the returned
                :class:`_CoreSynthesis`, with ``front_trim_samples``).
            - ``original_phoneme_ids`` : The input ``phoneme_ids`` list,
                preserved before any padding mutation.

        Notes
        -----
        This is a private helper. Public APIs:

        - :meth:`synthesize_ids_to_raw` for raw bytes (backward-compat wrapper).
        - :meth:`synthesize_with_timing` for full text-to-speech with timing.
        """
        original_phoneme_ids = list(phoneme_ids)

        prosody_array: np.ndarray | None = None
        if prosody_features is not None:
            prosody_array = np.asarray(prosody_features, dtype=np.int64)
            if prosody_array.ndim != 2 or prosody_array.shape[1] != 3:
                raise ValueError(
                    "piper-plus: prosody_features: wrong-shape-feature-dim "
                    f"(expected (T, 3), got {prosody_array.shape})"
                )
            if prosody_array.shape[0] != len(phoneme_ids):
                raise ValueError(
                    "piper-plus: prosody_features: wrong-shape-time-dim "
                    f"({prosody_array.shape[0]} rows for "
                    f"{len(phoneme_ids)} phoneme_ids)"
                )

        if length_scale is None:
            length_scale = self.config.length_scale

        if noise_scale is None:
            noise_scale = self.config.noise_scale

        if noise_w is None:
            noise_w = self.config.noise_w

        # Strategy B: reduce noise for short sequences (check before padding)
        noise_scale, noise_w = _short_text_noise_scales(
            len(phoneme_ids), noise_scale, noise_w
        )

        # Strategy A: pad short sequences with silence tokens
        pad_id = 0
        phoneme_ids, was_padded, front_pad, back_pad = _pad_phoneme_ids(
            phoneme_ids, pad_id
        )
        if prosody_array is not None and was_padded:
            # Keep prosody aligned with the pad tokens inserted after BOS and
            # before EOS (zero rows, the same fill as the no-prosody case).
            prosody_array = np.concatenate(
                [
                    prosody_array[:1],
                    np.zeros((front_pad, 3), dtype=np.int64),
                    prosody_array[1:-1],
                    np.zeros((back_pad, 3), dtype=np.int64),
                    prosody_array[-1:],
                ]
            )

        phoneme_ids_array = np.expand_dims(np.array(phoneme_ids, dtype=np.int64), 0)
        phoneme_ids_lengths = np.array([phoneme_ids_array.shape[1]], dtype=np.int64)
        scales = np.array(
            [noise_scale, length_scale, noise_w],
            dtype=np.float32,
        )

        args = {
            "input": phoneme_ids_array,
            "input_lengths": phoneme_ids_lengths,
            "scales": scales,
        }

        input_names = _graph_input_names(self.session)

        # Include prosody_features if model requires them (zeros as default)
        if "prosody_features" in input_names:
            if prosody_array is not None:
                prosody = np.expand_dims(prosody_array, 0)
            else:
                num_phonemes = phoneme_ids_array.shape[1]
                prosody = np.zeros((1, num_phonemes, 3), dtype=np.int64)
            args["prosody_features"] = prosody

        # The graph decides what is fed ([runtime_feed] of
        # docs/spec/onnx-io-signature.toml): sid whenever declared (the
        # speaker id or 0, also with an embedding and whatever the config's
        # num_speakers says), lid whenever declared (the language id or 0),
        # the caller's speaker_embedding or zeros of the resolved width, and
        # speaker_embedding_mask (1 / 0) only when declared. Zeros with
        # mask=0 make the torch.where branch in models.py:VitsModel.infer
        # fall back to the trained speaker_id / lid conditioning.
        if "speaker_embedding" in input_names and speaker_embedding is None:
            _LOGGER.warning(
                "speaker_embedding input declared but none provided; "
                "feeding zero vector with mask=0 (model will fall back "
                "to speaker_id / lid conditioning)."
            )
        # The width resolved when the voice was built (a session swapped in
        # afterwards is resolved here, from its graph and the config).
        emb_dim = self.speaker_embedding_dim
        if emb_dim is None and "speaker_embedding" in input_names:
            emb_dim = resolve_speaker_embedding_dim(
                session_speaker_embedding_dim(self.session),
                self.config.speaker_embedding_dim,
            )
        fill_declared_inputs(
            self.session,
            args,
            speaker_id=speaker_id,
            language_id=language_id,
            speaker_embedding=speaker_embedding,
            input_names=input_names,
            speaker_embedding_dim=emb_dim,
            num_speakers=self.config.num_speakers,
        )

        # Synthesize through Onnx; outputs are read by name and the audio
        # must be float32.
        output_names = [o.name for o in self.session.get_outputs()]
        check_audio_output_declared(output_names)
        _outputs = self.session.run(output_names, args)
        audio, durations = read_audio_and_durations(output_names, _outputs)
        audio = audio.squeeze(0)
        if durations is not None:
            durations = durations.squeeze()
        audio = audio_float_to_int16(audio.squeeze(), volume=volume)
        front_trim_samples = _post_trim_front_samples(
            len(audio), durations, was_padded, front_pad, back_pad, self.config.hop_size
        )
        audio = _apply_post_trim(
            audio, durations, was_padded, front_pad, back_pad, self.config.hop_size
        )

        return _CoreSynthesis(
            audio.tobytes(),
            durations,
            original_phoneme_ids,
            list(phoneme_ids),
            front_trim_samples,
        )

    def synthesize_ids_to_raw(
        self,
        phoneme_ids: list[int],
        speaker_id: int | None = None,
        length_scale: float | None = None,
        noise_scale: float | None = None,
        noise_w: float | None = None,
        volume: float = 1.0,
        language_id: int | None = None,
        speaker_embedding: np.ndarray | None = None,
        prosody_features: Sequence[Sequence[int]] | np.ndarray | None = None,
    ) -> bytes:
        """Synthesize raw audio from phoneme ids.

        ``prosody_features`` holds one ``[a1, a2, a3]`` row per phoneme id;
        see :meth:`_synthesize_ids_core`.

        The scales are not range-checked here: the text entry points pass
        values derived from the caller's (SSML ``<prosody rate>``) through
        this method, and they check the caller's values themselves.
        """
        audio_bytes, _, _ = self._synthesize_ids_core(
            phoneme_ids,
            speaker_id=speaker_id,
            length_scale=length_scale,
            noise_scale=noise_scale,
            noise_w=noise_w,
            volume=volume,
            language_id=language_id,
            speaker_embedding=speaker_embedding,
            prosody_features=prosody_features,
        )
        return audio_bytes

    @property
    def has_duration_output(self) -> bool:
        """Whether the ONNX model exposes a ``durations`` output tensor.

        Returns
        -------
        bool
            ``True`` if the loaded ONNX session has a float32 output named
            ``'durations'`` (Duration Predictor output), ``False`` otherwise.

        Notes
        -----
        When ``False``, calling :meth:`synthesize_with_timing` will return
        ``None`` for the timing result. Older VITS models exported without
        ``durations`` are still supported for plain audio synthesis. A
        ``durations`` output of another dtype counts as absent
        (``docs/spec/onnx-io-signature.toml`` ``durations_dtype_policy``).
        """
        for o in self.session.get_outputs():
            if o.name != DURATIONS_OUTPUT_NAME:
                continue
            declared = getattr(o, "type", None)
            # ORT reports "tensor(float)" for float32; a test double without
            # a type string is taken as float32.
            return not isinstance(declared, str) or declared == "tensor(float)"
        return False

    def synthesize_with_timing(
        self,
        text: str,
        wav_file: wave.Wave_write | None = None,
        *,
        speaker_id: int | None = None,
        length_scale: float | None = None,
        noise_scale: float | None = None,
        noise_w: float | None = None,
        sentence_silence: float = DEFAULT_SENTENCE_SILENCE,
        volume: float = 1.0,
        language_id: int | None = None,
        speaker_embedding: np.ndarray | None = None,
        language: str | None = None,
    ) -> tuple[bytes, TimingResult | None]:
        """Synthesize audio with phoneme timing information.

        Synthesizes ``text`` to speech and returns both the raw WAV bytes
        and per-phoneme timing data (when supported by the model).

        Parameters
        ----------
        text : str
            Input text to synthesize.
        wav_file : wave.Wave_write or None, optional
            If provided, audio frames are also written to this file object
            in addition to being returned in the tuple. The caller must have
            already opened the file in 'wb' mode.
        speaker_id : int or None, optional
            Speaker ID for multi-speaker models. Defaults to None (uses
            speaker 0 if the model is multi-speaker).
        length_scale : float or None, optional
            Speech speed multiplier. None uses the config default.
        noise_scale : float or None, optional
            Speaker variation noise scale. None uses the config default.
        noise_w : float or None, optional
            Phoneme width noise scale. None uses the config default.
        sentence_silence : float, default 0.2
            Seconds of silence appended after each sentence
            (``piper_plus.const.DEFAULT_SENTENCE_SILENCE``).
        volume : float, default 1.0
            Volume multiplier applied to the output samples.
        language_id : int or None, optional
            Language ID for multilingual models. Required for models that
            expose an ``lid`` input tensor.
        language : str or None, optional
            Language code instead of ``language_id`` (see :meth:`phonemize`;
            ``pt-PT`` reads European Portuguese). ``ValueError`` for a code
            the model's ``language_id_map`` does not have.

        Returns
        -------
        tuple[bytes, TimingResult | None]
            ``(wav_bytes, timing_result)`` where:

            - ``wav_bytes`` : Complete WAV file content (RIFF header + PCM).
            - ``timing_result`` : :class:`piper_plus.timing.TimingResult` with
                per-phoneme entries, or ``None`` if the model does not output
                a float32 ``durations`` tensor (check
                ``self.has_duration_output``) or no durations line up with
                the synthesis (SSML input, rendered as :meth:`synthesize`
                renders it).

        Notes
        -----
        Cross-runtime compatibility: timing values are byte-for-byte identical
        to the Rust, Go, C++, C#, and WASM implementations.

        Multi-sentence input is handled by accumulating cumulative ``start_ms``
        offsets across sentences, including any ``sentence_silence`` gap.
        The audio is the audio :meth:`synthesize` writes: a short plain text
        (Strategy C) has its padding before and after every sentence, and
        the timings are shifted past it.

        Examples
        --------
        >>> voice = PiperVoice.load('model.onnx', config_path='config.json')  # doctest: +SKIP
        >>> wav_bytes, timing = voice.synthesize_with_timing('Hello world')  # doctest: +SKIP
        >>> if timing is not None:  # doctest: +SKIP
        ...     for p in timing.phonemes:
        ...         print(f'{p.phoneme}: {p.start_ms:.1f}-{p.end_ms:.1f} ms')
        """
        self._check_scales(length_scale, noise_scale, noise_w)
        # The id of the code (the code itself reaches the G2P in phonemize);
        # raises for an unknown code before the caller's WAV is touched.
        language_id, phonemizer_language = _select_language(self, language_id, language)
        if wav_file is not None:
            # Before the synthesis, as synthesize() does: a synthesis error
            # (e.g. "piper-plus: output: wrong-dtype") must not leave the
            # caller's file without parameters, or its close() raises
            # wave.Error ("# channels not specified") in place of the error.
            wav_file.setframerate(self.config.sample_rate)
            wav_file.setsampwidth(2)
            wav_file.setnchannels(1)
        text = strip_control_chars(text)
        if SSMLParser.is_ssml(text):
            # SSML is rendered by its own rules, as synthesize() renders it
            # (docs/spec/ssml-contract.toml [synthesis]): the markup is not
            # read as text. Its segments and breaks are not one phoneme
            # sequence the durations line up with, so there is no timing.
            pcm = b"".join(
                self._synthesize_ssml_segments(
                    text,
                    speaker_id=speaker_id,
                    length_scale=length_scale,
                    noise_scale=noise_scale,
                    noise_w=noise_w,
                    sentence_silence=sentence_silence,
                    volume=volume,
                    language_id=language_id,
                    speaker_embedding=speaker_embedding,
                    phonemizer_language=phonemizer_language,
                )
            )
            if wav_file is not None:
                wav_file.writeframes(pcm)
            ssml_buf = io.BytesIO()
            with wave.open(ssml_buf, "wb") as wf:
                wf.setframerate(self.config.sample_rate)
                wf.setsampwidth(2)
                wf.setnchannels(1)
                wf.writeframes(pcm)
            return ssml_buf.getvalue(), None
        wav_buf = io.BytesIO()
        with wave.open(wav_buf, "wb") as wf:
            wf.setframerate(self.config.sample_rate)
            wf.setsampwidth(2)
            wf.setnchannels(1)

            all_timing_entries: list[PhonemeTimingInfo] = []
            # Offset for the next unit, counted in the interleaved PCM samples
            # already written to the caller's stream (unit audio +
            # inter-sentence silence). Sample-anchored rather than
            # duration-summed: the ONNX `durations` tensor is exported
            # pre-`ceil`, so summing it yields 0.55-0.83x of the real unit
            # length and the offset drifts earlier with every sentence
            # (issue #660; the pre-`ceil` export itself is issue #653).
            # Matches the C++ rule in
            # docs/spec/phoneme-timing-contract.toml [concatenation].
            emitted_samples = 0

            # Build reverse map for phoneme display names
            pua_reverse = {chr(v): k for k, v in FIXED_PUA_MAPPING.items()}
            reverse_map = build_phoneme_id_reverse_map(
                self.config.phoneme_id_map,
                pua_reverse,
                self.config.phoneme_id_aliases,
            )

            sentence_phonemes = (
                self.phonemize(text, language_id=language_id)
                if not language
                else self.phonemize(text, language_id=language_id, language=language)
            )
            num_silence_samples = int(sentence_silence * self.config.sample_rate)
            all_raw_frames: list[bytes] = []
            # Strategy C, decided once on the whole text and put around every
            # sentence's audio, as synthesize_stream_raw does (Issue #1503).
            break_frame = (
                bytes(
                    int(self.config.sample_rate * SILENCE_PAD_MS / 1000)
                    * _BYTES_PER_SAMPLE
                )
                if is_short_text(text)
                else b""
            )

            for phonemes in sentence_phonemes:
                if break_frame:
                    wf.writeframes(break_frame)
                    all_raw_frames.append(break_frame)
                    emitted_samples += len(break_frame) // _BYTES_PER_SAMPLE
                # Captured before this sentence's audio is written, so it is
                # the position this sentence occupies in the stream.
                offset_ms = emitted_samples / self.config.sample_rate * 1000.0
                phoneme_ids, prosody = self._phonemes_to_ids_and_prosody(phonemes)
                unit = self._synthesize_ids_core(
                    phoneme_ids,
                    prosody_features=prosody,
                    speaker_id=speaker_id,
                    length_scale=length_scale,
                    noise_scale=noise_scale,
                    noise_w=noise_w,
                    volume=volume,
                    language_id=language_id,
                    speaker_embedding=speaker_embedding,
                )

                audio_bytes, durations, original_ids = unit
                wf.writeframes(audio_bytes)
                all_raw_frames.append(audio_bytes)
                emitted_samples += len(audio_bytes) // _BYTES_PER_SAMPLE

                if durations is not None:
                    # The walk pairs each duration with the id the model was
                    # fed: with Strategy A padding the layout is [BOS, PAD x
                    # front, body, PAD x back, EOS], and pairing the
                    # pre-padding ids with the first len(ids) durations gave
                    # every body phoneme the duration of the slot `front`
                    # places earlier (#689, Issue #1447).
                    # A 3-tuple without the attributes (a stand-in for the
                    # inference) reads as an unpadded unit.
                    ids_fed = getattr(unit, "ids_fed", original_ids)
                    # The post-trim cut the BOS and the front pads from the
                    # start of this unit, so the walk (which starts at the
                    # model's first sample) is shifted back by that cut
                    # ([calculation.post_trim_offset]).
                    front_trim = getattr(unit, "front_trim_samples", 0)
                    unit_offset_ms = offset_ms - (
                        front_trim / self.config.sample_rate * 1000.0
                    )
                    tokens = [
                        reverse_map.get(pid, f"ph_{i}") for i, pid in enumerate(ids_fed)
                    ]
                    dur_list = np.atleast_1d(durations).tolist()

                    # Lengths agree unless the export is unconventional.
                    aligned = len(dur_list) == len(tokens)
                    if not aligned:
                        _LOGGER.debug(
                            "Duration-token length mismatch: durations=%d, tokens=%d; "
                            "truncating to %d",
                            len(dur_list),
                            len(tokens),
                            min(len(dur_list), len(tokens)),
                        )
                    min_len = min(len(dur_list), len(tokens))
                    dur_list = dur_list[:min_len]
                    tokens = tokens[:min_len]
                    ids_for_timing = list(ids_fed[:min_len])

                    timing = durations_to_timing(
                        dur_list,
                        tokens,
                        self.config.sample_rate,
                        hop_length=self.config.hop_size,
                    )

                    # PAD / BOS / EOS は cursor を進めるが entry は出さない。
                    #
                    # docs/spec/phoneme-timing-contract.toml
                    # [calculation.special_ids] の規定。これらは音素ではなく、
                    # lip-sync / 字幕 / 強制アライメントのどの用途でも使えない。
                    # さらに Strategy A の pad は WAV から trim されるため、
                    # entry を出すと**存在しない音声**を指すことになる。
                    #
                    # フィルタは cursor walk の**後**に掛ける: 先に間引くと
                    # 残ったエントリの開始位置が前に詰まり、タイムスタンプが
                    # ストリーム上の位置を指さなくなる。
                    #
                    # 長さが合わないときは、どの entry がどの ID かが分からない
                    # ので落とさない ([calculation.special_ids]
                    # on_length_mismatch = "leave_entries_untouched")。
                    for pid, p in zip(ids_for_timing, timing.phonemes, strict=False):
                        if aligned and pid in _SPECIAL_PHONEME_IDS:
                            continue
                        all_timing_entries.append(
                            PhonemeTimingInfo(
                                phoneme=p.phoneme,
                                start_ms=p.start_ms + unit_offset_ms,
                                end_ms=p.end_ms + unit_offset_ms,
                                duration_ms=p.duration_ms,
                            )
                        )

                if break_frame:
                    wf.writeframes(break_frame)
                    all_raw_frames.append(break_frame)
                    emitted_samples += len(break_frame) // _BYTES_PER_SAMPLE

                if sentence_silence > 0:
                    silence_frame = bytes(num_silence_samples * _BYTES_PER_SAMPLE)
                    wf.writeframes(silence_frame)
                    all_raw_frames.append(silence_frame)
                    emitted_samples += num_silence_samples

        # Also write to caller's wav_file if provided
        if wav_file is not None:
            for frame_data in all_raw_frames:
                wav_file.writeframes(frame_data)

        timing_result = None
        if all_timing_entries:
            timing_result = TimingResult(
                phonemes=all_timing_entries,
                total_duration_ms=emitted_samples / self.config.sample_rate * 1000.0,
                sample_rate=self.config.sample_rate,
            )

        wav_buf.seek(0)
        return wav_buf.getvalue(), timing_result
