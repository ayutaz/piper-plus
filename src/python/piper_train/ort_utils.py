"""ONNX Runtime session utilities.

Provides optimized SessionOptions aligned with the C# (SessionFactory.cs)
and Rust (engine.rs) engine implementations.
"""

import itertools
import logging
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

from .ort_import import import_onnxruntime


onnxruntime = import_onnxruntime()


_LOGGER = logging.getLogger(__name__)

# Monotonic sequence for optimized-model cache temp names.
#
# Uniqueness needs two parts: the pid separates processes, this counter
# separates writers WITHIN one process. Neither a timestamp nor a truncated
# UUID is sufficient on its own -- a nanosecond clock returned the same value
# for two consecutive calls in the Rust port (measured), and uuid4().hex[:8] is
# only 32 bits, which collided 6 times in 200_000 draws. A counter has no such
# window.
_TEMP_CACHE_SEQ = itertools.count()


def _next_temp_seq() -> int:
    """Next temp-name sequence number. ``next()`` on itertools.count is atomic."""
    return next(_TEMP_CACHE_SEQ)


# VITS is a small model (15-75MB); more than 4 intra-op threads
# adds synchronization overhead that exceeds the parallelism benefit.
MAX_INTRA_THREADS = 4
MAX_MACOS_ARM64_INTRA_THREADS = 8


def _get_env_intra_thread_limit() -> int:
    """Return the explicit CPU thread limit for the current platform."""
    if sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
        return MAX_MACOS_ARM64_INTRA_THREADS
    return MAX_INTRA_THREADS


def _get_logical_core_count() -> int:
    """Return logical core count, respecting Docker/cgroup CPU limits.

    On Linux, ``os.sched_getaffinity(0)`` reflects cgroup constraints
    (e.g. ``docker run --cpus=2``).  On Windows/macOS or when the
    syscall is unavailable, falls back to ``os.cpu_count()``.
    """
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 2


def create_session_options(
    *,
    intra_op_threads: int | None = None,
    inter_op_threads: int = 1,
    device: str = "cpu",
) -> onnxruntime.SessionOptions:
    """Create an optimized SessionOptions for VITS inference.

    Settings are aligned with the C# (SessionFactory.cs) and
    Rust (engine.rs) implementations:

      - Graph optimization: ORT_ENABLE_ALL
      - Execution mode: SEQUENTIAL (VITS has a linear graph)
      - intra_op threads: min(logical_cores / 2, 4)
      - inter_op threads: 1
      - Memory arena/pattern/reuse: enabled

    Args:
        intra_op_threads: Override for intra-op thread count.  When *None*
            (the default), computed as ``min(logical_cores // 2, 4)``.
            The environment variable ``PIPER_PLUS_INTRA_THREADS`` takes
            precedence over both this argument and the auto-detection.
        inter_op_threads: Inter-op thread count (default 1).  VITS has
            a linear graph with no parallel sub-graphs, so 1 is optimal.
        device: Execution device. The macOS arm64 explicit thread opt-in
            applies to CPU sessions only.
    """
    opts = onnxruntime.SessionOptions()

    # Graph optimization: constant folding, operator fusion, layout optimization
    opts.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL

    # VITS has a linear graph with few parallel sub-graphs
    opts.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL

    # ONNX Runtime's own log lines stay off stderr (fatal only): a run that
    # fails reaches the user once, as the CLI's "piper-plus: inference:
    # run-failed" line (docs/spec/output-file-contract.toml [ort_log]).
    opts.log_severity_level = 4

    # Thread settings (matching C#/Rust engines)
    # Priority: PIPER_PLUS_INTRA_THREADS env > intra_op_threads arg > auto-detect
    env_threads = os.environ.get("PIPER_PLUS_INTRA_THREADS")
    if env_threads is not None:
        try:
            max_threads = (
                _get_env_intra_thread_limit() if device == "cpu" else MAX_INTRA_THREADS
            )
            opts.intra_op_num_threads = max(1, min(int(env_threads), max_threads))
        except ValueError:
            _LOGGER.warning(
                "Ignoring invalid PIPER_PLUS_INTRA_THREADS=%r; using auto-detected thread count",
                env_threads,
            )
            env_threads = None  # fall through to auto-detect

    if env_threads is None and intra_op_threads is not None:
        opts.intra_op_num_threads = max(1, intra_op_threads)
    elif env_threads is None:
        # os.cpu_count() returns logical cores (incl. HyperThreading).
        # Dividing by 2 approximates physical core count.
        logical_cores = _get_logical_core_count()
        opts.intra_op_num_threads = min(logical_cores // 2 or 1, MAX_INTRA_THREADS)

    opts.inter_op_num_threads = inter_op_threads

    # Memory optimization: pre-allocate and reuse buffers
    opts.enable_cpu_mem_arena = True
    opts.enable_mem_pattern = True
    opts.enable_mem_reuse = True

    # Dynamic block sizing: split intra-op thread work into finer blocks
    # to reduce latency variance across runs.
    opts.add_session_config_entry("session.dynamic_block_base", "4")

    return opts


def get_providers(device: str = "cpu") -> list[str]:
    """Return ONNX Runtime execution providers for the given device.

    Args:
        device: ``"cpu"``, ``"gpu"``, or ``"auto"``.
    """
    if device == "cpu":
        return ["CPUExecutionProvider"]
    # "auto" or "gpu": prefer CUDA when available, otherwise fall back to CPU
    available = onnxruntime.get_available_providers()
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


# ---------------------------------------------------------------------------
# Optimized model cache
# ---------------------------------------------------------------------------


def _get_device_label(device: str) -> str:
    """Return effective device label for cache path (e.g., 'cpu', 'cuda0')."""
    if device in ("gpu", "auto"):
        available = onnxruntime.get_available_providers()
        if "CUDAExecutionProvider" in available:
            return "cuda0"
    return "cpu"


def _build_cache_paths(model_path: str | Path, device_label: str) -> tuple[Path, Path]:
    """Return (cache_path, sentinel_path) for the optimized model cache.

    The model_path is canonicalised via Path.resolve(strict=True) before any
    derived path is constructed. This both confirms the file actually exists
    (rejecting traversal payloads early) and acts as a sanitiser barrier for
    CodeQL's py/path-injection rule — every downstream operation works on a
    fully-resolved path that no longer carries tainted '..' segments.
    """
    model_p = Path(model_path).resolve(strict=True)
    cache_path = model_p.with_suffix(f".{device_label}.opt.onnx")
    sentinel_path = Path(str(cache_path) + ".ok")
    return cache_path, sentinel_path


# NOTE: voice.py (python_run) にインライン複製あり。変更時は両方更新すること
def create_session_with_cache(
    model_path: str | Path,
    *,
    device: str = "cpu",
    intra_op_threads: int | None = None,
    inter_op_threads: int = 1,
) -> onnxruntime.InferenceSession:
    """Create an InferenceSession with optimized model caching.

    On first load, ORT graph optimizations are saved to a ``.opt.onnx`` file.
    Subsequent loads skip optimization by loading the cached model directly
    with ``ORT_DISABLE_ALL``.  The cache is used only when both ``.opt.onnx``
    and its sentinel (``.ok``) exist; the sentinel is written after the cache
    is renamed into place.  The shared cache paths are never deleted: a
    ``.opt.onnx`` without ``.ok`` (or one that fails to load) is replaced by
    the next publish, and a writer skips publishing only when both files
    already exist (unless it is replacing a cache that failed to load).

    Set ``PIPER_PLUS_DISABLE_CACHE=1`` to bypass caching entirely.
    """
    opts = create_session_options(
        intra_op_threads=intra_op_threads,
        inter_op_threads=inter_op_threads,
        device=device,
    )
    providers = get_providers(device)

    # Cache disabled via env var
    if os.environ.get("PIPER_PLUS_DISABLE_CACHE", "").lower() in ("1", "true", "yes"):
        _LOGGER.info("Model cache disabled via PIPER_PLUS_DISABLE_CACHE")
        return onnxruntime.InferenceSession(
            str(model_path), sess_options=opts, providers=providers
        )

    device_label = _get_device_label(device)
    cache_path, sentinel_path = _build_cache_paths(model_path, device_label)

    # Set when the published cache failed to load: the rebuild must replace it
    # even though both files are there.
    replace_published = False

    # Cache hit: both .opt.onnx and .ok exist
    if cache_path.exists() and sentinel_path.exists():
        _LOGGER.info("Loading pre-optimized model from %s", cache_path)
        opts.graph_optimization_level = (
            onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        )
        try:
            return onnxruntime.InferenceSession(
                str(cache_path), sess_options=opts, providers=providers
            )
        except Exception as e:
            _LOGGER.warning(
                "Failed to load cached model %s: %s — rebuilding cache",
                cache_path,
                e,
            )
            # Fall through to re-optimize. Do not delete the cache: another
            # writer may have just published it, and deleting it would race
            # that writer. The publish below replaces it instead.
            replace_published = True
            # Reset optimization level for re-optimization
            opts.graph_optimization_level = (
                onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
            )

    # A .opt.onnx without .ok is left alone. It may be a crashed write, but it
    # may also be another writer between its rename and its sentinel write;
    # deleting it then would leave a lone .ok. Readers only use the cache when
    # both files exist, and the publish below replaces the file by rename.

    # First run or cache rebuild
    _cache_requested = False
    cache_dir = cache_path.parent
    if os.access(cache_dir, os.W_OK):
        # Point ORT at a per-writer TEMP path, never at cache_path itself.
        # Two sessions created concurrently for the same model would otherwise
        # ask ORT to write the same file at once; on Windows the second open is
        # denied and the constructor throws (issue #686). The sentinel cannot
        # help, because it is written AFTER the file and so cannot protect the
        # file while it is being produced. Contract: [cache.concurrency].
        _temp_cache_path = Path(
            f"{cache_path}.{os.getpid()}.{_next_temp_seq():08x}.tmp"
        )
        try:
            opts.optimized_model_filepath = str(_temp_cache_path)
            _cache_requested = True
        except Exception as exc:
            _LOGGER.warning(
                "Could not set optimized model path %s: %s (continuing without cache)",
                _temp_cache_path,
                exc,
            )
    else:
        _LOGGER.info(
            "Model directory %s is not writable, skipping ORT cache", cache_dir
        )

    session = onnxruntime.InferenceSession(
        str(model_path), sess_options=opts, providers=providers
    )

    # Publish the cache: rename the temp onto cache_path, then write the
    # sentinel. Rename within one directory is atomic on POSIX and on Windows,
    # so a concurrent reader sees either the old complete file or the new
    # complete one, never a partial write. Stand down only when another writer
    # has already published a complete cache (both files); a lone .ok or a
    # lone .opt.onnx is overwritten so the pair heals.
    if _cache_requested and _temp_cache_path.exists():
        if not replace_published and cache_path.exists() and sentinel_path.exists():
            # Normal under concurrent loads, so not a warning: a reader may
            # hold the published file open, and replacing it is what denies
            # that reader on Windows.
            _LOGGER.debug(
                "Optimized model cache %s is already published; "
                "discarding this writer's copy",
                cache_path,
            )
            _discard_temp_cache(_temp_cache_path)
        else:
            try:
                os.replace(_temp_cache_path, cache_path)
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
                _discard_temp_cache(_temp_cache_path)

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


# ---------------------------------------------------------------------------
# config.json interpretation (Issues #1071, #1082)
# ---------------------------------------------------------------------------
#
# docs/spec/inference-input-contract.toml, shared cases in
# tests/fixtures/config/config_interpretation_cases.json. Used by
# piper_train.infer_onnx, docker/python-inference, docker/webui and the
# Hugging Face Space so they read a config the same way.

# Scales used when neither the caller nor config.json's ``inference`` section
# gives a value.
DEFAULT_NOISE_SCALE = 0.4
DEFAULT_LENGTH_SCALE = 1.0
DEFAULT_NOISE_W = 0.5

ACCEPTED_PHONEME_TYPES = ("openjtalk", "bilingual", "multilingual")
DEFAULT_PHONEME_TYPE = "multilingual"
CONFIG_ERROR_PREFIX = "piper-plus: config: "
SPEAKER_EMBEDDING_ERROR_PREFIX = "piper-plus: speaker_embedding: "


def _inference_value(inference: dict | None, *keys: str) -> float | None:
    if not isinstance(inference, dict):
        return None
    for key in keys:
        value = inference.get(key)
        if value is not None:
            return float(value)
    return None


def resolve_scales(
    inference: dict | None,
    *,
    noise_scale: float | None = None,
    length_scale: float | None = None,
    noise_w: float | None = None,
) -> tuple[float, float, float]:
    """``(noise_scale, length_scale, noise_w)`` for the model's scales input.

    A value the caller gave (not ``None``) wins, then config.json's
    ``inference`` section, then 0.4 / 1.0 / 0.5. ``noise_w`` falls back to
    the legacy key ``noise_scale_w``.
    """

    def pick(explicit: float | None, fallback: float, *keys: str) -> float:
        if explicit is not None:
            return float(explicit)
        configured = _inference_value(inference, *keys)
        return fallback if configured is None else configured

    return (
        pick(noise_scale, DEFAULT_NOISE_SCALE, "noise_scale"),
        pick(length_scale, DEFAULT_LENGTH_SCALE, "length_scale"),
        pick(noise_w, DEFAULT_NOISE_W, "noise_w", "noise_scale_w"),
    )


def parse_phoneme_type(config: dict | None) -> str:
    """The phonemizer config.json's ``phoneme_type`` selects.

    Returns ``"openjtalk"`` or ``"multilingual"`` (absent key and the legacy
    ``"bilingual"`` alias). Any other value, including ``"espeak"`` /
    ``"text"`` / a different case, raises ``ValueError``.
    """
    if not isinstance(config, dict) or "phoneme_type" not in config:
        return DEFAULT_PHONEME_TYPE
    value = config["phoneme_type"]
    if value not in ACCEPTED_PHONEME_TYPES or not isinstance(value, str):
        raise ValueError(
            f"{CONFIG_ERROR_PREFIX}unsupported-phoneme-type "
            f"(phoneme_type={value!r}; accepted: {', '.join(ACCEPTED_PHONEME_TYPES)})"
        )
    return "openjtalk" if value == "openjtalk" else "multilingual"


# ---------------------------------------------------------------------------
# Graph-driven input feed and output reading
# (docs/spec/onnx-io-signature.toml [runtime_feed])
# ---------------------------------------------------------------------------

# No width is assumed: a graph whose speaker_embedding axis is dynamic takes
# config.json's speaker_embedding_dim and fails with dim-unknown without it
# (resolve_speaker_embedding_dim).
AUDIO_OUTPUT_NAME = "output"
DURATIONS_OUTPUT_NAME = "durations"
OUTPUT_WRONG_DTYPE_ERROR = "piper-plus: output: wrong-dtype"
OUTPUT_MISSING_ERROR = "piper-plus: output: missing"
DURATIONS_WRONG_DTYPE_WARNING = "piper-plus: durations: wrong-dtype"
SPEAKER_EMBEDDING_WRONG_DIM_ERROR = f"{SPEAKER_EMBEDDING_ERROR_PREFIX}wrong-dim"
SPEAKER_EMBEDDING_WRONG_DTYPE_ERROR = f"{SPEAKER_EMBEDDING_ERROR_PREFIX}wrong-dtype"


def declared_input_names(session) -> set[str]:
    """The input names the ONNX graph declares."""
    return {inp.name for inp in session.get_inputs()}


def graph_speaker_embedding_dim(session) -> int | str | None:
    """Second axis of the model's ``speaker_embedding`` input.

    ``None`` when the model has no such input, ``"dynamic"`` when the axis is
    symbolic, unknown or not positive.
    """
    for inp in session.get_inputs():
        if inp.name != "speaker_embedding":
            continue
        shape = getattr(inp, "shape", None)
        try:
            axis = shape[1]
        except (TypeError, IndexError, KeyError):
            return "dynamic"
        if isinstance(axis, int) and not isinstance(axis, bool) and axis > 0:
            return axis
        return "dynamic"
    return None


def resolve_speaker_embedding_dim(graph_dim, config_dim) -> int | None:
    """Width of the ``speaker_embedding`` input, checked when a model loads.

    ``graph_dim`` is from :func:`graph_speaker_embedding_dim` (a positive
    int, ``None`` for no input, anything else is a dynamic axis);
    ``config_dim`` is config.json's optional ``speaker_embedding_dim``.
    The graph's static width wins and a config value must agree with it; a
    dynamic axis takes the config value. Raises ``ValueError`` with the
    codes ``config-dim-mismatch`` / ``dim-unknown`` / ``invalid-config-dim``.
    """
    if graph_dim is None:
        return None
    if config_dim is not None and (
        not isinstance(config_dim, int)
        or isinstance(config_dim, bool)
        or config_dim <= 0
    ):
        raise ValueError(
            f"{SPEAKER_EMBEDDING_ERROR_PREFIX}invalid-config-dim "
            f"(config.json speaker_embedding_dim={config_dim!r} must be a positive integer)"
        )
    static = (
        isinstance(graph_dim, int) and not isinstance(graph_dim, bool) and graph_dim > 0
    )
    if static:
        if config_dim is not None and config_dim != graph_dim:
            raise ValueError(
                f"{SPEAKER_EMBEDDING_ERROR_PREFIX}config-dim-mismatch "
                f"(model input is {graph_dim}, config.json speaker_embedding_dim "
                f"is {config_dim})"
            )
        return graph_dim
    if config_dim is None:
        raise ValueError(
            f"{SPEAKER_EMBEDDING_ERROR_PREFIX}dim-unknown "
            "(the model's speaker_embedding axis is dynamic and config.json "
            "has no speaker_embedding_dim)"
        )
    return config_dim


def resolve_session_speaker_embedding_dim(session, config: dict | None) -> int | None:
    """:func:`resolve_speaker_embedding_dim` for a loaded session and config."""
    config_dim = (
        config.get("speaker_embedding_dim") if isinstance(config, dict) else None
    )
    return resolve_speaker_embedding_dim(
        graph_speaker_embedding_dim(session), config_dim
    )


def check_speaker_embedding_dim(embedding: np.ndarray, dim: int, source: str) -> None:
    """Raise ``wrong-dim`` unless ``embedding`` is one vector of ``dim`` values."""
    shape = tuple(np.shape(embedding))
    if shape != (dim,):
        raise ValueError(
            f"{SPEAKER_EMBEDDING_ERROR_PREFIX}wrong-dim "
            f"({source} has shape {shape}, the model takes ({dim},))"
        )


def build_conditioning_feed(
    session,
    *,
    speaker_id: int | None = None,
    language_id: int | None = None,
    speaker_embedding: np.ndarray | None = None,
    speaker_embedding_dim: int | None = None,
) -> dict[str, np.ndarray]:
    """``sid`` / ``lid`` / ``speaker_embedding`` / mask, as the graph declares.

    * ``sid``: whenever declared (also with an embedding), the speaker id or 0.
    * ``lid``: whenever declared, the language id or 0.
    * ``speaker_embedding``: the given embedding as ``[1, width]``, else
      zeros of the width. The width is ``speaker_embedding_dim`` (resolved
      when the model was loaded, :func:`resolve_session_speaker_embedding_dim`)
      or, when not given, the graph's static width (a dynamic axis then
      raises ``piper-plus: speaker_embedding: dim-unknown``). An embedding whose size
      is not that width raises ``ValueError`` starting with
      ``piper-plus: speaker_embedding: wrong-dim`` (one that is not numbers,
      ``piper-plus: speaker_embedding: wrong-dtype``) before any run.
    * ``speaker_embedding_mask``: only when declared (the current zero-shot
      exports do not); 1 with an embedding, 0 for the zero fallback.

    Nothing is fed that the graph does not declare.
    """
    names = declared_input_names(session)
    feed: dict[str, np.ndarray] = {}
    if "sid" in names:
        sid = 0 if speaker_id is None else int(speaker_id)
        feed["sid"] = np.array([sid], dtype=np.int64)
    if "lid" in names:
        lid = 0 if language_id is None else int(language_id)
        feed["lid"] = np.array([lid], dtype=np.int64)
    width = None
    if "speaker_embedding" in names:
        width = (
            speaker_embedding_dim
            if speaker_embedding_dim is not None
            else resolve_session_speaker_embedding_dim(session, None)
        )
    if width is not None:
        if speaker_embedding is None:
            embedding = np.zeros((1, width), dtype=np.float32)
        else:
            try:
                embedding = np.asarray(speaker_embedding, dtype=np.float32)
            except (TypeError, ValueError):
                raise ValueError(
                    f"{SPEAKER_EMBEDDING_WRONG_DTYPE_ERROR}: expected numbers, "
                    f"got {type(speaker_embedding).__name__}"
                ) from None
            embedding = embedding.reshape(-1)
            check_speaker_embedding_dim(embedding, width, "the speaker embedding")
            embedding = embedding.reshape(1, width)
        feed["speaker_embedding"] = embedding
    if "speaker_embedding_mask" in names:
        mask = 1 if width is not None and speaker_embedding is not None else 0
        feed["speaker_embedding_mask"] = np.array([[mask]], dtype=np.int64)
    return feed


def check_audio_output_declared(session) -> list[str]:
    """The graph's output names; raise ``piper-plus: output: missing`` when
    none of them is ``output`` (no other output is read as the audio)."""
    output_names = [o.name for o in session.get_outputs()]
    if AUDIO_OUTPUT_NAME not in output_names:
        raise ValueError(
            f"{OUTPUT_MISSING_ERROR}: the model has no {AUDIO_OUTPUT_NAME!r} "
            f"output (outputs: {output_names})"
        )
    return output_names


def _audio_by_name(output_names: list[str], results) -> np.ndarray:
    audio = np.asarray(results[output_names.index(AUDIO_OUTPUT_NAME)])
    if audio.dtype != np.float32:
        raise ValueError(
            f"{OUTPUT_WRONG_DTYPE_ERROR}: {AUDIO_OUTPUT_NAME!r} is {audio.dtype}, "
            "expected float32"
        )
    return audio


def run_and_read_outputs(
    session, feed: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run the session and return ``(audio, durations)`` read by name.

    docs/spec/onnx-io-signature.toml [runtime_feed]:

    * a graph without an ``output`` output raises ``ValueError`` starting
      with ``piper-plus: output: missing`` before the run;
    * an audio output that is not float32 raises ``ValueError`` starting
      with ``piper-plus: output: wrong-dtype`` instead of being
      reinterpreted;
    * ``durations`` is ``None`` when the graph has no ``durations`` output,
      and also when it is not float32: the audio is still returned and a
      warning starting with ``piper-plus: durations: wrong-dtype`` is logged
      (no phoneme timing, no duration-based trim).
    """
    output_names = check_audio_output_declared(session)
    results = session.run(output_names, feed)
    audio = _audio_by_name(output_names, results)
    durations = None
    if DURATIONS_OUTPUT_NAME in output_names:
        durations = np.asarray(results[output_names.index(DURATIONS_OUTPUT_NAME)])
        if durations.dtype != np.float32:
            _LOGGER.warning(
                "%s: %r is %s, expected float32; treated as absent (no phoneme "
                "timing, no duration-based trim)",
                DURATIONS_WRONG_DTYPE_WARNING,
                DURATIONS_OUTPUT_NAME,
                durations.dtype,
            )
            durations = None
    return audio, durations


# ---------------------------------------------------------------------------
# Warmup
# ---------------------------------------------------------------------------

WARMUP_PHONEME_LENGTH = 100
DEFAULT_WARMUP_RUNS = 2


def warmup_onnx_session(
    session: onnxruntime.InferenceSession,
    *,
    runs: int = DEFAULT_WARMUP_RUNS,
    phoneme_length: int = WARMUP_PHONEME_LENGTH,
    read_audio_output: bool = True,
    speaker_embedding_dim: int | None = None,
) -> None:
    """Run dummy inference to trigger ORT graph optimisation and memory allocation.

    The first inference through an ONNX Runtime session is significantly
    slower because lazy optimisations and arena allocation happen at that
    point.  Running a small dummy input before real traffic eliminates
    that cold-start penalty.

    ``speaker_embedding_dim`` is the width the caller resolved with
    :func:`resolve_session_speaker_embedding_dim` when it loaded the model.
    Without it the model's static axis is used; a dynamic axis then raises
    ``dim-unknown`` (no 192 / 256 is guessed).

    Set the environment variable ``PIPER_PLUS_DISABLE_WARMUP=1`` to skip.

    ``read_audio_output=False`` is for a graph that is not a whole TTS model
    (the streaming encoder): its outputs are run but not checked for an
    ``output`` audio tensor.
    """
    if os.environ.get("PIPER_PLUS_DISABLE_WARMUP", "").lower() in ("1", "true", "yes"):
        return
    if runs <= 0:
        return
    if speaker_embedding_dim is None:
        # Fails loud (outside the non-fatal block) on a dynamic axis.
        speaker_embedding_dim = resolve_session_speaker_embedding_dim(session, None)
    try:
        # Dummy input: fill with phoneme ID 8, bookend with BOS=1 / EOS=2
        phoneme_ids = np.full((1, phoneme_length), 8, dtype=np.int64)
        phoneme_ids[0, 0] = 1  # BOS
        phoneme_ids[0, -1] = 2  # EOS
        input_lengths = np.array([phoneme_length], dtype=np.int64)
        scales = np.array(
            [DEFAULT_NOISE_SCALE, DEFAULT_LENGTH_SCALE, DEFAULT_NOISE_W],
            dtype=np.float32,
        )

        # Only the inputs the graph declares ([runtime_feed]): sid / lid 0,
        # the zero embedding of the graph width with mask 0 when declared.
        inputs: dict[str, np.ndarray] = {
            "input": phoneme_ids,
            "input_lengths": input_lengths,
            "scales": scales,
            **build_conditioning_feed(
                session, speaker_embedding_dim=speaker_embedding_dim
            ),
        }
        if "prosody_features" in declared_input_names(session):
            inputs["prosody_features"] = np.zeros(
                (1, phoneme_length, 3), dtype=np.int64
            )

        if read_audio_output:
            output_names = check_audio_output_declared(session)
        else:
            output_names = [o.name for o in session.get_outputs()]
        t0 = time.perf_counter()
        for i in range(runs):
            results = session.run(output_names, inputs)
            if i == 0 and read_audio_output:
                audio = results[output_names.index(AUDIO_OUTPUT_NAME)]
                # onnxruntime returns ndarrays; a test double may not.
                if isinstance(audio, np.ndarray):
                    _audio_by_name(output_names, results)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        _LOGGER.info("Warmup completed (%d runs in %.0fms)", runs, elapsed_ms)
    except Exception as e:
        # A graph without an "output" output (checked before any run) or
        # with a non-float32 one is logged here like any other warmup
        # failure ("Warmup failed (non-fatal): piper-plus: output: missing
        # ..." / "... wrong-dtype ..."); the load succeeds and synthesis
        # raises the same error, as the C# / Go / WASM warmups do. A
        # non-float32 durations output is not reported here: each synthesis
        # warns about it.
        _LOGGER.warning("Warmup failed (non-fatal): %s", e)
