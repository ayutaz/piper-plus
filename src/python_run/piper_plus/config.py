"""Piper configuration.

How config.json is read is shared by every runtime
(``docs/spec/inference-input-contract.toml``, cases in
``tests/fixtures/config/config_interpretation_cases.json``, Issues #1071 and
#1082). This module is the Python runtime's one place for it:
:func:`resolve_scales`, :func:`parse_phoneme_type` and
:func:`resolve_speaker_embedding_dim`.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from .input_checks import (
    check_config_dtypes,
    check_phoneme_id_aliases,
    config_num_symbols,
)
from .timing import DEFAULT_HOP_LENGTH


def resolve_hop_size(config: Mapping[str, Any] | None) -> int:
    """The hop length of *config*: ``audio.hop_size`` when it is a positive
    JSON integer, else :data:`~piper_plus.timing.DEFAULT_HOP_LENGTH` (256).

    A missing, zero or negative value falls back to the default in every
    runtime (docs/spec/short-text-contract.toml ``[trim] default_hop_size``,
    shared cases ``trim.hop_size_cases`` of
    tests/fixtures/short_text/contract.json). A value that is not an integer
    (``"256"``, ``256.0``) stops the load of config.json with
    ``piper-plus: config: wrong-dtype``
    (:func:`piper_plus.input_checks.check_config_dtypes`), so it does not
    reach here from a loaded config.
    """
    audio = (config or {}).get("audio")
    hop = audio.get("hop_size") if isinstance(audio, Mapping) else None
    if isinstance(hop, int) and not isinstance(hop, bool) and hop > 0:
        return hop
    return DEFAULT_HOP_LENGTH


class PhonemeType(StrEnum):
    OPENJTALK = "openjtalk"
    BILINGUAL = "bilingual"
    MULTILINGUAL = "multilingual"


# Scales used when neither the caller nor the config's ``inference`` section
# gives a value ([scales] default_* of docs/spec/inference-input-contract.toml).
DEFAULT_NOISE_SCALE = 0.4
DEFAULT_LENGTH_SCALE = 1.0
DEFAULT_NOISE_W = 0.5

DEFAULT_PHONEME_TYPE = PhonemeType.MULTILINGUAL
# The sample rate of a config without ``audio.sample_rate`` (or with a null
# ``audio``), as the training-side infer_onnx and PiperPlus read one.
DEFAULT_SAMPLE_RATE = 22050
CONFIG_ERROR_PREFIX = "piper-plus: config: "
SPEAKER_EMBEDDING_ERROR_PREFIX = "piper-plus: speaker_embedding: "
SPEAKER_EMBEDDING_DIM_KEY = "speaker_embedding_dim"


def resolve_scales(
    inference: Mapping[str, Any] | None,
    *,
    noise_scale: float | None = None,
    length_scale: float | None = None,
    noise_w: float | None = None,
) -> tuple[float, float, float]:
    """``(noise_scale, length_scale, noise_w)`` to feed the model.

    Each value is the one the caller gave (not ``None``), else the config's
    ``inference`` section, else the fallback 0.4 / 1.0 / 0.5. A value given
    by the caller wins even when it equals the fallback. The config's
    ``noise_w`` is read from ``noise_w``, else from the legacy key
    ``noise_scale_w``.
    """
    section: Mapping[str, Any] = inference or {}

    def _pick(explicit: float | None, keys: tuple[str, ...], fallback: float):
        if explicit is not None:
            return float(explicit)
        for key in keys:
            if section.get(key) is not None:
                return float(section[key])
        return fallback

    return (
        _pick(noise_scale, ("noise_scale",), DEFAULT_NOISE_SCALE),
        _pick(length_scale, ("length_scale",), DEFAULT_LENGTH_SCALE),
        _pick(noise_w, ("noise_w", "noise_scale_w"), DEFAULT_NOISE_W),
    )


def parse_phoneme_type(config: Mapping[str, Any]) -> PhonemeType:
    """The config's ``phoneme_type``; ``multilingual`` when it is absent.

    Only the exact lowercase ``openjtalk`` / ``bilingual`` / ``multilingual``
    are accepted (``bilingual`` is phonemized as ``multilingual``). Anything
    else (``espeak``, ``text``, an empty string, other case) raises
    :class:`ValueError` with ``piper-plus: config: unsupported-phoneme-type``,
    so the voice fails to load instead of using another phonemizer.
    """
    if "phoneme_type" not in config:
        return DEFAULT_PHONEME_TYPE
    value = config["phoneme_type"]
    if isinstance(value, str):
        for member in PhonemeType:
            if value == member.value:
                return member
    accepted = ", ".join(member.value for member in PhonemeType)
    raise ValueError(
        f"{CONFIG_ERROR_PREFIX}unsupported-phoneme-type "
        f"(got {value!r}; accepted: {accepted})"
    )


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def resolve_speaker_embedding_dim(
    graph_dim: int | str | None, config_dim: Any
) -> int | None:
    """Width of the ``speaker_embedding`` input, resolved when a voice loads.

    *graph_dim* is the second axis of the model's ``speaker_embedding``
    input: a positive integer when static, anything else (a symbolic name,
    ``-1``, ``0``) when dynamic, or ``None`` when the model has no such
    input. *config_dim* is config.json's optional top-level
    ``speaker_embedding_dim`` (``None`` when absent).

    Returns ``None`` when the model has no ``speaker_embedding`` input.
    Raises :class:`ValueError` with ``piper-plus: speaker_embedding:`` and
    ``invalid-config-dim`` (config value not a positive integer),
    ``config-dim-mismatch`` (config disagrees with a static axis) or
    ``dim-unknown`` (dynamic axis and no config value). No 192 / 256 is
    assumed.
    """
    if graph_dim is None:
        return None
    if config_dim is not None and (not _is_int(config_dim) or config_dim <= 0):
        raise ValueError(
            f"{SPEAKER_EMBEDDING_ERROR_PREFIX}invalid-config-dim "
            f"(config {SPEAKER_EMBEDDING_DIM_KEY} = {config_dim!r}, "
            "must be a positive integer)"
        )
    if isinstance(graph_dim, int) and not isinstance(graph_dim, bool) and graph_dim > 0:
        if config_dim is not None and config_dim != graph_dim:
            raise ValueError(
                f"{SPEAKER_EMBEDDING_ERROR_PREFIX}config-dim-mismatch "
                f"(model input has {graph_dim}, config "
                f"{SPEAKER_EMBEDDING_DIM_KEY} = {config_dim})"
            )
        return graph_dim
    if config_dim is None:
        raise ValueError(
            f"{SPEAKER_EMBEDDING_ERROR_PREFIX}dim-unknown "
            f"(the model's speaker_embedding width is dynamic ({graph_dim!r}) "
            f"and the config has no {SPEAKER_EMBEDDING_DIM_KEY})"
        )
    return config_dim


def session_speaker_embedding_dim(session: Any) -> int | str | None:
    """The ``graph_dim`` of :func:`resolve_speaker_embedding_dim` for an
    ONNX Runtime session: the second axis of its ``speaker_embedding``
    input, ``"dynamic"`` when the axis is missing or not a positive integer,
    ``None`` when the session has no such input."""
    try:
        inputs = list(session.get_inputs())
    except TypeError:  # a stand-in session that lists no inputs
        return None
    for inp in inputs:
        if getattr(inp, "name", None) != "speaker_embedding":
            continue
        shape = getattr(inp, "shape", None)
        shape = list(shape) if isinstance(shape, (list, tuple)) else []
        if len(shape) >= 2 and _is_int(shape[1]) and shape[1] > 0:
            return shape[1]
        return "dynamic"
    return None


@dataclass
class PiperConfig:
    """Piper configuration"""

    num_symbols: int
    """Number of phonemes"""

    num_speakers: int
    """Number of speakers"""

    sample_rate: int
    """Sample rate of output audio"""

    length_scale: float
    noise_scale: float
    noise_w: float

    phoneme_id_map: Mapping[str, Sequence[int]]
    """Phoneme -> [id,]"""

    phoneme_type: PhonemeType

    hop_size: int = DEFAULT_HOP_LENGTH
    """STFT hop length in samples (default: 256 for VITS medium quality)"""

    num_languages: int = 1
    """Number of languages"""

    language_id_map: Mapping[str, int] | None = None
    """Language code -> language id (e.g. {"ja": 0, "en": 1})"""

    speaker_embedding_dim: Any = None
    """config.json's optional ``speaker_embedding_dim`` (``None`` when absent);
    checked against the model by :func:`resolve_speaker_embedding_dim`."""

    phoneme_id_aliases: Mapping[str, str] = field(default_factory=dict)
    """config.json's ``phoneme_id_aliases`` (alias key -> canonical key,
    ``{}`` when absent; docs/spec/phoneme-alias-contract.toml). The alias
    keys are ordinary ``phoneme_id_map`` keys, so encoding needs nothing
    else; the phoneme timing names skip them
    (:func:`piper_plus.timing.build_phoneme_id_reverse_map`)."""

    @staticmethod
    def from_dict(config: dict[str, Any]) -> "PiperConfig":
        """The config of a parsed config.json.

        A value of the wrong JSON type, or an integer outside its range, is a
        ``ValueError`` ``piper-plus: config: wrong-dtype`` / ``out-of-range``
        (:func:`piper_plus.input_checks.check_config_dtypes`; the loaders add
        the file's path). A checked key whose value is null is the absent
        key: no ``audio`` (or a null one) is 22050 Hz with a hop of 256.
        """
        check_config_dtypes(config)
        # The scales held here are the ones used when a caller passes None.
        noise_scale, length_scale, noise_w = resolve_scales(config.get("inference"))
        audio = config.get("audio") or {}
        sample_rate = audio.get("sample_rate")
        num_speakers = config.get("num_speakers")
        num_languages = config.get("num_languages")

        return PiperConfig(
            # num_symbols, else the largest phoneme_id_map id + 1 (as the
            # JSONL phoneme_ids check reads it), else 0.
            num_symbols=config_num_symbols(config) or 0,
            # Informational: the graph decides whether sid is fed
            # (onnx-io-signature.toml [runtime_feed] config_gates_load =
            # false), so a config without num_speakers still loads.
            num_speakers=1 if num_speakers is None else num_speakers,
            sample_rate=DEFAULT_SAMPLE_RATE if sample_rate is None else sample_rate,
            noise_scale=noise_scale,
            length_scale=length_scale,
            noise_w=noise_w,
            hop_size=resolve_hop_size(config),
            # Text input needs it (the CLI says so with one line); a
            # phoneme_ids input does not.
            phoneme_id_map=config.get("phoneme_id_map") or {},
            phoneme_type=parse_phoneme_type(config),
            num_languages=1 if num_languages is None else num_languages,
            language_id_map=config.get("language_id_map"),
            speaker_embedding_dim=config.get(SPEAKER_EMBEDDING_DIM_KEY),
            phoneme_id_aliases=check_phoneme_id_aliases(config),
        )
