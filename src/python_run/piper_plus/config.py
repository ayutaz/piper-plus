"""Piper configuration.

The ``speaker_embedding`` width is resolved here when a voice loads
(:func:`resolve_speaker_embedding_dim`, the same rule and names as every
runtime: ``docs/spec/inference-input-contract.toml``
``[speaker_embedding.resolution]``).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class PhonemeType(StrEnum):
    OPENJTALK = "openjtalk"
    BILINGUAL = "bilingual"
    MULTILINGUAL = "multilingual"


SPEAKER_EMBEDDING_ERROR_PREFIX = "piper-plus: speaker_embedding: "
SPEAKER_EMBEDDING_DIM_KEY = "speaker_embedding_dim"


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
    if _is_int(graph_dim) and graph_dim > 0:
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

    hop_size: int = 256
    """STFT hop length in samples (default: 256 for VITS medium quality)"""

    num_languages: int = 1
    """Number of languages"""

    language_id_map: Mapping[str, int] | None = None
    """Language code -> language id (e.g. {"ja": 0, "en": 1})"""

    speaker_embedding_dim: Any = None
    """config.json's optional ``speaker_embedding_dim`` (``None`` when absent);
    checked against the model by :func:`resolve_speaker_embedding_dim`."""

    @staticmethod
    def from_dict(config: dict[str, Any]) -> "PiperConfig":
        inference = config.get("inference", {})

        return PiperConfig(
            num_symbols=config["num_symbols"],
            # Informational: the graph decides whether sid is fed
            # (onnx-io-signature.toml [runtime_feed] config_gates_load =
            # false), so a config without num_speakers still loads.
            num_speakers=config.get("num_speakers", 1),
            sample_rate=config["audio"]["sample_rate"],
            noise_scale=inference.get("noise_scale", 0.4),
            length_scale=inference.get("length_scale", 1.0),
            noise_w=inference.get("noise_w", inference.get("noise_scale_w", 0.5)),
            hop_size=config.get("audio", {}).get("hop_size", 256),
            phoneme_id_map=config["phoneme_id_map"],
            phoneme_type=PhonemeType(config.get("phoneme_type", "multilingual")),
            num_languages=config.get("num_languages", 1),
            language_id_map=config.get("language_id_map"),
            speaker_embedding_dim=config.get(SPEAKER_EMBEDDING_DIM_KEY),
        )
