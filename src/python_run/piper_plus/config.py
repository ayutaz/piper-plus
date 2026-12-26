"""Piper configuration"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from .timing import DEFAULT_HOP_LENGTH


def resolve_hop_size(config: Mapping[str, Any] | None) -> int:
    """The hop length of *config*: ``audio.hop_size`` when it is a positive
    whole number, else :data:`~piper_plus.timing.DEFAULT_HOP_LENGTH` (256).

    A missing, zero or negative value falls back to the default in every
    runtime (docs/spec/short-text-contract.toml ``[trim] default_hop_size``,
    shared cases ``trim.hop_size_cases`` of
    tests/fixtures/short_text/contract.json).
    """
    audio = (config or {}).get("audio")
    hop = audio.get("hop_size") if isinstance(audio, Mapping) else None
    if (
        isinstance(hop, (int, float))
        and not isinstance(hop, bool)
        and hop > 0
        and float(hop).is_integer()
    ):
        return int(hop)
    return DEFAULT_HOP_LENGTH


class PhonemeType(StrEnum):
    OPENJTALK = "openjtalk"
    BILINGUAL = "bilingual"
    MULTILINGUAL = "multilingual"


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

    @staticmethod
    def from_dict(config: dict[str, Any]) -> "PiperConfig":
        inference = config.get("inference", {})

        return PiperConfig(
            num_symbols=config["num_symbols"],
            num_speakers=config["num_speakers"],
            sample_rate=config["audio"]["sample_rate"],
            noise_scale=inference.get("noise_scale", 0.4),
            length_scale=inference.get("length_scale", 1.0),
            noise_w=inference.get("noise_w", inference.get("noise_scale_w", 0.5)),
            hop_size=resolve_hop_size(config),
            phoneme_id_map=config["phoneme_id_map"],
            phoneme_type=PhonemeType(config.get("phoneme_type", "multilingual")),
            num_languages=config.get("num_languages", 1),
            language_id_map=config.get("language_id_map"),
        )
