"""Inference configuration for piper-plus."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .const import DEFAULT_SENTENCE_SILENCE


def resolve_language_id(
    language: str, language_id_map: Mapping[str, int] | None
) -> int:
    """Resolve a ``--language`` value to an id in ``language_id_map``.

    ``language`` is a language code from the model config's
    ``language_id_map`` (e.g. ``es``) or a numeric language id, as the C++
    CLI accepts. Raises :class:`ValueError` with a message naming the
    available codes when the value is not in the map, or when the model has
    no ``language_id_map``.
    """
    if not language_id_map:
        raise ValueError(
            f"--language {language!r}: the model config has no language_id_map, "
            "so the language cannot be selected"
        )
    available = ", ".join(
        code for code, _ in sorted(language_id_map.items(), key=lambda kv: kv[1])
    )
    if language.isdigit():
        language_id = int(language)
        if language_id in language_id_map.values():
            return language_id
        raise ValueError(
            f"--language: language id {language_id} is not in this model's "
            f"language_id_map (available: {available})"
        )
    if language in language_id_map:
        return int(language_id_map[language])
    raise ValueError(
        f"--language: {language!r} is not in this model's language_id_map "
        f"(available: {available})"
    )


@dataclass
class InferenceConfig:
    """Configuration for TTS inference."""

    # Model configuration
    model_path: str | Path
    config_path: str | Path | None = None

    # Voice parameters
    speaker_id: int | None = None
    speaker_embedding: list[float] | None = None

    # Language for text input: the --language value (code or numeric id) and
    # the id it resolves to through the model's language_id_map. The id is
    # resolved after the voice is loaded (see resolve_language_id).
    language: str | None = None
    language_id: int | None = None

    # Synthesis parameters. None (flag not given) is passed on as None, so
    # PiperVoice uses the config's ``inference`` section, else 0.4 / 1.0 /
    # 0.5 (piper_plus.config.resolve_scales, Issue #1071).
    noise_scale: float | None = None
    length_scale: float | None = None
    noise_w: float | None = None

    # Audio parameters
    volume: float = 1.0
    sentence_silence: float = DEFAULT_SENTENCE_SILENCE
    sample_rate: int | None = None  # Auto-detected from model

    # Output configuration
    output_format: str = "wav"  # wav, raw
    output_file: str | Path | None = None
    output_dir: str | Path | None = None

    # Playback
    auto_play: bool = False

    # Hardware acceleration
    use_cuda: bool = False

    # Input configuration
    input_files: list[str | Path] = field(default_factory=list)
    direct_text: str | None = None

    def to_synthesize_args(self) -> dict:
        """Convert to arguments for synthesize methods."""
        import numpy as np

        args: dict = {
            "speaker_id": self.speaker_id,
            "length_scale": self.length_scale,
            "noise_scale": self.noise_scale,
            "noise_w": self.noise_w,
            "sentence_silence": self.sentence_silence,
            "volume": self.volume,
        }
        if self.language_id is not None:
            args["language_id"] = self.language_id
        if self.speaker_embedding is not None:
            args["speaker_embedding"] = np.array(
                self.speaker_embedding, dtype=np.float32
            )
        return args

    @classmethod
    def from_args(cls, args) -> "InferenceConfig":
        """Create from argparse arguments."""
        # Load speaker embedding from file if --speaker-embedding was given
        speaker_embedding: list[float] | None = None
        speaker_embedding_path = getattr(args, "speaker_embedding", None)
        if speaker_embedding_path is not None:
            import numpy as np

            raw = np.load(speaker_embedding_path)
            speaker_embedding = raw.flatten().tolist()

        return cls(
            model_path=args.model,
            config_path=args.config,
            speaker_id=args.speaker,
            noise_scale=args.noise_scale,
            length_scale=args.length_scale,
            noise_w=args.noise_w,
            volume=args.volume,
            sentence_silence=args.sentence_silence,
            output_format="raw" if args.output_raw else "wav",
            output_file=args.output_file,
            output_dir=args.output_dir,
            auto_play=args.auto_play,
            use_cuda=args.cuda,
            input_files=args.input_file or [],
            direct_text=args.text,
            speaker_embedding=speaker_embedding,
            language=getattr(args, "language", None),
        )
