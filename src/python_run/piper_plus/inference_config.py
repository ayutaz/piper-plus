"""Inference configuration for piper-plus."""

import math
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

    # Synthesis parameters
    noise_scale: float = 0.4
    length_scale: float = 1.0
    noise_w: float = 0.5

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
            speaker_embedding = load_speaker_embedding_file(
                speaker_embedding_path
            ).tolist()

        return cls(
            model_path=args.model,
            config_path=args.config,
            speaker_id=args.speaker,
            noise_scale=args.noise_scale if args.noise_scale is not None else 0.4,
            length_scale=args.length_scale if args.length_scale is not None else 1.0,
            noise_w=args.noise_w if args.noise_w is not None else 0.5,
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


# .npy dtypes a speaker embedding file may hold (Issue #1422): float32 or
# float64 in either byte order, float64 cast to float32. The Rust, Go, C# and
# C++ CLIs read the same set (tests/fixtures/speaker_embedding/cases.json).
_SPEAKER_EMBEDDING_DTYPES = ("<f4", ">f4", "<f8", ">f8")


# Prefix of the --speaker-embedding file errors
# (inference-input-contract.toml [speaker_embedding.error_codes]); the CLI
# prints them as one stderr line.
_SPEAKER_EMBEDDING_ERROR = "piper-plus: speaker_embedding: "


def load_speaker_embedding_file(path):
    """Read a ``--speaker-embedding`` .npy file as flat float32 values.

    ``np.load(path).flatten()`` narrowed to what an embedding can be, as every
    runtime reads it: the dtype is float32 or float64 (else ``ValueError``
    naming ``dtype``); ``fortran_order`` is read only with at most one
    dimension above 1 (else ``fortran_order``); a file with fewer data bytes
    than its shape is ``truncated``; one with no values (shape ``(0,)``) is
    refused too. Every error is a ``ValueError`` whose
    message starts with ``piper-plus: speaker_embedding: file-not-found``
    (no such file) or ``piper-plus: speaker_embedding: unreadable`` (it
    cannot be opened, is not .npy, or is one of the cases above, named in
    the message), the codes every runtime's CLI prints.
    """
    import numpy as np
    from numpy.lib import format as npy_format

    try:
        with open(path, "rb") as f:
            version = npy_format.read_magic(f)
            if version == (1, 0):
                shape, fortran, dtype = npy_format.read_array_header_1_0(f)
            else:
                shape, fortran, dtype = npy_format.read_array_header_2_0(f)
    except FileNotFoundError as exc:
        raise ValueError(
            f"{_SPEAKER_EMBEDDING_ERROR}file-not-found ({path}: no such file)"
        ) from exc
    except OSError as exc:
        raise ValueError(
            f"{_SPEAKER_EMBEDDING_ERROR}unreadable ({path}: {exc.strerror or exc})"
        ) from exc
    except ValueError as exc:
        raise ValueError(
            f"{_SPEAKER_EMBEDDING_ERROR}unreadable ({path} is not an .npy file: {exc})"
        ) from exc
    if dtype.str not in _SPEAKER_EMBEDDING_DTYPES:
        raise ValueError(
            f"{_SPEAKER_EMBEDDING_ERROR}unreadable ({path}: unsupported dtype "
            f"{dtype.str!r}; float32 or float64: "
            f"{', '.join(_SPEAKER_EMBEDDING_DTYPES)})"
        )
    if fortran and sum(1 for dim in shape if dim > 1) > 1:
        raise ValueError(
            f"{_SPEAKER_EMBEDDING_ERROR}unreadable ({path}: fortran_order "
            "with more than one dimension above 1 is not read; save the array "
            "in C order)"
        )
    if math.prod(shape) == 0:
        # No values (shape (0,), or any zero axis): nothing to feed, whatever
        # the model's width is.
        raise ValueError(
            f"{_SPEAKER_EMBEDDING_ERROR}unreadable ({path}: no values, "
            f"shape {tuple(shape)})"
        )
    try:
        array = np.load(path)
    except ValueError as exc:
        raise ValueError(
            f"{_SPEAKER_EMBEDDING_ERROR}unreadable ({path}: truncated data: {exc})"
        ) from exc
    return array.flatten().astype(np.float32)
