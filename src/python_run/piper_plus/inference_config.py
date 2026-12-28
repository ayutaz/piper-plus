"""Inference configuration for piper-plus."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .const import DEFAULT_SENTENCE_SILENCE


# docs/spec/pt-dialect-contract.toml [language_codes]: the Portuguese codes
# every runtime accepts and the phonemizer language each one reads with
# (``pt`` the BR rules, ``pt-PT`` the EU rules). All five give the model the
# id of ``pt`` in its language_id_map; other spellings (``PT-pt``) are not
# accepted (Issue #1399).
PT_DIALECT_CODES: Mapping[str, str] = {
    "pt": "pt",
    "pt-BR": "pt",
    "pt-br": "pt",
    "pt-PT": "pt-PT",
    "pt-pt": "pt-PT",
}


# The single language codes the runtime's G2P reads (phonemize/: Japanese,
# English, Chinese, Spanish, French, Portuguese BR / EU, Swedish; Korean is a
# gap of this runtime, docs/spec/feature-matrix.toml lang_ko) and the
# Portuguese spellings of PT_DIALECT_CODES.
G2P_LANGUAGE_CODES: frozenset[str] = frozenset(
    {"ja", "en", "zh", "es", "fr", "pt", "pt-PT", "sv", *PT_DIALECT_CODES}
)


# The attribute (``logging`` ``extra``) of the library's no_map warning
# record: PiperVoice logs it once per voice; the CLI, which prints its own
# line, drops records that carry it ([language_resolution]
# library_no_map_warning).
NO_LANGUAGE_MAP_WARNING_ATTR = "piper_plus_no_language_map"


class LanguageNotInModelError(ValueError):
    """A language code or id the model's ``language_id_map`` does not have.

    The message is one line: ``piper-plus: language_id:
    unknown-language-code (...)`` for a code, ``piper-plus: language_id:
    out-of-range (...)`` for a numeric id (B-2 D9,
    ``docs/spec/cli-flag-contract.toml`` ``[language_resolution]``).
    """

    def __init__(self, message: str):
        super().__init__(message)
        # The line for an HTTP 400: the handlers send this field instead of
        # serializing the exception object, which CodeQL treats as a
        # possible stack-trace exposure (the text is the same).
        self.public_message = message


@dataclass(frozen=True)
class LanguageSelection:
    """What a language code (or numeric id) selects for a model.

    ``language_id`` is the id for the model's ``lid`` input (``None`` for a
    model without a ``language_id_map``). ``phonemizer_language`` is the
    code the G2P reads Latin-script text with (``None`` for a numeric id:
    the language of that id). ``warning`` is set for a model without a
    ``language_id_map``: the language cannot be checked, so the code only
    selects the G2P rules (Issue #1019 rule 4).
    """

    language_id: int | None
    phonemizer_language: str | None
    warning: str | None = None


def split_language_codes(language: str) -> list[str]:
    """The codes of ``language``, a code or a ``-`` combination; a Portuguese
    code of :data:`PT_DIALECT_CODES` is one code (``ja-pt-PT`` is ``ja`` and
    ``pt-PT``), as ``piper_train.infer_onnx.split_language_codes``."""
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


def check_text_language_without_map(language: str) -> None:
    """Refuse a language code no G2P of this runtime reads (text input of a
    model without a ``language_id_map``).

    ``docs/spec/cli-flag-contract.toml`` ``[language_resolution]``
    ``no_map_unknown_text_code``: without a map the code is not checked
    against the model, but the text still needs a G2P for it. A code (or one
    code of a combination) outside :data:`G2P_LANGUAGE_CODES` raises
    :class:`LanguageNotInModelError` (``piper-plus: language_id:
    unknown-language-code (...)``). A numeric id and ``""`` are not codes
    and pass.
    """
    if not language or language.isdigit():
        return
    unknown = [c for c in split_language_codes(language) if c not in G2P_LANGUAGE_CODES]
    if unknown:
        raise LanguageNotInModelError(
            "piper-plus: language_id: unknown-language-code "
            f"(language {language!r}: {unknown[0]!r} is not a language the G2P "
            "reads, and the model config has no language_id_map; G2P "
            f"languages: {', '.join(sorted(G2P_LANGUAGE_CODES))})"
        )


def model_languages_without_map(num_languages: object) -> int | None:
    """The number N of a map-less model's languages ``[0, N)``, else None.

    ``[language_resolution]`` ``language_set``: without a
    ``language_id_map`` the languages are ``[0, N)`` when ``num_languages``
    N (an int, not a bool) is > 1; otherwise the model has none (no_map).
    """
    if (
        isinstance(num_languages, int)
        and not isinstance(num_languages, bool)
        and num_languages > 1
    ):
        return num_languages
    return None


def resolve_language(
    language: str,
    language_id_map: Mapping[str, int] | None,
    num_languages: object = None,
) -> LanguageSelection:
    """Resolve a language code or numeric id against ``language_id_map``.

    ``language`` is a code of the map (e.g. ``es``), one of the Portuguese
    codes of :data:`PT_DIALECT_CODES` (the id of ``pt``, the G2P of the
    dialect), or a numeric language id as the C++ CLI accepts. Raises
    :class:`LanguageNotInModelError` naming the value and the available
    codes when the map has no such language. A model without a map gets no
    id and a ``warning``, except a numeric id of a model whose
    *num_languages* N (config.json's) is > 1: an id in ``[0, N)`` is kept
    and one outside it is out-of-range ([language_resolution]
    ``language_set``). ``""`` is no language (Issue #1019 rule 8): no
    id, no G2P language, no warning, as when no language is given.
    """
    if not language:
        return LanguageSelection(None, None)
    if language.isdigit():
        phonemizer_language = None
        key = language
    else:
        phonemizer_language = PT_DIALECT_CODES.get(language, language)
        key = "pt" if language in PT_DIALECT_CODES else language
    if not language_id_map and language.isdigit():
        count = model_languages_without_map(num_languages)
        if count is not None:
            # No map but num_languages N > 1: the ids [0, N), as a JSONL
            # line's language_id ([language_resolution] language_set).
            language_id = int(language)
            if language_id < count:
                return LanguageSelection(language_id, None)
            raise LanguageNotInModelError(
                "piper-plus: language_id: out-of-range "
                f"(language id {language_id} is not in this model's languages "
                f"[0, {count}); no language_id_map in the config)"
            )
    if not language_id_map:
        return LanguageSelection(
            None,
            phonemizer_language,
            f"language {language!r}: the model config has no language_id_map; "
            "the model gets no language id",
        )
    available = ", ".join(
        code for code, _ in sorted(language_id_map.items(), key=lambda kv: kv[1])
    )
    if language.isdigit():
        language_id = int(language)
        if language_id in language_id_map.values():
            return LanguageSelection(language_id, None)
        raise LanguageNotInModelError(
            "piper-plus: language_id: out-of-range "
            f"(language id {language_id} is not in this model's "
            f"language_id_map; available: {available})"
        )
    if key in language_id_map:
        return LanguageSelection(int(language_id_map[key]), phonemizer_language)
    raise LanguageNotInModelError(
        "piper-plus: language_id: unknown-language-code "
        f"(language {language!r} is not in this model's language_id_map; "
        f"available: {available})"
    )


def resolve_language_id(
    language: str, language_id_map: Mapping[str, int] | None
) -> int | None:
    """The id :func:`resolve_language` selects (``None`` without a map)."""
    return resolve_language(language, language_id_map).language_id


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
        if self.language and not self.language.isdigit():
            # The code also selects the G2P rules (a Portuguese dialect code
            # reads with its dialect, docs/spec/pt-dialect-contract.toml).
            args["language"] = self.language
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
            # --language "" is no --language (Issue #1019 rule 8).
            language=getattr(args, "language", None) or None,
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
