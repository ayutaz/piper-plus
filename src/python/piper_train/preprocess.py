#!/usr/bin/env python3
import argparse
import csv
import dataclasses
import gc
import itertools
import json
import logging
import os
import queue
import signal
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from multiprocessing import JoinableQueue, Process, Queue
from pathlib import Path

from tqdm import tqdm

# piper_plus_g2p: G2P and encoding
from piper_plus_g2p.custom_dict import CustomDictionary
from piper_plus_g2p.encode.encoder import PiperEncoder
from piper_plus_g2p.encode.id_maps import get_phoneme_id_map
from piper_plus_g2p.encode.pua import map_token
from piper_plus_g2p.japanese import JapanesePhonemizer
from piper_plus_g2p.multilingual import MultilingualPhonemizer, UnicodeLanguageDetector
from piper_plus_g2p.registry import resolve_language_alias

from . import f0_extraction, worker_threads
from .f0_extraction import cache_f0
from .norm_audio import cache_norm_audio, cache_norm_audio_fast, make_silence_detector
from .tools.phoneme_aliases import (
    CONFIG_KEY as _ALIASES_KEY,
    AliasSelectionError,
    alias_table as _alias_table,
    apply_to_config as _apply_phoneme_aliases,
    canonical_keys as _canonical_keys,
)


_DIR = Path(__file__).parent
_VERSION = (_DIR / "VERSION").read_text(encoding="utf-8").strip()
_LOGGER = logging.getLogger("preprocess")
_DEFAULT_CUSTOM_DICT_PATH = (
    _DIR.parent.parent.parent / "data" / "dictionaries" / "user_custom_dict.json"
)

# STFT settings of the cached spectrograms. They are the model's
# (VitsModel filter_length / hop_length / win_length; the MB-iSTFT decoder
# upsamples by 256 = hop_length), which no training option changes. F0 is
# extracted with the same hop so its frames line up with the spectrogram's.
SPEC_FILTER_LENGTH = 1024
SPEC_HOP_LENGTH = 256
SPEC_WINDOW_LENGTH = 1024

# signal.SIGALRM / signal.alarm() are Unix-only; guard all uses.
_HAS_SIGALRM = hasattr(signal, "SIGALRM")

# How often the parent checks that the workers are still running while it
# waits for results (Issue #1010).
_RESULT_POLL_SECONDS = 1.0

# A worker tries an utterance that raised once more (a transient failure, such
# as one en utterance in 36,070 that passed when run again); a timeout is not
# retried. Utterances that still fail are listed in this file of the output
# directory (``<utt_id>\t<reason>``), and the parent logs the first ids.
_UTTERANCE_ATTEMPTS = 2
FAILED_UTTERANCES_FILE = "failed_utterances.txt"
_MAX_FAILED_IDS_LOGGED = 20


class PhonemeType(StrEnum):
    OPENJTALK = "openjtalk"
    """Phonemes come from pyopenjtalk for Japanese"""

    BILINGUAL = "bilingual"
    """Phonemes come from bilingual phonemizer (JA+EN)"""

    MULTILINGUAL = "multilingual"
    """Phonemes come from multilingual phonemizer (N languages, or one
    non-Japanese language on the shared multilingual symbol set)"""


# -----------------------------------------------------------------------------
# Language selection (Issue #995)
#
# Preprocessing uses the native G2P (piper_plus_g2p) only. The eSpeak and
# codepoint workers of upstream Piper were removed: every piper-plus runtime
# refuses to load a config whose phoneme_type is "espeak" or "text"
# ("piper-plus: config: unsupported-phoneme-type", [phoneme_type] in
# docs/spec/inference-input-contract.toml, Issue #1082). Before #1082 the Go
# runtime synthesized "espeak" with its English G2P and the C++ runtime warned
# and used the multilingual G2P, so such a config did load there.
# -----------------------------------------------------------------------------


class LanguageError(ValueError):
    """``--language`` / ``--phoneme-type`` / output directory not usable."""


def _resolve_custom_dict_path(path: Path | None) -> Path | None:
    """Resolve the optional custom dictionary without silently degrading."""
    if path is not None:
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_file():
            raise LanguageError(f"--custom-dict file not found: {path}")
        return resolved

    if _DEFAULT_CUSTOM_DICT_PATH.is_file():
        return _DEFAULT_CUSTOM_DICT_PATH

    _LOGGER.info(
        "No custom dictionary found at %s; continuing without one",
        _DEFAULT_CUSTOM_DICT_PATH,
    )
    return None


_MIGRATION_HINT = (
    "piper-plus preprocesses with its native G2P only (Issue #995); no "
    "piper-plus runtime loads a config with phoneme_type 'espeak' or 'text'. "
    "Drop --phoneme-type and pass a native --language (ja, ja-en, en, zh, es, "
    "fr, pt, sv, or 3+ of ja/en/zh/ko/es/fr/pt/sv joined with '-') to build a "
    "new dataset. Models and datasets made with eSpeak phonemes keep their own "
    "phoneme IDs: keep using them with upstream Piper or piper-plus v2.1.0 "
    "or earlier (which still has the eSpeak path); their IDs cannot be "
    "reused with the native G2P."
)

_LEGACY_PHONEME_TYPES = ("espeak", "text")

# Languages a 3+ language combination may contain (MultilingualPhonemizer).
COMPOSITE_LANGUAGES = ("ja", "en", "zh", "ko", "es", "fr", "pt", "sv")

# Languages preprocessed alone on the shared multilingual symbol set.
NATIVE_SINGLE_LANGUAGES = ("en", "zh", "es", "fr", "pt", "sv")

# Languages the runtime segments text into for a multilingual model
# (piper_plus.voice.PiperVoice._multilingual_languages): Swedish is added
# when the model's language_id_map has it.
_RUNTIME_LANGUAGES = ("ja", "en", "zh", "es", "fr", "pt")
_LATIN_LANGUAGES = frozenset({"en", "es", "fr", "pt", "sv"})

_LANGUAGE_NAMES = {
    "ja": "Japanese",
    "en": "English",
    "zh": "Chinese",
    "ko": "Korean",
    "es": "Spanish",
    "fr": "French",
    "pt": "Portuguese",
    "sv": "Swedish",
}

_KOREAN_REFUSAL = (
    "Korean single-language preprocessing is not supported: the Korean G2P "
    "needs the optional g2pk2 + python-mecab-ko backend, and the runtimes do "
    "not segment Hangul for multilingual models, so a model trained this way "
    "could not be used. 'ko' stays available inside a 3+ language combination."
)
_EU_PORTUGUESE_REFUSAL = (
    "European Portuguese (pt-PT) single-language preprocessing is not "
    "supported: the runtimes cannot select the European dialect from a model "
    "config and read 'pt' as Brazilian Portuguese, so training and inference "
    "would disagree. Use 'pt' (Brazilian Portuguese)."
)
_ENGLISH_REFUSAL = (
    "Unsupported locale {language!r}: the native English G2P (g2p_en) "
    "implements US English only. Use 'en' (alias 'en-us')."
)
_SPANISH_REFUSAL = (
    "Unsupported locale {language!r}: the native Spanish G2P implements Latin "
    "American pronunciation (seseo) only; Castilian distinción is not "
    "supported. Use 'es'."
)


@dataclass(frozen=True)
class LanguagePlan:
    """How ``--language`` is phonemized and described in ``config.json``."""

    phoneme_type: PhonemeType
    language_code: str
    """Canonical code written to ``language.code`` / ``espeak.voice``."""

    phoneme_id_map: dict[str, list[int]]
    lang_parts: tuple[str, ...] | None = None
    """Languages of ``language_id_map`` (multilingual / single native)."""

    language_id_map: dict[str, int] | None = None
    phonemizer_languages: list[str] | None = None
    """Single native language: languages the phonemizer segments into."""

    default_latin_language: str | None = None
    """Single native language: language that reads Latin-script text."""


def _unsupported(language: str, part: str | None = None) -> LanguageError:
    where = f" in {language!r}" if part is not None else ""
    return LanguageError(
        f"Unsupported language {part if part is not None else language!r}{where}. "
        f"Supported: 'ja', 'ja-en', single {', '.join(NATIVE_SINGLE_LANGUAGES)}, "
        f"or 3+ of {', '.join(COMPOSITE_LANGUAGES)} joined with '-'."
    )


def _refuse_two_part(language: str, base: str, region: str) -> LanguageError:
    if region in COMPOSITE_LANGUAGES and region != base:
        return LanguageError(
            f"Two-language combination {language!r} is not supported: use "
            "'ja-en' (bilingual) or a combination of 3 or more languages."
        )
    if base == "ko":
        return LanguageError(_KOREAN_REFUSAL)
    if base == "en":
        return LanguageError(_ENGLISH_REFUSAL.format(language=language))
    if base == "es":
        return LanguageError(_SPANISH_REFUSAL.format(language=language))
    if base in COMPOSITE_LANGUAGES:
        return LanguageError(
            f"Unsupported locale {language!r}: the native "
            f"{_LANGUAGE_NAMES[base]} G2P has no regional variants. "
            f"Use {base!r}."
        )
    return _unsupported(language)


def _plan_for(language: str) -> LanguagePlan:
    # Locale spellings come from the G2P registry's table, the one the
    # phonemizers resolve through (#1084).
    code = resolve_language_alias(language)

    if code == "pt-PT":
        raise LanguageError(_EU_PORTUGUESE_REFUSAL)
    if code == "ja":
        return LanguagePlan(
            phoneme_type=PhonemeType.OPENJTALK,
            language_code="ja",
            phoneme_id_map=get_phoneme_id_map("ja"),
        )
    if code == "ja-en":
        return LanguagePlan(
            phoneme_type=PhonemeType.BILINGUAL,
            language_code="ja-en",
            phoneme_id_map=get_phoneme_id_map("ja-en"),
            language_id_map={"ja": 0, "en": 1},
        )
    if code == "ko":
        raise LanguageError(_KOREAN_REFUSAL)
    if code in NATIVE_SINGLE_LANGUAGES:
        return LanguagePlan(
            phoneme_type=PhonemeType.MULTILINGUAL,
            language_code=code,
            # The shared map of the 3+ language path: there is no built-in
            # single-language map for these languages.
            phoneme_id_map=get_phoneme_id_map("multilingual"),
            lang_parts=(code,),
            language_id_map={code: 0},
            phonemizer_languages=list(_RUNTIME_LANGUAGES)
            + (["sv"] if code == "sv" else []),
            default_latin_language=code if code in _LATIN_LANGUAGES else "en",
        )

    parts = code.split("-")
    if len(parts) == 2:
        raise _refuse_two_part(language, *parts)
    if len(parts) >= 3:
        for part in parts:
            if part not in COMPOSITE_LANGUAGES:
                raise _unsupported(language, part)
        duplicates = sorted({p for p in parts if parts.count(p) > 1})
        if duplicates:
            raise LanguageError(
                f"Language(s) {duplicates} listed more than once in {language!r}."
            )
        return LanguagePlan(
            phoneme_type=PhonemeType.MULTILINGUAL,
            language_code=code,
            phoneme_id_map=get_phoneme_id_map("-".join(sorted(parts))),
            lang_parts=tuple(parts),
            language_id_map={lang: idx for idx, lang in enumerate(parts)},
        )
    raise _unsupported(language)


def resolve_language(language: str, phoneme_type: str | None = None) -> LanguagePlan:
    """Resolve ``--language`` (and an optional ``--phoneme-type``).

    The phoneme type follows from the language. An explicit native phoneme
    type that disagrees is ignored with a warning (the language always
    selected it); the removed eSpeak / codepoint types raise
    :class:`LanguageError` with a migration hint.
    """
    if phoneme_type is not None and str(phoneme_type) in _LEGACY_PHONEME_TYPES:
        raise LanguageError(
            f"--phoneme-type {phoneme_type} was removed. {_MIGRATION_HINT}"
        )
    plan = _plan_for(language)
    if phoneme_type is not None:
        try:
            requested = PhonemeType(phoneme_type)
        except ValueError as exc:
            raise LanguageError(f"Unknown --phoneme-type {phoneme_type!r}.") from exc
        if requested != plan.phoneme_type:
            _LOGGER.warning(
                "--phoneme-type %s ignored: --language %s uses %s",
                requested.value,
                plan.language_code,
                plan.phoneme_type.value,
            )
    return plan


def build_config(
    plan: LanguagePlan,
    *,
    dataset_name: str,
    audio_quality: str,
    sample_rate: int,
    num_speakers: int,
    speaker_id_map: dict[str, int],
    phoneme_aliases: bool = False,
    phoneme_alias_keys: list[str] | None = None,
) -> dict:
    """``config.json`` for *plan* (same keys and order as before #995).

    With *phoneme_aliases*, the alias keys of
    :mod:`piper_train.tools.phoneme_aliases` are added to ``phoneme_id_map``
    and listed in ``phoneme_id_aliases`` (appended last); ``num_symbols`` is
    unchanged. Without it the config is what it was. *phoneme_alias_keys*
    adds only those aliases (and turns them on by itself); one the table
    cannot take raises :class:`AliasSelectionError`.
    """
    has_japanese = plan.phoneme_type in (
        PhonemeType.OPENJTALK,
        PhonemeType.BILINGUAL,
    ) or (plan.lang_parts is not None and "ja" in plan.lang_parts)
    config = {
        "dataset": dataset_name,
        "audio": {
            "sample_rate": sample_rate,
            "quality": audio_quality,
        },
        # Model-config compatibility only (upstream Piper configs carry it);
        # nothing reads it as an eSpeak voice.
        "espeak": {
            "voice": plan.language_code,
        },
        "language": {
            "code": plan.language_code,
        },
        "inference": {"noise_scale": 0.4, "length_scale": 1, "noise_w": 0.5},
        "phoneme_type": plan.phoneme_type.value,
        "phoneme_map": {},
        "phoneme_id_map": plan.phoneme_id_map,
        "num_symbols": _num_symbols(plan.phoneme_id_map, {}),
        "num_speakers": num_speakers,
        "speaker_id_map": speaker_id_map,
        "piper_version": _VERSION,
        **(
            {
                "num_languages": len(plan.language_id_map),
                "language_id_map": dict(plan.language_id_map),
            }
            if plan.language_id_map is not None
            else {}
        ),
        # Prosody (A1/A2/A3) information when Japanese is in the language set
        **(
            {
                "prosody_num_symbols": 11,
                "prosody_id_map": {str(i): [i] for i in range(11)},
            }
            if has_japanese
            else {}
        ),
    }
    if phoneme_aliases or phoneme_alias_keys is not None:
        _apply_phoneme_aliases(config, phoneme_alias_keys)
    return config


def _num_symbols(id_map: dict[str, list[int]], aliases: dict[str, str]) -> int:
    """Number of symbols of *id_map*: its keys less the alias keys."""
    return len(_canonical_keys(id_map, aliases))


def _describe_aliases(aliases: dict[str, str]) -> str:
    if not aliases:
        return "off"
    return "on (" + ", ".join(repr(key) for key in aliases) + ")"


def check_output_dir(output_dir: Path, config: dict) -> None:
    """Refuse to add to a dataset made with another phoneme set.

    ``dataset.jsonl`` is opened in append mode; IDs of another phoneme set
    (an eSpeak dataset in particular) must not be mixed with these.
    """
    existing_path = Path(output_dir) / "config.json"
    if not existing_path.exists():
        return
    try:
        existing = json.loads(existing_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise LanguageError(f"Cannot read existing {existing_path}: {exc}") from exc
    existing_type = existing.get("phoneme_type")
    if existing_type in _LEGACY_PHONEME_TYPES:
        raise LanguageError(
            f"{existing_path} was preprocessed with phoneme_type "
            f"{existing_type!r}; native phoneme IDs must not be appended to it. "
            f"Use a new --output-dir. {_MIGRATION_HINT}"
        )
    old_aliases = existing.get(_ALIASES_KEY) or {}
    new_aliases = config.get(_ALIASES_KEY) or {}
    if (
        existing_type != config["phoneme_type"]
        or existing.get("phoneme_id_map") != config["phoneme_id_map"]
        or old_aliases != new_aliases
    ):
        existing_symbols = _num_symbols(
            existing.get("phoneme_id_map") or {},
            old_aliases,
        )
        # A different alias set (--phoneme-aliases / --phoneme-alias-keys)
        # gives the same tokens other ids: name both sets.
        existing_aliases = (
            f", phoneme aliases {_describe_aliases(old_aliases)}; this run: "
            f"{_describe_aliases(new_aliases)}"
            if old_aliases != new_aliases
            else ""
        )
        raise LanguageError(
            f"{existing_path} was preprocessed with another phoneme set "
            f"(phoneme_type {existing_type!r}, {existing_symbols} symbols"
            f"{existing_aliases}); dataset.jsonl is appended to, so use a new "
            "--output-dir."
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir", required=True, help="Directory with audio dataset"
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write output files for training",
    )
    parser.add_argument(
        "--language",
        required=True,
        help="Native G2P language: ja, ja-en, a single en/zh/es/fr/pt/sv "
        "(locale aliases such as en-us, pt-br, cmn accepted), or 3+ of "
        "ja/en/zh/ko/es/fr/pt/sv joined with '-'",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        required=True,
        help="Target sample rate for voice (hertz)",
    )
    parser.add_argument(
        "--dataset-format", choices=("ljspeech", "mycroft"), required=True
    )
    parser.add_argument("--cache-dir", help="Directory to cache processed audio files")
    parser.add_argument("--max-workers", type=int)
    parser.add_argument(
        "--single-speaker", action="store_true", help="Force single speaker dataset"
    )
    parser.add_argument(
        "--speaker-id", type=int, help="Add speaker id to single speaker dataset"
    )
    parser.add_argument(
        "--phoneme-type",
        choices=[t.value for t in PhonemeType] + list(_LEGACY_PHONEME_TYPES),
        default=None,
        help="Optional; follows from --language. 'espeak' and 'text' were "
        "removed (Issue #995) and are refused.",
    )
    parser.add_argument(
        "--custom-dict",
        type=Path,
        help="Custom dictionary JSON path for --language ja (default: "
        "repository data/dictionaries/user_custom_dict.json)",
    )
    parser.add_argument(
        "--text-casing",
        choices=("ignore", "lower", "upper", "casefold"),
        default="ignore",
        help="Casing applied to utterance text",
    )
    parser.add_argument(
        "--dataset-name",
        help="Name of dataset to put in config (default: name of <ouput_dir>/../)",
    )
    parser.add_argument(
        "--audio-quality",
        help="Audio quality to put in config (default: name of <output_dir>)",
    )
    parser.add_argument(
        "--tashkeel",
        action="store_true",
        help="Removed (Issue #995): Arabic diacritization belonged to the "
        "eSpeak path; refused.",
    )
    parser.add_argument(
        "--skip-audio", action="store_true", help="Don't preprocess audio"
    )
    parser.add_argument(
        "--debug", action="store_true", help="Print DEBUG messages to the console"
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=60,
        help="Timeout in seconds for processing utterances",
    )
    parser.add_argument(
        "--allow-failed-utterances",
        action="store_true",
        help="Exit 0 when some utterances could not be processed (they are "
        "left out of dataset.jsonl and listed in failed_utterances.txt); "
        "without it such a run exits 1. A run in which none succeeded "
        "exits 1 either way.",
    )
    parser.add_argument(
        "--extract-f0",
        action="store_true",
        help=(
            "Extract F0 values into dataset.jsonl (requires pyworld; "
            "training reads f0_path only with --aux-f0 / --aux-vuv)"
        ),
    )
    parser.add_argument(
        "--f0-min",
        type=float,
        default=80.0,
        help="Minimum F0 value in Hz (default: 80.0)",
    )
    parser.add_argument(
        "--f0-max",
        type=float,
        default=880.0,
        help="Maximum F0 value in Hz (default: 880.0)",
    )
    parser.add_argument(
        "--energy-vad",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use fast energy-based VAD instead of Silero ONNX VAD "
        "(~50x faster, default: enabled). Use --no-energy-vad to "
        "fall back to Silero VAD.",
    )
    parser.add_argument(
        "--phoneme-aliases",
        action="store_true",
        help="Encode tokens the phoneme table lacks as symbols it already "
        "has: the word-boundary space -> '#', the punctuation , . ! ; : and "
        "em dash -> '_' (pause), pt 'ã' -> 'ɐ̃', es 'ʝ' -> 'j', fr 'ɥ' -> 'y'. "
        "Without it they are dropped. num_symbols does not change; the alias "
        "keys go into config.json (phoneme_id_map, phoneme_id_aliases). For "
        "newly trained models only: published models were trained without "
        "them. Contract: docs/spec/phoneme-alias-contract.toml",
    )
    parser.add_argument(
        "--phoneme-alias-keys",
        nargs="+",
        metavar="KEY",
        help="Add only these phoneme aliases (raw tokens, e.g. "
        "--phoneme-alias-keys ã to encode pt 'ã' as 'ɐ̃' while the space and "
        "punctuation stay dropped, so the other languages' ids do not change). "
        "Implies --phoneme-aliases. An unknown key, or one the phoneme table "
        "cannot take (it has the token already, or lacks its canonical "
        "symbol), is an error.",
    )
    args = parser.parse_args()

    if args.tashkeel:
        parser.error(
            "--tashkeel was removed: Arabic diacritization belonged to the "
            f"eSpeak path. {_MIGRATION_HINT}"
        )
    try:
        plan = resolve_language(args.language, args.phoneme_type)
    except LanguageError as exc:
        parser.error(str(exc))  # exits with status 2
        raise  # unreachable; tells static analysis that `plan` is always set
    if args.phoneme_alias_keys is not None:
        args.phoneme_aliases = True
        try:
            # Unknown keys, and keys this table cannot take, before any work.
            _alias_table(plan.phoneme_id_map, args.phoneme_alias_keys)
        except AliasSelectionError as exc:
            parser.error(f"--phoneme-alias-keys: {exc}")

    if args.extract_f0 and not args.skip_audio and not f0_extraction.HAS_PYWORLD:
        # cache_f0 would return None for every utterance: all f0_path null.
        parser.error(
            "--extract-f0 requires pyworld, which could not be imported "
            f"({f0_extraction.PYWORLD_IMPORT_ERROR}). Install the training "
            "extra ('pip install \"piper-train[train]\"') or "
            "'pip install pyworld-prebuilt'. Upstream pyworld 0.3.5 imports "
            "pkg_resources, which setuptools 81 removed; uninstall it first "
            "('pip uninstall pyworld'), as both install the pyworld module."
        )

    if args.single_speaker and (args.speaker_id is not None):
        parser.error("--single-speaker and --speaker-id cannot both be provided")

    level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(level=level)
    logging.getLogger().setLevel(level)

    if args.custom_dict is not None:
        if plan.phoneme_type != PhonemeType.OPENJTALK:
            parser.error("--custom-dict is only supported with --language ja")
        try:
            args.custom_dict = _resolve_custom_dict_path(args.custom_dict)
        except LanguageError as exc:
            parser.error(str(exc))
    elif plan.phoneme_type == PhonemeType.OPENJTALK:
        args.custom_dict = _resolve_custom_dict_path(None)
    else:
        args.custom_dict = None
    if args.custom_dict is not None:
        _LOGGER.info("Loading custom dictionary from %s", args.custom_dict)

    # Prevent log spam
    logging.getLogger("numba").setLevel(logging.WARNING)

    # pyopenjtalkの警告メッセージを抑制（プログレスバーの表示を妨げないため）
    import warnings

    warnings.filterwarnings("ignore", category=UserWarning)

    # Log VAD mode
    if args.energy_vad:
        _LOGGER.info("Using energy-based VAD (fast mode, ~50x faster than Silero)")
    else:
        _LOGGER.info("Using Silero ONNX VAD (--no-energy-vad)")

    # Plain attributes (picklable) for the worker processes
    args.phoneme_type = plan.phoneme_type
    args.phoneme_id_map = plan.phoneme_id_map
    if plan.lang_parts is not None:
        args.lang_parts = list(plan.lang_parts)
    args.phonemizer_languages = plan.phonemizer_languages
    args.default_latin_language = plan.default_latin_language
    _LOGGER.info(
        "Using %s phonemization for %s (%s symbols%s)",
        plan.phoneme_type.value,
        plan.language_code,
        _num_symbols(plan.phoneme_id_map, {}),
        (
            ""
            if not args.phoneme_aliases
            else ", phoneme aliases"
            if args.phoneme_alias_keys is None
            else f", phoneme aliases {' '.join(map(repr, args.phoneme_alias_keys))}"
        ),
    )

    # Convert to absolute paths. dataset.jsonl stores these paths, and
    # training resolves a relative path against the directory of
    # dataset.jsonl, not against this working directory: with
    # ``--output-dir out`` a relative cache path ``out/cache/...`` would be
    # looked up as ``out/out/cache/...``. absolute() rather than resolve(): the
    # audio cache id hashes ``Path(audio_path).absolute()``, and resolving
    # symlinks would change the id of caches made from an absolute input path.
    # The directories are created once the dataset has been read and checked
    # (below): a metadata error must not leave an empty --output-dir behind.
    args.input_dir = Path(args.input_dir).absolute()
    args.output_dir = Path(args.output_dir).absolute()
    args.cache_dir = (
        Path(args.cache_dir).absolute()
        if args.cache_dir
        else args.output_dir / "cache" / str(args.sample_rate)
    )

    if args.dataset_format == "mycroft":
        make_dataset = mycroft_dataset
    else:
        make_dataset = ljspeech_dataset

    # Read the dataset once: the count, the speaker ids and the queued
    # utterances come from the same files. Reading it again to queue it let a
    # file added or removed in between change what was queued but not the
    # number of results awaited (one too few: the parent waited forever).
    # About 0.7 KB per utterance (~350 MB for 500k); the queue held all of
    # them before as well, until the workers took them.
    _LOGGER.debug("Reading the dataset")
    try:
        utterances = list(make_dataset(args))
    except DatasetError as exc:
        # A mistake in the user's metadata: stop before any work, with the
        # file and line, and without a traceback.
        _LOGGER.error("%s", exc)
        sys.exit(1)
    speaker_counts: Counter[str] = Counter(utt.speaker or "" for utt in utterances)
    num_utterances = len(utterances)

    if num_utterances == 0:
        # Not an assert: ``python -O`` would finish with status 0 and an
        # empty dataset.jsonl.
        _LOGGER.error("%s", _no_utterances_message(args))
        sys.exit(1)

    is_multispeaker = len(speaker_counts) > 1
    speaker_ids: dict[str, int] = {}

    if is_multispeaker:
        _LOGGER.info("%s speakers detected", len(speaker_counts))

        # Assign speaker ids by most number of utterances first
        for speaker_id, (speaker, _speaker_count) in enumerate(
            speaker_counts.most_common()
        ):
            speaker_ids[speaker] = speaker_id
    else:
        _LOGGER.info("Single speaker dataset")

    # Write config
    audio_quality = args.audio_quality or args.output_dir.name
    dataset_name = args.dataset_name or args.output_dir.parent.name

    config = build_config(
        plan,
        dataset_name=dataset_name,
        audio_quality=audio_quality,
        sample_rate=args.sample_rate,
        num_speakers=len(speaker_counts),
        speaker_id_map=speaker_ids,
        phoneme_aliases=args.phoneme_aliases,
        phoneme_alias_keys=args.phoneme_alias_keys,
    )
    try:
        check_output_dir(args.output_dir, config)
    except LanguageError as exc:
        parser.error(str(exc))
    # The workers encode with the config's map (alias keys included), so the
    # dataset's ids are the ones the runtimes produce from this config.
    args.phoneme_id_map = config["phoneme_id_map"]

    # Only now: every check of the input above stops without creating them.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    with open(args.output_dir / "config.json", "w", encoding="utf-8") as config_file:
        json.dump(config, config_file, ensure_ascii=True, indent=4)
    _LOGGER.info("Wrote dataset config")

    if (args.max_workers is None) or (args.max_workers < 1):
        # os.cpu_count() is None when the number of CPUs is unknown.
        args.max_workers = os.cpu_count() or 1

    batch_size = max(1, num_utterances // (args.max_workers * 2))
    queue_in: Queue[Iterable[Utterance]] = JoinableQueue()
    queue_out: Queue[Utterance | FailedUtterance] = Queue()

    # Start workers
    if args.phoneme_type == PhonemeType.MULTILINGUAL:
        target = phonemize_batch_multilingual
    elif args.phoneme_type == PhonemeType.BILINGUAL:
        target = phonemize_batch_bilingual
    else:
        target = phonemize_batch_openjtalk

    processes = [
        Process(target=target, args=(args, queue_in, queue_out))
        for _ in range(args.max_workers)
    ]
    # With several workers each one uses one thread per numerical library
    # (unless the user set OMP_NUM_THREADS etc.): otherwise every worker's
    # torch / BLAS / onnxruntime starts one thread per core.
    # Under the fork start method the workers inherit the utterance list; a
    # garbage collection in a worker would touch every object of it and copy
    # its pages into each worker. Frozen objects are not collected.
    gc.freeze()
    try:
        with worker_threads.worker_thread_env(args.max_workers):
            for proc in processes:
                proc.start()
    finally:
        gc.unfreeze()

    _LOGGER.info(
        "Processing %s utterance(s) with %s worker(s)", num_utterances, args.max_workers
    )
    # プログレスバーを表示（stdoutに表示し、早めに初期化）
    print(
        f"Starting to process {num_utterances} utterances...",
        file=sys.stdout,
        flush=True,
    )
    pbar = tqdm(
        total=num_utterances,
        desc="Preprocessing",
        unit="utt",
        file=sys.stdout,
        leave=True,
        dynamic_ncols=True,
        ascii=True,
        disable=False,
    )

    output_dataset_path = args.output_dir / "dataset.jsonl"
    failed_path = args.output_dir / FAILED_UTTERANCES_FILE
    missing_phonemes: Counter[str] = Counter()
    # Utterances a worker could not process (an exception on every attempt,
    # or a timeout): the worker puts a FailedUtterance instead of a result.
    failed: list[FailedUtterance] = []
    num_received = 0
    num_f0_failed = 0
    extract_f0 = args.extract_f0 and not args.skip_audio
    finished = False
    try:
        # 途中で処理が停止してもこれまでの結果を保持できるよう、追加(append)モードで開く
        with open(output_dataset_path, "a", encoding="utf-8") as dataset_file:
            for utt_batch in batched(utterances, batch_size):
                queue_in.put(utt_batch)
            # The queue keeps each batch until a worker takes it.
            del utterances

            _LOGGER.debug("Waiting for jobs to finish")
            for _ in range(num_utterances):
                utt = _next_result(queue_out, processes)
                num_received += 1
                if isinstance(utt, FailedUtterance):
                    failed.append(utt)
                else:
                    if extract_f0 and utt.f0_path is None:
                        num_f0_failed += 1
                    # One named speaker (id|speaker|text with a single
                    # speaker, or one mycroft speaker directory) is a
                    # single-speaker dataset: no speaker id, as with
                    # --single-speaker (mycroft numbers its directories).
                    if not is_multispeaker:
                        utt.speaker_id = None
                    elif utt.speaker is not None:
                        utt.speaker_id = speaker_ids[utt.speaker]

                    utt_dict = dataclasses.asdict(utt)
                    utt_dict.pop("missing_phonemes")

                    # JSONL
                    json.dump(
                        utt_dict,
                        dataset_file,
                        ensure_ascii=True,
                        cls=PathEncoder,
                    )
                    print("", file=dataset_file)

                    missing_phonemes.update(utt.missing_phonemes)

                # プログレスバーを最後に更新（処理済みかどうかに関わらず）
                pbar.update(1)
                if (pbar.n % 500) == 0:
                    pbar.refresh()

                # データ損失を防ぐため、定期的にフラッシュする
                if (pbar.n % 100) == 0:
                    dataset_file.flush()

            pbar.close()
            if missing_phonemes:
                for phoneme, count in missing_phonemes.most_common():
                    _LOGGER.warning("Missing %s (%s)", phoneme, count)

                _LOGGER.warning("Missing %s phoneme(s)", len(missing_phonemes))
        finished = True
    except WorkerExitedError as exc:
        pbar.close()
        _write_failed_utterances(failed_path, failed)
        _LOGGER.error(
            "%s. %s of %s utterance(s) never produced a result. Rows written "
            "before the stop stay in %s (it is appended to): remove it or use "
            "a new --output-dir before rerunning. Rerun with --debug to see "
            "the worker log.",
            exc,
            num_utterances - num_received,
            num_utterances,
            output_dataset_path,
        )
        sys.exit(1)
    finally:
        if not finished:
            _terminate_workers(processes, queue_in)

    # Signal workers to stop
    for _proc in processes:
        queue_in.put(None)

    # Wait for workers to stop
    for proc in processes:
        proc.join(timeout=1)

    _write_failed_utterances(failed_path, failed)
    _report_results(
        num_utterances,
        failed,
        num_f0_failed,
        output_dataset_path,
        failed_path,
        allow_failed=args.allow_failed_utterances,
    )


class WorkerExitedError(RuntimeError):
    """A worker process exited while results were still outstanding."""


def _describe_exit(proc: Process) -> str:
    code = proc.exitcode
    if code is not None and code < 0:
        try:
            name = signal.Signals(-code).name
        except ValueError:
            name = f"signal {-code}"
        return f"exit code {code} (killed by {name})"
    return f"exit code {code}"


def _next_result(
    queue_out: Queue,
    processes: list[Process],
    poll_seconds: float = _RESULT_POLL_SECONDS,
) -> "Utterance | FailedUtterance":
    """The next worker result; :class:`WorkerExitedError` if a worker exited.

    Workers exit only after the stop signal, which is sent once every result
    is in. A worker that is gone before that (killed by the OOM killer, a
    crash in a native extension, an error while it started) leaves results
    that never come, and a plain ``get()`` would wait forever (Issue #1010).
    After the first poll that finds an exited worker, wait one more poll for
    results it queued before it exited.
    """
    exited_seen = False
    while True:
        try:
            return queue_out.get(timeout=poll_seconds)
        except queue.Empty:
            exited = [proc for proc in processes if proc.exitcode is not None]
            if not exited:
                continue
            if not exited_seen:
                exited_seen = True
                continue
            raise WorkerExitedError(
                "; ".join(
                    f"Worker process {proc.pid} exited with {_describe_exit(proc)}"
                    for proc in exited
                )
                + " before all utterances were processed"
            ) from None


def _terminate_workers(processes: list[Process], queue_in: JoinableQueue) -> None:
    """Stop the workers after an error so that the parent can exit."""
    # Batches no worker will read must not keep the parent's feeder thread
    # (and so interpreter exit) waiting.
    queue_in.cancel_join_thread()
    for proc in processes:
        if proc.is_alive():
            proc.terminate()
    for proc in processes:
        proc.join(timeout=5)


def _write_failed_utterances(path: Path, failed: list["FailedUtterance"]) -> None:
    """Write ``<utt_id>\t<reason>`` per failed utterance (empty if none).

    Written on every run, so a file left by an earlier run never lists
    utterances this run processed.
    """
    with open(path, "w", encoding="utf-8") as failed_file:
        for item in sorted(failed, key=lambda f: f.utt_id):
            print(f"{item.utt_id}\t{item.reason}", file=failed_file)


def _report_results(
    num_utterances: int,
    failed: list["FailedUtterance"],
    num_f0_failed: int,
    dataset_path: Path,
    failed_path: Path,
    *,
    allow_failed: bool = False,
) -> None:
    """Report utterances that produced no result; exit 1 if any did.

    Utterances that could not be processed (an exception on both attempts,
    or a timeout) are left out of ``dataset.jsonl``; the rest are written
    either way. The run exits 1 unless ``allow_failed``
    (``--allow-failed-utterances``): a training set that lacks utterances
    must not look complete. A run in which none succeeded (Issue #1009:
    every --extract-f0 utterance failed) exits 1 even with ``allow_failed``.
    """
    if num_f0_failed:
        _LOGGER.warning(
            "F0 extraction failed for %s utterance(s); their f0_path is null",
            num_f0_failed,
        )
    if not failed:
        return
    ids = sorted(item.utt_id for item in failed)
    shown = ", ".join(ids[:_MAX_FAILED_IDS_LOGGED])
    if len(ids) > _MAX_FAILED_IDS_LOGGED:
        shown += f" (and {len(ids) - _MAX_FAILED_IDS_LOGGED} more)"
    if len(failed) >= num_utterances:
        _LOGGER.error(
            "No utterance was preprocessed (0 of %s produced a result); "
            "nothing was added to %s. Failed: %s. The ids and reasons are "
            "in %s.",
            num_utterances,
            dataset_path,
            shown,
            failed_path,
        )
        sys.exit(1)
    _LOGGER.error(
        "%s of %s utterance(s) could not be processed and are not in %s: %s. "
        "The ids and reasons are in %s; rerun with --debug to see the worker "
        "tracebacks.",
        len(failed),
        num_utterances,
        dataset_path,
        shown,
        failed_path,
    )
    if allow_failed:
        _LOGGER.warning(
            "Finishing with status 0 because of --allow-failed-utterances; "
            "the other utterances are in %s",
            dataset_path,
        )
        return
    _LOGGER.error(
        "Exiting with status 1. The other utterances are in %s; pass "
        "--allow-failed-utterances to accept the dataset without the failed "
        "ones (status 0).",
        dataset_path,
    )
    sys.exit(1)


# -----------------------------------------------------------------------------


def get_text_casing(casing: str):
    if casing == "lower":
        return str.lower

    if casing == "upper":
        return str.upper

    if casing == "casefold":
        return str.casefold

    return lambda s: s


def _cache_audio(
    args: argparse.Namespace,
    utt: "Utterance",
    silence_detector: "SileroVoiceActivityDetector | None",  # noqa: F821
) -> tuple[Path, Path]:
    """Dispatch audio caching to energy VAD or Silero VAD based on args."""
    stft = {
        "filter_length": SPEC_FILTER_LENGTH,
        "window_length": SPEC_WINDOW_LENGTH,
        "hop_length": SPEC_HOP_LENGTH,
    }
    if getattr(args, "energy_vad", True):
        return cache_norm_audio_fast(
            utt.audio_path,
            args.cache_dir,
            args.sample_rate,
            **stft,
        )
    else:
        assert silence_detector is not None, (
            "silence_detector must be provided when --no-energy-vad is used"
        )
        return cache_norm_audio(
            utt.audio_path,
            args.cache_dir,
            silence_detector,
            args.sample_rate,
            **stft,
        )


def _cache_f0(args: argparse.Namespace, utt: "Utterance") -> Path | None:
    """Cache F0 from the trimmed audio on the spectrogram's exact frame grid."""
    if utt.audio_norm_path is None or utt.audio_spec_path is None:
        raise RuntimeError("audio caches must exist before extracting F0")
    import torch  # noqa: PLC0415 — training dependency, loaded only in workers

    spectrogram = torch.load(utt.audio_spec_path, weights_only=True)
    if not isinstance(spectrogram, torch.Tensor) or spectrogram.ndim < 1:
        raise ValueError("spectrogram cache has no frame dimension")
    return cache_f0(
        utt.audio_path,
        args.cache_dir,
        args.sample_rate,
        hop_length=SPEC_HOP_LENGTH,
        f0_min=getattr(args, "f0_min", 80.0),
        f0_max=getattr(args, "f0_max", 880.0),
        normalized_audio_path=utt.audio_norm_path,
        target_num_frames=int(spectrogram.shape[-1]),
    )


class _UtteranceTimeout(TimeoutError):
    """Raised by the SIGALRM handler: the utterance took too long."""


def _raise_utterance_timeout(signum, frame):
    raise _UtteranceTimeout()


def _install_timeout(timeout_sec: int) -> bool:
    """Install the SIGALRM handler; True if per-utterance alarms are used."""
    if timeout_sec > 0 and _HAS_SIGALRM:
        signal.signal(signal.SIGALRM, _raise_utterance_timeout)
        return True
    if timeout_sec > 0:
        _LOGGER.warning(
            "Timeouts requested (timeout_seconds=%d) but SIGALRM is not available "
            "on this platform; timeouts will not be enforced in this worker.",
            timeout_sec,
        )
    return False


def _utterance_id(utt: "Utterance") -> str:
    """The id of the metadata row: the audio file name without its suffix."""
    return Path(utt.audio_path).stem


def _describe_error(exc: BaseException) -> str:
    text = " ".join(f"{type(exc).__name__}: {exc}".split())
    return text if len(text) <= 300 else text[:297] + "..."


def _run_utterance(
    utt: "Utterance",
    process: "Callable[[Utterance], None]",
    timeout_sec: int,
    use_alarm: bool,
) -> "Utterance | FailedUtterance":
    """Run *process* on *utt*: the utterance, or why it failed.

    An exception is retried once (``_UTTERANCE_ATTEMPTS``); a timeout is
    not, as the second attempt would most likely time out too. The alarm is
    cancelled however the attempt ends: one left armed after an exception
    fired later in a worker waiting for work, which then exited.
    """
    for attempt in range(1, _UTTERANCE_ATTEMPTS + 1):
        utt.missing_phonemes = Counter()
        try:
            if use_alarm:
                signal.alarm(timeout_sec)
            _LOGGER.debug(utt)
            process(utt)
        except _UtteranceTimeout:
            _LOGGER.error("Skipping utterance due to timeout: %s", utt)
            return FailedUtterance(
                _utterance_id(utt), f"timed out after {timeout_sec} s"
            )
        except Exception as exc:
            if attempt < _UTTERANCE_ATTEMPTS:
                _LOGGER.warning(
                    "Failed to process utterance (attempt %s of %s), retrying: %s",
                    attempt,
                    _UTTERANCE_ATTEMPTS,
                    utt,
                    exc_info=True,
                )
                continue
            _LOGGER.exception("Failed to process utterance: %s", utt)
            return FailedUtterance(_utterance_id(utt), _describe_error(exc))
        finally:
            if use_alarm:
                signal.alarm(0)
        return utt
    raise AssertionError("unreachable")


def phonemize_batch_openjtalk(
    args: argparse.Namespace, queue_in: JoinableQueue, queue_out: Queue
):
    worker_threads.limit_worker_threads(getattr(args, "max_workers", None))
    try:
        if not getattr(args, "debug", False):
            devnull_fd = os.open(os.devnull, os.O_RDWR)
            os.dup2(devnull_fd, 2)

        casing = get_text_casing(args.text_casing)
        silence_detector = (
            make_silence_detector() if not getattr(args, "energy_vad", True) else None
        )

        # ``main`` resolves the default or explicit path before workers start.
        # Keep the fallback for direct callers of this worker in tests/tools.
        dict_path = (
            args.custom_dict
            if hasattr(args, "custom_dict")
            else _resolve_custom_dict_path(None)
        )
        custom_dict = (
            CustomDictionary(str(dict_path)) if dict_path is not None else None
        )

        # Create JapanesePhonemizer from piper_plus_g2p (once per worker)
        ja_phonemizer = JapanesePhonemizer(custom_dict=custom_dict)

        timeout_sec = getattr(args, "timeout_seconds", 0)
        use_alarm = _install_timeout(timeout_sec)

        def process(utt: Utterance) -> None:
            # piper_plus_g2p: clean tokens (no BOS, has EOS, no PUA)
            raw_tokens, prosody_info_list = ja_phonemizer.phonemize_with_prosody(
                casing(utt.text)
            )
            # Prepend BOS "^" (piper_plus_g2p omits it)
            raw_tokens = ["^"] + raw_tokens
            prosody_info_list = [None] + list(prosody_info_list)

            # Apply PUA mapping and build phoneme_ids
            utt.phonemes = []
            utt.phoneme_ids = []
            for token in raw_tokens:
                mapped = map_token(token)
                utt.phonemes.append(mapped)
                if mapped in args.phoneme_id_map:
                    utt.phoneme_ids.extend(args.phoneme_id_map[mapped])
                else:
                    utt.missing_phonemes[mapped] += 1
                    _LOGGER.warning(f"Missing phoneme: {mapped}")

            # prosody_features: A1/A2/A3 値を辞書形式で保存
            utt.prosody_features = [
                {"a1": p.a1, "a2": p.a2, "a3": p.a3} if p is not None else None
                for p in prosody_info_list
            ]
            # prosody_ids は将来の拡張用（現在は空）
            utt.prosody_ids = []

            # 長さ検証: phoneme_ids と prosody_features の長さが一致することを確認
            # これが一致しないと学習時にSIGSEGVが発生する可能性がある
            if len(utt.phoneme_ids) != len(utt.prosody_features):
                _LOGGER.error(
                    "Length mismatch: phoneme_ids=%d, prosody_features=%d, text='%s'",
                    len(utt.phoneme_ids),
                    len(utt.prosody_features),
                    utt.text[:50],
                )
                # 長さを揃える（短い方に合わせる）
                min_len = min(len(utt.phoneme_ids), len(utt.prosody_features))
                utt.phoneme_ids = utt.phoneme_ids[:min_len]
                utt.prosody_features = utt.prosody_features[:min_len]
                _LOGGER.warning(
                    "Truncated to %d elements to avoid training crash", min_len
                )

            if not args.skip_audio:
                utt.audio_norm_path, utt.audio_spec_path = _cache_audio(
                    args, utt, silence_detector
                )

                # Extract F0 if enabled
                if getattr(args, "extract_f0", False):
                    utt.f0_path = _cache_f0(args, utt)

        while True:
            utt_batch = queue_in.get()
            if utt_batch is None:
                break

            for utt in utt_batch:
                queue_out.put(_run_utterance(utt, process, timeout_sec, use_alarm))

            queue_in.task_done()
    except Exception:
        _LOGGER.exception("phonemize_batch_openjtalk")


def _phonemize_batch_multilingual_impl(
    args: argparse.Namespace,
    queue_in: JoinableQueue,
    queue_out: Queue,
    phonemizer: MultilingualPhonemizer,
    label: str,
):
    """Shared implementation for multilingual/bilingual batch phonemization.

    Parameters
    ----------
    phonemizer : MultilingualPhonemizer
        The phonemizer instance to use for text conversion (from piper_plus_g2p).
    label : str
        Label for error logging (e.g. "multilingual" or "bilingual").
    """
    try:
        if not getattr(args, "debug", False):
            devnull_fd = os.open(os.devnull, os.O_RDWR)
            os.dup2(devnull_fd, 2)

        casing = get_text_casing(args.text_casing)
        silence_detector = (
            make_silence_detector() if not getattr(args, "energy_vad", True) else None
        )

        # PiperEncoder handles PUA mapping + BOS/EOS/padding
        encoder = PiperEncoder(args.phoneme_id_map)

        # EOS tokens that JapanesePhonemizer may emit (strip from segments)
        _eos_tokens = frozenset({"$", "?", "?!", "?.", "?~"})

        timeout_sec = getattr(args, "timeout_seconds", 0)
        use_alarm = _install_timeout(timeout_sec)

        # Build language_id_map and detector once per worker for multilingual mode
        language_id_map: dict[str, int] = {}
        _lang_detector = None
        if hasattr(args, "lang_parts") and args.lang_parts:
            language_id_map = {lang: idx for idx, lang in enumerate(args.lang_parts)}
            _lang_detector = UnicodeLanguageDetector(
                args.lang_parts,
                default_latin_language="en"
                if "en" in args.lang_parts
                else args.lang_parts[0],
            )
        elif getattr(args, "phoneme_type", None) == PhonemeType.BILINGUAL:
            language_id_map = {"ja": 0, "en": 1}
            _lang_detector = UnicodeLanguageDetector(
                ["ja", "en"],
                default_latin_language="en",
            )

        def process(utt: Utterance) -> None:
            text = casing(utt.text)

            # piper_plus_g2p: clean tokens (no BOS, no PUA mapping)
            # JA segments may include EOS markers ("$", "?" etc.)
            raw_tokens, raw_prosody = phonemizer.phonemize_with_prosody(text)

            # Strip EOS markers from segments, tracking the last one
            # (piper_plus_g2p MultilingualPhonemizer does not strip them)
            clean_tokens = []
            clean_prosody = []
            last_eos = "$"
            for tok, pro in zip(raw_tokens, raw_prosody, strict=True):
                if tok in _eos_tokens:
                    last_eos = tok
                    continue
                clean_tokens.append(tok)
                clean_prosody.append(pro)

            # PiperEncoder: PUA map -> phoneme_ids -> BOS/EOS/padding
            utt.phoneme_ids, prosody_out = encoder.encode_with_prosody(
                clean_tokens, clean_prosody, eos_token=last_eos
            )
            utt.phonemes = clean_tokens
            utt.prosody_features = PiperEncoder.prosody_to_dicts(prosody_out)
            utt.prosody_ids = []

            # Detect and set language_id for multilingual/bilingual utterances
            if _lang_detector is not None and language_id_map:
                context_has_kana = _lang_detector.has_kana(utt.text)
                counts: dict[str, int] = {}
                for ch in utt.text:
                    lang = _lang_detector.detect_char(
                        ch, context_has_kana=context_has_kana
                    )
                    if lang is not None:
                        counts[lang] = counts.get(lang, 0) + 1
                if counts:
                    dominant = max(counts, key=lambda k: counts[k])
                    utt.language_id = language_id_map.get(dominant, 0)
                else:
                    utt.language_id = 0

            # Length validation
            if len(utt.phoneme_ids) != len(utt.prosody_features):
                _LOGGER.error(
                    "Length mismatch: phoneme_ids=%d, prosody_features=%d",
                    len(utt.phoneme_ids),
                    len(utt.prosody_features),
                )
                min_len = min(len(utt.phoneme_ids), len(utt.prosody_features))
                utt.phoneme_ids = utt.phoneme_ids[:min_len]
                utt.prosody_features = utt.prosody_features[:min_len]

            if not args.skip_audio:
                utt.audio_norm_path, utt.audio_spec_path = _cache_audio(
                    args, utt, silence_detector
                )

                if getattr(args, "extract_f0", False):
                    utt.f0_path = _cache_f0(args, utt)

        while True:
            utt_batch = queue_in.get()
            if utt_batch is None:
                break

            for utt in utt_batch:
                queue_out.put(_run_utterance(utt, process, timeout_sec, use_alarm))

            queue_in.task_done()
    except Exception:
        _LOGGER.exception("phonemize_batch_%s", label)


def phonemize_batch_multilingual(
    args: argparse.Namespace, queue_in: JoinableQueue, queue_out: Queue
):
    """Multilingual (N languages, or one native language) phonemization
    using piper_plus_g2p MultilingualPhonemizer."""
    worker_threads.limit_worker_threads(getattr(args, "max_workers", None))
    if getattr(args, "phonemizer_languages", None):
        # Single native language: segment like the runtime does and read
        # Latin-script text with this language's rules.
        phonemizer = MultilingualPhonemizer(
            args.phonemizer_languages,
            default_latin_language=args.default_latin_language,
        )
    else:
        lang_parts = getattr(args, "lang_parts", args.language.split("-"))
        phonemizer = MultilingualPhonemizer(lang_parts)
    _phonemize_batch_multilingual_impl(
        args, queue_in, queue_out, phonemizer, "multilingual"
    )


def phonemize_batch_bilingual(
    args: argparse.Namespace, queue_in: JoinableQueue, queue_out: Queue
):
    """Bilingual (JA+EN) phonemization using piper_plus_g2p MultilingualPhonemizer.

    Uses MultilingualPhonemizer with ["ja", "en"] language list.
    """
    worker_threads.limit_worker_threads(getattr(args, "max_workers", None))
    phonemizer = MultilingualPhonemizer(["ja", "en"])
    _phonemize_batch_multilingual_impl(
        args, queue_in, queue_out, phonemizer, "bilingual"
    )


# -----------------------------------------------------------------------------


@dataclass
class Utterance:
    text: str
    audio_path: Path
    speaker: str | None = None
    speaker_id: int | None = None
    language_id: int | None = None
    phonemes: list[str] | None = None
    phoneme_ids: list[int] | None = None
    prosody_ids: list[int] | None = None
    prosody_features: list[dict | None] | None = None  # A1/A2/A3 per phoneme
    audio_norm_path: Path | None = None
    audio_spec_path: Path | None = None
    f0_path: Path | None = None  # Path to cached F0 values
    missing_phonemes: "Counter[str]" = field(default_factory=Counter)


@dataclass
class FailedUtterance:
    """A worker's result for an utterance it could not process."""

    utt_id: str
    reason: str


class DatasetError(ValueError):
    """The dataset's metadata is missing or malformed (the user's input).

    ``main`` logs it and exits 1 before any utterance is processed. Raised
    instead of ``assert``, which ``python -O`` removes.
    """


# Columns of each --dataset-format, for the error messages.
_LJSPEECH_LAYOUT = (
    "id|text, id|speaker|text, or with --single-speaker id|text|normalized_text"
)
_MYCROFT_LAYOUT = "filename|text|length"
_MYCROFT_METADATA_GLOB = "**/*-metadata.txt"
# An ljspeech row has 2 or 3 columns: a 4th one has no meaning (a text
# cannot contain "|"), and reading row[1] / row[-1] of it dropped the
# columns between them.
_LJSPEECH_MAX_COLUMNS = 3
# mycroft: filename|text|length, the length optional; a 4th column is a text
# with "|", which row[1] cut and the rest went into the unread length.
_MYCROFT_MAX_COLUMNS = 3


def _reject_extra_columns(
    metadata_path: Path, line: int, row: list[str], layout: str, max_columns: int
) -> None:
    """Raise a :class:`DatasetError` for a row of more than *max_columns*."""
    if len(row) > max_columns:
        raise DatasetError(
            f"{metadata_path}:{line}: expected at most {max_columns} columns "
            f"separated by '|' ({layout}), got {len(row)}; a text cannot "
            "contain '|'"
        )


def _metadata_rows(metadata_path: Path, layout: str) -> Iterable[tuple[int, list[str]]]:
    """The rows of a ``|``-separated metadata file, each at least 2 columns.

    Each comes with its line number (1-based), for the readers' errors.

    A row with fewer (an empty line included) is a :class:`DatasetError`
    naming the file and line: preprocessing stops instead of skipping it,
    since it is a mistake in the metadata, and a dataset missing its
    utterances must not look complete (as with ``--allow-failed-utterances``,
    which covers utterances the workers could not process, not this).
    """
    with open(metadata_path, encoding="utf-8") as csv_file:
        # Split on "|" only: a " in the text is a literal character, not a
        # csv quote (a text starting with " used to swallow the next lines).
        # Without quoting each row is one line, so line_num is its line.
        reader = csv.reader(csv_file, delimiter="|", quoting=csv.QUOTE_NONE)
        for row in reader:
            if len(row) < 2:
                found = f"got {len(row)}" + (" (empty line)" if not row else "")
                raise DatasetError(
                    f"{metadata_path}:{reader.line_num}: expected at least 2 "
                    f"columns separated by '|' ({layout}), {found}"
                )
            yield reader.line_num, row


def _require_columns(
    metadata_path: Path, line: int, layout: str, columns: dict[str, tuple[int, str]]
) -> None:
    """Raise a :class:`DatasetError` for the first empty column of a row.

    *columns* maps a column's name to its 1-based position and value. Only the
    columns the reader uses are checked; a value of only whitespace is empty
    too (an id names no file, a text has no phonemes, a speaker no name).
    """
    for name, (position, value) in columns.items():
        if not value.strip():
            raise DatasetError(
                f"{metadata_path}:{line}: empty {name} (column {position}) ({layout})"
            )


def _no_utterances_message(args: argparse.Namespace) -> str:
    """Why ``main`` stops: the dataset it read has no utterance."""
    if args.dataset_format != "mycroft":
        message = f"No utterances found in {args.input_dir / 'metadata.csv'}"
    elif not any(args.input_dir.glob(_MYCROFT_METADATA_GLOB)):
        return (
            f"No utterances found: no file matches {_MYCROFT_METADATA_GLOB} "
            f"under {args.input_dir} (--dataset-format mycroft)"
        )
    else:
        message = (
            f"No utterances found in the {_MYCROFT_METADATA_GLOB} files under "
            f"{args.input_dir}"
        )
    if not args.skip_audio:
        message += (
            "; utterances whose audio file is missing or empty are skipped "
            "(see the warnings above)"
        )
    return message


class PathEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def ljspeech_dataset(args: argparse.Namespace) -> Iterable[Utterance]:
    dataset_dir = args.input_dir
    is_single_speaker = args.single_speaker
    speaker_id = args.speaker_id
    skip_audio = args.skip_audio

    # filename|speaker|text
    # speaker is optional
    metadata_path = dataset_dir / "metadata.csv"
    if not metadata_path.exists():
        raise DatasetError(
            f"{metadata_path} does not exist (--dataset-format ljspeech reads "
            "metadata.csv in --input-dir)"
        )
    if not metadata_path.is_file():
        raise DatasetError(f"{metadata_path} is not a file")

    wav_dir = dataset_dir / "wav"
    if not wav_dir.is_dir():
        wav_dir = dataset_dir / "wavs"

    for line, row in _metadata_rows(metadata_path, _LJSPEECH_LAYOUT):
        _reject_extra_columns(
            metadata_path, line, row, _LJSPEECH_LAYOUT, _LJSPEECH_MAX_COLUMNS
        )
        speaker: str | None = None
        # With --single-speaker a 3rd column is LJSpeech's normalized text
        # (id|text|normalized_text): the last column is the text.
        text_column = len(row)
        if is_single_speaker or (len(row) == 2):
            filename, text = row[0], row[-1]
            columns = {"id": (1, filename), "text": (text_column, text)}
        else:
            filename, speaker, text = row[0], row[1], row[-1]
            columns = {
                "id": (1, filename),
                "speaker": (2, speaker),
                "text": (text_column, text),
            }
        _require_columns(metadata_path, line, _LJSPEECH_LAYOUT, columns)

        # Try file name relative to metadata
        wav_path = metadata_path.parent / filename

        if not wav_path.exists():
            # Try with .wav
            wav_path = metadata_path.parent / f"{filename}.wav"

        if not wav_path.exists():
            # Try wav/ or wavs/
            wav_path = wav_dir / filename

        if not wav_path.exists():
            # Try with .wav
            wav_path = wav_dir / f"{filename}.wav"

        if not skip_audio:
            if not wav_path.exists():
                _LOGGER.warning("Missing %s", filename)
                continue

            if wav_path.stat().st_size == 0:
                _LOGGER.warning("Empty file: %s", wav_path)
                continue

        yield Utterance(
            text=text, audio_path=wav_path, speaker=speaker, speaker_id=speaker_id
        )


def mycroft_dataset(args: argparse.Namespace) -> Iterable[Utterance]:
    dataset_dir = args.input_dir
    is_single_speaker = args.single_speaker
    skip_audio = args.skip_audio

    speaker_id = 0
    for metadata_path in dataset_dir.glob(_MYCROFT_METADATA_GLOB):
        speaker = metadata_path.parent.name if not is_single_speaker else None
        for line, row in _metadata_rows(metadata_path, _MYCROFT_LAYOUT):
            _reject_extra_columns(
                metadata_path, line, row, _MYCROFT_LAYOUT, _MYCROFT_MAX_COLUMNS
            )
            filename, text = row[0], row[1]
            # The length column is not read.
            _require_columns(
                metadata_path,
                line,
                _MYCROFT_LAYOUT,
                {"filename": (1, filename), "text": (2, text)},
            )
            wav_path = metadata_path.parent / filename
            if not skip_audio:
                # The same warnings as ljspeech_dataset.
                if not wav_path.exists():
                    _LOGGER.warning("Missing %s", filename)
                    continue

                if wav_path.stat().st_size == 0:
                    _LOGGER.warning("Empty file: %s", wav_path)
                    continue

            yield Utterance(
                text=text,
                audio_path=wav_path,
                speaker=speaker,
                speaker_id=speaker_id if not is_single_speaker else None,
            )
        speaker_id += 1


# -----------------------------------------------------------------------------


def batched(iterable, n):
    "Batch data into lists of length n. The last batch may be shorter."
    # batched('ABCDEFG', 3) --> ABC DEF G
    if n < 1:
        raise ValueError("n must be at least one")
    it = iter(iterable)
    batch = list(itertools.islice(it, n))
    while batch:
        yield batch
        batch = list(itertools.islice(it, n))


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    main()
