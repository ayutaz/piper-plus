"""Wyoming Protocol TTS handler for piper-plus.

Uses PiperPlus high-level API instead of reimplementing inference logic.
"""

from __future__ import annotations

import logging

from wyoming.info import Attribution, Info, TtsProgram, TtsVoice

from piper_wyoming import __version__


logger = logging.getLogger(__name__)

# Trained languages only (not SV/KO which are G2P-only)
SUPPORTED_LANGUAGES = ("ja", "en", "zh", "es", "fr", "pt")

# docs/spec/pt-dialect-contract.toml [language_codes] besides ``pt``: Brazilian
# (pt-BR / pt-br) and European (pt-PT / pt-pt) Portuguese. They reach PiperPlus
# unchanged, which reads them with their dialect and the id of ``pt``
# (Issue #1399). Other spellings (PT-pt, pt_PT) are not dialect codes.
PT_DIALECT_CODES = ("pt-BR", "pt-br", "pt-PT", "pt-pt")

# Every code a request or --language may name.
LANGUAGE_CODES = SUPPORTED_LANGUAGES + PT_DIALECT_CODES

# The European Portuguese voice listed next to ``pt`` (Describe).
EUROPEAN_PORTUGUESE = "pt-PT"


def build_info(languages: list[str] | None = None) -> Info:
    """Build Wyoming service info for discovery."""
    langs = languages or list(SUPPORTED_LANGUAGES)
    attribution = Attribution(
        name="piper-plus",
        url="https://github.com/ayutaz/piper-plus",
    )
    voices = [
        TtsVoice(
            name=f"piper-plus-{lang}",
            description=f"piper-plus ({lang})",
            attribution=attribution,
            installed=True,
            languages=[lang],
            # Voice モデル自身のバージョンが無いため None (rhasspy/wyoming-piper 準拠)
            version=None,
        )
        for lang in langs
    ]
    return Info(
        tts=[
            TtsProgram(
                name="piper-plus",
                description="piper-plus: Multilingual Neural TTS (MIT, no espeak-ng)",
                attribution=attribution,
                installed=True,
                voices=voices,
                # サービスソフトウェアのバージョン
                version=__version__,
            )
        ]
    )


def resolve_language(synthesize_event, default: str | None = "ja") -> str | None:
    """Extract language from a Wyoming Synthesize event.

    Wyoming maps ``{"language": "en"}`` to ``SynthesizeVoice(name="en")``,
    and ``{"name": "piper-plus-en"}`` keeps ``name="piper-plus-en"``.
    We check for both patterns.
    """
    voice = synthesize_event.voice
    if voice is None:
        return default

    # Check voice.language first (set by some HA versions)
    if voice.language and voice.language in LANGUAGE_CODES:
        return voice.language

    # Check voice.name -- could be a bare language code or "piper-plus-XX".
    # Longer codes first, so "piper-plus-pt-pt" is pt-pt and not pt.
    if voice.name:
        name = voice.name
        if name in LANGUAGE_CODES:
            return name
        for lang in sorted(LANGUAGE_CODES, key=len, reverse=True):
            if name.endswith(f"-{lang}"):
                return lang

    return default


def check_default_language(
    language: str, language_id_map: dict[str, int] | None
) -> str | None:
    """Why the model cannot take ``--language`` (``None`` when it can).

    The ``--language`` rules of the piper-plus CLI (Issue #1019 / #1399):
    the code must be in the model's ``language_id_map`` (the Portuguese
    dialect codes count as ``pt``); a model without a map takes any code.
    """
    if not language_id_map:
        return None
    key = "pt" if language in PT_DIALECT_CODES else language
    if key in language_id_map:
        return None
    available = ", ".join(
        code for code, _ in sorted(language_id_map.items(), key=lambda kv: kv[1])
    )
    return (
        f"--language: {language!r} is not in this model's language_id_map "
        f"(available: {available})"
    )
