"""Multilingual phonemizer for code-switching text across N languages.

Generalizes BilingualPhonemizer to support arbitrary language combinations.
Detects language segments via Unicode ranges, delegates to language-specific
phonemizers, and returns unified phoneme tokens.
"""

import functools
import importlib
import json
import logging
import re
from pathlib import Path

from ..text_sanitize import strip_control_chars
from .prosody import ProsodyPhonemes, ProsodyRow
from .token_mapper import TOKEN2CHAR, map_sequence


_LOGGER = logging.getLogger(__name__)


__all__ = ["MultilingualPhonemizer", "UnicodeLanguageDetector"]

# ---------------------------------------------------------------------------
# Swedish per-word LID support (Issue #539)
# ---------------------------------------------------------------------------
# The char-level detector maps å/ä/ö to ``default_latin_language`` (shared with
# other Latin scripts). A conservative word-level post-pass then re-classifies
# default-Latin segments to Swedish when a STRONG indicator is present:
# the å/Å character, or an exact match in the Swedish function-word set.
# Weak chars ä/ö alone are NOT sufficient (shared with German/Finnish/loanwords).
#
# This mirrors the canonical g2p implementation
# (``src/python/g2p/piper_plus_g2p/multilingual.py``); the bundled JSON below is
# a byte-for-byte copy of ``src/python/g2p/piper_plus_g2p/data/sv_function_words.json``
# (a sync gate enforces this).
_SV_FUNCTION_WORDS_DATA_PATH = Path(__file__).parent / "data" / "sv_function_words.json"


@functools.cache
def _load_sv_function_words() -> tuple[frozenset[str], frozenset[str]]:
    """Load the bundled Swedish function-word + strong-char data (cached).

    Returns ``(function_words, strong_chars)`` as frozensets: function words
    are lowercased; strong chars are kept as-is (see below). The loader is
    forward-compatible: unknown top-level keys (e.g. a future
    ``schema_version`` bump or added sections) are ignored.

    This is called at module import time. Missing *or* malformed data
    (FileNotFoundError / other OSError / JSON parse error) degrades
    gracefully to empty sets — warned via ``_LOGGER`` — so the per-word
    post-pass simply becomes a no-op rather than bricking the import.

    Case-folding: callers lowercase each word before matching, so the
    uppercase ``Å`` entry in ``strong_chars`` is a *defensive* convention
    shared with the C#/Go/C++ runtimes (which store the uppercase form too).
    It is intentional, not dead data — do not drop it or switch the strong
    check to case-sensitive.

    Note: ``sv_function_words.json`` is the LID-discriminative word list
    (used only for language detection, and deliberately excludes
    cross-language-ambiguous words like i/en/av/de/du). It is intentionally
    DISTINCT from the prosody/stress ``FUNCTION_WORDS`` list maintained in the
    Swedish phonemizer; do not try to sync the two.
    """
    try:
        with open(_SV_FUNCTION_WORDS_DATA_PATH, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        # OSError covers FileNotFoundError (missing bundle) and other I/O
        # failures; json.JSONDecodeError covers a corrupt/truncated file.
        _LOGGER.warning(
            "Swedish function-word data unavailable at %s (%s); "
            "per-word Swedish LID will be disabled.",
            _SV_FUNCTION_WORDS_DATA_PATH,
            exc,
        )
        return frozenset(), frozenset()

    words_raw = data.get("function_words", []) if isinstance(data, dict) else []
    chars_raw = data.get("strong_chars", []) if isinstance(data, dict) else []

    function_words = frozenset(w.lower() for w in words_raw if isinstance(w, str) and w)
    strong_chars = frozenset(c for c in chars_raw if isinstance(c, str) and c)
    return function_words, strong_chars


_SV_FUNCTION_WORDS, _SV_STRONG_CHARS = _load_sv_function_words()


# CJK punctuation contract (docs/spec/cjk-punctuation-contract.toml,
# Issue #823): these characters belong to no language, and a Latin-script
# segment gets them as ASCII, since the Latin G2P deletes what it does not know.
_LATIN_SEGMENT_LANGUAGES = frozenset({"en", "es", "fr", "pt", "pt-PT", "sv"})

# Portuguese dialect codes of docs/spec/pt-dialect-contract.toml
# ([language_codes]), as the training-side registry reads them: `pt-BR` /
# `pt-br` are the BR rules (`pt`), `pt-pt` the EU rules (`pt-PT`).
_LANGUAGE_ALIASES = {"pt-BR": "pt", "pt-br": "pt", "pt-pt": "pt-PT"}


def canonical_language(lang: str) -> str:
    """The code this module phonemizes ``lang`` with (``pt-br`` -> ``pt``)."""
    return _LANGUAGE_ALIASES.get(lang, lang)


_CJK_PUNCT_LATIN = {0x3001: ",", 0x3002: ".", 0xFF61: ".", 0xFF64: ","}


def _is_cjk_punctuation(code: int) -> bool:
    return (
        0x3000 <= code <= 0x303F
        or 0xFF00 <= code <= 0xFF20
        or 0xFF3B <= code <= 0xFF40
        or 0xFF5B <= code <= 0xFF64
        or 0xFFE0 <= code <= 0xFFEF
    )


def _cjk_punctuation_to_latin(ch: str) -> str:
    code = ord(ch)
    if not _is_cjk_punctuation(code):
        return ch
    if 0xFF01 <= code <= 0xFF5E:
        return chr(code - 0xFEE0)
    return _CJK_PUNCT_LATIN.get(code, " ")


def normalize_cjk_punctuation_for_latin(text: str) -> str:
    """Rewrite CJK punctuation in a Latin-script segment as ASCII.

    Fullwidth ASCII symbols and digits become their ASCII forms, 、 and 。
    (and their halfwidth forms) become ``,`` and ``.``, and any other CJK
    punctuation becomes a space. Other characters are left as they are.
    """
    if not any(_is_cjk_punctuation(ord(ch)) for ch in text):
        return text
    return "".join(_cjk_punctuation_to_latin(ch) for ch in text)


class UnicodeLanguageDetector:
    """Detect language from Unicode character ranges.

    Supports CJK disambiguation (JA vs ZH) by checking for kana presence.
    Latin characters are mapped to a configurable default language.

    Parameters
    ----------
    languages : list[str]
        Language codes supported by this detector.
    default_latin_language : str
        Language code for Latin-script characters (default: "en").
    """

    # Hiragana: U+3040-309F, Katakana: U+30A0-30FF, Katakana Phonetic: U+31F0-31FF
    _RE_KANA = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u31F0-\u31FF]")

    # CJK Unified Ideographs: U+4E00-9FFF, Extension A: U+3400-4DBF
    # CJK Compatibility: U+F900-FAFF
    _RE_CJK = re.compile(r"[\u4E00-\u9FFF\u3400-\u4DBF\uF900-\uFAFF]")

    # Halfwidth katakana and hangul (U+FF65-FFDF) are script characters, not
    # punctuation; they go to Japanese when JA is configured.
    _RE_HALFWIDTH_SCRIPT = re.compile(r"[\uFF65-\uFFDF]")

    # Fullwidth Latin letters: U+FF21-FF3A (Ａ-Ｚ), U+FF41-FF5A (ａ-ｚ)
    _RE_FULLWIDTH_LATIN = re.compile(r"[\uFF21-\uFF3A\uFF41-\uFF5A]")

    # Hangul Syllables: U+AC00-D7AF, Jamo: U+1100-11FF, Compat Jamo: U+3130-318F
    _RE_HANGUL = re.compile(r"[\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]")

    # Basic Latin letters (including extended Latin with diacritics)
    # Excludes × (U+00D7) and ÷ (U+00F7) which are in the À-ÿ range
    _RE_LATIN = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]")

    def __init__(self, languages: list[str], default_latin_language: str = "en"):
        self.languages = set(languages)
        self.default_latin_language = default_latin_language

        # Determine which CJK detection to use based on available languages
        self._has_ja = "ja" in self.languages
        self._has_zh = "zh" in self.languages
        self._has_ko = "ko" in self.languages

        # Latin-script languages available (for disambiguation if needed)
        self._has_sv = "sv" in self.languages
        self._latin_languages = {
            lang for lang in languages if lang in ("en", "es", "pt", "fr", "sv")
        }
        # Conservative gate for the Swedish per-word post-pass (Issue #539):
        # only when Swedish is requested alongside >=2 Latin-script languages
        # (i.e. genuine code-switching context, not a Swedish-only model).
        self._detect_swedish = self._has_sv and len(self._latin_languages) >= 2

    def detect_char(
        self,
        ch: str,
        context_has_kana: bool = False,
        han_language: str | None = None,
    ) -> str | None:  # noqa: PLR0911
        """Detect language for a single character.

        Parameters
        ----------
        ch : str
            Single character to classify.
        context_has_kana : bool
            Whether the surrounding text contains kana (for CJK disambiguation).

        Returns
        -------
        str | None
            Language code, or None for neutral characters (whitespace, digits, etc.).
        """
        # Kana → always Japanese
        if self._RE_KANA.match(ch):
            return "ja" if self._has_ja else None

        # Hangul → Korean
        if self._RE_HANGUL.match(ch):
            return "ko" if self._has_ko else None

        # CJK ideographs → JA or ZH depending on context
        if self._RE_CJK.match(ch):
            if self._has_ja and self._has_zh:
                # Disambiguate: if context has kana, it's Japanese. SSML can
                # also carry an explicit language hint across a break.
                if context_has_kana:
                    return "ja"
                if han_language in {"ja", "zh"}:
                    return han_language
                return "zh"
            if self._has_ja:
                return "ja"
            if self._has_zh:
                return "zh"
            return None

        # Fullwidth Latin letters (Ａ-Ｚ, ａ-ｚ) → treat as Latin, not Japanese
        if self._RE_FULLWIDTH_LATIN.match(ch):
            if self.default_latin_language in self.languages:
                return self.default_latin_language
            return None

        # CJK punctuation and fullwidth symbols belong to no language
        # (docs/spec/cjk-punctuation-contract.toml, Issue #823).
        if _is_cjk_punctuation(ord(ch)):
            return None

        if self._RE_HALFWIDTH_SCRIPT.match(ch):
            if self._has_ja:
                return "ja"
            return None

        # Latin characters
        if self._RE_LATIN.match(ch):
            if self.default_latin_language in self.languages:
                return self.default_latin_language
            return None

        # Neutral: whitespace, digits, punctuation
        return None

    def has_kana(self, text: str) -> bool:
        """Check if text contains any kana characters."""
        return bool(self._RE_KANA.search(text))


def _segment_text_multilingual(
    text: str,
    detector: UnicodeLanguageDetector,
    han_language: str | None = None,
) -> list[tuple[str, str]]:
    """Split text into (language, segment) pairs using Unicode detection.

    Neutral characters (whitespace, digits, punctuation) are absorbed into
    the preceding segment.

    Parameters
    ----------
    text : str
        Input text to segment.
    detector : UnicodeLanguageDetector
        Language detector instance.

    Returns
    -------
    list[tuple[str, str]]
        List of (lang_code, text_segment) tuples.
    """
    if not text.strip():
        return []

    # Pre-scan for kana to help CJK disambiguation
    context_has_kana = detector.has_kana(text)

    segments: list[tuple[str, str]] = []
    current_lang: str | None = None
    current_chars: list[str] = []

    for ch in text:
        lang = detector.detect_char(
            ch,
            context_has_kana=context_has_kana,
            han_language=han_language,
        )

        if lang is not None and lang != current_lang and current_lang is not None:
            segments.append((current_lang, "".join(current_chars)))
            current_chars = []

        if lang is not None:
            current_lang = lang
        current_chars.append(ch)

    if current_chars and current_lang is not None:
        segments.append((current_lang, "".join(current_chars)))

    # If no language-specific characters were detected (e.g., text is only
    # numbers, URLs, or punctuation), fall back to the default language so
    # the text is processed rather than silently dropped.
    if not segments and text.strip():
        default_lang = detector.default_latin_language
        _LOGGER.debug(
            "No language-specific characters detected in %r; "
            "falling back to default language '%s'.",
            text,
            default_lang,
        )
        segments = [(default_lang, text)]

    # Conservative Swedish per-word post-pass (Issue #539): re-classify
    # default-Latin segments containing a strong Swedish indicator to "sv".
    if detector._detect_swedish:
        segments = _refine_latin_segments_for_swedish(segments, detector)

    return segments


def _refine_latin_segments_for_swedish(
    segments: list[tuple[str, str]],
    detector: "UnicodeLanguageDetector",
) -> list[tuple[str, str]]:
    """Re-classify default-Latin segments as Swedish (conservative).

    Strong indicators (sufficient): å/Å, or an exact function-word match.
    Weak chars ä/ö are NOT sufficient alone (shared with German etc.).
    """
    default = detector.default_latin_language
    if default == "sv":
        return segments

    result: list[tuple[str, str]] = []
    for lang, text in segments:
        if lang != default:
            result.append((lang, text))
            continue
        strong = False
        for word in text.split():
            # The 5-mark strip set (. , ; : !  ?) is PINNED: all runtimes
            # (C++/C#/Go) strip exactly these ASCII marks, and byte-identical
            # tokenization across runtimes is required for parity. Do not
            # broaden it (no Unicode punctuation, no smart quotes, etc.).
            w = word.strip(".,;:!?").lower()
            if not w:
                continue
            if w in _SV_FUNCTION_WORDS:
                strong = True
                break
            # ``w`` is already lowercased here, so the å/Å strong-char set
            # only needs the lowercase form to match; the uppercase ``Å``
            # entry is kept for cross-runtime parity (see loader docstring).
            if any(c in _SV_STRONG_CHARS for c in w):
                strong = True
                break
        result.append(("sv", text) if strong else (default, text))
    return result


# ---------------------------------------------------------------------------
# Per-language phonemizer dispatch
# ---------------------------------------------------------------------------

_PHONEMIZE_FUNCS: dict[str, object] = {}


def _get_phonemize_func(lang: str):
    """Lazy-import and cache the per-language phonemize function."""
    lang = canonical_language(lang)
    if lang in _PHONEMIZE_FUNCS:
        return _PHONEMIZE_FUNCS[lang]

    if lang == "ja":
        from .japanese import phonemize_japanese  # noqa: PLC0415

        func = phonemize_japanese
    elif lang == "en":
        from .english import phonemize_english  # noqa: PLC0415

        func = phonemize_english
    elif lang == "zh":
        from .chinese import phonemize_chinese  # noqa: PLC0415

        func = phonemize_chinese
    elif lang == "es":
        from .spanish import phonemize_spanish  # noqa: PLC0415

        func = phonemize_spanish
    elif lang == "fr":
        from .french import phonemize_french  # noqa: PLC0415

        func = phonemize_french
    elif lang == "pt":
        from .portuguese import phonemize_portuguese  # noqa: PLC0415

        func = phonemize_portuguese
    elif lang == "pt-PT":
        from .portuguese import phonemize_european_portuguese  # noqa: PLC0415

        func = phonemize_european_portuguese
    elif lang == "sv":
        from .swedish import phonemize_swedish  # noqa: PLC0415

        func = phonemize_swedish
    else:
        raise ValueError(f"Unsupported language: {lang}")

    _PHONEMIZE_FUNCS[lang] = func
    return func


# The ``*_with_prosody`` G2P of each language: ``(tokens, rows)`` with the
# tokens of ``_get_phonemize_func(lang)`` and one A1/A2/A3 row per token.
_PROSODY_FUNCS: dict[str, tuple[str, str]] = {
    "ja": ("japanese", "phonemize_japanese_with_prosody"),
    "en": ("english", "phonemize_english_with_prosody"),
    "zh": ("chinese", "phonemize_chinese_with_prosody"),
    "es": ("spanish", "phonemize_spanish_with_prosody"),
    "fr": ("french", "phonemize_french_with_prosody"),
    "pt": ("portuguese", "phonemize_portuguese_with_prosody"),
    "pt-PT": ("portuguese", "phonemize_european_portuguese_with_prosody"),
    "sv": ("swedish", "phonemize_swedish_with_prosody"),
    "_zh_embedded_en": ("chinese", "phonemize_embedded_english_with_prosody"),
}


@functools.cache
def _get_phonemize_with_prosody_func(lang: str):
    """Lazy-import the ``(tokens, rows)`` G2P of ``lang`` (see above)."""
    lang = canonical_language(lang)
    if lang not in _PROSODY_FUNCS:
        raise ValueError(f"Unsupported language: {lang}")
    module_name, func_name = _PROSODY_FUNCS[lang]
    module = importlib.import_module(f".{module_name}", __package__)
    return getattr(module, func_name)


def _get_zh_embedded_english_func():
    """Lazy-import the embedded-English-in-Chinese phonemize function."""
    if "_zh_embedded_en" in _PHONEMIZE_FUNCS:
        return _PHONEMIZE_FUNCS["_zh_embedded_en"]
    from .chinese import phonemize_embedded_english  # noqa: PLC0415

    _PHONEMIZE_FUNCS["_zh_embedded_en"] = phonemize_embedded_english
    return phonemize_embedded_english


class SentencePhonemes(ProsodyPhonemes):
    """The phonemes of one sentence (a ``list[str]``) and its Japanese EOS.

    ``eos`` is the sentence-end symbol the Japanese G2P gave the last
    Japanese segment: ``"$"``, ``"?"`` or a PUA question marker (``?!``,
    ``?.``, ``?~``). It is ``"$"`` when the sentence has no Japanese segment.
    The marker is not in the list (it is not a phoneme of the sentence);
    ``PiperVoice.phonemes_to_ids`` reads ``eos`` to end the IDs as the
    training-side preprocessing does (Issue #1068). A plain ``list`` copy
    drops ``eos``, and the IDs then end with ``$``.

    ``prosody`` (from :class:`~piper_plus.phonemize.prosody.ProsodyPhonemes`)
    holds one A1/A2/A3 row per phoneme when the phonemizer was asked for
    prosody, else ``None``. It does not take part in equality.
    """

    __slots__ = ("eos",)

    def __init__(
        self,
        phonemes=(),
        eos: str = "$",
        prosody: list[ProsodyRow] | None = None,
    ) -> None:
        super().__init__(phonemes, prosody)
        self.eos = eos

    # Two sentences with the same phonemes but another ``eos`` end their IDs
    # differently, so ``eos`` takes part in equality. Against a plain list
    # (which has no ``eos``) the phonemes alone decide, as before. ``__ne__``
    # is needed too: ``list.__ne__`` would otherwise ignore ``eos``. Defining
    # ``__eq__`` leaves ``__hash__`` as None, as for ``list``.
    def __eq__(self, other: object) -> bool:
        if isinstance(other, SentencePhonemes) and self.eos != other.eos:
            return False
        return list.__eq__(self, other)

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    __hash__ = None  # type: ignore[assignment]


class MultilingualPhonemizer:
    """Phonemizer that handles code-switching between N languages.

    Segments the input text by language using Unicode ranges, delegates to
    language-specific phonemizers, and concatenates results in a unified
    phoneme space.

    Parameters
    ----------
    languages : list[str]
        Language codes to support, e.g. ["ja", "en", "zh"].
        Each must have a corresponding ``phonemize_<lang>`` function.
    default_latin_language : str
        Language code for Latin-script characters (default: "en").
    """

    def __init__(
        self,
        languages: list[str],
        default_latin_language: str = "en",
        *,
        with_prosody: bool = False,
    ):
        # Dialect aliases (pt-BR / pt-br / pt-pt) become the codes the
        # segmenter and the per-language G2P know.
        languages = [canonical_language(lang) for lang in languages]
        default_latin_language = canonical_language(default_latin_language)
        self._languages = languages
        # Also return the A1/A2/A3 rows of the phonemes (SentencePhonemes
        # .prosody), for a model with a prosody_features input.
        self._with_prosody = with_prosody

        # Validate that default_latin_language is one of the supported
        # languages.  If not, fall back to the first language so that
        # _segment_text_multilingual never produces segments with an
        # unsupported language code.
        if default_latin_language not in languages:
            _LOGGER.warning(
                "default_latin_language '%s' is not in supported languages %s; "
                "falling back to '%s'.",
                default_latin_language,
                languages,
                languages[0],
            )
            default_latin_language = languages[0]

        self._default_latin_language = default_latin_language
        self._detector = UnicodeLanguageDetector(
            languages, default_latin_language=default_latin_language
        )

    @property
    def languages(self) -> list[str]:
        """Return the list of supported languages."""
        return self._languages

    def phonemize(self, text: str, language_hint: str | None = None) -> list[str]:
        """Phonemize mixed-language text. Returns tokens after map_sequence.

        Special case: an English segment adjacent to a Chinese segment
        (``[zh, en]``, ``[en, zh]``, or ``[zh, en, zh]``) is dispatched
        to the embedded-English-as-pinyin path so the English token is
        rendered in Mandarin pinyin instead of US English.

        Control characters are stripped first
        (:func:`piper_plus.text_sanitize.strip_control_chars`).

        With ``with_prosody`` the result's ``prosody`` holds the A1/A2/A3 row
        of each phoneme, from the ``*_with_prosody`` G2P of its language:
        the rows the training-side ``MultilingualPhonemizer
        .phonemize_with_prosody`` gives (``None`` where it has none).
        """
        text = strip_control_chars(text)
        segments = _segment_text_multilingual(
            text, self._detector, han_language=language_hint
        )
        if not segments:
            return SentencePhonemes(prosody=[] if self._with_prosody else None)

        # Every per-language phonemizer here wraps its output in BOS/EOS
        # ("^" ... "$"). Japanese ends a sentence with a question-marker EOS
        # instead ("?", or the PUA-encoded ?!, ?., ?~); in other languages "?"
        # is an ordinary phoneme, as in the training-side phonemizer.
        _bos_eos_tokens = {"^", "$"}
        _ja_bos_eos_tokens = {"^", "$", "?"}
        for marker in ("?!", "?.", "?~"):
            if marker in TOKEN2CHAR:
                _ja_bos_eos_tokens.add(TOKEN2CHAR[marker])

        has_zh = "zh" in self._languages

        all_tokens: list[str] = []
        all_rows: list[ProsodyRow] = []
        # The last Japanese sentence-end symbol, as in the training-side
        # preprocess (``piper_train.preprocess``) and the Rust
        # MultilingualPhonemizer (``last_eos``).
        last_eos = "$"

        for i, (lang, raw_text) in enumerate(segments):
            func_key = lang
            segment_text = (
                normalize_cjk_punctuation_for_latin(raw_text)
                if lang in _LATIN_SEGMENT_LANGUAGES
                else raw_text
            )

            if has_zh and lang == "en":
                prev_is_zh = i > 0 and segments[i - 1][0] == "zh"
                next_is_zh = i + 1 < len(segments) and segments[i + 1][0] == "zh"
                if prev_is_zh or next_is_zh:
                    func_key = "_zh_embedded_en"

            if self._with_prosody:
                tokens, rows = _get_phonemize_with_prosody_func(func_key)(segment_text)
            else:
                func = (
                    _get_zh_embedded_english_func()
                    if func_key == "_zh_embedded_en"
                    else _get_phonemize_func(lang)
                )
                tokens = func(segment_text)
                rows = [None] * len(tokens)

            # Strip BOS/EOS from individual segments (and their rows, which
            # are None: the training data has no A1/A2/A3 there)
            strip = _ja_bos_eos_tokens if lang == "ja" else _bos_eos_tokens
            for tok, row in zip(tokens, rows, strict=True):
                if tok in strip:
                    if lang == "ja" and tok != "^":
                        last_eos = tok
                    continue
                all_tokens.append(tok)
                all_rows.append(row)

        # Do NOT add BOS/EOS here — voice.py's phonemes_to_ids() adds them,
        # ending the IDs with ``eos`` for a Japanese question.
        # This matches the training-side MultilingualPhonemizer behavior.
        return SentencePhonemes(
            map_sequence(all_tokens),
            eos=last_eos,
            prosody=all_rows if self._with_prosody else None,
        )
