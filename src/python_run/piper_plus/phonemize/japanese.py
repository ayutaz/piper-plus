"""Japanese phonemization for inference.

Uses the same Kurihara-method algorithm as the training side
(piper_plus_g2p.japanese) to ensure phoneme-level consistency.
"""

import inspect
import json
import logging
import os
import re
from functools import lru_cache
from pathlib import Path

from ..text_splitter import _CLOSING_PUNCTUATION
from .prosody import ProsodyPhonemes, ProsodyRow
from .token_mapper import map_sequence


_LOGGER = logging.getLogger(__name__)

# Try to import pyopenjtalk-plus first (Windows compatible), fall back to pyopenjtalk
try:
    import pyopenjtalk_plus as pyopenjtalk

    HAS_PYOPENJTALK = True
except ImportError:
    try:
        import pyopenjtalk

        HAS_PYOPENJTALK = True
    except ImportError:
        HAS_PYOPENJTALK = False
        pyopenjtalk = None  # type: ignore[assignment]
        _LOGGER.warning("pyopenjtalk not available for Japanese phonemization")

# Regular expressions for HTS label parsing (same as training side)
_RE_PHONEME = re.compile(r"-([^+]+)\+")
_RE_A1 = re.compile(r"/A:([\d-]+)\+")
_RE_A2 = re.compile(r"\+([0-9]+)\+")
_RE_A3 = re.compile(r"\+([0-9]+)/")
# The A1/A2/A3 values of a phoneme, as the training side reads them
# (piper_plus_g2p.japanese._RE_PROSODY).
_RE_PROSODY = re.compile(r"/A:([\d-]+)\+([0-9]+)\+([0-9]+)/")

# Tokens to skip when looking for next phoneme in N-variant rules
_SKIP_TOKENS = frozenset(("_", "#", "[", "]", "^", "$", "?", "?!", "?.", "?~"))


def _call_openjtalk_without_nani_predictor(function, text: str):
    """Call post9 with predictor disabled, preserving the old upstream API."""
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "predict_nani" in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    ):
        return function(text, predict_nani=False)
    return function(text)


def _strip_sentence_end(text: str) -> str:
    """*text* without the whitespace and closing punctuation at its end.

    The closing punctuation is the splitter's, which keeps it in the
    sentence it ends (Issue #1079): 「元気ですか？」.
    """
    end = len(text)
    while end > 0 and (
        text[end - 1].isspace() or text[end - 1] in _CLOSING_PUNCTUATION
    ):
        end -= 1
    return text[:end]


def _get_question_type(text: str) -> str:
    """Return the appropriate question marker based on text ending.

    Whitespace and closing punctuation at the end are skipped first, as in
    ``piper_plus_g2p.japanese._get_question_type``. Spec:
    ``docs/spec/japanese-question-marker-contract.toml``.
    """
    stripped = _strip_sentence_end(text)

    if (
        stripped.endswith("?!")
        or stripped.endswith("\uff01\uff1f")
        or stripped.endswith("\uff1f\uff01")
    ):
        return "?!"
    if (
        stripped.endswith("?.")
        or stripped.endswith("\u3002\uff1f")
        or stripped.endswith("\uff1f\u3002")
    ):
        return "?."
    if (
        stripped.endswith("?~")
        or stripped.endswith("\uff5e\uff1f")
        or stripped.endswith("\uff1f\uff5e")
    ):
        return "?~"

    if stripped.endswith("?") or stripped.endswith("\uff1f"):
        return "?"

    return "$"


def _apply_n_phoneme_rules(tokens: list[str]) -> list[str]:
    """Apply context-dependent rules to replace 'N' with specific variants.

    Japanese 'N' has different pronunciations depending on the following phoneme:
    - N_m     : before m/b/p (bilabial assimilation)
    - N_n     : before n/t/d/ts/ch (alveolar assimilation)
    - N_ng    : before k/g (velar assimilation)
    - N_uvular: at phrase end or before vowels/other consonants
    """
    result = []
    for i, token in enumerate(tokens):
        if token != "N":
            result.append(token)
            continue

        next_phoneme = None
        for j in range(i + 1, len(tokens)):
            if tokens[j] not in _SKIP_TOKENS:
                next_phoneme = tokens[j]
                break

        if next_phoneme is None:
            result.append("N_uvular")
        elif next_phoneme in ("m", "my", "b", "by", "p", "py"):
            result.append("N_m")
        elif next_phoneme in ("n", "ny", "t", "ty", "d", "dy", "ts", "ch"):
            result.append("N_n")
        elif next_phoneme in ("k", "ky", "kw", "g", "gy", "gw"):
            result.append("N_ng")
        else:
            result.append("N_uvular")

    return result


class CustomDictionary:
    """Simple custom dictionary for phoneme replacement."""

    def __init__(self, dict_path: str | None = None):
        self.replacements = {}

        if dict_path and os.path.exists(dict_path):
            try:
                with open(dict_path, encoding="utf-8") as f:
                    data = json.load(f)
                    self.replacements = data.get("replacements", {})
                _LOGGER.info(
                    "Loaded custom dictionary with %d entries",
                    len(self.replacements),
                )
            except Exception as e:
                _LOGGER.warning("Failed to load custom dictionary: %s", e)

    def apply(self, text: str) -> str:
        """Apply dictionary replacements to text."""
        for word, replacement in self.replacements.items():
            text = text.replace(word, replacement)
        return text


# OpenJTalk has a buffer limit (~2700 chars). Split on sentence boundaries.
_MAX_OPENJTALK_CHARS = 2000
_RE_JA_SENTENCE_SPLIT = re.compile(r"(?<=[。！？\n])")


def _split_long_text(text: str, max_chars: int = _MAX_OPENJTALK_CHARS) -> list[str]:
    """Split text into chunks safe for OpenJTalk processing."""
    if len(text) <= max_chars:
        return [text]

    sentences = _RE_JA_SENTENCE_SPLIT.split(text)
    chunks: list[str] = []
    current = ""
    for sent in sentences:
        if len(current) + len(sent) > max_chars and current:
            chunks.append(current)
            current = ""
        current += sent
    if current:
        chunks.append(current)
    return chunks


def _phonemize_sentence_core(
    sentence: str, prosody: bool
) -> tuple[list[str], list[ProsodyRow]]:
    """Phonemize a single sentence (no BOS/EOS, no custom dict, no splitting).

    Returns the tokens and one prosody row per token. With ``prosody`` the
    rows are the A1/A2/A3 of each phoneme's full-context label, as
    ``piper_plus_g2p.japanese`` gives them to the training data: ``None``
    for a pause ``_`` and the pitch marks ``]`` ``#`` ``[``. Without
    ``prosody`` (no pitch marks) every row is ``None``.

    Extracted from phonemize_japanese() for caching purposes.
    """
    if not prosody:
        # pyopenjtalk-plus post9's optional ONNX predictor changes the reading
        # of 「何」. Keep runtime phonemization deterministic and CPU/G2P-only;
        # this flag does not disable ONNX TTS inference itself.
        phoneme_str = _call_openjtalk_without_nani_predictor(pyopenjtalk.g2p, sentence)
        tokens = phoneme_str.split()
        tokens = _apply_n_phoneme_rules(tokens)
        return map_sequence(tokens), [None] * len(tokens)

    # Full phonemization with prosody marks using HTS labels
    # Keep the OpenJTalk full-context path consistent with the plain G2P path:
    # post9's predictor is only for 「何」 reading inference.
    labels = _call_openjtalk_without_nani_predictor(
        pyopenjtalk.extract_fullcontext, sentence
    )
    tokens: list[str] = []
    rows: list[ProsodyRow] = []

    for idx, label in enumerate(labels):
        m_ph = _RE_PHONEME.search(label)
        if not m_ph:
            continue
        phoneme = m_ph.group(1)

        # Skip silence markers (BOS/EOS handled by caller)
        if phoneme == "sil":
            continue

        # Short pause
        if phoneme == "pau":
            tokens.append("_")
            rows.append(None)
            continue

        tokens.append(phoneme)
        # The A1/A2/A3 the training side reads (piper_plus_g2p.japanese
        # _RE_PROSODY): one match of the /A: field, else no row.
        m_prosody = _RE_PROSODY.search(label)
        rows.append(
            (
                int(m_prosody.group(1)),
                int(m_prosody.group(2)),
                int(m_prosody.group(3)),
            )
            if m_prosody
            else None
        )

        # Prosody mark extraction from A1/A2/A3
        m_a1 = _RE_A1.search(label)
        m_a2 = _RE_A2.search(label)
        m_a3 = _RE_A3.search(label)
        if not (m_a1 and m_a2 and m_a3):
            continue

        a1 = int(m_a1.group(1))
        a2 = int(m_a2.group(1))
        a3 = int(m_a3.group(1))

        # Look-ahead to next label
        if idx < len(labels) - 1:
            m_a2_next = _RE_A2.search(labels[idx + 1])
            a2_next = int(m_a2_next.group(1)) if m_a2_next else -1
        else:
            a2_next = -1

        if (a1 == 0) and (a2_next == a2 + 1):
            tokens.append("]")
            rows.append(None)
        if (a2 == a3) and (a2_next == 1):
            tokens.append("#")
            rows.append(None)
        if (a2 == 1) and (a2_next == 2):
            tokens.append("[")
            rows.append(None)

    # N variants replace "N" in place, so the rows stay aligned.
    tokens = _apply_n_phoneme_rules(tokens)
    return map_sequence(tokens), rows


@lru_cache(maxsize=2000)
def _phonemize_sentence_cached(
    sentence: str, prosody: bool
) -> tuple[tuple[str, ...], tuple[ProsodyRow, ...]]:
    """Cache wrapper for _phonemize_sentence_core().

    Returns tuples (immutable) for lru_cache hashability: the tokens and
    their prosody rows, from one OpenJTalk call.
    """
    tokens, rows = _phonemize_sentence_core(sentence, prosody)
    return tuple(tokens), tuple(rows)


def clear_phonemize_cache() -> None:
    """Clear the phonemization cache (call after custom dictionary changes)."""
    _phonemize_sentence_cached.cache_clear()


def phonemize_japanese(
    text: str, custom_dict: CustomDictionary | None = None, prosody: bool = True
) -> list[str]:
    """Phonemize Japanese text using the Kurihara method.

    Prosody symbols inserted:
        ^   : beginning of sentence
        $/? : end of sentence
        _   : short pause (pau)
        #   : accent phrase boundary
        [   : rising-pitch mark
        ]   : falling-pitch mark

    The result is a :class:`~piper_plus.phonemize.prosody.ProsodyPhonemes`
    (a ``list[str]``) whose ``prosody`` holds the rows of
    :func:`phonemize_japanese_with_prosody`.
    """
    tokens, rows = phonemize_japanese_with_prosody(text, custom_dict, prosody)
    return ProsodyPhonemes(tokens, rows)


def phonemize_japanese_with_prosody(
    text: str, custom_dict: CustomDictionary | None = None, prosody: bool = True
) -> tuple[list[str], list[ProsodyRow]]:
    """:func:`phonemize_japanese` and one A1/A2/A3 row per token.

    The rows are those ``piper_plus_g2p.japanese`` writes to the training
    data (``JapanesePhonemizer.phonemize_with_prosody``): the label's
    A1/A2/A3 for a phoneme, ``None`` for ``^``, the EOS (``$`` or a question
    marker), a pause ``_`` and the pitch marks ``]`` ``#`` ``[``. They come
    from the same cached OpenJTalk call as the tokens.
    """
    if not HAS_PYOPENJTALK:
        raise RuntimeError(
            "pyopenjtalk or pyopenjtalk-plus is required for Japanese phonemization. "
            "Install with: pip install pyopenjtalk-plus"
        )

    if custom_dict:
        text = custom_dict.apply(text)

    # Split long text to avoid OpenJTalk buffer overflow (~2700 char limit)
    chunks = _split_long_text(text)

    all_tokens: list[str] = []
    all_rows: list[ProsodyRow] = []
    for chunk in chunks:
        chunk_tokens, chunk_rows = _phonemize_sentence_cached(chunk, prosody)
        all_tokens.extend(chunk_tokens)
        all_rows.extend(chunk_rows)

    # Wrap with BOS/EOS
    eos = _get_question_type(text) if prosody else "$"
    return map_sequence(["^"] + all_tokens + [eos]), [None, *all_rows, None]


def phonemize_japanese_simple(text: str) -> list[str]:
    """Simple Japanese phonemization without prosody marks."""
    return phonemize_japanese(text, prosody=False)


def find_upwards(
    filename: str, start_dir: Path | None = None, max_depth: int = 10
) -> Path | None:
    """Search upward from start_dir for a file with the given filename."""
    if start_dir is None:
        start_dir = Path(__file__).parent
    current = start_dir.resolve()
    for _ in range(max_depth):
        candidate = current / filename
        if candidate.exists():
            return candidate
        if current.parent == current:
            break
        current = current.parent
    return None


def get_default_dictionary() -> CustomDictionary | None:
    """Get the default custom dictionary if available."""
    dict_path = find_upwards("data/dictionaries/user_custom_dict.json")
    if dict_path:
        return CustomDictionary(str(dict_path))
    return None
