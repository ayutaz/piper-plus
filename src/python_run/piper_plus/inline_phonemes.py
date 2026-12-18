"""``[[ phonemes ]]`` inline phoneme notation (Issue #1087).

Text may hold phonemes written between ``[[`` and ``]]``, for example
``"Hello [[ h ə l oʊ ]] world"``. The text around them is phonemized as usual;
the phonemes inside are read as space-separated tokens of the model's
``phoneme_id_map``.

The rules are the C# ones (``InlinePhonemeParser``, ``RawPhonemeParser`` and
``InlinePhonemeAssembler`` in ``src/csharp``), shared with the other runtimes
through ``tests/fixtures/phoneme_input/inline_cases.json``.

:class:`~piper_plus.voice.PiperVoice` uses this module in
:meth:`~piper_plus.voice.PiperVoice.phonemize`, so ``synthesize``,
``synthesize_stream_raw`` and the HTTP server read the notation too.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import NamedTuple

from .phonemize.prosody import ProsodyPhonemes
from .phonemize.token_mapper import FIXED_PUA_MAPPING


_LOGGER = logging.getLogger(__name__)


def _find_inline_blocks(text: str) -> list[tuple[int, int, str]]:
    """The ``[[ ... ]]`` blocks of ``text`` as ``(start, end, trimmed inner)``.

    Matches what C# ``InlinePhonemeParser`` matches with
    ``\\[\\[\\s*([^\\]]*?)\\s*\\]\\]``: the inner text holds no ``]``, and
    blocks are found left to right without overlapping. A scan with
    ``str.find`` replaces that regex here, which takes quadratic time on
    input such as ``[[`` followed by many spaces and no ``]]``.
    """
    blocks: list[tuple[int, int, str]] = []
    position = 0
    while True:
        start = text.find("[[", position)
        if start < 0:
            return blocks
        close = text.find("]", start + 2)
        if close < 0:
            return blocks
        if text.startswith("]]", close):
            blocks.append((start, close + 2, text[start + 2 : close].strip()))
            position = close + 2
        else:
            # Every ``[[`` before ``close`` would stop at the same lone ``]``.
            position = close + 1


_PAUSE_TOKEN = "pau"
_PAD = "_"


class InlineSegment(NamedTuple):
    """A run of plain text, or the phonemes of one ``[[ ]]`` block."""

    is_phonemes: bool
    #: The text as written, or the trimmed phoneme string (possibly empty).
    text: str


def has_inline_phonemes(text: str) -> bool:
    """Whether ``text`` holds at least one complete ``[[ ]]`` block."""
    return "[[" in text and bool(_find_inline_blocks(text))


def parse_inline_phonemes(text: str) -> list[InlineSegment]:
    """Split ``text`` into text segments and ``[[ ]]`` phoneme segments.

    Text segments keep their text as is (spaces included). Phoneme segments
    hold the trimmed inner text, also when it is empty. Text without a
    ``[[ ]]`` block is one text segment; empty text has no segments.
    """
    if not text:
        return []
    segments: list[InlineSegment] = []
    last = 0
    for start, end, phonemes in _find_inline_blocks(text):
        if start > last:
            segments.append(InlineSegment(False, text[last:start]))
        segments.append(InlineSegment(True, phonemes))
        last = end
    if last < len(text):
        segments.append(InlineSegment(False, text[last:]))
    return segments


def resolve_inline_phonemes(
    phonemes: str, phoneme_id_map: dict[str, list[int]]
) -> list[str]:
    """The symbols (keys of ``phoneme_id_map``) a phoneme string stands for.

    ``phonemes`` is split on spaces. Each token is, in this order:

    1. a key of ``phoneme_id_map``, used as is;
    2. ``pau`` (OpenJTalk's pause), read as ``_``;
    3. a multi-character phoneme of the PUA table (``a:``, ``N_m``, ``aɪ``,
       ...), read as its PUA character when the map has it;
    4. a single codepoint the map lacks: skipped with a warning;
    5. anything else: split into codepoints, each looked up on its own; a
       codepoint the map lacks is skipped with a warning.
    """
    symbols: list[str] = []
    for token in phonemes.split(" "):
        if not token:
            continue
        if token in phoneme_id_map:
            symbols.append(token)
            continue
        if token == _PAUSE_TOKEN and _PAD in phoneme_id_map:
            symbols.append(_PAD)
            continue
        codepoint = FIXED_PUA_MAPPING.get(token)
        if codepoint is not None and chr(codepoint) in phoneme_id_map:
            symbols.append(chr(codepoint))
            continue
        if len(token) == 1:
            _LOGGER.warning("Inline phoneme %r is not in the model (skipped)", token)
            continue
        if codepoint is not None:
            _LOGGER.warning(
                "Inline phoneme %r (U+%04X) is not in the model's phoneme_id_map; "
                "reading it as %d separate symbols",
                token,
                codepoint,
                len(token),
            )
        else:
            _LOGGER.warning(
                "Inline phoneme %r is not a known multi-character phoneme; "
                "reading it as %d separate symbols",
                token,
                len(token),
            )
        for symbol in token:
            if symbol in phoneme_id_map:
                symbols.append(symbol)
            else:
                _LOGGER.warning(
                    "Inline phoneme symbol %r in %r is not in the model (skipped)",
                    symbol,
                    token,
                )
    return symbols


def inline_phonemes_to_ids(
    phonemes: str, phoneme_id_map: dict[str, list[int]]
) -> list[int]:
    """The IDs of a phoneme string, with no BOS / PAD / EOS framing."""
    ids: list[int] = []
    for symbol in resolve_inline_phonemes(phonemes, phoneme_id_map):
        ids.extend(phoneme_id_map[symbol])
    return ids


def assemble_inline_phonemes(
    segments: Sequence[InlineSegment],
    phonemize_text: Callable[[str], Sequence[str]],
    phoneme_id_map: dict[str, list[int]],
    *,
    end_markers: frozenset[str],
    marker_ends_utterance: bool,
) -> tuple[list[str], str | None]:
    """Join the segments of one sentence into its phonemes and EOS.

    Returns ``(body, eos)``: ``body`` has no BOS and no EOS. ``eos`` is the
    EOS the last text segment's G2P gave when the sentence ends with text,
    ``"$"`` when it ends with ``[[ ]]``, and ``None`` when
    ``marker_ends_utterance`` is set and the last ``[[ ]]`` ends with one of
    ``end_markers`` (that symbol is then the EOS, already in ``body``). With
    ``marker_ends_utterance``, such a marker of a block followed by text is
    dropped, and a block's leading ``^`` is dropped (the frame adds one).

    ``phonemize_text`` is the runtime's G2P for one sentence. Its BOS
    (``^``) is dropped, and its EOS: the last item when it is one of
    ``end_markers``, or the ``eos`` attribute of a
    :class:`~piper_plus.phonemize.multilingual.SentencePhonemes`. A question
    EOS of a text segment in the middle is dropped. A whitespace-only text
    segment adds nothing.

    When the G2P gives prosody (a
    :class:`~piper_plus.phonemize.prosody.ProsodyPhonemes`), ``body`` is one
    too: text phonemes keep their A1/A2/A3 rows and ``[[ ]]`` phonemes get
    none (zeros), as in the Go and C# runtimes.
    """
    body: list[str] = []
    rows: list = []
    has_prosody = False
    eos: str | None = "$"
    # The end marker a [[ ]] block ended with; it ends the utterance only
    # when no text follows (C# InlinePhonemeAssembler drops it otherwise).
    block_marker: str | None = None
    for segment in segments:
        if segment.is_phonemes:
            symbols = resolve_inline_phonemes(segment.text, phoneme_id_map)
            eos = "$"
            block_marker = None
            if marker_ends_utterance:
                # The utterance gets one BOS; a block's own "^" is not repeated.
                if symbols and symbols[0] == "^":
                    symbols = symbols[1:]
                if symbols and symbols[-1] in end_markers:
                    block_marker = symbols[-1]
                    symbols = symbols[:-1]
                    eos = None
            body.extend(symbols)
            rows.extend([None] * len(symbols))
            continue
        if not segment.text.strip():
            continue
        block_marker = None
        phonemes = phonemize_text(segment.text)
        tokens = list(phonemes)
        segment_rows = getattr(phonemes, "prosody", None)
        if segment_rows is None:
            segment_rows = [None] * len(tokens)
        else:
            has_prosody = True
            segment_rows = list(segment_rows)
        if tokens and tokens[0] == "^":
            tokens = tokens[1:]
            segment_rows = segment_rows[1:]
        eos = getattr(phonemes, "eos", "$")
        if tokens and tokens[-1] in end_markers:
            eos = tokens[-1]
            tokens = tokens[:-1]
            segment_rows = segment_rows[:-1]
        body.extend(tokens)
        rows.extend(segment_rows)
    if block_marker is not None:
        body.append(block_marker)
        rows.append(None)
    if has_prosody:
        return ProsodyPhonemes(body, rows), eos
    return body, eos


def merge_split_inline_phonemes(text: str, sentences: list[str]) -> list[str]:
    """Join sentences that the sentence splitter cut inside a ``[[ ]]`` block.

    ``split_sentences`` ends a sentence at ``.``, ``!`` or ``?``, which may
    be inside a block (``[[ o ?! ]]`` becomes ``[[ o ?``, ``!``, ``]]``). A
    block is one unit, so the pieces are joined again with the text between
    them. ``sentences`` must be substrings of ``text`` in order (as
    ``split_sentences`` returns them); otherwise they are returned as is.
    """
    if len(sentences) < 2 or not has_inline_phonemes(text):
        return sentences

    spans: list[tuple[int, int]] = []
    search_from = 0
    for sentence in sentences:
        start = text.find(sentence, search_from)
        if start < 0:
            return sentences
        spans.append((start, start + len(sentence)))
        search_from = start + len(sentence)

    blocks = [(start, end) for start, end, _ in _find_inline_blocks(text)]

    def inside_block(position: int) -> bool:
        return any(start < position < end for start, end in blocks)

    merged_spans: list[tuple[int, int]] = [spans[0]]
    for start, end in spans[1:]:
        previous_start, previous_end = merged_spans[-1]
        if inside_block(previous_end) or inside_block(start):
            merged_spans[-1] = (previous_start, end)
        else:
            merged_spans.append((start, end))
    return [text[start:end] for start, end in merged_spans]
