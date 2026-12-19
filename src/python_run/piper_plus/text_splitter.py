"""Sentence-level text splitter for streaming synthesis.

Mirrors the Rust implementation in
``piper-core/src/streaming.rs::split_sentences`` and the C# implementation in
``PiperPlus.Core/Phonemize/TextSplitter.SplitSentences``. Keep these
implementations in sync — see ``docs/spec/text-splitter-contract.toml`` for
the shared specification (canonical character sets).
"""

from __future__ import annotations


_SENTENCE_TERMINATORS: frozenset[str] = frozenset(
    {
        ".",
        "!",
        "?",
        "。",  # U+3002 Ideographic Full Stop
        "！",  # U+FF01 Fullwidth Exclamation Mark
        "？",  # U+FF1F Fullwidth Question Mark
        "．",  # U+FF0E Fullwidth Full Stop (per text-splitter-contract.toml)
    }
)

_CLOSING_PUNCTUATION: frozenset[str] = frozenset(
    {
        ")",
        "]",
        "}",
        '"',
        "'",
        "」",  # 」
        "』",  # 』
        "）",  # ）
        "］",  # ］
        "】",  # 】
        "｣",  # ｣
        "”",  # ”
        "’",  # ’
        "»",  # »
    }
)

# Issue #831: g2p_en reads these full stops as part of the text around them
# ("3.14" is "three point one four", "e.g." is "for example"), and the
# training data is phonemized without splitting, so they do not end a
# sentence. See [[non_terminating_abbreviations]] in the contract.
_NON_TERMINATING_ABBREVIATIONS: tuple[str, ...] = ("e.g.", "i.e.")
_FULL_STOPS: frozenset[str] = frozenset({".", "．"})


def _is_digit(ch: str) -> bool:
    return "0" <= ch <= "9" or "０" <= ch <= "９"


def _is_ascii_alnum(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


def _ends_sentence(chars: list[str], i: int) -> bool:
    """Whether the terminator ``chars[i]`` ends a sentence."""
    if chars[i] not in _FULL_STOPS:
        return True
    n = len(chars)
    if 0 < i < n - 1 and _is_digit(chars[i - 1]) and _is_digit(chars[i + 1]):
        return False
    for abbr in _NON_TERMINATING_ABBREVIATIONS:
        for j, abbr_ch in enumerate(abbr):
            if abbr_ch != ".":
                continue
            start = i - j
            end = start + len(abbr)
            if start < 0 or end > n:
                continue
            if "".join(chars[start:end]).lower() != abbr:
                continue
            if start == 0 or not _is_ascii_alnum(chars[start - 1]):
                return False
    return True


def _inline_phoneme_block_ends(text: str) -> dict[int, int]:
    """Map the start of each ``[[ ]]`` inline phoneme block to its end.

    A block runs from ``[[`` to the first ``]`` after it when that ``]``
    starts ``]]`` -- the blocks ``piper_plus.inline_phonemes`` reads, as C#
    ``InlinePhonemeParser`` does. A ``[[`` whose first ``]`` is a lone
    ``]``, or that has no ``]`` after it, is text.
    One left-to-right scan, so ``[[`` repeated many times stays linear.
    """
    ends: dict[int, int] = {}
    position = 0
    while True:
        start = text.find("[[", position)
        if start < 0:
            return ends
        close = text.find("]", start + 2)
        if close < 0:
            return ends
        if text.startswith("]]", close):
            ends[start] = close + 2
            position = close + 2
        else:
            # Every ``[[`` before ``close`` would stop at the same lone ``]``.
            position = close + 1


def split_sentences(text: str) -> list[str]:
    """Split text into sentence-sized chunks suitable for streaming synthesis.

    Splits on sentence-ending punctuation while preserving the punctuation at
    the end of each chunk. Handles both Japanese (。！？) and Western (.!?)
    sentence terminators, with the same rules for every language. A run of
    terminators ("...", "?!") and the closing punctuation right after it
    (e.g. ``」 ）``) are consumed as part of the same sentence (Issue #1079).

    A full stop between two digits ("3.14") or inside "e.g." / "i.e." does
    not end a sentence (Issue #831). A ``[[ phonemes ]]`` inline phoneme
    block is never split, even when its phonemes hold ``?`` or ``.``; an
    unclosed ``[[`` is text (Issue #1016).

    Consecutive whitespace between sentences is trimmed. Empty input or
    whitespace-only input returns an empty list.

    Examples
    --------
    >>> split_sentences("Hello. World!")
    ['Hello.', 'World!']
    >>> split_sentences("こんにちは。さようなら。")
    ['こんにちは。', 'さようなら。']
    >>> split_sentences("")
    []
    >>> split_sentences("   ")
    []
    >>> split_sentences("Hi.")
    ['Hi.']
    >>> split_sentences("Pi is 3.14, e.g. here. Next.")
    ['Pi is 3.14, e.g. here.', 'Next.']
    >>> split_sentences("こんにちは。[[ k a ? ]] です。")
    ['こんにちは。', '[[ k a ? ]] です。']
    >>> split_sentences("Wait... what?! 「本当？！」次。")
    ['Wait...', 'what?!', '「本当？！」', '次。']
    """
    if not text:
        return []

    sentences: list[str] = []
    current: list[str] = []

    chars = list(text)
    n = len(chars)
    block_ends = _inline_phoneme_block_ends(text) if "[[" in text else {}
    i = 0

    while i < n:
        block_end = block_ends.get(i)
        if block_end is not None:
            # Issue #1016: nothing inside [[ ]] ends a sentence.
            current.extend(chars[i:block_end])
            i = block_end
            continue

        ch = chars[i]
        current.append(ch)
        i += 1

        if ch in _SENTENCE_TERMINATORS and _ends_sentence(chars, i - 1):
            # Issue #1079: the terminators right after this one ("...",
            # "?!", "！？") and then the closing punctuation after that run
            # are one boundary, so no chunk is made of terminators alone.
            # A full stop that follows a terminator has neither a digit nor
            # a letter before it, so it always ends a sentence.
            while i < n and chars[i] in _SENTENCE_TERMINATORS:
                current.append(chars[i])
                i += 1
            while i < n and chars[i] in _CLOSING_PUNCTUATION:
                current.append(chars[i])
                i += 1

            trimmed = "".join(current).strip()
            if trimmed:
                sentences.append(trimmed)
            current.clear()

            while i < n and chars[i].isspace():
                i += 1

    trimmed = "".join(current).strip()
    if trimmed:
        sentences.append(trimmed)

    return sentences
