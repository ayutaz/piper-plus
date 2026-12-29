"""Phoneme timing extraction from ONNX model duration output.

VITS models optionally output a ``durations`` tensor [1, phoneme_length]
containing the number of frames (hop_length-sized) each phoneme occupies.
This module converts frame counts to millisecond timestamps.

The calculation logic matches the Rust (``timing.rs``) and Go
(``timing.go``) implementations exactly.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass


logger = logging.getLogger(__name__)

DEFAULT_HOP_LENGTH: int = 256

# PAD / BOS / EOS. The cursor walk advances over these but emits no timing
# entry for them (contract: [calculation.special_ids]). Declared here rather
# than in voice.py so the id set sits in the same module as the walk, as it
# does in timing.rs / timing.go / timing.js.
SPECIAL_PHONEME_IDS: frozenset[int] = frozenset({0, 1, 2})


@dataclass
class PhonemeTimingInfo:
    """Timing information for a single phoneme.

    Attributes
    ----------
    phoneme : str
        Phoneme token string. May be a regular character (e.g. ``'a'``, ``'k'``),
        a multi-char name (e.g. ``'ch'``, ``'N_m'``), or a PUA fallback
        (e.g. ``'U+E019'``) when no explicit mapping is provided.
    start_ms : float
        Start time in milliseconds from the beginning of the utterance.
    end_ms : float
        End time in milliseconds from the beginning of the utterance.
        Always equals the next phoneme's ``start_ms`` (continuous boundaries).
    duration_ms : float
        Duration of this phoneme in milliseconds (= ``end_ms - start_ms``).
        Non-negative; negative input frames are clamped to zero.
    """

    phoneme: str
    start_ms: float
    end_ms: float
    duration_ms: float


@dataclass
class TimingResult:
    """Complete timing result for a synthesized utterance.

    Attributes
    ----------
    phonemes : list[PhonemeTimingInfo]
        Phoneme-by-phoneme timing entries in synthesis order.
    total_duration_ms : float
        Total utterance duration in milliseconds. Equals the last phoneme's
        ``end_ms`` (or 0.0 for empty input).
    sample_rate : int
        Audio sample rate in Hz (e.g. 22050). Inherited from the model config.
    """

    phonemes: list[PhonemeTimingInfo]
    total_duration_ms: float
    sample_rate: int


def durations_to_timing(
    durations: Sequence[float],
    phoneme_tokens: Sequence[str],
    sample_rate: int,
    hop_length: int = DEFAULT_HOP_LENGTH,
) -> TimingResult:
    """Convert duration tensor output to timing information.

    Parameters
    ----------
    durations:
        Duration values (frame counts) from the ONNX output tensor.
    phoneme_tokens:
        Corresponding phoneme token strings (same length as *durations*).
    sample_rate:
        Audio sample rate (e.g. 22050).
    hop_length:
        STFT hop length (typically 256 for VITS).

    Returns
    -------
    TimingResult
        Timing result with start/end timestamps for each phoneme.

    Raises
    ------
    ValueError
        If inputs are invalid (length mismatch, non-positive rate/hop).

    Examples
    --------
    Using a contrived ``hop_length`` / ``sample_rate`` pair that produces a
    clean 10 ms per frame (240 / 24000 * 1000 = 10.0) keeps the doctest
    free of floating-point noise:

    >>> result = durations_to_timing([2.0, 3.0], ["a", "b"], 24000, 240)
    >>> result.total_duration_ms
    50.0
    >>> result.phonemes[0].start_ms, result.phonemes[0].end_ms
    (0.0, 20.0)
    >>> result.phonemes[1].duration_ms
    30.0
    >>> empty = durations_to_timing([], [], 24000, 240)
    >>> empty.total_duration_ms
    0.0
    """
    if len(durations) != len(phoneme_tokens):
        raise ValueError(
            f"length mismatch: durations has {len(durations)} elements "
            f"but phoneme_tokens has {len(phoneme_tokens)}"
        )
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if hop_length <= 0:
        raise ValueError(f"hop_length must be positive, got {hop_length}")

    frame_time_ms = (hop_length / sample_rate) * 1000.0

    phonemes: list[PhonemeTimingInfo] = []
    cursor_ms: float = 0.0

    for i, (dur, token) in enumerate(zip(durations, phoneme_tokens, strict=False)):
        if dur < 0:
            logger.warning(
                "negative phoneme duration clamped to 0: "
                "index=%d, phoneme=%r, value=%s",
                i,
                token,
                dur,
            )
        # Clamp first, then quantise: ``math.ceil(-2.0)`` is ``-2``, so
        # quantising a negative before clamping would let the cursor run
        # backwards. See the contract's
        # ``[calculation.negative_handling] order = "clamp_then_ceil"``.
        dur_frames = math.ceil(max(dur, 0.0))
        duration_ms = dur_frames * frame_time_ms
        start_ms = cursor_ms
        end_ms = cursor_ms + duration_ms

        phonemes.append(
            PhonemeTimingInfo(
                phoneme=token,
                start_ms=start_ms,
                end_ms=end_ms,
                duration_ms=duration_ms,
            )
        )

        cursor_ms = end_ms

    return TimingResult(
        phonemes=phonemes,
        total_duration_ms=cursor_ms,
        sample_rate=sample_rate,
    )


def timing_to_json(result: TimingResult) -> str:
    """Serialize a timing result to pretty-printed JSON."""
    return json.dumps(asdict(result), indent=2, ensure_ascii=False)


def timing_to_json_compact(result: TimingResult) -> str:
    """Serialize a timing result to compact (single-line) JSON."""
    return json.dumps(asdict(result), ensure_ascii=False)


def timing_to_tsv(result: TimingResult) -> str:
    """Serialize a timing result to TSV with a header line.

    Format matches the Rust and Go implementations::

        start_ms\\tend_ms\\tduration_ms\\tphoneme
        0.000\\t11.610\\t11.610\\ta
    """
    lines: list[str] = ["start_ms\tend_ms\tduration_ms\tphoneme\n"]
    for p in result.phonemes:
        # Escape tab and newline characters to preserve TSV format.
        escaped = p.phoneme.replace("\t", "\\t").replace("\n", "\\n")
        lines.append(
            f"{p.start_ms:.3f}\t{p.end_ms:.3f}\t{p.duration_ms:.3f}\t{escaped}\n"
        )
    return "".join(lines)


def timing_to_srt(result: TimingResult) -> str:
    """Serialize a timing result to SRT subtitle format.

    Matches the Rust implementation (``TimingResult::to_srt``).
    """
    parts: list[str] = []
    for i, p in enumerate(result.phonemes, 1):
        start = _format_srt_timestamp(p.start_ms)
        end = _format_srt_timestamp(p.end_ms)
        parts.append(f"{i}\n{start} --> {end}\n{p.phoneme}\n\n")
    return "".join(parts)


def _format_srt_timestamp(ms: float) -> str:
    """Format milliseconds as SRT timestamp: ``HH:MM:SS,mmm``.

    Rounding is half-away-from-zero per
    ``docs/spec/phoneme-timing-contract.toml`` ``[output_formats.srt].rounding``.

    The builtin ``round`` is deliberately NOT used: it rounds half to even, so
    this function used to emit a timestamp 1 ms earlier than the Rust, Go, C++
    and JS runtimes on every ``.5`` boundary (issue #681), and the example
    below pinned that wrong value as expected output.

    ``math.floor(ms + 0.5)`` is NOT used either, even though it looks like the
    obvious replacement: adding 0.5 can round up in binary64 and produce a
    different answer than a true round(). ``ms = 0.49999999999999994`` (the
    largest double below 0.5) sums to exactly ``1.0``, so ``floor(ms + 0.5)``
    yields 1 while Rust ``f64::round``, Go ``math.Round`` and JS ``Math.round``
    all yield 0. This is the counterexample ECMA-262 cites for
    ``Math.round``. The comparison below is done on the fractional part
    instead, which has no such error.

    Examples
    --------
    >>> _format_srt_timestamp(0)
    '00:00:00,000'
    >>> _format_srt_timestamp(1234.5)
    '00:00:01,235'
    >>> _format_srt_timestamp(3_661_500)
    '01:01:01,500'
    """
    # Clamp like Go / C# / C++ do before splitting. Negative input cannot come
    # from durations_to_timing (it clamps frames to 0) but the helper is
    # reachable with caller-built entries.
    ms = max(ms, 0.0)
    whole = math.floor(ms)
    total_ms = whole + (1 if ms - whole >= 0.5 else 0)
    millis = total_ms % 1000
    total_secs = total_ms // 1000
    secs = total_secs % 60
    total_mins = total_secs // 60
    mins = total_mins % 60
    hours = total_mins // 60
    return f"{hours:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def build_phoneme_id_reverse_map(
    phoneme_id_map: dict[str, list[int]],
    pua_to_multi_char: dict[str, str] | None = None,
    phoneme_id_aliases: Mapping[str, str] | None = None,
) -> dict[int, str]:
    """Build a reverse map from phoneme ID to display name.

    Parameters
    ----------
    phoneme_id_map:
        Mapping from config.json: ``{"a": [5], ...}``.  Each key is a
        phoneme character and the value is a list of integer IDs assigned
        to that phoneme.
    pua_to_multi_char:
        Optional mapping from PUA single characters to human-readable
        multi-character names (e.g. ``{"\\uE019": "N_m"}``).
    phoneme_id_aliases:
        config.json's ``phoneme_id_aliases`` (alias key -> canonical key).
        Alias keys are skipped, so an id shows its canonical key
        (docs/spec/phoneme-alias-contract.toml ``[reverse_map]``): the
        alias ``" "`` of ``#`` and ``!`` of ``_`` sort before them.

    Returns
    -------
    dict[int, str]
        Mapping from phoneme ID to display name.  PUA characters
        (U+E000..U+F8FF) without an explicit mapping are rendered as
        ``U+XXXX``.

    Examples
    --------
    >>> build_phoneme_id_reverse_map({"a": [5], "b": [6, 7]})
    {5: 'a', 6: 'b', 7: 'b'}
    >>> build_phoneme_id_reverse_map({"z": [9], "a": [9]})  # sorted, not insertion
    {9: 'a'}
    >>> build_phoneme_id_reverse_map({"\\ue019": [42]})
    {42: 'U+E019'}
    >>> build_phoneme_id_reverse_map({"\\ue019": [42]}, {"\\ue019": "N_m"})
    {42: 'N_m'}
    >>> build_phoneme_id_reverse_map({"#": [7], " ": [7]}, None, {" ": "#"})
    {7: '#'}
    """
    if pua_to_multi_char is None:
        pua_to_multi_char = {}

    reverse_map: dict[int, str] = {}

    # Keys are SORTED, not taken in insertion order, so that "first" in
    # first-wins means the same thing in all six runtimes
    # (contract [reverse_map.collision_resolution] key_order, issue #698).
    # Python str comparison is by code point, which agrees with the UTF-8 byte
    # order Rust/Go sort by and the UTF-16 ordinal order JS/C# sort by for
    # every key that can occur (ASCII .. PUA, all inside the BMP).
    aliases = phoneme_id_aliases or {}
    for char, ids in sorted(phoneme_id_map.items()):
        if char in aliases:
            continue
        # Determine the display name for this character.
        if char in pua_to_multi_char:
            display = pua_to_multi_char[char]
        elif len(char) == 1 and 0xE000 <= ord(char) <= 0xF8FF:
            display = f"U+{ord(char):04X}"
        else:
            display = char

        for phoneme_id in ids:
            # First-wins semantics: preserve the first mapping seen for an ID.
            # "First" is defined by the sorted key order above.
            if phoneme_id not in reverse_map:
                reverse_map[phoneme_id] = display

    return reverse_map
