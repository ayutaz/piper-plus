"""SSML (Speech Synthesis Markup Language) basic tag parser.

Supports a subset of SSML W3C spec:
- <speak> root element
- <break time="500ms"/> or <break time="1s"/> for silence
- <break strength="medium"/> for predefined silence durations
- <prosody rate="slow">text</prosody> for speech rate control

Unknown tags are gracefully degraded by extracting their text content.
XML syntax errors cause a fallback to plain-text processing.
"""

from __future__ import annotations

import logging
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from enum import Enum

_LOGGER = logging.getLogger(__name__)

# Limit SSML input size to mitigate XML parsing DoS (e.g. billion laughs).
# Counted in Unicode code points (``len`` of a ``str``), not in UTF-8 bytes
# or UTF-16 units, so every runtime accepts the same inputs (#1080).
_MAX_SSML_SIZE = 100_000

# One <break> lasts at most this long; a longer one is clamped (#1080).
MAX_BREAK_MS = 60_000

# A <prosody rate> length_scale above this is clamped; a non-positive or
# non-finite one becomes the default 1.0 (#1080).
MAX_RATE = 5.0

# Unicode White_Space (25 code points). Leading characters of this set are
# skipped before ``<speak`` in SSML detection and in the SSML envelope check,
# and attribute values are trimmed of them. Python's ``str.isspace`` also
# accepts U+001C..U+001F and JavaScript's ``\s`` accepts U+FEFF, so every
# runtime spells the set out instead of using its own whitespace class.
UNICODE_WHITE_SPACE = (
    "\t\n\v\f\r \x85\xa0\u1680"
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000"
)

# Strict decimal number: optional sign, ASCII digits, optional fraction.
# No exponent, no "inf" / "nan", no "_" separators, no full-width digits and
# no inner whitespace. ``float()`` alone accepts all of those, and
# JavaScript's ``parseFloat`` reads "5O0" as 5 (#1080).
_RE_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")

__all__ = [
    "MAX_BREAK_MS",
    "MAX_RATE",
    "UNICODE_WHITE_SPACE",
    "BreakStrength",
    "SSMLParser",
    "SSMLSegment",
    "is_ssml_envelope",
]


def _parse_number(text: str) -> float | None:
    """Parse a strict decimal number, or return ``None``."""
    if not _RE_NUMBER.fullmatch(text):
        return None
    # A grammar-valid string with hundreds of digits overflows to inf.
    return float(text)


def is_ssml_envelope(text: str) -> bool:
    """Return True if *text* is handed on as one SSML unit.

    Sentence splitters treat the whole input as one SSML document when,
    after skipping leading Unicode White_Space, it starts with the lowercase
    ``<speak`` followed by Unicode White_Space, ``>`` or ``/`` (#1080).
    ``<speaker>`` and a bare ``<speak`` are plain text. This differs from
    :meth:`SSMLParser.is_ssml` only in accepting ``/`` (``<speak/>``), which
    the parser does not read as SSML; the short-text strategy uses
    :meth:`SSMLParser.is_ssml` (#1092).
    """
    rest = text.lstrip(UNICODE_WHITE_SPACE)
    if not rest.startswith("<speak"):
        return False
    after = rest[len("<speak") : len("<speak") + 1]
    return after != "" and (after in UNICODE_WHITE_SPACE or after in ">/")


class BreakStrength(Enum):
    """Predefined break strength levels per W3C SSML spec."""

    NONE = "none"  # 0ms
    X_WEAK = "x-weak"  # 100ms
    WEAK = "weak"  # 200ms
    MEDIUM = "medium"  # 400ms
    STRONG = "strong"  # 700ms
    X_STRONG = "x-strong"  # 1000ms


@dataclass
class SSMLSegment:
    """A segment produced by SSML parsing.

    Attributes
    ----------
    text : str
        Text to phonemize. Empty string indicates a silence-only segment.
    break_ms : int
        Silence duration in milliseconds to insert after this segment.
    rate : float
        Speech rate multiplier. Maps to ``length_scale`` at synthesis time.
        Values > 1.0 mean slower speech; values < 1.0 mean faster speech.
    """

    text: str
    break_ms: int = 0
    rate: float = 1.0


def _strip_tags(text: str) -> str:
    """Remove every match of ``<[^>]*>`` (docs/spec/ssml-contract.toml [fallback]).

    The same result as ``re.sub(r"<[^>]*>", "", text)`` in linear time: the
    regex retries at every ``<`` that has no ``>`` after it, which is quadratic
    on a run of ``<`` (CodeQL py/polynomial-redos). A ``<`` with no ``>`` after
    it is not a match and stays, and so does everything after it.
    """
    out: list[str] = []
    i = 0
    while True:
        lt = text.find("<", i)
        if lt < 0:
            out.append(text[i:])
            break
        gt = text.find(">", lt + 1)
        if gt < 0:
            out.append(text[i:])
            break
        out.append(text[i:lt])
        i = gt + 1
    return "".join(out)


class SSMLParser:
    """Parser for a basic subset of SSML tags.

    Class-level constants map symbolic names to concrete durations/rates.
    All methods are static so the parser carries no mutable state.
    """

    BREAK_STRENGTH_MS: dict[str, int] = {
        "none": 0,
        "x-weak": 100,
        "weak": 200,
        "medium": 400,
        "strong": 700,
        "x-strong": 1000,
    }

    RATE_NAMES: dict[str, float] = {
        "x-slow": 1.5,
        "slow": 1.25,
        "medium": 1.0,
        "fast": 0.8,
        "x-fast": 0.6,
    }

    # Regex for detecting SSML: leading Unicode White_Space, then ``<speak``
    # followed by Unicode White_Space or ``>``. The set is spelled out so
    # every runtime matches the same characters (``\s`` differs per language).
    _RE_SSML = re.compile(
        r"^[\t\n\v\f\r \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]*"
        r"<speak[\t\n\v\f\r \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000>]",
        re.DOTALL,
    )

    @staticmethod
    def is_ssml(text: str) -> bool:
        """Return True if *text* looks like an SSML document.

        Detection is based on the presence of a ``<speak`` opening tag
        near the start of the string.
        """
        return bool(SSMLParser._RE_SSML.search(text))

    @staticmethod
    def parse(ssml_text: str) -> list[SSMLSegment]:
        """Parse an SSML string into a list of :class:`SSMLSegment`.

        If *ssml_text* is not valid XML the entire string is returned as
        a single plain-text segment (graceful fallback).

        Parameters
        ----------
        ssml_text : str
            SSML markup or plain text.

        Returns
        -------
        list[SSMLSegment]
            Ordered segments ready for phonemization.
        """
        if not SSMLParser.is_ssml(ssml_text):
            # Plain text -- return as a single segment.
            return [SSMLSegment(text=ssml_text)]

        if len(ssml_text) > _MAX_SSML_SIZE:
            raise ValueError(
                f"SSML input too large: {len(ssml_text)} code points "
                f"(max: {_MAX_SSML_SIZE})"
            )

        try:
            # Leading U+3000 / U+00A0 / U+0085 etc. pass detection but are
            # not XML whitespace, so they are removed before XML parsing.
            # No DTD can reach the parser: detection requires ``<speak`` first,
            # so a DOCTYPE (and with it any entity declaration) can only sit
            # inside the root, where expat rejects it. Entity expansion is
            # therefore impossible (tests/test_ssml_attacks.py
            # TestBillionLaughsBounded).
            root = ET.fromstring(ssml_text.lstrip(UNICODE_WHITE_SPACE))  # noqa: S314
        except ET.ParseError:
            _LOGGER.warning(
                "SSML parse error; falling back to plain text: %s",
                ssml_text[:120],
            )
            # Strip the <speak> wrapper heuristically so the user still
            # gets audio output instead of silence.
            stripped = _strip_tags(ssml_text).strip(UNICODE_WHITE_SPACE)
            return [SSMLSegment(text=stripped if stripped else ssml_text)]

        segments: list[SSMLSegment] = []
        SSMLParser._walk(root, rate=1.0, segments=segments)

        # Merge empty-text segments that have no break into neighbours
        merged = SSMLParser._merge(segments)
        return merged if merged else [SSMLSegment(text="")]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _walk(
        element: ET.Element,
        rate: float,
        segments: list[SSMLSegment],
    ) -> None:
        """Recursively walk the element tree and populate *segments*."""
        tag = SSMLParser._local_tag(element.tag)

        if tag == "break":
            break_ms = SSMLParser._resolve_break(element)
            segments.append(SSMLSegment(text="", break_ms=break_ms, rate=rate))
            # NOTE: tail text (the text after this element's closing tag)
            # is intentionally NOT emitted here. The parent's loop already
            # appends ``child.tail`` after this call returns. Emitting it
            # in both places caused duplicate segments (Issue: break tail
            # double-emit). For top-level <speak> there is no parent, but
            # ElementTree never sets ``tail`` on the root element, so this
            # is safe.
            return

        # Determine rate for this scope
        if tag == "prosody":
            rate_attr = element.get("rate")
            if rate_attr is not None:
                rate = SSMLParser._parse_rate(rate_attr)

        # element.text is the text before the first child
        text = (element.text or "").strip(UNICODE_WHITE_SPACE)
        if text:
            segments.append(SSMLSegment(text=text, rate=rate))

        # Recurse into children
        for child in element:
            SSMLParser._walk(child, rate=rate, segments=segments)
            # tail text after each child element
            tail = (child.tail or "").strip(UNICODE_WHITE_SPACE)
            if tail:
                # The tail inherits the *parent's* rate, not the child's.
                segments.append(SSMLSegment(text=tail, rate=rate))

    @staticmethod
    def _resolve_break(element: ET.Element) -> int:
        """Compute break duration in ms from a ``<break>`` element."""
        time_attr = element.get("time")
        if time_attr is not None:
            return SSMLParser._parse_break_time(time_attr)

        strength_attr = element.get("strength")
        if strength_attr is not None:
            return SSMLParser.BREAK_STRENGTH_MS.get(
                strength_attr.strip(UNICODE_WHITE_SPACE).lower(), 400
            )

        # Default break with no attributes -> medium
        return SSMLParser.BREAK_STRENGTH_MS["medium"]

    @staticmethod
    def _parse_break_time(time_str: str) -> int:
        """Convert ``'500ms'`` or ``'1s'`` to milliseconds.

        The value is trimmed of Unicode White_Space; the ``ms`` / ``s``
        suffix is case-insensitive; a bare number is milliseconds. The
        number must be a strict decimal (see ``_RE_NUMBER``). The result is
        truncated toward zero and clamped to ``[0, MAX_BREAK_MS]``.
        Unparseable values (including ``""``) give 0.
        """
        text = time_str.strip(UNICODE_WHITE_SPACE).lower()
        if text.endswith("ms"):
            number, scale = text[:-2], 1.0
        elif text.endswith("s"):
            number, scale = text[:-1], 1000.0
        else:
            number, scale = text, 1.0
        value = _parse_number(number)
        if value is None:
            if text:
                _LOGGER.warning("Invalid break time: %s", time_str)
            return 0
        ms = value * scale
        if ms >= MAX_BREAK_MS:
            return MAX_BREAK_MS
        if ms <= 0:
            return 0
        return int(ms)

    @staticmethod
    def _parse_rate(rate_str: str) -> float:
        """Convert a rate specification to a float multiplier.

        Accepted formats:
        - Named: ``'slow'``, ``'fast'``, etc. (case-insensitive)
        - Percentage: ``'120%'`` (120% speaking rate -> length_scale 0.833)
        - Bare number: used as the length_scale directly

        The returned value is the *length_scale* multiplier: > 1.0 is
        slower, < 1.0 is faster. Numbers must be strict decimals. A result
        above ``MAX_RATE`` is clamped to it; a non-positive, non-finite or
        unparseable one gives the default 1.0.
        """
        text = rate_str.strip(UNICODE_WHITE_SPACE).lower()

        # Named rate
        if text in SSMLParser.RATE_NAMES:
            return SSMLParser.RATE_NAMES[text]

        if text.endswith("%"):
            pct = _parse_number(text[:-1])
            if pct is None or not pct > 0:
                _LOGGER.warning("Invalid rate percentage: %s", rate_str)
                return 1.0
            # 120% speaking rate means faster -> length_scale = 100/120
            value = 100.0 / pct
        else:
            parsed = _parse_number(text)
            if parsed is None:
                _LOGGER.warning("Unrecognized rate: %s", rate_str)
                return 1.0
            value = parsed

        if not math.isfinite(value) or value <= 0:
            _LOGGER.warning("Invalid rate value: %s", rate_str)
            return 1.0
        return min(value, MAX_RATE)

    @staticmethod
    def _local_tag(tag: str) -> str:
        """Strip XML namespace prefix if present."""
        if "}" in tag:
            return tag.split("}", 1)[1]
        return tag

    @staticmethod
    def _merge(segments: list[SSMLSegment]) -> list[SSMLSegment]:
        """Remove empty-text segments with zero break (no-ops)."""
        return [
            s for s in segments if s.text.strip(UNICODE_WHITE_SPACE) or s.break_ms > 0
        ]
