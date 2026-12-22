"""SSML integration for the piper-plus runtime phonemization pipeline.

Provides :func:`process_ssml` which detects SSML input, splits it into
segments, and returns typed segments that the synthesis caller can
iterate over.

The canonical SSML parser lives in ``piper_plus_g2p.ssml``.  When that
package is available it is used directly.  Otherwise a lightweight
fallback is bundled here so that the runtime stays self-contained.

Usage at synthesis time::

    from piper_plus.phonemize.ssml import process_ssml, SynthesisSegment

    segments = process_ssml(text)
    for seg in segments:
        if seg.phoneme_text:
            phoneme_ids = phonemize_and_encode(seg.phoneme_text)
            audio = synthesize(phoneme_ids, length_scale=seg.length_scale)
            # ... write audio ...
        if seg.silence_samples > 0:
            # ... append zero samples ...
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass

import defusedxml.ElementTree as DefusedET
from defusedxml.common import DefusedXmlException


_LOGGER = logging.getLogger(__name__)

# An SSML input longer than this many Unicode code points (``len`` of a
# ``str``) is rejected; plain text is not checked (#1080). Before #1080 the
# runtime counted UTF-8 bytes.
_MAX_SSML_SIZE = 100_000


class SSMLInputError(ValueError):
    """A user-visible SSML input error that HTTP callers can map to 400."""

    def __init__(self, message: str):
        super().__init__(message)
        # HTTP handlers use this explicit input-error field instead of
        # serializing the exception object, which CodeQL treats as a possible
        # stack-trace exposure.
        self.public_message = message


def _strip_ssml_tags(text: str) -> str:
    """Remove tag-like spans with a linear scan for malformed-XML fallback."""
    visible: list[str] = []
    offset = 0
    while offset < len(text):
        opener = text.find("<", offset)
        if opener < 0:
            visible.append(text[offset:])
            break
        visible.append(text[offset:opener])
        closer = text.find(">", opener + 1)
        if closer < 0:
            visible.append(text[opener:])
            break
        offset = closer + 1
    return "".join(visible)


# Try importing the canonical parser from the G2P package.  If it is not
# installed (the runtime package does not list it as a hard dependency), or it
# is a release from before #1080 that lacks the names below, fall back to a
# minimal re-implementation of the same rules (docs/spec/ssml-contract.toml)
# without adding a new requirement.
try:
    from piper_plus_g2p.ssml import (  # noqa: F401
        MAX_BREAK_MS,
        MAX_RATE,
        UNICODE_WHITE_SPACE,
        SSMLParser,
        SSMLSegment,
        is_ssml_envelope,
    )
except ImportError:
    from dataclasses import dataclass as _dataclass

    # One <break> lasts at most this long; a longer one is clamped.
    MAX_BREAK_MS = 60_000  # type: ignore[misc]
    # A <prosody rate> length_scale above this is clamped.
    MAX_RATE = 5.0  # type: ignore[misc]
    # Unicode White_Space (25 code points). Python's str.isspace / strip also
    # accept U+001C..U+001F, so the set is spelled out.
    UNICODE_WHITE_SPACE = (  # type: ignore[misc]
        "\t\n\v\f\r \x85\xa0\u1680"
        "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
        "\u2028\u2029\u202f\u205f\u3000"
    )
    # Strict decimal number, matched in full: no exponent, inf / nan, "_",
    # full-width digits or inner whitespace (``float()`` accepts all of them).
    _RE_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")

    def _parse_number(text: str) -> float | None:
        """Parse a strict decimal number, or return ``None``."""
        if not _RE_NUMBER.fullmatch(text):
            return None
        # A grammar-valid string with hundreds of digits overflows to inf.
        return float(text)

    def is_ssml_envelope(text: str) -> bool:  # type: ignore[misc]
        """Return True if *text* is handed on as one SSML unit (#1080).

        Sentence splitters keep the whole input as one SSML document when,
        after skipping leading Unicode White_Space, it starts with the
        lowercase ``<speak`` followed by White_Space, ``>`` or ``/``.
        ``<speaker>`` and a bare ``<speak`` are plain text. The short-text
        strategy uses :meth:`SSMLParser.is_ssml` instead.
        """
        rest = text.lstrip(UNICODE_WHITE_SPACE)
        if not rest.startswith("<speak"):
            return False
        after = rest[len("<speak") : len("<speak") + 1]
        return after != "" and (after in UNICODE_WHITE_SPACE or after in ">/")

    @_dataclass
    class SSMLSegment:  # type: ignore[no-redef]
        text: str
        break_ms: int = 0
        rate: float = 1.0

    class SSMLParser:  # type: ignore[no-redef]
        BREAK_STRENGTH_MS = {
            "none": 0,
            "x-weak": 100,
            "weak": 200,
            "medium": 400,
            "strong": 700,
            "x-strong": 1000,
        }
        RATE_NAMES = {
            "x-slow": 1.5,
            "slow": 1.25,
            "medium": 1.0,
            "fast": 0.8,
            "x-fast": 0.6,
        }
        _RE_SSML = re.compile(
            r"^[\t\n\v\f\r \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]*"
            r"<speak[\t\n\v\f\r \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000>]",
            re.DOTALL,
        )

        @staticmethod
        def is_ssml(text: str) -> bool:
            return bool(SSMLParser._RE_SSML.search(text))

        @staticmethod
        def parse(ssml_text: str) -> list:
            if not SSMLParser.is_ssml(ssml_text):
                return [SSMLSegment(text=ssml_text)]
            if len(ssml_text) > _MAX_SSML_SIZE:
                raise SSMLInputError(
                    f"SSML input too large: {len(ssml_text)} code points "
                    f"(max: {_MAX_SSML_SIZE})"
                )
            try:
                # Leading U+3000 / U+00A0 / U+0085 etc. pass detection but
                # are not XML whitespace.
                root = DefusedET.fromstring(
                    ssml_text.lstrip(UNICODE_WHITE_SPACE),
                    forbid_dtd=True,
                    forbid_entities=True,
                    forbid_external=True,
                )
            except DefusedET.ParseError:
                stripped = _strip_ssml_tags(ssml_text).strip(UNICODE_WHITE_SPACE)
                return [SSMLSegment(text=stripped if stripped else ssml_text)]
            segments: list = []
            SSMLParser._walk(root, 1.0, segments)
            merged = [
                s
                for s in segments
                if s.text.strip(UNICODE_WHITE_SPACE) or s.break_ms > 0
            ]
            return merged if merged else [SSMLSegment(text="")]

        @staticmethod
        def _walk(element, rate, segments):
            tag = element.tag.split("}", 1)[-1] if "}" in element.tag else element.tag
            if tag == "break":
                bms = SSMLParser._resolve_break(element)
                segments.append(SSMLSegment(text="", break_ms=bms, rate=rate))
                # tail emitted by parent loop (avoid double-emit; mirrors
                # piper_plus_g2p.ssml fix)
                return
            if tag == "prosody":
                ra = element.get("rate")
                if ra is not None:
                    rate = SSMLParser._parse_rate(ra)
            # Trim Unicode White_Space only (str.strip also removes
            # U+001C..U+001F, which are kept).
            text = (element.text or "").strip(UNICODE_WHITE_SPACE)
            if text:
                segments.append(SSMLSegment(text=text, rate=rate))
            for child in element:
                SSMLParser._walk(child, rate, segments)
                tail = (child.tail or "").strip(UNICODE_WHITE_SPACE)
                if tail:
                    segments.append(SSMLSegment(text=tail, rate=rate))

        @staticmethod
        def _resolve_break(element):
            t = element.get("time")
            if t is not None:
                return SSMLParser._parse_break_time(t)
            s = element.get("strength")
            if s is not None:
                return SSMLParser.BREAK_STRENGTH_MS.get(
                    s.strip(UNICODE_WHITE_SPACE).lower(), 400
                )
            return 400

        @staticmethod
        def _parse_break_time(time_str):
            text = time_str.strip(UNICODE_WHITE_SPACE).lower()
            if text.endswith("ms"):
                number, scale = text[:-2], 1.0
            elif text.endswith("s"):
                number, scale = text[:-1], 1000.0
            else:
                number, scale = text, 1.0
            value = _parse_number(number)
            if value is None:
                return 0
            ms = value * scale
            if ms >= MAX_BREAK_MS:
                return MAX_BREAK_MS
            if ms <= 0:
                return 0
            return int(ms)

        @staticmethod
        def _parse_rate(rate_str):
            text = rate_str.strip(UNICODE_WHITE_SPACE).lower()
            if text in SSMLParser.RATE_NAMES:
                return SSMLParser.RATE_NAMES[text]
            if text.endswith("%"):
                pct = _parse_number(text[:-1])
                if pct is None or not pct > 0:
                    return 1.0
                value = 100.0 / pct
            else:
                parsed = _parse_number(text)
                if parsed is None:
                    return 1.0
                value = parsed
            if not math.isfinite(value) or value <= 0:
                return 1.0
            return min(value, MAX_RATE)


__all__ = [
    "SSMLInputError",
    "SSMLParser",
    "SynthesisSegment",
    "is_ssml_envelope",
    "process_ssml",
]


@dataclass
class SynthesisSegment:
    """A segment ready for the synthesis pipeline.

    Attributes
    ----------
    phoneme_text : str
        Text to be phonemized. Empty string means silence-only.
    length_scale : float
        Duration multiplier passed to the VITS decoder.
        Derived from ``SSMLSegment.rate``.
    silence_ms : int
        Silence to insert after this segment's audio, in milliseconds.
    """

    phoneme_text: str
    length_scale: float = 1.0
    silence_ms: int = 0

    @property
    def silence_samples(self) -> int:
        """Number of zero samples at 22050 Hz for the requested silence."""
        return int(self.silence_ms * 22.05)


def process_ssml(text: str) -> list[SynthesisSegment]:
    """Convert input text (plain or SSML) into synthesis segments.

    Parameters
    ----------
    text : str
        Raw text or SSML markup.

    Returns
    -------
    list[SynthesisSegment]
        Segments suitable for sequential synthesis.  Each segment carries
        the text to phonemize, a ``length_scale`` derived from SSML
        ``<prosody rate>``, and a post-segment silence duration.
    """
    if not SSMLParser.is_ssml(text):
        return [SynthesisSegment(phoneme_text=text)]

    if len(text) > _MAX_SSML_SIZE:
        raise SSMLInputError(
            f"SSML input too large: {len(text)} code points (max: {_MAX_SSML_SIZE})"
        )
    try:
        text.encode("utf-8")
    except UnicodeError as exc:
        raise SSMLInputError("SSML input is not valid UTF-8 text") from exc

    try:
        # Leading U+3000 / U+00A0 / U+0085 etc. pass detection but are not
        # XML whitespace, so they are removed before XML parsing.
        root = DefusedET.fromstring(
            text.lstrip(UNICODE_WHITE_SPACE),
            forbid_dtd=True,
            forbid_entities=True,
            forbid_external=True,
        )
        parsed: list[SSMLSegment] = []
        SSMLParser._walk(root, 1.0, parsed)
    except RecursionError as exc:
        raise SSMLInputError("SSML nesting is too deep") from exc
    except DefusedXmlException as exc:
        raise SSMLInputError("SSML contains forbidden XML constructs") from exc
    except (DefusedET.ParseError, ValueError, OverflowError):
        # Preserve malformed-XML behavior without a backtracking regex.
        visible = _strip_ssml_tags(text).strip(UNICODE_WHITE_SPACE)
        ssml_segments = [SSMLSegment(text=visible if visible else text)]
    else:
        ssml_segments = [
            segment
            for segment in parsed
            if segment.text.strip(UNICODE_WHITE_SPACE) or segment.break_ms > 0
        ]

    result: list[SynthesisSegment] = []
    for seg in ssml_segments:
        result.append(
            SynthesisSegment(
                phoneme_text=seg.text,
                length_scale=_finite_positive_rate(seg.rate),
                # Each <break> is clamped to MAX_BREAK_MS; the total is not
                # limited (#1080).
                silence_ms=min(
                    _finite_nonnegative_break_ms(seg.break_ms), MAX_BREAK_MS
                ),
            )
        )

    # Keep the parser contract's empty-result replacement. The synthesis
    # caller recognizes this empty text segment and emits no phoneme noise.
    return result or [SynthesisSegment(phoneme_text="")]


def _finite_nonnegative_break_ms(value: object) -> int:
    """Normalize malformed break values to the parser's zero-ms fallback."""
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0
    if not math.isfinite(numeric) or numeric < 0:
        return 0
    return int(numeric)


def _finite_positive_rate(value: object) -> float:
    """Normalize malformed rates to the parser's neutral 1.0 multiplier."""
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return 1.0
    if not math.isfinite(numeric) or numeric <= 0:
        return 1.0
    return min(numeric, MAX_RATE)
