"""Runtime SSML parser boundary tests."""

from __future__ import annotations

import math

import pytest
from defusedxml.common import DefusedXmlException

from piper_plus.phonemize.ssml import (
    SSMLInputError,
    SSMLParser,
    _strip_ssml_tags,
    process_ssml,
)


def test_process_ssml_enforces_utf8_byte_limit():
    text = "<speak>" + "あ" * 33_332 + "</speak>"
    assert len(text.encode("utf-8")) > 100_000
    with pytest.raises(SSMLInputError):
        process_ssml(text)


def test_process_ssml_sanitizes_nonfinite_rate_and_negative_break():
    segments = process_ssml(
        '<speak><prosody rate="nan">hello</prosody><break time="-1s"/></speak>'
    )
    assert segments[0].phoneme_text == "hello"
    assert math.isfinite(segments[0].length_scale)
    assert segments[0].length_scale == 1.0
    assert all(segment.silence_ms >= 0 for segment in segments)
    capped = process_ssml('<speak><prosody rate="1000000">hello</prosody></speak>')
    assert capped[0].length_scale == 5.0


def test_process_ssml_rejects_nonfinite_break_and_extreme_total_pause():
    segments = process_ssml('<speak><break time="nan"/></speak>')
    assert all(segment.silence_ms == 0 for segment in segments)

    with pytest.raises(SSMLInputError):
        process_ssml('<speak><break time="30s"/><break time="30.001s"/></speak>')


def test_empty_and_break_only_ssml_do_not_create_noise_text():
    empty = process_ssml("<speak></speak>")
    assert len(empty) == 1
    assert empty[0].phoneme_text == ""
    segments = process_ssml('<speak><break time="250ms"/></speak>')
    assert len(segments) == 1
    assert segments[0].phoneme_text == ""
    assert segments[0].silence_ms == 250


def test_malformed_ssml_falls_back_to_visible_text():
    segments = process_ssml("<speak>Hello <broken>")
    assert len(segments) == 1
    assert segments[0].phoneme_text == "Hello"


def test_numeric_parser_exception_uses_linear_visible_text_fallback(monkeypatch):
    def raise_overflow(_element, _rate, _segments):
        raise OverflowError("numeric attribute overflow")

    monkeypatch.setattr(SSMLParser, "_walk", staticmethod(raise_overflow))
    segments = process_ssml("<speak>Hello</speak>")
    assert len(segments) == 1
    assert segments[0].phoneme_text == "Hello"


def test_malformed_fallback_preserves_unmatched_literal_tail():
    assert _strip_ssml_tags("<speak>Hello <broken").strip() == "Hello <broken"


def test_defused_xml_exception_fails_closed(monkeypatch):
    from piper_plus.phonemize import ssml as runtime_ssml

    def reject(_text, **_kwargs):
        raise DefusedXmlException("blocked")

    monkeypatch.setattr(runtime_ssml.DefusedET, "fromstring", reject)
    with pytest.raises(SSMLInputError, match="forbidden XML"):
        process_ssml("<speak>Hello</speak>")


def test_is_ssml_is_available_from_runtime_parser():
    assert SSMLParser.is_ssml("  <speak>Hello</speak>")
    assert not SSMLParser.is_ssml("Hello")
