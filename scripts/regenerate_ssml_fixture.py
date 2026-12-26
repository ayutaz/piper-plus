#!/usr/bin/env python3
"""Regenerate the SSML contract JSON fixture used by per-runtime parity tests.

Source of truth: ``docs/spec/ssml-contract.toml``  (canonical text)
                 ``src/python/g2p/piper_plus_g2p/ssml.py``  (canonical Python)
Output:          ``tests/fixtures/ssml/contract.json``

The tests of every runtime load this JSON, compare their own constants with
it, parse every entry of ``cases`` (SSML input -> expected segments, produced
here by the Python canonical parser) and ``size_cases``, and check
``envelope_cases`` against their sentence splitter. Using JSON avoids a toml
dependency in every language.

The fixture is built by reading the toml AND comparing against the live Python
``SSMLParser`` constants — if the toml drifts from the Python source the script
exits non-zero, before any fixture is written. This makes the toml the
human-edited spec while the Python module remains the runtime canonical.

Usage:
    python scripts/regenerate_ssml_fixture.py            # regenerate
    python scripts/regenerate_ssml_fixture.py --check    # CI mode: drift check
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tomllib
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRACT_PATH = REPO_ROOT / "docs/spec/ssml-contract.toml"
FIXTURE_PATH = REPO_ROOT / "tests/fixtures/ssml/contract.json"
SSML_PY_PATH = REPO_ROOT / "src/python/g2p/piper_plus_g2p/ssml.py"


def _load_python_parser() -> Any:
    """Load ``piper_plus_g2p/ssml.py`` as a standalone module.

    The whole ``piper_plus_g2p`` package is not imported (that would require
    all its runtime deps installed); an isolated importlib spec on the single
    .py file is enough for the constants and for ``SSMLParser.parse``.
    """
    mod_name = "_piper_plus_g2p_ssml"
    spec = importlib.util.spec_from_file_location(mod_name, SSML_PY_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load module spec from {SSML_PY_PATH}")
    module = importlib.util.module_from_spec(spec)
    # `@dataclass` resolves type hints via sys.modules[<__module__>], so the
    # module must be registered before exec_module runs.
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        # Don't pollute sys.modules for subsequent calls (e.g. test runs).
        sys.modules.pop(mod_name, None)
    return module


def _load_python_canonical() -> dict[str, Any]:
    """Return the Python ``SSMLParser`` constants and ``_MAX_SSML_SIZE``."""
    module = _load_python_parser()
    parser_cls = module.SSMLParser
    return {
        "BREAK_STRENGTH_MS": dict(parser_cls.BREAK_STRENGTH_MS),
        "RATE_NAMES": dict(parser_cls.RATE_NAMES),
        "RE_SSML_PATTERN": parser_cls._RE_SSML.pattern,
        "RE_SSML_FLAGS_DOTALL": bool(parser_cls._RE_SSML.flags & 16),  # re.DOTALL == 16
        "MAX_SSML_SIZE": int(module._MAX_SSML_SIZE),
        "MAX_BREAK_MS": int(module.MAX_BREAK_MS),
        "MAX_RATE": float(module.MAX_RATE),
        "UNICODE_WHITE_SPACE": [ord(c) for c in module.UNICODE_WHITE_SPACE],
        "NUMBER_GRAMMAR": "^" + module._RE_NUMBER.pattern + "$",
    }


# ---------------------------------------------------------------------------
# SSML input -> segment cases (Issue #1091)
# ---------------------------------------------------------------------------
# Each case is (id, ssml). The expected segments are produced by the Python
# canonical ``SSMLParser.parse`` at generation time, never typed by hand.
# Every runtime's tests (Python g2p / Python runtime / Rust / Go / C# / C++ /
# WASM) parse ``ssml`` and compare text, break_ms and rate. Every runtime
# agrees on every case (#1080 settled the inputs that used to differ).

_LONG_DIGITS = "1" * 400  # grammar-valid, overflows binary64 to +inf

CASES: list[tuple[str, str]] = [
    # Detection
    ("plain_text", "Hello world"),
    ("not_ssml_speakers_tag", "<speakers>Hello</speakers>"),
    ("not_ssml_uppercase_speak", "<SPEAK>Hello</SPEAK>"),
    ("leading_whitespace", "  \n <speak>Hello</speak>"),
    ("leading_ideographic_space", "\u3000<speak>Hello</speak>"),
    ("leading_no_break_space", "\u00a0<speak>Hello</speak>"),
    ("leading_next_line", "\u0085<speak>Hello</speak>"),
    (
        "leading_ideographic_space_keeps_breaks",
        '\u3000<speak>A<break time="300ms"/>B</speak>',
    ),
    ("leading_bom_is_not_whitespace", "\ufeff<speak>Hello</speak>"),
    ("leading_info_separator_is_not_whitespace", "\u001c<speak>Hello</speak>"),
    ("speak_tab_after_tag_name", "<speak\t>Hello</speak>"),
    ("speak_ideographic_space_after_tag_name", "<speak\u3000>Hello</speak>"),
    ("speak_self_closing_is_not_ssml", "<speak/>"),
    ("speak_with_attributes", '<speak version="1.0">Hello</speak>'),
    (
        "namespaced_speak",
        '<speak xmlns="http://www.w3.org/2001/10/synthesis">Hello</speak>',
    ),
    # Plain <speak> content
    ("speak_text", "<speak>Hello world</speak>"),
    ("speak_text_trimmed", "<speak>\n   Hello world  \n</speak>"),
    ("speak_japanese", "<speak>こんにちは世界</speak>"),
    ("speak_entities", "<speak>Tom &amp; Jerry &lt;3</speak>"),
    (
        "text_trim_unicode_white_space",
        "<speak>\u3000Hello\u00a0<break/>\u2003world\u3000</speak>",
    ),
    ("text_only_unicode_white_space", "<speak>\u3000\u00a0</speak>"),
    ("empty_speak", "<speak></speak>"),
    ("whitespace_only_speak", "<speak>   </speak>"),
    # <break time>
    ("break_time_ms", '<speak>Hello<break time="500ms"/>world</speak>'),
    ("break_time_seconds", '<speak>Hello<break time="1s"/>world</speak>'),
    ("break_time_fractional_seconds", '<speak>Hello<break time="1.5s"/>world</speak>'),
    ("break_time_fractional_ms", '<speak>Hello<break time="250.9ms"/>world</speak>'),
    ("break_time_bare_number", '<speak>Hello<break time="300"/>world</speak>'),
    (
        "break_time_uppercase_suffix",
        '<speak>A<break time="300MS"/>B<break time="2S"/>C</speak>',
    ),
    ("break_time_padded", '<speak>Hello<break time=" 200ms "/>world</speak>'),
    ("break_time_plus_sign", '<speak>Hello<break time="+300ms"/>world</speak>'),
    ("break_time_leading_dot", '<speak>Hello<break time=".5s"/>world</speak>'),
    ("break_time_trailing_dot", '<speak>Hello<break time="2.s"/>world</speak>'),
    ("break_time_zero", '<speak>Hello<break time="0ms"/>world</speak>'),
    ("break_time_empty", '<speak>Hello<break time=""/>world</speak>'),
    ("break_time_blank", '<speak>Hello<break time="  "/>world</speak>'),
    ("break_time_unparseable", '<speak>Hello<break time="soon"/>world</speak>'),
    ("break_time_letter_o_in_digits", '<speak>Hello<break time="5O0ms"/>world</speak>'),
    ("break_time_trailing_garbage", '<speak>Hello<break time="500msx"/>world</speak>'),
    ("break_time_exponent", '<speak>Hello<break time="1e3ms"/>world</speak>'),
    ("break_time_inner_space", '<speak>Hello<break time="200 ms"/>world</speak>'),
    ("break_time_underscore", '<speak>Hello<break time="1_000ms"/>world</speak>'),
    ("break_time_hex", '<speak>Hello<break time="0x10ms"/>world</speak>'),
    (
        "break_time_fullwidth_digits",
        '<speak>Hello<break time="５００ms"/>world</speak>',
    ),
    ("break_time_infinity", '<speak>Hello<break time="infinityms"/>world</speak>'),
    ("break_time_negative", '<speak>Hello<break time="-1s"/>world</speak>'),
    ("break_time_nan", '<speak>Hello<break time="nanms"/>world</speak>'),
    ("break_time_at_max", '<speak>Hello<break time="60000ms"/>world</speak>'),
    ("break_time_just_over_max", '<speak>Hello<break time="60001ms"/>world</speak>'),
    ("break_time_over_60s", '<speak>Hello<break time="120s"/>world</speak>'),
    (
        "break_time_overflow",
        f'<speak>Hello<break time="{_LONG_DIGITS}ms"/>world</speak>',
    ),
    (
        "breaks_total_over_60s",
        '<speak>A<break time="50s"/>B<break time="50s"/>C</speak>',
    ),
    # <break strength>
    ("break_strength_none", '<speak>A<break strength="none"/>B</speak>'),
    ("break_strength_x_weak", '<speak>A<break strength="x-weak"/>B</speak>'),
    ("break_strength_weak", '<speak>A<break strength="weak"/>B</speak>'),
    ("break_strength_medium", '<speak>A<break strength="medium"/>B</speak>'),
    ("break_strength_strong", '<speak>A<break strength="strong"/>B</speak>'),
    ("break_strength_x_strong", '<speak>A<break strength="x-strong"/>B</speak>'),
    ("break_strength_uppercase", '<speak>A<break strength="STRONG"/>B</speak>'),
    ("break_strength_unknown", '<speak>A<break strength="loud"/>B</speak>'),
    ("break_strength_padded", '<speak>A<break strength=" strong\u3000"/>B</speak>'),
    ("break_no_attributes", "<speak>A<break/>B</speak>"),
    (
        "break_time_wins_over_strength",
        '<speak>A<break time="50ms" strength="x-strong"/>B</speak>',
    ),
    (
        "break_empty_time_wins_over_strength",
        '<speak>A<break time="" strength="x-strong"/>B</speak>',
    ),
    ("break_only", '<speak><break time="300ms"/></speak>'),
    (
        "consecutive_breaks",
        '<speak>A<break time="100ms"/><break time="200ms"/>B</speak>',
    ),
    ("leading_break", '<speak><break time="100ms"/>Hello</speak>'),
    # <prosody rate>
    ("prosody_x_slow", '<speak><prosody rate="x-slow">Hello</prosody></speak>'),
    ("prosody_slow", '<speak><prosody rate="slow">Hello</prosody></speak>'),
    ("prosody_medium", '<speak><prosody rate="medium">Hello</prosody></speak>'),
    ("prosody_fast", '<speak><prosody rate="fast">Hello</prosody></speak>'),
    ("prosody_x_fast", '<speak><prosody rate="x-fast">Hello</prosody></speak>'),
    ("prosody_uppercase_named", '<speak><prosody rate="SLOW">Hello</prosody></speak>'),
    ("prosody_padded_named", '<speak><prosody rate=" fast ">Hello</prosody></speak>'),
    ("prosody_percent_200", '<speak><prosody rate="200%">Hello</prosody></speak>'),
    ("prosody_percent_50", '<speak><prosody rate="50%">Hello</prosody></speak>'),
    ("prosody_percent_120", '<speak><prosody rate="120%">Hello</prosody></speak>'),
    ("prosody_percent_20_at_max", '<speak><prosody rate="20%">Hello</prosody></speak>'),
    (
        "prosody_percent_10_over_max",
        '<speak><prosody rate="10%">Hello</prosody></speak>',
    ),
    ("prosody_percent_zero", '<speak><prosody rate="0%">Hello</prosody></speak>'),
    ("prosody_percent_negative", '<speak><prosody rate="-50%">Hello</prosody></speak>'),
    ("prosody_percent_invalid", '<speak><prosody rate="abc%">Hello</prosody></speak>'),
    ("prosody_percent_garbage", '<speak><prosody rate="5O%">Hello</prosody></speak>'),
    (
        "prosody_percent_overflow",
        f'<speak><prosody rate="{_LONG_DIGITS}%">Hello</prosody></speak>',
    ),
    ("prosody_bare_float", '<speak><prosody rate="1.5">Hello</prosody></speak>'),
    ("prosody_bare_small", '<speak><prosody rate="0.25">Hello</prosody></speak>'),
    ("prosody_bare_at_max", '<speak><prosody rate="5">Hello</prosody></speak>'),
    ("prosody_bare_over_max", '<speak><prosody rate="10">Hello</prosody></speak>'),
    ("prosody_bare_zero", '<speak><prosody rate="0">Hello</prosody></speak>'),
    ("prosody_bare_negative_zero", '<speak><prosody rate="-0">Hello</prosody></speak>'),
    ("prosody_bare_infinity", '<speak><prosody rate="inf">Hello</prosody></speak>'),
    ("prosody_bare_nan", '<speak><prosody rate="nan">Hello</prosody></speak>'),
    ("prosody_bare_exponent", '<speak><prosody rate="2e0">Hello</prosody></speak>'),
    (
        "prosody_bare_trailing_garbage",
        '<speak><prosody rate="1.5x">Hello</prosody></speak>',
    ),
    (
        "prosody_bare_overflow",
        f'<speak><prosody rate="{_LONG_DIGITS}">Hello</prosody></speak>',
    ),
    ("prosody_empty", '<speak><prosody rate="">Hello</prosody></speak>'),
    ("prosody_unrecognized", '<speak><prosody rate="warp">Hello</prosody></speak>'),
    ("prosody_without_rate", '<speak><prosody pitch="high">Hello</prosody></speak>'),
    # Walk semantics
    (
        "tail_inherits_parent_rate",
        '<speak><prosody rate="slow">A<prosody rate="fast">B</prosody>C</prosody>D</speak>',
    ),
    (
        "break_inside_prosody",
        '<speak><prosody rate="slow">A<break time="100ms"/>B</prosody></speak>',
    ),
    ("unknown_tag_keeps_text", "<speak>Hello <emphasis>big</emphasis> world</speak>"),
    (
        "unknown_nested_in_prosody",
        '<speak><prosody rate="fast">A <emphasis>B</emphasis> C</prosody></speak>',
    ),
    ("break_then_tail", '<speak>A<break time="100ms"/> tail text </speak>'),
    (
        "multiple_sentences",
        '<speak>First.<break strength="weak"/>Second!<break time="1s"/>Third?</speak>',
    ),
    # Malformed XML -> stripped plain text
    ("malformed_unclosed", "<speak>Hello <broken>"),
    ("malformed_mismatched", "<speak>Hello <b>world</i></speak>"),
    ("malformed_tags_only", "<speak><oops></speak>"),
    ("malformed_trim_unicode_white_space", "<speak>\u3000Hello <broken>\u3000"),
    ("malformed_keeps_info_separator", "<speak>\u001cHello <broken>"),
]

# XML well-formedness cases (#1080): the Python canonical parser uses
# ElementTree, so an input that is not well-formed XML takes the fallback
# path. Every runtime's own XML reading must make the same call.
XML_CASES: list[tuple[str, str]] = [
    ("xml_comment_joins_text", "<speak>A<!--x-->B</speak>"),
    ("xml_cdata_joins_text", "<speak>A<![CDATA[B]]>C<break/>D</speak>"),
    ("xml_text_after_root", "<speak>A</speak> tail"),
    ("xml_comment_after_root", "<speak>A</speak>\n<!--c-->\n"),
    ("xml_crlf_normalized", "<speak>A\r\nB</speak>"),
    (
        "xml_break_content_ignored",
        '<speak>A<break time="1s">inner<x/>more</break>tail</speak>',
    ),
    ("xml_undefined_entity", "<speak>A &foo; B</speak>"),
    ("xml_bare_ampersand", "<speak>A & B</speak>"),
    ("xml_cdata_end_in_text", "<speak>A ]]> B</speak>"),
    ("xml_prefixed_break_with_namespace", '<speak><s:break xmlns:s="u"/>A</speak>'),
    ("xml_undeclared_prefix", "<speak><x:break/>A</speak>"),
    ("xml_bom_inside_text", "<speak>\ufeffA</speak>"),
    ("xml_duplicate_attribute", '<speak>A<break time="1s" time="2s"/></speak>'),
    ("xml_attribute_without_space", '<speak>A<break time="1s"strength="x"/></speak>'),
    ("xml_char_ref_in_attribute", '<speak >A<break time="&#32;5ms"/></speak>'),
    ("xml_nul_char_ref", "<speak>&#0;</speak>"),
    ("xml_processing_instruction", "<speak>A<?pi x?>B</speak>"),
    ("xml_double_hyphen_in_comment", "<speak>A<!-- a -- b -->B</speak>"),
    ("xml_second_root", "<speak>A</speak><speak>B</speak>"),
    (
        "xml_prosody_tail_after_break",
        '<speak><prosody rate="slow">A<break/>B</prosody>C</speak>',
    ),
    ("xml_gt_in_attribute", '<speak>A<break time="1s>"/>B</speak>'),
    ("xml_info_separator_in_text", "<speak>\u001cA<b></speak>"),
    ("xml_lt_in_attribute", '<speak>A<break time="1s<"/>B</speak>'),
    ("xml_vertical_tab_in_text", "<speak>A\u000bB<break/>C</speak>"),
    ("xml_double_colon_tag", "<speak>A<b:c:d/>B</speak>"),
    ("xml_digit_tag_name", "<speak>A<1x/>B</speak>"),
    ("xml_unquoted_attribute", "<speak>A<break time=1s/>B</speak>"),
    ("xml_xml_declaration_inside", '<speak>A<?xml version="1.0"?>B</speak>'),
    ("xml_doctype_inside", "<speak>A<!DOCTYPE x>B</speak>"),
    ("xml_ideographic_space_after_root", "<speak>A</speak>\u3000"),
    ("xml_tab_in_attribute", '<speak>A<break time="\t2s"/>B</speak>'),
    ("xml_space_after_lt", "<speak>A< break/>B</speak>"),
    ("xml_space_after_lt_slash", "<speak>A</ speak>"),
    ("xml_space_before_gt_in_end_tag", "<speak>A</speak >"),
    ("xml_space_before_gt_in_empty_tag", "<speak>A<break / >B</speak>"),
    ("xml_lone_surrogate_char_ref", "<speak>&#xD800;</speak>"),
    ("xml_empty_namespace_prefix", '<speak>A<p:break xmlns:p=""/>B</speak>'),
    ("xml_undeclared_attribute_prefix", '<speak>A<break p:time="1s"/>B</speak>'),
    (
        "xml_declared_attribute_prefix",
        '<speak xmlns:p="u">A<break p:time="1s"/>B</speak>',
    ),
    ("xml_xmlns_prefix_tag", "<speak>A<xmlns:break/>B</speak>"),
    ("xml_xml_lang_attribute", '<speak>A<break xml:lang="en" time="5ms"/>B</speak>'),
]


# Synthesis cases (#1080): what the synthesis path does with the parsed
# segments, as the Python runtime's ``PiperVoice._synthesize_ssml_segments``
# does it. Each step is either speech (the segment text, synthesized at the
# caller's length_scale times ``rate``) or silence (a number of zero
# samples). A <break> is round(sample_rate * ms / 1000) samples, rounded half
# to even; no short-text padding (Strategy C) is added per segment; when
# there is any output and ``sentence_silence`` > 0, the document ends with
# round(sentence_silence * sample_rate) samples, once. Each runtime runs these
# through its own SSML synthesis function with a fake model.
SYNTHESIS_CASES: list[tuple[str, str, int, float]] = [
    (
        "break_10ms_rounds_down",
        '<speak>Hello<break time="10ms"/>world</speak>',
        22050,
        0.2,
    ),
    (
        "break_30ms_rounds_up",
        '<speak>Hello<break time="30ms"/>world</speak>',
        22050,
        0.2,
    ),
    ("break_50ms_at_16k", '<speak>A<break time="50ms"/>B</speak>', 16000, 0.2),
    ("short_segment_is_not_padded", "<speak>Hi</speak>", 22050, 0.2),
    (
        "prosody_rate_per_segment",
        '<speak><prosody rate="slow">A<break time="100ms"/>B</prosody>C</speak>',
        22050,
        0.2,
    ),
    (
        "break_only_gets_sentence_silence",
        '<speak><break time="300ms"/></speak>',
        22050,
        0.2,
    ),
    ("empty_document_is_silent", "<speak></speak>", 22050, 0.2),
    ("no_sentence_silence", '<speak>A<break time="10ms"/>B</speak>', 22050, 0.0),
    ("sentence_silence_rounds_half_even", "<speak>A</speak>", 22050, 0.03),
    ("strength_break", '<speak>A<break strength="weak"/>B</speak>', 24000, 0.25),
]


def synthesis_plan(
    parser: Any, ssml: str, sample_rate: int, sentence_silence: float
) -> list[dict[str, Any]]:
    """Reference for PiperVoice._synthesize_ssml_segments (Python runtime)."""
    steps: list[dict[str, Any]] = []
    for segment in parser.parse(ssml):
        if segment.text:
            steps.append({"speech": segment.text, "rate": float(segment.rate)})
        if segment.break_ms > 0:
            steps.append({"silence": round(sample_rate * segment.break_ms / 1000)})
    if sentence_silence and steps:
        steps.append({"silence": round(sentence_silence * sample_rate)})
    return steps


# Plain-text sentence silence (#1080). Not SSML: the plain path of the Python
# runtime (PiperVoice.synthesize_stream_raw) adds
# int(sentence_silence * sample_rate) zero samples after each sentence, the
# product taken in binary64 and truncated (the SSML path rounds half to even
# instead; see [synthesis]). A runtime that keeps the flag as f32 reads it as
# its shortest decimal first. The text is one sentence long enough that the
# short-text strategies (A and C) do not apply, so the samples after the
# speech are this silence only.
PLAIN_SENTENCE_SILENCE_TEXT = (
    "This sentence is long enough to skip the short text padding."
)
PLAIN_SENTENCE_SILENCE_CASES: list[tuple[str, int, float]] = [
    # SSML would give 662 (half to even).
    ("plain_truncates_not_half_even", 22050, 0.03),
    # An f32 product gives 4015.
    ("plain_binary64_product", 16000, 0.251),
    # Widening f32 0.005 to f64 without the shortest decimal gives 79.
    ("plain_f32_read_as_decimal", 16000, 0.005),
    ("plain_default", 22050, 0.2),
    # Exact integer arithmetic (ms * sr / 1000) gives 16016.
    ("plain_binary64_below_exact", 16000, 1.001),
    ("plain_zero", 22050, 0.0),
]


def plain_sentence_silence_samples(sample_rate: int, sentence_silence: float) -> int:
    """Reference for the plain path of PiperVoice.synthesize_stream_raw."""
    return int(sentence_silence * sample_rate)


# Size limit cases: the input is prefix + repeat * count + suffix, too large
# to keep literally. ``error`` is True when the parser must reject the input
# (every runtime raises its own error type; see [size_limit] in the toml).
# Otherwise the parser returns one segment whose text is ``repeat * count``.
# The limit counts Unicode code points: U+20BB7 is 1 code point, 2 UTF-16
# units and 4 UTF-8 bytes, so a runtime counting another unit rejects the
# at-limit case.
SIZE_CASES: list[tuple[str, dict[str, Any]]] = [
    (
        "at_limit_astral",
        {
            "prefix": "<speak>",
            "repeat": "\U00020bb7",
            "count": 99_985,
            "suffix": "</speak>",
        },
    ),
    (
        "at_limit_ascii",
        {"prefix": "<speak>", "repeat": "a", "count": 99_985, "suffix": "</speak>"},
    ),
    (
        "over_limit_ascii",
        {"prefix": "<speak>", "repeat": "a", "count": 99_986, "suffix": "</speak>"},
    ),
    (
        "over_limit_astral",
        {
            "prefix": "<speak>",
            "repeat": "\U00020bb7",
            "count": 99_986,
            "suffix": "</speak>",
        },
    ),
    (
        "plain_text_over_limit_is_not_checked",
        {"prefix": "", "repeat": "a", "count": 100_001, "suffix": ""},
    ),
]

# SSML envelope cases: is the input handed on as one SSML unit by the
# sentence splitters and the short-text strategy? ``whole_unit`` comes from
# the Python canonical ``is_ssml_envelope``. Each text is a complete
# envelope whose body has two sentences, so a splitter that does not treat
# it as one unit returns more than one piece.
ENVELOPE_CASES: list[tuple[str, str]] = [
    ("plain", "<speak>A. B.</speak>"),
    ("with_attributes", '<speak version="1.0">A. B.</speak>'),
    ("leading_ascii_whitespace", " \t\n<speak>A. B.</speak>"),
    ("leading_ideographic_space", "\u3000<speak>A. B.</speak>"),
    ("leading_no_break_space", "\u00a0<speak>A. B.</speak>"),
    ("leading_next_line", "\u0085<speak>A. B.</speak>"),
    ("leading_line_separator", "\u2028<speak>A. B.</speak>"),
    ("leading_bom", "\ufeff<speak>A. B.</speak>"),
    ("leading_info_separator", "\u001c<speak>A. B.</speak>"),
    ("uppercase", "<SPEAK>A. B.</SPEAK>"),
    ("mixed_case", "<Speak>A. B.</Speak>"),
    ("text_before", "x <speak>A. B.</speak>"),
    ("speaker_tag_is_not_envelope", "<speaker>A. B.</speak>"),
    ("tag_followed_by_ideographic_space", "<speak\u3000>A. B.</speak>"),
    ("tag_followed_by_tab", "<speak\tversion='1.0'>A. B.</speak>"),
    ("tag_followed_by_slash", "<speak/>A. B.</speak>"),
]


def _segments_to_json(segments: list[Any]) -> list[dict[str, Any]]:
    return [
        {"text": str(s.text), "break_ms": int(s.break_ms), "rate": float(s.rate)}
        for s in segments
    ]


def _expand(parts: dict[str, Any]) -> str:
    return parts["prefix"] + parts["repeat"] * parts["count"] + parts["suffix"]


def build_cases(
    module: Any,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Parse every case with the Python canonical parser."""
    parser = module.SSMLParser
    cases = [
        {"id": case_id, "ssml": ssml, "expected": _segments_to_json(parser.parse(ssml))}
        for case_id, ssml in CASES
    ]
    xml_cases = [
        {"id": case_id, "ssml": ssml, "expected": _segments_to_json(parser.parse(ssml))}
        for case_id, ssml in XML_CASES
    ]
    size_cases: list[dict[str, Any]] = []
    for case_id, parts in SIZE_CASES:
        entry: dict[str, Any] = {"id": case_id, "ssml_parts": parts}
        try:
            segments = parser.parse(_expand(parts))
        except ValueError:
            entry["error"] = True
        else:
            expected_text = parts["repeat"] * parts["count"]
            if [(s.text, s.break_ms, s.rate) for s in segments] != [
                (expected_text, 0, 1.0)
            ]:
                raise SystemExit(f"ERROR: size case {case_id} is not one text segment")
            entry["error"] = False
        size_cases.append(entry)
    synthesis_cases = [
        {
            "id": case_id,
            "ssml": ssml,
            "sample_rate": sample_rate,
            "sentence_silence": sentence_silence,
            "expected": synthesis_plan(parser, ssml, sample_rate, sentence_silence),
        }
        for case_id, ssml, sample_rate, sentence_silence in SYNTHESIS_CASES
    ]
    envelope_cases = [
        {"id": case_id, "text": text, "whole_unit": module.is_ssml_envelope(text)}
        for case_id, text in ENVELOPE_CASES
    ]
    for group in (cases + xml_cases, size_cases, envelope_cases, synthesis_cases):
        ids = [c["id"] for c in group]
        if len(ids) != len(set(ids)):
            raise SystemExit("ERROR: duplicate SSML case id")
    return cases, xml_cases, size_cases, envelope_cases, synthesis_cases


def _verify_toml_matches_python(
    contract: dict[str, Any], py: dict[str, Any]
) -> list[str]:
    """Return a list of mismatch messages (empty list = OK)."""
    errors: list[str] = []

    # break_strength.map
    toml_break = {k: int(v) for k, v in contract["break_strength"]["map"].items()}
    if toml_break != py["BREAK_STRENGTH_MS"]:
        errors.append(
            f"break_strength.map drift: toml={toml_break} python={py['BREAK_STRENGTH_MS']}"
        )

    # default + unknown_strength fallback should match python's "medium"
    if (
        int(contract["break_strength"]["default_ms"])
        != py["BREAK_STRENGTH_MS"]["medium"]
    ):
        errors.append(
            f"break_strength.default_ms ({contract['break_strength']['default_ms']}) "
            f"!= python medium ({py['BREAK_STRENGTH_MS']['medium']})"
        )
    if (
        int(contract["break_strength"]["unknown_strength_fallback_ms"])
        != py["BREAK_STRENGTH_MS"]["medium"]
    ):
        errors.append(
            "break_strength.unknown_strength_fallback_ms drift vs python medium"
        )

    # prosody_rate.named_map
    toml_rate = {k: float(v) for k, v in contract["prosody_rate"]["named_map"].items()}
    py_rate = {k: float(v) for k, v in py["RATE_NAMES"].items()}
    if toml_rate != py_rate:
        errors.append(
            f"prosody_rate.named_map drift: toml={toml_rate} python={py_rate}"
        )

    # detection regex
    if contract["detection"]["regex"] != py["RE_SSML_PATTERN"]:
        errors.append(
            f"detection.regex drift: toml={contract['detection']['regex']!r} "
            f"python={py['RE_SSML_PATTERN']!r}"
        )

    # detection flags — python uses re.DOTALL
    if (contract["detection"]["flags"] == "DOTALL") != py["RE_SSML_FLAGS_DOTALL"]:
        errors.append(
            f"detection.flags drift: toml={contract['detection']['flags']!r} "
            f"python DOTALL={py['RE_SSML_FLAGS_DOTALL']}"
        )

    # size_limit / ceilings / whitespace (#1080)
    for label, toml_val, py_val in (
        (
            "size_limit.max_code_points",
            int(contract["size_limit"]["max_code_points"]),
            py["MAX_SSML_SIZE"],
        ),
        (
            "break_time.max_ms",
            int(contract["break_time"]["max_ms"]),
            py["MAX_BREAK_MS"],
        ),
        (
            "prosody_rate.max_rate",
            float(contract["prosody_rate"]["max_rate"]),
            py["MAX_RATE"],
        ),
        (
            "whitespace.code_points",
            [int(c) for c in contract["whitespace"]["code_points"]],
            py["UNICODE_WHITE_SPACE"],
        ),
        ("number.grammar", contract["number"]["grammar"], py["NUMBER_GRAMMAR"]),
    ):
        if toml_val != py_val:
            errors.append(f"{label} drift: toml={toml_val!r} python={py_val!r}")

    return errors


def build_fixture() -> dict[str, Any]:
    contract = tomllib.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    py = _load_python_canonical()
    cases, xml_cases, size_cases, envelope_cases, synthesis_cases = build_cases(
        _load_python_parser()
    )

    plain_sentence_silence_cases = [
        {
            "id": case_id,
            "text": PLAIN_SENTENCE_SILENCE_TEXT,
            "sample_rate": sample_rate,
            "sentence_silence": sentence_silence,
            "silence_samples": plain_sentence_silence_samples(
                sample_rate, sentence_silence
            ),
        }
        for case_id, sample_rate, sentence_silence in PLAIN_SENTENCE_SILENCE_CASES
    ]
    if len({c["id"] for c in plain_sentence_silence_cases}) != len(
        plain_sentence_silence_cases
    ):
        raise SystemExit("ERROR: duplicate plain sentence silence case id")

    drift = _verify_toml_matches_python(contract, py)
    if drift:
        msg = (
            "ERROR: toml ↔ Python canonical drift detected before fixture write:\n"
            + "\n".join(f"  - {e}" for e in drift)
        )
        raise SystemExit(msg)

    # Stable, language-neutral projection. Keys are sorted within each table
    # so the JSON is deterministic. Numeric types preserved (int vs float).
    return {
        "schema_version": 2,
        "comment": (
            "SSML contract fixture. Regenerate via "
            "`python scripts/regenerate_ssml_fixture.py`. "
            "Sources: docs/spec/ssml-contract.toml + "
            "src/python/g2p/piper_plus_g2p/ssml.py. "
            "The tests of every runtime (Python g2p, Python runtime, Rust, Go, "
            "C#, C++, WASM, openjtalk-web) compare their constants with these "
            "values, parse every entry of `cases`, `xml_cases` and `size_cases`, run "
            "`synthesis_cases` through their SSML synthesis path and "
            "`plain_sentence_silence_cases` through their plain-text path, and check "
            "`envelope_cases` against their sentence splitter. Expected values "
            "come from the Python canonical module."
        ),
        "break_strength": {
            "case_insensitive": bool(contract["break_strength"]["case_insensitive"]),
            "default_strength": str(contract["break_strength"]["default_strength"]),
            "default_ms": int(contract["break_strength"]["default_ms"]),
            "unknown_strength_fallback_ms": int(
                contract["break_strength"]["unknown_strength_fallback_ms"]
            ),
            "map": {
                k: int(v) for k, v in sorted(contract["break_strength"]["map"].items())
            },
        },
        "prosody_rate": {
            "default_rate": float(contract["prosody_rate"]["default_rate"]),
            "case_insensitive_named": bool(
                contract["prosody_rate"]["case_insensitive_named"]
            ),
            "max_rate": float(contract["prosody_rate"]["max_rate"]),
            "over_max": str(contract["prosody_rate"]["over_max"]),
            "non_positive_or_non_finite": str(
                contract["prosody_rate"]["non_positive_or_non_finite"]
            ),
            "named_map": {
                k: float(v)
                for k, v in sorted(contract["prosody_rate"]["named_map"].items())
            },
            "parsing": {
                "percent_formula": str(
                    contract["prosody_rate"]["parsing"]["percent_formula"]
                ),
                "percent_min_exclusive": float(
                    contract["prosody_rate"]["parsing"]["percent_min_exclusive"]
                ),
                "bare_float_min_exclusive": float(
                    contract["prosody_rate"]["parsing"]["bare_float_min_exclusive"]
                ),
                "fallback_rate": float(
                    contract["prosody_rate"]["parsing"]["fallback_rate"]
                ),
            },
        },
        "break_time": {
            "ms_suffix": str(contract["break_time"]["ms_suffix"]),
            "seconds_suffix": str(contract["break_time"]["seconds_suffix"]),
            "bare_number_assumes": str(contract["break_time"]["bare_number_assumes"]),
            "case_insensitive_suffix": bool(
                contract["break_time"]["case_insensitive_suffix"]
            ),
            "unparseable_fallback_ms": int(
                contract["break_time"]["unparseable_fallback_ms"]
            ),
            "empty_value_ms": int(contract["break_time"]["empty_value_ms"]),
            "max_ms": int(contract["break_time"]["max_ms"]),
            "over_max": str(contract["break_time"]["over_max"]),
            "negative": str(contract["break_time"]["negative"]),
            "conversion": str(contract["break_time"]["conversion"]),
        },
        "number": {
            "grammar": str(contract["number"]["grammar"]),
            "locale_independent": bool(contract["number"]["locale_independent"]),
            "overflow": str(contract["number"]["overflow"]),
        },
        "whitespace": {
            "property": str(contract["whitespace"]["property"]),
            "code_points": [int(c) for c in contract["whitespace"]["code_points"]],
        },
        "detection": {
            "regex": str(contract["detection"]["regex"]),
            "flags": str(contract["detection"]["flags"]),
            "matches_at": str(contract["detection"]["matches_at"]),
            "case_sensitive": bool(contract["detection"]["case_sensitive"]),
            "leading": str(contract["detection"]["leading"]),
        },
        "ssml_envelope": {
            "leading": str(contract["ssml_envelope"]["leading"]),
            "prefix": str(contract["ssml_envelope"]["prefix"]),
            "case_sensitive": bool(contract["ssml_envelope"]["case_sensitive"]),
            "tag_name_boundary_required": bool(
                contract["ssml_envelope"]["tag_name_boundary_required"]
            ),
            "tag_name_boundary": str(contract["ssml_envelope"]["tag_name_boundary"]),
        },
        "fallback": {
            "strip_regex": str(contract["fallback"]["strip_regex"]),
            "strip_then_trim": bool(contract["fallback"]["strip_then_trim"]),
            "empty_strip_yields_original_text": bool(
                contract["fallback"]["empty_strip_yields_original_text"]
            ),
        },
        "size_limit": {
            "max_code_points": int(contract["size_limit"]["max_code_points"]),
            "unit": str(contract["size_limit"]["unit"]),
            "applies_to": str(contract["size_limit"]["applies_to"]),
            "on_exceed": str(contract["size_limit"]["on_exceed"]),
        },
        "segment_defaults": {
            "text": str(contract["segment_defaults"]["text"]),
            "break_ms": int(contract["segment_defaults"]["break_ms"]),
            "rate": float(contract["segment_defaults"]["rate"]),
        },
        "synthesis": {
            k: (bool(v) if isinstance(v, bool) else str(v))
            for k, v in sorted(contract["synthesis"].items())
        },
        "walk_semantics": {
            "tail_inherits_parent_rate": bool(
                contract["walk_semantics"]["tail_inherits_parent_rate"]
            ),
            "merge_drops_empty_zero_break": bool(
                contract["walk_semantics"]["merge_drops_empty_zero_break"]
            ),
            "empty_result_replacement": str(
                contract["walk_semantics"]["empty_result_replacement"]
            ),
            "strip_xml_namespace_for_tag_match": bool(
                contract["walk_semantics"]["strip_xml_namespace_for_tag_match"]
            ),
            "trim": str(contract["walk_semantics"]["trim"]),
        },
        "cases": cases,
        "xml_cases": xml_cases,
        "size_cases": size_cases,
        "envelope_cases": envelope_cases,
        "synthesis_cases": synthesis_cases,
        "plain_sentence_silence_cases": plain_sentence_silence_cases,
    }


def _serialize(fixture: dict[str, Any]) -> str:
    return json.dumps(fixture, indent=2, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="CI mode: verify that the in-tree fixture is up-to-date with the toml",
    )
    args = parser.parse_args()

    fixture = build_fixture()
    serialized = _serialize(fixture)
    rel = FIXTURE_PATH.relative_to(REPO_ROOT)

    if args.check:
        if not FIXTURE_PATH.exists():
            print(
                f"ERROR: {rel} does not exist. "
                f"Run `python scripts/regenerate_ssml_fixture.py`.",
                file=sys.stderr,
            )
            return 1
        existing = FIXTURE_PATH.read_text(encoding="utf-8")
        if existing != serialized:
            print(
                f"ERROR: {rel} is out of sync with "
                f"{CONTRACT_PATH.relative_to(REPO_ROOT)}.",
                file=sys.stderr,
            )
            print(
                "Run `python scripts/regenerate_ssml_fixture.py` to regenerate.",
                file=sys.stderr,
            )
            return 1
        print(f"OK: {rel} is up-to-date.")
        return 0

    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE_PATH.write_text(serialized, encoding="utf-8")
    print(f"Wrote {rel}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
