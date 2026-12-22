"""Runtime SSML parser boundary tests."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
from defusedxml.common import DefusedXmlException

from piper_plus.phonemize.ssml import (
    SSMLInputError,
    SSMLParser,
    _strip_ssml_tags,
    process_ssml,
)


def test_process_ssml_counts_code_points_not_utf8_bytes():
    # 33,347 code points but over 100,000 UTF-8 bytes: the limit counts code
    # points (#1080), so this is accepted. Before #1080 it was rejected.
    text = "<speak>" + "あ" * 33_332 + "</speak>"
    assert len(text.encode("utf-8")) > 100_000
    segments = process_ssml(text)
    assert [s.phoneme_text for s in segments] == ["あ" * 33_332]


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


def test_process_ssml_clamps_each_break_and_has_no_total_limit():
    segments = process_ssml('<speak><break time="nan"/></speak>')
    assert all(segment.silence_ms == 0 for segment in segments)

    # Each <break> is clamped to 60 s; the total is not limited (#1080).
    # Before #1080 a total over 60 s raised SSMLInputError.
    segments = process_ssml(
        '<speak><break time="30s"/><break time="30.001s"/><break time="90s"/></speak>'
    )
    assert [s.silence_ms for s in segments] == [30_000, 30_001, 60_000]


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


# ---------------------------------------------------------------------------
# Shared fixture cases against the fallback parser (#1091)
# ---------------------------------------------------------------------------
#
# The PyPI ``piper-plus`` package does not depend on ``piper-plus-g2p``, so on a
# user's machine ``piper_plus.phonemize.ssml`` usually runs its bundled fallback
# ``SSMLParser``. CI installs the g2p package, so without blocking that import
# the fallback is never exercised. These tests load the module with
# ``piper_plus_g2p`` made unimportable and parse every entry of ``cases`` in
# ``tests/fixtures/ssml/contract.json`` (expected values come from the canonical
# ``piper_plus_g2p.ssml`` parser via ``scripts/regenerate_ssml_fixture.py``).

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "ssml" / "contract.json"
RUNTIME_SSML_PATH = (
    REPO_ROOT / "src" / "python_run" / "piper_plus" / "phonemize" / "ssml.py"
)
RATE_TOLERANCE = 1e-9
_MISSING = object()


def _ssml_fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


FIXTURE_CASES = _ssml_fixture()["cases"]
SIZE_CASES = _ssml_fixture()["size_cases"]
# XML well-formedness cases (comments, CDATA, entities, namespaces, ...):
# parsed the same way as ``cases``.
XML_CASES = _ssml_fixture()["xml_cases"]


@pytest.fixture(scope="module")
def fallback_module():
    """Load the runtime ssml module while ``piper_plus_g2p`` cannot be imported."""
    blocked = {"piper_plus_g2p": None, "piper_plus_g2p.ssml": None}
    saved = {name: sys.modules.get(name, _MISSING) for name in blocked}
    mod_name = "_piper_plus_runtime_ssml_fallback"
    try:
        # A None entry in sys.modules makes `import name` raise ImportError.
        sys.modules.update(blocked)
        spec = importlib.util.spec_from_file_location(mod_name, RUNTIME_SSML_PATH)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
    finally:
        for name, value in saved.items():
            if value is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value
    yield module
    sys.modules.pop(mod_name, None)


def _as_json(segments) -> list[dict]:
    return [
        {"text": s.text, "break_ms": int(s.break_ms), "rate": float(s.rate)}
        for s in segments
    ]


def _assert_segments_equal(case_id: str, got: list[dict], expected: list[dict]):
    assert len(got) == len(expected), f"{case_id}: got {got}, expected {expected}"
    for actual, want in zip(got, expected, strict=True):
        assert actual["text"] == want["text"], f"{case_id}: {got} != {expected}"
        assert actual["break_ms"] == want["break_ms"], f"{case_id}: {got} != {expected}"
        assert abs(actual["rate"] - want["rate"]) <= RATE_TOLERANCE, (
            f"{case_id}: {got} != {expected}"
        )


def test_ssml_fixture_has_cases():
    assert len(FIXTURE_CASES) >= 20
    assert len(XML_CASES) >= 40


def test_fallback_parser_is_loaded(fallback_module):
    # The canonical parser lives in piper_plus_g2p.ssml; the fallback is
    # defined in the runtime module itself.
    assert fallback_module.SSMLParser.__module__ == fallback_module.__name__


def test_fallback_constants_match_fixture(fallback_module):
    fixture = _ssml_fixture()
    parser = fallback_module.SSMLParser
    assert fixture["break_strength"]["map"] == parser.BREAK_STRENGTH_MS
    assert fixture["prosody_rate"]["named_map"] == parser.RATE_NAMES
    assert parser._RE_SSML.pattern == fixture["detection"]["regex"]
    assert fixture["break_time"]["max_ms"] == fallback_module.MAX_BREAK_MS
    assert fixture["prosody_rate"]["max_rate"] == fallback_module.MAX_RATE
    assert fixture["size_limit"]["max_code_points"] == fallback_module._MAX_SSML_SIZE
    assert fixture["size_limit"]["unit"] == "unicode_code_points"
    assert [ord(c) for c in fallback_module.UNICODE_WHITE_SPACE] == (
        fixture["whitespace"]["code_points"]
    )
    # The grammar is matched in full (fullmatch), so the fixture's anchors
    # are not part of the compiled pattern.
    assert (
        "^" + fallback_module._RE_NUMBER.pattern + "$" == (fixture["number"]["grammar"])
    )
    assert fixture["number"]["overflow"] == "+inf"
    assert fallback_module._parse_number("9" * 400) == math.inf


def test_fallback_time_empty_value_matches_fixture(fallback_module):
    fixture = _ssml_fixture()
    assert (
        fallback_module.SSMLParser._parse_break_time("")
        == (fixture["break_time"]["empty_value_ms"])
    )


def test_fallback_segment_defaults_match_fixture(fallback_module):
    defaults = _ssml_fixture()["segment_defaults"]
    segment = fallback_module.SSMLSegment(text=defaults["text"])
    assert segment.text == defaults["text"]
    assert segment.break_ms == defaults["break_ms"]
    assert segment.rate == defaults["rate"]


def test_fallback_walk_semantics_match_fixture(fallback_module):
    walk = _ssml_fixture()["walk_semantics"]
    parse = fallback_module.SSMLParser.parse

    tail = parse('<speak><prosody rate="slow">a</prosody>b</speak>')
    tail_rate = 1.0 if walk["tail_inherits_parent_rate"] else 1.25
    assert [(s.text, s.rate) for s in tail] == [("a", 1.25), ("b", tail_rate)]

    kept = parse('<speak>a<break time="0ms"/><break time="5ms"/></speak>')
    expected = [("a", 0), ("", 5)]
    if not walk["merge_drops_empty_zero_break"]:
        expected.insert(1, ("", 0))
    assert [(s.text, s.break_ms) for s in kept] == expected

    assert walk["empty_result_replacement"] == "single empty segment"
    empty = parse("<speak> </speak>")
    assert len(empty) == 1
    assert (empty[0].text, empty[0].break_ms, empty[0].rate) == ("", 0, 1.0)

    namespaced = parse(
        '<speak xmlns="http://www.w3.org/2001/10/synthesis">'
        '<prosody rate="fast">a</prosody></speak>'
    )
    namespaced_rate = 0.8 if walk["strip_xml_namespace_for_tag_match"] else 1.0
    assert [(s.text, s.rate) for s in namespaced] == [("a", namespaced_rate)]


@pytest.mark.parametrize(
    "case", FIXTURE_CASES, ids=[case["id"] for case in FIXTURE_CASES]
)
def test_fallback_parser_matches_fixture_case(fallback_module, case):
    got = _as_json(fallback_module.SSMLParser.parse(case["ssml"]))
    _assert_segments_equal(case["id"], got, case["expected"])


def _process_ssml_as_json(process_ssml_fn, text: str) -> list[dict]:
    return [
        {
            "text": s.phoneme_text,
            "break_ms": s.silence_ms,
            "rate": float(s.length_scale),
        }
        for s in process_ssml_fn(text)
    ]


def _size_case_text(case: dict) -> str:
    parts = case["ssml_parts"]
    return parts["prefix"] + parts["repeat"] * parts["count"] + parts["suffix"]


@pytest.mark.parametrize(
    "case", FIXTURE_CASES, ids=[case["id"] for case in FIXTURE_CASES]
)
def test_process_ssml_with_fallback_matches_fixture_case(fallback_module, case):
    # process_ssml is what PiperVoice calls (the synthesis entry point).
    got = _process_ssml_as_json(fallback_module.process_ssml, case["ssml"])
    _assert_segments_equal(case["id"], got, case["expected"])


@pytest.mark.parametrize(
    "case", FIXTURE_CASES, ids=[case["id"] for case in FIXTURE_CASES]
)
def test_process_ssml_with_canonical_matches_fixture_case(case):
    # piper_plus_g2p is importable here, so the canonical parser is used.
    assert SSMLParser.__module__ == "piper_plus_g2p.ssml"
    got = _process_ssml_as_json(process_ssml, case["ssml"])
    _assert_segments_equal(case["id"], got, case["expected"])


@pytest.mark.parametrize("case", XML_CASES, ids=[case["id"] for case in XML_CASES])
def test_fallback_parser_matches_xml_case(fallback_module, case):
    got = _as_json(fallback_module.SSMLParser.parse(case["ssml"]))
    _assert_segments_equal(case["id"], got, case["expected"])


@pytest.mark.parametrize("case", XML_CASES, ids=[case["id"] for case in XML_CASES])
def test_process_ssml_with_fallback_matches_xml_case(fallback_module, case):
    got = _process_ssml_as_json(fallback_module.process_ssml, case["ssml"])
    _assert_segments_equal(case["id"], got, case["expected"])


@pytest.mark.parametrize("case", XML_CASES, ids=[case["id"] for case in XML_CASES])
def test_process_ssml_with_canonical_matches_xml_case(case):
    got = _process_ssml_as_json(process_ssml, case["ssml"])
    _assert_segments_equal(case["id"], got, case["expected"])


def _assert_size_case(case: dict, parse, error_type) -> None:
    text = _size_case_text(case)
    if case["error"]:
        with pytest.raises(error_type):
            parse(text)
        return
    defaults = _ssml_fixture()["segment_defaults"]
    expected = [
        {
            "text": case["ssml_parts"]["repeat"] * case["ssml_parts"]["count"],
            "break_ms": defaults["break_ms"],
            "rate": defaults["rate"],
        }
    ]
    _assert_segments_equal(case["id"], parse(text), expected)


@pytest.mark.parametrize("case", SIZE_CASES, ids=[case["id"] for case in SIZE_CASES])
def test_fallback_parser_matches_size_case(fallback_module, case):
    _assert_size_case(
        case,
        lambda text: _as_json(fallback_module.SSMLParser.parse(text)),
        fallback_module.SSMLInputError,
    )


@pytest.mark.parametrize("case", SIZE_CASES, ids=[case["id"] for case in SIZE_CASES])
def test_process_ssml_with_fallback_matches_size_case(fallback_module, case):
    _assert_size_case(
        case,
        lambda text: _process_ssml_as_json(fallback_module.process_ssml, text),
        fallback_module.SSMLInputError,
    )


@pytest.mark.parametrize("case", SIZE_CASES, ids=[case["id"] for case in SIZE_CASES])
def test_process_ssml_with_canonical_matches_size_case(case):
    _assert_size_case(
        case,
        lambda text: _process_ssml_as_json(process_ssml, text),
        SSMLInputError,
    )


def test_runtime_is_ssml_envelope_is_canonical_when_available():
    from piper_plus.phonemize.ssml import is_ssml_envelope
    from piper_plus_g2p.ssml import is_ssml_envelope as canonical

    assert is_ssml_envelope is canonical


@pytest.mark.parametrize(
    "case",
    _ssml_fixture()["envelope_cases"],
    ids=[case["id"] for case in _ssml_fixture()["envelope_cases"]],
)
def test_fallback_is_ssml_envelope_matches_fixture(fallback_module, case):
    assert fallback_module.is_ssml_envelope(case["text"]) is case["whole_unit"]
