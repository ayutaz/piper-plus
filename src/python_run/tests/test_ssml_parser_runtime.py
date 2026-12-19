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
    assert (
        (fixture["size_limit"]["python_max_ssml_bytes"])
        == fallback_module._MAX_SSML_BYTES
    )


@pytest.mark.parametrize(
    "case", FIXTURE_CASES, ids=[case["id"] for case in FIXTURE_CASES]
)
def test_fallback_parser_matches_fixture_case(fallback_module, case):
    got = _as_json(fallback_module.SSMLParser.parse(case["ssml"]))
    _assert_segments_equal(case["id"], got, case["expected"])


@pytest.mark.parametrize(
    "case", FIXTURE_CASES, ids=[case["id"] for case in FIXTURE_CASES]
)
def test_process_ssml_with_fallback_matches_fixture_case(fallback_module, case):
    # process_ssml is what PiperVoice calls; its limits (total pause, rate
    # ceiling, UTF-8 byte size) are not reached by any entry of `cases`.
    got = [
        {
            "text": s.phoneme_text,
            "break_ms": s.silence_ms,
            "rate": float(s.length_scale),
        }
        for s in fallback_module.process_ssml(case["ssml"])
    ]
    _assert_segments_equal(case["id"], got, case["expected"])
