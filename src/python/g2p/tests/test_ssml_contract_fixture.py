"""The Python g2p SSML parser against the shared fixture (#1080).

``tests/fixtures/ssml/contract.json`` is generated from this parser, so this
test pins the module's constants to the fixture and parses every entry of
``cases`` and ``size_cases`` and ``envelope_cases`` through the public API,
the same way every other runtime's test does.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from piper_plus_g2p.ssml import (
    _MAX_SSML_SIZE,
    MAX_BREAK_MS,
    MAX_RATE,
    UNICODE_WHITE_SPACE,
    SSMLParser,
    SSMLSegment,
    is_ssml_envelope,
)

FIXTURE_PATH = Path(__file__).resolve().parents[4] / "tests/fixtures/ssml/contract.json"
FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _segments(segments: list[SSMLSegment]) -> list[dict]:
    return [
        {"text": s.text, "break_ms": s.break_ms, "rate": float(s.rate)}
        for s in segments
    ]


def _expand(parts: dict) -> str:
    return parts["prefix"] + parts["repeat"] * parts["count"] + parts["suffix"]


def test_constants_match_fixture():
    assert FIXTURE["schema_version"] == 2
    assert FIXTURE["break_time"]["max_ms"] == MAX_BREAK_MS
    assert FIXTURE["break_time"]["empty_value_ms"] == SSMLParser._parse_break_time("")
    assert FIXTURE["prosody_rate"]["max_rate"] == MAX_RATE
    assert FIXTURE["size_limit"]["max_code_points"] == _MAX_SSML_SIZE
    assert FIXTURE["whitespace"]["code_points"] == [ord(c) for c in UNICODE_WHITE_SPACE]
    defaults = FIXTURE["segment_defaults"]
    seg = SSMLSegment(text=defaults["text"])
    assert (seg.text, seg.break_ms, seg.rate) == (
        defaults["text"],
        defaults["break_ms"],
        defaults["rate"],
    )
    # Every walk rule is implemented (each is pinned by a case in `cases`).
    assert all(
        v is True or isinstance(v, str) for v in FIXTURE["walk_semantics"].values()
    )


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda c: c["id"])
def test_cases(case):
    assert _segments(SSMLParser.parse(case["ssml"])) == case["expected"]


@pytest.mark.parametrize("case", FIXTURE["xml_cases"], ids=lambda c: c["id"])
def test_xml_cases(case):
    assert _segments(SSMLParser.parse(case["ssml"])) == case["expected"]


@pytest.mark.parametrize("case", FIXTURE["size_cases"], ids=lambda c: c["id"])
def test_size_cases(case):
    parts = case["ssml_parts"]
    text = _expand(parts)
    if case["error"]:
        with pytest.raises(ValueError, match="code points"):
            SSMLParser.parse(text)
    else:
        assert _segments(SSMLParser.parse(text)) == [
            {"text": parts["repeat"] * parts["count"], "break_ms": 0, "rate": 1.0}
        ]


@pytest.mark.parametrize("case", FIXTURE["envelope_cases"], ids=lambda c: c["id"])
def test_envelope_cases(case):
    assert is_ssml_envelope(case["text"]) is case["whole_unit"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [("<speak", False), ("<speaker>", False), ("<speak/>", True), ("<speak>", True)],
)
def test_envelope_needs_tag_name_boundary(text, expected):
    assert FIXTURE["ssml_envelope"]["tag_name_boundary_required"] is True
    assert is_ssml_envelope(text) is expected
