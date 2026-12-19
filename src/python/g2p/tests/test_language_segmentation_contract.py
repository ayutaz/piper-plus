"""Language segmentation contract (Issue #1095), canonical Python g2p.

Reads ``tests/fixtures/g2p/language_segmentation_cases.json``, which
``scripts/regenerate_language_segmentation_fixture.py`` builds from
``_segment_text_multilingual``. Every runtime reads the same fixture; this test
pins the canonical against the committed file so the fixture cannot drift from
the code it was generated from.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from piper_plus_g2p.multilingual import (
    UnicodeLanguageDetector,
    _segment_text_multilingual,
)

# tests/ -> g2p/ -> python/ -> src/ -> repo
_REPO_ROOT = Path(__file__).resolve().parents[4]
_FIXTURE = (
    _REPO_ROOT / "tests" / "fixtures" / "g2p" / "language_segmentation_cases.json"
)
_DATA = json.loads(_FIXTURE.read_text(encoding="utf-8"))
_CASES = _DATA["cases"]


def test_fixture_has_cases() -> None:
    assert len(_CASES) > 40


@pytest.mark.parametrize("case", _CASES, ids=[c["id"] for c in _CASES])
def test_segmentation_matches_fixture(case: dict) -> None:
    detector = UnicodeLanguageDetector(
        case["languages"], default_latin_language=case["default_latin"]
    )
    actual = _segment_text_multilingual(case["text"], detector)
    expected = [(e["language"], e["text"]) for e in case["expected"]]
    assert actual == expected
