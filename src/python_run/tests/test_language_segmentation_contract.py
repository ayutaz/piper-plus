"""Language segmentation contract (Issue #1095), inference-side runtime.

Reads ``tests/fixtures/g2p/language_segmentation_cases.json`` (generated from
the Python g2p ``_segment_text_multilingual``) and checks that
``piper_plus.phonemize.multilingual._segment_text_multilingual`` returns the
same ``(language, text)`` segments. Cases listed under
``known_divergences["python_runtime"]`` are known not to match yet; they must
still differ, so the entry is removed once the runtime is fixed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from piper_plus.phonemize.multilingual import (
    UnicodeLanguageDetector,
    _segment_text_multilingual,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "g2p" / "language_segmentation_cases.json"
RUNTIME = "python_runtime"

_DATA = json.loads(FIXTURE.read_text(encoding="utf-8"))
_CASES = _DATA["cases"]
_KNOWN = _DATA.get("known_divergences", {}).get(RUNTIME, {})


def _segment(case: dict) -> list[tuple[str, str]]:
    detector = UnicodeLanguageDetector(
        case["languages"], default_latin_language=case["default_latin"]
    )
    return _segment_text_multilingual(case["text"], detector)


def test_fixture_has_cases() -> None:
    assert len(_CASES) > 40
    ids = {c["id"] for c in _CASES}
    assert set(_KNOWN) <= ids


@pytest.mark.parametrize("case", _CASES, ids=[c["id"] for c in _CASES])
def test_segmentation_matches_fixture(case: dict) -> None:
    expected = [(e["language"], e["text"]) for e in case["expected"]]
    actual = _segment(case)
    if case["id"] in _KNOWN:
        assert actual != expected, (
            f"{case['id']} now matches the fixture; remove it from "
            f"known_divergences[{RUNTIME!r}] (reason was: {_KNOWN[case['id']]})"
        )
        return
    assert actual == expected
