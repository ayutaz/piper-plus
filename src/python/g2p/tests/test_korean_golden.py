"""Pin the Korean phonemes in the cross-runtime golden (Issue #1077).

``tests/fixtures/g2p/phoneme_test_cases_golden.json`` holds the Korean cases
that ``tools/generate_g2p_golden.py`` produced with g2pk2 and python-mecab-ko.
Here the installed backend must reproduce them, so a change of g2pk2,
mecab-ko or its dictionary that moves a Korean phoneme fails in CI instead of
changing the output silently. The backend versions the golden was generated
with must match the installed ones; regenerate the golden after a bump.
"""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path

import pytest

from tests.conftest import requires_ko

REPO_ROOT = Path(__file__).resolve().parents[4]
GOLDEN = REPO_ROOT / "tests" / "fixtures" / "g2p" / "phoneme_test_cases_golden.json"

# The generator phonemizes every case with these languages and the per-case
# Latin fallback (``en`` for Korean); see tools/generate_g2p_golden.py.
_GENERATOR_LANGUAGES = ["en", "es", "fr", "ja", "ko", "pt", "sv", "zh"]


def _golden() -> dict:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def _korean_cases() -> list[dict]:
    return [c for c in _golden()["test_cases"] if c["language"] == "ko"]


def test_golden_holds_every_korean_case():
    source = json.loads(
        (
            REPO_ROOT / "tests" / "fixtures" / "g2p" / "phoneme_test_cases.json"
        ).read_text(encoding="utf-8")
    )
    expected = [c["input"] for c in source["test_cases"] if c["language"] == "ko"]
    assert expected, "the source fixture has no Korean case"
    assert [c["input"] for c in _korean_cases()] == expected
    assert [c for c in _golden()["failed_cases"] if c["language"] == "ko"] == []


@requires_ko
def test_golden_backend_versions_match_installed():
    recorded = _golden()["korean_backend"]
    installed = {name: importlib.metadata.version(name) for name in recorded}
    assert recorded == installed, (
        "the Korean backend differs from the one the golden was generated "
        "with; regenerate it with tools/generate_g2p_golden.py"
    )


@pytest.fixture(scope="module")
def korean_golden_phonemizer():
    from piper_plus_g2p import MultilingualPhonemizer

    return MultilingualPhonemizer(
        languages=_GENERATOR_LANGUAGES, default_latin_language="en"
    )


@requires_ko
@pytest.mark.parametrize("case", _korean_cases(), ids=lambda c: c["input"])
def test_korean_matches_golden(case, korean_golden_phonemizer):
    actual = " ".join(korean_golden_phonemizer.phonemize(case["input"]))
    assert actual == case["expected_phonemes"]
