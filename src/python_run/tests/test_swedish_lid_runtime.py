"""Swedish per-word LID (conservative policy) — Python *runtime* mirror.

Issue #539 Phase 1: regression tests for the runtime package
(``piper_plus.phonemize.multilingual``), mirroring the canonical g2p tests in
``src/python/g2p/tests/test_swedish_lid.py``.

The runtime ``MultilingualPhonemizer`` intentionally has a different public
surface from the canonical g2p phonemizer: it exposes only ``phonemize`` and
has **no** ``segment_text`` method. The conservative per-word post-pass is
therefore exercised here through the module-level helper
``_segment_text_multilingual`` + ``UnicodeLanguageDetector``, asserting on the
returned ``(lang, text)`` tuples.

The Swedish LID post-pass is pure logic (no per-language phonemizer
dependency), so these tests run unconditionally — no ``importorskip`` needed.

The shared cross-runtime matrix ``tests/fixtures/g2p/swedish_lid_matrix.json``
is read here too (Issue #1096), so a fix made in the g2p package that does not
reach this copy fails a test.
"""

import json
from pathlib import Path

import pytest
from piper_plus.phonemize.multilingual import (
    UnicodeLanguageDetector,
    _segment_text_multilingual,
)


pytestmark = pytest.mark.unit

# tests/test_swedish_lid_runtime.py -> python_run/ -> src/ -> repo root
_REPO_ROOT = Path(__file__).resolve().parents[3]
_MATRIX = json.loads(
    (_REPO_ROOT / "tests" / "fixtures" / "g2p" / "swedish_lid_matrix.json").read_text(
        encoding="utf-8"
    )
)


def _langs(text, languages=("en", "sv"), default_latin_language="en"):
    """Return the per-segment language codes for *text* via the runtime path."""
    det = UnicodeLanguageDetector(
        list(languages), default_latin_language=default_latin_language
    )
    return [lang for lang, _ in _segment_text_multilingual(text, det)]


def test_strong_char_a_ring_detected_as_swedish():
    assert "sv" in _langs("så")
    assert "sv" in _langs("från")


def test_function_word_detected_as_swedish():
    assert _langs("och") == ["sv"]
    assert _langs("jag") == ["sv"]
    assert _langs("inte") == ["sv"]


def test_function_words_with_diacritics_detected():
    assert _langs("för") == ["sv"]
    assert _langs("när") == ["sv"]
    assert _langs("är") == ["sv"]


def test_bare_umlaut_not_swedish_conservative():
    assert "sv" not in _langs("Mädchen")
    assert "sv" not in _langs("schön")


def test_bare_umlaut_nonfunction_word_not_swedish():
    # ä/ö are weak: a word containing only ä/ö that is NOT a function word
    # must NOT be reclassified as Swedish (German "wörter", made-up "xöx").
    assert "sv" not in _langs("wörter")
    assert "sv" not in _langs("xöx")


def test_detection_requires_sv_in_language_set():
    assert "sv" not in _langs("från", languages=("en", "es"))


def test_sentence_reclassified_whole_segment():
    assert _langs("jag heter Anna") == ["sv"]


def test_matrix_schema():
    assert _MATRIX["schema_version"] == 1
    assert _MATRIX["languages"] == ["en", "sv"]
    assert _MATRIX["default_latin"] == "en"
    assert len(_MATRIX["cases"]) >= 10


@pytest.mark.parametrize(
    ("text", "expect_contains_sv"),
    [
        pytest.param(case["text"], case["expect_contains_sv"], id=case["text"])
        for case in _MATRIX["cases"]
    ],
)
def test_swedish_lid_matrix(text, expect_contains_sv):
    langs = _langs(
        text,
        languages=tuple(_MATRIX["languages"]),
        default_latin_language=_MATRIX["default_latin"],
    )
    assert ("sv" in langs) == expect_contains_sv, (
        f"{text!r}: expected ('sv' in langs)={expect_contains_sv}, got {langs}. "
        "The runtime copy differs from tests/fixtures/g2p/swedish_lid_matrix.json; "
        "port the g2p fix to piper_plus.phonemize.multilingual."
    )
