"""Japanese question marker (EOS) from the end of a sentence (Issue #204).

Cases: tests/fixtures/g2p/ja_question_marker_cases.json, read by every
runtime. Trailing whitespace and closing punctuation are skipped before the
marker is read, so 「元気ですか？」 is a question (Issue #1079).
Spec: docs/spec/japanese-question-marker-contract.toml.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from piper_plus_g2p.japanese import _get_question_type
from tests.conftest import _has_pyopenjtalk

FIXTURE = (
    Path(__file__).resolve().parents[4]
    / "tests"
    / "fixtures"
    / "g2p"
    / "ja_question_marker_cases.json"
)
DATA = json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "case", DATA["cases"], ids=[repr(c["text"]) for c in DATA["cases"]]
)
def test_question_type_matches_fixture(case):
    assert _get_question_type(case["text"]) == case["expected"]


@pytest.mark.skipif(not _has_pyopenjtalk(), reason="pyopenjtalk not installed")
@pytest.mark.parametrize(
    ("text", "marker"),
    [
        ("元気ですか？」", "?"),
        ("「元気ですか？」", "?"),
        ("元気ですか？！」", "?!"),
    ],
)
def test_bracketed_question_keeps_its_marker(text, marker):
    from piper_plus_g2p.japanese import JapanesePhonemizer

    phonemizer = JapanesePhonemizer()
    bare = phonemizer.phonemize(text.strip("「」"))

    tokens = phonemizer.phonemize(text)

    assert tokens[-1] == marker
    assert tokens == bare
