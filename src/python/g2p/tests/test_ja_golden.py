"""Pin the Japanese G2P output to the locked pyopenjtalk-plus (Issue #1021).

``tests/fixtures/g2p/ja_golden.json`` holds the phonemes and the A1/A2/A3
prosody that ``JapanesePhonemizer.phonemize_with_prosody`` produced with the
pyopenjtalk-plus release recorded in ``metadata.pyopenjtalk_plus``. A new
release can change readings (一直: いちじき / かずなお), devoicing
(ごちそうさま: ``ch I`` / ``ch i``) and accents, so the phonemes the model
was trained on change with it. Here the installed release must be the one in
the golden and must reproduce every case, so a version change fails in CI
instead of changing the output silently.

To move to another release, follow
docs/guides/development/pyopenjtalk-plus-upgrade.md and regenerate with
``scripts/regenerate_ja_g2p_golden.py``.
"""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path

import pytest

from tests.conftest import requires_ja

REPO_ROOT = Path(__file__).resolve().parents[4]
GOLDEN = REPO_ROOT / "tests" / "fixtures" / "g2p" / "ja_golden.json"
CROSS_RUNTIME_CASES = (
    REPO_ROOT / "tests" / "fixtures" / "g2p" / "phoneme_test_cases.json"
)
UPGRADE_DOC = "docs/guides/development/pyopenjtalk-plus-upgrade.md"

# Sentences whose output changed between pyopenjtalk-plus releases (#1021).
# The golden must keep them: they are what makes a version change visible.
VERSION_SENSITIVE = (
    "一直",  # post8 → post9: いちじき → かずなお
    "老虎",  # post8 → post9: ろうとら → ろうこ
    "一二三",  # post8 → post9 → post10: ひふみ → ひゃくにじゅうさん → いちにいさん
    "ごちそうさま",  # post9 → post10: devoiced ``I`` → ``i``
    "ごちそうさまでした。",
    "何時ですか",  # the accent of 何時 differs with the 「何」 reading
    "何時ですか？",
    "彼女は冗談を言うのが上手だ。",  # post8 → post9
    "ドットネット",  # post9 → post10
    "ギットハブ",  # post9 → post10
)


def _golden() -> dict:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def _cases() -> list[dict]:
    if not GOLDEN.exists():
        return []
    return _golden()["cases"]


def test_golden_schema():
    golden = _golden()
    assert golden["schema_version"] == 1
    assert golden["language"] == "ja"
    assert golden["metadata"]["pyopenjtalk_plus"]
    cases = golden["cases"]
    # The #1021 survey compared 333 sentences; do not let coverage shrink.
    assert len(cases) >= 300, f"ja_golden.json has only {len(cases)} cases"
    texts = [case["text"] for case in cases]
    assert len(texts) == len(set(texts)), "ja_golden.json repeats a text"
    for case in cases:
        assert len(case["expected_prosody"]) == len(case["expected_phonemes"]), (
            f"{case['text']!r}: one prosody entry per phoneme"
        )


def test_golden_keeps_version_sensitive_sentences():
    texts = {case["text"] for case in _golden()["cases"]}
    missing = [text for text in VERSION_SENSITIVE if text not in texts]
    assert not missing, f"ja_golden.json lost version-sensitive sentences: {missing}"


def test_golden_covers_every_cross_runtime_japanese_case():
    # The cross-runtime golden skips its Japanese cases (skipped_ja_cases), so
    # their Python output is pinned here instead.
    source = json.loads(CROSS_RUNTIME_CASES.read_text(encoding="utf-8"))
    texts = {case["text"] for case in _golden()["cases"]}
    missing = [
        case["input"]
        for case in source["test_cases"]
        if case.get("language") == "ja" and case["input"] not in texts
    ]
    assert not missing, (
        f"ja_golden.json lacks Japanese cases of {CROSS_RUNTIME_CASES.name}: {missing}"
    )


@requires_ja
def test_installed_pyopenjtalk_plus_is_the_golden_version():
    expected = _golden()["metadata"]["pyopenjtalk_plus"]
    installed = importlib.metadata.version("pyopenjtalk-plus")
    assert installed == expected, (
        f"pyopenjtalk-plus {installed} is installed, but ja_golden.json was "
        f"generated with {expected}. Japanese phonemes depend on this version; "
        f"follow {UPGRADE_DOC} to move every pin, lock and the golden together."
    )


@requires_ja
@pytest.mark.parametrize(
    "case",
    _cases(),
    ids=lambda case: case["text"],
)
def test_golden_phonemes_and_prosody(case: dict):
    from piper_plus_g2p.japanese import JapanesePhonemizer

    phonemes, prosody = JapanesePhonemizer().phonemize_with_prosody(case["text"])
    actual_prosody = [None if p is None else [p.a1, p.a2, p.a3] for p in prosody]
    assert (phonemes, actual_prosody) == (
        case["expected_phonemes"],
        case["expected_prosody"],
    ), (
        f"Japanese G2P drift for {case['text']!r} ({case.get('notes', '')}):\n"
        f"  expected: {' '.join(case['expected_phonemes'])}\n"
        f"  actual:   {' '.join(phonemes)}\n"
        f"  expected prosody: {case['expected_prosody']}\n"
        f"  actual prosody:   {actual_prosody}\n"
        f"If pyopenjtalk-plus was bumped on purpose, follow {UPGRADE_DOC}."
    )
